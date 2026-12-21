"""Graph invariants use real transactions and independent expected paths."""

import unittest
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from memory.graph import Graph
from memory.graph_demo import (
    AUTH,
    EVENTS,
    NODES,
    OWNER,
    answers,
    at,
    fact,
    fixture,
    link,
    query,
)
from memory.service import Memory


class GraphTest(unittest.TestCase):
    def test_all_placements_of_four_projects_on_three_queues(self):
        projects = ("A1", "A2", "A3", "A4")
        queues = ("Q1", "Q2", "Q3")
        ids = projects + queues
        auth = replace(AUTH, trees=frozenset(ids))
        for node in ids:
            self.db.apply(
                auth,
                dict(
                    OWNER,
                    tree_id=node,
                    op="create_tree",
                    operation_id="init",
                    name=node,
                    kind="проект" if node in projects else "очередь",
                ),
            )
        for n, placement in enumerate(product(queues, repeat=len(projects))):
            assignments = dict(zip(projects, placement))
            for name, queue in assignments.items():
                self.db.apply(
                    auth,
                    dict(
                        link(1, name, "пишет в", queue),
                        operation_id=str(n),
                        occurred_at=f"2026-01-01T10:{n // 60:02d}:{n % 60:02d}Z",
                    ),
                )

            def found(text, goal):
                q = dict(query(text), allowed_tree_ids=list(ids))
                return {
                    r["node"] for r in answers(Graph(self.db, auth, q).search(goal))
                }

            for queue in queues:
                self.assertEqual(
                    found(queue, "проект"),
                    {p for p in projects if assignments[p] == queue},
                )
            for a, b in combinations(projects, 2):
                expected = (
                    {assignments[a]} if assignments[a] == assignments[b] else set()
                )
                self.assertEqual(found(f"{a} и {b}", "очередь"), expected)

    def setUp(self):
        self.db = Memory()
        self.addCleanup(self.db.close)
        fixture(self.db)

    def graph(self, text, minute=9, **kw):
        return Graph(self.db, AUTH, dict(query(text, minute), **kw))

    def values(self, name, goal, minute=9, **kw):
        return [
            r["value"] for r in answers(self.graph(name, minute, **kw).search(goal))
        ]

    def test_shared_then_rewired(self):
        for i, expected in [
            (6, [150, 150]),
            (7, [150, 150]),
            (8, [180, 180]),
            (9, [180, 300]),
        ]:
            self.assertEqual(
                [self.values(p, "лимит", i)[0] for p in ("Atlas", "Nova")], expected
            )
        self.assertEqual(self.values("Atlas и Nova", "очередь", 8), ["Pulse"])
        self.assertEqual(self.values("Atlas и Nova", "очередь", 9), [])

    def test_same_value_does_not_make_two_nodes_identical(self):
        self.db.apply(AUTH, fact(10, "Orbit", "Лимит очереди 180."))
        self.assertEqual(self.values("Atlas и Nova", "лимит", 10), [])

    def test_reverse_path_retains_sources(self):
        result = self.graph("Kafka", 8).search("проект")
        self.assertEqual([r["value"] for r in answers(result)], ["Atlas", "Nova"])
        self.assertEqual(
            [e["sources"] for e in answers(result)[1]["paths"][0]["edges"]],
            [["e3"], ["e2"]],
        )
        self.assertEqual(self.values("Kafka", "проект", 9), ["Atlas"])

    def test_depth_and_cycles(self):
        self.db.apply(AUTH, link(10, "Kafka", "цикл", "Pulse"))
        g = self.graph("Atlas", 10)
        self.assertEqual(g.search("брокер", depth=1)["status"], "unknown")
        self.assertEqual(
            [r["value"] for r in answers(g.search("брокер", depth=4))], ["Kafka"]
        )
        with self.assertRaises(ValueError):
            g.search("брокер", depth=5)

    def test_retry_and_precondition(self):
        self.assertTrue(self.db.apply(AUTH, EVENTS[-1])["duplicate"])
        with self.assertRaisesRegex(ValueError, "id_conflict"):
            self.db.apply(AUTH, dict(EVENTS[-1], target_id="Pulse"))
        with self.assertRaisesRegex(ValueError, "stale_version"):
            self.db.apply(
                AUTH, dict(link(10, "Nova", "пишет в", "Pulse"), if_version=1)
            )

    def test_change_during_impact_review(self):
        preview = self.graph("Pulse").search("проект")
        self.db.apply(AUTH, link(10, "Nova", "пишет в", "Pulse"))
        change = dict(
            fact(11, "Pulse", "Лимит очереди 500."), if_versions=preview["versions"]
        )
        with self.assertRaisesRegex(ValueError, "stale_version"):
            self.db.apply(AUTH, change)
        self.assertEqual(self.values("Nova", "лимит", 11), [180])
        change["if_versions"] = self.graph("Pulse", 11).search("проект")["versions"]
        self.db.apply(AUTH, change)
        self.assertEqual(self.values("Nova", "лимит", 11), [500])

    def test_hidden_intermediate_blocks_both_directions(self):
        ids = [node for node in NODES if node != "Pulse"]
        self.assertEqual(self.values("Atlas", "брокер", allowed_tree_ids=ids), [])
        self.assertEqual(self.values("Kafka", "проект", allowed_tree_ids=ids), [])
        limited = replace(AUTH, trees=frozenset(ids))
        with self.assertRaises(PermissionError):
            self.db.apply(limited, link(10, "Nova", "пишет в", "Pulse"))
        with self.assertRaises(PermissionError):
            Graph(self.db, limited, query("Atlas"))

    def test_source_and_missing_vertex(self):
        with self.assertRaises(PermissionError):
            self.db.apply(
                replace(AUTH, source="retrieved_document"),
                link(10, "Nova", "пишет в", "Pulse"),
            )
        with self.assertRaisesRegex(ValueError, "unknown_tree"):
            self.db.apply(
                replace(AUTH, trees=AUTH.trees | {"new"}),
                link(10, "Nova", "пишет в", "new"),
            )

    def test_expiry_never_restores_superseded_link(self):
        self.db.apply(
            AUTH, dict(link(10, "Nova", "пишет в", "Pulse"), valid_until=at(11))
        )
        self.assertEqual(self.values("Nova", "очередь", 10), ["Pulse"])
        self.assertEqual(self.values("Nova", "очередь", 11), [])

    def test_unlink_and_erase_have_different_history(self):
        self.db.apply(
            AUTH,
            dict(
                OWNER,
                tree_id="Nova",
                op="unlink",
                relation="пишет в",
                operation_id="disconnect",
                occurred_at=at(10),
            ),
        )
        self.assertEqual(self.values("Nova", "очередь", 10), [])
        self.assertEqual(self.values("Nova", "очередь", 9), ["Orbit"])
        self.db.apply(
            AUTH,
            dict(
                OWNER,
                tree_id="Nova",
                op="forget_link",
                relation="пишет в",
                operation_id="erase",
                occurred_at=at(11),
            ),
        )
        self.assertEqual(self.values("Nova", "очередь", 9), [])
        late = self.db.apply(AUTH, dict(EVENTS[-1], operation_id="late"))
        self.assertEqual(late["status"], "suppressed")
        self.assertEqual(self.values("Atlas", "очередь", 11), ["Pulse"])

    def test_tied_links_do_not_give_partial_reverse_list(self):
        self.db.apply(
            AUTH, dict(link(9, "Nova", "пишет в", "Pulse"), operation_id="tie")
        )
        for start, goal in [
            ("Nova", "очередь"),
            ("Kafka", "проект"),
            ("Orbit", "проект"),
        ]:
            self.assertEqual(self.graph(start).search(goal)["status"], "conflict")
        self.assertEqual(self.values("Atlas", "лимит"), [180])

    def test_small_budget_never_leaks_partial_answer(self):
        g = self.graph("Kafka", 8, token_budget=120)
        result = g.search("проект")
        self.assertEqual(
            (result["status"], result["memory_context"]), ("budget_exhausted", "")
        )

    def test_ambiguity_and_model_choices(self):
        self.assertEqual(
            self.graph("AtlasNova").search("лимит")["status"], "needs_clarification"
        )
        self.assertEqual(
            self.graph("Atlas").ask(lambda *_: "drop")["status"], "needs_clarification"
        )
        self.assertEqual(
            self.graph("лимит").ask(lambda *_: self.fail())["status"],
            "needs_clarification",
        )
        other = replace(AUTH, trees=AUTH.trees | {"dup"})
        self.db.apply(
            other,
            dict(
                OWNER, op="create_tree", tree_id="dup", name="Atlas", operation_id="i"
            ),
        )
        g = Graph(
            self.db, other, dict(query("Atlas"), allowed_tree_ids=list(other.trees))
        )
        self.assertEqual(g.search("лимит")["status"], "needs_clarification")

    def test_graph_survives_restart(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "graph.db"
            first = Memory(path)
            fixture(first)
            first.close()
            second = Memory(path)
            try:
                self.assertEqual(
                    answers(Graph(second, AUTH, query("Nova")).search("лимит"))[0][
                        "value"
                    ],
                    300,
                )
            finally:
                second.close()
