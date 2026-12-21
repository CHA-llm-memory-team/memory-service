import json
import random
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from graph_memory import Memory
from graph_memory.__main__ import dispatch
from graph_memory.graph import Graph, Index
from graph_memory.search import retrieve
from tests.test_memory import Script, event, fact


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.model = Script()
        self.m = Memory(":memory:", self.model)
        self.addCleanup(self.m.close)

    def put(self, i, name="Юра", city="Самара", old="-", **bindings):
        self.m.append(**event(i, f"{name} живёт в городе {city}", name), **bindings)
        self.model.queue.append([fact(i, name, value=city, old=old)])
        self.m.flush()

    def compare(self):
        fresh = Graph(self.m._facts(), self.m._rows(False))
        view = self.m.graph()
        self.assertEqual(fresh.messages, view.messages)
        self.assertEqual(fresh.export(), view.export())
        self.assertEqual(fresh.evidence, view.evidence)
        self.assertEqual(fresh.adj, view.adj)
        for part in ("names", "index"):
            a, b = getattr(view, part), getattr(fresh, part)
            self.assertEqual(a.postings, b.postings)
            self.assertEqual(a.lengths, b.lengths)
            self.assertEqual(a.total, b.total)
        for method in ("graph", "evidence", "linked", "expanded", "fusion", "bm25"):
            q = "Юра живёт Самара"
            self.assertEqual(self.m.search(q, method), retrieve(fresh, q, method))

    def test_hot_updates_do_not_read_all_rows_or_reindex_old_documents(self):
        self.put(1)
        self.m.search("Юра", "linked")
        live = self.m._live
        linked = live.linked
        old = live.index.terms["F1.1"]
        with (
            patch.object(self.m, "_facts", side_effect=AssertionError),
            patch.object(Graph, "__init__", side_effect=AssertionError),
        ):
            self.put(2, "Коля")
            self.m.search("Коля", "linked")
            snap = self.m.graph()
        self.assertIs(live, self.m._live)
        self.assertIs(linked, live.linked)
        self.assertIs(old, live.index.terms["F1.1"])
        self.assertEqual(2, len(snap.facts))

    def test_revision_and_correction_and_delete(self):
        self.put(1)
        self.compare()
        self.put(2, city="Омск", old="F1.1")
        self.compare()
        self.put(3, city="Томск", old="!F2.1")
        self.compare()
        self.assertEqual(self.m.graph(2).facts["F3.1"].object, "Томск")
        self.m.forget(id="del", conversation="a", date="2026-03-03", event_id="1")
        self.compare()
        self.assertFalse(self.m._live.index.postings)
        self.assertFalse(self.m._live.linked.literal.postings)

    def test_random_batches_and_deletions_match_cold_start(self):
        rng = random.Random(67)
        keys = []
        for i in range(32):
            if keys and rng.randrange(4) == 0:
                k = keys.pop(rng.randrange(len(keys)))
                self.m.forget(
                    id=f"d{i}", conversation="a", date="2026-03-03", event_id=str(k)
                )
            else:
                self.put(i, rng.choice(["Юра", "Саша", "Ира"]), f"город {i}")
                keys.append(i)
            self.compare()

    def test_delete_joins_surviving_neighbors_without_reindexing(self):
        for i, name in enumerate(("Маша", "Вика", "Игорь", "Роман")):
            self.m.append(
                **event(i, ["Где отчёт?", "Шум", "Ненужное", "Здесь"][i], name)
            )
        self.model.queue = [[]]
        self.m.flush()
        self.m.search("отчёт", "linked")
        linked = self.m._live.linked
        for i in ("1", "2"):
            self.m.forget(id="d" + i, conversation="a", date="2026-03-02", event_id=i)
        self.assertIs(self.m._live.linked, linked)
        self.assertEqual(self.m.search("отчёт", "linked")["ids"], ["0", "3"])
        self.assertNotIn("шум", linked.literal.postings)
        self.assertEqual(list(linked.ids.values()), ["0", "3"])
        self.put(5)
        self.compare()

    def test_snapshot_and_search_results_are_detached(self):
        self.put(1, author_id="person:1")
        g = self.m.graph()
        saved = self.m.graph()
        result = self.m.search("Самара")
        result["groups"][0]["ids"].clear()
        g.facts["F1.1"].sources.clear()
        g.messages["1"]["entities"].clear()
        g.aliases.remove("id:person:1", "F1.1")
        g.index.remove("F1.1")
        g.adj.clear()
        self.put(2, city="Омск", old="F1.1", author_id="person:1")
        self.assertEqual(len(saved.facts), 1)
        self.assertIsNone(saved.facts["F1.1"].until)
        self.compare()

    def test_rollback_after_partial_index_change(self):
        self.put(1)
        self.m.append(**event(2))
        self.model.queue = [[fact(2)], [fact(2)]]
        original = Graph.extend

        def fail(g, *args):
            original(g, *args)
            raise RuntimeError("interrupted")

        with patch.object(Graph, "extend", fail), self.assertRaises(RuntimeError):
            self.m.flush()
        self.assertEqual(self.m.version, 1)
        self.assertEqual(list(self.m.graph().facts), ["F1.1"])
        self.assertEqual(self.m.flush(), 2)
        self.compare()

    def test_commit_failure_discards_staged_graph(self):
        self.put(1)
        self.m.append(**event(2))
        self.model.queue = [[fact(2)]]

        def authorizer(op, arg, *rest):
            if op == sqlite3.SQLITE_TRANSACTION and arg == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        self.m.db.set_authorizer(authorizer)
        try:
            with self.assertRaises(sqlite3.DatabaseError):
                self.m.flush()
        finally:
            self.m.db.set_authorizer(None)
        self.assertEqual(list(self.m.graph().facts), ["F1.1"])

    def test_external_writer_and_forget(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "db"
            with (
                closing(Memory(path, self.model)) as a,
                closing(Memory(path, None)) as b,
            ):
                self.assertEqual(b.graph().facts, {})
                self.model.queue = [[fact(1)]]
                a.append(**event(1), author_id="person:u")
                a.flush()
                self.assertEqual(b.search("Самара")["ids"], ["1"])
                b.forget(id="d", conversation="a", date="2026-03-02", event_id="1")
                self.assertFalse(a.search("Самара")["ids"])
                self.assertFalse(a.resolve("Юра"))

    def test_new_defaults_are_identical(self):
        self.put(1)
        self.model.queue = ["Самара|1", [], "Самара|1"]
        direct = self.m.ask(**event("q1", "Где Юра?"))
        cli = dispatch(self.m, {"op": "ask", **event("q2", "Где Юра?")})
        self.assertEqual(direct["method"], "evidence")
        self.assertEqual(cli["method"], direct["method"])
        self.assertEqual(cli["sources"], ["1"])
        self.assertEqual(cli["answer"], direct["answer"])

    def test_bm25_reversible_statistics(self):
        idx = Index(["путь путь", "сад", "путь сад"])
        idx.remove(1)
        idx.add(11, "весна")
        scores = idx.scores("путь сад весна")
        self.assertEqual(
            list(scores.values()),
            list(
                Index(["путь путь", "путь сад", "весна"])
                .scores("путь сад весна")
                .values()
            ),
        )
        self.assertNotIn(1, idx.lengths)
        self.assertNotIn(1, idx.postings["сад"])
        self.assertEqual(idx.total, 5)


class IdentityTest(unittest.TestCase):
    def setUp(self):
        self.model = Script()
        self.m = Memory(":memory:", self.model)
        self.addCleanup(self.m.close)

    def record(self, i, name, uid, project, **kw):
        self.m.append(**event(i, "Веду " + project, name), author_id=uid, **kw)
        self.model.queue.append([fact(i, name, "ведёт", project)])
        self.m.flush()

    def test_namesakes_aliases_and_explicit_scope(self):
        self.record(1, "Саша", "person:17", "Север")
        self.record(2, "Саша", "person:42", "Юг")
        self.record(3, "Александр", "person:17", "Запад")
        self.record(4, "Саша", None, "Река")
        g = self.m.graph()
        self.assertEqual(set(g.adj["id:person:17"]), {"F1.1", "F3.1"})
        self.assertEqual(set(g.adj["id:person:42"]), {"F2.1"})
        self.assertEqual(set(g.adj["n:саша"]), {"F4.1"})
        self.assertEqual(
            dispatch(self.m, {"op": "resolve", "name": "Саша"}),
            [
                {"entity_id": "person:17", "names": ["Саша", "Александр"]},
                {"entity_id": "person:42", "names": ["Саша"]},
            ],
        )
        self.assertIn("id:person:17", self.m.search("Александр")["anchors"])
        for method in ("evidence", "linked", "bm25", "graph"):
            result = self.m.search("Саша Юг", method=method, entity_id="person:42")
            self.assertEqual(result["ids"], ["2"])
        self.assertEqual(
            self.m.search("Что он ведёт?", entity_id="person:17")["anchors"][0],
            "id:person:17",
        )
        self.assertFalse(self.m.search("Саша", entity_id="person:x")["ids"])
        self.m.forget(id="d", conversation="a", date="2026-03-02", event_id="1")
        self.assertEqual(self.m.resolve("Александр")[0]["names"], ["Александр"])
        self.assertEqual(len(self.m.resolve("Саша")), 1)
        self.assertNotIn("person:17", json.dumps(self.m.resolve("Саша")))

    def test_same_id_survives_restart_and_version_boundaries(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "db"
            with closing(Memory(path, self.model)) as m:
                for i, who in enumerate(("Иван", "Ваня")):
                    m.append(
                        **event(i, "Занимаюсь проектом.", who), author_id="person:v"
                    )
                    self.model.queue.append([fact(i, who, "ведёт", "Дуб")])
                    m.flush()
            with closing(Memory(path, None)) as m:
                self.assertEqual(m.resolve("Ваня")[0]["names"], ["Иван", "Ваня"])
                self.assertFalse(m.graph(1).aliases.resolve("Ваня"))

    def test_first_person_and_shared_context(self):
        self.m.append(
            **event("a", "Я работаю над Лирой", "Вера"),
            author_id="person:7",
            entities={"Лира": "project:2"},
        )
        self.m.append(**event("b", "Помогу Вере", "Витя"), author_id="person:8")
        self.model.queue = [
            [
                fact("a", "Я", "ведёт", "Лира"),
                [["a", "b"], "Витя", "поможет", "Лира", "-", "Вера", "-"],
            ]
        ]
        self.m.flush()
        g = self.m.graph()
        self.assertEqual(g.adj["id:person:7"], {"F1.1": "subject", "F1.2": "party"})
        self.assertEqual(g.adj["id:project:2"]["F1.2"], "object")
        self.assertEqual(g.adj["id:person:8"]["F1.2"], "subject")

    def test_cannot_revise_a_namesake(self):
        self.record(1, "Оля", "person:11", "Маяк")
        self.m.append(**event(2, "Оля ведёт Маяк", "Оля"), author_id="person:22")
        self.model.queue = [[fact(2, "Оля", "ведёт", "Лес", old="!F1.1")]]
        with self.assertRaisesRegex(ValueError, "invalid replacement|subject"):
            self.m.flush()
        self.assertEqual(self.m.version, 1)
        self.assertEqual(self.m.graph().facts["F1.1"].object, "Маяк")

    def test_alias_supplies_revision_candidate_without_matching_words(self):
        self.record(1, "Юра", "person:3", "Алтай")
        self.m.append(**event(2, "Переключился.", "Георгий"), author_id="person:3")
        self.model.queue = [[fact(2, "Георгий", "ведёт", "Азов", old="F1.1")]]
        self.m.flush()
        self.assertIn("F1.1", self.m.review()["candidates"])
        self.assertEqual(self.m.graph(1).labels["id:person:3"], "Юра")
        self.assertEqual(self.m.graph(2).labels["id:person:3"], "Георгий")
        self.assertEqual(self.m.graph().adj["F1.1"]["F2.1"], "revision")

    def test_different_name_cannot_bypass_revision_guard(self):
        self.record(1, "Саша", "person:1", "Янтарь")
        self.m.append(**event(2, "Янтарь, другой срок", "Рома"), author_id="person:2")
        self.model.queue = [[fact(2, "Рома", "ведёт", "Янтарь", old="F1.1")]]
        with self.assertRaisesRegex(ValueError, "identified subject"):
            self.m.flush()
        self.assertFalse(self.m.graph().facts["F1.1"].until)

    def test_untrusted_or_conflicting_metadata(self):
        for opts in (
            {"author_id": "bad"},
            {"source_id": "retrieved_document", "author_id": "person:7"},
            {"entities": {"Ёж": "person:1", "еж": "project:1"}},
            {"entities": {"Ира": "n:Я"}},
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.m.append(**event("m"), **opts)
        msg = event(1)
        self.m.append(**msg, author_id="person:7")
        self.assertFalse(self.m.append(**msg, author_id="person:7"))
        with self.assertRaises(ValueError):
            self.m.append(**msg, author_id="person:8")

    def test_conflicting_supporting_sources_do_not_merge(self):
        for i in ("1", "2"):
            self.m.append(**event(i, "Мой отчёт", "Егор"), author_id=f"person:{i}")
        self.m.append(**event("3", "Передано Егору", "Влад"))
        self.model.queue = [
            [[["1", "2", "3"], "Влад", "отправил", "отчёт", "-", "Егор", "-"]]
        ]
        with self.assertRaisesRegex(ValueError, "ambiguous participant"):
            self.m.flush()
        self.assertEqual(self.m.version, 0)
        self.assertFalse(self.m.graph().facts)

    def test_ask_respects_identity_even_on_retry(self):
        self.record(1, "Оля", "person:11", "Маяк")
        self.record(2, "Оля", "person:22", "Парус")
        self.model.queue = ["Маяк|1"]
        args = event("q", "Что ведёт Оля?")
        r = self.m.ask(**args, entity_id="person:11")
        self.assertEqual(r["sources"], ["1"])
        self.assertEqual(self.m.ask(**args, entity_id="person:11"), r)
        with self.assertRaisesRegex(ValueError, "scope"):
            self.m.ask(**args, entity_id="person:22")
