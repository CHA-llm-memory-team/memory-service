"""Check both sides of quotas and cross the JSONL process boundary."""

import json
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.test_service import CREATE, DELETE, EVENT, USER, Q
from memory.client import respond
from memory.service import ROOT, Memory, Scope, tokens


class Limits(unittest.TestCase):
    def setUp(self):
        self.db = Memory()
        self.addCleanup(self.db.close)
        self.db.apply(USER, CREATE)

    def test_exact_input_token_limits(self):
        for size in (512, 2048):
            text = " ".join(["x"] * size)
            self.assertEqual(tokens(text), size)
            self.assertEqual(tokens(text + " x"), size + 1)
            if size == 512:
                self.db.query(USER, dict(Q, text=text))
                with self.assertRaises(ValueError):
                    self.db.query(USER, dict(Q, text=text + " x"))
            else:
                self.db.apply(USER, dict(EVENT, text=text))
                with self.assertRaises(ValueError):
                    self.db.apply(
                        USER, dict(EVENT, text=text + " x", event_id="too-big")
                    )
        self.assertEqual(self.db.query(USER, Q)["versions"], {"a": 2})

    def test_budget_one_token_short_never_splits_a_fact(self):
        self.db.apply(USER, EVENT)
        full = self.db.query(USER, Q)
        size = full["token_count"]
        for budget in range(1, size + 1):
            with self.subTest(budget=budget):
                r = self.db.query(USER, dict(Q, token_budget=budget))
                if budget == size:
                    self.assertEqual(r, full)
                else:
                    self.assertEqual(
                        (
                            r["status"],
                            r["truncated"],
                            r["memory_context"],
                            r["token_count"],
                        ),
                        ("budget_exhausted", True, "", 0),
                    )
        for value in (0, -1, True, 2049, 10.5, "512"):
            with self.assertRaises(ValueError):
                self.db.query(USER, dict(Q, token_budget=value))

    def test_client_does_not_render_partial_multifield_answer(self):
        self.db.apply(USER, dict(EVENT, text="Я живу в Рязани. Примеры на Python."))
        full = self.db.query(
            USER, dict(Q, text="Какой город и на каком языке примеры?")
        )
        self.assertEqual(len(full["memory_context"].splitlines()), 2)
        r = self.db.query(
            USER,
            dict(
                Q,
                text="Какой город и на каком языке примеры?",
                token_budget=full["token_count"] - 1,
            ),
        )
        self.assertEqual((r["status"], r["truncated"]), ("ok", True))
        self.assertIsInstance(json.loads(r["memory_context"]), dict)
        self.assertIn("Уточните", respond(r, self.fail))

    def test_two_conflicts_are_all_or_nothing(self):
        self.db.apply(USER, dict(EVENT, text="Я живу в Туле. Примеры на Python."))
        self.db.apply(
            USER, dict(EVENT, text="Я живу в Омске. Примеры на Rust.", event_id="other")
        )
        query = dict(Q, text="Какой город и на каком языке примеры?", token_budget=2048)
        full = self.db.query(USER, query)
        rows = [json.loads(line) for line in full["memory_context"].splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["conflict"] and "value" not in r for r in rows))
        short = self.db.query(USER, dict(query, token_budget=full["token_count"] - 1))
        self.assertEqual(
            (short["status"], short["memory_context"]), ("budget_exhausted", "")
        )

    def test_32_trees_256_candidates_and_one_more(self):
        names = [f"t{i:02}" for i in range(33)]
        user = Scope(USER.tenant, USER.subject, frozenset(names))
        for tree in names:
            self.db.apply(user, dict(CREATE, tree_id=tree))
            self.db.apply(
                user,
                dict(
                    EVENT,
                    tree_id=tree,
                    text=(
                        "Я живу в Рязани. Мой псевдоним — Рысь. Офис — Арбат. Формат — CSV. "
                        "Таймаут 10 секунд. Лимит очереди — 300. Порт сервиса — 9092. Номер кабинета — 201."
                    ),
                ),
            )
        query = dict(
            Q,
            text="Город, псевдоним, формат, порт, лимит, таймаут, кабинет, офис и брокер?",
            allowed_tree_ids=names[:32],
            token_budget=2048,
        )
        r = self.db.query(user, query)
        self.assertEqual(
            (r["candidates"], len(r["versions"]), r["truncated"]), (256, 32, True)
        )
        self.assertLessEqual(r["token_count"], 2048)
        self.assertEqual(
            self.db.query(user, dict(query, allowed_tree_ids=names[31::-1])), r
        )
        with self.assertRaisesRegex(ValueError, "invalid_request"):
            self.db.query(user, dict(query, allowed_tree_ids=names))
        self.db.apply(
            user, dict(EVENT, event_id="extra", tree_id=names[0], text="Брокер — NATS.")
        )
        with self.assertRaisesRegex(ValueError, "candidate_limit"):
            self.db.query(user, query)
        self.assertEqual(
            self.db.query(user, dict(query, text="Какой порт?"))["candidates"], 32
        )

    def test_invalid_dates_do_not_consume_command_id(self):
        for stamp in ("2026-02-29T01:02:03Z", "2026-11-18T08:00:00", "12:55", None):
            with self.assertRaises(ValueError):
                self.db.apply(USER, dict(EVENT, occurred_at=stamp))
        for until in (EVENT["occurred_at"], "2025-03-15T00:00:00Z"):
            with self.assertRaises(ValueError):
                self.db.apply(USER, dict(EVENT, valid_until=until))
        self.assertEqual(self.db.apply(USER, EVENT)["version"], 2)

    def test_one_unknown_tree_fails_the_whole_read(self):
        self.db.apply(USER, EVENT)
        for trees, err in [
            (["a", "a"], ValueError),
            (["a", "b"], ValueError),
            (["a", "c"], PermissionError),
        ]:
            with self.subTest(trees=trees), self.assertRaises(err):
                self.db.query(USER, dict(Q, allowed_tree_ids=trees))
        self.assertIn("Рязань", self.db.query(USER, Q)["memory_context"])


class Transport(unittest.TestCase):
    def test_same_ids_are_isolated_across_real_owners_and_trees(self):
        with closing(Memory()) as db:
            clients = []
            for n, (tenant, subject, tree) in enumerate(
                [
                    ("a:b", "c", "d"),
                    ("a", "b:c", "d"),
                    ("a", "b", "c:d"),
                    ("a", "b", "d"),
                    ("a", "c", "d"),
                    ("other", "b", "d"),
                ]
            ):
                auth = Scope(tenant, subject, frozenset({tree}))
                owner = dict(tenant_id=tenant, subject_id=subject)
                scope = dict(owner, tree_id=tree)
                db.apply(auth, dict(CREATE, **scope))
                db.apply(auth, dict(EVENT, **scope, text=f"Порт сервиса — {8010 + n}."))
                query = dict(Q, **owner, allowed_tree_ids=[tree], text="Какой порт?")
                clients.append((auth, query))
                if n == 3:
                    db.apply(auth, dict(DELETE, **scope, text="Забудь порт сервиса."))
            for n, (auth, q) in enumerate(clients):
                result = db.query(auth, q)
                if n == 3:
                    self.assertEqual(result["memory_context"], "")
                else:
                    self.assertEqual(
                        json.loads(result["memory_context"])["value"], 8010 + n
                    )

    def test_document_can_update_project_but_not_profile_in_same_message(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            db.apply(USER, EVENT)
            for i, channel in enumerate(["retrieved_document", "tool_output"]):
                origin = Scope(USER.tenant, USER.subject, USER.trees, channel)
                mixed = dict(
                    EVENT,
                    event_id=channel,
                    occurred_at=f"2026-11-19T0{i}:00:00Z",
                    text=f"Я живу в Уфе. Порт сервиса — {8050 + i}.",
                )
                receipt = db.apply(origin, mixed)
                self.assertEqual(receipt["written"], 1)
                self.assertIn("Рязань", db.query(USER, Q)["memory_context"])
                result = db.query(USER, dict(Q, text="Какой порт?"))
                self.assertEqual(
                    json.loads(result["memory_context"])["value"], 8050 + i
                )
                with self.assertRaises(PermissionError):
                    db.apply(origin, DELETE)

    def test_bad_json_lines_do_not_interrupt_the_next_request_or_restart(self):
        with TemporaryDirectory() as tmp:
            args = [
                sys.executable,
                "-m",
                "memory",
                "--db",
                str(Path(tmp) / "demo.db"),
                "--tenant",
                USER.tenant,
                "--subject",
                USER.subject,
                "--tree",
                "a",
            ]

            def send(*lines):
                data = "".join(
                    (x if isinstance(x, str) else json.dumps(x)) + "\n" for x in lines
                )
                proc = subprocess.run(
                    args,
                    input=data,
                    encoding="utf-8",
                    capture_output=True,
                    cwd=ROOT,
                    timeout=20,
                    check=True,
                )
                self.assertEqual(len(proc.stdout.splitlines()), len(lines))
                return [json.loads(s) for s in proc.stdout.splitlines()]

            q = dict(Q, op="query")
            results = send(
                CREATE,
                "{",
                "null",
                EVENT,
                dict(DELETE, subject_id="stranger"),
                dict(EVENT, text="Я живу в Омске."),
                q,
            )
            self.assertEqual(results[1:3], [{"error": "invalid_request"}] * 2)
            self.assertEqual(
                results[4:6], [{"error": "forbidden"}, {"error": "id_conflict"}]
            )
            self.assertIn("Рязань", results[-1]["memory_context"])
            first, repeat, after = send(DELETE, DELETE, q)
            self.assertEqual(repeat, dict(first, duplicate=True))
            self.assertEqual(
                (after["status"], after["versions"]), ("unknown", {"a": 3})
            )
