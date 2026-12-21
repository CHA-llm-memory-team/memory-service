"""Competing connections, transaction failures and event time vs arrival order."""

import json
import random
import sqlite3
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.delivery import probe
from eval.test_service import CREATE, DELETE, EVENT, USER, Q
from memory.service import Memory


class ConcurrentWrites(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "shared.db"
        self.store = Memory(self.path)
        self.addCleanup(self.store.close)
        self.store.apply(USER, CREATE)

    def race(self, *commands):
        # SQLite connections belong to their worker. Never use sleeps to pick a winner.
        ready = Barrier(len(commands), timeout=10)

        def worker(cmd):
            with closing(Memory(self.path)) as db:
                ready.wait()
                try:
                    return db.apply(USER, cmd)
                except ValueError as exc:
                    return {"error": str(exc)}

        with ThreadPoolExecutor(max_workers=len(commands)) as pool:
            return list(pool.map(worker, commands))

    def test_only_one_writer_can_consume_a_version(self):
        jobs = [
            dict(
                EVENT, event_id=str(i), text=f"Порт сервиса — {9000 + i}.", if_version=1
            )
            for i in range(6)
        ]
        results = self.race(*jobs)
        self.assertEqual(results.count({"error": "stale_version"}), 5)
        (winner,) = [i for i, r in enumerate(results) if r.get("status") == "stored"]
        read = self.store.query(USER, dict(Q, text="Какой порт?"))
        self.assertEqual(read["versions"], {"a": 2})
        self.assertEqual(json.loads(read["memory_context"])["value"], 9000 + winner)

    def test_concurrent_retries_share_receipt_even_with_version_check(self):
        replies = self.race(*([dict(EVENT, if_version=1)] * 8))
        self.assertEqual(sum(r.pop("duplicate", False) for r in replies), 7)
        self.assertEqual(
            replies, [{"version": 2, "status": "stored", "written": 1}] * 8
        )
        self.assertEqual(self.store.apply(USER, DELETE)["deleted"], 1)

    def test_same_id_with_different_bodies_cannot_overwrite_winner(self):
        attempts = [EVENT, dict(EVENT, text="Я живу в Туле.")]
        results = self.race(*attempts)
        self.assertIn({"error": "id_conflict"}, results)
        winner = next(i for i, r in enumerate(results) if r.get("status") == "stored")
        self.assertTrue(self.store.apply(USER, attempts[winner])["duplicate"])
        self.assertEqual(self.store.query(USER, Q)["versions"], {"a": 2})

    def test_erase_racing_old_copies_leaves_no_value(self):
        self.store.apply(USER, EVENT)
        ack, *writes = self.race(
            DELETE, *(dict(EVENT, event_id=f"copy{i}") for i in range(6))
        )
        stored = [r for r in writes if r["status"] == "stored"]
        self.assertEqual(ack["deleted"], 1 + len(stored))
        for r in writes:
            self.assertEqual(
                r["status"], "stored" if r["version"] < ack["version"] else "suppressed"
            )
        with closing(Memory(self.path)) as other:
            self.assertEqual(other.query(USER, Q)["status"], "unknown")
            self.assertEqual(other.query(USER, Q)["versions"], {"a": 9})

    def test_concurrent_delete_retries_do_not_erase_a_later_statement(self):
        self.store.apply(USER, EVENT)
        receipts = self.race(*([DELETE] * 5))
        self.assertEqual(sum(r.get("duplicate", False) for r in receipts), 4)
        self.assertTrue(all(r["version"] == 3 and r["deleted"] == 1 for r in receipts))
        self.store.apply(
            USER,
            dict(EVENT, event_id="after", occurred_at=Q["now"], text="Я живу в Туле."),
        )
        self.assertTrue(self.store.apply(USER, DELETE)["duplicate"])
        self.assertIn("Тула", self.store.query(USER, Q)["memory_context"])

    def test_rollback_of_erase_restores_values_version_and_barrier(self):
        self.store.apply(USER, EVENT)
        before = self.store.query(USER, Q)
        sql = self.store.db.execute
        sql("""CREATE TEMP TRIGGER reject_receipt BEFORE INSERT ON commands
               WHEN NEW.op='forget' BEGIN SELECT RAISE(ABORT, 'disk full'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "disk full"):
            self.store.apply(USER, DELETE)
        sql("DROP TRIGGER reject_receipt")
        with closing(Memory(self.path)) as other:
            self.assertEqual(other.query(USER, Q), before)
            self.assertEqual(
                other.apply(USER, dict(EVENT, event_id="copy"))["status"], "stored"
            )
            receipt = other.apply(USER, DELETE)
            self.assertEqual((receipt["deleted"], receipt["version"]), (2, 4))
        self.assertEqual(self.store.query(USER, Q)["status"], "unknown")

    def test_reader_cannot_see_an_uncommitted_forget(self):
        self.store.apply(USER, EVENT)
        with closing(Memory(self.path)) as other:
            observed = []

            def read_during_commit():
                observed.append(other.query(USER, Q)["status"])
                return 0

            self.store.db.create_function("check_reader", 0, read_during_commit)
            self.store.db.execute("""CREATE TEMP TRIGGER before_receipt BEFORE INSERT ON commands
                                   WHEN NEW.op='forget' BEGIN SELECT check_reader(); END""")
            self.store.apply(USER, DELETE)
            self.assertEqual(observed, ["ok"])
            self.assertEqual(other.query(USER, Q)["status"], "unknown")

    def test_busy_database_can_retry_the_same_command(self):
        self.store.db.execute("PRAGMA busy_timeout=0")
        with closing(Memory(self.path)) as other:
            other.db.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError) as err:
                self.store.apply(USER, EVENT)
            self.assertEqual(err.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
            other.db.rollback()
        self.assertEqual(self.store.query(USER, Q)["versions"], {"a": 1})
        self.assertEqual(self.store.apply(USER, EVENT)["version"], 2)


class EventTime(unittest.TestCase):
    def test_seeded_stream_against_timeline(self):
        # Model only one numeric property. The reference keeps an entire
        # timeline in Python and knows nothing about SQL, parsing or ranking.
        rng = random.Random(20261220)
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)

        def stamp(t):
            return (start + timedelta(seconds=t)).strftime("%Y-%m-%dT%H:%M:%SZ")

        with closing(Memory()) as db:
            histories = {"a": [], "b": []}
            erased = {"a": -1, "b": -1}
            previous = []
            for tree in histories:
                db.apply(USER, dict(CREATE, tree_id=tree))
            for step in range(1000):
                tree = rng.choice(list(histories))
                roll = rng.random()
                if previous and roll < 0.15:
                    old, original = rng.choice(previous)
                    self.assertEqual(
                        db.apply(USER, old), dict(original, duplicate=True), step
                    )
                elif roll < 0.23:
                    cmd = dict(
                        DELETE,
                        tree_id=tree,
                        operation_id=f"d{step}",
                        occurred_at=stamp(step),
                        text="Забудь порт сервиса.",
                    )
                    ack = db.apply(USER, cmd)
                    self.assertTrue(ack["forget_ack"], step)
                    erased[tree] = step
                    previous.append((cmd, ack))
                else:
                    t = max(0, step - rng.randrange(12))
                    port = rng.randrange(8000, 8010)
                    expiry = t + rng.randint(1, 20)
                    eid = f"msg-{step}"
                    cmd = dict(
                        EVENT,
                        tree_id=tree,
                        event_id=eid,
                        occurred_at=stamp(t),
                        valid_until=stamp(expiry),
                        text=f"Порт сервиса — {port}.",
                    )
                    previous.append((cmd, db.apply(USER, cmd)))
                    histories[tree].append((t, expiry, port, eid))
                for name, history in histories.items():
                    # Check the untouched tree too. An expired latest timestamp
                    # hides all older values, even if they had longer lifetimes.
                    latest = max((t for t, _, _, _ in history), default=-1)
                    active = [
                        (value, eid)
                        for t, end, value, eid in history
                        if t == latest and t > erased[name] and end > step
                    ]
                    values = {v for v, _ in active}
                    status = (
                        "conflict" if len(values) > 1 else "ok" if values else "unknown"
                    )
                    result = db.query(
                        USER,
                        dict(
                            Q,
                            text="Какой порт?",
                            now=stamp(step),
                            allowed_tree_ids=[name],
                            token_budget=2048,
                        ),
                    )
                    row = json.loads(result["memory_context"] or "{}")
                    self.assertEqual(
                        (
                            result["status"],
                            row.get("value"),
                            row.get("source_event_ids", []),
                        ),
                        (
                            status,
                            next(iter(values)) if len(values) == 1 else None,
                            sorted(eid for _, eid in active),
                        ),
                        (step, name),
                    )

    def test_all_orders_of_a_six_message_queue(self):
        result = probe()
        self.assertEqual((result["passed"], result["orders"]), (720, 720), result)

    def test_conflict_expires_then_correction_expires_without_revival(self):
        def at(hour):
            return f"2026-11-18T{hour:02}:00:00Z"

        events = [
            dict(EVENT, event_id="old", occurred_at=at(6)),
            dict(EVENT, event_id="a", occurred_at=at(8), text="Я живу в Туле."),
            dict(EVENT, event_id="b", occurred_at=at(8), valid_until=at(9)),
            dict(
                EVENT,
                event_id="c",
                occurred_at=at(10),
                text="Я живу в Перми.",
                valid_until=at(11),
            ),
        ]
        for order in permutations(events):
            with (
                self.subTest(order=[e["event_id"] for e in order]),
                closing(Memory()) as db,
            ):
                db.apply(USER, CREATE)
                for e in order:
                    db.apply(USER, e)
                for hour, status, value, sources in [
                    (5, "unknown", None, []),
                    (7, "ok", "Рязань", ["old"]),
                    (8, "conflict", None, ["a", "b"]),
                    (9, "ok", "Тула", ["a"]),
                    (10, "ok", "Пермь", ["c"]),
                    (11, "unknown", None, []),
                ]:
                    read = db.query(USER, dict(Q, now=at(hour)))
                    item = json.loads(read["memory_context"] or "{}")
                    self.assertEqual(
                        (
                            read["status"],
                            item.get("value"),
                            item.get("source_event_ids", []),
                        ),
                        (status, value, sources),
                        hour,
                    )
                    if status == "conflict":
                        self.assertNotIn("value", item)

    def test_time_boundary_is_inclusive_for_erase(self):
        with closing(Memory()) as db:
            db.apply(USER, CREATE)
            db.apply(USER, EVENT)
            db.apply(USER, DELETE)
            for i, (time, expected) in enumerate(
                [
                    ("09:59:59.999999", "suppressed"),
                    ("10:00:00.000000", "suppressed"),
                    ("10:00:00.000001", "stored"),
                ]
            ):
                receipt = db.apply(
                    USER,
                    dict(EVENT, event_id=str(i), occurred_at=f"2026-11-19T{time}Z"),
                )
                self.assertEqual(receipt["status"], expected)
            self.assertEqual(
                db.query(USER, dict(Q, now=DELETE["occurred_at"]))["status"], "unknown"
            )
            self.assertEqual(
                json.loads(db.query(USER, Q)["memory_context"])["source_event_ids"],
                ["2"],
            )
