import json
import tempfile
import threading
import unittest
from pathlib import Path

from graph_memory import Memory
from graph_memory.__main__ import dispatch
from graph_memory.models import Journal
from graph_memory.search import answer, retrieve
from graph_memory.slots import SlotWriter, decode
from tests.test_memory import Script, event


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.model = Script()
        self.writer = SlotWriter(self.model)
        self.m = Memory(":memory:", self.writer)
        self.addCleanup(self.m.close)

    def test_roundtrip(self):
        self.model.queue = [
            "1|Зоя|просит|покраска|Дача|-|-|-\n2|Мирон|вызвался|покраска|Дача|Зоя|1|-",
            "Мирон|1",
        ]
        self.m.append(**event("c2", "Кто займётся покраской дачи?", "Зоя"))
        self.m.append(**event("c3", "Я!", "Мирон"))
        r = dispatch(
            self.m,
            dict(op="ask", **event("u", "Кто вызвался помочь Зое с покраской дачи?")),
        )
        self.assertEqual(r["answer"], "Мирон")
        self.assertEqual(set(r["sources"]), {"c2", "c3"})
        self.assertEqual([x[0] for x in self.model.calls], ["slots", "evidence"])
        self.assertNotIn("c2", self.model.calls[0][1])
        self.assertNotIn("Кто вызвался", self.model.calls[0][1])
        self.assertLessEqual(len(r["context"]), 640)

    def test_local_numbers_and_correction(self):
        self.model.queue = [
            "1|Я|выбрал|мёд|Подарок|-|-|-",
            "1|Я|выбрал|варенье|Подарок|-|-|!K1",
        ]
        for i, t in enumerate(
            ("Я выбрал в подарок мёд.", "Ошибся, я выбрал в подарок варенье.")
        ):
            self.m.append(**event(i, t))
            self.m.flush()
        self.assertEqual(self.m.graph(1).facts["F2.1"].object, "варенье")
        self.assertNotIn("F1.1", self.m.graph().facts)

    def test_duplicate_revision_does_not_close_old(self):
        raw = "1|Я|иду|парк|-|-|-|K1\n2|Я|иду|домой|-|-|-|K1"
        result, issues = decode(raw, {"1": event("a"), "2": event("b")}, {"K1": "F1.1"})
        self.assertTrue(all(x[-1] == "-" for x in json.loads(result)))
        self.assertEqual(len(issues), 2)

    def test_refs_are_scoped(self):
        rows = {"1": event("e"), "2": {**event("h"), "conversation": "other"}}
        result, issues = decode(
            "1|Я|иду|парк|-|-|2|K88\n2|Я|иду|домой|-|-|1|-\n9|Я|придумал|ошибку",
            rows,
            {},
        )
        self.assertEqual([r[0] for r in json.loads(result)], [["e"], ["h"]])
        self.assertIn("replacement K88", issues)
        self.assertIn("source 1", issues)

    def test_date_never_creates_source_links(self):
        rows = {str(i): event("m" + str(i)) for i in range(1, 8)}
        raw = "6|Я|пишу|письмо|-|-|2026-03-05 (N02)|-\n7|Я|пишу|роман|-|-|-|2"
        result, _ = decode(raw, rows, {})
        self.assertEqual([x[0] for x in json.loads(result)], [["m6"], ["m2", "m7"]])

    def test_empty_invalid_is_not_an_empty_flush(self):
        for text in ("", "garbage", "9|Я|иду|в лес"):
            with self.assertRaises(ValueError):
                decode(text, {"1": event(1)}, {})
        result, _ = decode("1|SKIP", {"1": event(1)}, {})
        self.assertEqual(json.loads(result), [])

    def test_unknown_evidence_rejected(self):
        self.model.queue = ["город|3"]
        r = answer(self.m.graph(), "Что известно?", self.writer, "evidence")
        self.assertEqual(r["answer"], "?")
        self.assertEqual(r["invalid"], ["3"])

    def test_failed_batch_control(self):
        self.model.queue = ["не удалось"]
        self.m.append(**event(1, "Сад в Калининграде"))
        with self.assertRaises(ValueError):
            self.m.flush()
        self.assertEqual(self.m.version, 0)
        self.m.quarantine("invalid record")
        g = self.m.graph()
        self.assertEqual(retrieve(g, "Калининград", "graph")["ids"], [])
        self.assertEqual(retrieve(g, "Калининград", "fusion")["ids"], ["1"])

    def test_review_persists_unlinked_rows(self):
        self.model.queue = ["1|Ира|идёт|парк\n2|SKIP\nневерная строка"]
        self.m.append(**event(10))
        self.m.append(**event(11))
        with self.assertRaises(LookupError):
            self.m.review(1)
        self.m.flush()
        self.assertEqual(self.m.review()["unlinked"], ["11"])
        self.assertEqual(self.m.review()["ignored"], ["неверная строка"])
        self.assertEqual(dispatch(self.m, {"op": "review"})["records"], 1)

    def test_schedule(self):
        self.model.queue = ["1|Я|иду|парк"]
        self.m.append(**event(1))
        stop = threading.Event()

        class Ticks:
            count = 0

            def wait(self, _):
                self.count += 1
                if self.count == 3:
                    stop.set()
                return stop.is_set()

        self.m.schedule(1, Ticks())
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(self.m.version, 1)

    def test_log_hashes_all_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "calls.jsonl"
            journal = Journal(p, True)
            journal.generate = lambda *args: {"raw": "?|-", "ms": 1, "tokens": 1}
            self.assertEqual(journal("read", "one"), "?|-")
            replay = Journal(p)
            self.assertEqual(replay("read", "one"), "?|-")
            for kind, text in (("read", "two"), ("slots", "one"), ("evidence", "one")):
                with self.assertRaises(LookupError):
                    replay(kind, text)

    def test_same_message_in_multiple_roles(self):
        self.model.queue = ["1|Рая|купила|чай|чай|-|-|-"]
        self.m.append(**event(1))
        self.m.flush()
        self.assertEqual(self.m.graph().adj["F1.1"]["n:чай"], "object+topic")
