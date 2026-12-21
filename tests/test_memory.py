"""Tests for state transitions. The fake model knows nothing about the experiments."""

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_memory import Memory
from graph_memory.graph import parse
from graph_memory.models import Journal
from graph_memory.search import retrieve


def event(i, text="запись", author="Юра"):
    return {
        "id": str(i),
        "author": author,
        "text": text,
        "date": "2026-03-01",
        "conversation": "a",
    }


def fact(i, who="Юра", rel="живёт", value="Самара", topic="-", party="-", old="-"):
    return [[str(i)], who, rel, value, topic, party, old]


class Script:
    def __init__(self):
        self.queue = []
        self.calls = []

    def __call__(self, kind, prompt):
        self.calls.append((kind, prompt))
        raw = self.queue.pop(0)
        if isinstance(raw, Exception):
            raise raw
        return raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.model = Script()
        self.m = Memory(":memory:", self.model)
        self.addCleanup(self.m.close)

    def test_identifiers_keep_digits(self):
        from graph_memory.graph import tokens

        self.assertEqual(
            tokens("Т1 Т2 М0012 М0013 2026"), ["т1", "т2", "м0012", "м0013", "2026"]
        )

    def test_idle_end_and_repeat(self):
        self.assertEqual(self.m.flush(), 0)
        self.assertTrue(self.m.append(**event(1)))
        self.assertFalse(self.m.append(**event(1)))
        with self.assertRaises(ValueError):
            self.m.append(**event(1, "изменено"))
        self.assertEqual(self.model.calls, [])
        self.model.queue = [[fact(1)]]
        self.assertEqual(self.m.flush(), 1)
        self.assertEqual(self.m.flush(), 1)
        self.assertEqual(len(self.model.calls), 1)
        self.assertEqual(self.m.graph().facts["F1.1"].object, "Самара")

    def test_mixed_question_and_next_turn(self):
        self.m.append(**event("a", "Живу в Самаре"))
        self.model.queue = [
            [fact("a")],
            "Самара|a",
            [fact("q", value="Омск", old="F1.1")],
            "Омск|q",
        ]
        q = event("q", "Юра переехал в Омск. Где жил раньше?")
        r = self.m.ask(**q, method="graph")
        self.assertEqual(self.m.ask(**q, method="graph"), r)
        self.assertNotIn("Омск", self.model.calls[0][1])
        self.assertIn("Омск", self.model.calls[1][1])
        self.assertEqual(r["answer"], "Самара")
        self.assertNotIn("q", self.m.graph().messages)
        r = self.m.ask(**event("next", "Где живёт Юра?"), method="graph")
        self.assertEqual(r["answer"], "Омск")
        self.assertEqual(
            [x[0] for x in self.model.calls], ["write", "read", "write", "read"]
        )
        self.assertIn("Омск", self.model.calls[2][1])
        self.assertNotIn("Где живёт", self.model.calls[2][1])
        self.assertEqual(set(self.m.graph(1).facts), {"F1.1"})
        self.assertEqual(set(self.m.graph(2).facts), {"F2.1"})

    def test_no_assumption(self):
        self.model.queue = ["?|-", [], "?|-"]
        self.m.ask(**event(1, "А если я перееду в Омск?"), method="graph")
        self.m.ask(**event(2, "Где я живу?"), method="graph")
        self.assertEqual(self.m.graph().facts, {})
        self.assertEqual([x[0] for x in self.model.calls], ["read", "write", "read"])

    def test_correct_in_place_and_local_dependents(self):
        self.m.append(**event(1, "Кирилл отдаст план Диме в мае."))
        self.m.append(**event(2, "Наташа сдаёт отчёт в июле."))
        self.model.queue = [
            [
                fact(1, "Кирилл", "пообещал", "план", "Поход", "Дима"),
                fact(1, "Кирилл", "срок", "май", "Поход", "Дима"),
                fact(2, "Наташа", "срок", "июль", "Форум"),
            ],
            [
                fact(3, "Кирилл", "пообещал", "план", "Поход", "Федя", "!F1.1"),
                fact(3, "Кирилл", "срок", "май", "Поход", "Федя", "!F1.2"),
            ],
        ]
        self.m.flush()
        self.m.append(
            **event(3, "Кирилл уточнил, план похода и майский срок для Феди.")
        )
        self.m.flush()
        g = self.m.graph(1)
        self.assertEqual(set(g.facts), {"F1.3", "F2.1", "F2.2"})
        self.assertEqual(g.facts["F1.3"].object, "июль")
        self.assertEqual(g.facts["F2.1"].sources, ["1", "3"])
        self.assertNotIn("n:дима", g.labels)
        self.assertIn("F1.2", self.model.calls[-1][1])

    def test_reject_entire_bad_batch(self):
        for raw in (
            "",
            "broken",
            "{}",
            [fact(17)],
            [fact(1), fact(1, old="F9")],
            [[[], "а", "б", "-", "-", "-", "-"]],
        ):
            with self.assertRaises((ValueError, TypeError)):
                parse(
                    raw if isinstance(raw, str) else json.dumps(raw), [event(1)], [], 1
                )

    def test_rollback_and_retry(self):
        self.m.append(**event(1))
        self.model.queue = [[fact("missing")], [fact(1)]]
        with self.assertRaises(ValueError):
            self.m.ask(**event("q", "Где Юра?"))
        self.assertEqual(self.m.version, 0)
        self.assertFalse(self.m.graph().facts)
        self.assertEqual(self.m.flush(), 1)
        self.assertEqual([x[0] for x in self.model.calls], ["write", "write"])

    def test_read_failure_retains_write(self):
        self.m.append(**event(1))
        self.model.queue = [[fact(1)], RuntimeError("timeout"), "Самара|1"]
        q = event(2, "Где Юра?")
        with self.assertRaises(RuntimeError):
            self.m.ask(**q, method="graph")
        self.assertEqual(self.m.version, 1)
        self.assertEqual(self.m.ask(**q, method="graph")["answer"], "Самара")
        self.assertEqual([x[0] for x in self.model.calls], ["write", "read", "read"])

    def test_unknown_reference(self):
        self.model.queue = ["Бирма|404"]
        r = self.m.ask(**event("c", "Где я?"))
        self.assertEqual(r["answer"], "?")
        self.assertEqual(r["invalid"], ["404"])

    def test_disk_isolation(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "one"
            a = Memory(p, self.model)
            a.append(**event("o"))
            a.close()
            self.model.queue = [[fact("o")]]
            a = Memory(p, self.model)
            a.flush()
            a.close()
            for name, count in (("one", 1), ("two", 0)):
                a = Memory(Path(d) / name, self.model)
                self.assertEqual(len(a.graph().facts), count)
                a.close()

    def test_limit_and_multi_anchor(self):
        self.m.append(**event(1, "Нужна помощь с мачтой в проекте «Бриг».", "Алла"))
        self.m.append(**event(2, "Я помогу.", "Иван"))
        self.model.queue = [
            [
                fact(1, "Алла", "просит", "мачта", "Бриг"),
                [["1", "2"], "Иван", "обещает", "мачта", "Бриг", "Алла", "-"],
            ]
        ]
        self.m.flush()
        g = self.m.graph()
        r = retrieve(g, "Кто обещает помощь Алле в проекте Бриг?")
        self.assertIn("n:алла", r["anchors"])
        self.assertIn("n:бриг", r["anchors"])
        self.assertTrue(r["paths"])
        self.assertEqual(r["ids"], ["1", "2"])
        for method in ("graph", "path", "recent", "bm25"):
            for limit in (1, 35, 90, 120):
                self.assertLessEqual(
                    len(retrieve(g, "Алла Бриг", method, limit)["context"]), limit
                )

    def test_timer_and_question_serialized(self):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def slow(kind, prompt):
            calls.append(kind)
            if kind == "write":
                started.set()
                if not release.wait(5):
                    raise TimeoutError()
                return json.dumps([fact(1)])
            return "Самара|1"

        self.m.model = slow
        self.m.append(**event(1))
        with ThreadPoolExecutor(2) as pool:
            flush = pool.submit(self.m.flush)
            self.assertTrue(started.wait(5))
            ask = pool.submit(self.m.ask, **event("x", "Где Юра?"), method="graph")
            release.set()
            self.assertEqual(flush.result(), 1)
            self.assertEqual(ask.result()["version"], 1)
        self.assertEqual(calls, ["write", "read"])

    def test_journal_rejects_unseen(self):
        with TemporaryDirectory() as d:
            j = Journal(Path(d) / "j")
            with self.assertRaises(LookupError):
                j("read", "неизвестный ввод")
