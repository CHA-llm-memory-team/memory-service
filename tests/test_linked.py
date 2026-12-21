import unittest

from graph_memory.citations import pack, read
from graph_memory.graph import Fact, Graph, Index, tokens
from graph_memory.linked import LinkedIndex, fragments
from graph_memory.search import answer, retrieve


def message(i, text, author="Инга", thread="a"):
    return {
        "id": i,
        "conversation": thread,
        "author": author,
        "date": "2026-03-03",
        "text": text,
    }


class LinkedTest(unittest.TestCase):
    def test_short_answer_in_same_conversation(self):
        rows = [
            message("a", "Кто переведёт инструкцию?"),
            message("b", "Я!", "Леонид"),
            message("c", "Да!", "Петя", "b"),
        ]
        g = Graph([], rows)
        trace = retrieve(g, "инструкцию", "linked")
        self.assertEqual(trace["ids"], ["a", "b"])
        self.assertEqual(trace["bridges"]["b"], ["a", "reply", "b"])
        self.assertEqual(retrieve(g, "инструкцию", "lexical")["ids"], ["a"])

    def test_rare_link_bridges_two_conversations(self):
        rows = [
            message("a", "Школа рисования находится в корпусе «Сосна»."),
            message("b", "Сосна закрывается в восемь.", thread="b"),
        ]
        facts = [
            Fact("f1", ["a"], "Школа", "в", "Сосна", "-", "-", 1),
            Fact("f2", ["b"], "Сосна", "закрывается", "20:00", "-", "-", 2),
        ]
        idx = LinkedIndex(Graph(facts, rows))
        self.assertEqual(idx.search("рисования", "expanded")["ids"], ["a"])
        self.assertEqual(idx.search("рисования", "linked")["ids"], ["a", "b"])
        self.assertEqual(
            idx.search("рисования")["bridges"]["b"], ["f1", "n:сосна", "f2"]
        )

    def test_num_tokens_and_generator(self):
        self.assertNotIn("A301".lower(), set(fragments("A3012")))
        index = Index(["S201", "S2011"], fragments)
        self.assertEqual(list(index.scores("s2011")), [1])
        self.assertGreater(len(tokens("тренировка")), 0)

    def test_local_numbers_count_even_after_ten(self):
        ids = [f"a{i}" for i in range(13)]
        g = Graph([], [message(i, "Дело") for i in ids])
        size = len(pack(g, ids, 10000)["context"])
        self.assertEqual(len(pack(g, ids, size - 1)["ids"]), 12)
        self.assertEqual(pack(g, reversed(ids), size)["ids"], ids)
        self.assertEqual(pack(g, ids + ids, size)["ids"], ids)
        self.assertEqual(pack(g, ids, 1)["context"], "")
        with self.assertRaises(ValueError):
            pack(g, ids, 0)

    def test_citations_checked_one_call(self):
        g = Graph([], [message("xx", "Семен принял заказ.")])
        calls = []

        def model(kind, prompt):
            calls.append((kind, prompt))
            return "Семен|1,4"

        item = answer(g, "заказ", model, method="linked")
        self.assertEqual(item["answer"], "?")
        self.assertEqual(item["sources"], [])
        self.assertEqual(item["invalid"], ["4"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "cite")

    def test_equal_reader_on_equal_context(self):
        g = Graph([], [message("CID", "Новый ученик Арсений.")])
        calls = []

        def model(kind, prompt):
            calls.append((kind, prompt))
            return "Арсений|1,1"

        for method in ("linked", "expanded", "lexical"):
            out = answer(g, "ученик", model, method)
            self.assertEqual(out["sources"], ["CID"])
        self.assertEqual(len(set(calls)), 1)
        self.assertNotIn("CID", calls[0][1])

    def test_empty_or_malformed_citations(self):
        for raw in ["город", "город|0", "город|1,2", "город|1|1", "?|1", "|1"]:
            with self.subTest(raw=raw):
                out = read(
                    "?",
                    {"context": "[1] цитата", "ids": ["x"]},
                    lambda *_, response=raw: response,
                    "linked",
                )
                self.assertEqual(out["sources"], [])
                self.assertEqual(out["answer"], "?")

    def test_unlinked_source_remains_retrievable(self):
        g = Graph([], [message("m", "Отмена регистрации.")])
        for method in ("linked", "expanded", "lexical"):
            self.assertEqual(retrieve(g, "регистрация", method)["ids"], ["m"])
            self.assertEqual(retrieve(g, "", method)["ids"], [])

    def test_limit_applies_before_chronological_sort(self):
        rows = [message("early", "Сад и цветы"), message("late", "Школа рисования")]
        idx = LinkedIndex(Graph([], rows))
        for mode in ("linked", "expanded", "lexical"):
            self.assertEqual(
                idx.search("школа рисования сад", mode, top_k=1)["ids"], ["late"]
            )
            self.assertEqual(idx.search("сад", mode, top_k=0)["ids"], [])
