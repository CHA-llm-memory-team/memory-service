import unittest

from experiments.relay_data import Case, manual, question, validate, world
from graph_memory.graph import Fact, Graph, norm
from graph_memory.relay import METHODS, Request, Walker, extract


def graph():
    pairs = [
        ("Порт", "Альфа"),
        ("Альфа", "Центр"),
        ("Центр", "Терминал"),
        ("Терминал", "Склад"),
        ("Город", "Порт"),
        ("Мост", "Холм"),
    ]
    facts = []
    messages = []
    for i, (a, b) in enumerate(pairs):
        key = "x" + str(i)
        text = f"«{b}» получает письма от «{a}»."
        messages.append(
            {
                "id": key,
                "author": "Курьер",
                "date": "2025-01-01",
                "conversation": "a",
                "text": text,
            }
        )
        facts.append(Fact("e" + str(i), [key], a, "письма", b, "-", "-", 1))
    return Graph(facts, messages)


class TestWalks(unittest.TestCase):
    def setUp(self):
        self.graph = graph()
        self.req = Request("Город", "письма", False, 5, "Куда идут письма?")
        self.walker = Walker(self.graph)

    def test_exact_direction_reversible(self):
        forward = self.walker.search(self.req, "directed")
        self.assertEqual(forward["chain"], ["x4", "x0", "x1", "x2", "x3"])
        self.assertEqual(forward["walk"][-1], "склад")
        reverse = Request("Склад", "письма", True, 5, "Откуда письмо?")
        self.assertEqual(
            self.walker.search(reverse, "directed")["chain"], forward["chain"][::-1]
        )

    def test_text_does_not_read_roles(self):
        bare = Walker(Graph([], self.graph.messages.values()))
        for method in ("bm25", "order"):
            self.assertEqual(
                self.walker.search(self.req, method), bare.search(self.req, method)
            )
            self.assertEqual(len(bare.search(self.req, method)["chain"]), 5)
        self.assertEqual(bare.search(self.req, "directed")["walk"], [])

    def test_graph_cannot_jump_over_missing_fact(self):
        rest = [f for f in self.graph.facts.values() if f.id != "e1"]
        idx = Walker(Graph(rest, self.graph.messages.values()))
        for method in ("directed", "indexed_roles", "undirected"):
            trace = idx.search(self.req, method)
            self.assertEqual(trace["chain"], [])
            self.assertNotIn("x2", trace["ids"])
            self.assertEqual(len(trace["frontier"]), 2)

    def test_relation_and_budget(self):
        other = Request("Город", "посылки", False, 5, "Куда?")
        self.assertFalse(self.walker.search(other, "directed")["chain"])
        for method in METHODS:
            result = self.walker.search(self.req, method, budget=61, width=2)
            self.assertLessEqual(len(result["context"]), 61)
            self.assertTrue(all(n <= 2 for n in result["frontier"]))
            self.assertEqual(len(result["chain"]), 5)
            self.assertNotIn("x5", result["ids"])

    def test_bad_parameters(self):
        for kwargs in ({"width": 0}, {"budget": 0}):
            with self.assertRaises(ValueError):
                self.walker.search(self.req, "bm25", **kwargs)
        with self.assertRaises(ValueError):
            self.walker.search(self.req, "oracle")
        with self.assertRaises(ValueError):
            self.walker.search(Request("A", "B", False, 0, "Q"), "directed")

    def test_no_repeated_node(self):
        g, _ = world(1, "ring")
        fact = next(iter(g.facts.values()))
        cycle = Request(fact.subject, fact.relation, False, 200, "?")
        self.assertEqual(Walker(g).search(cycle, "directed")["chain"], [])

    def test_validation_detects_shortcut(self):
        g, sample = manual()
        c = sample[0]
        bad = Case(question(c.req.start, c.req.relation, False, 4), c.path, c.end)
        with self.assertRaises(ValueError):
            validate(g, [bad])
        bypass = Fact("extra", ["z"], c.req.start, "прочее", c.end, "-", "-", 1)
        msg = dict(g.messages["A1"], id="z", text=f"«{c.req.start}» и «{c.end}»")
        changed = Graph([*g.facts.values(), bypass], [*g.messages.values(), msg])
        with self.assertRaisesRegex(ValueError, "shortcut"):
            validate(changed, [c])

    def test_one_call_and_no_invented_endpoints(self):
        calls = []

        def model(kind, prompt):
            calls.append((kind, prompt))
            return "1|Порт|письма|Альфа\n2|Центр|письма|Город\n3|Центр|письма|Терминал\n3|Центр|письма|Терминал"

        rows = list(self.graph.messages.values())[:3]
        facts, bad = extract(rows, ["письма"], model, 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(facts), 1)
        self.assertEqual(bad, ["x1", "x2"])

    def test_every_planted_chain_has_the_advertised_depth(self):
        for shape in ("chain", "ring", "mixed"):
            g, cases = world(42, shape)
            finder = Walker(g)
            self.assertEqual(len(cases), 72)
            for c in cases:
                indexed = finder.search(c.req, "indexed_roles")
                routed = finder.search(c.req, "directed")
                self.assertEqual(routed["chain"], indexed["chain"])
                self.assertEqual(tuple(routed["chain"]), c.path)
                self.assertEqual(routed["walk"][-1], norm(c.end))
                self.assertEqual(len(set(routed["walk"])), c.req.steps + 1)
