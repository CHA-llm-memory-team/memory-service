"""Verify the walkthrough against the published run without starting a model."""

import json
import unittest

from experiments.build import OUT
from experiments.evaluate import BUDGET
from experiments.trace import ranks, reader, snapshot
from graph_memory.evidence import context, respond


class TraceTest(unittest.TestCase):
    def test_all_recorded_questions(self):
        run = json.loads((OUT / "v2" / "evaluation.json").read_text())
        graphs = {name: snapshot(name)[0] for name in ("tts", "personal")}
        model = reader()
        for row in run["rows"]:
            if row["method"] != "evidence":
                continue
            with self.subTest(case=row["id"]):
                graph, question = graphs[row["domain"]], row["question"]
                result = respond(graph, question, model, BUDGET)
                self.assertEqual(result, {k: row[k] for k in result})
                changes = list(ranks(graph, question, result))
                self.assertEqual([k for k, _, n in changes if n], result["ranked"])
                ordered = sorted((i, k) for k, i, _ in changes if i is not None)
                before = [k for _, k in ordered]
                self.assertEqual(before, graph.nearest(question, len(graph.facts)))
        self.assertEqual(len(model.used), 40)

    def test_new_question_without_matches(self):
        graph, _ = snapshot("personal")
        question = "Ледокол Х912785?"
        result = context(graph, question, BUDGET)
        self.assertEqual(list(ranks(graph, question, result)), [])
        self.assertEqual(result["context"], "")
        self.assertNotIn("answer", result)
