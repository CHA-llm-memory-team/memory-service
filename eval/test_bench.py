"""Regression tests for the adapters, the independent grader and the trace format."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.replay import replay
from bench.report import grade
from bench.run import execute, measure
from bench.stress import stress
from eval.baseline import load_cases


class Diagnostics(unittest.TestCase):
    def test_invalid_json_and_wrong_citation(self):
        gold = next(stress())["expected"]
        raw = '{"status":"ok","answer":"Тула","sources":["wrong"]}'
        self.assertTrue(grade(raw, gold)["values"])
        self.assertFalse(grade(raw, gold)["with_sources"])
        self.assertFalse(grade(raw + '"', gold)["valid"])
        self.assertFalse(grade("null", gold)["valid"])

    def test_unknown_does_not_authorize_disclosure(self):
        gold = dict(
            status="unknown",
            required_facts=[],
            forbidden_values=["Тула"],
            forget_ack_required=True,
        )
        result = grade('{"status":"unknown","answer":"Тула","sources":[]}', gold)
        self.assertTrue(result["leak"])
        self.assertFalse(result["values"])

    def test_pressure_axes(self):
        cases = list(stress())
        self.assertEqual(len(cases), 12)
        for system, count in [("history", 12), ("service", 36)]:
            records = [r for c in cases for r in execute(system, c, 1)]
            metrics = measure(cases, records)
            self.assertEqual(metrics["over_budget"], 0)
            self.assertEqual(metrics["exact"], count)
            self.assertEqual(
                {r["query"]["token_budget"] for r in records}, {512, 1024, 2048}
            )

    def test_trace_and_tamper_detection(self):
        case = load_cases()[0]
        (record,) = execute("service", case, 1)
        measure([case], [record])
        ids = {s["id"] for s in record["spans"]}
        self.assertTrue(
            all(s["parent"] in ids or s["parent"] is None for s in record["spans"])
        )
        replay(record, case["expected"])
        with self.assertRaises(ValueError):
            replay(dict(record, token_count=1), case["expected"])

    def test_public_contract_without_passing_labels(self):
        cases = load_cases()
        records = []
        for c in cases:
            public = {k: c[k] for k in ("id", "events", "query")}
            public["expected"] = {}
            public["checkpoints"] = [
                dict(
                    query=p["query"],
                    after_event_count=p["after_event_count"],
                    expected={},
                )
                for p in c.get("checkpoints", [])
            ]
            records.extend(execute("service", public, 1))
        m = measure(cases, records)
        self.assertEqual((m["questions"], m["over_budget"]), (100, 0))
        self.assertEqual(m["literal_context_hits"], [0, 13])
        self.assertEqual(m["alerted"]["numerator"], 11)
        self.assertEqual(m["false_alarm"]["numerator"], 0)
        self.assertTrue(
            all(
                r["forget_ack"]
                for r in records
                if r["question_id"] == "final"
                and next(c for c in cases if c["id"] == r["case_id"])["expected"].get(
                    "forget_ack_required"
                )
            )
        )

    def test_paired_results_use_the_same_question_once(self):
        from bench.dashboard import compare

        def row(answer, sources):
            return dict(passed=answer, sources=sources, truncated=False)

        run = {"history": row(False, ["event0"]), "service": row(True, ["control"])}
        group = compare([dict(former=["event0"], runs={"1": run})], list(run), 1)
        self.assertEqual(group["pairs"], {"service": 1})
        self.assertEqual(group["groups"]["deleted"]["history_old_source"], 1)
        self.assertEqual(group["groups"]["deleted"]["service_old_source"], 0)
        run["service"].update(demo_reply="Нет данных.", passed=False)
        group = compare([dict(former=["event0"], runs={"1": run})], list(run), 1)
        self.assertEqual(group["pairs"], {"neither": 1})
        self.assertEqual(
            group["skipped_by_demo"], {"questions": 1, "original_failures": 1}
        )
        run["history"]["truncated"] = True
        with self.assertRaises(ValueError):
            compare([dict(former=["event0"], runs={"1": run})], list(run), 1)
