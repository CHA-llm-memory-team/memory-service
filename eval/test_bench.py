"""Regression tests for the adapters, the independent grader and the trace format."""

import gzip
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.contrast import SERIES, contrast, decision_scores, decisions, pair_scores
from bench.replay import replay
from bench.report import grade
from bench.run import execute, measure
from bench.selection import ARCHIVE, control, evaluate, sources
from bench.stress import stress
from eval.baseline import load_cases


class Diagnostics(unittest.TestCase):
    def test_selected_sources_respect_authorization_and_reject_duplicates(self):
        query = {
            "tenant_id": "t",
            "subject_id": "u",
            "allowed_tree_ids": ["one"],
            "token_budget": 2048,
        }
        event = {
            "op": "ingest",
            "tenant_id": "t",
            "subject_id": "u",
            "tree_id": "one",
            "event_id": "a",
            "text": "first",
        }
        other = dict(event, subject_id="v", text="private")
        context = '{"tree_id":"one","source_event_ids":["a"]}'
        item = sources([other, event], query, context)
        self.assertEqual(json.loads(item["memory_context"])["text"], "first")
        for unavailable in ([other], [event, event], [dict(event, tree_id="two")]):
            with self.assertRaisesRegex(ValueError, "source"):
                sources(unavailable, query, context)

    def test_control_rejects_changed_prompts_and_missing_answers(self):
        inputs = control()
        with gzip.open(ARCHIVE, "rt", encoding="utf-8") as f:
            results = list(map(json.loads, f))
        with self.assertRaises(ValueError):
            evaluate(*inputs, results[:-1])
        for field in ("prompt_sha256", "context_sha256", "trace_id"):
            altered = [dict(results[0], **{field: "changed"}), *results[1:]]
            with self.assertRaisesRegex(ValueError, "changed"):
                evaluate(*inputs, altered)

    def test_decision_series_are_disjoint_and_balanced(self):
        primary, transfer = [list(contrast(path)) for path in SERIES.values()]

        def attributes(cases):
            return {c["expected"]["required_facts"][0]["attribute"] for c in cases}

        self.assertTrue(attributes(primary).isdisjoint(attributes(transfer)))
        self.assertEqual(len(attributes(transfer)), 6)
        self.assertEqual(len(transfer), 48)
        for update, keep in zip(transfer[::2], transfer[1::2], strict=True):
            self.assertEqual(update["events"][:2], keep["events"][:2])
            self.assertEqual(update["query"], keep["query"])
            self.assertNotEqual(
                update["events"][-1]["text"], keep["events"][-1]["text"]
            )

    def test_decision_summary_tracks_losses_and_rejects_mismatched_runs(self):
        rows = []
        for i, c in enumerate(decisions()):
            for version in ("before", "after"):
                passed = (i == 0 and version == "before") or (
                    i == 1 and version == "after"
                )
                q = dict(
                    model="agent",
                    revision="v1",
                    prompt_sha256="p",
                    seed=0,
                    temperature=0,
                    grade={"values": passed},
                    system=version,
                    case_id=c["id"],
                )
                rows.append(
                    dict(
                        case_id=c["id"],
                        system=version,
                        query=c["query"],
                        exact=passed,
                        memory_context="",
                        qwen=q,
                    )
                )
        metrics = decision_scores(rows)["contrast"]
        self.assertEqual(len(metrics["fixed"]), 1)
        self.assertEqual(len(metrics["regressions"]), 1)
        with self.assertRaises(ValueError):
            decision_scores(rows[1:])
        rows[-1]["qwen"]["prompt_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "settings"):
            decision_scores(rows)

    def test_only_second_message_differs_in_each_pair(self):
        cases = list(contrast())
        self.assertEqual(len({c["id"] for c in cases}), 40)
        for update, keep in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(update["query"], keep["query"])
            self.assertEqual(update["events"][:2], keep["events"][:2])
            self.assertNotEqual(update["events"][2]["text"], keep["events"][2]["text"])
            self.assertEqual(
                dict(update["events"][2], text=""), dict(keep["events"][2], text="")
            )
            for a, b in [(update, keep), (keep, update)]:
                target = str(a["expected"]["required_facts"][0]["value"])
                self.assertIn(target, b["expected"]["forbidden_values"])

    def test_paired_score_rejects_one_sided_success_and_missing_or_duplicate_rows(self):
        def result(key, ok):
            return dict(case_id=key, qwen=dict(grade=dict(values=ok)))

        rows = [
            result("x-change", True),
            result("y-keep", True),
            result("x-keep", False),
            result("y-change", True),
        ]
        self.assertEqual(pair_scores(rows), dict(pairs=2, both=1, change=2, keep=1))
        for broken in ([], rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                pair_scores(broken)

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
