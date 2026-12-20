"""Replay a recorded answer by trace ID or verify every stored public trace offline."""

import argparse
import gzip
import json

from eval.baseline import load_cases, questions, text_sha256
from memory.service import pack, tokens

from .adapters import answer
from .contrast import contrast, decision_scores, decisions, pair_scores
from .report import RESULTS, grade
from .run import execute, score
from .stress import stress


def replay(row, gold):
    result = answer(row["query"], row["memory_context"])
    if any(row[k] != v for k, v in result.items()) or row[
        "exact"
    ] != score.exact_answer(result, gold):
        raise ValueError("client or evaluation mismatch")
    if (
        tokens(row["memory_context"]) != row["token_count"]
        or row["token_count"] > row["query"]["token_budget"]
    ):
        raise ValueError("token mismatch")
    if "qwen" in row:
        q = row["qwen"]
        if q["trace_id"] != row["trace_id"] or grade(q["raw"], gold) != q["grade"]:
            raise ValueError("LLM replay mismatch")


def verify_inputs(split, cases, systems):
    """Rebuild the public service inputs, independently of the stored LLM outputs."""
    rebuilt = {}
    for system in systems:
        for case in cases:
            for row in execute(system, case, 1):
                key = system, row["case_id"], row["question_id"]
                rebuilt[key] = (row["query"], row["memory_context"])
    with gzip.open(RESULTS / f"{split}.jsonl.gz", "rt", encoding="utf-8") as file:
        for row in map(json.loads, file):
            if row["repetition"] != 1 or row["system"] not in systems:
                continue
            key = row["system"], row["case_id"], row["question_id"]
            if rebuilt.pop(key, None) != (row["query"], row["memory_context"]):
                raise ValueError(f"{split} input changed: {key}")
    if rebuilt:
        raise ValueError(f"missing {split} inputs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_id", nargs="?", help="Trace ID or unique prefix")
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Rebuild service contexts from public events",
    )
    args = parser.parse_args()
    matches = 0
    for split, cases in [
        ("dev", load_cases()),
        ("stress", list(stress())),
        ("contrast", list(contrast())),
        ("decisions", list(decisions())),
    ]:
        labels = {(c["id"], qid): g for c in cases for qid, _, _, g in questions(c)}
        seen = set()
        meta = json.loads((RESULTS / f"{split}.json").read_text(encoding="utf-8"))
        if text_sha256(pack(cases).encode()) != meta["cases_digest"]:
            raise ValueError(f"{split} cases changed")
        # The archived contrast run predates the new policy. Its service
        # contexts are covered by the before arm in decisions.
        if args.verify_inputs and split != "contrast":
            systems = ("before", "after") if split == "decisions" else ("service",)
            verify_inputs(split, cases, systems)
            print(f"{split}: {len(labels) * len(systems)} service inputs match.")
        by_system = {s: [] for s in meta["systems"]}
        with gzip.open(RESULTS / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                key = (r["system"], r["repetition"], r["case_id"], r["question_id"])
                if (
                    key in seen
                    or r["system"] not in by_system
                    or not 1 <= r["repetition"] <= meta["repeat"]
                    or key[2:] not in labels
                ):
                    raise ValueError("duplicate or unknown response")
                seen.add(key)
                if split in ("contrast", "decisions"):
                    by_system[r["system"]].append(r)
                if args.trace_id and not r["trace_id"].startswith(args.trace_id):
                    continue
                gold = labels[r["case_id"], r["question_id"]]
                replay(r, gold)
                matches += 1
                if args.trace_id:
                    print(
                        json.dumps(dict(r, expected=gold), ensure_ascii=False, indent=2)
                    )
        if len(seen) != len(labels) * meta["repeat"] * len(meta["systems"]):
            raise ValueError("incomplete traces")
        if split == "contrast":
            for system, rows in by_system.items():
                if pair_scores(rows) != meta["results"][system][0]["contrast"]:
                    raise ValueError("contrast score mismatch")
        if (
            split == "decisions"
            and decision_scores(r for rows in by_system.values() for r in rows)
            != meta["comparison"]
        ):
            raise ValueError("decision score mismatch")
    if args.trace_id and matches != 1:
        raise SystemExit("Trace prefix missing or ambiguous")
    print(f"OK: {matches} traces verified without inference.")


if __name__ == "__main__":
    main()
