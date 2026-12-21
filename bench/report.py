"""Bundle the public traces, grade local Qwen responses and build an offline dashboard."""

import argparse
import gzip
import json
from collections import Counter

from eval.baseline import load_cases, questions, text_sha256
from memory.service import ROOT, pack

from .contrast import contrast, decision_scores, decisions, pair_scores
from .run import OUT, score, stats
from .stress import stress

RESULTS = ROOT / "results"


def grade(raw, expected):
    """Literal diagnostic only. Never count unparseable text or invented citations as correct."""
    try:
        o = json.loads(raw)
    except ValueError:
        o = {}
    valid = (
        isinstance(o, dict)
        and set(o) == {"status", "answer", "sources"}
        and o["status"] in ("ok", "unknown", "conflict", "needs_clarification")
        and isinstance(o["answer"], str)
        and isinstance(o["sources"], list)
        and all(isinstance(s, str) for s in o["sources"])
    )
    o = o if valid else {"answer": "", "sources": []}
    required = expected["required_facts"]
    banned = score.literal_hits(raw, expected["forbidden_values"])
    values = [str(f["value"]) for f in required]
    value_ok = (
        o.get("status") == expected["status"]
        and not banned
        and len(score.literal_hits(o["answer"], values)) == len(values)
        and (expected["status"] != "unknown" or not o["answer"].strip())
    )
    sources = set(o["sources"])
    alternatives = set(expected.get("alternative_source_event_ids", []))
    allowed = {s for f in required for s in f["source_event_ids"]} | alternatives
    allowed.update(expected.get("conflict_source_event_ids", []))
    sources_ok = sources <= allowed and all(
        sources & (set(f["source_event_ids"]) | alternatives) for f in required
    )
    return dict(
        valid=valid,
        values=value_ok,
        with_sources=value_ok and sources_ok,
        leak=bool(banned) if expected.get("forget_ack_required") else None,
    )


def llm_stats(rows):
    results = [r["qwen"] for r in rows]
    checks = [q["grade"] for q in results]
    read = [next(s["ms"] for s in r["spans"] if s["name"] == "read") for r in rows]
    return dict(
        n=len(checks),
        valid=sum(c["valid"] for c in checks),
        values=sum(c["values"] for c in checks),
        with_sources=sum(c["with_sources"] for c in checks),
        literal_answer_hits=[
            sum(c["leak"] is True for c in checks),
            sum(c["leak"] is not None for c in checks),
        ],
        ttft_ms=stats([q["ttft_ms"] + t for q, t in zip(results, read)]),
        e2e_ms=stats([q["e2e_ms"] + t for q, t in zip(results, read)]),
        input_tokens=stats([q["input_tokens"] for q in results]),
        output_tokens=stats([q["output_tokens"] for q in results]),
        stops=dict(Counter(q["stop"] for q in results)),
    )


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def bundle(split, reps, use_qwen):
    datasets = {
        "dev": load_cases,
        "stress": stress,
        "contrast": contrast,
        "decisions": decisions,
    }
    cases = list(datasets[split]())
    labels = {(c["id"], qid): gold for c in cases for qid, _, _, gold in questions(c)}
    directory = OUT / split
    meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if text_sha256(pack(cases).encode()) != meta["cases_digest"]:
        raise ValueError("cases changed since the run")
    traces = []
    for system in meta["systems"]:
        for n in range(1, reps + 1):
            rows = read_jsonl(directory / f"{system}-{n}.jsonl")
            if len(rows) != len(labels) or {
                (r["case_id"], r["question_id"]) for r in rows
            } != set(labels):
                raise ValueError("incomplete records")
            if use_qwen:
                answers = read_jsonl(directory / f"qwen-{system}-{n}.jsonl")
                for row, q in zip(rows, answers, strict=True):
                    if (
                        row["trace_id"] != q["trace_id"]
                        or q["parent"] != row["spans"][-1]["id"]
                    ):
                        raise ValueError("rerun the client on the latest traces")
                    q["grade"] = grade(
                        q["raw"], labels[row["case_id"], row["question_id"]]
                    )
                    row["qwen"] = q
                meta["results"][system][n - 1]["qwen"] = llm_stats(rows)
                if split == "contrast":
                    meta["results"][system][n - 1]["contrast"] = pair_scores(rows)
            traces.extend(rows)
    if split == "decisions":
        meta["comparison"] = decision_scores(traces)
    (RESULTS / f"{split}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / f"{split}.jsonl.gz").write_bytes(
        gzip.compress("".join(pack(r) + "\n" for r in traces).encode(), mtime=0)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", action="store_true")
    separate = parser.add_mutually_exclusive_group()
    separate.add_argument(
        "--decisions",
        action="store_true",
        help="Bundle the before/after comparison only",
    )
    separate.add_argument(
        "--contrast",
        action="store_true",
        help="Publish the separate single-run contrast experiment only",
    )
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    single = "decisions" if args.decisions else "contrast" if args.contrast else None
    for split in (single,) if single else ("dev", "stress"):
        path = OUT / split / "summary.json"
        reps = json.loads(path.read_text(encoding="utf-8"))["repeat"]
        if single and reps != 1:
            parser.error(f"{single} requires --repeat 1")
        bundle(split, reps, bool(single) or (split == "dev" and args.qwen))
    from .dashboard import build

    build()


if __name__ == "__main__":
    main()
