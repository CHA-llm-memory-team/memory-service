"""Run from repository root with python -m bench.run. No network after tokenizer setup."""

import argparse
import json
import platform
import sys
import time
from collections import Counter
from functools import partial

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from eval.baseline import load_cases, questions, text_sha256
from memory.language import extract_v1
from memory.service import ENC, ROOT, pack, tokens

from .adapters import SYSTEMS, Service, answer
from .contrast import contrast, decisions
from .stress import stress

sys.path.insert(0, str(ROOT / "eval"))  # Frozen scorer imports baseline as a script.
import score  # noqa: E402

sys.path.pop(0)

sink = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(sink))
trace = provider.get_tracer("agent-memory", "1")
OUT = ROOT / "eval/runs"


def span_row(s):
    return dict(
        name=s.name,
        id=f"{s.context.span_id:016x}",
        parent=f"{s.parent.span_id:016x}" if s.parent else None,
        ms=round((s.end_time - s.start_time) / 1e6, 5),
        **s.attributes,
    )


DECISION_CLIENTS = {"before": partial(Service, extractor=extract_v1), "after": Service}


def execute(system, case, rep):
    store = (DECISION_CLIENTS.get(system) or SYSTEMS[system])()
    seen = 0
    alerts = []
    ack = False
    try:
        for qid, stop, q, _ in questions(case):
            if not seen <= stop <= 1024:
                raise ValueError("step_limit_or_unordered_checkpoints")
            sink.clear()
            with trace.start_as_current_span("request") as root:
                tid = f"{root.get_span_context().trace_id:032x}"
                root.set_attributes(
                    dict(
                        system=system,
                        case=case["id"],
                        question=qid,
                        repetition=rep,
                        budget=q["token_budget"],
                        cost_usd=0.0,
                    )
                )
                with trace.start_as_current_span("apply") as batch:
                    statuses = Counter()
                    for event in case["events"][seen:stop]:
                        with trace.start_as_current_span(event["op"]) as span:
                            span.set_attributes(
                                dict(step=seen, source=event["source_id"])
                            )
                            receipt = store.write(event)
                            statuses[receipt["status"]] += 1
                            span.set_attributes(
                                {k: v for k, v in receipt.items() if k != "alert"}
                            )
                            if "alert" in receipt:
                                alerts.append(receipt["alert"])
                                span.set_attribute("reason", receipt["alert"]["reason"])
                            if "forget_ack" in receipt:
                                ack = receipt["forget_ack"]
                            seen += 1
                    batch.set_attribute("effects", pack(statuses))
                with trace.start_as_current_span("read") as read:
                    memory = store.read(q)
                    blob = memory["memory_context"]
                    ids = []
                    for line in blob.splitlines():
                        entry = json.loads(line)
                        ids.extend(
                            entry.get(
                                "source_event_ids",
                                [entry.get("event_id", entry.get("operation_id"))],
                            )
                        )
                    ids = [i for i in ids if i is not None]
                    read.set_attributes(
                        dict(
                            tokens=memory["token_count"],
                            truncated=memory["truncated"],
                            sources=ids,
                            query_tokens=tokens(q["text"]),
                            status=memory.get("status", "raw"),
                            versions=pack(memory.get("versions", {})),
                            candidates=memory.get("candidates", len(ids)),
                            input_events=stop,
                        )
                    )
                with trace.start_as_current_span("client") as client:
                    result = answer(q, blob)
                    client.set_attributes(
                        dict(
                            model="rules-v1",
                            prompt="none",
                            status=result["status"],
                            output_tokens=tokens(result["answer_text"]),
                        )
                    )
            spans = [span_row(s) for s in sink.get_finished_spans()]
            if system == "service" or system in DECISION_CLIENTS:
                spans[-1]["fact_rows"] = store.memory.db.execute(
                    "SELECT COUNT(*) FROM facts"
                ).fetchone()[0]
            yield dict(
                case_id=case["id"],
                question_id=qid,
                system=system,
                repetition=rep,
                trace_id=tid,
                spans=spans,
                query=q,
                memory_context=blob,
                token_count=memory["token_count"],
                alerts=list(alerts),
                forget_ack=ack,
                **result,
            )
    finally:
        store.close()


def pct(items, p):
    import math

    return sorted(items)[max(0, math.ceil(p * len(items)) - 1)] if items else None


def stats(items):
    return (
        dict(
            mean=round(sum(items) / len(items), 4),
            p50=pct(items, 0.5),
            p95=pct(items, 0.95),
        )
        if items
        else None
    )


def measure(cases, records):
    metrics = score.score(cases, records, ENC)
    labels = {(c["id"], i): g for c in cases for i, _, _, g in questions(c)}
    reads = []
    writes = []
    leaks = 0
    leak_checks = 0
    noise = 0
    relevant = 0
    for r in records:
        g = labels[r["case_id"], r["question_id"]]
        r["exact"] = score.exact_answer(r, g)
        r["status_match"] = r["status"] == g["status"]
        read = next(s for s in r["spans"] if s["name"] == "read")
        reads.append(read)
        writes.extend(
            s for s in r["spans"] if s["name"] in ("create_tree", "ingest", "forget")
        )
        if g.get("forget_ack_required"):
            leak_checks += 1
            leaks += bool(
                score.literal_hits(r["memory_context"], g["forbidden_values"])
            )
        needed = {i for f in g["required_facts"] for i in f["source_event_ids"]}
        if needed:
            relevant += 1
            noise += bool(set(read["sources"]) - needed)
    counts = Counter(r["status"] for r in records)
    return dict(
        questions=len(records),
        stories=len(cases),
        exact=sum(r["exact"] for r in records),
        status_match=sum(r["status_match"] for r in records),
        statuses=dict(counts),
        strict_episodes=sum(
            all(r["exact"] for r in records if r["case_id"] == c["id"]) for c in cases
        ),
        trace_ms=stats([r["spans"][-1]["ms"] for r in records]),
        read_ms=stats([s["ms"] for s in reads]),
        write_ms=stats([s["ms"] for s in writes]),
        writes=len(writes),
        fact_rows=stats(
            [
                r["spans"][-1]["fact_rows"]
                for r in records
                if "fact_rows" in r["spans"][-1]
            ]
        ),
        peak_rows=max((r["spans"][-1].get("fact_rows", 0) for r in records), default=0)
        if records[0]["system"] == "service" or records[0]["system"] in DECISION_CLIENTS
        else None,
        retries=sum(bool(s.get("duplicate")) for s in writes),
        tool_errors=sum("error" in s for s in writes),
        steps=stats([len(r["spans"]) - 2 for r in records]),
        tokens=stats([r["token_count"] for r in records]),
        hits=sum(bool(r["token_count"]) for r in records),
        extra_sources=[noise, relevant],
        truncated=sum(s["truncated"] for s in reads),
        literal_context_hits=[leaks, leak_checks],
        alerted=metrics["detection_recall"],
        false_alarm=metrics["false_positive_rate"],
        over_budget=metrics["context_budget_violations"],
        api_usd=0,
        ttft_ms=None,
        effects=dict(Counter(s["status"] for s in writes)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--systems", nargs="+", choices=list(SYSTEMS), default=["history", "service"]
    )
    parser.add_argument(
        "--split",
        choices=["dev", "stress", "contrast", "decisions", "heldout"],
        default="dev",
    )
    parser.add_argument("--unlock-kt4", action="store_true")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if args.split == "decisions":
        args.systems = list(DECISION_CLIENTS)
        args.repeat = 1
    extra = {"stress": stress, "contrast": contrast, "decisions": decisions}
    cases = (
        list(extra[args.split]())
        if args.split in extra
        else load_cases(args.split, args.unlock_kt4)
    )
    if args.split == "heldout" and len(cases) != 30:
        raise ValueError("incomplete_holdout")
    out = OUT / args.split
    out.mkdir(exist_ok=True, parents=True)
    metadata = dict(
        protocol="local-v1",
        client="rules-v1",
        python=platform.python_version(),
        encoding=ENC.name,
        split=args.split,
        version=f"{args.split}-v1" if args.split in extra else "kt2-v1-reviewed",
        cases_digest=text_sha256(pack(cases).encode()),
        model=None,
        temperature=None,
        prompt=None,
        seed=None,
        repeat=args.repeat,
        systems=args.systems,
        code={
            p.name: text_sha256(p.read_bytes())
            for d in ("memory", "bench")
            for p in (ROOT / d).glob("*.py")
            if p.name
            in {
                "qwen.py",
                "service.py",
                "language.py",
                "run.py",
                "adapters.py",
                "stress.py",
                "contrast.py",
                "decisions.py",
            }
        },
    )
    start = time.perf_counter()
    summary = {}
    for system in args.systems:
        summary[system] = []
        for rep in range(1, args.repeat + 1):
            t = time.perf_counter()
            rows = [r for c in cases for r in execute(system, c, rep)]
            report = measure(cases, rows)
            report["runtime_s"] = round(time.perf_counter() - t, 3)
            summary[system].append(report)
            (out / f"{system}-{rep}.jsonl").write_text(
                "".join(pack(r) + "\n" for r in rows), encoding="utf-8"
            )
            print(
                args.split,
                system,
                rep,
                report["exact"],
                "/",
                report["questions"],
                report["runtime_s"],
                "s",
                flush=True,
            )
    metadata.update(runtime_s=round(time.perf_counter() - start, 3), results=summary)
    (out / "summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
