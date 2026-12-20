"""Paired, offline control on public synthetic events. Never recover raw text in a client."""

import argparse
import gzip
import hashlib
import json
from collections import Counter

from eval.baseline import history_context, load_cases, public_events, questions
from memory.client import respond
from memory.service import ENC, pack

from .report import RESULTS, grade
from .run import OUT

RUN = OUT / "selection"
ARCHIVE = RESULTS / "selection.jsonl.gz"


def sources(events, query, context):
    """Use only the service's own provenance, with the baseline's access policy and format."""
    wanted = {
        (fact["tree_id"], eid)
        for fact in map(json.loads, context.splitlines())
        for eid in fact["source_event_ids"]
    }
    selected = []
    for e in events:
        if e["op"] != "ingest" or (e["tree_id"], e["event_id"]) not in wanted:
            continue
        if public_events([e], query):
            selected.append(e)
    keys = [(e["tree_id"], e["event_id"]) for e in selected]
    if not wanted or set(keys) != wanted or len(keys) != len(wanted):
        raise ValueError("Missing or ambiguous source")
    return history_context(selected, query, ENC)


def control():
    cases = {
        (c["id"], qid): (c["events"][:stop], q, expected)
        for c in load_cases()
        for qid, stop, q, expected in questions(c)
    }
    systems = ("history", "mem0", "service")
    rows = {s: {} for s in systems}
    with gzip.open(RESULTS / "dev.jsonl.gz", "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["repetition"] != 1:
                continue
            key = r["case_id"], r["question_id"]
            if key in rows[r["system"]] or r["query"] != cases[key][1]:
                raise ValueError("Duplicate or mismatched question")
            model = r.get("qwen")
            if not model or grade(model["raw"], cases[key][2]) != model["grade"]:
                raise ValueError(f"{key}: missing Qwen answer or changed grade")
            rows[r["system"]][key] = r
    if any(by_key.keys() != cases.keys() for by_key in rows.values()):
        raise ValueError("Incomplete dev archive")

    prompts = {}
    routes = Counter()
    for key, (events, query, _) in cases.items():
        r = rows["service"][key]
        read = next(s for s in r["spans"] if s["name"] == "read")
        reply = respond(dict(read, memory_context=r["memory_context"]), lambda _: None)
        routes[read["status"]] += 1
        if reply is not None:
            continue
        source = sources(events, query, r["memory_context"])
        prompts[key] = dict(
            case_id=key[0],
            question_id=key[1],
            query=query,
            memory_context=source["memory_context"],
            truncated=source["truncated"],
            trace_id=r["trace_id"],
            spans=[{"id": r["spans"][-1]["id"]}],
        )
    return cases, rows, prompts, routes


def prepare(prompts):
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "selected-1.jsonl").write_text(
        "".join(pack(row) + "\n" for row in prompts.values()), encoding="utf-8"
    )
    print(f"{len(prompts)} selected inputs, without labels or previous answers.")


def evaluate(cases, rows, prompts, routes, answers):
    general = {}
    for system, records in rows.items():
        by_case = {}
        counts = Counter()
        for (case, qid), r in records.items():
            result = r["qwen"]["grade"]["values"]
            counts["final" if qid == "final" else "intermediate"] += result
            by_case.setdefault(case, []).append(result)
        general[system] = dict(
            counts,
            all_questions=sum(all(a) for a in by_case.values()),
            multi=sum(all(a) for a in by_case.values() if len(a) > 1),
            mean_prompt_tokens=sum(r["qwen"]["input_tokens"] for r in records.values())
            / len(records),
        )

    cohort = {}
    for key, q in zip(prompts, answers, strict=True):
        src = prompts[key]
        original = rows["service"][key]["qwen"]
        for field in (
            "case_id",
            "question_id",
            "trace_id",
            "parent",
            "model",
            "revision",
            "temperature",
            "seed",
            "prompt_sha256",
            "repetition",
        ):
            if q[field] != original[field]:
                raise ValueError(f"{key}: changed {field}")
        digest = hashlib.sha256(src["memory_context"].encode()).hexdigest()
        if q["system"] != "selected" or q["context_sha256"] != digest:
            raise ValueError(f"{key}: changed input")
        results = {s: r[key]["qwen"]["grade"] for s, r in rows.items() if s != "mem0"}
        results["selected"] = grade(q["raw"], cases[key][2])
        cohort[key] = results

    def summary(keys):
        return {
            s: {
                metric: sum(cohort[k][s][metric] for k in keys)
                for metric in ("values", "with_sources")
            }
            for s in ("history", "selected", "service")
        }

    def diff(a, b):
        return {
            name: [
                prompts[k]["trace_id"][:8]
                for k, r in cohort.items()
                if (r[a]["values"], r[b]["values"]) == flag
            ]
            for name, flag in [("gains", (False, True)), ("losses", (True, False))]
        }

    full = [
        k
        for k in prompts
        if not next(s for s in rows["history"][k]["spans"] if s["name"] == "read")[
            "truncated"
        ]
    ]
    return dict(
        repetition=1,
        final_questions=sum(k[1] == "final" for k in cases),
        intermediate_questions=sum(k[1] != "final" for k in cases),
        multi_stories=len({k[0] for k in cases if k[1] != "final"}),
        dev=general,
        service_read_status=routes,
        selected_questions=len(prompts),
        selected_truncated=sum(p["truncated"] for p in prompts.values()),
        all_selected=summary(prompts),
        untruncated_history=len(full),
        when_history_fits=summary(full),
        history_to_selected=diff("history", "selected"),
        selected_to_service=diff("selected", "service"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cases, rows, prompts, routes = control()
    if args.prepare:
        prepare(prompts)
        return
    raw = (
        (RUN / "qwen-selected-1.jsonl").read_bytes()
        if args.publish
        else gzip.decompress(ARCHIVE.read_bytes())
    )
    report = evaluate(cases, rows, prompts, routes, map(json.loads, raw.splitlines()))
    path = ARCHIVE.with_name("selection.json")
    if args.publish:
        ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif report != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("Selection scores changed")
    print("Ответы с верным статусом и значениями")
    print("История  Отбор  Факты")
    for group, n, label in [
        ("all_selected", "selected_questions", "найдены факты"),
        ("when_history_fits", "untruncated_history", "история поместилась"),
    ]:
        counts = report[group]
        print(
            f"{counts['history']['values']:>7} {counts['selected']['values']:>6}"
            f" {counts['service']['values']:>6}     из {report[n]} ({label})"
        )
    print(f"Проверка пройдена. Подробные результаты в results/{path.name}")


if __name__ == "__main__":
    main()
