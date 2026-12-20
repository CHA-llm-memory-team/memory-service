"""Pair responses to the same question. Rebuild directly from the published archives."""

import gzip
import json
from collections import Counter

from eval.baseline import load_cases, questions
from memory.client import respond
from memory.service import ROOT, pack

from .contrast import DATA, SERIES, decision_scores, pair_scores
from .report import RESULTS, grade, read_jsonl
from .selection import ARCHIVE, control, evaluate


def inputs():
    rows = {}
    for c in load_cases():
        for qid, stop, q, expected in questions(c):
            sources = set()
            if expected.get("forget_ack_required"):
                # The pre-delete checkpoint supplies provenance, even if the case
                # does not label the complete set of versions that must be removed.
                first_forget = next(
                    i for i, e in enumerate(c["events"]) if e["op"] == "forget"
                )
                for point in c["checkpoints"]:
                    if point["after_event_count"] <= first_forget:
                        for f in point["expected"]["required_facts"]:
                            if f["value"] in expected["forbidden_values"]:
                                sources.update(f["source_event_ids"])
                if not sources:
                    raise ValueError(f"No pre-delete source in {c['id']}")
            rows[c["id"], qid] = dict(
                id=c["id"],
                qid=qid,
                category=c["category"],
                question=q["text"],
                budget=q["token_budget"],
                status=expected["status"],
                values=[f["value"] for f in expected["required_facts"]],
                former=sorted(sources),
                count=stop,
                runs={},
                events=[
                    dict(id=e.get("event_id", e.get("operation_id")), text=e["text"])
                    for e in c["events"][:stop]
                    if e["op"] != "create_tree"
                    and e["tenant_id"] == q["tenant_id"]
                    and e["subject_id"] == q["subject_id"]
                    and e["tree_id"] in q["allowed_tree_ids"]
                ],
            )
    return rows


def compare(cases, order, rep):
    grouped = {}
    pairs = Counter()
    skipped = Counter()
    for case in cases:
        row = case["runs"][str(rep)]
        history = row["history"]["truncated"]
        if history and case["former"]:
            raise ValueError("Overlapping cohorts")
        group = "deleted" if case["former"] else "truncated" if history else "other"
        group_data = grouped.setdefault(group, Counter())
        group_data["questions"] += 1
        for system in order:
            r = row[system]
            if group == "deleted":
                group_data[system + "_old_source"] += int(
                    bool(set(case["former"]) & set(r["sources"]))
                )
            if r["passed"] is not None:
                group_data[system] += int(r["passed"])
        if "service" in row and row["history"]["passed"] is not None:
            a, b = row["history"]["passed"], row["service"]["passed"]
            if row["service"].get("demo_reply") is not None:
                skipped["questions"] += 1
                skipped["original_failures"] += int(not b)
            pairs[
                "both" if a and b else "history" if a else "service" if b else "neither"
            ] += 1
    return dict(groups=grouped, pairs=pairs, skipped_by_demo=skipped)


def pair_data(path):
    return {
        p["id"]: dict(p, change_answers={}, keep_answers={}) for p in read_jsonl(path)
    }


def insert_answer(pair, variant, r):
    pair[variant + "_answers"][r["system"]] = dict(
        passed=r["qwen"]["grade"]["values"],
        raw=r["qwen"]["raw"],
        context=r["memory_context"],
        trace=r["trace_id"],
    )


def decision_data():
    if not (RESULTS / "decisions.json").exists():
        return {}
    with gzip.open(RESULTS / "decisions.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    pairs = {name: pair_data(path) for name, path in SERIES.items()}
    for r in rows:
        series, case_id = r["case_id"].split("/", 1)
        key, variant = case_id.rsplit("-", 1)
        insert_answer(pairs[series][key], variant, r)
    stats = decision_scores(rows)
    return {
        name: dict(pairs=list(group.values()), scores=stats[name])
        for name, group in pairs.items()
    }


def contrast_data():
    if not (RESULTS / "contrast.json").exists():
        return None
    with gzip.open(RESULTS / "contrast.jsonl.gz", "rt", encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    pairs = pair_data(DATA)
    for r in rows:
        key, variant = r["case_id"].rsplit("-", 1)
        insert_answer(pairs[key], variant, r)
    scores = {}
    for system in ("history", "mem0", "service"):
        scores[system] = pair_scores(r for r in rows if r["system"] == system)
        if scores[system]["pairs"] != len(pairs):
            raise ValueError("Incomplete contrast results")
    return dict(pairs=list(pairs.values()), scores=scores)


def selection_data(meta):
    # A fresh dev run has different trace IDs. Never pair it with the old control.
    if (
        not ARCHIVE.exists()
        or "service" not in meta["systems"]
        or "mem0" not in meta["systems"]
    ):
        return None
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as file:
        answers = list(map(json.loads, file))
    with gzip.open(RESULTS / "dev.jsonl.gz", "rt", encoding="utf-8") as file:
        if not any(
            r["trace_id"] == answers[0]["trace_id"] for r in map(json.loads, file)
        ):
            return None
    cases, rows, prompts, routes = control()
    stats = evaluate(cases, rows, prompts, routes, answers)
    comparisons = []
    for key, q in zip(prompts, answers, strict=True):
        variants = {}
        for system in ("history", "selected", "service"):
            src = prompts[key] if system == "selected" else rows[system][key]
            raw = q["raw"] if system == "selected" else src["qwen"]["raw"]
            variants[system] = dict(
                raw=raw, context=src["memory_context"], **grade(raw, cases[key][2])
            )
        comparisons.append(
            dict(
                id=key[0],
                qid=key[1],
                trace=q["trace_id"][:8],
                question=cases[key][1]["text"],
                variants=variants,
                expected=[f["value"] for f in cases[key][2]["required_facts"]],
            )
        )
    return dict(stats=stats, examples=comparisons)


def build():
    meta = {
        split: json.loads((RESULTS / f"{split}.json").read_text(encoding="utf-8"))
        for split in ("dev", "stress")
    }
    rows = inputs()
    systems = meta["dev"]["systems"]
    reps = meta["dev"]["repeat"]
    if "history" not in systems:
        raise ValueError("Include history for a paired comparison")
    with gzip.open(RESULTS / "dev.jsonl.gz", "rt", encoding="utf-8") as f:
        for record in map(json.loads, f):
            case = rows[record["case_id"], record["question_id"]]
            run = case["runs"].setdefault(str(record["repetition"]), {})
            system = record["system"]
            if system in run or record["query"]["text"] != case["question"]:
                raise ValueError("Question mismatch or duplicate")
            llm = record.get("qwen", {})
            read = next(s for s in record["spans"] if s["name"] == "read")
            run[system] = dict(
                context=record["memory_context"],
                tokens=record["token_count"],
                truncated=read["truncated"],
                sources=read["sources"],
                trace=record["trace_id"],
                raw=llm.get("raw"),
                passed=llm.get("grade", {}).get("values"),
                valid=llm.get("grade", {}).get("valid"),
                rule=record["answer_text"],
                exact=record["exact"],
                steps=record["spans"],
                model_ms=llm.get("e2e_ms"),
            )
            if system == "service":
                # None marks the path that would call the model. Keep the original
                # Qwen answer and score untouched for all questions.
                run[system]["demo_reply"] = respond(
                    dict(read, memory_context=record["memory_context"]), lambda _: None
                )
    for row in rows.values():
        if len(row["runs"]) != reps or any(
            set(r) != set(systems) for r in row["runs"].values()
        ):
            raise ValueError("Incomplete paired comparison")
    pairs = [compare(rows.values(), systems, i) for i in range(1, reps + 1)]
    (RESULTS / "paired.json").write_text(
        json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    data = dict(
        cases=list(rows.values()),
        paired=pairs,
        contrast=contrast_data(),
        decisions=decision_data(),
        selection=selection_data(meta["dev"]),
        **{k: v["results"] for k, v in meta.items()},
    )
    template = (ROOT / "bench/template.html").read_text(encoding="utf-8")
    (RESULTS / "dashboard.html").write_text(
        template.replace("/*DATA*/", pack(data).replace("<", r"\u003c")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
