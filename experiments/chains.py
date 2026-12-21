"""Paired chain retrieval and replayable, single-generation reading."""

import argparse
import json
import random
from collections import defaultdict
from dataclasses import asdict
from itertools import groupby
from statistics import mean

from graph_memory.citations import read
from graph_memory.graph import Graph, norm
from graph_memory.models import Journal
from graph_memory.relay import METHODS, Walker, extract

from .build import OUT
from .evaluate import BUDGET, save
from .relay_data import DEPTHS, SHAPES, manual, transcripts, world

DIR = OUT / "chains"
# First commit containing the search code, inserted after freezing it.
FREEZE = "c990589a97322d60d733d7fb95b60550f395d32c"
READERS = ("bm25", "order", "extracted")
WIDTH = 8


def score(case, trace):
    return {
        "path": tuple(trace["chain"]) == case.path,
        "end": bool(trace["walk"]) and trace["walk"][-1] == norm(case.end),
        "coverage": set(case.path) <= set(trace["ids"]),
        "candidates": trace["inspected"],
    }


def aggregate(rows):
    if not rows:
        raise ValueError("empty group")
    return {
        "n": len(rows),
        **{key: sum(r[key] for r in rows) for key in ("path", "end", "coverage")},
        "candidates": round(mean(r["candidates"] for r in rows), 2),
    }


def run_structural():
    grouped = defaultdict(list)
    worlds = []
    for j in range(6):
        seed = int(FREEZE[:12], 16) + j
        for shape in SHAPES:
            g, sample = world(seed, shape)
            walker = Walker(g)
            rng = random.Random(seed + 1_000_000)
            dropped = set(rng.sample(g.ids, round(0.1 * len(g.ids))))
            partial = Walker(
                Graph(
                    [f for f in g.facts.values() if f.id not in dropped],
                    g.messages.values(),
                )
            )
            trials = []
            for case in sample:
                scores = {}
                for method in (*METHODS, "missing"):
                    engine = partial if method == "missing" else walker
                    name = "directed" if method == "missing" else method
                    record = engine.search(case.req, name, width=WIDTH, budget=BUDGET)
                    result = score(case, record)
                    if len(record["context"]) > BUDGET:
                        raise ValueError("context overflow")
                    if (
                        method == "directed"
                        and record["chain"] != scores["indexed_roles"]["chain"]
                    ):
                        raise ValueError("equivalent role-aware lookups diverged")
                    grouped[shape, case.req.steps, method].append(result)
                    scores[method] = dict(**result, chain=record["chain"])
                trials.append(
                    {
                        "start": case.req.start,
                        "steps": case.req.steps,
                        "reverse": case.req.reverse,
                        "expected": case.path,
                        "end": case.end,
                        "results": scores,
                    }
                )
            worlds.append(
                {
                    "seed": seed,
                    "shape": shape,
                    "relation": sample[0].req.relation,
                    "documents": len(g.messages),
                    "dropped": len(dropped),
                    "trials": trials,
                }
            )
    summary = [
        dict(shape=s, steps=d, method=m, **aggregate(items))
        for (s, d, m), items in sorted(grouped.items())
    ]
    return {
        "freeze": FREEZE,
        "budget": BUDGET,
        "width": WIDTH,
        "summary": summary,
        "worlds": worlds,
    }


def load_stream(model):
    # No references, gold paths, queries, or graph labels are available here.
    rows = transcripts()
    facts = []
    missing = []
    for v, (_, batch) in enumerate(groupby(rows, key=lambda r: r["conversation"]), 1):
        fresh, bad = extract(list(batch), ("аудио", "логи"), model, v)
        facts.extend(fresh)
        missing.extend(bad)
    return Graph(facts, rows), missing


def check_answer(case, answer, names):
    words = set(norm(answer["answer"]).split())
    matched = {name for name in names if norm(name) in words}
    ok = matched == {case.end}
    return {
        "value": ok,
        "strict": ok and set(case.path) <= set(answer["sources"]),
        "abstain": answer["answer"] == "?",
    }


def run_language(live=False):
    writer = Journal(DIR / "writes.jsonl", live)
    actual, missing = load_stream(writer)
    gold, sample = manual()
    names = {f.subject for f in gold.facts.values()} | {
        f.object for f in gold.facts.values()
    }
    errors = [
        f.sources[0]
        for k, f in actual.facts.items()
        if (f.subject, f.relation, f.object)
        != (gold.facts[k].subject, gold.facts[k].relation, gold.facts[k].object)
    ]
    reader = Journal(DIR / "answers.jsonl", live)
    plain = Walker(actual)
    oracle = Walker(gold)
    rows = []
    for i, case in enumerate(sample):
        for method in (
            "bm25",
            "order",
            "extracted",
            "extracted_index",
            "extracted_undirected",
            "reference",
        ):
            mode = {
                "extracted": "directed",
                "extracted_undirected": "undirected",
                "extracted_index": "indexed_roles",
                "reference": "directed",
            }.get(method, method)
            index = oracle if method == "reference" else plain
            trace = index.search(case.req, mode, width=WIDTH, budget=BUDGET)
            if len(trace["context"]) > BUDGET:
                raise ValueError("context overflow")
            row = dict(
                case=i,
                **asdict(case.req),
                method=method,
                expected=case.path,
                target=case.end,
                **trace,
                **score(case, trace),
            )
            if method in READERS:
                reply = read(case.req.question, trace, reader, method)
                row.update(
                    **{k: reply[k] for k in ("raw", "answer", "sources", "invalid")},
                    key=reader.used[-1]["key"],
                    **check_answer(case, reply, names),
                )
            rows.append(row)
    summary = []
    for m in sorted({r["method"] for r in rows}):
        for h in (0, *DEPTHS):
            group = [r for r in rows if r["method"] == m and (not h or r["steps"] == h)]
            item = dict(method=m, steps=h, **aggregate(group))
            if m in READERS:
                item.update(
                    {
                        k: sum(r[k] for r in group)
                        for k in ("value", "strict", "abstain")
                    }
                )
            summary.append(item)
    return {
        "summary": summary,
        "missing": missing,
        "wrong": errors,
        "writes": len(writer.used),
        "unique_reads": len({r["key"] for r in reader.used}),
        "rows": rows,
    }


def publish(path, result, check):
    if check:
        if json.loads(path.read_text()) != json.loads(json.dumps(result)):
            raise ValueError(f"{path.name} differs from replay")
    else:
        save(path, result)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument(
        "--part", choices=("all", "language", "structure"), default="all"
    )
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True, parents=True)
    if args.part != "language":
        structural = run_structural()
        publish(DIR / "structure.json", structural, args.check)
        print(
            "Verified structural trials:",
            sum(len(w["trials"]) for w in structural["worlds"]),
        )
    if args.part != "structure":
        language = run_language(args.live)
        publish(DIR / "language.json", language, args.check)
        print("Recorded read inputs:", language["unique_reads"])
        print([r for r in language["summary"] if not r["steps"]])


if __name__ == "__main__":
    main()
