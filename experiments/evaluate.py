"""Strict recall of the declared evidence, value match and citation coverage."""

import argparse
import csv
import json
import re

from graph_memory.graph import norm
from graph_memory.models import Journal
from graph_memory.search import answer, retrieve
from graph_memory.slots import SlotWriter

from .build import OUT, ROOT, build

METHODS = ("recent", "bm25", "path", "graph", "fusion")
BUDGET = 640


def questions():
    with (ROOT / "data/queries.tsv").open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def grade(case, record):
    gold = set(case["evidence"].split(","))
    if gold == {"-"}:
        ok = record["raw"].strip().replace(" ", "") in ("?|-", "?", "?|")
        return {"found": None, "value": ok, "grounded": ok}
    value = bool(re.search(case["match"], norm(record["answer"])))
    return {
        "found": gold <= set(record["ids"]),
        "value": value,
        "grounded": value and gold <= set(record["sources"]),
    }


def metrics(rows):
    return {
        "n": len(rows),
        "known": sum(x["found"] is not None for x in rows),
        "found": sum(bool(x["found"]) for x in rows),
        "value": sum(x["value"] for x in rows),
        "grounded": sum(x["grounded"] for x in rows),
        "chars": round(sum(len(x["context"]) for x in rows) / len(rows)),
        "refusals": sum(x["value"] for x in rows if x["kind"] == "unknown"),
    }


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def evaluate(live=False, search_only=False, check=False, slots=False):
    base = OUT / "v2" if slots else OUT
    results = []
    costs = {}
    graphs = {}
    for name in ("tts", "personal"):
        writes = Journal(base / (name + ".jsonl"), live and slots)
        service, states = build(name, SlotWriter(writes) if slots else writes)
        graphs[name] = service.graph()
        service.close()
        costs[name] = [
            {
                "nodes": len(s["nodes"]),
                "failure": s["failure"],
                "edges": len(s["edges"]),
                "events": len(s["facts"]),
                "tokens": m["tokens"],
                "ms": m["ms"],
            }
            for s, m in zip(states, writes.used, strict=True)
        ]
    model = Journal(base / "answers.jsonl", live)
    if slots:
        prior = Journal(OUT / "answers.jsonl")
        model.shared = prior.cache
    methods = (*METHODS, "evidence") if slots else METHODS
    for case in questions():
        name = "tts" if case["id"].startswith("t") else "personal"
        g = graphs[name]
        for method in methods:
            q = case["question"]
            if search_only:
                record = dict(
                    **retrieve(g, q, method, BUDGET),
                    method=method,
                    raw="",
                    answer="",
                    sources=[],
                )
            else:
                record = answer(g, q, model, method, BUDGET)
                item = model.used[-1]
                record.update(tokens=item["tokens"], ms=item["ms"], key=item["key"])
            results.append(
                dict(
                    id=case["id"],
                    domain=name,
                    kind=case["kind"],
                    **record,
                    **grade(case, record),
                )
            )
    totals = {
        method: metrics([r for r in results if r["method"] == method])
        for method in methods
    }
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    if search_only:
        return
    report = {
        "budget": BUDGET,
        "totals": totals,
        "build": costs,
        "unique_inputs": len({r["key"] for r in results}),
        "rows": results,
    }
    path = base / "evaluation.json"
    if check:
        if report != json.loads(path.read_text()):
            raise ValueError("replay mismatch")
        print("Verified", len(results), "scores and prompts")
    else:
        save(path, report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    for x in ("live", "search-only", "check"):
        group.add_argument("--" + x, action="store_true")
    ap.add_argument("--slots", action="store_true")
    evaluate(**vars(ap.parse_args()))
