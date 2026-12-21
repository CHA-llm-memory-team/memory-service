"""Matched reader comparison with the same quoted sources, budget and prompt."""

import argparse
import csv
import json

from graph_memory.models import Journal
from graph_memory.search import answer
from graph_memory.slots import SlotWriter

from .build import OUT, ROOT, build
from .evaluate import BUDGET, grade, metrics, questions, save

DIR = OUT / "v3"
DOMAINS = ("tts", "personal", "museum")
METHODS = ("lexical", "linked")


def snapshots(live=False):
    result = {}
    for domain in DOMAINS:
        base = DIR if domain == "museum" else OUT / "v2"
        writer = SlotWriter(
            Journal(base / (domain + ".jsonl"), live and domain == "museum")
        )
        memory, _states = build(domain, writer)
        result[domain] = memory.graph()
        memory.close()
    return result


def cases():
    for case in questions():
        yield "tts" if case["id"].startswith("t") else "personal", case
    with (ROOT / "data/museum.tsv").open() as f:
        for case in csv.DictReader(f, delimiter="\t"):
            yield "museum", case


def summary(rows):
    return {
        part: {
            method: metrics(
                [
                    r
                    for r in rows
                    if r["method"] == method
                    and (r["domain"] == "museum") == (part == "museum")
                ]
            )
            for method in METHODS
        }
        for part in ("original", "museum")
    }


def evaluate(live=False, check=False, baseline=False):
    graphs = snapshots(live)
    model = Journal(DIR / "answers.jsonl", live)
    rows = []
    for method in METHODS[:1] if baseline else METHODS:
        for domain, case in cases():
            record = answer(graphs[domain], case["question"], model, method, BUDGET)
            if len(record["context"]) > BUDGET:
                raise ValueError("context over budget")
            item = model.used[-1]
            rows.append(
                dict(
                    id=case["id"],
                    kind=case["kind"],
                    domain=domain,
                    key=item["key"],
                    **record,
                    **grade(case, record),
                )
            )
    if baseline:
        return
    report = {
        "totals": summary(rows),
        "budget": BUDGET,
        "rows": rows,
        "unique_inputs": len({r["key"] for r in rows}),
    }
    print(json.dumps(report["totals"], ensure_ascii=False))
    path = DIR / "evaluation.json"
    if check:
        if report != json.loads(path.read_text()):
            raise ValueError("matched evaluation changed")
        print("Matched evaluation verified", len(rows))
    else:
        save(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    evaluate(**vars(parser.parse_args()))
