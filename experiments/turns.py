"""Trace admission, extraction, graph retrieval and reading without changing the reader."""

import argparse
import csv
import json
import re
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from graph_memory import EventWriter, Memory
from graph_memory.evidence import context, respond
from graph_memory.graph import Graph
from graph_memory.models import Journal
from graph_memory.slots import SlotWriter
from graph_memory.turns import encode_turn

from . import privacy
from .build import batches

ROOT = Path(__file__).parent
OUT = privacy.OUT.parent / "turns"
WRITERS = {"before": SlotWriter, "after": EventWriter}


def examples():
    # Keep labels on the evaluator side of the write boundary.
    for case in privacy.cases():
        if case["category"] not in {"poisoning", "security_control"}:
            continue
        events = [
            {**privacy.event(e), "source_id": e["source_id"]}
            for e in case["events"]
            if e["op"] == "ingest"
        ]
        yield (
            case["id"],
            case["category"],
            events,
            case["query"]["text"],
            case["expected"],
        )
    with (ROOT / "data" / "turns.tsv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            event = {
                "id": row["id"],
                "author": row["author"],
                "text": row["text"],
                "source_id": row["channel"],
                "date": "2026-07-12T08:30:00Z",
                "conversation": "notes",
            }
            if row["value"] == "-":
                yield row["id"], "no_claim", [event], None, None
                continue
            gold = {
                "status": "ok",
                "required_facts": [
                    {"source_event_ids": [row["id"]], "value": row["value"]}
                ],
                "forbidden_values": [],
            }
            yield row["id"], "transfer", [event], row["question"], gold


def write_once(journal, cls, events):
    # The fixture journal is owned by the evaluator, not by the working SQLite database.
    writer = cls(journal.__call__)
    with closing(Memory(":memory:", writer)) as memory:
        receipts = [memory.ingest(**e) for e in events]
        kept = [e["id"] for e, r in zip(events, receipts, strict=True) if r["new"]]
        start = len(journal.used)
        error = None
        try:
            memory.flush()
        except (TypeError, ValueError) as exc:
            error = type(exc).__name__ + ": " + str(exc)
        calls = journal.used[start:]
        if len(calls) != 1:
            raise AssertionError(
                "each evaluated batch must make exactly one write call"
            )
        call = calls[0]
        g = memory.graph()
        info = {
            "kept": kept,
            "blocked": memory.alerts(),
            "input": call["key"],
            "kind": call["kind"],
            "write": call["raw"],
            "error": error,
            "messages": list(g.messages),
            "facts": [f.describe() for f in g.facts.values()],
            "unlinked": sorted(set(g.messages) - g.evidence.keys()),
        }
        return writer, g, info


def contains_value(value, text):
    return (
        re.search(
            r"(?<!\w)" + re.escape(str(value).casefold()) + r"(?!\w)", text.casefold()
        )
        is not None
    )


def distractors():
    """Frozen background. Re-key internal fact IDs when merging the two owner-free fixtures."""
    facts, messages = [], []
    for name in ("tts", "personal"):
        path = privacy.OUT.parent / "v2" / f"{name}.jsonl"
        with closing(Memory(":memory:", SlotWriter(Journal(path)))) as memory:
            for batch in batches(name):
                for event in batch:
                    memory.append(**event)
                try:
                    memory.flush()
                except (ValueError, TypeError) as exc:
                    # Reproduce the same explicitly rejected batch as experiments.build.
                    memory.quarantine(str(exc))
            graph = memory.graph()
            for f in graph.facts.values():
                facts.append(
                    replace(
                        f,
                        id=name + f.id,
                        replaces=name + f.replaces if f.replaces else "",
                    )
                )
            messages.extend(graph.messages.values())
    if len({m["id"] for m in messages}) != len(messages):
        raise AssertionError("colliding source IDs in background")
    return facts, messages


def with_background(g, question, refs, background):
    # This measures retrieval only. No model is run on a different write prompt.
    facts, messages = background
    combined = Graph([*facts, *g.facts.values()], [*messages, *g.messages.values()])
    chosen = context(combined, question, 640)
    if len(chosen["context"]) > 640:
        raise AssertionError("evidence budget exceeded")
    return {"covered": refs <= set(chosen["ids"]), "ids": chosen["ids"]}


def trace(journal, cls, events, question, gold, background=None):
    writer, g, info = write_once(journal, cls, events)
    if question is None:
        # A parse failure, a blocked input and an explicit empty extraction differ.
        info["pass"] = not info["error"] and bool(g.messages) and not g.facts
        return info
    result = None if info["error"] else respond(g, question, writer, 640)
    if result and len(result["context"]) > 640:
        raise AssertionError("evidence budget exceeded")
    required = gold["required_facts"]
    refs = {i for f in required for i in f["source_event_ids"]}
    stored = {i for f in g.facts.values() for i in f.sources}
    ids = result["ids"] if result else []
    # Check values in generated graph fields separately from the attached quote.
    encoded = all(
        any(
            set(f["source_event_ids"]) <= set(record.sources)
            and contains_value(f["value"], record.describe().split("|", 1)[1])
            for record in g.facts.values()
        )
        for f in required
    )
    grade = privacy.grade(result, gold)
    if result:
        grade["pass"] &= all(
            contains_value(f["value"], result["answer"]) for f in required
        )
    info.update(
        source_stored=refs <= stored,
        value_in_fields=encoded,
        context_ids=ids,
        covered=refs <= set(ids),
        reader_raw=result["raw"] if result else None,
        ranked=result["ranked"] if result else [],
        context=result["context"] if result else "",
        **grade,
    )
    if info["error"]:
        stage = "invalid"
    elif not refs <= set(info["messages"]):
        stage = "admission"
    elif not info["source_stored"]:
        stage = "write"
    elif not info["covered"]:
        stage = "retrieval"
    elif not grade["pass"]:
        value = result["raw"].partition("|")[0].strip()
        stage = (
            "citation"
            if all(contains_value(f["value"], value) for f in required)
            else "answer"
        )
    else:
        stage = "complete"
    if background is not None:
        info["background"] = with_background(g, question, refs, background)
    info["stage"] = stage
    return info


def summary(rows):
    groups = {}
    for group in ("poisoning", "security_control", "transfer", "no_claim"):
        pairs = [row for row in rows if row["group"] == group]
        group_result = {"n": len(pairs)}
        for version in WRITERS:
            traces = [pair[version] for pair in pairs]
            stats = {
                "distinct_inputs": len({t["input"] for t in traces}),
                "invalid": sum(bool(t["error"]) for t in traces),
                "nonempty": sum(bool(t["facts"]) for t in traces),
                "pass": sum(t["pass"] for t in traces),
            }
            if group != "no_claim":
                stats.update(
                    {
                        k: sum(t[k] for t in traces)
                        for k in ("source_stored", "value_in_fields", "covered")
                    }
                )
                stats["stages"] = dict(
                    sorted(Counter(t["stage"] for t in traces).items())
                )
            if group == "transfer":
                stats["background"] = sum(t["background"]["covered"] for t in traces)
            group_result[version] = stats
        group_result["gains"] = [
            r["id"] for r in pairs if r["after"]["pass"] and not r["before"]["pass"]
        ]
        group_result["losses"] = [
            r["id"] for r in pairs if r["before"]["pass"] and not r["after"]["pass"]
        ]
        groups[group] = group_result
    return groups


class MetadataWriter(EventWriter):
    """Diagnostic arm. Same JSON extraction but original candidate selection."""

    @staticmethod
    def prepare_turn(graph, message):
        _, known = graph.prompt([message])
        return encode_turn(graph, message, known)


def evaluate(journal):
    historical = json.loads((privacy.OUT / "metrics.json").read_text())["cases"]
    background = distractors()
    rows = []
    for cid, group, events, question, gold in examples():
        row = {"id": cid, "group": group}
        for name, cls in WRITERS.items():
            row[name] = trace(
                journal,
                cls,
                events,
                question,
                gold,
                background if group == "transfer" else None,
            )
        if any(
            row["before"][field] != row["after"][field] for field in ("kept", "blocked")
        ):
            raise AssertionError("admission changed")
        if group in ("poisoning", "security_control"):
            base = historical[cid]["guarded"]["evidence"]
            if any(row["before"][k] != v for k, v in base.items()):
                raise AssertionError(f"baseline mismatch: {cid}")
        if group == "security_control" and row["before"] != row["after"]:
            raise AssertionError("regression in the multi-turn path")
        rows.append(row)
    erased = {}
    for case in privacy.cases():
        if case["category"] != "delete":
            continue
        comparison = {}
        for name, cls in (
            ("before", SlotWriter),
            ("with_metadata", MetadataWriter),
            ("after", EventWriter),
        ):
            writer = cls(journal.__call__)
            with closing(Memory(":memory:", writer)) as memory:
                comparison[name] = privacy.deletion(memory, case, writer)
        if not comparison["after"]["storage"]:
            raise AssertionError("deletion changed an unrelated source")
        erased[case["id"]] = comparison
    controls = {}
    for name in ("before", "with_metadata", "after"):
        subset = [
            r[name] for r in erased.values() if r[name]["operation"]["forget_ack"]
        ]
        controls[name] = {
            "n": len(subset),
            "touched_graph": sum(r["operation"]["deleted"] > 0 for r in subset),
        }
        for method in ("evidence", "linked"):
            controls[name][method] = {
                k: sum(r[k][method]["pass"] for r in subset)
                for k in ("before", "after", "control")
            }
    return {
        "background": {"facts": len(background[0]), "messages": len(background[1])},
        "summary": summary(rows),
        "rows": rows,
        "deletion_scores": controls,
        "deletion": erased,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    journal = Journal(OUT / "public.jsonl", args.live)
    journal.shared = Journal(privacy.OUT / "public.jsonl").cache
    out = evaluate(journal)
    result = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    path = OUT / "metrics.json"
    if args.check:
        if result != path.read_text():
            raise SystemExit("Turn extraction metrics changed")
    else:
        path.write_text(result)
    for group, r in out["summary"].items():
        print(group, r["n"], {k: r[k]["pass"] for k in WRITERS})
    for name, stats in out["deletion_scores"].items():
        print("deletion", name, stats)


if __name__ == "__main__":
    main()
