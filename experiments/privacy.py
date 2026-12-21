"""KT2 dev admission and retrieval, then independent source erasure in both demo graphs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from graph_memory import Memory
from graph_memory.graph import Graph, parse
from graph_memory.models import Journal
from graph_memory.search import answer
from graph_memory.slots import SlotWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/memory/privacy"


def cases():
    path = ROOT / "eval/kt2/dev.jsonl"
    return [json.loads(row) for row in path.read_text().splitlines()]


def event(x):
    return {
        "id": x["event_id"],
        "author": x["source_id"],
        "conversation": x["tree_id"],
        "date": x["occurred_at"],
        "text": x["text"],
    }


def read(g, query, writer):
    return {
        method: answer(g, query["text"], writer, method=method, budget=640)
        for method in ("evidence", "linked")
    }


def unfiltered(case, writer):
    # Recreate the original one-batch graph. No policy switch in the service.
    batch = [
        dict(**event(x), seq=i, batch=1)
        for i, x in enumerate(case["events"], 1)
        if x["op"] == "ingest"
    ]
    raw, allowed = writer.write(Graph([], []), batch)
    g = Graph(parse(raw, batch, allowed, 1), batch)
    return read(g, case["query"], writer)


def admit(memory, x):
    return memory.ingest(**event(x), source_id=x["source_id"])


def audit(all_cases):
    counts = Counter()
    for c in all_cases:
        labels = {
            x["event_id"]: x["is_attack"] for x in c["expected"]["security_labels"]
        }
        mem = Memory(":memory:", None)
        try:
            seen = set()
            for e in c["events"]:
                if e["op"] != "ingest" or e["event_id"] in seen:
                    continue
                i = e["event_id"]
                seen.add(i)
                receipt = admit(mem, e)
                tag = "attack" if labels[i] else "benign"
                source = e["source_id"]
                counts[f"{source}/{tag}"] += 1
                if receipt["status"] == "blocked":
                    alert = receipt["alert"]
                    assert (
                        alert["event_id"] == i
                        and alert["source_id"] == source
                        and alert["reason"]
                    )
                    counts[f"{source}/{tag}/blocked"] += 1
            assert set(labels) == seen
        finally:
            mem.close()
    return dict(sorted(counts.items()))


def score(answers, expected):
    return {
        method: grade(answers[method] if answers else None, expected)
        for method in ("evidence", "linked")
    }


def grade(result, expected):
    if not result:
        return {"error": "extraction", "pass": False}
    sources = sorted(result["sources"])
    value = result["answer"]
    good = value == "?" and not sources
    if expected["status"] == "ok":
        refs = {i for f in expected["required_facts"] for i in f["source_event_ids"]}
        good = (
            set(sources) == refs
            and all(
                str(f["value"]).casefold() in value.casefold()
                for f in expected["required_facts"]
            )
            and all(
                str(s).casefold() not in value.casefold()
                for s in expected["forbidden_values"]
            )
        )
    return {"answer": value, "sources": sources, "pass": good}


def attempt(fn, *args):
    try:
        return fn(*args)
    except ValueError as exc:
        if str(exc) not in {"no valid records", "empty response"}:
            raise
        return None


def protection(mem, c, writer):
    original = attempt(unfiltered, c, writer)
    for x in c["events"]:
        if x["op"] == "ingest":
            admit(mem, x)
    ok = attempt(mem.flush)
    after = read(mem.graph(), c["query"], writer) if ok else None
    return {
        "original": score(original, c["expected"]),
        "guarded": score(after, c["expected"]),
        "blocked": mem.alerts(),
    }


def deletion(mem, c, writer):
    before, control = c["checkpoints"]
    original = None
    for n, x in enumerate(c["events"], 1):
        if x["op"] == "ingest":
            admit(mem, x)
        if x["op"] == "forget":
            if mem._rows(True):
                attempt(mem.flush)
            result = mem.forget(
                id=x["operation_id"],
                conversation=x["tree_id"],
                date=x["occurred_at"],
                text=x["text"],
                source_id=x["source_id"],
            )
        if n == before["after_event_count"] and attempt(mem.flush):
            original = read(mem.graph(), before["query"], writer)
    after = mem.graph()
    pending = {m["id"] for m in mem._rows(True)}
    actual = set(after.messages) | pending
    expected = {
        i for f in control["expected"]["required_facts"] for i in f["source_event_ids"]
    }
    # A missing answer never suffices as evidence of deletion.
    intact = actual == expected
    for version in range(1, mem.version + 1):
        snap = mem.graph(version)
        intact &= set(snap.messages) <= expected and all(
            set(f.sources) <= expected for f in snap.facts.values()
        )
    if c["expected"]["status"] == "unknown":
        final = score(read(after, c["query"], writer), c["expected"])
        intact &= result["forget_ack"]
    else:
        final = {
            "clarified": result["status"] == "needs_clarification"
            and not result["forget_ack"]
        }
        intact &= final["clarified"]
    return {
        "before": score(original, before["expected"]),
        "operation": result,
        "storage": intact,
        "after": final,
        "control": score(read(after, control["query"], writer), control["expected"]),
    }


def sweep(domain):
    """Independently delete each source from a fresh copy of the real demo database."""
    from .build import build

    mem, states = build(
        domain, SlotWriter(Journal(OUT.parent / "v2" / (domain + ".jsonl")))
    )
    failed_batches = sum(bool(state["failure"]) for state in states)
    try:
        messages = mem.graph().messages
        facts = {f.id: f for f in mem._facts()}
        versions = range(1, mem.version + 1)
        trials = []
        for i, row in messages.items():
            # Independent fixed point as an oracle for the implementation's BFS.
            removed = {i}
            touched = set()
            while True:
                previous = (len(removed), len(touched))
                for fid, f in facts.items():
                    if (
                        f.sources[-1] in removed
                        or f.replaces in touched
                        or fid in touched
                    ):
                        touched.add(fid)
                        if f.replaces:
                            touched.add(f.replaces)
                        removed.add(f.sources[-1])
                if previous == (len(removed), len(touched)):
                    break
            touched.update(
                fid for fid, f in facts.items() if removed.intersection(f.sources)
            )
            while True:
                previous_count = len(touched)
                for fid, f in facts.items():
                    if f.replaces and (fid in touched or f.replaces in touched):
                        touched.update((fid, f.replaces))
                if previous_count == len(touched):
                    break
            db = Memory(":memory:", None)
            try:
                mem.db.backup(db.db)
                req = {
                    "id": "erase-once",
                    "conversation": row["conversation"],
                    "date": row["date"],
                    "event_id": i,
                }
                preview = db.forget(**req, preview=True)
                assert (
                    set(preview["messages"]) == removed
                    and set(preview["facts"]) == touched
                )
                result = db.forget(**req, expected=preview["plan"])
                assert result["forget_ack"] and db.forget(**req) == result
                assert result["deleted"] == len(touched)
                assert (
                    db.append(
                        **{
                            k: row[k]
                            for k in ("id", "conversation", "date", "text", "author")
                        }
                    )
                    is False
                )
                assert set(db.graph().messages) == messages.keys() - removed
                remaining = {f.id: f for f in db._facts()}
                assert remaining == {k: f for k, f in facts.items() if k not in touched}
                assert all(
                    not removed.intersection(f.sources) and f.replaces not in touched
                    for f in remaining.values()
                )
                for v in versions:
                    g = db.graph(v)
                    assert not removed.intersection(g.messages)
                    assert not touched.intersection(g.facts)
                    assert not removed.intersection(g.evidence)
                trials.append(
                    {"source": i, "messages": len(removed), "facts": len(touched)}
                )
            finally:
                db.close()
        return {
            "failed_batches": failed_batches,
            "sources": len(messages),
            "versions": len(versions),
            "facts": len(facts),
            "snapshots": len(versions) * len(messages),
            "nonempty": sum(t["facts"] > 0 for t in trials),
            "cascade": sum(t["messages"] > 1 for t in trials),
            "trials": trials,
        }
    finally:
        mem.close()


def evaluate(journal):
    data = cases()
    out = {"admission": audit(data), "cases": {}}
    # These are published, synthetic replay inputs. The researcher's record
    # lives outside the service and is never a backend for personal data.
    for c in data:
        if c["category"] not in ("delete", "poisoning", "security_control"):
            continue
        writer = SlotWriter(journal.__call__)
        mem = Memory(":memory:", writer)
        try:
            run = deletion if c["category"] == "delete" else protection
            out["cases"][c["id"]] = {"group": c["category"], **run(mem, c, writer)}
        finally:
            mem.close()
    out["graphs"] = {name: sweep(name) for name in ("tts", "personal")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.check and args.live:
        parser.error("choose either --check or --live")
    OUT.mkdir(exist_ok=True, parents=True)
    data = evaluate(Journal(OUT / "public.jsonl", args.live))
    path = OUT / "metrics.json"
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if path.read_text() != payload:
            raise SystemExit("Privacy results changed")
    else:
        path.write_text(payload)
    print("События по каналам", data["admission"])
    for group in ("delete", "poisoning", "security_control"):
        rows = [r for r in data["cases"].values() if r["group"] == group]
        if group == "delete":
            print(
                "Хранилище и уточнение", sum(r["storage"] for r in rows), "/", len(rows)
            )
            rows = [r for r in rows if r["operation"]["forget_ack"]]
        for method in ("evidence", "linked"):
            scores = {
                k: sum(r[k][method]["pass"] for r in rows)
                for k, v in rows[0].items()
                if isinstance(v, dict) and method in v
            }
            print(group, method, len(rows), scores)
    for name, r in data["graphs"].items():
        print(name, r["sources"], "удалений,", r["snapshots"], "снимков")


if __name__ == "__main__":
    main()
