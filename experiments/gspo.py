"""Run the transcript-only GSPO case through the production ingestion and search paths."""

import argparse
import hashlib
import json
from pathlib import Path

from graph_memory.models import Journal
from graph_memory.store import Memory
from graph_memory.turns import EventWriter

ROOT = Path(__file__).resolve().parents[1] / "results/memory/gspo"
QUESTION = "Какую ошибку нашли в R314 и кто проверил исправление в R327?"
# The first request uses the defaults from Memory.ask. Controls use the same
# frozen graph and isolated questions, with one reader call per trial.
TRIALS = [
    (m, b)
    for b in (640, 3200)
    for m in ("evidence", "graph", "bm25", "lexical", "linked")
]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def load_meetings(path):
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = json.loads(line)
        if set(m) != {"date", "start", "turns"}:
            raise ValueError("unexpected metadata")
        messages = []
        for j, t in enumerate(m["turns"], 1):
            if set(t) != {"author", "text"}:
                raise ValueError("only transcript fields are permitted")
            messages.append(
                dict(id=f"M{i:02}.{j:02}", conversation=f"M{i:02}", date=m["date"], **t)
            )
        yield messages


def build(root, live=False, check=False):
    src = root / "transcripts.jsonl"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != (root / "sha256.txt").read_text().split()[0]:
        raise ValueError("transcript hash mismatch")
    meetings = list(load_meetings(src))
    engine = Journal(root / "calls.jsonl", live=live)
    model = EventWriter(engine)
    mem = Memory(":memory:", model)
    history = []
    for i, batch in enumerate(meetings, 1):
        for msg in batch:
            if not mem.append(**msg):
                raise ValueError("unexpected admission failure: " + msg["id"])
        before = len(engine.used)
        error = None
        try:
            mem.flush()
        except (TypeError, ValueError) as exc:
            if len(engine.used) != before + 1:
                raise
            # The research harness preserves the transcript after a rejected
            # batch. Never repair model output or resubmit a meeting.
            error = str(exc)
            mem.quarantine(error)
        assert len(engine.used) == before + 1
        g = mem.graph()
        info = {
            "batch": i,
            "date": batch[0]["date"],
            "turns": len(batch),
            "version": mem.version,
            "events": len(g.facts),
            "nodes": len(g.labels),
            "edges": sum(map(len, g.adj.values())) // 2,
            "review": mem.review(),
            "key": engine.used[-1]["key"],
            "error": error,
        }
        history.append(info)
        print(
            f"{i}/{len(meetings)} {info['date']} nodes={info['nodes']} events={info['events']} edges={info['edges']} {error or ''}",
            flush=True,
        )
        if not check:
            save(root / "history.json", history)
    graph = mem.graph().export()
    if not check:
        save(root / "graph.json", graph)
    size = len(engine.used)
    results = []
    for k, (method, budget) in enumerate(TRIALS):
        options = {} if k == 0 else {"method": method, "budget": budget}
        # Every trial starts on a private copy of the exact same database.
        trial = Memory(":memory:", model)
        mem.db.backup(trial.db)
        r = trial.ask(
            id=f"Q{k}",
            conversation="review",
            date="2026-04-04",
            author="Инженер",
            text=QUESTION,
            **options,
        )
        assert r["version"] == len(meetings) and r["method"] == method
        assert len(engine.used) == size + k + 1
        results.append(dict(budget=budget, key=engine.used[-1]["key"], **r))
        print(method, budget, r["answer"], r["sources"], flush=True)
        trial.close()
    assert mem.graph().export() == graph
    mem.close()
    if check:
        for name, value in (
            ("history", history),
            ("graph", graph),
            ("answers", results),
        ):
            # Dataclass values may include tuples. Replay compares the serialized form.
            recorded = json.loads((root / (name + ".json")).read_text())
            assert recorded == json.loads(json.dumps(value)), name
        assert set(engine.cache) == {r["key"] for r in engine.used}
        print("Verified saved requests, graph, paths, contexts and answers.")
    else:
        save(root / "answers.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--check", action="store_true")
    args = cli.parse_args()
    build(args.root, args.live, args.check)
