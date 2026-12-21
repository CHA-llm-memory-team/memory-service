"""Run unchanged against either checkout, from its root via python3 -S - < ..."""

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path

from graph_memory import Memory
from graph_memory.__main__ import dispatch


def sample(i):
    sid, project, member = f"m{i}", f"П{i // 40:04}", f"У{i % 40:04}"
    task = f"З{i:05}"
    msg = {
        "id": sid,
        "conversation": project,
        "author": member,
        "date": "2026-03-01",
        "text": f"{project} · {member} ведёт задачу {task}.",
    }
    return msg, [[sid], member, "ведёт", task, project, "-", "-"]


def measure(n, runs):
    raw = None

    def fixed_model(kind, prompt):
        assert kind == "write"
        return raw

    def append(start, count):
        nonlocal raw
        facts = []
        for i in range(start, start + count):
            msg, fact = sample(i)
            memory.append(**msg)
            facts.append(fact)
        raw = json.dumps(facts, ensure_ascii=False)
        return memory.flush()

    samples = {k: [] for k in ("append_flush", "search", "linked", "snapshot")}
    digest = hashlib.sha256()

    def timed(name, fn, record):
        start = time.perf_counter_ns()
        value = fn()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if record:
            samples[name].append(round(elapsed, 5))
        return value

    with closing(Memory(":memory:", fixed_model)) as memory:
        for i in range(0, n, 200):
            append(i, min(200, n - i))
        # One untimed warm-up, then interleave writes and reads. Vary queries.
        for j, i in enumerate(random.Random(912).sample(range(n), runs + 1)):
            version = timed("append_flush", lambda j=j: append(n + j, 1), j)
            assert version == math.ceil(n / 200) + j + 1
            for key, method, idx in [
                ("search", "evidence", n + j),
                ("linked", "linked", i),
            ]:
                msg, fact = sample(idx)
                cmd = {
                    "op": "search",
                    "q": f"{msg['conversation']} {fact[3]}",
                    "method": method,
                    "budget": 640,
                }
                result = timed(key, lambda cmd=cmd: dispatch(memory, cmd), j)
                assert msg["id"] in result["ids"], (key, idx)
                digest.update(json.dumps(result, sort_keys=True).encode())
            graph = timed("snapshot", memory.graph, j)
            assert len(graph.facts) == n + j + 1
        digest.update(json.dumps(graph.export(), sort_keys=True).encode())
    return {"start": n, "digest": digest.hexdigest(), "ms": samples}


def stats(data):
    for row in data["rows"]:
        for name, values in row["ms"].items():
            print(
                row["start"],
                name,
                "median",
                round(statistics.median(values), 3),
                "p95",
                round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--compare", type=Path)
    opt = parser.parse_args()
    data = {
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "system": platform.system(),
        "runs": 25,
        "rows": [],
    }
    for size in (200, 1000, 4000):
        data["rows"].append(measure(size, data["runs"]))
        stats({"rows": data["rows"][-1:]})
    if opt.check:
        root = Path(__file__).resolve().parents[1] / "results/memory/incremental"
        opt.compare = root / "before.json"
        saved = json.loads((root / "after.json").read_text())
        if [r["digest"] for r in data["rows"]] != [r["digest"] for r in saved["rows"]]:
            raise SystemExit("Current results differ from the saved incremental run")
    else:
        opt.out.write_text(json.dumps(data, indent=2) + "\n")
    if opt.compare:
        baseline = json.loads(opt.compare.read_text())
        if [r["digest"] for r in data["rows"]] != [
            r["digest"] for r in baseline["rows"]
        ]:
            raise SystemExit("Search traces or final graphs differ")
        print("All search traces and final graphs match.")


if __name__ == "__main__":
    main()
