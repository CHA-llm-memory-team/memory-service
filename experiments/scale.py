"""A separate structural benchmark. No live model and no interpretation of natural language."""

import json
import random
import statistics
import time

from graph_memory import Memory
from graph_memory.search import retrieve

from .build import OUT


def measure(n):
    rng = random.Random(222)
    generated = []

    # Distinct project IDs and repeated names. Filter events by both ends of a relation.
    def substitute(kind, prompt):
        if kind != "write":
            raise AssertionError(kind)
        return json.dumps(generated)

    m = Memory(":memory:", substitute)
    start = time.perf_counter()
    keys = {}
    for i in range(n):
        group = i // 40
        member = i % 40
        a = f"П{group:04d}"
        b = f"У{member:04d}"
        k = f"m{i}"
        generated.append([[k], b, "ведёт", f"З{i:05d}", a, "-", "-"])
        m.append(
            id=k,
            author=b,
            date="2026-03-01",
            conversation=a,
            text=f"{a} {b} задача номер {i}",
        )
        keys[i] = (a, b, k)
        if len(generated) == 200 or i + 1 == n:
            m.flush()
            generated.clear()
    elapsed = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    g = m.graph()
    index_ms = (time.perf_counter() - start) * 1000
    timings = []
    hits = 0
    for i in rng.sample(range(n), 100):
        a, b, k = keys[i]
        start = time.perf_counter()
        trace = retrieve(g, f"{a} {b}", budget=220)
        timings.append((time.perf_counter() - start) * 1000)
        hits += k in trace["ids"]
    m.close()
    return {
        "events": n,
        "nodes": len(g.labels),
        "edges": sum(map(len, g.adj.values())) // 2,
        "correct": hits,
        "queries": len(timings),
        "write_ms": round(elapsed, 2),
        "index_ms": round(index_ms, 2),
        "median_ms": round(statistics.median(timings), 3),
        "p95_ms": round(sorted(timings)[94], 3),
    }


if __name__ == "__main__":
    data = [measure(n) for n in (200, 1000, 4000)]
    print(data)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "scale.json").write_text(json.dumps(data, indent=2) + "\n")
