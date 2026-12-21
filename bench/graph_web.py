"""Build the portable walkthrough from real graph searches and model traces."""

import json
from pathlib import Path

from memory.graph import Graph
from memory.graph_demo import AUTH, NODES, answers, fixture, query
from memory.service import Memory

ROOT = Path(__file__).resolve().parents[1]


def main():
    store = Memory()
    fixture(store)
    frames = {}
    for minute in range(6, 10):
        frame = {}
        for start in [*NODES, "Atlas и Nova"]:
            g = Graph(store, AUTH, query(start, minute))
            frame[start] = {goal: answers(g.search(goal)) for goal in g.options()}
        frames[minute] = dict(
            data=frame,
            edges=[edge for neighbors in g.forward.values() for _, edge in neighbors],
        )
    store.close()
    report = json.loads((ROOT / "results/graph.json").read_text(encoding="utf-8"))
    data = dict(frames=frames, results=report)
    template = (ROOT / "bench/graph.html").read_text(encoding="utf-8")
    bundle = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (ROOT / "results/graph.html").write_text(
        template.replace("/*DATA*/", bundle), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
