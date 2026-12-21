"""Structural test only. The transport supplies known IDs, not predictions by a model."""

import argparse
import json
from collections import defaultdict
from contextlib import closing
from itertools import combinations
from math import comb

from graph_memory import Memory

from .build import OUT

NAMES = (
    ("Саша", "Александр"),
    ("Миша", "Михаил"),
    ("Ваня", "Иван"),
    ("Паша", "Павел"),
    ("Вова", "Владимир"),
    ("Маша", "Мария"),
    ("Лена", "Елена"),
    ("Оля", "Ольга"),
    ("Юра", "Юрий"),
    ("Даша", "Дарья"),
    ("Коля", "Николай"),
    ("Катя", "Екатерина"),
)


def run(identified):
    # Every person appears three times, using two forms of their name.
    batch = []
    owners = {}

    def fixed(kind, prompt):
        assert kind == "write"
        return json.dumps(batch, ensure_ascii=False)

    with closing(Memory(":memory:", fixed)) as service:
        for turn in range(3):
            batch.clear()
            for i in range(120):
                short, full = NAMES[i % len(NAMES)]
                label = full if turn == 1 else short
                uid = f"person:{i}"
                sid = f"{turn}.{i}"
                project = f"П{turn}{i:03}"
                service.append(
                    id=sid,
                    conversation=f"meet{turn}",
                    date=f"2026-03-0{turn + 1}",
                    author=label,
                    author_id=uid if identified else None,
                    text=f"Веду {project}",
                )
                batch.append([[sid], label, "ведёт", project, "-", "-", "-"])
                owners[sid] = uid
            service.flush()
        graph = service.graph()
        groups = defaultdict(list)
        for key, f in graph.facts.items():
            (participant,) = (
                n for n, role in graph.adj[key].items() if role == "subject"
            )
            groups[participant].append(owners[f.sources[-1]])
        pairs = [a == b for group in groups.values() for a, b in combinations(group, 2)]
        truth = 120 * comb(3, 2)
        return {
            "people": 120,
            "messages": len(owners),
            "subject_nodes": len(groups),
            "correct_pairs": sum(pairs),
            "false_merges": len(pairs) - sum(pairs),
            "missed_pairs": truth - sum(pairs),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = {"names": run(False), "with_author_id": run(True)}
    path = OUT / "incremental" / "identity.json"
    text = json.dumps(output, indent=2) + "\n"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Identity grouping changed")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
