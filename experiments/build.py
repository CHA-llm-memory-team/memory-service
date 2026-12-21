"""Run extraction in isolation. No access to question keys in this process."""

import argparse
from pathlib import Path

from graph_memory import Memory
from graph_memory.models import Journal

ROOT = Path(__file__).parent
OUT = ROOT.parent / "results" / "memory"


def batches(name):
    for block in (ROOT / "data" / (name + ".txt")).read_text().strip().split("\n\n"):
        header, *rows = block.splitlines()
        cid, date = header.split()
        result = []
        for i, s in enumerate(rows, 1):
            author, text = s.split("|", 1)
            result.append(
                {
                    "id": f"{cid}.{i}",
                    "conversation": cid,
                    "date": date,
                    "author": author,
                    "text": text,
                }
            )
        yield result


def build(name, model, *, verbose=True):
    service = Memory(":memory:", model)
    states = []
    for group in batches(name):
        for m in group:
            service.append(**m)
        failure = ""
        try:
            version = service.flush()
        except (ValueError, TypeError) as exc:
            failure = str(exc)
            if verbose:
                print(
                    "EXTRACTION REJECTED",
                    name,
                    group[0]["conversation"],
                    failure[:120],
                    flush=True,
                )
            version = service.quarantine(failure)
        graph = service.graph()
        states.append(dict(**graph.export(), failure=failure, review=service.review()))
        if verbose:
            print(name, version, len(graph.facts), len(graph.labels), flush=True)
    return service, states


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        m = Memory(":memory:", Journal(".cache/pilot.jsonl", args.live))
        for i, (author, text) in enumerate(
            [
                ("Маша", "Для выставки «Весна» мне нужен перевод подписи к картине."),
                ("Витя", "Я помогу."),
                ("Вика", "Доставку картин беру на себя."),
            ]
        ):
            m.append(
                id=f"D1.{i}",
                conversation="test",
                date="2026-02-01",
                author=author,
                text=text,
            )
        m.flush()
        print(m.graph().export())
    else:
        for name in ("tts", "personal"):
            model = Journal(OUT / (name + ".jsonl"), args.live)
            service, states = build(name, model)
            service.close()
