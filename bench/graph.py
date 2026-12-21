"""Replay the exact same goal with zero, one and two graph hops."""

import argparse
import json
import subprocess
from pathlib import Path

from memory.graph import Graph
from memory.graph_demo import AUTH, answers, fixture, query
from memory.service import Memory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/graph.json"


def evaluate(choose):
    store = Memory()
    fixture(store)
    rows = []
    for line in (ROOT / "eval/graph.tsv").read_text(encoding="utf-8").splitlines():
        when, text, goal, expected = line.split("\t")
        graph = Graph(store, AUTH, query(text, int(when)))
        row = dict(minute=int(when), text=text, target=goal, expected=expected)

        def select(question, options):
            prompt = dict(question=question, options=list(options))
            reply = choose(prompt)
            row["model"] = dict(**prompt, **reply)
            return reply["raw"].strip().casefold().strip('.«»"')

        actual = graph.ask(select)

        def score(result):
            values = answers(result)
            if result["status"] == "needs_clarification":
                answer = "?"
            elif result["status"] == "unknown":
                answer = "-"
            else:
                answer = ",".join(sorted(str(item["value"]) for item in values))
            ok = answer == expected and (expected == "?" or result["goal"] == goal)
            return dict(answer=answer, status=result["status"], ok=ok, proof=values)

        row["chosen"] = actual["goal"]
        row["depths"] = [
            score(
                graph.search(actual["goal"], depth=d)
                if actual["goal"] is not None
                else actual
            )
            for d in (0, 1, 2)
        ]
        row["given_goal"] = score(graph.search(goal, depth=2))
        rows.append(row)
    store.close()
    return rows


def summary(rows):
    return dict(
        count=len(rows),
        calls=sum("model" in r for r in rows),
        chosen=sum(r["chosen"] == r["target"] and "model" in r for r in rows),
        exact=[sum(r["depths"][d]["ok"] for r in rows) for d in (0, 1, 2)],
        given_goal=sum(r["given_goal"]["ok"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-python", help="Python in the optional MLX environment")
    args = parser.parse_args()
    if args.model_python:
        with subprocess.Popen(
            [args.model_python, "-m", "bench.qwen_graph"],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        ) as proc:

            def choose(prompt):
                print(json.dumps(prompt), file=proc.stdin, flush=True)
                return json.loads(proc.stdout.readline())

            rows = evaluate(choose)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("model process failed")
        OUT.write_text(
            json.dumps(
                dict(summary=summary(rows), rows=rows), ensure_ascii=False, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        replies = iter(r["model"] for r in saved["rows"] if "model" in r)

        def replay(prompt):
            call = next(replies)
            if any(call[k] != v for k, v in prompt.items()):
                raise ValueError("model input changed")
            return dict(raw=call["raw"], input_tokens=call["input_tokens"])

        rows = evaluate(replay)
        if (
            rows != saved["rows"]
            or summary(rows) != saved["summary"]
            or next(replies, None) is not None
        ):
            raise ValueError("graph trace changed")
    print(summary(rows))


if __name__ == "__main__":
    main()
