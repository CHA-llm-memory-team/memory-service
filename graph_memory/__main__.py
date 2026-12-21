"""JSON Lines interface for a single trusted local process, with optional periodic flush."""

import argparse
import json
import sys
import threading
from pathlib import Path

from .models import Journal
from .search import retrieve
from .slots import SlotWriter
from .store import Memory


def dispatch(memory, command):
    if not isinstance(command, dict):
        raise TypeError("object expected")
    action = command["op"]
    params = {k: v for k, v in command.items() if k != "op"}
    if action == "append":
        return {"new": memory.append(**params)}
    if action in ("flush", "end"):
        return {"version": memory.flush()}
    if action == "ask":
        params.setdefault("method", "evidence")
        return memory.ask(**params)
    if action == "review":
        return memory.review(**params)
    if action == "graph":
        return memory.graph(**params).export()
    if action == "search":
        with memory.lock:
            memory.flush()
            return retrieve(memory.graph(), **params)
    raise ValueError(f"unknown op {action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--interval", type=float, help="flush interval in seconds")
    parser.add_argument(
        "--live", action="store_true", help="allow local MLX generations"
    )
    parser.add_argument("--model-path", type=Path)
    opt = parser.parse_args()
    if opt.interval is not None and opt.interval <= 0:
        parser.error("--interval must be positive")
    journal = Journal(str(opt.db) + ".jsonl", opt.live, opt.model_path)
    memory = Memory(opt.db, SlotWriter(journal))
    stop = threading.Event()

    def periodic():
        while not stop.wait(opt.interval):
            try:
                memory.flush()
            except (ValueError, TypeError, LookupError, RuntimeError, OSError) as exc:
                print(f"periodic flush failed: {exc}", file=sys.stderr, flush=True)
                return

    timer = threading.Thread(target=periodic) if opt.interval else None
    if timer:
        timer.start()
    try:
        for line in sys.stdin:
            try:
                out = {"ok": True, "result": dispatch(memory, json.loads(line))}
            except (ValueError, TypeError, LookupError, RuntimeError) as exc:
                out = {"ok": False, "error": str(exc)}
            print(json.dumps(out, ensure_ascii=False), flush=True)
    finally:
        stop.set()
        if timer:
            timer.join()
        memory.close()


if __name__ == "__main__":
    main()
