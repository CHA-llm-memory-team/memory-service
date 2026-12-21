"""JSON Lines interface for a single trusted local process, with optional periodic flush."""

import argparse
import json
import sys
import threading
from pathlib import Path

from .models import Journal
from .policy import SOURCES, check_source
from .search import retrieve
from .store import Memory
from .turns import EventWriter


def dispatch(memory, command, *, source_id="user"):
    check_source(source_id)
    if not isinstance(command, dict):
        raise TypeError("object expected")
    action = command["op"]
    params = {k: v for k, v in command.items() if k != "op"}
    if "source_id" in params:
        raise ValueError("source is assigned by the transport")
    if action == "append":
        return memory.ingest(**params, source_id=source_id)
    if action == "forget":
        return memory.forget(**params, source_id=source_id)
    if source_id != "user":
        raise ValueError("owner required")
    if action == "alerts":
        return memory.alerts()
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
    parser.add_argument(
        "--source-id",
        choices=SOURCES,
        default="user",
        help="trusted channel for this process",
    )
    opt = parser.parse_args()
    if opt.interval is not None and opt.interval <= 0:
        parser.error("--interval must be positive")
    journal = Journal(None, opt.live, opt.model_path)
    memory = Memory(opt.db, EventWriter(journal))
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
                out = {
                    "ok": True,
                    "result": dispatch(
                        memory, json.loads(line), source_id=opt.source_id
                    ),
                }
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
