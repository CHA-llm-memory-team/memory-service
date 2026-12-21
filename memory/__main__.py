"""Local JSONL adapter. Set capabilities on the command line, never in the request."""

import argparse
import json
import sqlite3
import sys

from .graph import Graph
from .service import POLICY, Memory, Scope, pack


def main():
    parser = argparse.ArgumentParser(
        description="One JSON object per line. Use op=query for reads."
    )
    parser.add_argument("--db", required=True)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--tree", action="append", required=True)
    parser.add_argument("--source", choices=POLICY.keys(), default="user")
    args = parser.parse_args()
    scope = Scope(args.tenant, args.subject, frozenset(args.tree), args.source)
    service = Memory(args.db)
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError()
                if request.get("op") == "graph":
                    result = Graph(service, scope, request).search(
                        request.get("goal"), depth=request.get("depth", 3)
                    )
                else:
                    result = (
                        service.query if request.get("op") == "query" else service.apply
                    )(scope, request)
            except PermissionError:
                result = {"error": "forbidden"}
            except (TypeError, ValueError, OverflowError) as exc:
                known = {
                    "stale_version",
                    "id_conflict",
                    "unknown_tree",
                    "tree_exists",
                    "candidate_limit",
                }
                result = {"error": str(exc) if str(exc) in known else "invalid_request"}
            except sqlite3.OperationalError:
                result = {"error": "storage_unavailable"}
            print(pack(result), flush=True)
    finally:
        service.close()


if __name__ == "__main__":
    main()
