"""Exhaust a six-message delivery queue. No LLM, gold labels or wall clock."""

import json
from collections import Counter
from contextlib import closing
from itertools import permutations

from memory.service import Memory, Scope

USER = Scope("lab", "person", frozenset({"profile"}))
OWNER = dict(tenant_id=USER.tenant, subject_id=USER.subject)
TREE = dict(OWNER, tree_id="profile")


def at(hour):
    return f"2026-12-01T{hour:02}:00:00Z"


def message(key, hour, text):
    return dict(TREE, op="ingest", occurred_at=at(hour), event_id=key, text=text)


QUEUE = {
    "first": message("a", 8, "Я живу в Самаре."),
    "both": message("b", 9, "Я живу в Туле. Примеры на Python."),
    "copy": message("c", 9, "Я живу в Туле."),
    "boundary": message("d", 10, "Я живу в Перми."),
    "language": message("e", 11, "Примеры на Rust."),
    "erase": dict(
        TREE,
        op="forget",
        operation_id="f",
        occurred_at=at(10),
        text="Забудь мой город.",
    ),
}


def read(db, hour, text):
    r = db.query(
        USER,
        dict(
            OWNER,
            allowed_tree_ids=["profile"],
            now=at(hour),
            text=text,
            token_budget=128,
        ),
    )
    return r["status"], [json.loads(line) for line in r["memory_context"].splitlines()]


def check_order(order):
    with closing(Memory()) as db:
        db.apply(
            USER, dict(TREE, op="create_tree", operation_id="start", name="profile")
        )
        for key in order:
            receipt = db.apply(USER, QUEUE[key])
            if key == "erase":
                acknowledged = receipt["forget_ack"]
        # The old event is retried with its original ID, as after a lost receipt.
        retry = db.apply(USER, QUEUE["both"])
        failures = []
        if not acknowledged:
            failures.append("missing_ack")
        if not retry.get("duplicate"):
            failures.append("retry")
        for hour, language, source in ((9, "Python", "b"), (12, "Rust", "e")):
            if read(db, hour, "Где я живу?") != ("unknown", []):
                failures.append(f"city_at_{hour}")
            expected = dict(
                tree_id="profile",
                attribute="язык примеров",
                value=language,
                source_event_ids=[source],
            )
            if read(db, hour, "На каком языке показывать примеры?") != (
                "ok",
                [expected],
            ):
                failures.append(f"language_at_{hour}")
        return failures


def probe():
    failed = Counter()
    total = passed = 0
    example = None
    for order in permutations(QUEUE):
        total += 1
        errors = check_order(order)
        failed.update(errors)
        if not errors:
            passed += 1
        elif example is None:
            example = dict(order=order, errors=errors)
    return dict(orders=total, passed=passed, failures=failed, first_failure=example)


if __name__ == "__main__":
    report = probe()
    print(json.dumps(report, indent=2))
    raise SystemExit(int(report["passed"] != report["orders"]))
