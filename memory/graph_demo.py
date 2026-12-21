"""A shared component, a rejected change and a migration. No model required."""

import json

from .graph import Graph
from .service import Memory, Scope

NODES = {
    "Atlas": "проект",
    "Nova": "проект",
    "Pulse": "очередь",
    "Orbit": "очередь",
    "Kafka": "брокер",
    "RabbitMQ": "брокер",
}
AUTH = Scope("demo", "team", frozenset(NODES))
OWNER = dict(tenant_id=AUTH.tenant, subject_id=AUTH.subject)


def at(i):
    return f"2026-01-01T10:{i:02d}:00Z"


def link(i, subject, relation, target):
    return dict(
        OWNER,
        op="link",
        operation_id=f"e{i}",
        occurred_at=at(i),
        tree_id=subject,
        relation=relation,
        target_id=target,
    )


def fact(i, subject, text):
    return dict(
        OWNER,
        op="ingest",
        event_id=f"e{i}",
        occurred_at=at(i),
        tree_id=subject,
        text=text,
    )


EVENTS = [
    link(1, "Atlas", "пишет в", "Pulse"),
    link(2, "Nova", "пишет в", "Pulse"),
    link(3, "Pulse", "работает на", "Kafka"),
    link(4, "Orbit", "работает на", "RabbitMQ"),
    fact(5, "Pulse", "Лимит очереди 150."),
    fact(6, "Orbit", "Лимит очереди 300."),
    fact(7, "Pulse", "Лимит очереди не стали поднимать до 220."),
    fact(8, "Pulse", "Лимит очереди утвердили на уровне 180."),
    link(9, "Nova", "пишет в", "Orbit"),
]


def fixture(store, count=9):
    for node, kind in NODES.items():
        store.apply(
            AUTH,
            dict(
                OWNER,
                op="create_tree",
                operation_id="init",
                tree_id=node,
                name=node,
                kind=kind,
            ),
        )
    for event in EVENTS[:count]:
        store.apply(AUTH, event)


def query(text, when=9):
    return dict(
        OWNER, text=text, allowed_tree_ids=list(NODES), now=at(when), token_budget=2048
    )


def answers(result):
    return [json.loads(line) for line in result["memory_context"].splitlines()]


def explain(item):
    def describe(edge):
        target = edge.get("object", edge.get("value"))
        return f"{edge['subject']} {edge['relation']} {target} ({', '.join(edge['sources'])})"

    return " | ".join(
        ", ".join(map(describe, proof["edges"])) for proof in item["paths"]
    )


def main():
    store = Memory()
    fixture(store, 6)

    def show(text, goal, when):
        result = Graph(store, AUTH, query(text, when)).search(goal)
        print(f"\n{at(when)[11:16]}  {text}")
        for item in answers(result):
            print(f"  {item['value']}    {explain(item)}")
        if result["status"] != "ok":
            print(
                "  Нет общего узла."
                if result["status"] == "unknown"
                else result["status"]
            )

    show("Какая очередь общая у Atlas и Nova?", "очередь", 6)
    show("Кто зависит от Kafka?", "проект", 6)
    for i, event in enumerate(EVENTS[6:], 7):
        if i == 9:
            preview = Graph(store, AUTH, query("Pulse", 8)).search("проект")
        print(f"\ne{i}.", event.get("text", "Nova переходит на Orbit."))
        receipt = store.apply(AUTH, event)
        if receipt["status"] == "unparsed":
            print("Новой версии нет.")
        for project in ("Atlas", "Nova"):
            show(f"Какой лимит у {project}?", "лимит", i)
    show("Кто зависит от Kafka?", "проект", 9)
    show("Какая очередь общая у Atlas и Nova?", "очередь", 9)
    print("\nИсторический срез перед переездом")
    show("Какой лимит у Nova?", "лимит", 8)
    print("\nПопытка изменить лимит Pulse после проверки в 10:08")
    change = dict(
        fact(10, "Pulse", "Лимит очереди 200."), if_versions=preview["versions"]
    )
    try:
        store.apply(AUTH, change)
    except ValueError as exc:
        if str(exc) != "stale_version":
            raise
        print("Состав проектов изменился. Команда отклонена.")
        show("Кто пишет в Pulse?", "проект", 10)
    else:
        raise AssertionError("an obsolete preview was accepted")
    store.close()


if __name__ == "__main__":
    main()
