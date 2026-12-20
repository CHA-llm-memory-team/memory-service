"""Live, local demo with a fresh SQLite file. No model or network after setup."""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .client import respond
from .service import Memory, Scope

USER = Scope("demo", "guest", frozenset({"profile"}))
TREE = dict(tenant_id=USER.tenant, subject_id=USER.subject, tree_id="profile")


def event(eid, hour, text):
    return dict(
        TREE,
        op="ingest",
        event_id=eid,
        occurred_at=f"2026-12-20T{hour:02}:00:00Z",
        text=text,
    )


def render(context):
    return ", ".join(
        f"{r['value']} [{', '.join(r['source_event_ids'])}]"
        for r in map(json.loads, context.splitlines())
    )


def ask(db, query):
    result = db.query(
        USER,
        dict(
            tenant_id=USER.tenant,
            subject_id=USER.subject,
            text=query,
            now="2026-12-20T18:00:00Z",
            token_budget=128,
            allowed_tree_ids=["profile"],
        ),
    )
    print(f"  {query}  →  {respond(result, render)}")
    return result["status"]


def run(path):
    before = event("a", 9, "Я живу в Самаре.")
    preference = event("b", 10, "Предпочитаю примеры на Python.")
    change = event("c", 11, "Я переехал в Тулу.")
    city = "Где я живу?"
    language = "На каком языке показывать примеры?"
    with closing(Memory(path)) as db:
        db.apply(
            USER, dict(TREE, op="create_tree", operation_id="start", name="Профиль")
        )
        print("1. Профиль")
        for item in (before, preference):
            db.apply(USER, item)
            print(" ", item["text"])
        ask(db, city)
        ask(db, language)
        print("\n2. Переезд")
        db.apply(USER, change)
        print(" ", change["text"])
        ask(db, city)
        print("\n3. Удаление")
        receipt = db.apply(
            USER,
            dict(
                TREE,
                op="forget",
                operation_id="erase",
                occurred_at="2026-12-20T12:00:00Z",
                text="Забудь, где я живу.",
            ),
        )
        print(f"  Забудь, где я живу. Удалено версий города — {receipt['deleted']}.")
    with closing(Memory(path)) as db:
        print("\n4. Открываем базу заново")
        duplicate = db.apply(USER, change)
        late = db.apply(USER, dict(change, event_id="late"))
        if not (duplicate.get("duplicate") and late["status"] == "suppressed"):
            raise RuntimeError("Не сработала защита от повтора")
        print(
            "  Событие c уже обработано. Копия с новым ID старше запроса на удаление."
        )
        if ask(db, city) != "unknown" or ask(db, language) != "ok":
            raise RuntimeError("Не удалось подтвердить выборочное удаление")
        print("\n5. Два разных города с одинаковым временем")
        for e in [event("d", 15, "Я живу в Перми."), event("e", 15, "Я живу в Омске.")]:
            db.apply(USER, e)
            print(" ", e["text"])
        if ask(db, city) != "conflict":
            raise RuntimeError("Не обнаружен конфликт")


def main():
    with TemporaryDirectory() as tmp:
        run(Path(tmp) / "demo.sqlite3")


if __name__ == "__main__":
    main()
