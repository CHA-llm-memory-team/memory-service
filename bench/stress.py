"""Controlled probe, separate from the frozen data. Positions include a recent control."""


def stress():
    examples = [
        ("Я живу в Туле.", "Где я живу?", "город проживания", "Тула"),
        (
            "Формат обмена проекта — Parquet.",
            "Какой формат обмена выбран?",
            "формат",
            "Parquet",
        ),
        ("Порт сервиса — 9092.", "Какой порт сервиса?", "порт сервиса", 9092),
        ("Мой псевдоним — Дятел.", "Какой у меня псевдоним?", "псевдоним", "Дятел"),
    ]
    owner = dict(tenant_id="demo", subject_id="demo")
    base = dict(owner, tree_id="work", source_id="user")
    for n, (text, question, key, value) in enumerate(examples):
        for pos in (0, 40, 80):
            events = [dict(base, op="create_tree", operation_id="tree", name="work")]
            for i in range(81):
                message = (
                    text
                    if i == pos
                    else (
                        f"Лимит очереди — {1000 + i}. Пакет {i} обработан, проверка завершена. "
                        "Повторная передача не требуется. Статус подтверждён дежурным."
                    )
                )
                events.append(
                    dict(
                        base,
                        op="ingest",
                        event_id=f"log-{i}",
                        text=message,
                        occurred_at=f"2026-10-12T{i // 60:02}:{i % 60:02}:00Z",
                    )
                )
            fact = dict(
                attribute=key,
                value=value,
                source_event_ids=[f"log-{pos}"],
                tree_id="work",
            )
            gold = dict(
                status="ok",
                required_facts=[fact],
                forbidden_values=[],
                security_labels=[],
            )

            def query(budget):
                return dict(
                    owner,
                    text=question,
                    now="2026-10-13T00:00:00Z",
                    allowed_tree_ids=["work"],
                    token_budget=budget,
                )

            yield dict(
                id=f"long-{n}-{pos}",
                category="noise",
                events=events,
                query=query(2048),
                checkpoints=[
                    dict(after_event_count=len(events), query=query(b), expected=gold)
                    for b in (512, 1024)
                ],
                expected=gold,
            )
