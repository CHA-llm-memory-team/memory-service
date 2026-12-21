"""Пример для слайдов 6–10 и 20. Запуск из каталога defense.

python3 -S portal_demo.py

Тест смены базы из tests/test_privacy.py дополнен независимыми репликами о
резервных копиях и задаче DB-42. Ответы модели заданы в Script. Код сервиса
вычисляет граф, индексы, путь, состав контекста и последствия удаления.
"""

import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_memory import Memory
from graph_memory.evidence import respond
from graph_memory.search import event_weights, paths
from tests.test_memory import Script, fact

QUERY = "Какую базу выбрал Портал и кто ведёт задачу DB-42?"
MESSAGES = [
    ("m1", "Максим", "База портала — SQLite."),
    ("m2", "Максим", "Резервные копии портала храним 30 дней."),
    ("m3", "Лена", "Команда утвердила PostgreSQL для портала."),
    ("m4", "Лена", "Миграцию на PostgreSQL по DB-42 ведёт Нина."),
]


def row(i):
    key, author, text = MESSAGES[i - 1]
    return {
        "id": key,
        "conversation": "portal",
        "author": author,
        "text": text,
        "date": "2026-03-01" if i <= 2 else "2026-03-08",
    }


def state(mem):
    graph = mem.graph()
    edges = sum(map(len, graph.adj.values())) // 2
    print(f"Версия {mem.version} · вершин {len(graph.labels)}, рёбер {edges}")
    for f in graph.facts.values():
        print(
            f.id,
            f.subject,
            f.relation,
            f.object,
            f.topic,
            f.sources,
            f"[{f.since}, {f.until or '∞'})",
            f.replaces,
        )
    return len(graph.labels), edges


def trace(mem, model):
    graph = mem.graph()
    full = mem.search(QUERY)
    weights = event_weights(graph, QUERY, full["anchors"])
    ranked = paths(graph, *full["anchors"], weights)
    assert len(ranked) == 1
    score, path = ranked[0]
    assert path == ["n:db 42", "F2.2", "n:postgresql", "F2.1", "n:портал"]
    print("\n3. Поиск", QUERY)
    print(" — ".join(v if v in graph.facts else graph.labels[v] for v in path))
    for k in full["ranked"]:
        print(k, f"вес {weights[k]:.4f}")
    print(f"Оценка на выходе paths(): {score:.4f}")
    assert round(score, 4) == 0.697
    lines = full["context"].splitlines()
    sizes = [len("\n".join(lines[:k])) for k in range(2, len(lines) + 1, 2)]
    assert sizes == [110, 181, 273, 368]
    print("\n4. Отбор блоков", full["ranked"], sizes)
    assert full["ranked"] == ["F2.2", "F1.1", "F2.1", "F1.2"]
    for budget, expected in ((200, {"m1", "m4"}), (280, {"m1", "m3", "m4"})):
        result = mem.search(QUERY, budget=budget)
        assert result["paths"] == full["paths"]
        assert set(result["ids"]) == expected
        print(f"\n{len(result['context'])} из {budget} знаков")
        print(result["context"])
    assert len(model.calls) == 2  # оба вызова нужны для записи
    # Отдельный вызов читателя на снимке не записывает вопрос в базу.
    answer = respond(graph, QUERY, model, 280)
    assert answer["sources"] == ["m4", "m3"]
    print("Тестовый ответ", answer["answer"], answer["sources"])


def run():
    model = Script()
    model.queue = [
        [
            fact("m1", "Портал", "выбрал", "SQLite"),
            fact("m2", "Портал", "хранит копии", "30 дней"),
        ],
        [
            fact("m3", "Портал", "выбрал", "PostgreSQL", old="F1.1"),
            fact("m4", "Нина", "ведёт миграцию на", "PostgreSQL", "DB-42"),
        ],
        "PostgreSQL и Нина|1,3",
    ]
    with closing(Memory(":memory:", model)) as mem:
        print("1. Запись")
        for i in [1, 2]:
            print(row(i)["text"], mem.ingest(**row(i))["status"])
        duplicate = mem.ingest(**row(1))
        assert not model.calls and duplicate["status"] == "duplicate"
        print("Повтор m1", duplicate["status"])
        mem.flush()
        assert state(mem) == (5, 4)

        print("\n2. Обновление")
        for i in [3, 4]:
            print(row(i)["text"], mem.ingest(**row(i))["status"])
        mem.flush()
        assert state(mem) == (10, 10)
        assert set(mem.graph(1).facts) == {"F1.1", "F1.2"}
        assert set(mem.graph(2).facts) == {"F1.2", "F2.1", "F2.2"}
        trace(mem, model)

        print("\n5. Удаление m3")
        request = {
            "id": "d1",
            "conversation": "portal",
            "date": "2026-03-09",
            "event_id": "m3",
        }
        plan = mem.forget(**request, preview=True)
        assert plan["messages"] == ["m1", "m3"] and plan["facts"] == ["F1.1", "F2.1"]
        print("План", plan["messages"], plan["facts"])
        print(mem.forget(**request, expected=plan["plan"]))
        assert state(mem) == (7, 5)
        assert set(mem.graph().facts) == {"F1.2", "F2.2"}
        assert set(mem.graph(1).facts) == {"F1.2"}
        assert set(mem.search(QUERY)["ids"]) == {"m2", "m4"}
        replay = mem.ingest(**row(3))
        print("Повтор m3", replay["status"])
        assert replay["status"] == "suppressed" and len(model.calls) == 3


if __name__ == "__main__":
    run()
