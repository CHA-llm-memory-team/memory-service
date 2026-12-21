"""Учебный сценарий из приложения Е к итоговому отчёту.

Запуск из корня проекта через python3 -S -m experiments.gspo_demo.
Для сохранения всей трассы добавьте --json.
Пример использует настоящий поиск и подготовленные вручную записи вместо LLM.
Формула 8, https://arxiv.org/html/2507.18071v1#S4.SS1
"""

import json
import sys
from math import exp, isclose

from graph_memory.store import Memory


def ratio(width):
    # Четыре акустических токена. Логарифмы на местах заполнителей не учитываем.
    delta = [0.002, -0.001, 0.001, 0.002] + [0.0] * (width - 4)
    mask = [1] * 4 + [0] * (width - 4)
    total = sum(d * m for d, m in zip(delta, mask))
    return {
        "width": width,
        "old": exp(total / len(mask)),
        "fixed": exp(total / sum(mask)),
    }


# (сообщение, автор, текст, поля события после списка источников)
MEETINGS = [
    [
        (
            "M01",
            "Мария",
            "В R314 обучаем второй проход синтеза. Первый даёт черновик, второй исправляет произношение.",
            ["R314", "обучает", "второй проход", "синтез речи", "Мария", "-"],
        ),
        (
            "M02",
            "Саша",
            "R314 пока включаем в сравнение с однопроходной моделью.",
            ["R314", "включён", "сравнение", "-", "Саша", "-"],
        ),
    ],
    [
        (
            "M11",
            "Илья",
            "В R314 нашёл MASK17. В GSPO сумму делим на длину с padding, хотя нужны только токены ответа.",
            ["R314", "содержит", "MASK17", "GSPO", "Илья", "-"],
        ),
        (
            "M12",
            "Александр",
            "R314 исключаем из сравнения до проверки исправления.",
            ["R314", "исключён", "сравнение", "-", "Александр", "F1.2"],
        ),
        (
            "M13",
            "Денис",
            "В патче P81 заменил ширину на сумму маски для MASK17.",
            ["Денис", "исправил", "MASK17", "P81", "-", "-"],
        ),
    ],
    [
        (
            "M21",
            "Мария",
            "R327 запустили с P81. Это повтор двухпроходного обучения.",
            ["R327", "использует", "P81", "второй проход", "Мария", "-"],
        ),
        (
            "M22",
            "Анна",
            "На R327 проверила MASK17. При ширине 4, 8 и 16 вес GSPO одинаков.",
            ["Анна", "проверила", "MASK17", "R327", "-", "-"],
        ),
        (
            "M23",
            "Саша",
            "Для сравнения с R327 берём однопроходный R326. Слепое прослушивание ещё не проводили.",
            ["R326", "контроль для", "R327", "прослушивание", "Саша", "-"],
        ),
    ],
]
PEOPLE = {
    "Саша": "person:17",
    "Александр": "person:17",
    "Илья": "person:12",
    "Денис": "person:15",
    "Анна": "person:33",
    "Мария": "person:23",
}
DATES = ["2026-03-03", "2026-03-10", "2026-04-03"]
QUESTION = "Какую ошибку нашли в R314 и кто проверил исправление в R327?"


def background(k):
    for i, area in enumerate(
        (
            "вокодер",
            "фонемы",
            "диаризация",
            "акустика",
            "ударения",
            "экспорт",
            "декодер",
            "корпус",
            "фильтрация",
            "кодек",
            "длительности",
            "дыхание",
            "SNR",
            "интонация",
            "сегментация",
            "шум",
            "выравнивание",
            "ресемплинг",
            "паузы",
            "темп",
        )
    ):
        run = f"R{400 + 20 * k + i}"
        issue = f"T{50 + i}"
        action = ("нашли регрессию", "проверили исправление", "завершили сравнение")[k]
        yield (
            f"B{k}{i:02}",
            "QA",
            f"{area.capitalize()}, {issue}. В {run} {action}.",
            [run, action, issue, area, "-", "-"],
        )


class Prepared:
    def write(self, graph, batch):
        _, allowed = graph.prompt(batch)
        return json.dumps(
            [[[r["id"]], *self.rows[r["id"]]] for r in batch], ensure_ascii=False
        ), allowed


def run():
    ratios = [ratio(w) for w in (4, 8, 16)]
    assert all(isclose(r["fixed"], ratios[0]["fixed"]) for r in ratios)
    assert ratios[0]["old"] > 1.0008 > ratios[1]["old"]
    model = Prepared()
    memory = Memory(":memory:", model)
    history = []
    for k, meeting in enumerate(MEETINGS):
        batch = [*meeting, *background(k)]
        model.rows = {sid: row for sid, _, _, row in batch}
        for sid, author, text, row in batch:
            entities = {
                x: f"run:{x}" for x in row if x.startswith("R") and x[1:].isdigit()
            }
            memory.ingest(
                id=sid,
                conversation="tts",
                date=DATES[k],
                author=author,
                author_id=PEOPLE.get(author),
                text=text,
                entities=entities,
            )
        version = memory.flush()
        graph = memory.graph()
        history.append(
            {
                "version": version,
                "nodes": len(graph.labels),
                "events": len(graph.facts),
                "edges": sum(map(len, graph.adj.values())) // 2,
                "messages": len(graph.messages),
                "active": [
                    f.id
                    for f in graph.facts.values()
                    if f.object == "сравнение" and not f.until
                ],
            }
        )
    assert history[0]["active"] == ["F1.2"] and history[2]["active"] == ["F2.2"]
    assert graph.facts["F1.2"].until == 2
    assert len(memory.resolve("Саша")) == 1
    trace = memory.search(QUESTION)
    lexical = memory.search(QUESTION, method="bm25")
    wide = memory.search(QUESTION, budget=960)
    plain = memory.search(QUESTION, method="graph")
    proof = {"M11", "M22"}
    bridge = ["id:run:R314", "F2.1", "n:mask17", "F3.2", "id:run:R327"]
    assert (
        bridge in trace["paths"] and trace["paths"] == wide["paths"] == plain["paths"]
    )
    assert "M11" not in trace["ids"] and "M22" in trace["ids"]
    memory.close()
    assert all(proof.issubset(out["ids"]) for out in (wide, plain, lexical))
    assert trace["ranked"][4] == "F2.1"
    prefix, fifth = wide["context"].split("[5]", 1)
    block = "[5]" + fifth.split("\n[6]", 1)[0]
    assert 640 - len(prefix) == 133 and len(block) == 152
    return {
        "plain": plain,
        "ratios": ratios,
        "history": history,
        "meetings": MEETINGS,
        "dates": DATES,
        "query": QUESTION,
        "trace": trace,
        "lexical": lexical,
        "wide": wide,
        "labels": graph.labels,
        "adj": dict(graph.adj),
    }


if __name__ == "__main__":
    result = run()
    if "--json" in sys.argv:
        print(json.dumps(result, ensure_ascii=False))
    else:
        for step in result["history"]:
            print(step)
        for row in result["ratios"]:
            print(row)
        print(result["query"])
        print(*result["trace"]["paths"], sep="\n")
        for key in ("trace", "plain", "lexical", "wide"):
            print(key, len(result[key]["context"]))
            print(result[key]["context"])
