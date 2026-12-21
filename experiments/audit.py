"""Check both saved runs, input coverage and all citations. Write a readable comparison."""

import argparse
import json
from itertools import chain
from statistics import median

from .build import OUT, batches
from .evaluate import METHODS, evaluate, metrics, questions

LABELS = {
    "recent": "Последние реплики",
    "bm25": "Текстовый поиск BM25",
    "path": "Один путь",
    "graph": "Пути и соседи",
    "fusion": "Граф и BM25",
    "evidence": "Блоки событий",
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def records(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def report(slots):
    folder = OUT / "v2" if slots else OUT
    evaluation = json.loads((folder / "evaluation.json").read_text())
    known = list(questions())
    methods = (*METHODS, "evidence") if slots else METHODS
    rows = evaluation["rows"]
    required = {(r["id"], method) for method in methods for r in known}
    require(
        len(required) == len(rows)
        and {(r["id"], r["method"]) for r in rows} == required,
        "missing rows",
    )
    primary = {
        e["id"]: e
        for name in ("tts", "personal")
        for group in batches(name)
        for e in group
    }
    for case in known:
        require(
            case["evidence"] == "-"
            or set(case["evidence"].split(",")) <= primary.keys(),
            "missing evidence",
        )
    for r in rows:
        require(len(r["context"]) <= evaluation["budget"], "over budget")
        require(
            set(r["ids"]) <= primary.keys() and set(r["sources"]) <= set(r["ids"]),
            "invalid source",
        )
        require(
            all(s[0].lower() == r["id"][0] for s in r["ids"]), "cross-domain evidence"
        )
        require(
            all(primary[s]["text"] in r["context"] for s in r["ids"]), "quote mismatch"
        )
    writes = list(
        chain.from_iterable(
            records(folder / (name + ".jsonl")) for name in ("tts", "personal")
        )
    )
    require(len(writes) == 16, "unexpected number of writes")
    failures = [
        f"{name}/{i}"
        for name, states in evaluation["build"].items()
        for i, s in enumerate(states, 1)
        if s["failure"]
    ]
    reads = records(folder / "answers.jsonl")
    used = {r["key"] for r in rows}
    keys = {r["key"] for r in reads}
    require(len(keys) == len(reads) and keys <= used, "unreferenced read")
    lines = [
        f"## {'Локальные номера' if slots else 'Исходный JSON'}",
        f"Принято пакетов — {16 - len(failures)} из 16. Отклонены — {', '.join(failures) or 'нет'}.",
        f"Обработка пакетов заняла {sum(x['ms'] for x in writes) / 1000:.1f} с суммарно. Для {len(rows)} оценок использованы {len(used)} разных запросов, из них {len(keys)} новых генераций. Остальные входы совпали с ранее сохранёнными.",
        "| Метод | Все источники в контексте / 36 | Совпало значение / 40 | Со ссылками / 40 | Отказы / 4 | Среднее число символов |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        v = evaluation["totals"][method]
        lines.append(
            f"| {LABELS[method]} | {v['found']} | {v['value']} | {v['grounded']} | {v['refusals']} | {v['chars']} |"
        )
    lines += [
        "",
        "Строгий зачёт по каждому сценарию. В каждом по 20 вопросов.",
        "",
        "| Метод | TTS | Личная память | Медиана генерации, мс |",
        "|---|---:|---:|---:|",
    ]
    for method in methods:
        part = [r for r in rows if r["method"] == method]
        values = [
            metrics([r for r in part if r["domain"] == domain])["grounded"]
            for domain in ("tts", "personal")
        ]
        lines.append(
            f"| {LABELS[method]} | {values[0]} | {values[1]} | {median(r['ms'] for r in part):.0f} |"
        )
    return "\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for slots in [False, True]:
        evaluate(check=True, slots=slots)
    content = (
        "# Проверка сохранённых ответов\n\n"
        + report(False)
        + "\n\n"
        + report(True)
        + """

Одинаковый вопрос и тот же посимвольный контекст используют сохранённую генерацию. Время берётся из журнала, загрузка весов и построение индекса в него не включены. Отказы — ответы об отсутствии данных на четырёх специально подобранных вопросах. Они также входят в две метрики из 40. Строгий зачёт требует все заранее указанные ссылки, дополнительные допустимы. В блоках событий ссылки раскрывает программа по выбранному моделью номеру. Формат и инструкция отличаются от первых пяти методов.

Числа относятся к двум открытым синтетическим историям. Лексическое совпадение не доказывает правильность смысла. Состав и ограничения проверки описаны в [протоколе](../../experiments/PROTOCOL.md).
"""
    )
    content = "\n".join(l.rstrip() for l in content.splitlines()) + "\n"
    path = OUT / "comparison.md"
    if args.check:
        require(path.read_text() == content, "comparison is stale")
    else:
        path.write_text(content)
    print("Both runs and all source references verified")


if __name__ == "__main__":
    main()
