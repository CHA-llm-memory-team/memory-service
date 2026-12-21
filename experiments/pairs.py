"""Show exactly which questions account for a difference in strict scores."""

import argparse
import json
from collections import Counter

from .matched import DIR, METHODS, cases

GROUPS = (
    ("Команда TTS", {"tts"}),
    ("Личный ассистент", {"personal"}),
    ("Основная выборка", {"tts", "personal"}),
    ("Музей", {"museum"}),
)


def align(rows):
    by_question = {}
    for row in rows:
        key = (row["domain"], row["id"])
        pair = by_question.setdefault(key, {})
        method = row["method"]
        if method not in METHODS or method in pair:
            raise ValueError(f"unexpected method or duplicate for {key}")
        pair[method] = row
    for key, pair in by_question.items():
        if set(pair) != set(METHODS):
            raise ValueError(f"incomplete pair for {key}")
        left, right = (pair[m] for m in METHODS)
        if left["question"] != right["question"]:
            raise ValueError(f"question mismatch for {key}")
        yield left, right


def cell(text):
    return str(text).replace("|", "&#124;").replace("\n", " ")


def describe(row):
    answer = row["answer"]
    refs = ", ".join(row["sources"]) or "нет ссылок"
    verdict = "зачёт" if row["grounded"] else "нет зачёта"
    return f"{cell(answer)} · {refs} · {verdict}"


def render():
    data = json.loads((DIR / "evaluation.json").read_text())
    pairs = list(align(data["rows"]))
    gold = {(domain, c["id"]): c["evidence"] for domain, c in cases()}
    if gold.keys() != {(a["domain"], a["id"]) for a, _ in pairs}:
        raise ValueError("answer pairs differ from the question set")

    lines = [
        "# На каких вопросах разошлись BM25 и гибрид",
        "",
        (
            "Учитываем верное значение со всеми обязательными ссылками или корректный отказ. "
            "Сравниваем ответы на один и тот же вопрос. Строка «Основная выборка» объединяет "
            "совещания и личную переписку. Музей проверяли отдельно."
        ),
        "",
        "| История | Вопросы | Зачёт у обоих | Только BM25 | Только гибрид | Ни один |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, domains in GROUPS:
        counts = Counter(
            (a["grounded"], b["grounded"]) for a, b in pairs if a["domain"] in domains
        )
        lines.append(
            f"| {name} | {counts.total()} | {counts[True, True]} | "
            f"{counts[True, False]} | {counts[False, True]} | {counts[False, False]} |"
        )
    lines.extend(
        [
            "",
            "## Все расхождения по строгому зачёту",
            "",
            (
                "В таблице приведены ответы после разбора вывода модели и принятые ссылки. "
                "Знак вопроса обозначает отказ. Прочерк в эталоне означает, что ответа в истории нет. "
                "Дополнительные ссылки для известного ответа допустимы."
            ),
            "",
            "| ID | Вопрос | Нужные реплики | BM25 | Гибрид |",
            "|---|---|---|---|---|",
        ]
    )
    for left, right in pairs:
        if left["grounded"] == right["grounded"]:
            continue
        key = (left["domain"], left["id"])
        lines.append(
            f"| {left['id']} | {cell(left['question'])} | {gold[key].replace(',', ', ')} | "
            f"{describe(left)} | {describe(right)} |"
        )
    lines.extend(
        [
            "",
            (
                "[Все ответы и контексты](evaluation.json) · "
                "[Исходные вопросы](../../../experiments/data/queries.tsv) · "
                "[Вопросы о музее](../../../experiments/data/museum.tsv)"
            ),
            "",
            "Команда `python3 -m experiments.verify` воспроизводит оценки из журналов и сверяет эту таблицу.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = DIR / "pairs.md"
    content = render()
    if args.check:
        if output.read_text() != content:
            raise ValueError("outdated paired comparison")
    else:
        output.write_text(content)


if __name__ == "__main__":
    main()
