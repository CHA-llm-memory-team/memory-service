"""Rebuild the graph and trace one question. Only model generations are replayed."""

import argparse
from contextlib import closing

from graph_memory import EventWriter
from graph_memory.evidence import context, respond
from graph_memory.models import Journal

from .build import OUT, build
from .evaluate import BUDGET, questions


def snapshot(name):
    writer = EventWriter(Journal(OUT / "v2" / f"{name}.jsonl"))
    service, states = build(name, writer, verbose=False)
    with closing(service):
        failures = [i for i, s in enumerate(states, 1) if s["failure"]]
        return service.graph(), failures


def reader():
    model = Journal(OUT / "v2" / "answers.jsonl")
    model.shared = Journal(OUT / "answers.jsonl").cache
    return model


def ranks(graph, question, result):
    """Rank the same event documents as routes(), before and after expansion."""
    hits = graph.index.scores(question).most_common()
    before = {graph.ids[i]: n for n, (i, _) in enumerate(hits, 1)}
    after = {key: n for n, key in enumerate(result["ranked"], 1)}
    for key in dict.fromkeys([*after, *before]):
        yield key, before.get(key), after.get(key)


def show_routes(graph, question, result, full):
    def label(node):
        return (
            f"{node} ({graph.labels[node]})"
            if node in graph.facts
            else graph.labels[node]
        )

    print("Точки входа  ", ", ".join(map(label, result["anchors"])) or "—")
    for path in result["paths"]:
        print("  ", " → ".join(map(label, path)))
    rows = list(ranks(graph, question, result))
    print(f"\nСобытия с цитатами · после обхода в выдаче {len(result['ranked'])}")
    print("BM25  Граф  Событие и его участники")
    for key, before, after in rows if full else rows[:8]:
        f = graph.facts[key]
        print(
            f"{before or '—':>4}  {after or '—':>4}  {key:<6} {f.relation} · {', '.join(f.labels().values())}"
        )
    if not full and len(rows) > 8:
        print("  …   Все места доступны с флагом --all")


def show_evidence(graph, result):
    print(
        f"\nКонтекст  {len(result['context'])}/{BUDGET} символов, {len(result['ids'])} разных реплик"
    )
    print(result["context"] or "—")
    if "raw" not in result:
        print("\nСвоя формулировка. Выполнен только поиск.")
        return
    print("\nОтвет модели из журнала  ", result["raw"])
    print("Ответ сервиса  ", result["answer"])
    for sid in result["sources"]:
        row = graph.messages[sid]
        print(f"  {sid}  {row['author']} — {row['text']}")


def parse_args():
    prompts = {row["id"]: row["question"] for row in questions()}
    parser = argparse.ArgumentParser(
        description="Пошаговый разбор поиска по сохранённой истории."
    )
    parser.add_argument("case", nargs="?", choices=[*prompts, "tts", "personal"])
    parser.add_argument("--query", help="свой вопрос для поиска без генерации")
    parser.add_argument("--all", action="store_true", help="показать все места событий")
    args = parser.parse_args()
    if args.query is None:
        case = args.case or "t01"
        if case not in prompts:
            parser.error("для выбранного корпуса укажите --query")
        name = "tts" if case.startswith("t") else "personal"
        question = prompts[case]
    else:
        if args.case in prompts or not args.query.strip():
            parser.error(
                'пример своего запроса: tts --query "Кто работает над словарём?"'
            )
        name, question = args.case or "tts", args.query
    return name, question, args.query is None, args.all


def main():
    name, question, replay, full = parse_args()
    graph, failures = snapshot(name)
    print(
        f"{name} · {len(graph.messages)} реплик · {len(graph.facts)} событий · {len(graph.entities)} сущностей"
    )
    if failures:
        print("Отклонены результаты разбора пакетов №", *failures)
    print(question)
    if replay:
        result = respond(graph, question, reader(), BUDGET)
    else:
        result = context(graph, question, BUDGET)
    show_routes(graph, question, result, full)
    show_evidence(graph, result)


if __name__ == "__main__":
    main()
