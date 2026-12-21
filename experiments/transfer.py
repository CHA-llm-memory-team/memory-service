"""Cross the wording, amount of background and reader budget. No inference."""

import argparse
import csv
import json
import random
from collections import defaultdict
from statistics import mean

from graph_memory.graph import Fact, Graph, tokens
from graph_memory.linked import LinkedIndex

from .build import ROOT
from .evaluate import save
from .matched import DIR, cases, snapshots

METHODS = ("lexical", "expanded", "linked")
SIZES = (0, 128, 1024, 4096)
BUDGETS = (320, 640, 1280)

# All added messages have their own projects and speakers. They compete for
# lexical matches but cannot change the answers about the original projects.
BACKGROUND = (
    ("переносит", "выпуск", "Сдвигаем выпуск на {d} мая, проверка записей ещё идёт."),
    (
        "согласует",
        "каталог",
        "Кто займётся согласованием каталога до открытия выставки?",
    ),
    ("проверяет", "голос", "Для третьего голоса проверяю тембр и ударения в числах."),
    ("готовит", "сборка", "Сборке {n} разрешили только внутренний доступ."),
    (
        "подтверждает",
        "замер",
        "После исправления время отклика составляет {n} миллисекунд.",
    ),
    (
        "меняет",
        "тренер",
        "С апреля меня тренирует новый наставник, дни занятий остались прежними.",
    ),
    ("помогает", "пилот", "Помогу с пилотом в Уфе. Пока записалось {d} человек."),
    ("отменяет", "поездка", "Вместо поездки в Самару перехожу на удалённую работу."),
    ("обещает", "проверка", "Я обещаю помочь с ручной сверкой записей после релиза."),
    ("переносит", "билеты", "Билеты меняю на {d} мая из-за переноса поездки."),
    (
        "исправляет",
        "архив",
        "Архив голосов хранится на сервере {n}, старый адрес ошибочный.",
    ),
    (
        "заказывает",
        "фотографии",
        "Фотографии с открытия обещаю отправить коллеге после отпуска.",
    ),
    ("собирает", "словарь", "Новый словарь соберу к концу месяца."),
    (
        "ремонтирует",
        "велосипед",
        "Цепь на велосипеде заменю в начале следующей недели.",
    ),
    (
        "назначает",
        "тренировка",
        "Занятия в студии теперь по вторникам, в бассейне по средам.",
    ),
    (
        "отклоняет",
        "предложение",
        "Смену голоса отклонили. Продолжаем пользоваться прежним.",
    ),
    ("отправляет", "подарок", "Подарок ко дню рождения передаю сестре с курьером."),
    (
        "планирует",
        "исправление",
        "Длинные строки исправлю после выхода обновления для телефона.",
    ),
    ("измеряет", "задержка", "Проверяю задержку на смартфоне модели W{n}."),
    ("меняет", "бронь", "Гостиницу отменяю. Жить буду у знакомых из местного бюро."),
)
PEOPLE = (
    "Антон",
    "Кира",
    "Борис",
    "Аркадий",
    "Диана",
    "Артур",
    "Люба",
    "Тихон",
    "Наташа",
    "София",
    "Мирон",
    "Стас",
)
PROJECTS = ("Волна", "Лотос", "Спектр", "Полюс", "Каскад", "Якорь", "Ветер", "Гамма")


def background(g, count, seed=1701):
    if not count:
        return g
    rng = random.Random(seed)
    messages = list(g.messages.values())
    facts = list(g.facts.values())
    for i in range(count):
        relation, obj, phrase = rng.choice(BACKGROUND)
        name = rng.choice(PEOPLE)
        topic = f"{PROJECTS[(i // 8) % len(PROJECTS)]} G{i // 8:04d}"
        text = phrase.format(d=rng.randint(1, 28), n=rng.randint(1000, 9999))
        sid = f"bg{i:05d}"
        messages.append(
            {
                "id": sid,
                "date": f"2026-03-{1 + (i // 8) % 28:02d}",
                "conversation": topic,
                "author": name,
                "text": f"«{topic}». {text}",
            }
        )
        facts.append(
            Fact("bg-f" + str(i), [sid], name, relation, obj, topic, "-", i // 8 + 1)
        )
    return Graph(facts, messages)


def variants():
    with (ROOT / "data/reworded.tsv").open() as f:
        other = {r["id"]: r["question"] for r in csv.DictReader(f, delimiter="\t")}
    source = list(cases())
    if set(other) != {c["id"] for n, c in source if n != "museum"}:
        raise ValueError("unpaired rewording")
    for domain, case in source:
        if case["evidence"] == "-":
            continue
        yield (
            domain,
            case,
            "museum" if domain == "museum" else "original",
            case["question"],
        )
        if domain != "museum":
            yield domain, case, "reworded", other[case["id"]]


def old_pairs():
    data = json.loads((DIR.parent / "v2" / "evaluation.json").read_text())
    hits = {
        m: {r["id"] for r in data["rows"] if r["method"] == m and r["found"]}
        for m in ("bm25", "graph")
    }
    known = {r["id"] for r in data["rows"] if r["found"] is not None}
    a, b = hits["bm25"], hits["graph"]
    return {
        "both": sorted(a & b),
        "only_text": sorted(a - b),
        "only_graph": sorted(b - a),
        "neither": sorted(known - (a | b)),
    }


def run():
    data = snapshots()
    overlap = defaultdict(list)
    sizes = []
    early = defaultdict(lambda: {m: [] for m in METHODS})
    successes = defaultdict(lambda: {m: [] for m in METHODS})
    for domain, base in data.items():
        for count in SIZES if domain != "museum" else [0]:
            g = background(base, count)
            idx = LinkedIndex(g)
            sizes.append(
                {
                    "domain": domain,
                    "background": count,
                    "nodes": len(g.labels),
                    "edges": sum(map(len, g.adj.values())) // 2,
                }
            )
            for name, case, kind, q in variants():
                if name != domain:
                    continue
                gold = set(case["evidence"].split(","))
                if not count:
                    terms = set(tokens(q))
                    reference = set(
                        tokens(
                            " ".join(
                                g.messages[s]["author"] + " " + g.messages[s]["text"]
                                for s in gold
                            )
                        )
                    )
                    overlap[kind].append(len(terms & reference) / max(1, len(terms)))
                    for k in (3, 5):
                        for m in METHODS:
                            top = idx.search(q, m, 640, top_k=k)
                            if gold <= set(top["ids"]):
                                early[(kind, k)][m].append(case["id"])
                for budget in BUDGETS:
                    for m in METHODS:
                        record = idx.search(q, m, budget)
                        if len(record["context"]) > budget:
                            raise ValueError("budget overrun")
                        ids = successes[(kind, count, budget)][m]
                        if gold <= set(record["ids"]):
                            ids.append(case["id"])
    results = []
    for (kind, count, budget), hits in sorted(successes.items()):
        row = {
            "sample": kind,
            "background": count,
            "budget": budget,
            "known": len(overlap[kind]),
            "hits": hits,
        }
        results.append(row)
        if budget == 640:
            print(kind, count, [len(x) for x in hits.values()], flush=True)
    return {
        "early": [
            {"sample": kind, "k": k, "hits": h}
            for (kind, k), h in sorted(early.items())
        ],
        "previous": old_pairs(),
        "sizes": sizes,
        "overlap": {k: round(mean(xs), 4) for k, xs in overlap.items()},
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = DIR / "transfer.json"
    if args.check:
        if json.loads(path.read_text()) != result:
            raise ValueError("transfer results changed")
    else:
        save(path, result)
