"""Isolate one missing identifier. Structured input bypasses all extraction."""

import argparse
import json
import random

from graph_memory.graph import Fact, Graph, tokens
from graph_memory.linked import LinkedIndex

from .evaluate import BUDGET, save
from .matched import DIR

# The only shuffled relationship is between orders, shipments and destinations.
# Every query set includes a direct look-up, an explicit pair and a hidden join.
SEEDS = (181, 359, 947)
METHODS = ("lexical", "expanded", "feedback", "linked")


def fixtures(seed, n=256):
    rng = random.Random(seed)

    def codes(tag):
        return [f"{tag}{i:05d}" for i in rng.sample(range(10000, 99999), n)]

    pairs = list(zip(codes("R"), codes("S"), codes("D"), strict=True))
    messages = []
    facts = []
    trials = []
    for i, (order, parcel, office) in enumerate(pairs):
        first, second = f"e{2 * i}", f"e{2 * i + 1}"
        for sid, start, action, end in [
            (first, order, "входит в отправление", parcel),
            (second, parcel, "направлено в пункт", office),
        ]:
            messages.append(
                {
                    "id": sid,
                    "date": "2026-03-01",
                    "conversation": sid,
                    "author": "Склад",
                    "text": f"{start} {action} {end}.",
                }
            )
            facts.append(Fact("f" + sid, [sid], start, action, end, "-", "-", 1))
        trials.append(
            [
                ("direct", f"В какой пункт направлено отправление {parcel}?", {second}),
                (
                    "explicit",
                    f"В какой пункт направлен заказ {order} через отправление {parcel}?",
                    {first, second},
                ),
                ("hidden", f"В какой пункт направлен заказ {order}?", {first, second}),
            ]
        )
    rng.shuffle(messages)
    rng.shuffle(facts)
    return Graph(facts, messages), trials


def feedback(index, q):
    # Stronger text control: expand the query using the rarest new terms
    # from the top quote. No use of graph structure or expected answers.
    ranked = index.literal.scores(q).most_common(1)
    if ranked:
        sid = index.ids[ranked[0][0]]
        text = index.graph.messages[sid]["text"]
        terms = set(tokens(text)) - set(tokens(q))
        extra = sorted(terms, key=lambda t: (len(index.literal.postings[t]), t))[:2]
        q = " ".join([q, *extra])
    return index.search(q, "lexical", BUDGET)


def run():
    output = []
    for seed in SEEDS:
        g, trials = fixtures(seed)
        idx = LinkedIndex(g)
        scores = {}
        for group in trials[:32]:
            for kind, q, gold in group:
                tally = scores.setdefault(kind, dict.fromkeys(METHODS, 0))
                for method in METHODS:
                    row = (
                        feedback(idx, q)
                        if method == "feedback"
                        else idx.search(q, method, BUDGET)
                    )
                    tally[method] += int(gold <= set(row["ids"]))
        output.append(
            {
                "seed": seed,
                "nodes": len(g.labels),
                "messages": len(g.messages),
                "per_group": 32,
                "scores": scores,
            }
        )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    print(result)
    path = DIR / "hops.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError("join experiment changed")
    else:
        save(path, result)
