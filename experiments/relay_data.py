"""Fixture factory and independent checks for planted multi-hop questions."""

import csv
import json
import random
from collections import defaultdict, deque
from dataclasses import dataclass

from graph_memory.graph import Fact, Graph
from graph_memory.relay import Request, mentions

from .build import ROOT

LAYERS = 12
COLUMNS = 12
DEPTHS = (3, 4, 5)
SHAPES = ("chain", "ring", "mixed")
CHANNELS = ("события", "метрики", "ошибки")


@dataclass(frozen=True)
class Case:
    req: Request
    path: tuple
    end: str


def validate(graph, sample):
    """Reject the entire benchmark on a bad fixture, never drop a hard case."""
    full = defaultdict(set)
    by_direction = defaultdict(list)
    for f in graph.facts.values():
        a, b = f.subject, f.object
        sid = f.sources[0]
        if sorted(mentions(graph.messages[sid]["text"])) != sorted([a, b]):
            raise ValueError(f"mismatched quote {sid}")
        full[a].add(b)
        full[b].add(a)
        by_direction[(a, f.relation, False)].append((sid, b))
        by_direction[(b, f.relation, True)].append((sid, a))
    for case in sample:
        req = case.req
        key = req.start
        if mentions(req.question) != [key]:
            raise ValueError("unexpected names in question")
        for expected in case.path:
            options = by_direction[(key, req.relation, req.reverse)]
            if len(options) != 1 or options[0][0] != expected:
                raise ValueError("ambiguous chain or incorrect source")
            key = options[0][1]
        if (
            key != case.end
            or len(case.path) != req.steps
            or len(set(case.path)) != req.steps
        ):
            raise ValueError("broken chain")
        queue = deque([(req.start, 0)])
        visited = {req.start}
        while queue:
            u, depth = queue.popleft()
            if u == case.end:
                if depth != req.steps:
                    raise ValueError("shortcut in the untyped graph")
                break
            for neighbor in full[u] - visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))
        else:
            raise ValueError("unreachable endpoint")


def question(start, kind, reverse, h):
    if reverse:
        q = f"Какой сервис отправил {kind} ровно за {h} передач до сервиса «{start}»?"
    else:
        q = f"Какой сервис получит {kind} после {h} передач от сервиса «{start}»?"
    return Request(
        start, kind, reverse, h, q + " Назови только конечное имя и укажи все звенья."
    )


def world(seed, shape):
    if shape not in SHAPES:
        raise ValueError(shape)
    rng = random.Random(seed)
    channels = rng.sample(CHANNELS, len(CHANNELS))
    codes = [f"U{x}" for x in rng.sample(range(10000, 99999), LAYERS * COLUMNS)]
    grid = [codes[i : i + COLUMNS] for i in range(0, len(codes), COLUMNS)]
    rows = []
    facts = []
    links = {}
    # Shuffle source IDs independently of layers, codes, channel and direction.
    names = iter(rng.sample(range(100000, 999999), len(codes) * len(CHANNELS)))
    for i, layer in enumerate(grid):
        target = grid[(i + 1) % LAYERS]
        permutation = rng.sample(range(COLUMNS), COLUMNS)
        offsets = [0, *rng.sample(range(1, COLUMNS), len(CHANNELS) - 1)]
        for label, offset in zip(channels, offsets, strict=True):
            for j, a in enumerate(layer):
                b = target[permutation[(j + offset) % COLUMNS]]
                sid = f"m{next(names)}"
                text = rng.choice(
                    [
                        f"«{a}» передаёт {label} в «{b}».",
                        f"«{b}» принимает {label} от «{a}».",
                    ]
                )
                if shape == "chain" and i == LAYERS - 1:
                    continue
                if label != channels[0] and shape != "mixed":
                    continue
                rows.append(
                    {
                        "id": sid,
                        "text": text,
                        "author": "Узел",
                        "date": "2026-03-01",
                        "conversation": sid,
                    }
                )
                facts.append(Fact("f" + sid, [sid], a, label, b, "-", "-", 1))
                if label == channels[0]:
                    links[(a, False)] = (sid, b)
                    links[(b, True)] = (sid, a)
    rng.shuffle(rows)
    rng.shuffle(facts)
    cases = []
    for rev in (False, True):
        # For rings, start at an interior position. Endpoints of the chains
        # and interior positions of rings differ by exactly one layer.
        layer = 0 if shape == "chain" else 1
        for start in grid[-layer - 1 if rev else layer]:
            node = start
            path = []
            for h in range(1, max(DEPTHS) + 1):
                sid, node = links[(node, rev)]
                path.append(sid)
                if h in DEPTHS:
                    cases.append(
                        Case(question(start, channels[0], rev, h), tuple(path), node)
                    )
    g = Graph(facts, rows)
    validate(g, cases)
    return g, cases


def transcripts():
    rows = []
    with (ROOT / "data/relays.tsv").open() as f:
        counter = defaultdict(int)
        for r in csv.DictReader(f, delimiter="\t"):
            group = r["meeting"]
            counter[group] += 1
            rows.append(
                {
                    "id": group + str(counter[group]),
                    "text": r["text"],
                    "author": r["author"],
                    "conversation": group,
                    "date": f"2026-04-{1 + 7 * (ord(group) - ord('A')):02d}",
                }
            )
    return rows


def manual():
    gold = json.loads((ROOT / "data/relays_gold.json").read_text())
    facts = []
    sample = []
    for ch in ("аудио", "логи"):
        nodes = gold["nodes"] if ch == "аудио" else gold["nodes"][::-1]
        for j, sid in enumerate(gold[ch]):
            facts.append(
                Fact("f" + sid, [sid], nodes[j], ch, nodes[j + 1], "-", "-", 1)
            )
        for reverse in (False, True):
            for pos in (7, 11) if reverse else (1, 5):
                for h in DEPTHS:
                    ids = (
                        gold[ch][pos - h : pos][::-1]
                        if reverse
                        else gold[ch][pos : pos + h]
                    )
                    q = question(nodes[pos], ch, reverse, h)
                    sample.append(
                        Case(q, tuple(ids), nodes[pos - h if reverse else pos + h])
                    )
    g = Graph(facts, transcripts())
    validate(g, sample)
    return g, sample
