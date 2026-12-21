"""Query-time retrieval has no model calls. All baselines render identical quotes."""

import math
import re
from collections import Counter
from itertools import combinations

from .graph import line, norm, tokens

# Heuristics fixed before the incremental benchmark. BM25 is normalized to [0, 1].
# Positive terms prefer a direct route, then context, then unrelated lexical hits.
DEFAULT_METHOD = "evidence"
MAX_ANCHORS = 4
MAX_PATHS = 4
DEPTH = 4
BEAM_WIDTH = 24
STEP_COST = 0.22
HUB_COST = 0.07
ANCHOR_MATCH = 0.14
TOP_ANCHOR = 0.08
PATH_BONUS = 0.35
NEIGHBOR_BONUS = 0.05
SHARED_EVIDENCE = 0.22
LEXICAL_FALLBACK = 0.9
FALLBACK_LIMIT = 6
RRF_OFFSET = 60


def entries(g, q):
    words = set(tokens(q))
    found = []
    for n, score in g.names.scores(q).items():
        names = g.aliases.names(n) or (g.labels[n],)
        matches = [
            norm(label)
            for label in names
            if (parts := set(tokens(label))) and parts <= words
        ]
        if not matches:
            continue
        named = any(
            any(k in role for k in ("subject", "topic", "party"))
            for role in g.adj[n].values()
        )
        found.append(
            (n, (named, score + int(any(label in norm(q) for label in matches))))
        )
    entries = [
        n
        for n, _ in sorted(found, key=lambda kv: (not kv[1][0], -kv[1][1], kv[0]))[
            :MAX_ANCHORS
        ]
    ]
    if g.anchor:
        return list(dict.fromkeys([g.anchor, *entries]))[:MAX_ANCHORS]
    return entries


def paths(g, start, end, weights, max_depth=DEPTH, width=BEAM_WIDTH):
    """Bounded beam over simple paths, with a penalty for generic hubs."""
    layer = [(0.0, [start])]
    complete = []
    for _ in range(max_depth):
        options = []
        for score, path in layer:
            for n in g.adj[path[-1]]:
                if n in path:
                    continue
                # A shared quote can link many unrelated claims. Use those edges
                # for local expansion, but never as shortcuts between anchors.
                if g.adj[path[-1]][n] == "source":
                    continue
                value = score + weights[n] - STEP_COST
                if n == end:
                    complete.append((value, path + [n]))
                else:
                    if n not in g.facts:
                        value -= HUB_COST * math.log1p(len(g.adj[n]))
                    options.append((value, path + [n]))
        layer = sorted(options, key=lambda item: (-item[0], item[1]))[:width]
        if not layer:
            break
    return sorted(
        complete, key=lambda item: (-item[0] / len(item[1]), len(item[1]), item[1])
    )[:MAX_PATHS]


def routes(g, q, one=False):
    anchors = entries(g, q)
    weights = event_weights(g, q, anchors)
    picked = best_paths(g, anchors, weights, one)
    ranked = expand(g, picked, weights, one)
    return {"anchors": anchors, "paths": picked, "ranked": ranked}


def event_weights(g, q, anchors):
    semantic = g.index.scores(q)
    high = max(semantic.values(), default=1)
    weights = Counter()
    for key, v in semantic.items():
        weights[key] = v / high + ANCHOR_MATCH * len(set(anchors) & g.adj[key].keys())
    return weights


def best_paths(g, anchors, weights, one):
    variants = []
    for a, b in combinations(anchors, 2):
        for value, path in paths(g, a, b, weights):
            bonus = TOP_ANCHOR * (int(a in anchors[:2]) + int(b in anchors[:2]))
            variants.append((value + bonus, path))
    variants.sort(key=lambda pair: (-pair[0] / len(pair[1]), len(pair[1]), pair[1]))
    if not variants:
        for a in anchors:
            for n in g.adj[a]:
                if n in g.facts:
                    variants.append((weights[n], [a, n]))
        variants.sort(key=lambda pair: -pair[0])
    if not variants:
        variants = [(w, [n]) for n, w in weights.most_common(MAX_PATHS)]
    return [p for _, p in variants[: 1 if one else MAX_PATHS]]


def expand(g, picked, weights, one):
    candidates = Counter()
    for i, p in enumerate(picked):
        for n in p:
            if n in g.facts:
                candidates[n] = max(candidates[n], weights[n] + PATH_BONUS / (1 + i))
            if not one:
                for neighbor, role in g.adj[n].items():
                    if neighbor in g.facts:
                        extra = SHARED_EVIDENCE if role in ("source", "revision") else 0
                        candidates[neighbor] = max(
                            candidates[neighbor],
                            weights[neighbor] + extra + NEIGHBOR_BONUS / (1 + i),
                        )
    if not one:
        # Also retain high-ranking facts reached through aliases or partial subjects.
        for n, v in weights.most_common(FALLBACK_LIMIT):
            candidates[n] = max(candidates[n], v * LEXICAL_FALLBACK)
    return [n for n, w in candidates.most_common() if w > 0]


def fusion(g, q, groups):
    """Reciprocal rank fusion. Retain the source group of a graph hit."""
    text_rank = g.linked.literal.scores(q).most_common()
    scores = Counter()
    bundles = {}
    for i, group in enumerate(groups, 1):
        for sid in group:
            if sid not in bundles:
                bundles[sid] = group
                scores[sid] += 1 / (RRF_OFFSET + i)
    for i, (pos, _) in enumerate(text_rank, 1):
        scores[g.linked.ids[pos]] += 1 / (RRF_OFFSET + i)
    return [bundles.get(sid, [sid]) for sid, _ in scores.most_common()]


def retrieve(g, q, method="graph", budget=640):
    if method in ("lexical", "expanded", "linked"):
        return g.linked.search(q, method, budget)
    if method == "evidence":
        from .evidence import context

        return context(g, q, budget)
    if budget < 1:
        raise ValueError("budget")
    info = {"paths": [], "anchors": [], "ranked": []}
    rows = list(g.messages.values())
    if method == "recent":
        groups = [[m["id"]] for m in reversed(rows)]
    elif method == "bm25":
        scores = g.linked.literal.scores(q)
        groups = [[g.linked.ids[i]] for i, _ in scores.most_common()]
    elif method in ("path", "graph", "fusion"):
        info = routes(g, q, method == "path")
        groups = [g.facts[n].sources for n in info["ranked"]]
        if method == "fusion":
            groups = fusion(g, q, groups)
    else:
        raise ValueError(method)
    selected = set()
    size = 0
    for group in groups:
        fresh = set(group) - selected
        cost = sum(len(line(g.messages[s])) + 1 for s in fresh)
        if cost + size <= budget + 1:
            selected.update(fresh)
            size += cost
    ids = [m["id"] for m in rows if m["id"] in selected]
    context = "\n".join(line(g.messages[s]) for s in ids)
    return dict(**info, ids=ids, context=context)


def answer(g, q, model, method="graph", budget=640):
    if method in ("lexical", "expanded", "linked"):
        from .citations import read

        return read(q, retrieve(g, q, method, budget), model, method)
    if method == "evidence":
        from .evidence import respond

        return respond(g, q, model, budget)
    trace = retrieve(g, q, method, budget)
    prompt = f"Свидетельства:\n{trace['context']}\nВопрос: {q}"
    raw = model("read", prompt).strip()
    value, _, sources = raw.partition("|")
    refs = list(dict.fromkeys(re.findall(r"[\w.-]+", sources.strip().strip("[]"))))
    refs = [r for r in refs if r != "-"]
    invalid = [x for x in refs if x not in trace["ids"]]
    unknown = value.strip() == "?"
    if invalid or not refs or unknown:
        value = "?"
    return dict(
        question=q,
        method=method,
        **trace,
        answer=value.strip(),
        sources=[] if value == "?" else refs,
        invalid=invalid,
        raw=raw,
    )
