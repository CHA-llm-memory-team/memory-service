"""Query-time retrieval has no model calls. All baselines render identical quotes."""

import math
import re
from collections import Counter
from itertools import combinations

from .graph import Index, line, norm, tokens


def entries(g, q):
    words = set(tokens(q))
    found = []
    for i, score in g.names.scores(q).items():
        n = g.entities[i]
        label = norm(g.labels[n])
        parts = set(tokens(label))
        if not parts or len(words & parts) < len(parts):
            continue
        named = any(
            any(k in role for k in ("subject", "topic", "party"))
            for role in g.adj[n].values()
        )
        found.append((n, (named, score + int(label in norm(q)))))
    return [
        n for n, _ in sorted(found, key=lambda kv: (not kv[1][0], -kv[1][1], kv[0]))[:4]
    ]


def paths(g, start, end, weights, max_depth=4, width=24):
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
                value = score + weights[n] - 0.22
                if n == end:
                    complete.append((value, path + [n]))
                else:
                    if n not in g.facts:
                        value -= 0.07 * math.log1p(len(g.adj[n]))
                    options.append((value, path + [n]))
        layer = sorted(options, key=lambda item: (-item[0], item[1]))[:width]
        if not layer:
            break
    return sorted(
        complete, key=lambda item: (-item[0] / len(item[1]), len(item[1]), item[1])
    )[:4]


def routes(g, q, one=False):
    anchors = entries(g, q)
    semantic = g.index.scores(q)
    high = max(semantic.values(), default=1)
    weights = Counter()
    for i, v in semantic.items():
        key = g.ids[i]
        weights[key] = v / high + 0.14 * len(set(anchors) & g.adj[key].keys())
    variants = []
    for a, b in combinations(anchors, 2):
        for value, path in paths(g, a, b, weights):
            bonus = 0.08 * (int(a in anchors[:2]) + int(b in anchors[:2]))
            variants.append((value + bonus, path))
    variants.sort(key=lambda pair: (-pair[0] / len(pair[1]), len(pair[1]), pair[1]))
    if not variants:
        for a in anchors:
            for n in g.adj[a]:
                if n in g.facts:
                    variants.append((weights[n], [a, n]))
        variants.sort(key=lambda pair: -pair[0])
    if not variants:
        variants = [(w, [n]) for n, w in weights.most_common(4)]
    picked = [p for _, p in variants[: 1 if one else 4]]
    candidates = Counter()
    for i, p in enumerate(picked):
        for n in p:
            if n in g.facts:
                candidates[n] = max(candidates[n], weights[n] + 0.35 / (1 + i))
            if not one:
                for neighbor, role in g.adj[n].items():
                    if neighbor in g.facts:
                        extra = 0.22 if role in ("source", "revision") else 0
                        candidates[neighbor] = max(
                            candidates[neighbor],
                            weights[neighbor] + extra + 0.05 / (1 + i),
                        )
    if not one:
        # Also retain high-ranking facts reached through aliases or partial subjects.
        for n, v in weights.most_common(6):
            candidates[n] = max(candidates[n], v * 0.9)
    ranked = [n for n, w in candidates.most_common() if w > 0]
    return {"anchors": anchors, "paths": picked, "ranked": ranked}


def fusion(g, q, groups):
    """Reciprocal rank fusion. Retain the source group of a graph hit."""
    messages = list(g.messages.values())
    text_rank = Index(line(m) for m in messages).scores(q).most_common()
    scores = Counter()
    bundles = {}
    for i, group in enumerate(groups, 1):
        for sid in group:
            if sid not in bundles:
                bundles[sid] = group
                scores[sid] += 1 / (60 + i)
    for i, (pos, _) in enumerate(text_rank, 1):
        scores[messages[pos]["id"]] += 1 / (60 + i)
    return [bundles.get(sid, [sid]) for sid, _ in scores.most_common()]


def retrieve(g, q, method="graph", budget=640):
    if method in ("lexical", "expanded", "linked"):
        from .linked import LinkedIndex

        return LinkedIndex(g).search(q, method, budget)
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
        scores = Index(line(m) for m in rows).scores(q)
        groups = [[rows[i]["id"]] for i, _ in scores.most_common()]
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
