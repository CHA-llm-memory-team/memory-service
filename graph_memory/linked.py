"""Expand lexical hits through replies and low-degree event links.

No query labels, domain-specific synonyms or model calls. All candidate scores
refer to existing message IDs. The reader always receives verbatim quotes.
"""

import math
from collections import Counter, defaultdict
from itertools import islice

from .citations import pack
from .graph import Index, line, norm, tokens
from .search import routes


def fragments(s):
    """Match inflections on either side of the old five-letter cutoff."""
    for word in norm(s).split():
        if any(c.isdigit() for c in word):
            yield word
        elif len(word) >= 3:
            yield word[:4]
            for i in range(len(word) - 2):
                yield "_" + word[i : i + 3]


def unit(scores):
    top = max(scores.values(), default=1)
    return {i: value / top for i, value in scores.items()}


def aliases(event):
    # Shared terms are soft search links, never persistent entity merges.
    for label in event.labels().values():
        for word in tokens(label):
            if len(word) >= 4 or (len(word) >= 3 and word.isdecimal()):
                yield word
    for word in tokens(event.relation):
        if len(word) >= 3 and any(c.isdigit() for c in word):
            yield word


class LinkedIndex:
    """A read-only index bound to one graph snapshot."""

    def __init__(self, g):
        self.graph = g
        self.ids = list(g.messages)
        self.literal = Index(line(m) for m in g.messages.values())
        self.fuzzy = Index(
            (m["author"] + " " + m["text"] for m in g.messages.values()), fragments
        )
        self.replies = defaultdict(list)
        for left, right in zip(self.ids, self.ids[1:]):
            a, b = g.messages[left], g.messages[right]
            if (a["conversation"], a["date"]) != (b["conversation"], b["date"]):
                continue
            # A local dependency is a retrieval hint, never a factual claim.
            if a["author"] != b["author"] and (
                a["text"].rstrip().endswith("?") or len(norm(b["text"]).split()) <= 4
            ):
                self.replies[left].append(right)
                self.replies[right].append(left)
        self.mentions = defaultdict(list)
        for key, f in g.facts.items():
            for word in sorted(set(aliases(f))):
                self.mentions[word].append(key)

    def neighbors(self, node):
        g = self.graph
        for n, role in g.adj[node].items():
            if n in g.facts:
                yield n, 0.8, role
                continue
            degree = len(g.adj[n])
            if degree <= 12:
                for other in g.adj[n]:
                    if other != node:
                        yield other, 0.74 / math.sqrt(degree - 1), n
        for word in sorted(set(aliases(g.facts[node]))):
            nodes = self.mentions[word]
            if 1 < len(nodes) <= 6:
                for other in nodes:
                    if other != node:
                        yield other, 0.60 / math.sqrt(len(nodes) - 1), "~" + word

    def search(self, q, method="linked", budget=640, *, top_k=None):
        if method not in ("lexical", "expanded", "linked"):
            raise ValueError(method)
        raw = self.literal.scores(q)
        trace = {"anchors": [], "paths": [], "ranked": []}
        if method == "lexical":
            return dict(
                **trace,
                **pack(
                    self.graph,
                    islice((self.ids[i] for i, _ in raw.most_common()), top_k),
                    budget,
                ),
            )
        a, b = unit(raw), unit(self.fuzzy.scores(q))
        text = {
            self.ids[i]: (a.get(i, 0) + b.get(i, 0)) / 2
            for i in sorted(a.keys() | b.keys())
        }
        score = Counter(text)
        bridges = {}
        g = self.graph
        if method == "linked":
            trace = routes(g, q)
            relevance = unit(g.index.scores(q))
            seeds = Counter()
            for i, fid in enumerate(trace["ranked"][:12]):
                seeds[fid] = 0.25 / (i + 1)
            for i, value in relevance.items():
                seeds[g.ids[i]] += value
            for sid, _ in score.most_common(8):
                for fid in g.evidence.get(sid, ()):
                    seeds[fid] = max(seeds[fid], text[sid])
            # Only one expansion. Do not recursively amplify spurious matches.
            support = Counter()
            candidates = seeds.most_common(12)
            for node, value in candidates:
                for sid in g.facts[node].sources:
                    support[sid] = max(support[sid], value)
            for node, value in candidates[:4]:
                for other, weight, via in self.neighbors(node):
                    for sid in g.facts[other].sources:
                        if weight * value > support[sid]:
                            support[sid] = weight * value
                            bridges[sid] = [node, via, other]
            for sid, value in support.items():
                x, y = score[sid], 0.84 * value
                score[sid] = max(x, y) + 0.25 * min(x, y)
        for sid, value in score.most_common(8):
            for other in self.replies.get(sid, ()):
                if score[other] < 0.72 * value:
                    score[other] = 0.72 * value
                    bridges[other] = [sid, "reply", other]
        selected = pack(
            g, islice((sid for sid, _ in score.most_common()), top_k), budget
        )
        return dict(
            **trace,
            **selected,
            bridges={s: bridges[s] for s in selected["ids"] if s in bridges},
        )
