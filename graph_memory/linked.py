"""Expand lexical hits through replies and low-degree event links.

No query labels, domain-specific synonyms or model calls. All candidate scores
refer to existing message IDs. The reader always receives verbatim quotes.
"""

import math
from collections import Counter, defaultdict
from itertools import islice

from .citations import pack
from .graph import Index, line, norm, tokens
from .identity import roles
from .search import routes

# Fixed retrieval heuristics. A direct citation is stronger than an indirect
# mention or a neighboring reply. Normalize text and event scores separately.
DIRECT_LINK = 0.80
ENTITY_LINK = 0.74
ALIAS_LINK = 0.60
REPLY_LINK = 0.72
EVENT_WEIGHT = 0.84
CORROBORATION = 0.25
ROUTE_SEED = 0.25
MAX_ENTITY_DEGREE = 12
MAX_ALIAS_FREQUENCY = 6
SEED_LIMIT = 12
QUOTE_LIMIT = 8
EXPAND_LIMIT = 4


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


def aliases(event, messages):
    # Shared terms are soft search links, never persistent entity merges.
    for _, label, node in roles(event, messages):
        if node.startswith("id:"):
            continue
        for word in tokens(label):
            if len(word) >= 4 or (len(word) >= 3 and word.isdecimal()):
                yield word
    for word in tokens(event.relation):
        if len(word) >= 3 and any(c.isdigit() for c in word):
            yield word


class LinkedIndex:
    """Maintain lexical and fuzzy documents, source adjacency and soft links."""

    def __init__(self, g):
        self.graph = g
        self.ids = {}
        self.positions = {}
        self._next = 0
        self.literal = Index()
        self.fuzzy = Index(tokenizer=fragments)
        self.replies = defaultdict(list)
        self.mentions = defaultdict(list)
        for row in g.messages.values():
            self.append(row)
        for f in g.facts.values():
            self.add_fact(f)

    def append(self, row):
        sid = row["id"]
        i = self._next
        self._next += 1
        prev = self.ids[next(reversed(self.ids))] if self.ids else None
        self.literal.add(i, line(row))
        self.fuzzy.add(i, row["author"] + " " + row["text"])
        self.ids[i] = sid
        self.positions[sid] = i
        if prev is not None:
            self._reply(prev, sid)

    def _reply(self, left, right):
        a, b = self.graph.messages[left], self.graph.messages[right]
        if (a["conversation"], a["date"]) != (b["conversation"], b["date"]):
            return
        if a["author"] != b["author"] and (
            a["text"].rstrip().endswith("?") or len(norm(b["text"]).split()) <= 4
        ):
            self.replies[left].append(right)
            self.replies[right].insert(0, left)

    def remove_messages(self, deleted):
        # Keep document positions stable. Reconnect only pairs split by a removed run.
        for sid in deleted:
            i = self.positions.pop(sid, None)
            if i is None:
                continue
            self.literal.remove(i)
            self.fuzzy.remove(i)
            del self.ids[i]
            for other in self.replies.pop(sid, ()):
                self.replies[other].remove(sid)
                if not self.replies[other]:
                    del self.replies[other]
        prev = None
        gap = False
        for sid in self.graph.messages:
            if sid in deleted:
                gap = True
                continue
            if gap and prev is not None:
                self._reply(prev, sid)
            prev, gap = sid, False

    def add_fact(self, fact):
        for word in sorted(set(aliases(fact, self.graph.messages))):
            self.mentions[word].append(fact.id)

    def remove_fact(self, fact):
        for word in set(aliases(fact, self.graph.messages)):
            self.mentions[word].remove(fact.id)
            if not self.mentions[word]:
                del self.mentions[word]

    def neighbors(self, node):
        g = self.graph
        for n, role in g.adj[node].items():
            if n in g.facts:
                yield n, DIRECT_LINK, role
                continue
            degree = len(g.adj[n])
            if degree <= MAX_ENTITY_DEGREE:
                for other in g.adj[n]:
                    if other != node:
                        yield other, ENTITY_LINK / math.sqrt(degree - 1), n
        for word in sorted(set(aliases(g.facts[node], g.messages))):
            nodes = self.mentions[word]
            if 1 < len(nodes) <= MAX_ALIAS_FREQUENCY:
                for other in nodes:
                    if other != node:
                        yield other, ALIAS_LINK / math.sqrt(len(nodes) - 1), "~" + word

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
            self._expand(q, trace, text, score, bridges)
        for sid, value in score.most_common(QUOTE_LIMIT):
            for other in self.replies.get(sid, ()):
                if score[other] < REPLY_LINK * value:
                    score[other] = REPLY_LINK * value
                    bridges[other] = [sid, "reply", other]
        selected = pack(
            g, islice((sid for sid, _ in score.most_common()), top_k), budget
        )
        return dict(
            **trace,
            **selected,
            bridges={s: bridges[s] for s in selected["ids"] if s in bridges},
        )

    def _expand(self, q, trace, text, score, bridges):
        g = self.graph
        relevance = unit(g.index.scores(q))
        seeds = Counter()
        for i, fid in enumerate(trace["ranked"][:SEED_LIMIT]):
            seeds[fid] = ROUTE_SEED / (i + 1)
        for key, value in relevance.items():
            seeds[key] += value
        for sid, _ in score.most_common(QUOTE_LIMIT):
            for fid in g.evidence.get(sid, ()):
                seeds[fid] = max(seeds[fid], text[sid])
        # Only one expansion. Do not recursively amplify spurious matches.
        support = Counter()
        candidates = seeds.most_common(SEED_LIMIT)
        for node, value in candidates:
            for sid in g.facts[node].sources:
                support[sid] = max(support[sid], value)
        for node, value in candidates[:EXPAND_LIMIT]:
            for other, weight, via in self.neighbors(node):
                for sid in g.facts[other].sources:
                    if weight * value > support[sid]:
                        support[sid] = weight * value
                        bridges[sid] = [node, via, other]
        for sid, value in support.items():
            x, y = score[sid], EVENT_WEIGHT * value
            score[sid] = max(x, y) + CORROBORATION * min(x, y)
