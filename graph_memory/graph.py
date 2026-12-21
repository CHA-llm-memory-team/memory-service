"""Versioned incidence graph. Events are nodes, roles are labelled edges."""

import math
from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import asdict

from .facts import Fact, parse
from .identity import Aliases, entity_key, norm, roles
from .index import Index, tokens

__all__ = ["Fact", "Graph", "Index", "line", "norm", "parse", "tokens"]


def line(m):
    return f"[{m['id']}] {m['date']} {m['author']}: {m['text']}"


class Graph:
    """The live view contains all non-erroneous revisions, including closed ones."""

    def __init__(self, facts, messages, version=None):
        self.messages = {}
        self.facts = {}
        self.adj = defaultdict(dict)
        self.labels = {}
        self.evidence = defaultdict(list)
        self.aliases = Aliases()
        self.index = Index()
        self.names = Index()
        self.anchor = None
        self._linked = None
        visible = [
            f
            for f in facts
            if not f.error
            and (version is None or f.since <= version < (f.until or math.inf))
        ]
        self.extend(messages, visible)

    @property
    def ids(self):
        return list(self.facts)

    @property
    def entities(self):
        return list(self.names.lengths)

    @property
    def linked(self):
        if self._linked is None:
            from .linked import LinkedIndex

            self._linked = LinkedIndex(self)
        return self._linked

    def snapshot(self):
        """Detach public snapshots. No SQL, model calls or retokenization."""
        other = copy(self)
        other.facts = {k: copy(f) for k, f in self.facts.items()}
        for f in other.facts.values():
            f.sources = f.sources.copy()
        other.messages = {k: dict(m) for k, m in self.messages.items()}
        for m in other.messages.values():
            if "entities" in m:
                m["entities"] = m["entities"].copy()
        other.adj = defaultdict(dict, {k: d.copy() for k, d in self.adj.items()})
        other.labels = self.labels.copy()
        other.evidence = defaultdict(
            list, {k: v.copy() for k, v in self.evidence.items()}
        )
        other.aliases = deepcopy(self.aliases)
        other.index = self.index.snapshot()
        other.names = self.names.snapshot()
        other._linked = None
        return other

    def scoped(self, entity_id):
        """Resolve an explicit anchor before ranking, including for text-only readers."""
        node = entity_key(entity_id)
        keys = self.adj.get(node, {})
        facts = [self.facts[k] for k in keys]
        sources = {i for f in facts for i in f.sources}
        subgraph = Graph(
            facts,
            [
                self.messages[k]
                for k in sorted(sources, key=lambda i: self.messages[i]["seq"])
            ],
        )

        subgraph.anchor = node if facts else None
        return subgraph

    def extend(self, messages, facts):
        """Mirror SQLite REPLACE order, including for tied BM25 scores."""
        for f in facts:
            if f.id in self.facts:
                self.discard(f.id)
        for row in messages:
            self.messages[row["id"]] = row
            if self._linked is not None:
                self._linked.append(row)
        for f in facts:
            if not f.error:
                self._insert(f)
        for f in facts:
            if not f.error and f.replaces in self.facts:
                self.connect(f.id, f.replaces, "revision")

    def _insert(self, f):
        self.facts[f.id] = f
        self.labels[f.id] = f.relation
        for role, label, node in roles(f, self.messages):
            if node.startswith("id:"):
                if self.aliases.add(node, f.id, label):
                    self._rename(node)
            elif node not in self.labels:
                self.labels[node] = label
                self.names.add(node, label)
            self.connect(f.id, node, role)
        for sid in f.sources:
            for peer in self.evidence[sid]:
                self.connect(peer, f.id, "source")
                # Cold construction adds revision edges last. A correction can
                # add new support to a peer that already has a successor.
                if f.correct or f.until:
                    edges = self.adj[peer]
                    for node in [n for n, role in edges.items() if role == "revision"]:
                        edges[node] = edges.pop(node)
            self.evidence[sid].append(f.id)
        self.index.add(f.id, self.document(f))
        if self._linked is not None:
            self._linked.add_fact(f)

    def _rename(self, node):
        names = self.aliases.names(node)
        if node in self.labels:
            self.names.remove(node)
        if names:
            self.labels[node] = names[0]
            self.names.add(node, " ".join(names))
        else:
            del self.labels[node]

    def discard(self, key):
        f = self.facts.pop(key)
        self.index.remove(key)
        if self._linked is not None:
            self._linked.remove_fact(f)
        del self.labels[key]
        for sid in f.sources:
            self.evidence[sid].remove(key)
            if not self.evidence[sid]:
                del self.evidence[sid]
        for node in self.adj.pop(key, {}):
            peers = self.adj[node]
            del peers[key]
            if not peers:
                del self.adj[node]
            if node in self.facts:
                continue
            if node.startswith("id:"):
                self.aliases.remove(node, key)
                self._rename(node)
            elif not peers:
                del self.labels[node]
                self.names.remove(node)
            else:
                first = next(iter(peers))
                self.labels[node] = getattr(
                    self.facts[first], peers[first].split("+")[0]
                )

    def forget(self, plan):
        for key in plan.facts:
            if key in self.facts:
                self.discard(key)
        if self._linked is not None:
            self._linked.remove_messages(plan.messages)
        for sid in plan.messages:
            self.messages.pop(sid, None)

    def connect(self, a, b, role):
        if b in self.adj[a]:
            role = "+".join(dict.fromkeys([*self.adj[a][b].split("+"), role]))
        self.adj[a][b] = role
        self.adj[b][a] = role

    def document(self, f):
        return " ".join(
            [*f.labels().values(), f.relation]
            + [line(self.messages[x]) for x in f.sources]
        )

    def nearest(self, text, limit=12):
        return [key for key, _ in self.index.scores(text).most_common(limit)]

    def neighborhood(self, ids, depth=2, limit=24):
        seen = dict.fromkeys(ids)
        layer = list(seen)
        for _ in range(depth):
            new = []
            for n in layer:
                for v in self.adj.get(n, {}):
                    if v not in seen:
                        seen[v] = None
                        new.append(v)
                        if len(seen) >= limit:
                            return list(seen)
            layer = new
        return list(seen)

    def candidates(self, query, messages=()):
        """Active revisions near the supplied search terms, in stable order."""
        hits = self.nearest(query)
        near = self.neighborhood(hits[:4], 2, 40)
        ids = list(dict.fromkeys(hits + [n for n in near if n in self.facts]))
        # For a known author, another spelling of their name is a valid entry.
        # Do not let a namesake become a proposed target for a revision.
        bindings = defaultdict(set)
        for row in messages:
            for label, uid in row.get("entities", {}).items():
                bindings[label].add(entity_key(uid))
        if bindings:
            for node in sorted(set().union(*bindings.values())):
                ids.extend(reversed(self.adj.get(node, {})))
            ids = [k for k in dict.fromkeys(ids) if self._compatible(k, bindings)]
        return [n for n in ids if not self.facts[n].until][:18]

    def _compatible(self, key, bindings):
        for node in self.adj.get(key, {}):
            if node in self.facts:
                continue
            labels = self.aliases.names(node) or (self.labels[node],)
            for label in labels:
                allowed = bindings.get(norm(label))
                if allowed and node not in allowed:
                    return False
        return True

    def prompt(self, messages):
        multiple = len({m["conversation"] for m in messages}) > 1
        batch = "\n".join(
            (f"({m['conversation']}) " if multiple else "") + line(m) for m in messages
        )
        ids = self.candidates(batch, messages)
        known = "\n".join(self.facts[n].describe() for n in ids)
        return (
            f"Прежние записи (ID|субъект|отношение|объект|тема|участник):\n{known}\nНовые сообщения:\n{batch}",
            ids,
        )

    def export(self):
        # A revision can move the first occurrence of a shared entity.
        # Export in first-use order just like a fresh read of the facts table.
        nodes = {}
        for key in self.facts:
            nodes[key] = self.labels[key]
            for n in self.adj.get(key, {}):
                if n not in self.facts:
                    nodes.setdefault(n, self.labels[n])
        return {
            "nodes": nodes,
            **(
                {
                    "aliases": {
                        k: list(self.aliases.names(k)) for k in self.aliases.by_node
                    }
                }
                if self.aliases.by_node
                else {}
            ),
            "edges": [
                [k, n, r] for k, a in self.adj.items() for n, r in a.items() if k < n
            ],
            "facts": [asdict(f) for f in self.facts.values()],
        }
