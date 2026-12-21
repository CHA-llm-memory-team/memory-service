"""Versioned incidence graph. Events are nodes, roles are labelled edges."""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass


def norm(s):
    return " ".join(re.findall(r"[a-zа-я0-9]+", s.lower().replace("ё", "е")))


def tokens(s):
    # Short prefixes approximate inflected Russian names without a domain dictionary.
    words = []
    for w in norm(s).split():
        if any(c.isdigit() for c in w):
            words.append(w)
        elif len(w) > 2:
            words.append(w[:5] if len(w) > 5 else w[:3])
    return words


def line(m):
    return f"[{m['id']}] {m['date']} {m['author']}: {m['text']}"


@dataclass
class Fact:
    id: str
    sources: list
    subject: str
    relation: str
    object: str
    topic: str
    party: str
    since: int
    replaces: str = ""
    correct: bool = False
    until: int | None = None
    error: bool = False
    qualifier: str = ""
    rejected_refs: tuple = ()

    def labels(self):
        return {
            r: getattr(self, r)
            for r in ("subject", "object", "topic", "party")
            if getattr(self, r) != "-"
        }

    def describe(self):
        return f"{self.id}|{self.subject}|{self.relation}|{self.object}|{self.topic}|{self.party}"


def parse(raw, messages, allowed, version):
    content = (
        raw.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    data, end = json.JSONDecoder().raw_decode(content)
    if content[end:].strip().strip("]"):
        raise ValueError("unexpected data after the array")
    if not isinstance(data, list):
        raise TypeError("need a list")
    if not data:
        return []
    valid = {m["id"] for m in messages}
    updates = []
    seen = set()
    for row in data:
        if not isinstance(row, list) or len(row) != 7:
            raise ValueError(f"invalid record: {row}")
        ids, *rest = row
        if any(isinstance(v, (list, dict)) for v in rest):
            raise ValueError("non-scalar fact field")
        parts = [str(s or "-").strip() for s in rest]
        if any(not s or len(s) > 400 for s in parts):
            raise ValueError("empty field")
        sub, rel, obj, topic, party, prev = parts
        if isinstance(ids, str):
            ids = ids.split(",")
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(x, str) for x in ids)
        ):
            raise ValueError("no source")
        src = list(dict.fromkeys(x.strip().strip("[]") for x in ids))
        # A previous fact identifier is not a primary source. Keep it for audit only.
        rejected = tuple(
            x for x in src if x not in valid and re.fullmatch(r"F[0-9]+[.][0-9]+", x)
        )
        src = [x for x in src if x not in rejected]
        if not src:
            raise ValueError("missing primary source")
        parts.extend(src)
        if not set(src) <= valid or sub == "-" or rel == "-":
            raise ValueError(f"invalid evidence: {row}")
        pid = prev.lstrip("!") if prev != "-" else ""
        qualifier = ""
        if pid and pid not in allowed:
            # Only IDs explicitly offered to the model can invalidate prior facts.
            # Some models place an extra literal (often a date) in the final column.
            if prev.startswith(("!", "F")):
                raise ValueError(f"invalid replacement: {row}")
            qualifier, pid = prev, ""
        if tuple(parts) in seen:
            continue
        seen.add(tuple(parts))
        updates.append(
            Fact(
                f"F{version}.{len(updates) + 1}",
                src,
                sub,
                rel,
                obj,
                topic,
                party,
                version,
                pid,
                prev.startswith("!"),
                qualifier=qualifier,
                rejected_refs=rejected,
            )
        )
    if not updates:
        raise ValueError("empty response")
    return updates


class Index:
    def __init__(self, records, tokenizer=tokens):
        self.tokenizer = tokenizer
        self.rows = list(records)
        self.postings = defaultdict(list)
        self.lengths = []
        for i, s in enumerate(self.rows):
            words = list(self.tokenizer(s))
            self.lengths.append(len(words))
            for w, n in Counter(words).items():
                self.postings[w].append((i, n))
        self.avg = sum(self.lengths) / max(1, len(self.rows)) or 1

    def scores(self, q):
        result = Counter()
        for w in sorted(set(self.tokenizer(q))):
            hits = self.postings.get(w, ())
            idf = math.log(1 + (len(self.rows) - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, n in hits:
                result[i] += (
                    idf
                    * n
                    * 2.2
                    / (n + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.avg))
                )
        return result


class Graph:
    def __init__(self, facts, messages, version=None):
        self.messages = {m["id"]: m for m in messages}
        self.facts = {
            f.id: f
            for f in facts
            if not f.error
            and (version is None or f.since <= version < (f.until or math.inf))
        }
        self.adj = defaultdict(dict)
        self.labels = {}
        self.evidence = defaultdict(list)
        for f in self.facts.values():
            self.labels[f.id] = f.relation
            for role, label in f.labels().items():
                n = "n:" + norm(label)
                if n == "n:":
                    continue
                self.labels.setdefault(n, label)
                self.connect(f.id, n, role)
            for s in f.sources:
                for peer in self.evidence[s]:
                    self.connect(peer, f.id, "source")
                self.evidence[s].append(f.id)
        for f in self.facts.values():
            if f.replaces in self.facts:
                self.connect(f.id, f.replaces, "revision")
        self.ids = list(self.facts)
        self.entities = [n for n in self.labels if n.startswith("n:")]
        self.index = Index(self.document(f) for f in self.facts.values())
        self.names = Index(self.labels[n] for n in self.entities)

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
        return [self.ids[i] for i, _ in self.index.scores(text).most_common(limit)]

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

    def candidates(self, query):
        """Active revisions near the supplied search terms, in stable order."""
        hits = self.nearest(query)
        near = self.neighborhood(hits[:4], 2, 40)
        ids = list(dict.fromkeys(hits + [n for n in near if n in self.facts]))
        return [n for n in ids if not self.facts[n].until][:18]

    def prompt(self, messages):
        multiple = len({m["conversation"] for m in messages}) > 1
        batch = "\n".join(
            (f"({m['conversation']}) " if multiple else "") + line(m) for m in messages
        )
        ids = self.candidates(batch)
        known = "\n".join(self.facts[n].describe() for n in ids)
        return (
            f"Прежние записи (ID|субъект|отношение|объект|тема|участник):\n{known}\nНовые сообщения:\n{batch}",
            ids,
        )

    def export(self):
        return {
            "nodes": self.labels,
            "edges": [
                [k, n, r] for k, a in self.adj.items() for n, r in a.items() if k < n
            ],
            "facts": [asdict(f) for f in self.facts.values()],
        }
