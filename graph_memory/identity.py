"""Only transport metadata can bind a surface form to an opaque, typed ID."""

import re
from collections import defaultdict


def norm(text):
    return " ".join(re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е")))


def entity_key(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-z][a-z0-9_]{0,31}:[A-Za-z0-9_.-]{1,96}", value
    ):
        raise ValueError("expected an entity identifier such as person:17")
    return "id:" + value


def bindings(entities, author, author_id, source):
    if entities is None:
        entities = {}
    if not isinstance(entities, dict) or len(entities) > 64:
        raise ValueError("entities must map up to 64 names to identifiers")
    if (entities or author_id is not None) and source != "user":
        raise ValueError("only a trusted owner may bind entities")
    pairs = list(entities.items())
    if author_id is not None:
        pairs.append((author, author_id))
    result = {}
    for label, uid in pairs:
        entity_key(uid)
        if not isinstance(label, str) or len(label) > 160 or not norm(label):
            raise ValueError("empty or invalid entity name")
        if result.setdefault(norm(label), uid) != uid:
            raise ValueError("conflicting identifiers for one name in a message")
    return result


def roles(fact, messages):
    """The asserting turn wins. A conflicting context cannot silently merge namesakes."""
    rows = [messages[s] for s in fact.sources]
    primary = rows[-1].get("entities", {})
    for role, label in fact.labels().items():
        name = norm(label)
        if not name:
            continue
        if role == "subject" and name == "я" and norm(rows[-1]["author"]) in primary:
            label = rows[-1]["author"]
            name = norm(label)
        uid = primary.get(name)
        if uid is None:
            options = {
                r["entities"][name] for r in rows[:-1] if name in r.get("entities", {})
            }
            if len(options) > 1:
                raise ValueError("ambiguous participant in supporting messages")
            uid = next(iter(options), None)
        yield role, label, entity_key(uid) if uid else "n:" + name


def subject(fact, messages):
    return next(
        (node for role, _, node in roles(fact, messages) if role == "subject"), ""
    )


def verify_revision(old, new, messages):
    a, b = subject(old, messages), subject(new, messages)
    if a != b and (a.startswith("id:") or b.startswith("id:")):
        raise ValueError("revision would change an identified subject")


class Aliases:
    """Reference counts per spelling, with no global assumption of uniqueness."""

    def __init__(self):
        self.by_node = defaultdict(dict)
        self.by_name = defaultdict(dict)
        self._facts = defaultdict(set)
        self._position = 0

    def add(self, node, fact, label):
        labels = self.by_node[node]
        refs = labels.setdefault(label, {})
        self._facts[node, fact].add(label)
        self._position += 1
        refs[fact] = self._position
        if len(refs) > 1:
            return False
        key = norm(label)
        self.by_name[key][node] = self.by_name[key].get(node, 0) + 1
        return True

    def remove(self, node, fact):
        labels = self.by_node[node]
        for label in self._facts.pop((node, fact)):
            refs = labels[label]
            del refs[fact]
            if not refs:
                del labels[label]
                key = norm(label)
                matches = self.by_name[key]
                matches[node] -= 1
                if not matches[node]:
                    del matches[node]
                if not matches:
                    del self.by_name[key]
        if not labels:
            del self.by_node[node]

    def names(self, node):
        labels = self.by_node.get(node, {})
        return tuple(
            sorted(labels, key=lambda label: next(iter(labels[label].values())))
        )

    def resolve(self, name):
        return [
            {"entity_id": node.removeprefix("id:"), "names": list(self.names(node))}
            for node in sorted(self.by_name.get(norm(name), {}))
        ]
