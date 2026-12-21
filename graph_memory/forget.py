"""Compute a deletion plan over *all* stored versions. No retrieval or inference."""

import json
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field

from memory.policy import forget_topics

from .identity import norm
from .policy import fingerprint, instant, normalize, properties


@dataclass
class Plan:
    messages: set = field(default_factory=set)
    facts: set = field(default_factory=set)
    edits: dict = field(default_factory=dict)
    keys: set = field(default_factory=set)


def targets(request, rows):
    selected = forget_topics(request)
    if len(selected) != 1:
        return None
    key = selected[0]

    # Do not let a generic key match two named projects or a different
    # project from the one requested. An exact source is always available.
    def projects(text):
        return {
            name.casefold()
            for name in re.findall(r"\b(?i:проект[аеу]?)\s+([А-ЯЁA-Z][\w-]*)", text)
        }

    names = projects(request)
    for row in rows:
        if key in properties(row["text"]):
            names.update(projects(row["text"]))
    if len(names) > 1:
        return None
    return key


def split_source(text, key):
    """Only keep independent clauses, never reconstruct quotes from generated facts."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?;])\s+", text) if p.strip()]
    keep = []
    for part in parts:
        keys = properties(part)
        if key not in keys:
            keep.append(part)
        elif re.search(r"\b(?:и|а|но|или|либо)\b", part, re.IGNORECASE) or any(
            k != key and not (key == "сервер" and k.startswith("сервер ")) for k in keys
        ):
            return None
    return " ".join(keep)


def plan_deletion(messages, facts, conversation, text, event_id):
    scoped = {i: m for i, m in messages.items() if m["conversation"] == conversation}
    plan = Plan()
    if event_id:
        if event_id not in scoped:
            return None
        plan.messages.add(event_id)
    else:
        key = targets(text, scoped.values())
        if key is None:
            return None
        plan.keys.add((conversation, key))
        owners = set()
        for i, m in scoped.items():
            if key not in properties(m["text"]):
                continue
            if m["source_id"] == "user" and not m["text"].endswith("?"):
                owners.add(m.get("entities", {}).get(norm(m["author"]), m["author"]))
            rest = split_source(m["text"], key)
            if rest is None:
                return None
            if rest:
                plan.edits[i] = rest
            else:
                plan.messages.add(i)
        if len(owners) > 1:
            return None
        # A model can represent the property even when its source is elliptical.
        for f in facts:
            if key in properties(f.describe()) and f.sources[-1] in scoped:
                plan.facts.add(f.id)
        if scoped and not (plan.messages or plan.edits or plan.facts):
            # Do not silently acknowledge an unrecognised paraphrase.
            return None

    # A revision in either direction and a source on which other assertions
    # depend are explicit links. Do not follow shared entity labels.
    by_id = {f.id: f for f in facts}
    authored = defaultdict(set)
    dependents = defaultdict(set)
    revisions = defaultdict(set)
    for f in facts:
        authored[f.sources[-1]].add(f.id)
        for i in f.sources:
            dependents[i].add(f.id)
        if f.replaces:
            revisions[f.replaces].add(f.id)
            revisions[f.id].add(f.replaces)
        for i in set(f.sources) & plan.edits.keys():
            if key in properties(f.describe()):
                plan.facts.add(f.id)
            elif normalize(f.object) and normalize(f.object) in normalize(
                plan.edits[i]
            ):
                continue
            elif normalize(f.object) and normalize(f.object) in normalize(
                messages[i]["text"]
            ):
                plan.facts.add(f.id)
            else:
                return None
    queue = deque(plan.facts)
    for i in plan.messages:
        queue.extend(authored[i])
    visited = set()
    while queue:
        fid = queue.popleft()
        if fid in visited or fid not in by_id:
            continue
        visited.add(fid)
        f = by_id[fid]
        queue.extend(revisions[fid])
        # SlotWriter places the asserted turn last. Keep independent context
        # turns (e.g. the request preceding a deleted promise).
        primary = f.sources[-1]
        if primary not in plan.edits and primary not in plan.messages:
            plan.messages.add(primary)
            queue.extend(authored[primary])
    # Context is weaker than authorship. Withdraw the derived rows and
    # their revisions, but do not erase another speaker's original text.
    for i in plan.messages:
        queue.extend(dependents[i])
    while queue:
        fid = queue.popleft()
        if fid not in visited and fid in by_id:
            visited.add(fid)
            queue.extend(revisions[fid])
    plan.facts = visited
    return plan


def stale(db, conversation, date, text):
    rows = db.execute(
        "SELECT selector,cutoff FROM barriers WHERE conversation=?", (conversation,)
    ).fetchall()
    if not rows:
        return False
    keys = properties(text) | {fingerprint(normalize(text))}
    return any(key in keys and instant(date) <= cutoff for key, cutoff in rows)


def erase(db, plan, messages, date):
    # A cutoff protects a late delivery with a fresh transport ID. A retired
    # transport ID never becomes writable again, including after a restart.
    cutoff = max(
        [instant(date)]
        + [instant(messages[i]["date"]) for i in plan.messages | plan.edits.keys()]
    )
    for i in sorted(plan.messages | plan.edits.keys()):
        row = messages[i]
        plan.keys.add((row["conversation"], fingerprint(normalize(row["text"]))))
        db.execute("INSERT OR IGNORE INTO retired VALUES(?)", (i,))
    db.executemany(
        """INSERT INTO barriers VALUES(?,?,?) ON CONFLICT(conversation,selector)
                     DO UPDATE SET cutoff=max(cutoff,excluded.cutoff)""",
        [(scope, key, cutoff) for scope, key in sorted(plan.keys)],
    )
    db.executemany("DELETE FROM facts WHERE id=?", [(f,) for f in plan.facts])
    db.executemany("DELETE FROM messages WHERE id=?", [(i,) for i in plan.messages])
    db.executemany(
        "UPDATE messages SET text=?,entities='{}' WHERE id=?",
        [(v, i) for i, v in plan.edits.items()],
    )
    # A reader may have paraphrased an uncited sentence. Invalidate all answer
    # bodies and free-form model traces rather than trusting its citations.
    db.execute("UPDATE messages SET answer='' WHERE answer IS NOT NULL")
    db.execute(
        "UPDATE batches SET raw=NULL, review=?", (json.dumps({"redacted": True}),)
    )
    return {
        "status": "forgotten",
        "forget_ack": True,
        "deleted": len(plan.facts),
        "removed_messages": len(plan.messages),
        "redacted_messages": len(plan.edits),
    }
