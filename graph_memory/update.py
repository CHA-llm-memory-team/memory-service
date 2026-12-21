"""Plan and apply a single batch inside the caller's SQLite transaction."""

from collections import ChainMap
from dataclasses import replace

from .graph import parse
from .identity import verify_revision
from .policy import fingerprint, invalid_change


def extract(model, graph, batch, version):
    if hasattr(model, "write"):
        raw, allowed = model.write(graph, batch)
    else:
        prompt, allowed = graph.prompt(batch)
        raw = model("write", prompt)
    facts = parse(raw, batch, allowed, version)
    return raw, allowed, facts


def filter_sources(store, facts, graph, messages):
    blocked = {}
    for f in facts:
        reason = invalid_change(f, graph.facts.get(f.replaces), messages)
        if reason:
            for i in f.sources:
                if messages[i]["source_id"] != "user" or i == f.sources[-1]:
                    blocked[i] = reason
    for i, reason in blocked.items():
        m = messages[i]
        store.db.execute("DELETE FROM messages WHERE id=?", (i,))
        signature = fingerprint(
            "append",
            m["conversation"],
            m["date"],
            m["author"],
            m["text"],
            m["source_id"],
        )
        store._blocked(i, m["source_id"], reason, signature)
    return blocked


def revisions(facts, graph, messages, version):
    """Close a version, or remove a mistaken one from all views. Never mutate old snapshots."""
    changed = {}
    for f in facts:
        if not f.replaces:
            continue
        if f.replaces in changed:
            raise ValueError("duplicate revision")
        old = graph.facts[f.replaces]
        verify_revision(old, f, messages)
        changed[old.id] = replace(old, until=version, error=f.correct)
        if f.correct:
            f.since = old.since
            f.sources = list(dict.fromkeys(old.sources + f.sources))
    return changed


def apply_batch(store, batch, graph, version):
    raw, allowed, facts = extract(store.model, graph, batch, version)
    messages = ChainMap({m["id"]: m for m in batch}, graph.messages)
    blocked = filter_sources(store, facts, graph, messages)
    if blocked:
        facts = [f for f in facts if blocked.keys().isdisjoint(f.sources)]
        raw = None
    changed = revisions(facts, graph, messages, version)
    changes = []
    for f in facts:
        if f.replaces:
            changes.append(changed[f.replaces])
        changes.append(f)
    for f in changes:
        store._save(f)
    seen = {source for f in facts for source in f.sources}
    audit = getattr(store.model, "audit", [])
    review = {
        "candidates": allowed,
        "ignored": audit[-1] if audit and not blocked else [],
        "unlinked": [m["id"] for m in batch if m["id"] not in seen],
        "records": len(facts),
    }
    if callable(mode := getattr(store.model, "write_mode", None)):
        review["format"] = mode(batch)
    if blocked:
        review["blocked"] = sorted(blocked)
    store._finish(batch, version, raw, review)
    accepted = [dict(m, batch=version) for m in batch if m["id"] not in blocked]
    graph.extend(accepted, changes)
    return version
