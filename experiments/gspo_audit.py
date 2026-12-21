"""Inspect the saved GSPO experiment after inference. This module is never imported on write."""

import json
import re
from collections import Counter, defaultdict, deque

from .gspo import ROOT, load_meetings, save

# Source IDs for the two requested claims, pre-registered in protocol.md.
DIRECT = ("M13.21", "M51.20")
TERMS = ("R314", "MASK17", "P81", "R327")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evidence(ids):
    return [s for s in DIRECT if s in ids]


def components(nodes, edges):
    adj = defaultdict(set)
    for a, b, _ in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen = set()
    sizes = []
    for node in nodes:
        if node in seen:
            continue
        queue = deque([node])
        seen.add(node)
        n = 0
        while queue:
            x = queue.popleft()
            n += 1
            for y in adj[x]:
                if y not in seen:
                    queue.append(y)
                    seen.add(y)
        sizes.append(n)
    return sorted(sizes, reverse=True)


CODE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{1,10}-?[0-9]{2,6}(?![A-Za-z0-9])", re.IGNORECASE | re.ASCII
)


def code_provenance(facts, text):
    """Post-hoc literal check, not a measure of truth or coreference resolution."""

    def codes(value):
        return {match.upper() for match in CODE.findall(value)}

    at = {sid: codes(m["text"]) for sid, m in text.items()}
    speaker_names = {m["author"] for m in text.values()}
    known = Counter()
    unsupported = []
    direct = via = 0
    for f in facts.values():
        sources = f["sources"]
        first = sources[-1]
        if f["subject"] in speaker_names:
            known["person_subject"] += 1
            if f["subject"] == text[first]["author"]:
                known["same_as_speaker"] += 1
        found = codes(
            " ".join(f[k] for k in ("subject", "relation", "object", "topic", "party"))
        )
        for code in sorted(found):
            if code in at[first]:
                direct += 1
            elif any(code in at[s] for s in sources):
                via += 1
            else:
                unsupported.append({"id": f["id"], "code": code, "sources": sources})
    return {
        "facts_with_person": known["person_subject"],
        "speaker_matches": known["same_as_speaker"],
        "pairs": direct + via + len(unsupported),
        "primary": direct,
        "context_only": via,
        "missing": len(unsupported),
        "examples": unsupported,
    }


def audit(root=ROOT):
    data = read(root / "graph.json")
    meetings = list(load_meetings(root / "transcripts.jsonl"))
    text = {m["id"]: m for batch in meetings for m in batch}
    facts = {f["id"]: f for f in data["facts"]}
    rev = defaultdict(list)
    for key, f in facts.items():
        for sid in f["sources"]:
            assert sid in text
            rev[sid].append(key)
    nodes = data["nodes"]
    entities = {k: v for k, v in nodes.items() if k not in facts}
    assert set(facts) <= set(nodes)
    assert all(a in nodes and b in nodes for a, b, _ in data["edges"])
    size = components(nodes, data["edges"])
    history = read(root / "history.json")
    last = history[-1]
    assert (len(nodes), len(data["edges"]), len(facts)) == (
        last["nodes"],
        last["edges"],
        last["events"],
    )
    calls = [
        json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()
    ]
    write = [c for c in calls if c["kind"] == "slots"]
    assert len(write) == len(meetings) == len(history)
    assert all(c["key"] == h["key"] for c, h in zip(write, history))
    results = []
    for a in read(root / "answers.json"):
        assert not set(a["sources"]) - set(a["ids"])
        assert len(a["context"]) <= a["budget"]
        results.append(
            {
                "method": a["method"],
                "budget": a["budget"],
                "used": len(a["context"]),
                "quotes": len(a["ids"]),
                "direct_context": evidence(a["ids"]),
                "answer": a["answer"],
                "direct_cited": evidence(a["sources"]),
                "cited": a["sources"],
                "invalid": a["invalid"],
            }
        )
    focus = {}
    for term in TERMS:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + term + r"(?![A-Za-z0-9])", re.IGNORECASE
        )
        focus[term] = {
            "exact": [k for k, v in entities.items() if v.lower() == term.lower()],
            "labels": [k for k, v in entities.items() if pattern.search(v)],
            "sources": [k for k, m in text.items() if pattern.search(m["text"])],
            "events": [
                k
                for k, f in facts.items()
                if any(
                    pattern.search(f[r])
                    for r in ("subject", "relation", "object", "topic", "party")
                )
            ],
        }
    source_details = {}
    for sid in DIRECT:
        i, j = (int(v) for v in sid[1:].split("."))
        source_details[sid] = {
            **text[sid],
            "events": rev.get(sid, []),
            "model_lines": [
                s
                for s in write[i - 1]["raw"].splitlines()
                if s.lstrip(" [#|").split("|")[0].strip(" .]") == str(j)
            ],
        }
    return {
        "corpus": {
            "meetings": len(meetings),
            "turns": len(text),
            "dates": len({m["date"] for m in text.values()}),
            "speakers": len({m["author"] for m in text.values()}),
            "characters": sum(len(m["text"]) for m in text.values()),
            "words": sum(len(m["text"].split()) for m in text.values()),
            "distinct": len({m["text"] for m in text.values()}),
            "between": list(text).index(DIRECT[1]) - list(text).index(DIRECT[0]) - 1,
        },
        "model": {
            "id": calls[0]["model"],
            "revision": calls[0]["revision"],
            "writes": len(write),
            "reads": len(calls) - len(write),
            "generation_ms": sum(c["ms"] for c in calls),
            "input": sum(c["tokens"] for c in write),
            "output": sum(c["out"] for c in write),
            "max_input": max(c["tokens"] for c in write),
            "stops": dict(Counter(c["stop"] for c in write)),
            "at_cap": [i for i, c in enumerate(write, 1) if c["out"] >= 1100],
            "rejected": [h["batch"] for h in history if h["error"]],
        },
        "graph": {
            "vertices": len(nodes),
            "events": len(facts),
            "entities": len(entities),
            "closed_events": sum(f["until"] is not None for f in facts.values()),
            "edges": len(data["edges"]),
            "roles": dict(Counter(r for _, _, r in data["edges"])),
            "components": len(size),
            "largest_component": size[0] if size else 0,
            "linked_turns": len(rev),
            "unlinked_turns": len(text) - len(rev),
        },
        "provenance": code_provenance(facts, text),
        "focus": focus,
        "sources": source_details,
        "trials": results,
    }


if __name__ == "__main__":
    report = audit()
    save(ROOT / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
