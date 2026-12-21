"""Fact schema and validation of proposed changes, independent of persistence."""

import json
import re
from dataclasses import dataclass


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
