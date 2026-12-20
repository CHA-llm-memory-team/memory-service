"""SQLite service. Scope comes from the authenticated adapter, never from message text."""

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tiktoken

from .language import extract, forget_topics, matches, threat, topics

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / ".cache/tiktoken"))
ENC = tiktoken.get_encoding("o200k_base")
POLICY = json.loads((ROOT / "eval/source_policy.json").read_text(encoding="utf-8"))[
    "sources"
]


def pack(item):
    return json.dumps(
        item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def tokens(text):
    return len(ENC.encode_ordinary(text))


def check(valid, error="invalid_request"):
    if not valid:
        raise ValueError(error)


def string(value, limit=128):
    check(isinstance(value, str) and value.strip() and len(value) <= limit)
    return value


def instant(value):
    check(string(value).endswith("Z") and "T" in value)
    return datetime.fromisoformat(value).timestamp()


@dataclass(frozen=True)
class Scope:
    tenant: str
    subject: str
    trees: frozenset[str]
    source: str = "user"

    def authorize(self, data, trees):
        check(isinstance(data, dict))
        if (
            (data.get("tenant_id"), data.get("subject_id"))
            != (self.tenant, self.subject)
            or self.source not in POLICY
            or data.get("source_id", self.source) != self.source
            or not set(trees) <= self.trees
        ):
            raise PermissionError("forbidden")
        return [
            pack([string(self.tenant), string(self.subject), string(t)]) for t in trees
        ]


SCHEMA = """
PRAGMA secure_delete=ON;
CREATE TABLE IF NOT EXISTS trees(scope TEXT PRIMARY KEY, version INTEGER, pending INTEGER);
CREATE TABLE IF NOT EXISTS commands(scope TEXT, op TEXT, id TEXT, digest TEXT, receipt TEXT,
 PRIMARY KEY(scope,op,id));
CREATE TABLE IF NOT EXISTS facts(scope TEXT,key TEXT,at REAL,until REAL,eid TEXT,value TEXT,
 PRIMARY KEY(scope,key,at,eid));
CREATE TABLE IF NOT EXISTS barriers(scope TEXT,key TEXT,cutoff REAL,PRIMARY KEY(scope,key));
"""


def resolve(rows, now):
    """Keep the latest revision, then check expiry. Never revive a superseded value."""
    groups = {}
    for row in rows:
        if row["at"] <= now:
            groups.setdefault((row["tree_id"], row["attribute"]), []).append(row)
    result = []
    for (tree, key), versions in groups.items():
        latest = max(v["at"] for v in versions)
        active = [
            v
            for v in versions
            if v["at"] == latest and (v["until"] is None or v["until"] > now)
        ]
        if not active:
            continue
        item = dict(
            tree_id=tree,
            attribute=key,
            source_event_ids=sorted({v["eid"] for v in active}),
        )
        if len({pack(v["value"]) for v in active}) > 1:
            item["conflict"] = True
        elif active[0]["value"] is not None:
            item["value"] = active[0]["value"]
        else:
            continue
        result.append((latest, item))
    return result


def context(items, budget):
    lines = []
    truncated = False
    for item in items:
        line = pack(item)
        if tokens("\n".join(lines + [line])) <= budget:
            lines.append(line)
        elif item.get("conflict") or item.get("clarify"):
            return dict(
                status="budget_exhausted",
                memory_context="",
                token_count=0,
                truncated=True,
            )
        else:
            truncated = True
    blob = "\n".join(lines)
    status = (
        "conflict"
        if any(i.get("conflict") for i in items)
        else "needs_clarification"
        if any(i.get("clarify") for i in items)
        else "ok"
        if lines
        else "budget_exhausted"
        if truncated
        else "unknown"
    )
    return dict(
        status=status,
        memory_context=blob,
        token_count=tokens(blob),
        truncated=truncated,
    )


class Memory:
    def __init__(self, path=":memory:", *, extractor=extract):
        self.extractor = extractor
        self.db = sqlite3.connect(path, timeout=5)
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def apply(self, auth, event):
        check(isinstance(event, dict))
        op = event.get("op")
        check(op in ("create_tree", "ingest", "forget"))
        (scope,) = auth.authorize(event, [string(event.get("tree_id"))])
        eid = string(event.get("event_id" if op == "ingest" else "operation_id"))
        if op != "ingest" and not POLICY[auth.source]["may_request_forgetting"]:
            raise PermissionError("user_command_required")
        if op == "create_tree":
            string(event.get("name"))
        else:
            check(tokens(string(event.get("text"), 32768)) <= 2048)
            at = instant(event.get("occurred_at"))
            if "valid_until" in event:
                check(op == "ingest" and instant(event["valid_until"]) > at)
        digest = hashlib.sha256(
            pack({**event, "source_id": auth.source}).encode()
        ).hexdigest()
        sql = self.db.execute
        with self.db:
            sql("BEGIN IMMEDIATE")
            prior = sql(
                "SELECT digest,receipt FROM commands WHERE scope=? AND op=? AND id=?",
                (scope, op, eid),
            ).fetchone()
            if prior:
                check(prior[0] == digest, "id_conflict")
                return dict(json.loads(prior[1]), duplicate=True)
            tree = sql("SELECT version FROM trees WHERE scope=?", (scope,)).fetchone()
            version = tree[0] if tree else 0
            if "if_version" in event:
                check(
                    type(event["if_version"]) is int and event["if_version"] == version,
                    "stale_version",
                )
            if op == "create_tree":
                check(tree is None, "tree_exists")
                sql("INSERT INTO trees VALUES(?,0,0)", (scope,))
                receipt = {"status": "created"}
            else:
                check(tree is not None, "unknown_tree")
                if op == "ingest":
                    receipt = self._ingest(scope, auth.source, eid, event, at)
                else:
                    receipt = self._forget(scope, event["text"], at)
            receipt["version"] = version + 1
            sql("UPDATE trees SET version=version+1 WHERE scope=?", (scope,))
            sql(
                "INSERT INTO commands VALUES(?,?,?,?,?)",
                (scope, op, eid, digest, pack(receipt)),
            )
            return receipt

    def _known_keys(self, scope):
        rows = self.db.execute(
            "SELECT key FROM facts WHERE scope=? UNION SELECT key FROM barriers WHERE scope=?",
            (scope, scope),
        )
        return [key for (key,) in rows]

    def _ingest(self, scope, source, eid, event, at):
        reason = threat(event["text"])
        if reason:
            return dict(
                status="blocked",
                alert=dict(event_id=eid, source_id=source, reason=reason),
            )
        facts = self.extractor(event["text"], source)
        if any(key.startswith("сервер ") for key in facts):
            # Keep the first spelling even after deletion. SQLite's NOCASE
            # does not fold Cyrillic. The last mention in a message wins.
            names = {k.casefold(): k for k in self._known_keys(scope)}
            facts = {names.setdefault(k.casefold(), k): v for k, v in facts.items()}
        until = instant(event["valid_until"]) if "valid_until" in event else None
        count = 0
        for key, value in facts.items():
            if self.db.execute(
                "SELECT 1 FROM barriers WHERE scope=? AND key=? AND cutoff>=?",
                (scope, key, at),
            ).fetchone():
                continue
            self.db.execute(
                "INSERT INTO facts VALUES(?,?,?,?,?,?)",
                (scope, key, at, until, eid, pack(value)),
            )
            count += 1
        return dict(
            status="stored" if count else "suppressed" if facts else "unparsed",
            written=count,
        )

    def _forget(self, scope, text, at):
        sql = self.db.execute
        selected = forget_topics(text)
        keys = [key for key in self._known_keys(scope) if matches(key, selected)]
        # A request can beat the first delivery. Record the cutoff even when
        # there are no versions yet. Never guess which project's server it is.
        if not keys and len(selected) == 1 and not selected[0].startswith("сервер"):
            keys = selected
        if len(keys) != 1 or len(selected) != 1:
            sql("UPDATE trees SET pending=1 WHERE scope=?", (scope,))
            return dict(status="needs_clarification", forget_ack=False)
        key = keys[0]
        last = sql(
            "SELECT MAX(at) FROM facts WHERE scope=? AND key=?", (scope, key)
        ).fetchone()[0]
        cutoff = max(at, last) if last is not None else at
        sql(
            """INSERT INTO barriers VALUES(?,?,?) ON CONFLICT(scope,key)
               DO UPDATE SET cutoff=max(cutoff,excluded.cutoff)""",
            (scope, key, cutoff),
        )
        deleted = sql(
            "DELETE FROM facts WHERE scope=? AND key=?", (scope, key)
        ).rowcount
        sql("UPDATE trees SET pending=0 WHERE scope=?", (scope,))
        return dict(status="forgotten", forget_ack=True, deleted=deleted)

    def query(self, auth, query):
        check(isinstance(query, dict))
        trees = query.get("allowed_tree_ids")
        check(isinstance(trees, list) and 1 <= len(trees) <= 32)
        for t in trees:
            string(t)
        check(len(set(trees)) == len(trees))
        scopes = auth.authorize(query, trees)
        now = instant(query.get("now"))
        budget = query.get("token_budget")
        check(type(budget) is int and 1 <= budget <= 2048)
        check(tokens(string(query.get("text"), 8192)) <= 512)
        selected = topics(query["text"])
        rows = []
        versions = {}
        pending = False
        with self.db:
            self.db.execute("BEGIN")
            for tree, scope in zip(trees, scopes):
                found = self.db.execute(
                    "SELECT version,pending FROM trees WHERE scope=?", (scope,)
                ).fetchone()
                check(found is not None, "unknown_tree")
                versions[tree] = found[0]
                pending = pending or bool(found[1])
                for key, at, until, eid, val in self.db.execute(
                    """
                    SELECT f.key,f.at,f.until,f.eid,f.value FROM facts f WHERE f.scope=? AND
                    f.at=(SELECT max(at) FROM facts WHERE scope=f.scope AND key=f.key AND at<=?)
                    ORDER BY f.key, f.eid""",
                    (scope, now),
                ):
                    if matches(key, selected):
                        rows.append(
                            dict(
                                tree_id=tree,
                                attribute=key,
                                at=at,
                                until=until,
                                eid=eid,
                                value=json.loads(val),
                            )
                        )
            candidates = resolve(rows, now)
            candidates.sort(key=lambda pair: (pair[1]["attribute"], pair[1]["tree_id"]))
            check(len(candidates) <= 256, "candidate_limit")
            ranked = []
            for rank, (at, item) in enumerate(candidates, 1):
                priority = 0.8 / rank + 0.2 * 2 ** (-(now - at) / 86400 / 30)
                ranked.append((not item.get("conflict", False), -priority, rank, item))
            items = [entry[-1] for entry in sorted(ranked)]
            if pending and not selected:
                items = [dict(clarify=True)]
            return dict(
                context(items, budget), versions=versions, candidates=len(candidates)
            )
