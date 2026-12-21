"""One trusted owner per database. The application supplies the model callable."""

import json
import sqlite3
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

from .forget import erase, plan_deletion, stale
from .graph import Fact, Graph, parse
from .policy import (
    admission,
    check_id,
    check_source,
    fingerprint,
    instant,
    invalid_change,
    suspicious,
)


class Memory:
    def __init__(self, path, model):
        self.model = model
        self.sidecars = (
            []
            if str(path) == ":memory:"
            else [Path(str(path) + suffix) for suffix in (".jsonl", ".jsonl.tmp")]
        )
        self.lock = threading.RLock()
        self.db = sqlite3.connect(
            path, check_same_thread=False, isolation_level=None, timeout=120
        )
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY, signature TEXT,result TEXT);
        CREATE TABLE IF NOT EXISTS retired(id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS barriers(conversation TEXT,selector TEXT,cutoff TEXT,PRIMARY KEY(conversation,selector));
        CREATE TABLE IF NOT EXISTS messages(
          seq INTEGER PRIMARY KEY, id TEXT UNIQUE, conversation TEXT, date TEXT,
          author TEXT,text TEXT, batch INTEGER,answer TEXT);
        CREATE TABLE IF NOT EXISTS batches(
          id INTEGER PRIMARY KEY, first_seq INTEGER,last_seq INTEGER,raw TEXT,review TEXT);
        CREATE TABLE IF NOT EXISTS facts(id TEXT PRIMARY KEY, body TEXT);
        """)

        with self.transaction():
            if "source_id" not in {
                r[1] for r in self.db.execute("PRAGMA table_info(messages)")
            }:
                self.db.execute(
                    "ALTER TABLE messages ADD COLUMN source_id TEXT NOT NULL DEFAULT 'user'"
                )

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise

    def close(self):
        with self.lock:
            self.db.close()

    def _receipt(self, id, signature):
        row = self.db.execute(
            "SELECT signature,result FROM receipts WHERE id=?", (id,)
        ).fetchone()
        if row:
            if row["signature"] != signature:
                raise ValueError("conflicting event id")
            return json.loads(row["result"])

    def _remember(self, id, signature, result):
        self.db.execute(
            "INSERT INTO receipts VALUES(?,?,?)", (id, signature, json.dumps(result))
        )
        return result

    def _blocked(self, id, source, reason, signature):
        alert = {"event_id": id, "source_id": source, "reason": reason}
        return self._remember(
            id, signature, {"status": "blocked", "new": False, "alert": alert}
        )

    @staticmethod
    def _validate(id, conversation, date, author, text, source_id):
        check_id(id)
        check_source(source_id)
        if not all(
            isinstance(s, str) and s.strip() for s in (conversation, date, author, text)
        ):
            raise ValueError("invalid event")
        if any(
            len(s) > 160 or len(s.splitlines()) > 1
            for s in (conversation, date, author)
        ):
            raise ValueError("invalid metadata")
        instant(date)

    def _retired(self, id):
        return bool(
            self.db.execute("SELECT 1 FROM retired WHERE id=?", (id,)).fetchone()
        )

    def _append(
        self, id, conversation, date, author, text, answer=None, source_id="user"
    ):
        data = (id, conversation, date, author, text, answer, source_id)
        old = self.db.execute(
            "SELECT id,conversation,date,author,text,answer,source_id FROM messages WHERE id=?",
            (id,),
        ).fetchone()
        if old:
            if tuple(old) != data:
                raise ValueError("conflicting event id")
            return False
        self.db.execute(
            "INSERT INTO messages(id,conversation,date,author,text,answer,source_id) VALUES(?,?,?,?,?,?,?)",
            data,
        )
        return True

    def _gate(self, op, id, conversation, date, author, text, source_id):
        self._validate(id, conversation, date, author, text, source_id)
        signature = fingerprint(op, conversation, date, author, text, source_id)
        if old := self._receipt(id, signature):
            return old
        if self._retired(id):
            return {"status": "suppressed", "new": False}
        if self.db.execute("SELECT 1 FROM messages WHERE id=?", (id,)).fetchone():
            return None  # compare the full stored event before any side effect
        reason = admission(source_id, text, author, conversation, date)
        if reason:
            return self._blocked(id, source_id, reason, signature)
        if stale(self.db, conversation, date, text):
            self.db.execute("INSERT INTO retired VALUES(?)", (id,))
            return {"status": "suppressed", "new": False}
        return None

    def ingest(self, *, id, conversation, date, author, text, source_id="user"):
        with self.transaction():
            if result := self._gate(
                "append", id, conversation, date, author, text, source_id
            ):
                return result
            new = self._append(
                id, conversation, date, author, text, source_id=source_id
            )
            return {"status": "buffered" if new else "duplicate", "new": new}

    def append(self, **params):
        """Compatibility API. Use ingest() for the reason or alerts() for the audit."""
        return self.ingest(**params)["new"]

    def alerts(self):
        with self.lock:
            rows = self.db.execute("SELECT result FROM receipts ORDER BY rowid")
            return [
                r["alert"] for (body,) in rows if "alert" in (r := json.loads(body))
            ]

    def _facts(self):
        return [
            Fact(**json.loads(r[0]))
            for r in self.db.execute("SELECT body FROM facts ORDER BY rowid")
        ]

    def forget(
        self,
        *,
        id,
        conversation,
        date,
        text=None,
        event_id=None,
        source_id="user",
        preview=False,
        expected=None,
    ):
        check_id(id)
        check_source(source_id)
        if not isinstance(preview, bool) or (
            expected is not None and not isinstance(expected, str)
        ):
            raise ValueError("invalid preview or expected plan")
        if not all(isinstance(x, str) and x.strip() for x in (conversation, date)):
            raise ValueError("invalid forget request")
        instant(date)
        if (text is None) == (event_id is None):
            raise ValueError("supply text or event_id")
        if event_id is not None:
            check_id(event_id)
        elif not isinstance(text, str) or not text.strip():
            raise ValueError("invalid text")
        signature = fingerprint("forget", conversation, date, text, event_id, source_id)
        with self.transaction():
            if result := self._receipt(id, signature):
                return result
            if (
                self._retired(id)
                or self.db.execute(
                    "SELECT 1 FROM messages WHERE id=?", (id,)
                ).fetchone()
            ):
                raise ValueError("conflicting operation id")
            if source_id != "user" or (reason := suspicious(text or "")):
                return self._blocked(
                    id,
                    source_id,
                    "forget_forbidden" if source_id != "user" else reason,
                    signature,
                )
            rows = {m["id"]: m for m in self._rows(False) + self._rows(True)}
            plan = plan_deletion(rows, self._facts(), conversation, text, event_id)
            if plan is None:
                return {"status": "needs_clarification", "forget_ack": False}
            affected = {
                "messages": sorted(plan.messages),
                "redacted": sorted(plan.edits),
                "facts": sorted(plan.facts),
            }
            token = fingerprint(
                signature,
                affected,
                {i: rows[i] for i in sorted(plan.messages | plan.edits.keys())},
            )
            if preview:
                return {
                    "status": "preview",
                    "forget_ack": False,
                    "plan": token,
                    **affected,
                }
            if expected is not None and expected != token:
                raise ValueError("deletion plan changed")
            if any(path.exists() for path in self.sidecars):
                raise ValueError(
                    "legacy model journal present, migrate before forgetting"
                )
            if callable(hook := getattr(self.model, "before_forget", None)):
                hook()
            result = erase(self.db, plan, rows, date)
            return self._remember(id, signature, result)

    @property
    def version(self):
        with self.lock:
            return self.db.execute(
                "select coalesce(max(id),0) from batches"
            ).fetchone()[0]

    def _rows(self, pending):
        condition = "batch is null" if pending else "batch is not null"
        return [
            dict(r)
            for r in self.db.execute(
                "select seq,id,conversation,date,author,text,batch,source_id from messages where "
                + condition
                + " order by seq"
            )
        ]

    def graph(self, version=None):
        with self.lock, nullcontext() if self.db.in_transaction else self.transaction():
            facts = self._facts()
            include = {
                s
                for f in facts
                if version is not None and f.correct and f.since <= version
                for s in f.sources
            }
            messages = [
                m
                for m in self._rows(False)
                if version is None or m["batch"] <= version or m["id"] in include
            ]
            return Graph(facts, messages, version)

    def _save(self, f):
        self.db.execute(
            "insert or replace into facts values (?,?)",
            (f.id, json.dumps(asdict(f), ensure_ascii=False)),
        )

    def _flush(self):
        batch = self._rows(True)
        if not batch:
            return self.version
        g = self.graph()
        version = self.version + 1
        if hasattr(self.model, "write"):
            raw, allowed = self.model.write(g, batch)
        else:
            prompt, allowed = g.prompt(batch)
            raw = self.model("write", prompt)
        facts = parse(raw, batch, allowed, version)
        messages = {**g.messages, **{m["id"]: m for m in batch}}
        blocked = {}
        for f in facts:
            reason = invalid_change(f, g.facts.get(f.replaces), messages)
            if reason:
                for i in f.sources:
                    if messages[i]["source_id"] != "user" or i == f.sources[-1]:
                        blocked[i] = reason
        if blocked:
            for i, reason in blocked.items():
                m = messages[i]
                self.db.execute("DELETE FROM messages WHERE id=?", (i,))
                signature = fingerprint(
                    "append",
                    m["conversation"],
                    m["date"],
                    m["author"],
                    m["text"],
                    m["source_id"],
                )
                self._blocked(i, m["source_id"], reason, signature)
            facts = [f for f in facts if blocked.keys().isdisjoint(f.sources)]
            raw = None
        revised = set()
        for f in facts:
            if f.replaces:
                if f.replaces in revised:
                    raise ValueError("duplicate revision")
                revised.add(f.replaces)
                prev = g.facts[f.replaces]
                prev.until = version
                if f.correct:
                    prev.error = True
                    f.since = prev.since
                    f.sources = list(dict.fromkeys(prev.sources + f.sources))
                self._save(prev)
            self._save(f)
        seen = {source for f in facts for source in f.sources}
        audit = getattr(self.model, "audit", [])
        review = {
            "candidates": allowed,
            "ignored": audit[-1] if audit and not blocked else [],
            "unlinked": [m["id"] for m in batch if m["id"] not in seen],
            "records": len(facts),
        }
        if callable(mode := getattr(self.model, "write_mode", None)):
            review["format"] = mode(batch)
        if blocked:
            review["blocked"] = sorted(blocked)
        self.db.execute(
            "insert into batches values (?,?,?,?,?)",
            (version, batch[0]["seq"], batch[-1]["seq"], raw, json.dumps(review)),
        )
        self.db.execute("update messages set batch=? where batch is null", (version,))
        return version

    def review(self, version=None):
        """Return the write audit. Unlinked messages may include intentional skips."""
        with self.lock:
            if version is None:
                version = self.version
            row = self.db.execute(
                "select review from batches where id=?", (version,)
            ).fetchone()
            if row is None:
                raise LookupError(version)
            return json.loads(row["review"])

    def quarantine(self, reason):
        """Explicitly skip an invalid extraction in a benchmark. Never infer facts."""
        with self.transaction():
            batch = self._rows(True)
            if not batch:
                raise ValueError("empty buffer")
            version = self.version + 1
            self.db.execute(
                "insert into batches values (?,?,?,?,?)",
                (
                    version,
                    batch[0]["seq"],
                    batch[-1]["seq"],
                    None,
                    json.dumps({"error": reason}),
                ),
            )
            self.db.execute(
                "update messages set batch=? where batch is null", (version,)
            )
            return version

    def flush(self):
        with self.transaction():
            return self._flush()

    def schedule(self, seconds, stop):
        if seconds <= 0:
            raise ValueError("positive interval required")
        while not stop.wait(seconds):
            self.flush()

    def ask(self, *, id, conversation, date, author, text, budget=640, method="graph"):
        from .search import answer

        with self.lock:
            with self.transaction():
                if result := self._gate(
                    "ask", id, conversation, date, author, text, "user"
                ):
                    return result
                old = self.db.execute(
                    "select conversation,date,author,text,answer from messages where id=?",
                    (id,),
                ).fetchone()
                if old:
                    if (
                        tuple(old)[:4] != (conversation, date, author, text)
                        or not old["answer"]
                    ):
                        raise ValueError("conflicting question id")
                    return json.loads(old["answer"])
                self._flush()
            with self.transaction():
                # Another connection may have forgotten data between write and read.
                if result := self._gate(
                    "ask", id, conversation, date, author, text, "user"
                ):
                    return result
                version = self.version
                result = answer(
                    self.graph(), text, self.model, method=method, budget=budget
                )
                result["version"] = version
                self._append(
                    id,
                    conversation,
                    date,
                    author,
                    text,
                    json.dumps(result, ensure_ascii=False),
                )
                return result
