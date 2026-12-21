"""SQLite boundary and the transaction-local, disposable search view."""

import json
import sqlite3
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

from .graph import Fact, Graph


class SQLiteStore:
    def __init__(self, path, model):
        self.model = model
        self._live = None
        self._stamp = None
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
        CREATE INDEX IF NOT EXISTS pending ON messages(seq) WHERE batch IS NULL;
        CREATE TABLE IF NOT EXISTS batches(
          id INTEGER PRIMARY KEY, first_seq INTEGER,last_seq INTEGER,raw TEXT,review TEXT);
        CREATE TABLE IF NOT EXISTS facts(id TEXT PRIMARY KEY, body TEXT);
        """)

        with self.transaction():
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(messages)")}
            if "source_id" not in cols:
                self.db.execute(
                    "ALTER TABLE messages ADD COLUMN source_id TEXT NOT NULL DEFAULT 'user'"
                )
            if "entities" not in cols:
                self.db.execute(
                    "ALTER TABLE messages ADD COLUMN entities TEXT NOT NULL DEFAULT '{}'"
                )

    def _clock(self):
        # data_version changes only for other connections. total_changes covers
        # direct writes on this one between two service transactions.
        return (
            self.db.execute("PRAGMA data_version").fetchone()[0],
            self.db.total_changes,
        )

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                if self._live is not None and self._stamp != self._clock():
                    self._live = None
                yield
                # Stage under the lock. A commit failure discards the entire view.
                if self._live is not None:
                    self._stamp = self._clock()
                self.db.commit()
            except BaseException:
                self._live = None
                self.db.rollback()
                raise

    def close(self):
        with self.lock:
            self._live = None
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

    def _retired(self, id):
        return bool(
            self.db.execute("SELECT 1 FROM retired WHERE id=?", (id,)).fetchone()
        )

    def _append(
        self,
        id,
        conversation,
        date,
        author,
        text,
        answer=None,
        source_id="user",
        entities=None,
    ):
        data = (
            id,
            conversation,
            date,
            author,
            text,
            answer,
            source_id,
            json.dumps(entities or {}, sort_keys=True),
        )
        old = self.db.execute(
            "SELECT id,conversation,date,author,text,answer,source_id,entities FROM messages WHERE id=?",
            (id,),
        ).fetchone()
        if old:
            if tuple(old) != data:
                raise ValueError("conflicting event id")
            return False
        self.db.execute(
            "INSERT INTO messages(id,conversation,date,author,text,answer,source_id,entities) VALUES(?,?,?,?,?,?,?,?)",
            data,
        )
        return True

    def alerts(self):
        with self.lock:
            rows = self.db.execute("SELECT result FROM receipts ORDER BY rowid")
            return [
                r["alert"] for (body,) in rows if "alert" in (r := json.loads(body))
            ]

    @staticmethod
    def _load(body):
        fields = json.loads(body)
        fields["rejected_refs"] = tuple(fields.get("rejected_refs", ()))
        return Fact(**fields)

    def _facts(self):
        return [
            self._load(r[0])
            for r in self.db.execute("SELECT body FROM facts ORDER BY rowid")
        ]

    @property
    def version(self):
        with self.lock:
            return self.db.execute(
                "select coalesce(max(id),0) from batches"
            ).fetchone()[0]

    @staticmethod
    def _row(row):
        result = dict(row)
        encoded = result.pop("entities")
        if encoded != "{}":
            result["entities"] = json.loads(encoded)
        return result

    def _rows(self, pending):
        condition = "batch is null" if pending else "batch is not null"
        return [
            self._row(r)
            for r in self.db.execute(
                "select seq,id,conversation,date,author,text,batch,source_id,entities from messages where "
                + condition
                + " order by seq"
            )
        ]

    def _current(self, entity_id=None):
        """Private to a locked transaction. Never expose a mutable cache to callers."""
        if self._live is None:
            self._live = Graph(self._facts(), self._rows(False))
        return self._live if entity_id is None else self._live.scoped(entity_id)

    def graph(self, version=None):
        with self.lock, nullcontext() if self.db.in_transaction else self.transaction():
            if version is None:
                return self._current().snapshot()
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

    def _finish(self, batch, version, raw, review):
        self.db.execute(
            "insert into batches values (?,?,?,?,?)",
            (version, batch[0]["seq"], batch[-1]["seq"], raw, json.dumps(review)),
        )
        self.db.execute("update messages set batch=? where batch is null", (version,))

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
