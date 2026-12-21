"""One trusted owner per database. The application supplies the model callable."""

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict

from .graph import Fact, Graph, parse


class Memory:
    def __init__(self, path, model):
        self.model = model
        self.lock = threading.RLock()
        self.db = sqlite3.connect(
            path, check_same_thread=False, isolation_level=None, timeout=120
        )
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS messages(
          seq INTEGER PRIMARY KEY, id TEXT UNIQUE, conversation TEXT, date TEXT,
          author TEXT,text TEXT, batch INTEGER,answer TEXT);
        CREATE TABLE IF NOT EXISTS batches(
          id INTEGER PRIMARY KEY, first_seq INTEGER,last_seq INTEGER,raw TEXT,review TEXT);
        CREATE TABLE IF NOT EXISTS facts(id TEXT PRIMARY KEY, body TEXT);
        """)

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

    def _append(self, id, conversation, date, author, text, answer=None):
        data = (id, conversation, date, author, text)
        if not all(isinstance(s, str) and s.strip() for s in data) or not re.fullmatch(
            r"[a-zA-Z0-9_.-]{1,80}", id
        ):
            raise ValueError("invalid event")
        old = self.db.execute(
            "select id,conversation,date,author,text,answer from messages where id=?",
            (id,),
        ).fetchone()
        if old:
            if tuple(old) != data + (answer,):
                raise ValueError("conflicting event id")
            return False
        self.db.execute(
            "insert into messages(id,conversation,date,author,text,answer) values (?,?,?,?,?,?)",
            data + (answer,),
        )
        return True

    def append(self, *, id, conversation, date, author, text):
        with self.transaction():
            return self._append(id, conversation, date, author, text)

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
                "select seq,id,conversation,date,author,text,batch from messages where "
                + condition
                + " order by seq"
            )
        ]

    def graph(self, version=None):
        with self.lock:
            facts = [
                Fact(**json.loads(r[0]))
                for r in self.db.execute("select body from facts order by rowid")
            ]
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
            "ignored": audit[-1] if audit else [],
            "unlinked": [m["id"] for m in batch if m["id"] not in seen],
            "records": len(facts),
        }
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
                version = self._flush()
            with self.transaction():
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
