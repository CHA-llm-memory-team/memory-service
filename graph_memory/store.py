"""One trusted owner per database. The application supplies the model callable."""

import json

from .forget import erase, plan_deletion, stale
from .identity import bindings, entity_key
from .policy import (
    admission,
    check_id,
    check_source,
    fingerprint,
    instant,
    suspicious,
)
from .search import DEFAULT_METHOD, answer, retrieve
from .storage import SQLiteStore
from .update import apply_batch


class Memory(SQLiteStore):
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

    def ingest(
        self,
        *,
        id,
        conversation,
        date,
        author,
        text,
        source_id="user",
        author_id=None,
        entities=None,
    ):
        bound = bindings(entities, author, author_id, source_id)
        with self.transaction():
            if result := self._gate(
                "append", id, conversation, date, author, text, source_id
            ):
                return result
            new = self._append(
                id,
                conversation,
                date,
                author,
                text,
                source_id=source_id,
                entities=bound,
            )
            return {"status": "buffered" if new else "duplicate", "new": new}

    def append(self, **params):
        """Compatibility API. Use ingest() for the reason or alerts() for the audit."""
        return self.ingest(**params)["new"]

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
            if self._live is not None:
                if plan.edits:
                    # A split changes both the surface forms and the source of a role.
                    self._live = None
                else:
                    self._live.forget(plan)
            return self._remember(id, signature, result)

    def _flush(self):
        batch = self._rows(True)
        if not batch:
            return self.version
        return apply_batch(self, batch, self._current(), self.version + 1)

    def quarantine(self, reason):
        """Explicitly skip an invalid extraction in a benchmark. Never infer facts."""
        with self.transaction():
            batch = self._rows(True)
            if not batch:
                raise ValueError("empty buffer")
            version = self.version + 1
            self._finish(batch, version, None, {"error": reason})
            if self._live is not None:
                self._live.extend([dict(m, batch=version) for m in batch], [])
            return version

    def flush(self):
        with self.transaction():
            return self._flush()

    def schedule(self, seconds, stop):
        if seconds <= 0:
            raise ValueError("positive interval required")
        while not stop.wait(seconds):
            self.flush()

    def resolve(self, name):
        """List confirmed identities on the last committed version, without a model call."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name required")
        with self.transaction():
            return self._current().aliases.resolve(name)

    def search(self, q, method=DEFAULT_METHOD, budget=640, entity_id=None):
        """Flush preceding events and rank the live view without taking a snapshot."""
        if entity_id is not None:
            entity_key(entity_id)
        with self.lock:
            self.flush()
            with self.transaction():
                return retrieve(self._current(entity_id), q, method, budget)

    def ask(
        self,
        *,
        id,
        conversation,
        date,
        author,
        text,
        budget=640,
        method=DEFAULT_METHOD,
        entity_id=None,
    ):
        if entity_id is not None:
            entity_key(entity_id)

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
                    cached = json.loads(old["answer"])
                    if cached.get("entity_id") != entity_id:
                        raise ValueError("conflicting question scope")
                    return cached
                self._flush()
            with self.transaction():
                # Another connection may have forgotten data between write and read.
                if result := self._gate(
                    "ask", id, conversation, date, author, text, "user"
                ):
                    return result
                version = self.version
                result = answer(
                    self._current(entity_id),
                    text,
                    self.model,
                    method=method,
                    budget=budget,
                )
                result["version"] = version
                if entity_id is not None:
                    result["entity_id"] = entity_id
                self._append(
                    id,
                    conversation,
                    date,
                    author,
                    text,
                    json.dumps(result, ensure_ascii=False),
                )
                return result
