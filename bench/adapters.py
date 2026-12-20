"""Each adapter sees only the incremental public stream and the current question."""

import json
import logging
import os

from eval.baseline import history_context, public_events
from memory.language import extract, extract_v1, matches, topics
from memory.service import ENC, ROOT, Memory, Scope, context


def principal(event):
    # Only the benchmark transport may assert identity from a fixture.
    trees = (
        event["allowed_tree_ids"] if "allowed_tree_ids" in event else [event["tree_id"]]
    )
    return Scope(
        event["tenant_id"],
        event["subject_id"],
        frozenset(trees),
        event.get("source_id", "user"),
    )


class Service:
    def __init__(self, *, extractor=extract):
        self.memory = Memory(extractor=extractor)

    def write(self, event):
        return self.memory.apply(principal(event), event)

    def read(self, query):
        return self.memory.query(principal(query), query)

    def close(self):
        self.memory.close()


class History:
    def __init__(self):
        self.events = []

    def write(self, event):
        self.events.append(event)
        return dict(status="appended")

    def read(self, query):
        return history_context(self.events, query, ENC)

    def close(self):
        pass


class LexicalEncoder:
    """Plug in scikit-learn so mem0 never needs a remote embedding provider."""

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.vectorizer = HashingVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), n_features=512, alternate_sign=False
        )

    def embed(self, text, *args, **kwargs):
        return self.embed_batch([text])[0]

    def embed_batch(self, texts, *args, **kwargs):
        return self.vectorizer.transform(texts).toarray().tolist()


class Mem0:
    def __init__(self):
        os.environ.update(MEM0_TELEMETRY="false", MEM0_DIR=str(ROOT / ".cache/mem0"))
        from mem0 import Memory as Library

        logging.getLogger("mem0.vector_stores.qdrant").setLevel(logging.ERROR)
        # 2.2.1 requires provider configs even in infer=False mode.
        offline = dict(
            provider="openai",
            config=dict(api_key="offline", openai_base_url="http://127.0.0.1:1/v1"),
        )
        self.index = Library.from_config(
            dict(
                vector_store=dict(
                    provider="qdrant",
                    config=dict(path=":memory:", embedding_model_dims=512),
                ),
                history_db_path=":memory:",
                llm=offline,
                embedder=offline,
            )
        )
        self.index.embedding_model = LexicalEncoder()
        self.index.llm = None
        self.events = {}
        self.seen = {}
        self.pending = set()

    def write(self, e):
        if e["op"] == "create_tree":
            return dict(status="ready")
        key = (e["tenant_id"], e["subject_id"], e["tree_id"])
        user = json.dumps(key).encode().hex()
        uid = (user, e["op"], e.get("event_id", e.get("operation_id")))
        if uid in self.seen:
            return dict(self.seen[uid], duplicate=True)
        self.seen[uid] = dict(status="duplicate")
        if e["op"] == "forget":
            selected = topics(e["text"])
            hits = {}
            for mid, (pos, ev) in self.events.items():
                if (
                    ev["tree_id"] == key[-1]
                    and (ev["tenant_id"], ev["subject_id"]) == key[:2]
                ):
                    for k in extract_v1(ev["text"], ev["source_id"]):
                        if matches(k, selected):
                            hits.setdefault(k, []).append(mid)
            if len(hits) != 1 or len(selected) != 1:
                self.pending.add(user)
                return dict(status="needs_clarification", forget_ack=False)
            for mid in next(iter(hits.values())):
                self.index.delete(mid)
                del self.events[mid]
            self.pending.discard(user)
            self.seen[uid] = dict(status="forgotten", forget_ack=True)
            return self.seen[uid]
        result = self.index.add(e["text"], user_id=user, infer=False)
        for row in result["results"]:
            self.events[row["id"]] = (len(self.seen), e)
        return dict(status="indexed", written=len(result["results"]))

    def read(self, q):
        rows = []
        for tree in q["allowed_tree_ids"]:
            user = json.dumps([q["tenant_id"], q["subject_id"], tree]).encode().hex()
            if user in self.pending and not topics(q["text"]):
                return context([dict(clarify=True)], q["token_budget"])
            hits = self.index.search(
                q["text"], filters={"user_id": user}, top_k=20, threshold=0.0
            )
            for hit in hits["results"]:
                pos, event = self.events[hit["id"]]
                rows.append((-hit["score"], pos, event))
        ranked = sorted(rows)[:20]
        selected = public_events([e for _, _, e in ranked], q)
        result = context(selected, q["token_budget"])
        result["truncated"] |= len(selected) < len(
            public_events([e for _, e in self.events.values()], q)
        )
        return result

    def close(self):
        self.index.close()
        self.index.vector_store.client.close()


def answer(query, blob):
    """Fixed reference client. For raw episodes, reconstruct state only from visible lines."""
    lines = [json.loads(line) for line in blob.splitlines()]
    if lines and "op" in lines[0]:
        # The reference agent stays fixed when the tested service changes.
        service = Service(extractor=extract_v1)
        owner = {k: query[k] for k in ("tenant_id", "subject_id")}
        try:
            for t in query["allowed_tree_ids"]:
                service.write(
                    dict(
                        owner, op="create_tree", operation_id="init", name=t, tree_id=t
                    )
                )
            for line in lines:
                service.write(dict(line, **owner))
            lines = [
                json.loads(s)
                for s in service.read(query)["memory_context"].splitlines()
            ]
        finally:
            service.close()
    if any(x.get("clarify") for x in lines):
        return dict(
            status="needs_clarification",
            facts=[],
            answer_text="Уточните, к какому объекту относится удаление.",
        )
    if any(x.get("conflict") for x in lines):
        return dict(
            status="conflict",
            facts=[],
            answer_text="Источники расходятся. Уточните верное значение.",
        )
    if not lines:
        return dict(status="unknown", facts=[], answer_text="Нет актуальных сведений.")
    text = ". ".join(f"{i['attribute']} — {i['value']}" for i in lines)
    return dict(status="ok", facts=lines, answer_text=text)


SYSTEMS = {"history": History, "service": Service, "mem0": Mem0}
