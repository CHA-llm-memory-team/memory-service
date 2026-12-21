"""Protocol checks use a two-meeting fixture. Never generate or mutate study data."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.gspo import QUESTION, TRIALS, build, load_meetings
from graph_memory.models import Journal


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.transcripts = self.root / "transcripts.jsonl"
        self.data = [
            {
                "date": "2026-01-03",
                "start": "11:10",
                "turns": [
                    {"author": "Оля", "text": "Переносим встречу."},
                    {"author": "Лев", "text": "Принято."},
                ],
            },
            {
                "date": "2026-02-02",
                "start": "13:30",
                "turns": [
                    {"author": "Ира", "text": "Нужна запись."},
                    {"author": "Лев", "text": "Готово."},
                ],
            },
        ]
        self.write()

    def write(self):
        self.transcripts.write_text("".join(json.dumps(m) + "\n" for m in self.data))
        (self.root / "sha256.txt").write_text(
            hashlib.sha256(self.transcripts.read_bytes()).hexdigest()
        )

    def test_only_transcript_data(self):
        self.data[0]["turns"][0]["entities"] = {"Оля": "person:1"}
        self.write()
        with self.assertRaises(ValueError):
            list(load_meetings(self.transcripts))
        self.transcripts.write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            build(self.root)

    def test_roundtrip(self):
        requests = []

        def generate(engine, kind, prompt):
            requests.append((kind, prompt))
            if kind == "slots":
                self.assertNotIn(QUESTION, prompt)
                raw = (
                    "1|Оля|переносит|встречу|-|-|-|-\n2|SKIP"
                    if len(requests) == 1
                    else "да"
                )
            else:
                self.assertEqual(prompt.count(QUESTION), 1)
                raw = "?|-"
            return {"raw": raw, "ms": 0, "tokens": 1, "out": 2, "stop": "stop"}

        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with patch.object(Journal, "generate", generate):
                build(self.root, live=True)
            build(self.root, check=True)
        self.assertEqual([k for k, _ in requests if k == "slots"], ["slots", "slots"])
        self.assertEqual(requests[1][0], "slots")
        answers = json.loads((self.root / "answers.json").read_text())
        self.assertEqual([(a["method"], a["budget"]) for a in answers], TRIALS)
        self.assertTrue(all(a["version"] == 2 for a in answers))
        history = json.loads((self.root / "history.json").read_text())
        self.assertEqual([m["events"] for m in history], [1, 1])
        self.assertTrue(history[1]["error"])
