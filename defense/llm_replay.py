"""Воспроизвести слайды 4 и 5 без сети и весов модели. Python 3.11+."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.build import batches
from graph_memory import EventWriter, Memory
from graph_memory.models import INSTRUCTIONS, Journal, key
from graph_memory.slots import decode, encode

LOG = ROOT / "results/memory/v3/museum.jsonl"


def replay():
    journal = Journal(LOG, live=False)
    writer = EventWriter(journal)
    memory = Memory(":memory:", writer)
    try:
        feed = iter(batches("museum"))
        for version in (1, 2, 3):
            batch = next(feed)
            for msg in batch:
                memory.append(**msg)
            if version == 3:
                prompt, sources, records = encode(memory.graph(), batch)
            actual = memory.flush()
            assert actual == version
        row = json.loads(LOG.read_text(encoding="utf-8").splitlines()[2])
        assert len(journal.used) == 3 and journal.used[-1] == row
        assert row["kind"] == "slots" and row["key"] == key("slots", prompt)
        assert len(records) == 13 and len(sources) == 8
        assert sources["1"]["id"] == "M03.1" and records["K3"] == "F1.7"

        # Повторный разбор одной строки отделяет её диагностику от остального пакета.
        line = row["raw"].splitlines()[0]
        parsed, ignored = decode(line, sources, records)
        assert ignored == ["source 7"] and ignored[0] in writer.audit[2]
        before, after = memory.graph(2), memory.graph(3)
        old, new = before.facts[records["K3"]], after.facts["F3.1"]
        assert old.until == new.since == 3 and new.replaces == old.id
        assert old.id not in after.facts and new.id not in before.facts
        assert old.sources == ["M01.7"] and new.sources == ["M03.1"]
        assert (old.topic, new.topic) == ("Риф", "Янтарь")
        assert json.loads(parsed)[0] == [
            new.sources,
            new.subject,
            new.relation,
            new.object,
            new.topic,
            new.party,
            new.replaces,
        ]
        return {
            "system": INSTRUCTIONS["slots"],
            "prompt": prompt,
            "row": row,
            "old": asdict(old),
            "new": asdict(new),
            "ignored": ignored,
        }
    finally:
        memory.close()


if __name__ == "__main__":
    data = replay()
    if "--json" in sys.argv:
        print(json.dumps(data, ensure_ascii=False))
    else:
        print("Совпадение ключа запроса", data["row"]["key"])
        for label, value in [
            ("SYSTEM", data["system"]),
            ("USER", data["prompt"]),
            ("QWEN", data["row"]["raw"]),
            ("Отклонено в первой строке", data["ignored"]),
            ("Версия 2", data["old"]),
            ("Версия 3", data["new"]),
        ]:
            print("\n" + label, value, sep="\n")
