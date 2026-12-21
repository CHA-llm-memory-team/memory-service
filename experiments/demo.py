"""Bundle the recorded graph, source messages and the exact contexts for offline use."""

import json

from graph_memory.models import Journal
from graph_memory.slots import SlotWriter

from .build import OUT, ROOT, build
from .evaluate import evaluate
from .matched import DIR
from .matched import evaluate as matched


def main():
    evaluate(check=True, slots=True)
    data = json.loads((OUT / "v2" / "evaluation.json").read_text())
    matched(check=True)
    paired = json.loads((DIR / "evaluation.json").read_text())
    for row in paired["rows"]:
        if row["domain"] in ("personal", "tts"):
            data["rows"].append(row)
    payload = {}
    for name in ("tts", "personal"):
        m, states = build(name, SlotWriter(Journal(OUT / "v2" / (name + ".jsonl"))))
        payload[name] = {
            "states": states,
            "messages": m.graph().messages,
            "rows": [r for r in data["rows"] if r["domain"] == name],
        }
        m.close()
    template = (ROOT / "viewer.html").read_text()
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = template.replace("/*__RUN__*/null", raw)
    (OUT / "demo.html").write_text(html)


if __name__ == "__main__":
    main()
