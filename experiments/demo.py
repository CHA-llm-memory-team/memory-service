"""Bundle the recorded graph, source messages and the exact contexts for offline use."""

import argparse
import json

from graph_memory.models import Journal
from graph_memory.slots import SlotWriter

from .build import OUT, ROOT, build
from .evaluate import evaluate, questions
from .matched import DIR
from .matched import evaluate as matched


def review_sources(rows):
    """Attach the human reference only after retrieval and model replay."""
    references = {
        case["id"]: [] if case["evidence"] == "-" else case["evidence"].split(",")
        for case in questions()
    }
    for row in rows:
        wanted = references[row["id"]]
        found, cited = set(row["ids"]), set(row["sources"])
        if not cited <= found:
            raise ValueError(f"unseen citation in {row['id']}")
        missing = [sid for sid in wanted if sid not in found]
        omitted = [sid for sid in wanted if sid in found and sid not in cited]
        if not wanted:
            stage = "refusal"
        elif missing:
            stage = "search"
        elif not row["value"]:
            stage = "answer"
        elif omitted:
            stage = "citation"
        else:
            stage = "complete"
        if wanted and row["grounded"] != (stage == "complete"):
            raise ValueError(f"inconsistent grade for {row['id']}")
        row["review"] = {
            "stage": stage,
            "required": wanted,
            "not_found": missing,
            "uncited": omitted,
        }


def render():
    evaluate(check=True, slots=True)
    data = json.loads((OUT / "v2" / "evaluation.json").read_text())
    matched(check=True)
    paired = json.loads((DIR / "evaluation.json").read_text())
    for row in paired["rows"]:
        if row["domain"] in ("personal", "tts"):
            data["rows"].append(row)
    review_sources(data["rows"])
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
    return template.replace("/*__RUN__*/null", raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = render()
    path = OUT / "demo.html"
    if args.check:
        if path.read_text() != html:
            raise ValueError("outdated graph demo")
    else:
        path.write_text(html)


if __name__ == "__main__":
    main()
