"""Publish the paired experiment as one local page, using only replayed data."""

import argparse
import json

from graph_memory.graph import norm
from graph_memory.models import Journal

from .build import ROOT
from .chains import DIR, load_stream
from .relay_data import manual


def render():
    structural = json.loads((DIR / "structure.json").read_text())
    language = json.loads((DIR / "language.json").read_text())
    actual, _ = load_stream(Journal(DIR / "writes.jsonl"))
    graph, _ = manual()
    names = {f.subject for f in graph.facts.values()} | {
        f.object for f in graph.facts.values()
    }
    issues = []
    for sid in language["missing"] + language["wrong"]:
        wanted = graph.facts["f" + sid]
        got = actual.facts.get("f" + sid)
        found = f"{got.subject} → {got.object}" if got else "связь отсутствует"
        issues.append(
            f"{sid}. {graph.messages[sid]['text']} По эталону {wanted.subject} → {wanted.object}, в записи {found}."
        )
    data = {
        "summary": structural["summary"],
        "live": language["summary"],
        "rows": language["rows"],
        "titles": {norm(n): n for n in sorted(names)},
        "issues": issues,
        "quotes": {
            sid: m["author"] + ". " + m["text"] for sid, m in graph.messages.items()
        },
    }
    template = (ROOT / "relay_viewer.html").read_text()
    return template.replace(
        "/*__DATA__*/null",
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = render()
    path = DIR / "routes.html"
    if args.check:
        if path.read_text() != html:
            raise ValueError("outdated route viewer")
    else:
        path.write_text(html)
