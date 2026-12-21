"""Build the offline GSPO viewer from saved output. No inference and no network."""

import argparse
import json
from pathlib import Path

from .gspo import ROOT, load_meetings
from .gspo_audit import audit, read


def viewer(root=ROOT):
    data = read(root / "graph.json")
    calls = {
        row["key"]: row
        for line in (root / "calls.jsonl").read_text().splitlines()
        if (row := json.loads(line))
    }
    history = read(root / "history.json")
    messages = [
        m for meeting in load_meetings(root / "transcripts.jsonl") for m in meeting
    ]
    for h in history:
        call = calls[h["key"]]
        h.update({k: call[k] for k in ("raw", "ms", "tokens", "out", "stop")})
    data.update(
        history=history,
        messages=messages,
        answers=read(root / "answers.json"),
        audit=audit(root),
    )
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = Path(__file__).with_name("gspo_viewer.html").read_text()
    assert html.count("__EXPERIMENT__") == 1
    return html.replace("__EXPERIMENT__", payload)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--output", type=Path)
    opt = cli.parse_args()
    out = opt.output or opt.root / "index.html"
    out.write_text(viewer(opt.root), encoding="utf-8")
    print(out)
