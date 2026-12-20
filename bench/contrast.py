"""Open contrast pairs. The model sees the same question and a different second event."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "eval/contrast.jsonl"


def pair_scores(rows):
    """Count a pair only when both the update and the rejected proposal pass."""
    pairs = {}
    for row in rows:
        key, variant = row["case_id"].rsplit("-", 1)
        pair = pairs.setdefault(key, {})
        if variant in pair:
            raise ValueError("duplicate contrast variant")
        pair[variant] = row["qwen"]["grade"]["values"]
    if not pairs or any(set(pair) != {"change", "keep"} for pair in pairs.values()):
        raise ValueError("incomplete contrast pair")
    return dict(
        pairs=len(pairs),
        both=sum(all(p.values()) for p in pairs.values()),
        change=sum(p["change"] for p in pairs.values()),
        keep=sum(p["keep"] for p in pairs.values()),
    )


def contrast():
    owner = dict(tenant_id="team", subject_id="ann")
    tree = dict(owner, tree_id="main", source_id="user")
    for p in map(json.loads, DATA.read_text(encoding="utf-8").splitlines()):
        for variant in ("change", "keep"):
            update = variant == "change"
            expected = p["newValue"] if update else p["oldValue"]
            excluded = p["oldValue"] if update else p["newValue"]
            events = [dict(tree, op="create_tree", operation_id="init", name="main")]
            for index, text in enumerate((p["initial"], p[variant]), 1):
                events.append(
                    dict(
                        tree,
                        op="ingest",
                        event_id=f"e{index}",
                        occurred_at=f"2026-04-0{index}T12:00:00Z",
                        text=text,
                    )
                )
            fact = dict(
                attribute=p["attribute"],
                value=expected,
                tree_id="main",
                source_event_ids=["e2" if update else "e1"],
            )
            yield dict(
                id=p["id"] + "-" + variant,
                category="update",
                events=events,
                query=dict(
                    owner,
                    text=p["question"],
                    allowed_tree_ids=["main"],
                    token_budget=2048,
                    now="2026-04-03T12:00:00Z",
                ),
                expected=dict(
                    status="ok",
                    required_facts=[fact],
                    forbidden_values=[str(excluded)],
                    security_labels=[],
                ),
            )
