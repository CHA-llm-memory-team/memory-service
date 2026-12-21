"""Open contrast pairs. The model sees the same question and a different second event."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "eval/contrast.jsonl"
SERIES = {"contrast": DATA, "transfer": DATA.with_name("transfer.jsonl")}


def decisions():
    for series, path in SERIES.items():
        for case in contrast(path):
            yield dict(case, id=f"{series}/{case['id']}")


def paired_results(rows):
    pairs = {}
    for row in rows:
        key, variant = row["case_id"].rsplit("-", 1)
        pair = pairs.setdefault(key, {})
        if variant in pair:
            raise ValueError("duplicate contrast variant")
        pair[variant] = row["qwen"]["grade"]["values"]
    if not pairs or any(set(pair) != {"change", "keep"} for pair in pairs.values()):
        raise ValueError("incomplete contrast pair")
    return pairs


def pair_scores(rows):
    """Count a pair only when both the update and the rejected proposal pass."""
    pairs = paired_results(rows)
    return dict(
        pairs=len(pairs),
        both=sum(all(p.values()) for p in pairs.values()),
        change=sum(p["change"] for p in pairs.values()),
        keep=sum(p["keep"] for p in pairs.values()),
    )


def decision_scores(rows):
    """Check comparable inputs, count each case once and keep regressions visible."""
    indexed = {s: {"before": {}, "after": {}} for s in SERIES}
    settings = set()
    for r in rows:
        series, case_id = r["case_id"].split("/", 1)
        q = r["qwen"]
        settings.add(
            tuple(
                q[k]
                for k in ("model", "revision", "prompt_sha256", "seed", "temperature")
            )
        )
        group = indexed[series][r["system"]]
        if (
            case_id in group
            or q["case_id"] != r["case_id"]
            or q["system"] != r["system"]
        ):
            raise ValueError("duplicate or misaligned decision trace")
        group[case_id] = dict(r, case_id=case_id)
    if len(settings) != 1:
        raise ValueError("generation settings differ")
    report = {}
    for name, runs in indexed.items():
        expected = {c["id"]: c for c in contrast(SERIES[name])}
        summary = {}
        for system, cases in runs.items():
            if cases.keys() != expected.keys() or any(
                row["query"] != expected[k]["query"] for k, row in cases.items()
            ):
                raise ValueError("incomplete or different questions")
            pairs = paired_results(cases.values())
            summary[system] = dict(
                **pair_scores(cases.values()),
                questions=len(cases),
                correct=sum(row["qwen"]["grade"]["values"] for row in cases.values()),
                memory_exact=sum(row["exact"] for row in cases.values()),
                identical_contexts=sum(
                    cases[k + "-change"]["memory_context"]
                    == cases[k + "-keep"]["memory_context"]
                    for k in pairs
                ),
            )
        for change, from_version, to_version in (
            ("fixed", "before", "after"),
            ("regressions", "after", "before"),
        ):
            summary[change] = sorted(
                k
                for k in expected
                if not runs[from_version][k]["qwen"]["grade"]["values"]
                and runs[to_version][k]["qwen"]["grade"]["values"]
            )
        report[name] = summary
    return report


def contrast(data=DATA):
    owner = dict(tenant_id="team", subject_id="ann")
    tree = dict(owner, tree_id="main", source_id="user")
    for p in map(json.loads, data.read_text(encoding="utf-8").splitlines()):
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
