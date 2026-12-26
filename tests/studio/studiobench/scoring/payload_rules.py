# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Iterable

UNCOMPARABLE_ACROSS_ARMS: dict[str, str] = {
    "census_peak": (
        "chosen by a max() over per-action censuses that race the action's own teardown, so the "
        "moment it describes differs between arms. Measured swing on a null control, same bundle "
        "both sides: 70.1% within one arm."
    ),
}


def completed_cell_ids(records: Iterable[dict]) -> set[str]:
    return {
        r.get("cell_id")
        for r in records
        if r.get("row_type") == "cell" and r.get("completed") and r.get("cell_id")
    }


def aborted_cell_ids(records: Iterable[dict]) -> set[str]:
    return {
        r.get("cell_id")
        for r in records
        if r.get("row_type") == "cell_aborted" and r.get("cell_id")
    }


def windows_of_completed_cells(records: list[dict]) -> list[dict]:
    """Retries reuse the cell id; keep only the latest attempt."""
    from .from_payload import latest_attempt_rows

    records = list(latest_attempt_rows(records))
    done = completed_cell_ids(records)
    return [r for r in records if r.get("row_type") == "window" and r.get("cell_id") in done]


def censored_metrics(records: Iterable[dict]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in records:
        if r.get("row_type") != "action":
            continue
        action = r.get("action")
        cell = r.get("cell_id")
        expect = r.get("expect") or {}
        for key, value in expect.items():
            if key.endswith("_censored") and value:
                metric = f"{action}.{key[:-len('_censored')]}_ms"
                out.setdefault(metric, set()).add(cell)
        if r.get("ran") and r.get("expect_ok") is False:
            for key in r.get("timings") or {}:
                out.setdefault(f"{action}.{key}", set()).add(cell)
    return out


def measured_cells(records: Iterable[dict], metric: str) -> set[str]:
    action, _, key = metric.partition(".")
    done = completed_cell_ids(records)
    out: set[str] = set()
    for r in records:
        if r.get("row_type") != "action" or r.get("action") != action:
            continue
        if r.get("cell_id") not in done or not r.get("ran") or r.get("expect_ok") is False:
            continue
        value = (r.get("timings") or {}).get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out.add(r.get("cell_id"))
    return out


def refuse_partial_censoring(records: list[dict], metric: str) -> str | None:
    """Checked per cell: surviving repetitions select against the effect."""
    censored = censored_metrics(records).get(metric, set())
    done = completed_cell_ids(records)
    censored = {c for c in censored if c in done}
    if not censored:
        return None
    measured = measured_cells(records, metric)
    if not measured:
        return None
    rungs_censored = sorted({c.split(".", 1)[0] for c in censored if c})
    rungs_measured = sorted({c.split(".", 1)[0] for c in measured if c})
    where = (
        f"at {rungs_censored} and measured at {rungs_measured}"
        if set(rungs_censored) != set(rungs_measured)
        else f"on {len(censored)} of {len(censored) + len(measured)} cells within {rungs_censored}"
    )
    return (
        f"{metric} is censored {where}. Pooling what is left reports the cells that could answer "
        f"as if they were the whole ladder, and the ones that could not are the slow ones."
    )


def refuse_uncomparable(metric: str) -> str | None:
    for key, why in UNCOMPARABLE_ACROSS_ARMS.items():
        if metric == key or metric.startswith(key + "."):
            return f"{metric} is not comparable across arms: {why}"
    return None


def settled(action_row: dict) -> bool:
    return bool((action_row.get("expect") or {}).get("settled"))


def comparability_key(run_meta: dict) -> str:
    import hashlib
    import json

    blob = json.dumps(comparability_fields(run_meta), sort_keys = True, default = str).encode()
    return "cmp:" + hashlib.sha256(blob).hexdigest()[:10]


def run_metas(records: Iterable[dict]) -> list[dict]:
    return [r for r in records if r.get("row_type") == "run_meta"]


def merged_run_meta(records: Iterable[dict]) -> tuple[dict | None, list[str]]:
    metas = run_metas(records)
    if not metas:
        return None, []
    merged = dict(metas[0])
    rungs: list = []
    for m in metas:
        for rung in m.get("rungs") or []:
            if rung not in rungs:
                rungs.append(rung)
    merged["rungs"] = rungs
    base = comparability_fields(metas[0])
    conflicts: list[str] = []
    for m in metas[1:]:
        other = comparability_fields(m)
        for key in sorted(base):
            if key == "rungs":
                continue
            if other.get(key) != base.get(key):
                line = f"{key}: {base.get(key)!r} != {other.get(key)!r}"
                if line not in conflicts:
                    conflicts.append(line)
    return merged, conflicts


def comparability_fields(run_meta: dict) -> dict:
    platform = run_meta.get("platform") or {}
    return {
        "corpus_hash": run_meta.get("corpus_hash"),
        "tier": run_meta.get("tier"),
        "rungs": run_meta.get("rungs"),
        "engine": platform.get("engine"),
        "tool_version": run_meta.get("tool_version"),
        "instrument_level": run_meta.get("instrument_level"),
        "cadence": run_meta.get("cadence"),
        "stream_tail_chars": run_meta.get("stream_tail_chars"),
        "corpus_dollars": run_meta.get("corpus_dollars"),
        # `bool` maps payloads from before `click_probe` to False.
        "click_probe": bool(run_meta.get("click_probe")),
        "probe_init_script": run_meta.get("probe_init_script"),
        "inject_stream_cost_ms": run_meta.get("inject_stream_cost_ms"),
        # webkit runs on Darwin and Linux, so engine alone misses the host.
        "system": platform.get("system"),
        "machine": platform.get("machine"),
        "node": platform.get("node"),
        # Headed and headless Chromium differ since Playwright 1.57.
        "headed": bool(run_meta.get("headed")),
    }


def explain_incomparable(a: dict, b: dict) -> list[str]:
    fa, fb = comparability_fields(a), comparability_fields(b)
    return [
        f"{k}: {fa[k]!r} != {fb[k]!r}" for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)
    ]
