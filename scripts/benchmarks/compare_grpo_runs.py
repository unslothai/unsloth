"""Pairwise equivalence diff for GRPO backend runs.

Reads the stats JSON written by `unsloth_grpo_common.write_stats` (the
`--stats_path` of qwen3_grpo_{vllm,naive,tpaged}.py) and reports per-step
loss / reward / step-time differences. A JSON list of per-step log dicts
(for example `trainer.state.log_history`) is accepted too.

Usage:
    python scripts/benchmarks/compare_grpo_runs.py \
        --ref logs/vllm_stats.json \
        --candidate logs/tpaged_stats.json
"""

from __future__ import annotations

import argparse
import json


def _arrays(path: str):
    with open(path) as f:
        logs = json.load(f)
    if isinstance(logs, dict):
        # `write_stats` schema.
        return {
            "loss": logs.get("losses", []),
            "reward": logs.get("rewards", []),
            "step_wall_s": logs.get("step_wall_s", []),
        }
    # Log-history entries: key by step so a metric logged on only some steps
    # is never paired with a different step of the other run.
    return {
        key: {l.get("step", i): l[key] for i, l in enumerate(logs, start = 1) if key in l}
        for key in ("loss", "reward", "kl", "grad_norm")
    }


def _diff(a, b):
    if not a or not b:
        return None
    # write_stats lists hold one entry per logged step (logging_steps=1), so
    # key them by 1-based step to line up with log-history "step" keys.
    if isinstance(a, list):
        a = dict(enumerate(a, start = 1))
    if isinstance(b, list):
        b = dict(enumerate(b, start = 1))
    diffs = [
        abs(a[k] - b[k])
        for k in sorted(set(a) & set(b))
        if a[k] is not None and b[k] is not None
    ]
    if not diffs:
        return None
    return {
        "n_compared": len(diffs),
        "max_abs": max(diffs),
        "mean_abs": sum(diffs) / len(diffs),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required = True)
    p.add_argument("--candidate", required = True)
    args = p.parse_args()

    ref_a = _arrays(args.ref)
    cand_a = _arrays(args.candidate)
    out = {"ref": args.ref, "candidate": args.candidate}
    for key in sorted(set(ref_a) | set(cand_a)):
        out[f"{key}_diff"] = _diff(ref_a.get(key), cand_a.get(key))
    print(json.dumps(out, indent = 2))


if __name__ == "__main__":
    main()
