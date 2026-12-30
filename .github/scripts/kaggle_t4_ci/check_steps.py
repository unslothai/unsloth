# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Stands down when max_steps is invalid or so low the payload would report that loss did not decrease."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from legs import LEGS  # noqa: E402


def _log(msg: str) -> None:
    print(f"[steps] {msg}", flush = True)


def _out(key: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding = "utf-8") as fh:
            fh.write(f"{key}={value}\n")
    _log(f"{key}={value}")


def parse_steps(raw: str) -> int | None:
    try:
        steps = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return steps if steps > 0 else None


def reference_steps(payload_dir: Path, leg: str = "control") -> int | None:
    """None means unknown, which the build step treats as not comparable, so the reference band is dropped."""
    try:
        name = LEGS[leg].reference
        if not name:
            return None
        sys.path.insert(0, str(payload_dir))
        from run_t4_smoke import reference_step_count

        data = json.loads((payload_dir / "references" / name).read_text(encoding = "utf-8"))
        return reference_step_count(data)
    except Exception:  # noqa: BLE001
        return None


def reference_metrics(payload_dir: Path, leg: str = "control") -> list[dict]:
    name = LEGS[leg].reference
    if not name:
        return []
    path = payload_dir / "references" / name
    data = json.loads(path.read_text(encoding = "utf-8"))
    metrics = data.get("metrics")
    return metrics if isinstance(metrics, list) else []


def minimum_steps(metrics: list[dict], failures) -> int | None:
    """None means no prefix passes; it must not be read as a floor of zero."""
    for n in range(1, len(metrics) + 1):
        if not failures(metrics[:n]):
            return n
    return None


def decide(raw: str, payload_dir: Path) -> tuple[bool, str]:
    steps = parse_steps(raw)
    if steps is None:
        return True, (
            f"max_steps was dispatched as {str(raw)[:80]!r}, which is not a positive "
            f"integer. Every leg forwards it to the payload, where argparse rejects it "
            f"and the process dies before it can judge itself, so the run would have "
            f"spent a Kaggle session to report the pull request red for a typo."
        )

    sys.path.insert(0, str(payload_dir))
    try:
        from run_t4_smoke import optimisation_failures
    except Exception as exc:  # noqa: BLE001
        return True, (
            f"the payload's optimisation_failures could not be read "
            f"({type(exc).__name__}), so the step count that trains anything is "
            f"unknown and this run cannot be judged before it is paid for."
        )

    try:
        metrics = reference_metrics(payload_dir)
    except Exception as exc:  # noqa: BLE001
        return True, (
            f"the committed reference could not be read ({type(exc).__name__}), so the "
            f"step count below which the fp16 scaler leaves a run with no applied "
            f"optimizer update is unknown."
        )

    floor = minimum_steps(metrics, optimisation_failures)
    if floor is None:
        return True, (
            "no prefix of the committed reference satisfies the payload's own "
            "optimisation checks, so the shortest run that trains anything cannot be "
            "measured. Recapture the reference before dispatching a step count."
        )
    if steps < floor:
        return True, (
            f"max_steps={steps} is below {floor}, the shortest run the committed "
            f"reference shows applying an optimizer update: under fp16 the gradient "
            f"scaler skips the leading steps, and this workflow passes no "
            f"--init-loss-scale, so a shorter run trains nothing and reports red for "
            f"the step count rather than for the code. Dispatch at least {floor}, or "
            f"wire --init-loss-scale and recapture the reference with it."
        )
    return False, f"max_steps={steps} is at or above the measured floor of {floor}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", required = True, help = "the dispatched value, unvalidated")
    ap.add_argument("--payload-dir", required = True)
    args = ap.parse_args()

    stand_down, reason = decide(args.max_steps, Path(args.payload_dir))
    if stand_down:
        print(
            f"::warning title=Stood down on the dispatched step count::{reason}",
            flush = True,
        )
    else:
        _log(reason)
    _out("stand_down", "true" if stand_down else "false")
    _out("reason", reason)

    # Use the parsed value everywhere: raw strings like "+10" or "010" would mismatch the reference.
    steps = parse_steps(args.max_steps)
    if steps is not None:
        _out("steps", str(steps))
    ref_steps = reference_steps(Path(args.payload_dir))
    _out("reference_steps", "" if ref_steps is None else str(ref_steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
