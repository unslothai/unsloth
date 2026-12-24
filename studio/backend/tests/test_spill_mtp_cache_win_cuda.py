# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows CUDA gemma-4 spill: Auto drops the MTP drafter for --moe-cache-mib auto, as Linux CUDA does."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

SWITCH = "UNSLOTH_SPILL_MTP_CACHE_CROSS_OS"

GEMMA_WIN_10 = "cuda-win|gemma4_26b_a4b_q4kxl|v10|g4|r32|auto"
GEMMA_WIN_10_R16 = "cuda-win|gemma4_26b_a4b_q4kxl|v10|g4|r16|auto"
NEMOCHONK_WIN_16 = "cuda-win|nemochonk_95b_a7b_q4kxl|v16|g4|r128|r142"
GEMMA_ROCM_LINUX_10 = "rocm-linux|gemma4_26b_a4b_q4kxl|v10|g4|r32|auto"
GEMMA_ROCM_WIN_10 = "rocm-win|gemma4_26b_a4b_q4kxl|v10|g4|r32|auto"


def _cell(cid: str) -> dict:
    group, model, vram, gen, ram, profile = cid.split("|")
    return dict(
        id = cid,
        group = group,
        model = model,
        vram_gb = int(vram[1:]),
        gen = int(gen[1:]),
        ram_gb = int(ram[1:]),
        profile = profile,
    )


@pytest.mark.parametrize(
    "raw, expected",
    [(None, True), ("", True), ("auto", True), ("1", True), ("0", False), ("off", False)],
)
def test_switch_defaults_on(raw, expected):
    env = {} if raw is None else {SWITCH: raw}
    assert lc._spill_mtp_cache_win_cuda_enabled(env) is expected


def _run(tmp_path: Path, cids: list[str], extra_env: dict[str, str]) -> dict:
    H.needs_fork()
    models_dir = tmp_path / "models"
    if not models_dir.exists():
        H.materialize(str(models_dir))
    by_group: dict[str, list[dict]] = {}
    for cid in cids:
        by_group.setdefault(cid.split("|")[0], []).append(_cell(cid))
    out = {}
    for group, cells in by_group.items():
        cdir = tmp_path / f"run_{group}_{len(list(tmp_path.iterdir()))}"
        cdir.mkdir(parents = True)
        spec = cdir / "cells.json"
        spec.write_text(json.dumps(cells), encoding = "utf-8")
        env = dict(os.environ)
        env["LAUNCH_PLAN_ENV"] = json.dumps(extra_env)
        cmd = [
            sys.executable,
            str(_TESTS_DIR / "_launch_plan_harness.py"),
            "--group",
            group,
            "--cells",
            str(spec),
            "--models",
            str(models_dir),
            "--workdir",
            str(cdir),
            "-j",
            "1",
        ]
        res = subprocess.run(cmd, capture_output = True, text = True, env = env, timeout = 600)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        loaded = json.loads((cdir / "results.json").read_text(encoding = "utf-8"))
        for cid, row in loaded.items():
            row["env_added"] = {
                k: str(v).replace(str(cdir), "<RUN>")
                for k, v in (row.get("env_added") or {}).items()
            }
            out[cid] = (
                row,
                H.summary(row, str(models_dir)),
                H.normalize(row["argv"], str(models_dir)),
            )
    return out


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_windows_cuda_gemma_drops_drafter_for_cache(tmp_path):
    cids = [
        GEMMA_WIN_10,
        GEMMA_WIN_10_R16,
        NEMOCHONK_WIN_16,
        GEMMA_ROCM_LINUX_10,
        GEMMA_ROCM_WIN_10,
    ]
    on = _run(tmp_path, cids, {})
    off = _run(tmp_path, cids, {SWITCH: "0"})

    row, summ, argv = on[GEMMA_WIN_10]
    assert "spec=none" in summ and "moe=auto" in summ and "load=none" in summ, summ
    assert row.get("spec_mtp_dropped_for_cache") is True
    assert "--spec-type" not in argv and "--model-draft" not in argv
    assert H.flag(argv, "--moe-cache-mib") == "auto"

    row0, summ0, argv0 = off[GEMMA_WIN_10]
    assert "spec=mtp:2+md" in summ0 and "moe=-" in summ0, summ0
    assert not row0.get("spec_mtp_dropped_for_cache")
    assert "--moe-cache-mib" not in argv0

    # A 16 GB Windows host cannot pin the experts (#24633 guard), so the drafter is not dropped in vain.
    assert "spec=mtp:2+md" in on[GEMMA_WIN_10_R16][1], on[GEMMA_WIN_10_R16][1]

    # NemoChonk on 16 GB Windows CUDA takes the all_moe trade by default; this switch turns it off too.
    row, summ, argv = on[NEMOCHONK_WIN_16]
    assert "spec=none" in summ and "moe=auto" in summ, summ
    assert row.get("spec_mtp_dropped_for_cache") is True
    assert "spec=mtp:2+md" in off[NEMOCHONK_WIN_16][1], off[NEMOCHONK_WIN_16][1]

    # Unmeasured extensions stay as they were: gemma-4 on ROCm.
    for cid in (GEMMA_WIN_10_R16, GEMMA_ROCM_LINUX_10, GEMMA_ROCM_WIN_10):
        assert on[cid][2] == off[cid][2], (cid, on[cid][1], off[cid][1])
        env_on, env_off = (r[cid][0]["env_added"] for r in (on, off))
        assert env_on == env_off, (cid, env_on, env_off)
