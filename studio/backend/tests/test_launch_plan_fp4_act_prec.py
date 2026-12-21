# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

MMQ = "GGML_CUDA_MMQ_PREC"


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


def _run(
    tmp_path: Path,
    cids,
    extra_env,
    retry = False,
) -> dict:
    models_dir = tmp_path / "models"
    if not models_dir.exists():
        H.materialize(str(models_dir))
    by_group: dict = {}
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
        env.pop("LAUNCH_PLAN_TEXTONLY_RETRY", None)
        if retry:
            env["LAUNCH_PLAN_TEXTONLY_RETRY"] = "1"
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
        res = subprocess.run(cmd, capture_output = True, text = True, env = env, timeout = 900)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        loaded = json.loads((cdir / "results.json").read_text(encoding = "utf-8"))
        for cid, row in loaded.items():
            for key in ("env_added", "retry_env_added"):
                row[key] = {
                    k: str(v).replace(str(cdir), "<RUN>") for k, v in (row.get(key) or {}).items()
                }
            out[cid] = (
                row,
                H.summary(row, str(models_dir)),
                H.normalize(row["argv"], str(models_dir)),
            )
    return out


NC = "nemochonk_95b_a7b_q4kxl"
NC_5090 = f"cuda-linux|{NC}|v32|g4|r64|auto"
NC_PRO6000 = f"cuda-linux|{NC}|v96|g4|r64|auto"
NC_WIN_PRO6000 = f"cuda-win|{NC}|v96|g4|r64|auto"
NC_SPARK = f"cuda-linux|{NC}|v110|g4|r128|gb10_linux"
NC_4090 = f"cuda-linux|{NC}|v24|g4|r64|auto"
NC_A6000ADA = f"cuda-linux|{NC}|v48|g4|r64|auto"
INKLING_5090 = "cuda-linux|inkling2_mini_q4kxl|v32|g4|r64|auto"
QWEN4_5090 = "cuda-linux|qwen4_35b_a3b_q4kxl|v32|g4|r64|auto"
BLACKWELL_NC = (NC_5090, NC_PRO6000, NC_WIN_PRO6000, NC_SPARK)
KEEP = (NC_4090, NC_A6000ADA, INKLING_5090, QWEN4_5090)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_blackwell_mxfp4_launches_with_q8_activations(tmp_path):
    cids = list(BLACKWELL_NC + KEEP)
    dflt = _run(tmp_path, cids, {})
    retry = _run(tmp_path, cids, {}, retry = True)
    killed = _run(tmp_path, cids, {"UNSLOTH_FP4_ACT_PREC": "auto"})
    user = _run(tmp_path, cids, {MMQ: "q4"})

    for cid in BLACKWELL_NC:
        row, summ, _argv = dflt[cid]
        assert row["env_added"].get(MMQ) == "q8", (cid, summ)
        assert retry[cid][0].get("retry_argv"), (cid, retry[cid][1])
        assert retry[cid][0]["retry_env_added"].get(MMQ) == "q8", (cid, retry[cid][1])
    for cid in KEEP:
        assert MMQ not in dflt[cid][0]["env_added"], (cid, dflt[cid][1])
        assert MMQ not in (retry[cid][0].get("retry_env_added") or {}), cid
    for cid in cids:
        assert MMQ not in killed[cid][0]["env_added"], (cid, killed[cid][1])
        assert (
            MMQ not in (user[cid][0].get("env_added") or {})
            or user[cid][0]["env_added"][MMQ] == "q4"
        ), cid
        # The env is the only change: the argv stays the same.
        assert dflt[cid][2] == killed[cid][2] == user[cid][2], cid
