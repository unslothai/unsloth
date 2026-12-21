# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#24671: Studio's Windows CUDA keep-alive (GGML_CUDA_KEEPALIVE=1) is on by default only for GeForce cards, the class it
was measured on. A Windows RTX PRO 6000 / RTX 6000 Ada launch leaves it unset unless UNSLOTH_WIN_CUDA_KEEPALIVE=1 asks
for it; the RTX 5090 plan, the argv of every cell and the Linux plans do not change."""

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

KA = "GGML_CUDA_KEEPALIVE"
WIN_5090 = "cuda-win|qwen4_35b_a3b_q4kxl|v32|g4|r64|auto"
WIN_PRO6000 = "cuda-win|qwen4_35b_a3b_q4kxl|v96|g4|r128|auto"
WIN_6000ADA = "cuda-win|qwen4_35b_a3b_q4kxl|v48|g4|r64|auto"
LINUX_PRO6000 = "cuda-linux|qwen4_35b_a3b_q4kxl|v96|g4|r128|auto"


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


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_windows_keepalive_default_only_on_geforce(tmp_path):
    cids = [WIN_5090, WIN_PRO6000, WIN_6000ADA, LINUX_PRO6000]
    dflt = _run(tmp_path, cids, {})
    forced = _run(tmp_path, cids, {"UNSLOTH_WIN_CUDA_KEEPALIVE": "1"})
    off = _run(tmp_path, cids, {"UNSLOTH_WIN_CUDA_KEEPALIVE": "0"})

    # The reporter's shape: one 96 GB RTX PRO 6000, full offload, MTP, 4 slots, the vision projector.
    row, summ, argv = dflt[WIN_PRO6000]
    assert H.flag(argv, "--spec-type") == "draft-mtp" and H.flag(argv, "--parallel") == "4", summ
    assert H.flag(argv, "-ngl") == "-1" and "--mmproj" in argv, summ
    assert KA not in row["env_added"], summ
    assert KA not in dflt[WIN_6000ADA][0]["env_added"], dflt[WIN_6000ADA][1]

    # The class it was measured on keeps it.
    assert dflt[WIN_5090][0]["env_added"].get(KA) == "1", dflt[WIN_5090][1]

    # An explicit opt-in turns it on for any single-GPU Windows card; =0 turns it off everywhere.
    for cid in (WIN_5090, WIN_PRO6000, WIN_6000ADA):
        assert forced[cid][0]["env_added"].get(KA) == "1", (cid, forced[cid][1])
        assert KA not in off[cid][0]["env_added"], (cid, off[cid][1])

    # Linux never gets it; the argv of every cell is the same under all three settings.
    for res in (dflt, forced, off):
        assert KA not in res[LINUX_PRO6000][0]["env_added"]
    for cid in cids:
        assert dflt[cid][2] == forced[cid][2] == off[cid][2], cid
