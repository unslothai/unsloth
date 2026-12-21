# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A 16 GB Windows CUDA NemoChonk Auto launch takes the Linux drafter/cache trade by default (drops Auto MTP for
--moe-cache-mib auto) on the normal launch and on the text-only mmproj retry, at the default ubatch so the context
does not shrink below the MTP plan (UNSLOTH_SPILL_MTP_CACHE_WIN_UBATCH=1 raises it). UNSLOTH_SPILL_MTP_CACHE_WIN_ALL=0 or UNSLOTH_SPILL_MTP_CACHE_CROSS_OS=0 keeps the
MTP plan; Linux plans and other Windows card sizes are unchanged either way."""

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

SWITCH = "UNSLOTH_SPILL_MTP_CACHE_WIN_ALL"
OFF = {SWITCH: "0"}

WIN_16_R64 = "cuda-win|nemochonk_95b_a7b_q4kxl|v16|g4|r64|r142"
WIN_16_R128 = "cuda-win|nemochonk_95b_a7b_q4kxl|v16|g4|r128|r142"
WIN_12 = "cuda-win|nemochonk_95b_a7b_q4kxl|v12|g4|r64|r142"
WIN_24 = "cuda-win|nemochonk_95b_a7b_q4kxl|v24|g4|r64|r142"
WIN_16_R32 = "cuda-win|nemochonk_95b_a7b_q4kxl|v16|g4|r32|r142"
LINUX_16 = "cuda-linux|nemochonk_95b_a7b_q4kxl|v16|g4|r64|r142"
GEMMA_WIN_10 = "cuda-win|gemma4_26b_a4b_q4kxl|v10|g4|r32|auto"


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


@pytest.mark.parametrize(
    "arch, raw, cross_os, expected",
    [
        ("nemochonk", None, None, True),
        ("nemochonk", "", None, True),
        ("nemochonk", "auto", None, True),
        ("nemochonk", "1", None, True),
        ("nemochonk", "on", None, True),
        ("nemochonk", "0", None, False),
        ("nemochonk", "1", "0", False),
        ("nemochonk", None, "0", False),
        ("gemma4", "1", None, False),
        ("qwen4exp", "1", None, False),
        (None, "1", None, False),
    ],
)
def test_switch_defaults_on(arch, raw, cross_os, expected):
    env = {}
    if raw is not None:
        env[SWITCH] = raw
    if cross_os is not None:
        env["UNSLOTH_SPILL_MTP_CACHE_CROSS_OS"] = cross_os
    assert lc._spill_mtp_cache_win_all_enabled(arch, env) is expected


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_windows_nemochonk_16g_drops_drafter_for_cache(tmp_path):
    cids = [WIN_16_R64, WIN_16_R128, WIN_12, WIN_24, WIN_16_R32, LINUX_16, GEMMA_WIN_10]
    on = _run(tmp_path, cids, {})
    off = _run(tmp_path, cids, OFF)

    for cid in (WIN_16_R64, WIN_16_R128):
        row0, summ0, argv0 = off[cid]
        assert "spec=mtp:2+md" in summ0 and "moe=-" in summ0, summ0
        assert "--moe-cache-mib" not in argv0
        row, summ, argv = on[cid]
        assert "spec=none" in summ and "moe=auto" in summ, summ
        assert row.get("spec_mtp_dropped_for_cache") is True
        assert "--model-draft" not in argv and H.flag(argv, "--spec-type") in (None, "none")
        assert H.flag(argv, "--moe-cache-mib") == "auto"
        # The default ubatch: the trade keeps at least the MTP plan's context.
        assert H.flag(argv, "--ubatch-size", "-ub") == H.flag(argv0, "--ubatch-size", "-ub"), summ
        assert int(H.flag(argv, "-c")) >= int(H.flag(argv0, "-c")), (summ, summ0)

    # Out of scope: 12 / 24 GB, a 32 GB host (#24633 pin guard), Linux (its own rule), gemma-4 (its own switch).
    for cid in (WIN_12, WIN_24, WIN_16_R32, LINUX_16, GEMMA_WIN_10):
        assert on[cid][2] == off[cid][2], (cid, on[cid][1], off[cid][1])
        assert on[cid][0]["env_added"] == off[cid][0]["env_added"], cid

    # The Windows rule's kill switch turns the default off too.
    killed = _run(tmp_path, [WIN_16_R64], {"UNSLOTH_SPILL_MTP_CACHE_CROSS_OS": "0"})
    assert killed[WIN_16_R64][2] == off[WIN_16_R64][2], killed[WIN_16_R64][1]

    # UNSLOTH_SPILL_MTP_CACHE_WIN_UBATCH=1 runs the Auto ubatch raise after the drop (prefill over context).
    raised = _run(tmp_path, [WIN_16_R64], {"UNSLOTH_SPILL_MTP_CACHE_WIN_UBATCH": "1"})
    r_argv = raised[WIN_16_R64][2]
    assert "spec=none" in raised[WIN_16_R64][1], raised[WIN_16_R64][1]
    assert int(H.flag(r_argv, "--ubatch-size", "-ub") or 512) > 512, raised[WIN_16_R64][1]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_windows_nemochonk_trade_survives_textonly_retry(tmp_path):
    res = _run(tmp_path, [WIN_16_R64, WIN_16_R128], {}, retry = True)
    for cid, (row, summ, argv) in res.items():
        retry = row.get("retry_argv")
        assert retry and row.get("retry_via_start"), (cid, "the text-only retry never ran: vacuous")
        assert "--mmproj" not in retry
        assert "--model-draft" not in retry and H.flag(retry, "--spec-type") in (None, "none")
        assert H.flag(retry, "--moe-cache-mib") == "auto"
        assert H.flag(retry, "-c") == H.flag(row["argv"], "-c")
        assert H.flag(retry, "--ubatch-size", "-ub") == H.flag(row["argv"], "--ubatch-size", "-ub")
