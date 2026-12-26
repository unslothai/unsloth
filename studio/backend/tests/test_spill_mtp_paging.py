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
from core.inference import llama_cpp as lc  # noqa: E402

SWITCH = "UNSLOTH_SPILL_MTP_PAGING_OFF"
Q4 = "qwen4_35b_a3b_q4kxl"
IQ3 = "qwen4_35b_a3b_iq3xxs"


def _cell(group: str, model: str, vram: int, avail: int) -> dict:
    return dict(
        id = f"{group}|{model}|v{vram:02d}|g4|r{avail + 5}|avail{avail}",
        group = group,
        model = model,
        vram_gb = vram,
        gen = 4,
        ram_gb = avail + 5,
        profile = "auto",
        avail_gb = avail,
    )


def _run(tmp_path: Path, cells, extra_env) -> dict:
    H.needs_fork()
    models_dir = tmp_path / "models"
    if not models_dir.exists():
        H.materialize(str(models_dir))
    by_group: dict = {}
    for c in cells:
        by_group.setdefault(c["group"], []).append(c)
    out = {}
    for group, cs in by_group.items():
        cdir = tmp_path / f"run_{group}_{len(list(tmp_path.iterdir()))}"
        cdir.mkdir(parents = True)
        spec = cdir / "cells.json"
        spec.write_text(json.dumps(cs), encoding = "utf-8")
        env = dict(os.environ)
        env["LAUNCH_PLAN_ENV"] = json.dumps(extra_env)
        env.pop("LAUNCH_PLAN_TEXTONLY_RETRY", None)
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
            out[cid] = (
                row,
                H.summary(row, str(models_dir)),
                H.normalize(row["argv"], str(models_dir)),
            )
    return out


def _env(row: dict) -> dict:
    # Library search paths name each run's own directory.
    return {k: v for k, v in (row.get("env_added") or {}).items() if not k.endswith("_PATH")}


# Cells where the cache guard refuses the expert cache for paging and main still emits MTP n2.
PAGING = [
    ("cuda-linux", Q4, 12, 16),
    ("cuda-linux", Q4, 16, 14),
    ("cuda-linux", IQ3, 10, 14),
    ("cuda-win", Q4, 12, 18),
]
CACHED = [
    ("cuda-linux", Q4, 12, 24),
    ("cuda-linux", Q4, 16, 26),
    ("cuda-linux", IQ3, 10, 20),
    # ROCm: cache refused by the pin share, but experts fit in RAM, so MTP stays.
    ("rocm-linux", Q4, 24, 30),
    ("rocm-linux", Q4, 24, 13),
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_paging_spill_stands_mtp_down_and_switch_restores(tmp_path):
    cells = [_cell(*c) for c in PAGING + CACHED]
    on = _run(tmp_path, cells, {})
    off = _run(tmp_path, cells, {SWITCH: "0"})
    keep = _run(tmp_path, cells[:1], {"UNSLOTH_SPEC_ON_DISK_SPILL": "1"})
    for c in cells[: len(PAGING)]:
        row, summ, argv = on[c["id"]]
        assert H.flag(argv, "--spec-type") == "none", summ
        assert row.get("spec_fallback_reason") == "mtp_partial_offload", summ
        assert H.flag(argv, "--moe-cache-mib") is None, summ
        orow, osumm, oargv = off[c["id"]]
        assert H.flag(oargv, "--spec-type") == "draft-mtp", osumm
        assert H.flag(oargv, "--spec-draft-n-max") == "2", osumm
        if c["group"] == "cuda-linux":
            # No draft context runs, so its 480 MiB regrowth margin is not kept free.
            assert H.flag(argv, "--fit-target") == "512", summ
            assert H.flag(oargv, "--fit-target") == "992", osumm
        for f in ("-c", "--cache-type-k", "--parallel"):
            assert H.flag(argv, f) == H.flag(oargv, f), (f, summ, osumm)
    kargv = keep[cells[0]["id"]][2]
    assert H.flag(kargv, "--spec-type") == "draft-mtp", keep[cells[0]["id"]][1]
    for c in cells[len(PAGING) :]:
        row, summ, argv = on[c["id"]]
        if c["group"] != "rocm-linux":
            assert H.flag(argv, "--moe-cache-mib") is not None, summ
        assert H.flag(argv, "--spec-type") == "draft-mtp", summ
        assert argv == off[c["id"]][2], (summ, off[c["id"]][1])
        assert _env(row) == _env(off[c["id"]][0]), summ


# Vulkan never gets the expert cache, so no refusal prices these: RX 6700 and RX 7700 XT.
VULKAN_PAGING = [("vulkan-linux", IQ3, 10, 11), ("vulkan-linux", Q4, 12, 16)]
VULKAN_FITS = [("vulkan-linux", IQ3, 10, 27)]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_vulkan_paging_spill_drops_mtp_only_when_the_switch_is_on(tmp_path):
    cells = [_cell(*c) for c in VULKAN_PAGING + VULKAN_FITS]
    default = _run(tmp_path, cells, {})
    off = _run(tmp_path, cells, {SWITCH: "0"})
    on = _run(tmp_path, cells, {SWITCH: "1"})
    for c in cells:
        _row, summ, argv = default[c["id"]]
        assert H.flag(argv, "--spec-type") == "draft-mtp", summ
        assert argv == off[c["id"]][2], (summ, off[c["id"]][1])
    for c in cells[: len(VULKAN_PAGING)]:
        row, summ, argv = on[c["id"]]
        assert H.flag(argv, "--spec-type") == "none", summ
        assert row.get("spec_fallback_reason") == "mtp_partial_offload", summ
        for f in ("-c", "--cache-type-k", "--parallel"):
            assert H.flag(argv, f) == H.flag(default[c["id"]][2], f), (f, summ)
    for c in cells[len(VULKAN_PAGING) :]:
        assert on[c["id"]][2] == default[c["id"]][2], on[c["id"]][1]


GIB = 1 << 30


@pytest.mark.parametrize("value", ["0", "off", "false", "no", " OFF "])
def test_kill_switch_values_keep_mtp(value):
    assert not lc._spill_mtp_paging_stands_down(16 * GIB, 14 * 1024, env = {SWITCH: value})


@pytest.mark.parametrize("value", ["", "1", "on", "auto"])
def test_other_values_stand_down(value):
    assert lc._spill_mtp_paging_stands_down(16 * GIB, 14 * 1024, env = {SWITCH: value})


def test_disk_spill_keep_switch_also_keeps_mtp():
    env = {"UNSLOTH_SPEC_ON_DISK_SPILL": "1"}
    assert not lc._spill_mtp_paging_stands_down(16 * GIB, 14 * 1024, env = env)


def test_headroom_edge():
    head = lc._HOST_RAM_HEADROOM_MIB
    assert not lc._spill_mtp_paging_stands_down(14 * GIB, 14 * 1024 + head, env = {})
    assert lc._spill_mtp_paging_stands_down(14 * GIB + (1 << 20), 14 * 1024 + head, env = {})


def test_fits_in_ram_keeps_mtp():
    assert not lc._spill_mtp_paging_stands_down(int(20.4 * GIB), 30 * 1024, env = {})


@pytest.mark.parametrize("need,avail", [(None, 14 * 1024), (16 * GIB, None), (0, 1024)])
def test_unpriced_keeps_mtp(need, avail):
    assert not lc._spill_mtp_paging_stands_down(need, avail, env = {})


@pytest.mark.parametrize("backend", ["rocm", "vulkan"])
def test_rocm_and_vulkan_keep_mtp_unless_forced(backend):
    assert not lc._spill_mtp_paging_stands_down(16 * GIB, 14 * 1024, env = {}, backend = backend)
    assert lc._spill_mtp_paging_stands_down(
        16 * GIB, 14 * 1024, env = {SWITCH: "1"}, backend = backend
    )
    assert not lc._spill_mtp_paging_stands_down(
        16 * GIB, 14 * 1024, env = {SWITCH: "0"}, backend = backend
    )


def test_cuda_still_stands_down():
    assert lc._spill_mtp_paging_stands_down(16 * GIB, 14 * 1024, env = {}, backend = "cuda")
    assert lc._spill_mtp_paging_stands_down(16 * GIB, 14 * 1024, env = {}, backend = None)
