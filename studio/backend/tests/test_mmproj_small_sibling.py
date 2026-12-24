# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_MMPROJ_SMALL_SIBLING: a projector that does not fit on the GPU beside the model tries a
smaller quant of itself from the same folder (Q4_K_M, then Q8_0) before the CPU projector."""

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

pytestmark = pytest.mark.xdist_group("mmproj_small_sibling")

SWITCH = "UNSLOTH_MMPROJ_SMALL_SIBLING"
BF16 = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
Q8 = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
Q4 = "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.delenv(lc._MMPROJ_DRAFTER_FLOOR_ENV, raising = False)


@pytest.mark.parametrize(
    "raw, want",
    [
        (None, True),
        ("", True),
        ("1", True),
        ("on", True),
        ("0", False),
        ("off", False),
        (" False ", False),
    ],
)
def test_switch(raw, want):
    assert lc._mmproj_small_sibling_enabled({} if raw is None else {SWITCH: raw}) is want


def test_ladder_order_and_pairing():
    names = [
        Q8,
        Q4,
        BF16,
        "mmproj-Other-Q4_K_M.gguf",
        "sub/" + Q4,
        "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    ]
    assert lc._pick_mmproj_small_siblings(names, BF16) == [Q4, Q8]
    assert lc._pick_mmproj_small_siblings(names, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf") == [Q4, Q8]
    # A Q8_0 projector only steps down to Q4_K_M; a Q4_K_M one has nothing smaller.
    assert lc._pick_mmproj_small_siblings(names, Q8) == [Q4]
    assert lc._pick_mmproj_small_siblings(names, Q4) == []
    assert lc._pick_mmproj_small_siblings([BF16, Q8], BF16) == [Q8]
    assert lc._pick_mmproj_small_siblings(names, None) == []
    # Other models' projector naming (mmproj-F16 / mmproj-BF16 beside mmproj-Q8_0).
    assert lc._pick_mmproj_small_siblings(
        ["mmproj-Q8_0.gguf", "mmproj-BF16.gguf"], "mmproj-BF16.gguf"
    ) == ["mmproj-Q8_0.gguf"]


def test_siblings_on_disk(tmp_path):
    (tmp_path / BF16).write_bytes(b"x" * 16)
    assert lc._mmproj_small_siblings(str(tmp_path / BF16)) == []
    (tmp_path / Q4).write_bytes(b"")  # an interrupted empty copy
    (tmp_path / Q8).write_bytes(b"y" * 8)
    assert lc._mmproj_small_siblings(str(tmp_path / BF16)) == [str(tmp_path / Q8)]
    (tmp_path / Q4).write_bytes(b"z" * 4)
    assert lc._mmproj_small_siblings(str(tmp_path / BF16)) == [
        str(tmp_path / Q4),
        str(tmp_path / Q8),
    ]
    # A sibling fetched into another folder counts too.
    other = tmp_path / "fetched"
    other.mkdir()
    (other / Q4).write_bytes(b"z" * 4)
    (tmp_path / Q4).unlink()
    assert lc._mmproj_small_siblings(str(tmp_path / BF16), (str(other / Q4), None)) == [
        str(other / Q4),
        str(tmp_path / Q8),
    ]


def _cells(group, vram, profiles):
    return [
        dict(
            id = f"{group}|muse_glimmer_q4kxl|v{vram}|g4|r64|{p}",
            group = group,
            model = "muse_glimmer_q4kxl",
            vram_gb = vram,
            gen = 4,
            ram_gb = 64,
            profile = p,
        )
        for p in profiles
    ]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    """Child harness processes per group, the same way the golden matrix runs them."""
    H.needs_fork()
    root = tmp_path_factory.mktemp("mmsib")
    models_dir = root / "models"
    H.materialize(str(models_dir))
    profiles = ["auto", "mmsib_off", "mmsib_noq4", "mmfloor_noq8", "mmfloor_user", "mmfloor_off"]
    out = {}
    for group in ("cuda-win", "cuda-linux"):
        cdir = root / group
        cdir.mkdir()
        cells = (
            _cells(group, 24, profiles)
            + _cells(group, 16, ["auto", "mmsib_off"])
            + _cells(group, 32, ["auto", "mmsib_off"])
        )
        (cdir / "cells.json").write_text(json.dumps(cells), encoding = "utf-8")
        env = dict(os.environ)
        env.pop(SWITCH, None)
        # Chain off: its 64 verify rows would move cuda-linux 24 GB onto the cuda-win path, which the golden table covers.
        env["LAUNCH_PLAN_ENV"] = json.dumps({"UNSLOTH_DFLASH_NGRAM_CHAIN": "0"})
        res = subprocess.run(
            [
                sys.executable,
                str(_TESTS_DIR / "_launch_plan_harness.py"),
                "--group",
                group,
                "--cells",
                str(cdir / "cells.json"),
                "--models",
                str(models_dir),
                "--workdir",
                str(cdir),
                "-j",
                "4",
            ],
            capture_output = True,
            text = True,
            env = env,
            timeout = 900,
        )
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        for cid, row in json.loads((cdir / "results.json").read_text(encoding = "utf-8")).items():
            # The harness's own normalisation (no port, alias, ...), paths to basenames: the
            # hidden-sidecar cells run from their own folder.
            argv = tuple(
                os.path.basename(t) if os.sep in t else t
                for t in H.normalize(row.get("argv") or [], None)
            )
            out[cid] = (argv, H.summary(row, str(models_dir)))
    return out


def _plan(plans, group, vram, profile):
    return plans[f"{group}|muse_glimmer_q4kxl|v{vram}|g4|r64|{profile}"]


def _ctx(argv):
    return int(H.flag(argv, "-c", "--ctx-size"))


def test_windows_24gb_uses_q4_k_m_projector_on_gpu(plans):
    # Stock: the BF16 projector does not fit beside the model at the 8K floor and runs on the CPU.
    off_argv, off_summ = _plan(plans, "cuda-win", 24, "mmsib_off")
    assert "--no-mmproj-offload" in off_argv
    assert f"mmproj={BF16}" in off_summ
    argv, summ = _plan(plans, "cuda-win", 24, "auto")
    assert "--no-mmproj-offload" not in argv, argv
    assert f"mmproj={Q4}" in summ, summ
    assert "spec=dflash:7+md" in summ
    # Priced at the Q4_K_M size: more context than the Q8_0 plan, less than the CPU projector's.
    q8_argv, q8_summ = _plan(plans, "cuda-win", 24, "mmsib_noq4")
    assert f"mmproj={Q8}" in q8_summ and "--no-mmproj-offload" not in q8_argv
    assert _ctx(q8_argv) < _ctx(argv) < _ctx(off_argv)


def test_linux_24gb_drafter_floor_prefers_q4_k_m(plans):
    argv, summ = _plan(plans, "cuda-linux", 24, "auto")
    assert f"mmproj={Q4}" in summ and "--no-mmproj-offload" not in argv
    off_argv, off_summ = _plan(plans, "cuda-linux", 24, "mmsib_off")
    assert f"mmproj={Q8}" in off_summ and "--no-mmproj-offload" not in off_argv
    assert _ctx(argv) > _ctx(off_argv)
    assert _plan(plans, "cuda-linux", 24, "mmsib_noq4") == (off_argv, off_summ)


@pytest.mark.parametrize("group", ["cuda-win", "cuda-linux"])
def test_user_mmproj_and_no_sibling_keep_cpu_projector(plans, group):
    for profile in ("mmfloor_user", "mmfloor_noq8"):
        argv, summ = _plan(plans, group, 24, profile)
        assert f"mmproj={BF16}" in summ, (profile, summ)
        assert "--no-mmproj-offload" in argv, (profile, argv)


@pytest.mark.parametrize("group", ["cuda-win", "cuda-linux"])
@pytest.mark.parametrize("vram", [16, 32])
def test_cards_where_nothing_changes(plans, group, vram):
    # 16 GB: no projector fits beside the model; 32 GB: the BF16 one fits.
    assert _plan(plans, group, vram, "auto") == _plan(plans, group, vram, "mmsib_off")


def test_vram_tight_prefetch_check(tmp_path, monkeypatch):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0")
    proj = tmp_path / BF16
    proj.write_bytes(b"\0")
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    sizes = {str(model): 15 << 30}
    monkeypatch.setattr(b, "_get_gguf_size_bytes", lambda p: sizes.get(str(p), 0), raising = False)
    monkeypatch.setattr(b, "_gguf_tensor_scan", lambda p: [], raising = False)
    monkeypatch.setattr(b, "_host_forced_table_archs", lambda binary = None: (), raising = False)
    monkeypatch.setattr(lc, "_host_pinned_input_bytes", lambda *a, **k: 0)
    real_stat = Path.stat

    def fake_stat(self, *a, **k):
        st = real_stat(self, *a, **k)
        if self == proj:
            return os.stat_result((st.st_mode, 0, 0, 1, 0, 0, 3600 << 20, 0, 0, 0))
        return st

    monkeypatch.setattr(Path, "stat", fake_stat)
    for free_mib, want in ((23000, True), (40000, False), (0, False)):
        monkeypatch.setattr(
            b,
            "_get_gpu_free_memory",
            lambda binary = None, for_llama_server = True, _f = free_mib: [(0, _f)],
            raising = False,
        )
        assert b._mmproj_vram_tight(str(model), mmproj_path = str(proj)) is want, free_mib
