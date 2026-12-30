# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#28207: "Keep model in GPU memory" locks the mapped experts in RAM, and llama.cpp then read them from disk."""

from __future__ import annotations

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

DIO = "LLAMA_MOE_CACHE_DIRECT_IO"
SWITCH = "UNSLOTH_MOE_CACHE_LOCKED_RAM"
_CARD = {"total_mib": 8192, "free_mib": 6811, "ram_mib": 31831}
PROFILES = {
    "locked": {**_CARD, "avail_mib": 24000, "keep_resident": True},
    "locked_short": {**_CARD, "avail_mib": 13000, "keep_resident": True},
    "unlocked": {**_CARD, "avail_mib": 24000},
}
_TYPED = {**_CARD, "keep_resident": True, "extra_args": ["--moe-cache-mib", "3000"]}
TYPED = {
    "typed": {**_TYPED, "avail_mib": 24000},
    "typed_short": {**_TYPED, "avail_mib": 13000},
}
CELLS = [
    f"{group}|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}"
    for group in ("cuda-linux", "cuda-win")
    for name in PROFILES
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_locked_experts_are_read_from_ram(tmp_path):
    on, off, user = H.plan_variants(
        tmp_path, [(CELLS, {}), (CELLS, {SWITCH: "0"}), (CELLS, {DIO: "1"})], profiles = PROFILES
    )
    for cell in CELLS:
        row, summ, argv = on[cell]
        name = cell.rsplit("|", 1)[1]
        assert (H.flag(argv, "--load-mode") == "mmap+mlock") == name.startswith("locked"), summ
        if name != "locked_short":
            assert H.flag(argv, "--moe-cache-mib") == "auto", summ
        assert row["env_added"].get(DIO) == ("0" if name == "locked" else None), (cell, summ)
        assert DIO not in off[cell][0]["env_added"], cell
        assert user[cell][0]["env_added"].get(DIO) != "0", cell
        assert argv == off[cell][2]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_typed_cache_size_counts_too(tmp_path):
    cells = {name: f"cuda-win|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}" for name in TYPED}
    [plans] = H.plan_variants(tmp_path, [(list(cells.values()), {})], profiles = TYPED)
    for name, cell in cells.items():
        row, summ, argv = plans[cell]
        assert H.flag(argv, "--moe-cache-mib") == "3000", summ
        assert H.flag(argv, "--load-mode") == "mmap+mlock", summ
        assert row["env_added"].get(DIO) == ("0" if name == "typed" else None), summ


@pytest.mark.parametrize(
    "avail_mib,lazy_gib,expected",
    [(20992, 0, True), (20991, 0, False), (10752, 10, True), (10751, 10, False), (None, 0, False)],
)
def test_the_weights_that_are_locked_have_to_fit(monkeypatch, avail_mib, lazy_gib, expected):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    monkeypatch.setattr(backend, "_host_ram_budget_mib", lambda: avail_mib)
    monkeypatch.setattr(backend, "_get_gguf_size_bytes", lambda _path: 20 << 30)
    assert backend._mlock_fits_ram("m.gguf", lazy_gib << 30) is expected
    monkeypatch.setattr(backend, "_get_gguf_size_bytes", lambda _path: 0)
    assert backend._mlock_fits_ram("m.gguf", 0) is False


ARGV = ["llama-server", "-m", "m.gguf", "--load-mode", "mmap+mlock", "--moe-cache-mib", "auto"]


@pytest.mark.parametrize(
    "argv,env,expected",
    [
        (ARGV, {}, True),
        ([*ARGV[:3], "--mlock", *ARGV[5:]], {}, True),
        (ARGV[:5], {}, False),
        ([*ARGV[:-1], "0"], {}, False),
        ([*ARGV[:3], *ARGV[5:]], {}, False),
        ([*ARGV[:4], "mmap", *ARGV[5:]], {}, False),
        ([*ARGV[:4], "none", *ARGV[5:]], {}, False),
        ([*ARGV, "--load-mode", "mmap"], {}, False),
        (ARGV, {DIO: "1"}, False),
        (ARGV, {DIO: "0"}, False),
        (ARGV, {DIO: ""}, True),
        (ARGV, {SWITCH: "off"}, False),
        (ARGV, {lc._MOE_CACHE_DIRECT_IO_GUARD_ENV: "off"}, False),
    ],
)
def test_only_a_locked_mapped_cache_launch(argv, env, expected):
    assert lc._moe_cache_reads_locked_experts(argv, env) is expected
