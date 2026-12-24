# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The prompt cache beside pinned experts counts every routed expert in RAM and llama-server's measured RAM
(UNSLOTH_MOE_PINNED_CACHE_RAM=0 sizes it without them)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("pinned_moe_prompt_cache_ram")

SWITCH = "UNSLOTH_MOE_PINNED_CACHE_RAM"
GEMMA = "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail26"
SMALLER = [GEMMA, "cuda-win|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail26"]
SAME = [
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail18",  # memory-mapped experts
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|auto",  # RAM for the default
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|named26",
    "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|avail26",
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cells = [*SMALLER, *SAME]
    profiles = {f"avail{gb}": {"avail_mib": gb * 1024} for gb in (18, 26)}
    profiles["named26"] = {"avail_mib": 26 * 1024, "extra_args": ["--cache-ram", "5000"]}
    return H.plan_variants(
        tmp_path_factory.mktemp("ram"), [(cells, {SWITCH: "0"}), (cells, {})], profiles
    )


def _without_cache_ram(argv):
    at = argv.index("--cache-ram")
    return [*argv[:at], *argv[at + 2 :]]


@pytest.mark.parametrize("cell", SMALLER)
def test_only_the_prompt_cache_shrinks(plans, cell):
    old, new = (p[cell][2] for p in plans)
    assert H.flag(new, "--load-mode") == "none" and H.flag(new, "--moe-cache-mib") == "auto"
    before, after = (int(H.flag(argv, "--cache-ram")) for argv in (old, new))
    # The server's own RAM beyond the 1 GB the fit counts, for sure.
    assert (
        1024 <= after <= before - (lc._MOE_PINNED_SERVER_MIB["gemma4"] - lc._LLAMA_SERVER_HOST_MIB)
    )
    assert _without_cache_ram(new) == _without_cache_ram(old)


@pytest.mark.parametrize("cell", SAME)
def test_other_launches_keep_their_prompt_cache(plans, cell):
    old, new = (p[cell][2] for p in plans)
    assert new == old


def _backend(
    avail_mib,
    arch = "gemma4",
    other_mib = 0,
):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = arch
    backend._available_system_memory_mib = lambda: avail_mib
    backend._other_sized_cache_mib = lambda: other_mib

    def fit(*, model_size, host_only_bytes, avail_mib, announce):
        need = model_size + host_only_bytes
        return backend._FIT_LOAD_MODE if need <= avail_mib * 1024**2 else None

    backend._fit_derived_load_mode = fit
    return backend


@pytest.mark.parametrize(
    "avail, planned, want",
    [
        (20000, None, None),  # room for the default
        (12304, None, 4000),
        (12304, 3000, 3000),
        (8000, None, 1024),  # never below what still holds a chat
        (8000, 700, 700),
        (8000, 0, 0),
    ],
)
def test_the_cap(avail, planned, want):
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    assert _backend(avail)._pinned_moe_cache_ram_mib(kwargs, planned, 2000 * 1024**2) == want


def test_a_model_without_a_measurement_counts_the_servers_1_gb():
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    capped = _backend(12304, "qwen4exp")._pinned_moe_cache_ram_mib(kwargs, None, 2000 * 1024**2)
    assert capped == 12304 - 6000 - lc._LLAMA_SERVER_HOST_MIB


def test_ram_promised_to_another_loaded_model_is_not_used():
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    capped = _backend(12304, other_mib = 1500)._pinned_moe_cache_ram_mib(kwargs, None, 2000 * 1024**2)
    assert capped == 4000 - 1500
