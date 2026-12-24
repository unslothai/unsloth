# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto downloads the DFlash sidecar (1.9 GB) only where the plan of that launch keeps it, and never misses one it keeps."""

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

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("dflash_fetched_only_if_used"),
]

Q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
# name: (group, VRAM GB, base profile, free MiB, launch settings, fetched)
CASES = {
    # A shared NVIDIA pool: the context grows into what the drafter would need.
    "spark_win_34": ("cuda-win", 48, "spark_win_48g", 34000, {}, False),
    "spark_win_35": ("cuda-win", 48, "spark_win_48g", 35500, {}, False),
    "spark_win_37": ("cuda-win", 48, "spark_win_48g", 36800, {}, True),
    "spark_win_one_slot": ("cuda-win", 48, "spark_win_48g", 36400, {"n_parallel": 1}, True),
    "spark_linux_33": ("cuda-linux", 48, "spark_linux_48g", 33000, {}, False),
    "spark_linux_39": ("cuda-linux", 48, "spark_linux_48g", 39000, {}, False),
    "spark_linux_42": ("cuda-linux", 48, "spark_linux_48g", 42000, {}, True),
    # A context the user set leaves room, or does not.
    "spark_linux_ctx128k": ("cuda-linux", 48, "spark_linux_48g", 34000, {"ctx": 131072}, True),
    "spark_linux_ctx1m": ("cuda-linux", 48, "spark_linux_48g", 40000, {"ctx": 1048576}, False),
    # On this pool the plan keeps the drafter by moving to a smaller projector.
    "spark_linux_ctx1m_small_mmproj": (
        "cuda-linux",
        48,
        "spark_linux_48g",
        39000,
        {"ctx": 1048576},
        True,
    ),
    "spark_linux_mmproj_cpu": (
        "cuda-linux",
        48,
        "spark_linux_48g",
        39000,
        {"extra_args": ["--no-mmproj-offload"]},
        True,
    ),
    "spark_linux_ctk_q8": ("cuda-linux", 48, "spark_linux_48g", 39000, {"extra_args": Q8}, True),
    "card_32_1m_ctk_q8": ("cuda-linux", 32, None, 30600, {"ctx": 1048576, "extra_args": Q8}, True),
    # Layers the user placed: the plan does not drop the drafter for context.
    "card_32_1m_ngl": (
        "cuda-linux",
        32,
        None,
        30600,
        {"ctx": 1048576, "extra_args": ["--gpu-layers", "20"]},
        True,
    ),
    "card_32_1m_fit_off": (
        "cuda-linux",
        32,
        None,
        30600,
        {"ctx": 1048576, "extra_args": ["--fit", "off"]},
        True,
    ),
    "strix_vulkan_26": ("vulkan-linux", 100, "gfx1151_vk", 25000, {}, False),
    "strix_vulkan_30": ("vulkan-linux", 100, "gfx1151_vk", 30000, {}, True),
}
# On a card of its own the plan first tries the target with every slot: where that overflows, --fit keeps the drafter.
_LONG = {"ctx": 458752, "disable_vision": True}
for _group in ("cuda-linux", "rocm-linux", "vulkan-linux"):
    CASES[f"{_group}_24_448k"] = (_group, 24, None, 22000, _LONG, True)
CASES |= {
    "card_24_448k_own_slots": (
        "cuda-linux",
        24,
        None,
        22000,
        {**_LONG, "extra_args": ["--parallel", "4"]},
        True,
    ),
    "card_24_512k": ("cuda-linux", 24, None, 22900, {**_LONG, "ctx": 524288}, True),
    # Eight slots the user set are never given up for the drafter, four nobody set are.
    "card_24_384k_8_slots": (
        "cuda-linux",
        24,
        None,
        23600,
        {"ctx": 393216, "n_parallel": 8},
        False,
    ),
    "card_24_384k": ("cuda-linux", 24, None, 23600, {"ctx": 393216}, True),
}
for _group in ("cuda-linux", "cuda-win", "rocm-linux", "rocm-win", "vulkan-linux", "vulkan-win"):
    CASES[f"{_group}_24"] = (_group, 24, None, 23800, {}, True)
    CASES[f"{_group}_32"] = (_group, 32, None, 27500, {"ctx": 524288}, True)
    CASES[f"{_group}_32_1m"] = (_group, 32, None, 30600, {"ctx": 1048576}, False)


ASKED = dict(
    kind = "unified",
    binary = None,
    device_free_mib = (0, 34000),
    weights = 14238 << 20,
    mmproj_bytes = 0,
    extra_args = None,
    n_ctx = 0,
    n_parallel = 4,
    slots_from_default = True,
    cache_type_kv = None,
    ctx_checkpoints = None,
    n_batch = None,
    n_ubatch = None,
)


def _profile(base, free, settings):
    prof = {**(H.PROFILES[base] if base else {}), "free_mib": free, **settings}
    if prof.get("integrated") or prof.get("igpu"):
        prof["avail_mib"] = free
    if prof.get("igpu"):
        prof["total_mib"] = prof["ram_mib"] = 48000
    if prof.get("integrated") and base.startswith("spark_win"):
        prof["commit_mib"] = (free + 1500, prof["total_mib"] + 4096)
    return prof


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    profiles = {n: _profile(base, free, s) for n, (_g, _v, base, free, s, _f) in CASES.items()}
    profiles |= {f"{n}_unasked": {**p, "dflash_unasked": True} for n, p in profiles.items()}
    cells = {n: f"{c[0]}|muse_glimmer_q4kxl|v{c[1]}|g4|r64|{n}" for n, c in CASES.items()}
    off = {"UNSLOTH_AUTO_DFLASH_ONLY_DRAFTER": "0"}
    runs = [
        (list(cells.values()), {}),
        (list(cells.values()), off),
        ([f"{c}_unasked" for c in cells.values()], {}),
    ]
    new, without, unasked = H.plan_variants(tmp_path_factory.mktemp("fetch"), runs, profiles)
    return {n: (new[c], without[c], unasked[f"{c}_unasked"]) for n, c in cells.items()}


@pytest.mark.parametrize("name", CASES)
def test_the_sidecar_is_fetched_only_where_the_plan_keeps_it(plans, name):
    (row, summary, argv), (_row, without, _argv), (_r, kept, kept_argv) = plans[name]
    assert row["dflash_fetched"] is CASES[name][-1], summary
    assert ("--model-draft" in argv) is row["dflash_fetched"], summary
    # The plan that was handed the drafter agrees.
    assert ("--model-draft" in kept_argv) is row["dflash_fetched"], kept
    if not row["dflash_fetched"]:
        assert summary == without


def test_a_header_that_says_nothing_still_fetches(monkeypatch, tmp_path):
    monkeypatch.setattr(lc.LlamaCppBackend, "_read_gguf_metadata", lambda self, path: None)
    assert lc.LlamaCppBackend()._dflash_fits_beside_ctx(str(tmp_path / "model.gguf"), **ASKED)
