# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

pytestmark = pytest.mark.xdist_group("windows_commit_plan")

MIB = 1024 * 1024
OFF = {"UNSLOTH_WINDOWS_COMMIT_PLAN": "0", "UNSLOTH_MOE_PIN_SIZED_CACHE": "0"}
NEW_LIB = {"lib_names": ("GGML_SCHED_FIT_CONTEXT",)}
GEMMA = "cuda-win|gemma4_26b_a4b_q4kxl|v12|g4|r32"
QWEN4 = "cuda-win|qwen4_35b_a3b_q4kxl|v16|g4|r32"
DENSE = "cuda-win|qwen38_27b_q4kxl|v32|g4|r32"
COMMIT_GB = {"small": 18, "fixed": 33, "large": 90}
SIZES = ("--cache-ram", "--fit-target")
KEPT = ("-c", "--parallel", "--spec-type", "--cache-type-k", "--ctx-checkpoints", "--moe-cache-mib")


def _backend(
    monkeypatch,
    *,
    commit_mib,
    growth_mib = 0,
):
    monkeypatch.delenv(lc._WINDOWS_COMMIT_PLAN_ENV, raising = False)
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: commit_mib)
    monkeypatch.setattr(
        lc, "_windows_pagefile_state", lambda: lc._WindowsPagefile("system", growth_mib)
    )
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._n_experts = 64
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr("utils.hardware.is_apple_silicon", lambda: False)
    monkeypatch.setattr(LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a: True))
    backend._sched_commit_fits = True
    monkeypatch.setattr(LlamaCppBackend, "_other_sized_cache_mib", lambda self: 0)
    monkeypatch.setattr(LlamaCppBackend, "_unified_pool_gpu_ids", lambda self, rows, **k: set())
    monkeypatch.setattr(LlamaCppBackend, "_host_memory_capacity_mib", lambda self: 65536)
    monkeypatch.setattr(LlamaCppBackend, "_available_system_memory_mib", lambda *a: 60000)
    return backend


def _fit(
    model_mib,
    host_mib = 0,
    **more,
):
    return {
        "model_size": model_mib * MIB,
        "kv_cache_bytes": 1000 * MIB,
        "host_only_bytes": host_mib * MIB,
        "gpus": [(0, 12_000)],
        **more,
    }


def test_the_price_counts_the_card_and_every_expert_in_ram(monkeypatch):
    backend = _backend(monkeypatch, commit_mib = 40_000)
    spare = backend._windows_commit_spare_mib
    assert spare(_fit(11_000, 14_000)) == 11_056
    assert spare(_fit(11_000, 14_000), expert_extra_bytes = 6000 * MIB) == 5_056
    assert spare(_fit(25_000, 1_500), mapped = True, file_backed_bytes = 1000 * MIB) == 24_556


def test_a_kv_cache_in_ram_counts_beside_a_mapped_load(monkeypatch):
    backend = _backend(monkeypatch, commit_mib = 40_000)
    spare = backend._windows_commit_spare_mib
    on_card = spare(_fit(25_000), mapped = True)
    backend._n_experts = 0
    dense = spare(_fit(25_000), mapped = True)
    backend._n_experts = 64
    assert dense == on_card - 539
    assert spare(_fit(25_000, extra_args = ["--no-kv-offload"]), mapped = True) == on_card - 1_000
    in_env = _fit(25_000, env = {"LLAMA_ARG_KV_OFFLOAD": "0"})
    assert spare(in_env, mapped = True) == on_card - 1_000


def test_the_scheduler_memory_of_todays_llama_cpp_counts(monkeypatch):
    backend = _backend(monkeypatch, commit_mib = 40_000)
    backend._sched_commit_fits = False
    spare = backend._windows_commit_spare_mib
    assert spare(_fit(11_000, 14_000)) == 11_056 - 768
    assert spare(_fit(11_000, 14_000), moe_cache = True) == 11_056 - 3_840


def test_page_file_growth_is_room(monkeypatch):
    fit = _fit(11_000, 14_000)
    assert not _backend(monkeypatch, commit_mib = 28_500)._pinned_load_mode_keeps(
        {**fit, "_commit_extra_bytes": 0}, 1024 * MIB
    )
    assert _backend(monkeypatch, commit_mib = 28_500, growth_mib = 8_000)._pinned_load_mode_keeps(
        {**fit, "_commit_extra_bytes": 0}, 1024 * MIB
    )


def test_all_of_the_page_file_growth_counts(monkeypatch):
    """Windows Server 2022 and 2025 enlarge the page file within the call that needs it, up to its maximum."""
    spare = _backend(monkeypatch, commit_mib = 40_000, growth_mib = 8_000)._windows_commit_spare_mib
    assert spare(_fit(11_000, 14_000)) == 11_056 + 8_000


def test_a_load_the_card_holds_whole_is_not_checked(monkeypatch):
    backend = _backend(monkeypatch, commit_mib = 8_000)
    assert backend._pinned_load_mode_keeps(_fit(10_000), 1024 * MIB)


@pytest.mark.parametrize(
    "case",
    [
        "unread",
        "no page file read",
        "one page file unread",
        "off",
        "shared",
        "not NVIDIA",
        "not Windows",
    ],
)
def test_no_limit_is_applied_without_a_reading(monkeypatch, case):
    backend = _backend(monkeypatch, commit_mib = None if case == "unread" else 1000)
    if case == "no page file read":
        monkeypatch.setattr(lc, "_windows_pagefile_state", lambda: None)
    if case == "one page file unread":
        monkeypatch.setattr(
            lc, "_windows_pagefile_state", lambda: lc._WindowsPagefile("system", 0, True)
        )
    if case == "off":
        monkeypatch.setenv(lc._WINDOWS_COMMIT_PLAN_ENV, "0")
    if case == "not NVIDIA":
        monkeypatch.setattr(
            LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a: False)
        )
    if case == "not Windows":
        monkeypatch.setattr(lc.sys, "platform", "linux")
    if case == "shared":
        monkeypatch.setattr(LlamaCppBackend, "_unified_pool_gpu_ids", lambda self, rows, **k: {0})
    assert backend._windows_commit_spare_mib(_fit(11_000, 14_000)) is None


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    profiles = {
        name: {**NEW_LIB, "commit_mib": (gb * 1024, 131072), "pagefile_growth": 0}
        for name, gb in COMMIT_GB.items()
    }
    cells = [f"{cell}|{name}" for cell in (GEMMA, QWEN4, DENSE) for name in COMMIT_GB]
    off, on = H.plan_variants(
        tmp_path_factory.mktemp("commit"), [(cells, OFF), (cells, {})], profiles
    )
    return off, on


def _flags(row, *names):
    return [H.flag(row[2], name) for name in names]


def _cache_ram(row):
    return int(H.flag(row[2], "--cache-ram") or 8192)


def test_no_plan_loses_context_slots_drafter_or_expert_cache(plans):
    off, on = plans
    for cell in off:
        assert _flags(on[cell], *KEPT) == _flags(off[cell], *KEPT), cell


def test_the_prompt_cache_gives_way_before_the_pinned_load(plans):
    off, on = plans
    cell = f"{GEMMA}|fixed"
    assert _flags(off[cell], "--load-mode") == _flags(on[cell], "--load-mode") == ["none"]
    assert 0 < _cache_ram(on[cell]) < _cache_ram(off[cell])
    cell = f"{GEMMA}|small"
    assert _flags(off[cell], "--load-mode") == ["none"]
    assert _flags(on[cell], "--load-mode") == [None]


def test_a_mapped_load_gets_the_prompt_cache_that_commit_holds(plans):
    off, on = plans
    cell = f"{QWEN4}|small"
    assert _flags(off[cell], "--load-mode") == _flags(on[cell], "--load-mode") == [None]
    assert _cache_ram(on[cell]) < _cache_ram(off[cell])


def test_enough_commit_changes_nothing(plans):
    off, on = plans
    for cell in (f"{GEMMA}|large", f"{QWEN4}|large", f"{DENSE}|fixed", f"{DENSE}|large"):
        assert on[cell][2] == off[cell][2], cell


def test_a_dense_model_beside_little_commit_only_loses_prompt_cache(plans):
    off, on = plans
    cell = f"{DENSE}|small"
    argv = {"on": list(on[cell][2]), "off": list(off[cell][2])}
    values = {side: [a.pop(a.index(f) + 1) for f in SIZES] for side, a in argv.items()}
    assert argv["on"] == argv["off"]
    assert int(values["on"][0]) < int(values["off"][0])
    assert 0 <= int(values["on"][1]) - int(values["off"][1]) <= 1024


def test_the_prompt_cache_gives_way_before_the_page_lock(plans):
    off, on = plans
    cell = f"{QWEN4}|fixed"
    assert _flags(on[cell], "--load-mode") == [None]
    assert lc._MOE_PIN_SIZED_CACHE_MIN_MIB <= _cache_ram(on[cell]) < _cache_ram(off[cell])
    assert "GGML_CUDA_REGISTER_HOST" not in on[cell][0]["env_added"]
    assert on[f"{QWEN4}|small"][0]["env_added"]["GGML_CUDA_REGISTER_HOST"] == "0"


def test_a_load_that_works_today_keeps_its_page_lock(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cell = "cuda-win|qwen4_35b_a3b_q4kxl|v16|g4|r24|tight"
    profile = {
        "tight": {
            **NEW_LIB,
            "commit_mib": (25600, 24 * 1024 + 16 * 1024),
            "pagefile_growth": 0,
        }
    }
    off, on = H.plan_variants(tmp_path, [([cell], OFF), ([cell], {})], profile)
    assert _flags(off[cell], "--load-mode", "--cache-ram") == [None, "0"]
    assert on[cell][2] == off[cell][2]
    assert "GGML_CUDA_REGISTER_HOST" not in on[cell][0]["env_added"]


def test_a_capped_card_is_charged_what_the_server_uses(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_COMMIT_FIT_HEADROOM_MIB", {0: 14_746})
    fit = {"gpus": [(0, 17_203)], "fit_margin_mib": 17_800}
    assert LlamaCppBackend._fit_vram_bytes(fit) == (17_203 + 14_746 - 17_800) * MIB
    monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_COMMIT_FIT_HEADROOM_MIB", {})
    assert LlamaCppBackend._fit_vram_bytes(fit) == 0


def test_issue_28094_the_page_lock_fits_or_goes(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    base = {
        "total_mib": 8192,
        "free_mib": 7400,
        "ram_mib": 32 * 1024 - 500,
        "avail_mib": 27_000,
        "cpus": 16,
        "phys": 8,
        "cuda_card": ("NVIDIA GeForce RTX 3060 Ti", "8.6"),
        "pagefile_growth": 0,
    }
    rooms = {"none": None, "p2": 24_000, "p24": 46_000}
    profiles = {
        name: {**base, **({"commit_mib": (mib, mib + 12_000)} if mib else {})}
        for name, mib in rooms.items()
    }
    cells = {name: f"cuda-win|qwen4_35b_a3b_q4kxl|v08|g4|r32|{name}" for name in rooms}
    off, on = H.plan_variants(
        tmp_path, [(list(cells.values()), OFF), (list(cells.values()), {})], profiles
    )
    for name, cell in cells.items():
        assert _flags(on[cell], *KEPT) == _flags(off[cell], *KEPT), name
        assert _flags(on[cell], "--moe-cache-mib") == ["auto"]
        locked = "GGML_CUDA_REGISTER_HOST" not in on[cell][0]["env_added"]
        assert locked == (name != "p2"), name
        if locked:
            assert on[cell][2] == off[cell][2]


def test_the_expert_cache_counts_before_the_experts_are_copied_into_ram(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    base = {
        "total_mib": 16376,
        "free_mib": 15_200,
        "ram_mib": 32 * 1024 - 500,
        "avail_mib": 27_000,
        "cpus": 16,
        "phys": 8,
        "cuda_card": ("NVIDIA GeForce RTX 4060 Ti", "8.9"),
        "pagefile_growth": 0,
        "cache_ram": 0,
    }
    profiles = {
        name: {**base, "commit_mib": (mib, mib + 12_000)}
        for name, mib in {"short": 32_768, "wide": 46_000}.items()
    }
    cells = {name: f"cuda-win|qwen36_35b_a3b_q4kxl|v16|g4|r32|{name}" for name in profiles}
    off, on = H.plan_variants(
        tmp_path, [(list(cells.values()), OFF), (list(cells.values()), {})], profiles
    )
    assert _flags(on[cells["short"]], *KEPT) == _flags(off[cells["short"]], *KEPT)
    assert _flags(on[cells["short"]], "--moe-cache-mib", "--load-mode") == ["auto", None]
    assert on[cells["wide"]][2] == off[cells["wide"]][2]
    assert _flags(on[cells["wide"]], "--load-mode") == ["none"]


GEMMA16 = "cuda-win|gemma4_26b_a4b_q4kxl|v16|g4|r32"
QWEN16 = "cuda-win|qwen4_35b_a3b_iq3xxs|v16|g4|r32"
PC32 = {"avail_mib": 25 * 1024, "commit_mib": (26 * 1024, 36 * 1024)}


def _rest(plan):
    argv = list(plan[2])
    while "--cache-ram" in argv:
        at = argv.index("--cache-ram")
        del argv[at : at + 2]
    return argv


def test_a_page_file_with_room_to_grow_or_unread_changes_nothing(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    growth = {"fixed": 0, "managed": 32 * 1024, "unread": None}
    profiles = {
        name: {**PC32, **({} if mib is None else {"pagefile_growth": mib})}
        for name, mib in growth.items()
    }
    cells = [f"{cell}|{name}" for cell in (GEMMA16, QWEN16) for name in growth]
    off, on = H.plan_variants(tmp_path, [(cells, OFF), (cells, {})], profiles)
    for cell in cells:
        same = (_rest(on[cell]), on[cell][0]["env_added"]) == (
            _rest(off[cell]),
            off[cell][0]["env_added"],
        )
        assert same == (not cell.endswith("fixed")), cell
        if not cell.endswith("fixed"):
            assert _cache_ram(on[cell]) <= min(2048, _cache_ram(off[cell])), cell


def test_a_radeon_card_keeps_a_launch_that_fits(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    profiles = {"fixed": {**PC32, "commit_mib": (18 * 1024, 36 * 1024), "pagefile_growth": 0}}
    cells = [
        f"{group}|{model}|v16|g4|r32|fixed"
        for group in ("rocm-win", "vulkan-win")
        for model in ("gemma4_26b_a4b_q4kxl", "qwen4_35b_a3b_iq3xxs")
    ]
    off, on = H.plan_variants(tmp_path, [(cells, OFF), (cells, {})], profiles)
    for cell in cells:
        if "gemma4" in cell:
            new, old = (_flags(row[cell], *KEPT) for row in (on, off))
            assert new[1:3] == old[1:3] and int(new[0]) >= int(old[0]), cell
            continue
        assert _rest(on[cell]) == _rest(off[cell]), cell
        assert on[cell][0]["env_added"] == off[cell][0]["env_added"], cell
        assert _cache_ram(on[cell]) == 0, cell


def test_a_load_that_no_longer_fits_loaded_keeps_its_page_lock(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    commit = {"commit_mib": (28 * 1024, 34 * 1024), "pagefile_growth": 0}
    cell = "cuda-win|qwen4_35b_a3b_iq3xxs|v08|g4|r32|edge"
    profiles = {"edge": {"avail_mib": 29 * 1024, **commit}}
    off, on = H.plan_variants(tmp_path, [([cell], OFF), ([cell], {})], profiles)
    assert _flags(off[cell], "--load-mode") == ["none"]
    assert _flags(on[cell], "--load-mode") == [None]
    assert "GGML_CUDA_REGISTER_HOST" not in on[cell][0]["env_added"]
    assert 0 < _cache_ram(on[cell]) < lc._MOE_PIN_SIZED_CACHE_MIN_MIB


PC_28094 = {
    "ram_mib": 32 * 1024 - 500,
    "avail_mib": 27_000,
    "cpus": 16,
    "phys": 8,
    "pagefile_growth": 0,
}
TI3060 = {
    **PC_28094,
    "total_mib": 8192,
    "free_mib": 7400,
    "cuda_card": ("NVIDIA GeForce RTX 3060 Ti", "8.6"),
}
TYPED = {
    "0": {"cache_ram": 0},
    "512": {"cache_ram": 512},
    "1024": {"cache_ram": 1024},
    "flag0": {"extra_args": ("--cache-ram", "0")},
    "flag512": {"extra_args": ("--cache-ram", "512")},
    "env512": {"env": {"LLAMA_ARG_CACHE_RAM": "512"}},
    "moe": {"extra_args": ("--moe-cache-mib", "auto")},
}
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}


@pytest.mark.parametrize("room", [20_000, 24_000])
def test_typed_cache_settings_do_not_bring_the_page_lock_back(tmp_path, room):
    H.needs_fork()
    models = ("qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_q4kxl_v35", "qwen4_35b_a3b_iq3xxs_v35")
    profiles = {k: {**TI3060, "commit_mib": (room, room + 12_000), **v} for k, v in TYPED.items()}
    profiles["enough"] = {**profiles["0"], "commit_mib": (60_000, 72_000)}
    cells = [f"cuda-win|{model}|v08|g4|r32|{name}" for model in models for name in profiles]
    off, on = H.plan_variants(tmp_path, [(cells, OFF, RELEASE), (cells, {}, RELEASE)], profiles)
    for cell in cells:
        if cell.endswith("enough"):
            assert on[cell][2] == off[cell][2], cell
            assert on[cell][0]["env_added"] == off[cell][0]["env_added"], cell
            continue
        assert "GGML_CUDA_REGISTER_HOST" not in off[cell][0]["env_added"], cell
        assert on[cell][0]["env_added"]["GGML_CUDA_REGISTER_HOST"] == "0", cell
        assert on[cell][0]["env_added"]["LLAMA_MOE_CACHE_DEVICE"] == "0", cell
        assert _flags(on[cell], *KEPT) == _flags(off[cell], *KEPT), cell
        if not cell.endswith("moe"):
            assert _flags(on[cell], "--cache-ram") == _flags(off[cell], "--cache-ram"), cell


def test_the_context_stays_when_the_lock_goes(tmp_path):
    H.needs_fork()
    commit = {**PC_28094, "commit_mib": (24_000, 36_000)}
    rtx3060 = {
        "total_mib": 12288,
        "free_mib": 11_300,
        "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"),
    }
    rtx3090 = {
        "total_mib": 24576,
        "free_mib": 23_200,
        "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"),
    }
    profiles = {
        "rtx3060": {**commit, **rtx3060},
        "typed": {**commit, **rtx3090, "cache_ram": 0},
        "auto": {**commit, **rtx3090},
        "rtx5070": {"commit_mib": (39_000, 51_000), "pagefile_growth": 0},
    }
    cells = [
        "cuda-win|inkling2_mini_q4kxl|v12|g4|r32|rtx3060",
        "cuda-win|qwen36_35b_a3b_q4kxl|v24|g4|r32|typed",
        "cuda-win|qwen4_35b_a3b_q4kxl|v12|g4|r64|rtx5070",
        "cuda-win|qwen36_35b_a3b_q4kxl|v24|g4|r32|auto",
    ]
    off, on = H.plan_variants(tmp_path, [(cells, OFF, RELEASE), (cells, {}, RELEASE)], profiles)
    kept = KEPT[:-1]
    for cell in cells:
        new, old = (_flags(row[cell], *kept) for row in (on, off))
        # Qwen3.6 fills the card and is 0.7 to 1 GB over the commit limit.
        assert int(new[0]) >= int(old[0]) * (0.9 if "qwen36" in cell else 1), cell
        assert new[1:] == old[1:] or cell.endswith("|auto"), cell
    for cell in cells[:3]:
        assert _flags(off[cell], "--load-mode") == ["none"]
        assert _flags(on[cell], "--load-mode") == [None]
        assert on[cell][0]["env_added"]["GGML_CUDA_REGISTER_HOST"] == "0"
    assert int(_flags(on[cells[0]], "-c")[0]) > 131_072
    assert int(_flags(on[cells[1]], "-c")[0]) > 200_000
    assert int(_flags(on[cells[2]], "-c")[0]) == 131_072


def test_more_commit_never_starts_a_lesser_launch(tmp_path):
    """The lookup table is read from its file, so it does not count against the page lock of the experts."""
    H.needs_fork()
    pc = {"ram_mib": 64_636, "avail_mib": 41_000, "pagefile_growth": 0}
    cards = {
        "rtx4060": ("v08", 8188, 7300, "8.9"),
        "rtx3060": ("v12", 12288, 11_883, "8.6"),
        "rtx5080": ("v16", 16_303, 15_000, "12.0"),
    }
    # The RTX 3060 once started mapped, with 32,768 tokens, from 49 to 53 GB only.
    rooms = (41_000, 48_000, 51_000, 54_000)
    profiles, cells = {}, {}
    for name, (size, total, free, compute) in cards.items():
        for room in rooms:
            card = ("NVIDIA GeForce RTX " + name[3:], compute)
            key = f"{name}_{room}"
            profiles[key] = {**pc, "total_mib": total, "free_mib": free, "cuda_card": card}
            profiles[key]["commit_mib"] = (room, room + 30_000)
            cells[name, room] = f"cuda-win|qwen4_35b_a3b_q4kxl_v35|{size}|g4|r64|{key}"
    typed = {**profiles["rtx3060_51000"], "cache_ram": 4000}
    by_hand = "cuda-win|qwen4_35b_a3b_q4kxl_v35|v12|g4|r64|by_hand"
    ids = [*cells.values(), by_hand]
    (plans,) = H.plan_variants(tmp_path, [(ids, {}, RELEASE)], {**profiles, "by_hand": typed})
    names = (*KEPT, "--load-mode")
    for name in cards:
        top = _flags(plans[cells[name, 54_000]], *names)
        assert top[-1] == "none", name
        for room in (48_000, 51_000):
            assert _flags(plans[cells[name, room]], *names) == top, (name, room)
    assert _flags(plans[cells["rtx3060", 51_000]], "-c") == ["131072"]
    for name in ("rtx3060", "rtx5080"):
        # Too little for the lock: the same launch, mapped.
        low = _flags(plans[cells[name, 41_000]], *names)
        assert low == [*_flags(plans[cells[name, 51_000]], *KEPT), None], name
    # A setting made by hand keeps the launch that it had.
    assert _flags(plans[by_hand], "-c", "--load-mode") == ["131072", None]


def test_a_dropped_page_lock_says_how_much_page_file_brings_it_back(tmp_path):
    H.needs_fork()
    rooms = (18_000, 22_000, 24_000)

    def plan(
        rooms,
        size = "v08",
        model = "qwen4_35b_a3b_q4kxl",
        env = {},
        **card,
    ):
        profiles = {
            f"c{n}": {**TI3060, "avail_mib": avail, "commit_mib": (mib, mib + 12_000), **card}
            for n, (mib, avail) in enumerate(rooms)
        }
        cells = [f"cuda-win|{model}|{size}|g4|r32|{name}" for name in profiles]
        (rows,) = H.plan_variants(tmp_path, [(cells, env, RELEASE)], profiles)
        return [
            ("GGML_CUDA_REGISTER_HOST" not in rows[c][0]["env_added"], rows[c][0]["warning"])
            for c in cells
        ]

    assert plan([(60_000, 28_000), (90_000, 28_000)]) == [(True, None)] * 2
    ((locked, warning),) = plan([(14_000, 25_600)], "v12", total_mib = 12_288, free_mib = 11_300)
    assert not locked
    assert re.search(r"needs at least \d+ GB more to run faster", warning)
    for avail in (25_600, 28_000):
        more = []
        for mib, (locked, warning) in zip(rooms, plan([(mib, avail) for mib in rooms])):
            assert not locked, mib
            assert f"only {mib / 1024:.1f} GB of RAM plus page file free" in warning
            more.append(int(re.search(r"With at least (\d+) GB more", warning).group(1)))
        assert (
            plan([(mib + 1000 * gb, avail) for mib, gb in zip(rooms, more)]) == [(True, None)] * 3
        )
        less = plan([(mib + 1024 * (gb - 2), avail) for mib, gb in zip(rooms, more)])
        assert [locked for locked, _ in less] == [False] * 3
    managed = {"pagefile_growth": 1, "avail_mib": 20_000}
    iq3 = "qwen4_35b_a3b_iq3xxs"
    ((locked, warning),) = plan([(14_000, 20_000)], model = iq3, **managed)
    assert not locked
    gb = 1000 * int(re.search(r"With at least (\d+) GB more", warning).group(1))
    managed["avail_mib"] += gb
    assert plan([(14_000 + gb, 20_000 + gb)], model = iq3, **managed) == [(True, None)]
    # Loads that lock nothing even with room for it.
    for name in ("LLAMA_ARG_LOAD_MODE", "LLAMA_ARG_NO_HOST", "GGML_CUDA_NO_PINNED"):
        ((_, warning),) = plan([(22_000, 25_600)], env = {name: "mmap" if "MODE" in name else "1"})
        assert "page file" not in (warning or ""), name
    card = {"total_mib": 24_576, "free_mib": 23_200}
    limited = plan([(32_000, 25_600), (200_000, 25_600)], "v24", **card)
    assert [locked for locked, _ in limited] == [False] * 2
    assert not any("page file" in (warning or "") for _, warning in limited)


@pytest.mark.parametrize("mode", ["system", "custom", "none", None])
def test_the_notice_of_a_dropped_page_lock_names_the_way_out(monkeypatch, mode):
    backend = _backend(monkeypatch, commit_mib = 20_480)
    state = None if mode is None else lc._WindowsPagefile(mode, 0)
    monkeypatch.setattr(lc, "_windows_pagefile_state", lambda: state)
    text = backend._expert_lock_dropped_notice(6, True)
    managed = mode == "system"
    assert "With at least 6 GB more it can run faster" in text
    assert ("only 20.0 GB of RAM plus page file free" in text) == (not managed)
    assert ("make it 6 GB larger" in text) == (not managed)
    assert ("let Windows manage the page file size" in text) == (not managed)
    assert text.endswith("faster: close other programs.") == managed
    least = backend._expert_lock_dropped_notice(6, False)
    assert "It needs at least 6 GB more to run faster" in least
    assert "6 GB larger" not in least
    assert backend._expert_lock_dropped_notice(None, True) is None
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: None)
    assert backend._expert_lock_dropped_notice(6, True) is None
