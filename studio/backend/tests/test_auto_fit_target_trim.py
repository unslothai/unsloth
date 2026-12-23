# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto hands an offloaded load to llama.cpp's fitter with Studio's own budget reserve as the
margin on a small card, instead of llama.cpp's 1024 MiB default, and never more than that
default anywhere."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402

B = lc.LlamaCppBackend
GIB = 1024**3
CAPS = {
    "supports_fit_target": True,
    "supports_fit_ctx": True,
    "supports_kv_unified": True,
}


@pytest.fixture(autouse = True)
def _host(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))
    for k in (
        "CUDA_VISIBLE_DEVICES",
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_RPC",
        "LLAMA_ARG_N_GPU_LAYERS",
        "LLAMA_ARG_FIT",
        "LLAMA_ARG_SPLIT_MODE",
        "LLAMA_ARG_FIT_TARGET",
        "UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB",
    ):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(
        B,
        "_available_system_memory_mib",
        staticmethod(lambda: placement._PINNED_HOST_AVAILABLE_MIB),
    )
    monkeypatch.setattr(B, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 0))
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: False))
    # A MoE model, the case the Windows sysmem margin was measured on; the dense tests set 0.
    monkeypatch.setattr(B, "n_moe_layers", property(lambda self: 40))
    monkeypatch.setattr(lc, "_active_vram_fraction", lambda: lc._CTX_FIT_VRAM_FRACTION)
    # Discrete cards, answered without a CUDA device query.
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(B, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(B, "_cuda_device_info", staticmethod(lambda: []))
    from utils.hardware import nvidia

    monkeypatch.setattr(nvidia, "cuda_device_info_or_torch", lambda *_a, **_k: [], raising = False)


def _fit_target(cmd):
    vals = [cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a == "--fit-target"]
    return vals[-1] if vals else None


def _launch(tmp_path, memory, model_bytes, **kw):
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = list(memory))
    backend.probe_server_capabilities = lambda _binary = None: dict(CAPS)
    backend._get_gguf_size_bytes = lambda _path: model_bytes
    return backend, placement._launch(backend, gguf, **kw)["cmd"]


@pytest.mark.parametrize(
    "total, margin",
    [
        (8188, 512),  # 8 GB: the 512 MiB floor binds
        (12282, 512),
        (16380, 512),  # 3% is 491 MiB, under the floor
        (24564, 0.03 * 24564),  # 24 GB: the 3% budget reserve
        (34133, 1024),  # where 3% reaches llama.cpp's default
        (49140, 1024),  # larger cards keep the default
        (183359, 1024),
    ],
)
def test_the_default_budget_keeps_its_own_reserve_capped_at_the_default(total, margin):
    trim = lc._auto_fit_target_trim_mib(total, lc._CTX_FIT_VRAM_FRACTION)
    assert trim <= 0.0
    assert lc._LLAMA_FIT_TARGET_DEFAULT_MIB + trim == pytest.approx(min(1024, margin), abs = 1)


@pytest.mark.parametrize("frac", [0.5, 0.8, 0.9, 0.95, 0.97, 0.99, 1.0])
@pytest.mark.parametrize("total", [4096, 8188, 12282, 24564, 49140, 81920])
def test_the_trim_never_raises_a_margin_and_stops_at_the_budget_reserve(total, frac):
    today = lc._LLAMA_FIT_TARGET_DEFAULT_MIB + (lc._CTX_FIT_VRAM_FRACTION - frac) * total
    reserve = max((1.0 - frac) * total, lc._VRAM_FLOOR_RESERVE_MIB)
    trimmed = today + lc._auto_fit_target_trim_mib(total, frac)
    # The reserve Studio's own placement keeps on that card, or today's margin where smaller.
    assert trimmed == pytest.approx(min(today, reserve))


@pytest.mark.parametrize("total", [None, 0, -1])
def test_an_unknown_total_leaves_the_margin_alone(total):
    assert lc._auto_fit_target_trim_mib(total, lc._CTX_FIT_VRAM_FRACTION) == 0.0


def test_an_offloaded_load_on_an_8gb_card_keeps_512_mib(tmp_path):
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188)], 12 * GIB)
    assert "--fit" in cmd and cmd[cmd.index("--fit") + 1] == "on"
    assert _fit_target(cmd) == "512"


def test_a_24gb_card_keeps_its_three_percent(tmp_path):
    _b, cmd = _launch(tmp_path, [(0, 24000, 24564)], 40 * GIB)
    assert _fit_target(cmd) == str(int(0.03 * 24564))


def test_a_large_card_launch_is_unchanged(tmp_path):
    _b, cmd = _launch(tmp_path, [(0, 48000, 49140)], 80 * GIB)
    assert cmd[cmd.index("--fit") + 1] == "on"
    # llama.cpp's own default, left unspelled as before.
    assert _fit_target(cmd) is None


@pytest.fixture
def windows_cuda(monkeypatch):
    from utils.hardware import nvidia

    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(B, "_SMI_UUID_ROWS", [(0, "GPU-0")])
    monkeypatch.setattr(B, "_SMI_MIG_INDICES", frozenset())
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FREE_MIB", {})
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FIT_HEADROOM_MIB", {})
    monkeypatch.setattr(nvidia, "get_cuda_free_mib", lambda: [15037])
    return nvidia


@pytest.mark.parametrize("available", [1, 512, 1024, 1535, 1536, 1537, 4096])
@pytest.mark.parametrize("pending", [0, 768])
def test_windows_fit_leaves_room_for_placement(windows_cuda, available, pending):
    extra = lc._windows_cuda_fit_extra_mib(16303, available, 1024, [], pending)
    target = 2048 + pending + extra
    assert 15037 - target == max(512, available - 1024 - pending)


def test_windows_fit_prices_the_free_memory_gap_once(tmp_path, monkeypatch, windows_cuda):
    # Qwen4 on a 5070 Ti. The CUDA child saw 15037 MiB, nvidia-smi saw 13273.
    # Unallocated media headroom is a planner reservation, not a WDDM allocation.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(B, "_media_unallocated_vram_mib", staticmethod(lambda: {0: 512}))
    _b, cmd = _launch(tmp_path, [(0, 13273, 16303)], 25 * GIB)
    assert _fit_target(cmd) == "2788"  # 1024 + (15037 - 13273)


@pytest.mark.parametrize(
    "reading", [None, [], [None], ["15037"], [0], [17000], [15037, 15037], [14100]]
)
def test_windows_fit_keeps_floor_without_a_larger_reliable_gap(
    tmp_path, monkeypatch, windows_cuda, reading
):
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: reading)
    _b, cmd = _launch(tmp_path, [(0, 13273, 16303)], 25 * GIB)
    assert _fit_target(cmd) == "2048"


@pytest.mark.parametrize("override, want", [("off", None), ("2304", "2304")])
def test_windows_fit_honours_explicit_reserve_under_pressure(
    tmp_path, monkeypatch, windows_cuda, override, want
):
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", override)
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: pytest.fail("unexpected probe"))
    _b, cmd = _launch(tmp_path, [(0, 13273, 16303)], 25 * GIB)
    assert _fit_target(cmd) == want


@pytest.mark.parametrize(
    "args",
    [
        ["-ngl", "4"],
        ["--fit", "off"],
        ["--fit-target", "2304"],
        ["--device", "CUDA0"],
        ["--rpc", "localhost:50052"],
    ],
)
def test_windows_fit_leaves_explicit_placement_alone(monkeypatch, windows_cuda, args):
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: pytest.fail("unexpected probe"))
    assert lc._windows_cuda_fit_extra_mib(16303, 13273, 1024, args) == 0


@pytest.mark.parametrize(
    "scenario", ["resident", "small", "masked", "torch", "mig", "unknown", "multi", "fixed", "idle"]
)
def test_windows_fit_skips_the_probe_outside_a_busy_single_card(
    tmp_path, monkeypatch, windows_cuda, scenario
):
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: pytest.fail("unexpected probe"))
    if scenario == "unknown":
        monkeypatch.setattr(B, "_SMI_MIG_INDICES", None)
    if scenario == "multi":
        monkeypatch.setattr(B, "_SMI_UUID_ROWS", [(0, "GPU-0"), (1, "GPU-1")])
    if scenario == "fixed":
        monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "4")
    if scenario == "masked":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setattr(B, "_SMI_UUID_ROWS", [(0, "GPU-0"), (1, "GPU-1")])
    if scenario == "torch":
        monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    if scenario == "mig":
        monkeypatch.setattr(B, "_SMI_MIG_INDICES", frozenset({0}))
    memory = {"small": (0, 8000, 12282), "idle": (0, 15800, 16303)}
    _b, cmd = _launch(
        tmp_path,
        [memory.get(scenario, (0, 13273, 16303))],
        (1 if scenario == "resident" else 25) * GIB,
    )
    assert _fit_target(cmd) == (None if scenario in ("resident", "small") else "2048")


def test_windows_fit_does_not_charge_the_slider_twice(tmp_path, monkeypatch, windows_cuda):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(lc, "_active_vram_fraction", lambda: 0.88)
    _b, cmd = _launch(tmp_path, [(0, 13273, 16303)], 25 * GIB)
    assert _fit_target(cmd) == "2788"


def test_windows_fit_keeps_a_larger_slider_under_pressure(tmp_path, monkeypatch, windows_cuda):
    monkeypatch.setattr(lc, "_active_vram_fraction", lambda: 0.80)
    _b, cmd = _launch(tmp_path, [(0, 13273, 16303)], 25 * GIB)
    assert _fit_target(cmd) == str(int(1024 + 0.17 * 16303))


def test_windows_fit_skips_a_commit_capped_row(tmp_path, monkeypatch, windows_cuda):
    reads = []
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: reads.append(1) or [15037])
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FREE_MIB", {0: 13273})
    monkeypatch.setattr(B, "_WINDOWS_COMMIT_FIT_HEADROOM_MIB", {0: 500})
    _b, cmd = _launch(tmp_path, [(0, 13273, 16303)], 25 * GIB)
    assert _fit_target(cmd) == str(2048 + 15037 - 13273)
    assert reads == [1]


def test_windows_sysmem_fallback_keeps_the_default_margin_on_8gb(tmp_path, monkeypatch):
    # WDDM spills an overrun to host RAM instead of failing, so the margin is not trimmed there;
    # an eighth of an 8 GB card is llama.cpp's own 1024 MiB, so nothing is spelled.
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188)], 12 * GIB)
    assert _fit_target(cmd) is None


@pytest.mark.parametrize(
    "total, free, model_gib, want",
    [
        (16303, 15700, 24, "2048"),  # RTX 5070 Ti: the measured spill-free margin
        (24564, 23800, 36, "2048"),
        (32607, 31500, 48, "2048"),
    ],
)
def test_windows_sysmem_fallback_raises_the_margin_on_a_discrete_card(
    tmp_path, monkeypatch, total, free, model_gib, want
):
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    _b, cmd = _launch(tmp_path, [(0, free, total)], model_gib * GIB)
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert _fit_target(cmd) == want


@pytest.mark.parametrize(
    "total, want",
    [
        (4096, 1024.0),
        (8188, 1024.0),
        (12282, 1024.0),
        (15359, 1024.0),
        (15360, 2048.0),
        (16303, 2048.0),
        (32607, 2048.0),
    ],
)
def test_windows_sysmem_fit_margin_per_card(total, want):
    assert lc._windows_sysmem_fit_margin_mib(total) == pytest.approx(want)


@pytest.mark.parametrize("total", [12282, 16303, 24564, 32607])
def test_windows_sysmem_fit_margin_keeps_the_default_for_a_dense_model(total):
    assert lc._windows_sysmem_fit_margin_mib(total, moe = False) == lc._LLAMA_FIT_TARGET_DEFAULT_MIB


def test_windows_sysmem_fit_margin_override_reaches_a_dense_model(monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "2048")
    assert lc._windows_sysmem_fit_margin_mib(16303, moe = False) == 2048.0


@pytest.mark.parametrize("total, free, model_gib", [(16303, 15700, 17), (24564, 23800, 30)])
def test_windows_sysmem_fallback_leaves_a_dense_model_at_the_default(
    tmp_path, monkeypatch, total, free, model_gib
):
    # A dense split (Qwen3.8-27B on a 16 GB card) keeps llama.cpp's 1024: 52 of 66 layers on the GPU
    # instead of 47, 25% faster decode, no shared-memory growth with 1 GiB held by another process.
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(B, "n_moe_layers", property(lambda self: 0))
    _b, cmd = _launch(tmp_path, [(0, free, total)], model_gib * GIB)
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert _fit_target(cmd) is None


def test_windows_sysmem_override_still_raises_a_dense_model(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(B, "n_moe_layers", property(lambda self: 0))
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "2048")
    _b, cmd = _launch(tmp_path, [(0, 15700, 16303)], 17 * GIB)
    assert _fit_target(cmd) == "2048"


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_windows_sysmem_fit_margin_kill_switch(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", value)
    assert lc._windows_sysmem_fit_margin_mib(16303) == lc._LLAMA_FIT_TARGET_DEFAULT_MIB


def test_windows_sysmem_fit_margin_override(monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "3072")
    assert lc._windows_sysmem_fit_margin_mib(32607) == 3072.0
    # A user on a smaller card can still set it.
    assert lc._windows_sysmem_fit_margin_mib(12282) == 3072.0
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "512")
    assert lc._windows_sysmem_fit_margin_mib(32607) == lc._LLAMA_FIT_TARGET_DEFAULT_MIB
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "junk")
    assert lc._windows_sysmem_fit_margin_mib(32607) == 2048.0


def test_windows_sysmem_fallback_leaves_a_12gb_card_at_the_default(tmp_path, monkeypatch):
    # Under 15 GiB the margin is not measured yet: llama.cpp's 1024, left unspelled.
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    _b, cmd = _launch(tmp_path, [(0, 11800, 12282)], 18 * GIB)
    assert _fit_target(cmd) is None


def test_windows_sysmem_kill_switch_restores_the_default_margin(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setenv("UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB", "0")
    _b, cmd = _launch(tmp_path, [(0, 15700, 16303)], 24 * GIB)
    assert _fit_target(cmd) is None


def test_windows_sysmem_fallback_keeps_a_larger_slider_margin(tmp_path, monkeypatch):
    # A lowered budget that already keeps more than the reserve is not lowered.
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(lc, "_active_vram_fraction", lambda: 0.80)
    _b, cmd = _launch(tmp_path, [(0, 15700, 16303)], 24 * GIB)
    assert _fit_target(cmd) == str(int(1024 + 0.17 * 16303))


def test_windows_sysmem_margin_is_per_card_on_mixed_sizes(tmp_path, monkeypatch):
    # A 12 GB card beside a 16 GB one keeps 1024; a broadcast would give it 2048.
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(B, "_SMI_MIG_INDICES", None, raising = False)
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: False))
    _b, cmd = _launch(tmp_path, [(0, 11800, 12282), (1, 15700, 16303)], 40 * GIB)
    assert _fit_target(cmd) == "1024,2048"


def test_windows_sysmem_margin_broadcasts_the_larger_without_a_device_list(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(B, "_fit_target_per_device_ok", staticmethod(lambda **_kw: False))
    _b, cmd = _launch(tmp_path, [(0, 11800, 12282), (1, 15700, 16303)], 40 * GIB)
    assert _fit_target(cmd) == "2048"


def test_windows_integrated_gpu_gets_no_sysmem_margin(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: {0}))
    _b, cmd = _launch(tmp_path, [(0, 15000, 16384)], 24 * GIB)
    assert _fit_target(cmd) is None


def test_a_lowered_budget_keeps_the_budget_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_active_vram_fraction", lambda: 0.90)
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188)], 12 * GIB)
    # 10% of the card, not 1024 + 7% of it.
    assert _fit_target(cmd) == str(int(0.10 * 8188))


def test_manual_auto_layers_keep_their_margin(tmp_path):
    _b, cmd = _launch(
        tmp_path, [(0, 7788, 8188)], 12 * GIB, gpu_memory_mode = "manual", gpu_layers = -1
    )
    assert _fit_target(cmd) == "512"


@pytest.mark.parametrize(
    "mode, want", [({}, "2048"), ({"gpu_memory_mode": "manual", "gpu_layers": -1}, "512")]
)
def test_a_full_budget_keeps_the_windows_moe_margin_in_auto_only(tmp_path, monkeypatch, mode, want):
    # The VRAM budget slider tells users this margin, and hides it in Manual.
    monkeypatch.setattr(B, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True))
    monkeypatch.setattr(lc, "_active_vram_fraction", lambda: 1.0)
    _b, cmd = _launch(tmp_path, [(0, 15700, 16303)], 24 * GIB, **mode)
    assert _fit_target(cmd) == want


def test_a_resident_load_is_unchanged(tmp_path):
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188)], 1 * GIB)
    assert "--fit-target" not in cmd
    assert not ("--fit" in cmd and cmd[cmd.index("--fit") + 1] == "on")


def test_a_broadcast_margin_holds_every_card(tmp_path):
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188), (1, 24000, 24564)], 60 * GIB)
    values = [int(v) for v in str(_fit_target(cmd)).split(",")]
    # One value for both cards must keep the larger card's reserve.
    assert max(values) == int(0.03 * 24564)
    assert min(values) >= 512


@pytest.mark.parametrize("probe", ["_integrated_cuda_gpu_ids", "_rocm_unified_memory_gpu_ids"])
def test_a_lone_integrated_gpu_keeps_the_default_margin(tmp_path, monkeypatch, probe):
    # A lone Jetson or AMD APU skips multi-GPU classification; VRAM is host RAM, so no trim.
    monkeypatch.setattr(B, probe, staticmethod(lambda: {0}))
    _b, cmd = _launch(tmp_path, [(0, 15000, 16384)], 24 * GIB)
    assert cmd[cmd.index("--fit") + 1] == "on"
    assert _fit_target(cmd) is None


def test_a_picked_integrated_gpu_keeps_the_default_margin(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: {1}))
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188), (1, 15000, 16384)], 24 * GIB, gpu_ids = [1])
    assert _fit_target(cmd) is None


def test_a_small_card_beside_a_large_one_gets_its_own_margin(tmp_path, monkeypatch):
    # A per-device list is needed to trim the small card; a broadcast gives the large default.
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(B, "_SMI_MIG_INDICES", None, raising = False)
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: False))
    _b, cmd = _launch(tmp_path, [(0, 7788, 8188), (1, 48000, 49140)], 70 * GIB)
    assert _fit_target(cmd) == "512,1024"


def test_equal_per_card_deltas_keep_the_default_unspelled():
    flags = B._ctx_integrity_flags(
        1, True, False, 0, 0, dict(CAPS), fit_target_delta_by_idx = {0: 0.0, 1: 0.0}
    )
    assert "--fit-target" not in flags
    flags = B._ctx_integrity_flags(
        1, True, False, 0, 0, dict(CAPS), fit_target_delta_by_idx = {0: -512.0, 1: 0.0}
    )
    assert flags[flags.index("--fit-target") + 1] == "1024"


def test_windows_fit_keeps_the_sidecar_reserve_within_cuda_free(tmp_path, windows_cuda):
    from . import _sidecar_fit_helpers as h

    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 8192, 16303)])
    cmd = h.dspark(backend, gguf, tmp_path)
    assert h.last(cmd, "--model-draft")
    assert h.FLOOR <= h.margin(cmd) <= 15037 - 512
