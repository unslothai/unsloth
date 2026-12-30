# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest
import torch

try:
    from ._torchao_installed import needs_torchao
except ImportError:
    from _torchao_installed import needs_torchao

from core.inference import diffusion as dmod
from core.inference import diffusion_memory as dm
from core.inference.diffusion import DiffusionBackend
from core.inference.diffusion_auto_policy import estimate_dense_quant
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_families import detect_family_for_pick

QWEN = "Qwen/Qwen-Image-2.1-Turbo"
KLEIN = "unsloth/flux-3-image-klein-FP8"
KREA = "krea/Krea-2-Turbo"
EDIT = "Qwen/Qwen-Image-Edit-2511"  # no INT8 file on the Hub
HUNYUAN = "hunyuanvideo-community/HunyuanImage-2.1-Diffusers"
SWITCH = "UNSLOTH_DIFFUSION_UNCOMPILED_INT8"


def _target(**changes):
    return DiffusionDeviceTarget(
        **{
            "device": "cuda",
            "dtype": torch.bfloat16,
            "backend": "cuda",
            "vendor": "nvidia",
            "supports_model_cpu_offload": True,
            "supports_default_torch_compile": True,
            "supports_pinned_transfer": True,
            **changes,
        }
    )


@pytest.fixture
def pc(monkeypatch):
    """ram is in GB; disk says which builds are downloaded."""
    state = {"ram": 16, "card": 12_282, "scheme": "int8", "disk": (False, False)}
    for name in (SWITCH, dm.GROUP_OFFLOAD_PIN_ENV, dm.PARTIAL_RESIDENT_ENV):
        monkeypatch.delenv(name, raising = False)
    for name, value in {
        "_fast_pin_supported": lambda device = None: True,
        "_pinned_memory_capped": lambda: False,
        "host_pinning_allowed": lambda *a, **k: True,
        "_installed_torchao_version": lambda: (0, 18),
        "_installed_diffusers_version": lambda: (0, 43),
        "_int8_tensor_pinnable": lambda: True,
        "_cgroup_memory_limit_mib": lambda: None,
        "_windows_commit_headroom_mib": lambda: state["ram"] * 1024,
        "_is_wsl2_nvidia": lambda: False,
        "_host_ram_capacity_mib": lambda: state["ram"] * 1024,
        "_available_system_memory_mib": lambda: int(state["ram"] * 1024 * 0.85),
    }.items():
        monkeypatch.setattr(dm, name, value)
    for name, value in {
        "dense_transformer_supported": lambda t: t.backend == "cuda" and t.dtype == torch.bfloat16,
        "compile_eligible": lambda *a, **k: False,
        "_auto_keeps_bf16_reason": lambda *a, **k: None,
        "start_probe_table_prewarm": lambda *a, **k: None,
        "join_probe_table_prewarm": lambda *a, **k: None,
        "_planned_quant_scheme": lambda fam, target, mode, **k: (
            state["scheme"] if mode == "auto" else mode
        ),
        "select_transformer_quant_scheme": lambda target, mode, **k: mode,
        "_is_local_cache_entry": lambda _s: False,
        "_prequant_bakes_auto_accumulate": lambda _s: False,
        "denoiser_prequant_source": lambda fam, scheme, **k: (
            types.SimpleNamespace(kind = "repo") if scheme in dict(fam.prequant_repos) else None
        ),
        "denoiser_prequant_cached": lambda *a, **k: state["disk"][0],
        "snapshot_device_memory": lambda _t: dm.DeviceMemory(
            "cuda", "cuda", "discrete_vram", state["card"] - 500, state["card"]
        ),
        "resolve_dense_quant_candidate": lambda fam, requested, base_repo, **k: (
            estimate_dense_quant(fam, requested, base_repo = base_repo, prequant_available = True)
        ),
    }.items():
        monkeypatch.setattr(dmod, name, value)
    # flash attention on the card: the measured activation sizes apply
    monkeypatch.setattr(dmod, "sdpa_subquadratic_confirmed", lambda t: True)
    monkeypatch.setattr(
        "core.inference.diffusion_torchao_patches.eager_int_mm_ready", lambda: True, raising = False
    )
    monkeypatch.setattr(
        DiffusionBackend, "_target_for_ordinal", lambda *a, **k: state.get("target") or _target()
    )
    monkeypatch.setattr(
        DiffusionBackend, "_released_transformer_on_disk", lambda *a, **k: state["disk"][1]
    )
    return state


def _seed(
    repo = KLEIN,
    pick = None,
    **kwargs,
):
    fam = detect_family_for_pick(repo, None, None)
    return DiffusionBackend()._pipeline_planned_denoiser_scheme(
        fam,
        base = repo,
        kind = "pipeline",
        transformer_quant = pick,
        speed_mode = None,
        repo_id = repo,
        text_encoder_quant = "int8",
        **kwargs,
    )


@pytest.mark.parametrize(
    "repo, ram, card, want",
    [
        (KLEIN, 16, 12_282, "int8"),
        (KLEIN, 32, 12_282, None),
        (KLEIN, 16, 24_564, None),  # 16 bits stays on the card
        (KREA, 32, 8_188, "int8"),  # 24 GiB beside a 4 GiB encoder, 27 GiB free
        (
            KREA,
            32,
            12_282,
            None,
        ),  # the encoder stays on the card: 16 bits fits, though it cannot be page-locked
        (KREA, 64, 8_188, None),
        (KREA, 16, 8_188, "int8"),  # INT8 fits the free RAM, though not page-locked
        (HUNYUAN, 32, 24_564, "int8"),
        (HUNYUAN, 64, 12_282, None),
        (EDIT, 32, 24_564, None),
    ],
)
def test_auto_takes_int8_where_16_bits_is_larger_than_the_free_ram(pc, repo, ram, card, want):
    pc.update(ram = ram, card = card)
    assert _seed(repo) == want


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize(
    "free_mib, switch, want",
    [
        (9_216, None, "int8"),  # 16 bits is 13.2 GiB, INT8 7.3, page-locked at most 5
        (9_216, "0", None),
        (7_000, None, None),  # INT8 would be read from the disk too
        (16_000, None, None),
    ],
)
def test_int8_blocks_need_free_ram_not_page_locked_ram(
    pc, monkeypatch, platform, free_mib, switch, want
):
    pc.update(ram = 16, card = 8_188)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: free_mib)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: free_mib + 6_000)
    monkeypatch.setattr(dm, "_is_wsl2", lambda: False)
    if switch is not None:
        monkeypatch.setenv(dm.STAGED_TORCHAO_STREAM_ENV, switch)
    with monkeypatch.context() as patch:
        patch.setattr(dm.sys, "platform", platform)
        assert _seed(QWEN) == want


@pytest.mark.parametrize("free_mib, want", [(9_216, None), (12_000, "int8")])
def test_wsl2_keeps_its_reserve_free(pc, monkeypatch, free_mib, want):
    pc.update(ram = 16, card = 8_188)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: free_mib)
    monkeypatch.setattr(dm, "_is_wsl2", lambda: True)
    monkeypatch.setattr(dm, "_is_wsl2_nvidia", lambda: True)
    assert _seed(QWEN) == want


@pytest.mark.parametrize(
    "ram, disk, offline, want",
    [
        (64, (True, False), False, "int8"),
        (64, (True, True), False, None),
        (16, (True, True), False, "int8"),
        (16, (False, True), False, "int8"),  # the INT8 file is fetched, as on a PC that compiles
        (16, (False, True), True, None),
        (16, (True, True), True, "int8"),
    ],
)
def test_the_builds_on_disk(pc, ram, disk, offline, want):
    pc.update(ram = ram, disk = disk)
    assert _seed(local_files_only = offline) == want


def test_a_pc_that_compiles_fetches_the_int8_file_beside_the_16_bit_one_too(pc, monkeypatch):
    monkeypatch.setattr(dmod, "compile_eligible", lambda *a, **k: True)
    pc.update(disk = (False, True))
    assert _seed() == "int8"


@pytest.mark.parametrize("change", [{"scheme": "fp8"}, {"target": _target(dtype = torch.float16)}])
def test_other_schemes_and_cards_stay_as_they_were(pc, change):
    pc.update(change)
    assert _seed() is None


@pytest.mark.parametrize("memory", ["balanced", "low_vram"])
def test_auto_with_a_memory_pick_stays_as_it_was(pc, memory):
    assert _seed(memory_mode = memory) is None


def test_the_switch_restores_16_bits_and_the_refusal(pc, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert _seed() is None
    assert _seed(pick = "int8") is None
    with pytest.raises(RuntimeError, match = "torch.compile"):
        _ask("int8")


def _ask(pick, speed_mode = None):
    DiffusionBackend().assert_precision_available(
        detect_family_for_pick(QWEN, None, None),
        model_kind = "pipeline",
        transformer_quant = pick,
        speed_mode = speed_mode,
        repo_id = QWEN,
    )


@pytest.mark.parametrize("speed_mode", [None, "eager"])
def test_a_fixed_int8_loads_and_fp8_is_still_refused(pc, speed_mode):
    pc.update(ram = 64)
    _ask("int8", speed_mode)
    assert _seed(pick = "int8") == "int8"
    with pytest.raises(RuntimeError) as err:
        _ask("fp8", speed_mode)
    assert "needs a compiled transformer" in str(err.value) and "slower" not in str(err.value)
    assert _seed(pick = "fp8") is None


def test_torchaos_own_multiply_keeps_the_refusal(pc, monkeypatch):
    monkeypatch.setattr(
        "core.inference.diffusion_torchao_patches.eager_int_mm_ready", lambda: False
    )
    assert _seed() is None
    with pytest.raises(RuntimeError):
        _ask("int8")


def test_a_pc_that_keeps_16_bits_never_asks_torchao(pc, monkeypatch):
    asked = []
    monkeypatch.setattr(dmod, "_uncompiled_int8_runs", lambda t: asked.append(t) or True)
    pc.update(ram = 64)
    assert _seed() is None and not asked
    pc.update(ram = 16)
    assert _seed() == "int8" and asked


def test_an_unsized_plan_is_no_reason(pc):
    plan = types.SimpleNamespace(offload_policy = "group", estimates = {}, device_memory = None)
    assert dm.dense_denoiser_exceeds_host_ram(plan, 1) is False
    assert dm.dense_denoiser_exceeds_host_ram(None, 1) is False


@needs_torchao
def test_the_installed_torchao_runs_our_multiply():
    from core.inference.diffusion_torchao_patches import eager_int_mm_ready
    assert eager_int_mm_ready() is True
