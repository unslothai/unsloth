# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Radeon that shares the PC's memory, Windows: about two thirds of the shared memory can be used, all programs together.
Past that the first write ends the process. Numbers: Radeon 8060S, 128 GB (HIP says 76.8 GiB, 67 GiB ran, 68 failed)."""

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm
import core.inference.video as V
import core.inference.video_families as VF
from core.inference.diffusion_device import DiffusionDeviceTarget
from core.inference.diffusion_memory import plan_diffusion_memory, unified_memory_shortfall_message
from utils import host_memory
from utils.hardware import hardware as hw

MIB = 2**20
LUID = 0xB061
HIP_TOTAL = 78631 * MIB
SHARED = 104159 * MIB
DEDICATED = 512 * MIB
USABLE = DEDICATED + int(SHARED * 0.64)
LTX25_BF16, LTX25_INT8 = (
    62274,
    46167,
)  # MiB of weights with the int8 encoder, as the planner prices them


@pytest.fixture
def card(monkeypatch):
    box = types.SimpleNamespace(
        used = 300 * MIB, ram_mib = 117000, commit_mib = 136000, hip_free = HIP_TOTAL
    )
    monkeypatch.delenv(hw.WINDOWS_HIP_SHARED_CAP_ENV, raising = False)
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dm.sys, "platform", "win32")
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda props: True)
    monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda ordinals, names: [(LUID, 1)])
    monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", lambda luid: box.used)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda *a, **k: {
            LUID: {"dedicated_memory_bytes": DEDICATED, "shared_memory_bytes": SHARED}
        },
    )
    monkeypatch.setattr(host_memory, "system_available_mib", lambda: box.ram_mib)
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: (box.commit_mib, 148631))
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: box.ram_mib)
    monkeypatch.setattr(dm, "_torch_is_rocm", lambda _torch: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (box.hip_free, HIP_TOTAL))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: types.SimpleNamespace(name = "Radeon 8060S", integrated = True),
    )
    return box


TARGET = types.SimpleNamespace(device = "cuda", backend = "cuda", supports_model_cpu_offload = True)


def _refusal(weights_mib):
    plan = plan_diffusion_memory(
        target = TARGET,
        device_memory = dm.snapshot_device_memory(TARGET),
        model_dense_mib = weights_mib,
        runtime_headroom_mib = 7839,
        base_overhead_mib = 2048,
    )
    return unified_memory_shortfall_message(plan, family = "ltx-2.5")


BF16_TARGET = DiffusionDeviceTarget(
    device = "cuda",
    dtype = torch.bfloat16,
    backend = "cuda",
    vendor = "amd",
    supports_model_cpu_offload = True,
    supports_default_torch_compile = True,
    supports_pinned_transfer = True,
)


def _video_refusal(
    monkeypatch,
    family,
    scheme,
    int8_gb = 25.11,
):
    """What the load and the download plan ask, for one default clip of ``family``."""
    fam = next(f for f in VF._FAMILIES if f.name == family)
    monkeypatch.setattr(V, "_video_hosted_read_dit_gb", lambda *a, **k: int8_gb)
    plan = V._video_seed_plan(
        fam,
        target = BF16_TARGET,
        scheme = scheme,
        memory_mode = None,
        text_encoder_quant = "int8" if family == "ltx-2.5" else None,
        base_repo = "unsloth/LTX-2.5-FP8" if family == "ltx-2.5" else None,
        device_memory_reader = lambda: dm.snapshot_device_memory(TARGET),
    )
    return unified_memory_shortfall_message(plan, family = family)


def test_the_planner_sees_the_limit_and_not_hips_total(card):
    memory = dm.snapshot_device_memory(TARGET)
    assert memory.credit_basis == dm.WINDOWS_CARD_LIMIT
    assert memory.total_mib == USABLE // MIB == 67173
    assert memory.free_mib == memory.total_mib - 300


def test_16_bit_ltx25_is_refused_with_the_reason_and_int8_loads(card):
    message = _refusal(LTX25_BF16)
    assert message is not None and "Windows lets the graphics card use about 66 GB" in message
    assert _refusal(LTX25_INT8) is None


def test_load_anyway_still_loads_it(card, monkeypatch):
    monkeypatch.setenv(dm.UNIFIED_OVERSIZE_ENV, "1")
    assert _refusal(LTX25_BF16) is None


def test_memory_of_other_programs_counts(card):
    """A chat model in the llama-server process: HIP in this process does not see it."""
    card.used = 4 * 1024 * MIB
    assert dm.snapshot_device_memory(TARGET).free_mib == USABLE // MIB - 4 * 1024
    assert _refusal(LTX25_INT8) is None
    card.used = 16 * 1024 * MIB
    assert _refusal(LTX25_INT8) is not None


def test_ram_taken_by_other_programs_counts(card):
    card.ram_mib = 30000
    assert dm.snapshot_device_memory(TARGET).free_mib == 30000 + (DEDICATED - card.used) // MIB


@pytest.mark.parametrize("case", ["linux", "discrete", "off", "no_counter", "no_record", "no_luid"])
def test_every_other_case_keeps_the_drivers_reading(card, monkeypatch, case):
    if case == "linux":
        monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
        monkeypatch.setattr(dm.sys, "platform", "linux")
    elif case == "discrete":
        monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda props: False)
    elif case == "off":
        monkeypatch.setenv(hw.WINDOWS_HIP_SHARED_CAP_ENV, "off")
    elif case == "no_counter":
        card.used = None
    elif case == "no_record":
        monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *a, **k: None)
    elif case == "no_luid":
        monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda ordinals, names: None)
    assert hw.rocm_windows_apu_card_bytes(0) is None
    memory = dm.snapshot_device_memory(TARGET)
    assert memory.total_mib == HIP_TOTAL // MIB and memory.credit_basis is None


def test_a_clip_request_reads_the_real_room(card):
    """HIP charges shared memory twice: it read 0 free with 40 GiB in use."""
    card.used, card.hip_free = 46 * 1024 * MIB, 0
    device = torch.device("cuda", 0)
    assert V._request_available_bytes(device, torch.cuda) == USABLE - card.used
    # a card already past the limit is full, not unreadable
    card.used = USABLE + 1
    assert V._request_available_bytes(device, torch.cuda) == 0


def test_16_bit_ltx25_is_refused_for_its_clip_and_int8_is_the_way_out(card, monkeypatch):
    message = _video_refusal(monkeypatch, "ltx-2.5", None)
    assert "for its weights and one clip" in message
    assert "Choose INT8 as the Precision" in message and "Load anyway" in message
    # about 72 of 65.6 GiB: not a matter of a few hundred MiB
    card.used = 0
    assert _video_refusal(monkeypatch, "ltx-2.5", None) is not None
    # another copy of the model, or offline without the file: the weights alone decide, as before
    message = _video_refusal(monkeypatch, "ltx-2.5", None, int8_gb = None)
    assert "one clip" not in message and "Choose INT8" not in message


@pytest.mark.parametrize(
    "family, scheme",
    [("ltx-2.5", "int8"), ("wan2.2-ti2v-5b", None), ("wan2.2-ti2v-5b", "int8")],
)
@pytest.mark.parametrize("others_gib", [0.3, 4, 9])
def test_clips_that_finish_today_still_load(card, monkeypatch, family, scheme, others_gib):
    """128 GB: LTX-2.5 INT8 finishes with 65.3 GiB in use at its peak, Wan 2.2 5B with 42.8."""
    card.used = int(others_gib * 1024) * MIB
    assert _video_refusal(monkeypatch, family, scheme) is None


def test_a_model_without_a_smaller_version_is_not_refused_for_an_estimate(card, monkeypatch):
    """Wan 2.1 1.3B INT8 on a 32 GB PC: weights fit, weights plus the estimated clip would not."""
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda *a, **k: {
            LUID: {"dedicated_memory_bytes": DEDICATED, "shared_memory_bytes": 25 * 2**30}
        },
    )
    assert _video_refusal(monkeypatch, "wan2.1-t2v-1.3b", "int8", int8_gb = None) is None


def test_the_clip_need_is_for_these_cards_only(card, monkeypatch):
    monkeypatch.setenv(hw.WINDOWS_HIP_SHARED_CAP_ENV, "off")
    message = _video_refusal(monkeypatch, "ltx-2.5", None)
    assert "one clip" not in message and "Choose INT8" not in message


@pytest.mark.parametrize("ram_gib", [31.2, 63.2, 95.2, 127.15])
def test_an_empty_card_takes_at_least_what_it_took_before(card, monkeypatch, ram_gib):
    """Before: HIP's total (60% of RAM) less a fifth. No load that was allowed is refused now."""
    shared, hip = int(ram_gib * 0.8 * 2**30), int(ram_gib * 0.60393 * 2**30)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda *a, **k: {
            LUID: {"dedicated_memory_bytes": DEDICATED, "shared_memory_bytes": shared}
        },
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (hip, hip))
    now = dm._safe_device_budget_mib(dm.snapshot_device_memory(TARGET))
    monkeypatch.setenv(hw.WINDOWS_HIP_SHARED_CAP_ENV, "off")
    memory = dm.snapshot_device_memory(TARGET)
    assert memory.credit_basis is None
    assert now >= dm._safe_device_budget_mib(memory)


def test_a_default_picture_keeps_its_untiled_decode(card):
    """MiniMax-H3-Image at 2048x2048 finishes there with 67.7 GiB in use: the picture guard still leaves these PCs alone."""
    card.used = 60 * 1024 * MIB
    verdict = dm.image_activation_verdict(
        device_memory = dm.snapshot_device_memory(TARGET),
        width = 2048,
        height = 2048,
        family = "minimax-h3-image",
        vae_tile_side = 512,
    )
    assert verdict.action == dm.ACTIVATION_RUN
