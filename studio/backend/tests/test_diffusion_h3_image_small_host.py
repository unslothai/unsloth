# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

import core.inference.diffusion_minimax_h3_image as h3i
from core.inference import diffusion_memory

INT8 = {"dit_gb": 21.9, "te_gb": 27.2, "inflight": 2}
RTX4080_30GIB = {"vram_gb": 16.3, "host_gb": 28.5}


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "UNSLOTH_H3_IMAGE_TE_MAPPED",
        "UNSLOTH_H3_IMAGE_PLACEMENT",
        "UNSLOTH_H3_IMAGE_PARK",
    ):
        monkeypatch.delenv(name, raising = False)


def _dit_host(plan) -> float:
    return (
        plan.block_gb * (50 - plan.dit_resident_blocks)
        + (h3i.DIT_REFINER_GB if plan.parked else 0.0)
        + (plan.vae_gb if plan.vae_parked else 0.0)
    )


def test_a_30gib_host_was_refused_with_the_whole_encoder_counted():
    with pytest.raises(RuntimeError, match = r"text encoder while it loads"):
        h3i.plan_placement(**RTX4080_30GIB, **INT8)


def test_a_30gib_host_loads_with_the_mapped_int8_encoder():
    plan = h3i.plan_placement(**RTX4080_30GIB, **INT8, te_mapped = True)
    assert plan.placement == h3i.PLACE_STREAM
    assert plan.te_mapped and not plan.te_kept_on_host
    dit_host = _dit_host(plan)
    assert 14.0 < dit_host < 15.5
    assert plan.host_need_gb == pytest.approx(dit_host + h3i.TE_MAPPED_HOST_GB + 4.0)
    assert dit_host + h3i.TE_MAPPED_HOST_GB + 1.0 <= RTX4080_30GIB["host_gb"]
    assert h3i.pins_replace_counted(plan)
    assert any("streams from its file mapping" in r for r in plan.reasons)
    assert plan.as_dict()["te_mapped"] is True


def test_an_input_image_past_the_free_ram_names_the_cause(monkeypatch):
    from types import SimpleNamespace

    from routes import inference as routes

    monkeypatch.setattr(h3i, "_host_available_gb", lambda: None)
    # RTX 5070 Ti: at 19.0 GB the model loads, and one input image needs three more blocks in system memory.
    plan = h3i.plan_placement(
        vram_gb = 16.36, host_gb = 19.0, h2d_gib_s = 26.5, block_tops = 218.0, te_mapped = True, **INT8
    )
    pipe = SimpleNamespace(
        _unsloth_h3_plan = plan,
        _unsloth_h3_streamers = [SimpleNamespace(_unsloth_role = "transformer")],
        text_encoder = None,
    )
    assert h3i.MiniMaxH3ImagePipeline._fit_render(pipe, 2048, 2048, 0) == {
        "resident": plan.dit_resident_blocks
    }
    with pytest.raises(RuntimeError) as err:
        h3i.MiniMaxH3ImagePipeline._fit_render(pipe, 2048, 2048, 1)
    detail = routes._generate_failure_detail(str(err.value))
    assert "more system memory than is free" in detail and "fewer input images" in detail


def test_a_12gb_card_on_the_rented_3060_box_loads_too():
    # section 6 of the C8 report: 26.9 GB available
    with pytest.raises(RuntimeError, match = "free system memory"):
        h3i.plan_placement(vram_gb = 12.4, host_gb = 26.9, **INT8)
    plan = h3i.plan_placement(vram_gb = 12.4, host_gb = 26.9, **INT8, te_mapped = True)
    assert plan.te_mapped and plan.placement == h3i.PLACE_STREAM


def test_below_the_mapped_peak_it_still_refuses_with_the_mapped_numbers():
    probe = h3i.plan_placement(vram_gb = 16.3, host_gb = 200.0, **INT8)
    dit_host = _dit_host(probe)
    host = dit_host + h3i.TE_MAPPED_HOST_GB + 0.9
    with pytest.raises(
        RuntimeError, match = r"dense pieces \(its int8 layers stream from the file\)"
    ):
        h3i.plan_placement(vram_gb = 16.3, host_gb = host, **INT8, te_mapped = True, park = False)
    assert h3i.plan_placement(vram_gb = 16.3, host_gb = host + 0.2, **INT8, te_mapped = True).te_mapped


@pytest.mark.parametrize("vram", [8.0, 12.4, 16.3, 23.46, 41.96, 80.0])
@pytest.mark.parametrize("host", [46.0, 50.7, 60.0, 86.0, 128.0, 342.0])
@pytest.mark.parametrize("park", [None, True, False])
def test_hosts_that_keep_the_encoder_plan_exactly_as_before(vram, host, park):
    args = dict(vram_gb = vram, host_gb = host, park = park, **INT8)
    try:
        before = h3i.plan_placement(**args)
    except RuntimeError:
        # refused before (a whole encoder beside the DiT blocks): now the mapped tier or the same refusal
        try:
            assert h3i.plan_placement(**args, te_mapped = True).te_mapped
        except RuntimeError as exc:
            assert "free" in str(exc)
        return
    after = h3i.plan_placement(**args, te_mapped = True)
    if not before.te_kept_on_host:
        assert after.te_mapped and not after.te_kept_on_host
        assert after.placement == before.placement
        assert after.host_need_gb < before.host_need_gb
        assert h3i.pins_replace_counted(after)
        return
    assert after.as_dict() == before.as_dict()
    assert not after.te_mapped
    assert h3i.pin_room_bytes(after) == h3i.pin_room_bytes(before)
    assert h3i.pins_replace_counted(after) == h3i.pins_replace_counted(before)


def test_the_kept_threshold_is_unchanged():
    probe = h3i.plan_placement(vram_gb = 16.3, host_gb = 200.0, **INT8)
    kept_at = _dit_host(probe) + 27.2 + 4.0
    assert h3i.plan_placement(vram_gb = 16.3, host_gb = kept_at, **INT8, te_mapped = True).te_kept_on_host
    below = h3i.plan_placement(vram_gb = 16.3, host_gb = kept_at - 0.1, **INT8, te_mapped = True)
    assert below.te_mapped and not below.te_kept_on_host


def test_te_mapped_only_for_the_hosted_int8_file(monkeypatch):
    assert h3i.te_mapped_for("int8", supplied = False, local_encoder = False)
    assert not h3i.te_mapped_for(None, supplied = False, local_encoder = False)
    assert not h3i.te_mapped_for("int8", supplied = True, local_encoder = False)
    assert not h3i.te_mapped_for("int8", supplied = False, local_encoder = True)
    monkeypatch.setenv(h3i.TE_MAPPED_ENV, "0")
    assert not h3i.te_mapped_for("int8", supplied = False, local_encoder = False)


def test_a_bf16_replan_never_keeps_the_mapped_accounting():
    args = dict(RTX4080_30GIB, width = 2048, height = 2048, inflight = 2, dit_gb = 21.9, te_mapped = True)
    plan = h3i.plan_placement(te_gb = 27.2, **args)
    assert plan.te_mapped
    with pytest.raises(RuntimeError, match = "free system memory"):
        h3i.replan_for_encoder(plan, h3i.H3_IMAGE_TE_BF16_READ_GB, args)


def test_demotion_counts_the_mapped_share(monkeypatch):
    monkeypatch.setattr(h3i, "_host_available_gb", lambda: None)
    plan = h3i.plan_placement(**RTX4080_30GIB, **INT8, te_mapped = True)
    assert h3i.demotion_host_refusal(plan, 2, encoder_loaded = False) is None
    refusal = h3i.demotion_host_refusal(plan, 30, encoder_loaded = False)
    assert refusal is not None and f"{h3i.TE_MAPPED_HOST_GB:.1f} GB text encoder" in refusal
    monkeypatch.setattr(h3i, "_host_available_gb", lambda: 4.0)
    refusal = h3i.demotion_host_refusal(plan, 2, encoder_loaded = False)
    assert refusal is not None and f"plus the {h3i.TE_MAPPED_HOST_GB:.1f} GB" in refusal


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason = "needs /proc/self/maps")
def test_file_mapped_bytes_sees_safetensors_views(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "w.safetensors"
    save_file({"a": torch.randn(256, 256, dtype = torch.bfloat16), "b": torch.randn(64)}, str(path))
    mapped_module = torch.nn.Module()
    with safe_open(str(path), framework = "pt", device = "cpu") as fh:
        for key in fh.keys():
            mapped_module.register_buffer(key, fh.get_tensor(key))
    mapped, total = h3i.file_mapped_bytes(mapped_module)
    assert total == 256 * 256 * 2 + 64 * 4 and mapped == total
    copied = torch.nn.Linear(64, 64)
    assert h3i.file_mapped_bytes(copied) == (0, (64 * 64 + 64) * 4)


@pytest.fixture
def computer(monkeypatch):
    from core.inference.diffusion_transformer_quant import normalize_transformer_quant

    monkeypatch.setattr(
        h3i,
        "planned_dit_scheme",
        lambda dit, *_a: "int8" if (dit or "auto") == "auto" else normalize_transformer_quant(dit),
    )

    def of(
        card_gib,
        ram_gib,
        kind = "discrete_vram",
    ):
        memory = diffusion_memory.DeviceMemory("cuda", "cuda", kind, 1024, card_gib * 1024)
        monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_gib * 1024)
        return SimpleNamespace(device = "cuda", backend = "cuda")

    return of


@pytest.mark.parametrize("card_gib", [8, 12])
def test_a_16_gb_pc_is_told_before_the_download_that_no_layout_fits(computer, card_gib):
    refusal = h3i.ram_refusal(computer(card_gib, 16))
    assert "this computer has 16.0 GB. Choose the GGUF instead." in refusal
    assert h3i.ram_refusal(computer(card_gib, 32)) is None
    assert h3i.ram_refusal(computer(card_gib, 16, "unified_memory")) is None


def test_the_ram_that_the_system_holds_is_not_promised_to_the_load(computer, monkeypatch):
    target = computer(16, 16)
    said = h3i.ram_refusal(target)
    assert (
        "this computer has 16.0 GB, of which the system and other programs leave 13.0 GB. Choose the GGUF"
        in said
    )
    free = SimpleNamespace(mib = 12 * 1024)
    monkeypatch.setattr(diffusion_memory, "_allocatable_host_memory_mib", lambda *_a: free.mib)
    assert h3i.ram_refusal(target, reclaimable_host_mib = 0) == said
    # A PC that runs nothing else, and one where the loaded model makes the room: the load itself would say yes.
    assert h3i.ram_refusal(target, reclaimable_host_mib = 3 * 1024) is None
    free.mib = 15 * 1024
    assert h3i.ram_refusal(target, reclaimable_host_mib = 0) is None
    assert h3i.ram_refusal(target) == said
    for card_gib, ram_gib in ((24, 16), (16, 24), (12, 24), (8, 32)):
        assert h3i.ram_refusal(computer(card_gib, ram_gib)) is None, (card_gib, ram_gib)


def test_the_load_takes_a_layout_that_fits_the_free_ram():
    card = {"vram_gb": 24.7, "te_mapped": True, **INT8}
    roomy = h3i.plan_placement(host_gb = 32.0, **card)
    need = _dit_host(roomy) + h3i.TE_MAPPED_HOST_GB + 1.0
    assert h3i.plan_placement(host_gb = need + 0.01, **card).layout == roomy.layout
    tight = h3i.plan_placement(host_gb = need - 0.1, **card)
    assert tight.layout != roomy.layout and any("GB of RAM" in why for why in tight.reasons)
    assert _dit_host(tight) + h3i.TE_MAPPED_HOST_GB + 1.0 <= need - 0.1
    # The layout that was asked for stays.
    with pytest.raises(h3i.HostRamShort):
        h3i.plan_placement(host_gb = need - 0.1, park = False, **card)


def test_the_16_bit_build_is_refused_where_8_bits_load(computer):
    target = computer(12, 32)
    refusal = h3i.ram_refusal(target, transformer_quant = "none", text_encoder_quant = "none")
    assert "Set Precision to Auto and Text encoder precision to Default." in refusal
    assert h3i.ram_refusal(computer(12, 128), transformer_quant = "none") is None


@pytest.mark.parametrize("vram_gb", [6.4, 8.6, 10.7, 12.9, 17.2, 25.8, 34.4, 51.5])
def test_the_refusal_is_the_loads_own_for_every_link_speed(computer, vram_gb):
    refused = 0
    for ram_gib in range(8, 49, 2):
        target = computer(vram_gb * 1e9 / 2**30, ram_gib)
        said = h3i.ram_refusal(target) is not None
        loads = []
        for h2d, tops in ((None, None), (3.0, 60.0), (12.0, 60.0), (26.0, 400.0)):
            for park in (None, True, False):
                try:
                    h3i.plan_placement(
                        vram_gb = vram_gb,
                        host_gb = (ram_gib - 3) * 2**30 / 1e9,
                        h2d_gib_s = h2d,
                        block_tops = tops,
                        te_mapped = True,
                        park = park,
                        **INT8,
                    )
                    loads.append(True)
                except RuntimeError:
                    loads.append(False)
        assert said is not any(loads), (vram_gb, ram_gib)
        refused += said
    assert refused or vram_gb > 25
