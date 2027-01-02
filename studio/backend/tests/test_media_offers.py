# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which builds of a model a PC is offered, best first: Hub card, download window and lists all read this."""

import ast
import dataclasses
import platform
import re
import types
from pathlib import Path
from typing import Optional

import psutil
import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion, diffusion_families, diffusion_memory
from core.inference import diffusion_minimax_h3_image
from core.inference import diffusion_speed
from core.inference import media_catalog, media_offers, video, video_families, video_minimax_h3
from core.inference import diffusion_transformer_quant as tq
from core.inference.diffusion_device import DiffusionDeviceTarget
from test_video_routes import client as video_client  # noqa: F401

_CATALOG = (
    Path(__file__).resolve().parents[2]
    / "frontend/src/features/model-picker/components/model-selector/model-catalog.ts"
)
FAST, GGUF, FULL = media_offers.FAST_FP8, media_offers.GGUF, media_offers.FULL


def _target(backend, dtype = torch.bfloat16):
    device = backend if backend in ("cpu", "mps") else "cuda"
    return DiffusionDeviceTarget(
        device = device,
        dtype = dtype,
        backend = backend,
        vendor = None,
        supports_model_cpu_offload = device == "cuda",
        supports_default_torch_compile = backend == "cuda",
        supports_pinned_transfer = device == "cuda",
    )


def _in_8_bits(target):
    rows = media_offers.media_offers(target)
    return {model for row in rows if row["full_in_8_bits"] for model in row["models"]}


def _offers(target, **kwargs):
    return {
        model: (row["offers"], row["needs_card"])
        for row in media_offers.media_offers(target, **kwargs)
        for model in row["models"]
    }


@pytest.fixture(autouse = True)
def _diffusers_has_every_family(monkeypatch):
    monkeypatch.setattr(diffusion_families, "family_selectable", lambda _fam: True)
    media_offers._models.cache_clear()
    yield
    media_offers._models.cache_clear()


@pytest.fixture
def h3_plans(monkeypatch):
    """What the loads of both MiniMax-H3 models answer for the card."""

    def answer(image, clip):
        monkeypatch.setattr(diffusion_minimax_h3_image, "planned_dit_scheme", lambda *_a: image)
        monkeypatch.setattr(video, "_h3_load_schemes", lambda *_a, **_k: ("int8", clip))

    answer("int8", "int8")
    return answer


@pytest.fixture
def card(monkeypatch, h3_plans):
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: 64 * 1024)
    monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: 64 << 30)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(total = 64 << 30))

    def of(
        capability,
        dtype = torch.bfloat16,
        gib = 24,
    ):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: capability)
        memory = diffusion_memory.DeviceMemory(
            "cuda", "cuda", "discrete_vram", 1024, gib and gib * 1024
        )
        monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)
        monkeypatch.setattr(tq, "torchao_unavailable_reason", lambda: None)
        monkeypatch.setattr(tq, "is_stubbed", lambda _name: False)
        return _offers(_target("cuda", dtype))

    return of


def test_an_rtx_card_is_offered_fast_fp8_first_then_gguf_then_the_full_model(card):
    offers = card((8, 9))
    for model in (
        "qwen/qwen-image-2.1",
        "unsloth/qwen-image-2.1",
        "unsloth/qwen-image-2.1-gguf",
        "minimaxai/minimax-h3",
        "minimaxai/minimax-h3-image",
        "lightricks/ltx-2.5-diffusers",
        "unsloth/z-image-turbo",
        "black-forest-labs/flux-3-image-klein",
    ):
        assert offers[model] == ([FAST, GGUF, FULL], False), model
    assert offers["krea/krea-2-turbo"] == ([FAST, FULL], False)
    assert offers["wan-ai/wan2.1-t2v-14b-diffusers"] == ([FULL], False)


def test_only_a_build_that_fetches_8_bit_files_is_called_fast_fp8(card):
    offers = card((8, 9))
    converted = _in_8_bits(_target("cuda"))
    for model, order in {
        "qwen/qwen-image-edit-2511": [FULL, GGUF],
        "black-forest-labs/flux.2-klein-9b": [FULL, GGUF],
        "lightricks/ltx-2.3": [FULL, GGUF],
        "lightricks/ltx-2": [FULL, GGUF],
        "krea/krea-2-raw": [FULL],
    }.items():
        assert offers[model] == (order, False), model
        assert model in converted, model
    assert offers["stabilityai/sdxl-turbo"] == ([FULL], False)
    assert "stabilityai/sdxl-turbo" not in converted
    assert "qwen/qwen-image-2.1" not in converted


@pytest.mark.parametrize(
    "gib, order, in_8_bits",
    [(8, [FULL, GGUF], True), (24, [FAST, GGUF, FULL], False), (80, [FULL, GGUF], False)],
)
def test_wan_5b_follows_what_the_size_of_the_card_makes_auto_fetch(card, gib, order, in_8_bits):
    wan = "wan-ai/wan2.2-ti2v-5b-diffusers"
    assert card((8, 9), gib = gib)[wan] == (order, False)
    assert (wan in _in_8_bits(_target("cuda"))) is in_8_bits


@pytest.fixture
def system(monkeypatch):
    from utils.paths import path_utils
    def of(name):
        shown = types.SimpleNamespace(**vars(platform))
        shown.system = lambda: "Linux" if name == "WSL2" else name
        monkeypatch.setattr(video, "platform", shown)
        monkeypatch.setattr(video_minimax_h3, "platform", shown)
        monkeypatch.setattr(path_utils, "_is_wsl", lambda: name == "WSL2")

    return of


@pytest.fixture
def pc(monkeypatch, card, system):
    monkeypatch.setattr(diffusion, "sdpa_subquadratic_confirmed", lambda *_a: True)
    system("Linux")

    def of(
        gib,
        ram_gib,
        locks_part = True,
    ):
        ram = int(ram_gib * 1024 * 0.97)
        monkeypatch.setattr(
            psutil, "virtual_memory", lambda: types.SimpleNamespace(total = ram << 20)
        )
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram)
        monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: ram << 20)
        monkeypatch.setattr(
            diffusion_memory, "_partial_denoiser_pin_supported", lambda *_a: locks_part
        )
        return {model: order for model, (order, _) in card((8, 6), gib = gib).items()}

    return of


@pytest.mark.parametrize("gib, locks_part", [(8, True), (8, False), (12, True), (12, False)])
def test_little_ram_puts_the_gguf_before_a_build_that_is_read_from_the_disk_in_every_step(
    pc, gib, locks_part
):
    offers = pc(gib, 16, locks_part)
    for model in (
        "qwen/qwen-image-edit-2511",
        "qwen/qwen-image-layered",
        "black-forest-labs/flux.1-kontext-dev",
        "black-forest-labs/flux.2-klein-9b",
    ):
        assert offers[model] == [GGUF, FULL], model
    for model in ("qwen/qwen-image-2512", "qwen/qwen-image"):
        assert offers[model] == [GGUF, FAST, FULL], model
    for model in (
        "qwen/qwen-image-2.1",
        "tongyi-mai/z-image-turbo",
        "black-forest-labs/flux-3-image-klein",
        "black-forest-labs/flux.2-klein-4b",
    ):
        assert offers[model] == [FAST, GGUF, FULL], model
    # Its modulation layers, 6.5 of 15.2 GB, run once per picture but stay in RAM beside the streamed rest.
    first = FAST if gib == 12 else GGUF
    assert offers["black-forest-labs/flux.1-dev"][0] == first
    # No GGUF in the window: nothing to put first.
    assert offers["krea/krea-2-turbo"] == [FAST, FULL]


def test_the_16_bit_files_are_not_promised_8_bits_where_the_ram_cannot_hold_them(pc):
    pc(12, 16)
    assert "qwen/qwen-image-edit-2511" not in _in_8_bits(_target("cuda"))
    # A video load converts them into a file of its own and streams that.
    assert "lightricks/ltx-2.3" in _in_8_bits(_target("cuda"))
    pc(12, 64)
    assert "qwen/qwen-image-edit-2511" in _in_8_bits(_target("cuda"))


def test_converted_weights_that_stay_on_the_card_need_no_ram_to_stream_from(pc):
    model = "tongyi-mai/z-image"
    assert pc(8, 16)[model] == [GGUF, FULL]
    assert pc(24, 16)[model] == [FULL, GGUF]
    assert model in _in_8_bits(_target("cuda"))


H3 = "minimaxai/minimax-h3"


def _h3_load_refuses(monkeypatch, target):
    total = video_minimax_h3.h3_host_total_bytes()
    monkeypatch.setattr(video_minimax_h3, "h3_host_capacity_bytes", lambda *_a: total)
    monkeypatch.setattr(video, "resolve_diffusion_device_target", lambda *_a, **_k: target)
    try:
        video._h3_refuse_host_short_load(
            video_families.detect_video_family(H3), None, model_kind = "pipeline"
        )
    except RuntimeError as exc:
        assert "of system RAM" in str(exc)
        return True
    return False


@pytest.mark.parametrize(
    "name, cards_that_load_with_32_gb, least_card",
    [("Linux", {8, 10, 12, 16, 24, 32}, 8), ("WSL2", {24, 32}, 10), ("Windows", set(), 10)],
)
def test_h3_leads_with_the_gguf_where_its_int8_load_refuses_the_ram(
    pc, monkeypatch, system, name, cards_that_load_with_32_gb, least_card
):
    system(name)
    for ram_gib in (16, 24, 32, 48, 64):
        for gib in (6, 8, 10, 12, 16, 24, 32):
            order = pc(gib, ram_gib)[H3]
            loads = ram_gib > 32 or (ram_gib == 32 and gib in cards_that_load_with_32_gb)
            runs = loads and gib >= least_card
            assert order == ([FAST, GGUF, FULL] if runs else [GGUF, FAST, FULL]), (gib, ram_gib)
            assert _h3_load_refuses(monkeypatch, _target("cuda")) is not loads, (gib, ram_gib)


@pytest.mark.parametrize(
    "name, arch, gib, ram_gib, loads",
    [
        ("Linux", "gfx1102", 8, 16, False),
        ("Linux", "gfx1200", 8, 32, False),
        ("Linux", "gfx1200", 16, 24, False),
        ("Linux", "gfx1200", 16, 32, True),
        ("Linux", "gfx1100", 24, 32, False),
        ("Linux", "gfx1100", 24, 48, True),
        ("Linux", "gfx1102", 8, 64, None),
        ("Windows", "gfx1201", 16, 32, False),
        ("Windows", "gfx1201", 16, 48, True),
        # A chip that shares the RAM and holds the whole model there.
        ("Linux", "gfx1151", 48, 64, True),
    ],
)
def test_h3_on_a_radeon_leads_with_what_its_load_accepts(
    pc, monkeypatch, system, name, arch, gib, ram_gib, loads
):
    system(name)
    pc(gib, ram_gib)
    kind = "unified_memory" if arch == "gfx1151" else "discrete_vram"
    memory = diffusion_memory.DeviceMemory("rocm", "cuda", kind, 1024, gib * 1024)
    props = types.SimpleNamespace(total_memory = gib << 30, gcnArchName = f"{arch}:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_a: props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(diffusion_memory, "_torch_is_rocm", lambda *_a: True)
    monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)
    target = _target("rocm")
    first = _offers(target)[H3][0][0]
    assert first == (FAST if loads else GGUF)
    # None: it loads, and the card is too small for the usual clip.
    assert _h3_load_refuses(monkeypatch, target) is (loads is False)


def test_h3_offers_follow_the_price_of_a_clip_before_it_starts(monkeypatch, system):
    fits = video_minimax_h3.h3_card_renders_default_clip
    # RTX 3070, 8 GB, nothing beside it: 8.0 GB free, and "needs about 8.8 GB" where the decode does not stream.
    for name, renders in (("Linux", True), ("WSL2", False), ("Windows", False)):
        system(name)
        assert fits(8.0, 8.0) is renders
    assert fits(10.0, 9.7) and not fits(6.0, 5.4)
    system("Linux")
    assert not fits(6.0, 6.0) and not fits(8.0, 8.0, rocm = True) and fits(16.0, 16.0, rocm = True)


def test_the_h3_order_does_not_follow_what_other_programs_hold(pc, monkeypatch):
    def unread(*_a, **_k):
        raise AssertionError(
            "an offer shows no advice, so it must not read the cards and the engine"
        )

    monkeypatch.setattr(video_minimax_h3, "h3_gguf_host_advice", unread)
    monkeypatch.setattr(video_minimax_h3, "h3_host_capacity_bytes", lambda *_a: 4 << 30)
    monkeypatch.setattr(diffusion_memory, "staying_programs_mib", lambda: 14 * 1024)
    assert pc(16, 32)[H3][0] == FAST
    assert pc(16, 24)[H3][0] == GGUF


@pytest.mark.parametrize("locks_part", [True, False])
def test_h3_image_leads_with_the_gguf_where_no_layout_of_its_load_fits_the_ram(pc, locks_part):
    model = "minimaxai/minimax-h3-image"
    for gib in (8, 12):
        assert pc(gib, 16, locks_part)[model] == [GGUF, FAST, FULL]
        assert pc(gib, 32, locks_part)[model] == [FAST, GGUF, FULL]
    assert pc(16, 16, False)[model] == [GGUF, FAST, FULL]
    assert pc(24, 16, False)[model] == [FAST, GGUF, FULL]


def test_the_order_stays_where_the_ram_or_the_card_holds_the_first_build(pc):
    plenty = pc(12, 512)
    assert plenty["qwen/qwen-image-edit-2511"] == [FULL, GGUF]
    assert plenty["qwen/qwen-image-2512"] == [FAST, GGUF, FULL]
    assert pc(12, 128) == plenty
    changed = {model for model, order in pc(12, 32).items() if order != plenty[model]}
    assert {"qwen/qwen-image-edit-2511", "qwen/qwen-image-2512"} <= changed
    assert not changed & {
        "black-forest-labs/flux.1-kontext-dev",
        "black-forest-labs/flux.2-klein-9b",
        "lightricks/ltx-2.5-diffusers",
        "minimaxai/minimax-h3",
    }


@pytest.mark.parametrize("ram_gib", [16, 24])
def test_a_clip_model_that_is_streamed_from_the_disk_leads_with_the_gguf(pc, ram_gib):
    offers = pc(12, ram_gib)
    for model in ("lightricks/ltx-2.5-diffusers", "lightricks/ltx-2.3"):
        assert offers[model][0] == GGUF, model


def test_a_clip_model_converted_into_a_file_of_its_own_keeps_its_place(pc):
    # Measured with 13.5 GiB of RAM: Wan 2.2 5B streams its converted INT8 file and reads nothing in a step.
    assert pc(12, 14)["wan-ai/wan2.2-ti2v-5b-diffusers"][0] == FULL
    assert "lightricks/ltx-2.5" in pc(12, 32)
    assert pc(12, 32)["lightricks/ltx-2.5"][0] == FULL


def test_the_order_does_not_follow_the_free_ram_of_the_moment(pc, monkeypatch):
    before = pc(12, 16)
    for free in (500, 6000, 14000):
        monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda f = free: f)
        assert pc(12, 16) == before


def test_a_card_without_torchao_int8_keeps_it_where_auto_loads_our_int8_files(card):
    offers = card((7, 5), torch.float16)
    assert offers["qwen/qwen-image-2.1"] == ([FAST, GGUF, FULL], False)
    assert offers["wan-ai/wan2.2-t2v-a14b-diffusers"] == ([FAST, FULL], False)
    assert offers["qwen/qwen-image"] == ([FULL, GGUF], False)


@pytest.mark.parametrize("enough_ram", [True, False])
def test_an_fp16_card_reads_our_moss_int8_file_where_the_ram_holds_it(
    card, monkeypatch, enough_ram
):
    from core.inference import diffusion_fp16_hosted_int8 as hosted

    monkeypatch.setattr(
        hosted, "small_host_hosted_int8_reason", lambda *_a, **_k: "row" if enough_ram else None
    )
    offers = card((7, 5), torch.float16)
    order = [FAST, GGUF, FULL] if enough_ram else [FULL, GGUF]
    assert offers["openmoss-team/moss-image-sft"] == (order, False)
    assert offers["qwen/qwen-image"] == ([FULL, GGUF], False)


def test_a_gtx_10_leads_with_the_gguf(card, h3_plans):
    h3_plans("int8", None)
    offers = card((6, 1), torch.float16)
    assert offers["tongyi-mai/z-image-turbo"] == ([GGUF, FULL], False)
    rows = media_offers.media_offers(_target("cuda", torch.float16))
    weighed = {model for row in rows if row["weigh_engines"] for model in row["models"]}
    assert "tongyi-mai/z-image-turbo" in weighed
    assert not weighed & {"stabilityai/sdxl-turbo", "lightricks/ltx-2.5-diffusers"}
    assert offers["minimaxai/minimax-h3-image"] == ([GGUF, FAST, FULL], False)
    for clip in ("lightricks/ltx-2.5-diffusers", "minimaxai/minimax-h3"):
        assert offers[clip] == ([GGUF, FULL], False)
    assert offers["wan-ai/wan2.2-ti2v-5b-diffusers"] == ([GGUF, FULL], False)
    assert offers["stabilityai/sdxl-turbo"] == ([FULL], False)
    for capability in ((6, 0), (5, 2)):
        assert card(capability, torch.float16)["tongyi-mai/z-image-turbo"] == ([FULL, GGUF], False)


def test_a_card_that_runs_no_int8_keeps_the_order_it_had(card, h3_plans):
    h3_plans(None, None)
    offers = card((7, 0), torch.float16)
    assert offers["qwen/qwen-image-2.1"] == ([FULL, GGUF], False)
    assert not any(FAST in order for order, _ in offers.values())


def test_a_radeon_follows_what_auto_runs_on_it(monkeypatch, h3_plans):
    measured = {"qwen-image-2.1"}
    monkeypatch.setattr(
        tq, "rdna_auto_w8a8_reason", lambda _t, fam: "row" if fam in measured else None
    )
    h3_plans("int8", None)
    monkeypatch.setattr(video_minimax_h3, "h3_host_total_bytes", lambda: 64 << 30)
    offers = _offers(_target("rocm"))
    assert offers["qwen/qwen-image-2.1"] == ([FAST, GGUF, FULL], False)
    assert offers["qwen/qwen-image"] == ([FULL, GGUF], False)
    assert offers["minimaxai/minimax-h3-image"] == ([FAST, GGUF, FULL], False)
    assert offers["minimaxai/minimax-h3"] == ([FULL, GGUF], False)


@pytest.mark.parametrize("gib, order", [(24, [FAST, GGUF, FULL]), (128, [FULL, GGUF])])
def test_a_radeon_that_streams_a_video_model_fetches_our_int8_file(
    monkeypatch, h3_plans, gib, order
):
    memory = diffusion_memory.DeviceMemory("rocm", "cuda", "discrete_vram", 1024, gib * 1024)
    monkeypatch.setattr(diffusion_memory, "snapshot_device_memory", lambda _t: memory)
    monkeypatch.setattr(video, "_video_rocm_hosted_scheme", lambda *_a, **_k: "int8")
    assert _offers(_target("rocm"))["lightricks/ltx-2.5-diffusers"] == (order, False)


def test_an_arc_card_is_offered_only_the_h3_image_file_that_it_runs(monkeypatch):
    from core.inference.diffusion_device import diffusion_device_target_from_torch_device

    monkeypatch.delenv("UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE", raising = False)
    target = diffusion_device_target_from_torch_device("xpu", torch.bfloat16)
    assert diffusion_minimax_h3_image.h3_image_device_refusal(target.device)
    offers = _offers(target)
    assert offers["minimaxai/minimax-h3-image"] == ([GGUF], False)
    assert offers["qwen/qwen-image-2.1"] == ([FULL, GGUF], False)
    assert FULL in offers["minimaxai/minimax-h3"][0]
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_ALLOW_ANY_DEVICE", "1")
    assert FULL in _offers(target)["minimaxai/minimax-h3-image"][0]


def test_without_a_card_only_what_the_load_accepts_is_offered(monkeypatch):
    monkeypatch.delenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", raising = False)
    offers = _offers(_target("cpu", torch.float32))
    assert offers["qwen/qwen-image-2.1"] == ([GGUF], False)
    assert offers["krea/krea-2-turbo"] == ([], False)
    assert offers["alpha-vllm/lumina-image-2.0"] == ([FULL], False)
    # A clip takes hours there.
    assert offers["minimaxai/minimax-h3"] == ([GGUF], True)
    assert offers["lightricks/ltx-2.5-diffusers"] == ([GGUF], True)
    assert offers["wan-ai/wan2.2-ti2v-5b-diffusers"] == ([GGUF, FULL], True)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", "1")
    assert _offers(_target("cpu", torch.float32))["qwen/qwen-image-2.1"] == ([GGUF, FULL], False)


@pytest.mark.parametrize("host_gib, order", [(64, [GGUF, FULL]), (512, [FULL, GGUF])])
def test_h3_without_bf16_leads_with_what_fits_the_ram(card, h3_plans, monkeypatch, host_gib, order):
    h3_plans("int8", None)
    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: host_gib * 1024)
    assert card((7, 5), torch.float16)["minimaxai/minimax-h3"] == (order, False)


LTX, LTX_ONE_FILE = "lightricks/ltx-2.5-diffusers", "lightricks/ltx-2.5"


@pytest.fixture
def ltx_without_bf16(card, monkeypatch):
    """(offers, what Auto fetches, whether the load refuses) of an LTX-2.5 model on such a card."""
    from core.inference import diffusion_te_prequant

    def of(model, capability, ram_gib):
        def unasked(*_a, **_k):
            raise AssertionError("an offer must not ask the Hub")

        monkeypatch.setattr(diffusion_te_prequant, "te_prequant_sources_confirmed", unasked)
        rocm = capability is None
        monkeypatch.setattr(tq, "torch_is_rocm", lambda: rocm)
        monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: ram_gib * 1024)
        target = _target("rocm" if rocm else "cuda", torch.float16)
        card(capability or (0, 0), torch.float16, 16)
        offers = _offers(target)[model][0]

        monkeypatch.setattr(
            diffusion_te_prequant, "te_prequant_sources_confirmed", lambda *_a, **_k: True
        )
        monkeypatch.setattr(video, "resolve_diffusion_device_target", lambda *_a, **_k: target)
        family, fetched = video_families.detect_video_family(model), []
        video.VideoBackend()._video_planned_auto_denoiser_scheme(
            family,
            base = model,
            kind = "pipeline",
            transformer_quant = None,
            speed_mode = None,
            native_hosted = fetched,
        )
        try:
            video.assert_video_precision_available(
                family,
                model_kind = "single_file" if model == LTX_ONE_FILE else "pipeline",
                checkpoint_repo = model,
            )
        except RuntimeError as exc:
            assert "Not enough system RAM" in str(exc)
            return offers, fetched, True
        return offers, fetched, False

    return of


@pytest.mark.parametrize("ram_gib", [16, 32, 44, 52, 64, 96, 104, 128, 160])
@pytest.mark.parametrize("model", [LTX, LTX_ONE_FILE])
@pytest.mark.parametrize("capability", [(7, 5), (7, 0), (6, 0), (5, 2), None])
def test_ltx25_without_bf16_leads_with_what_its_load_accepts(
    ltx_without_bf16, capability, model, ram_gib
):
    offers, fetched, refused = ltx_without_bf16(model, capability, ram_gib)
    assert (FAST in offers) is (fetched == ["int8"])
    if refused:
        assert offers == [GGUF, FULL]
    elif ram_gib > 46:
        assert offers[0] == (FAST if fetched else FULL)


@pytest.mark.parametrize(
    "ram_gib, order",
    [
        (32, [GGUF, FULL]),
        # The load takes about 40 GB of it.
        (44, [GGUF, FAST, FULL]),
        (52, [FAST, GGUF, FULL]),
        (128, [FULL, GGUF]),
    ],
)
def test_ltx25_on_a_t4_by_the_ram(ltx_without_bf16, ram_gib, order):
    assert ltx_without_bf16(LTX, (7, 5), ram_gib)[0] == order


def test_the_16_bit_row_of_ltx25_is_refused_with_its_reason(
    ltx_without_bf16,
    video_client,
    monkeypatch,  # noqa: F811
):
    """As the download window asks for it: a 409 greys the row out, with this text."""
    assert ltx_without_bf16(LTX, (7, 5), 51) == ([FAST, GGUF, FULL], ["int8"], False)
    backend = video.VideoBackend()
    planned = {"entries": [], "total_bytes": 0}
    monkeypatch.setattr(backend, "download_plan", lambda *_a, **_k: planned)
    monkeypatch.setattr(video, "get_video_backend", lambda: backend)

    def plan(**precision):
        return video_client.post(
            "/api/inference/video/download-plan",
            json = {"model_path": LTX, "model_kind": "pipeline", **precision},
        )

    full = plan(transformer_quant = "none", text_encoder_quant = "none")
    assert full.status_code == 409 and "Not enough system RAM" in full.json()["detail"]
    assert plan().status_code == 200


@pytest.mark.parametrize(
    "vulkan, renders, needs_card", [(True, True, False), (True, False, True), (False, True, True)]
)
def test_h3_uses_a_vulkan_card_beside_cpu_pytorch(monkeypatch, vulkan, renders, needs_card):
    from core.inference import diffusion_engine_router

    monkeypatch.delenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", raising = False)
    monkeypatch.setattr(diffusion_engine_router, "image_gguf_vulkan_only", lambda _backend: vulkan)
    card = types.SimpleNamespace(renders = renders)
    monkeypatch.setattr(video, "_h3_vulkan_card", lambda: card)
    offers = _offers(_target("cpu", torch.float32))
    assert offers["minimaxai/minimax-h3"] == ([GGUF], needs_card)
    assert offers["lightricks/ltx-2.5-diffusers"] == ([GGUF], True)


def test_a_mac_is_offered_the_gguf_first():
    offers = _offers(_target("mps"))
    assert offers["qwen/qwen-image-2.1"] == ([GGUF, FULL], False)
    assert offers["minimaxai/minimax-h3"] == ([GGUF], False)
    assert offers["krea/krea-2-turbo"] == ([FULL], False)


def test_without_pytorch_only_the_native_engine_offers():
    offers = _offers(None)
    assert offers["qwen/qwen-image-2.1"] == ([GGUF], False)
    assert offers["alpha-vllm/lumina-image-2.0"] == ([], False)
    assert offers["minimaxai/minimax-h3"] == ([GGUF], True)
    assert _offers(None, native_gpu = True)["minimaxai/minimax-h3"] == ([GGUF], False)


def test_our_ggufs_that_no_list_shows_are_offered(pc):
    plenty, little = pc(12, 512), pc(12, 16)
    for base, gguf, order in (
        ("black-forest-labs/flux.2-dev", "flux.2-dev", [FAST, GGUF, FULL]),
        ("black-forest-labs/flux.2-klein-base-9b", "flux.2-klein-base-9b", [FULL, GGUF]),
        ("black-forest-labs/flux.2-klein-base-4b", "flux.2-klein-base-4b", [FULL, GGUF]),
        ("lightricks/ltx-2", "ltx-2", [FULL, GGUF]),
        # The load takes these bases only as a GGUF.
        ("qwen/qwen-image-edit", "qwen-image-edit", [GGUF]),
        ("qwen/qwen-image-edit-2509", "qwen-image-edit-2509", [GGUF]),
    ):
        assert plenty[base] == plenty[f"unsloth/{gguf}-gguf"] == order, base
        if "klein-base-4b" not in base:
            assert little[base][0] == GGUF, base
    listed = {repo.lower() for repo in media_catalog._IMAGE_GGUFS}
    listed |= {(fam.gguf_repo or "").lower() for fam in video_families._FAMILIES}
    assert not listed & {repo.lower() for repo in media_offers._UNLISTED_GGUFS}
    for repo in media_offers._UNLISTED_GGUFS:
        assert repo.lower() in plenty, repo


def test_a_full_model_that_the_load_refuses_is_not_offered():
    offers = _offers(_target("mps"))
    for model in media_offers._models():
        backend = video if model.video else diffusion
        known = (
            backend._is_trusted_video_repo if model.video else backend._is_trusted_diffusion_repo
        )
        assert known(model.base) or offers[model.base.lower()][0] == [GGUF], model.base


def test_the_native_engine_is_not_offered_the_ltx_2_gguf_that_it_refuses(monkeypatch):
    from core.inference import torch_free, video_sd_cpp

    monkeypatch.setattr(video_sd_cpp, "torch_absent", lambda: True)
    offers = _offers(None)
    for base in ("Lightricks/LTX-2", "Lightricks/LTX-2.3"):
        gguf = f"unsloth/{base.split('/')[1]}-GGUF"
        fam = video_families.detect_video_family(gguf)
        try:
            video_sd_cpp.refuse_without_torch(fam, "gguf", gguf)
            runs = [GGUF]
        except torch_free.TorchRequiredError:
            runs = []
        assert offers[base.lower()][0] == runs, base


def test_every_full_or_gguf_row_of_the_lists_has_an_answer():
    source = _CATALOG.read_text(encoding = "utf-8")
    source = source[
        source.index("export const IMAGE_CATALOG") : source.index("export const AUDIO_CATALOG")
    ]
    listed = re.findall(r"\b(?:bf16\w+|gguf)\(\s*\"([^\"]+)\"", source)
    known = _offers(_target("mps"))
    assert len(listed) > 40
    assert [repo for repo in listed if repo.lower() not in known] == []


def _main_function(name, namespace):
    source = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding = "utf-8")
    node = next(n for n in ast.parse(source).body if getattr(n, "name", None) == name)
    exec(ast.get_source_segment(source, node), namespace)  # noqa: S102
    return namespace[name]


def test_the_offers_are_not_known_until_this_pc_was_measured(monkeypatch):
    from core.inference import torch_free

    pending = [True]
    current = _main_function(
        "_current_media_offers",
        {
            "Optional": Optional,
            "_media_offers": [{"offers": [GGUF]}],
            "_media_capabilities_pending": lambda: pending[0],
            "_refresh_native_media_gpu": lambda: True,
        },
    )
    assert current() is None
    pending[0] = False
    assert current() == [{"offers": [GGUF]}]
    # The native engine needs no measurement of PyTorch.
    pending[0] = True
    monkeypatch.setattr(torch_free, "torch_absent", lambda: True)
    assert all(row["offers"] in ([GGUF], []) for row in current())


def test_the_h3_image_offer_is_worked_out_on_the_card_it_is_for(monkeypatch, card):
    import contextlib

    from core.inference import diffusion_device

    card((12, 0))
    on = []

    @contextlib.contextmanager
    def scope(ordinal):
        on.append(ordinal)
        yield
        on.pop()

    monkeypatch.setattr(diffusion_device, "diffusion_device_scope", scope)
    monkeypatch.setattr(
        diffusion_minimax_h3_image, "planned_dit_scheme", lambda *_a: "int8" if on == [1] else None
    )
    sized = []
    empty_card = media_offers._empty_card
    monkeypatch.setattr(
        media_offers,
        "_empty_card",
        lambda target: sized.append((target.ordinal, *on)) or empty_card(target),
    )
    for ordinal in (0, 1):
        target = dataclasses.replace(_target("cuda"), ordinal = ordinal)
        assert (_offers(target)["minimaxai/minimax-h3-image"][0][0] == FAST) is (ordinal == 1)
    assert sized and all(mine == current for mine, current in sized)


def test_offers_are_measured_as_a_plan(monkeypatch):
    from core.inference import media_plan

    seen = []
    monkeypatch.setattr(
        media_offers, "_order", lambda *_a: seen.append(media_plan._MEDIA_PLAN.get()) or []
    )
    media_offers.media_offers(_target("cpu"))
    assert seen and all(seen) and not media_plan._MEDIA_PLAN.get()
