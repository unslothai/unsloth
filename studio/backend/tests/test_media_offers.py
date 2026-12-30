# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which builds of a model a PC is offered, best first: Hub card, download window and lists all read this."""

import ast
import re
import types
from pathlib import Path
from typing import Optional

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_families, diffusion_minimax_h3_image, diffusion_speed
from core.inference import media_offers, video
from core.inference import diffusion_transformer_quant as tq

_CATALOG = (
    Path(__file__).resolve().parents[2]
    / "frontend/src/features/model-picker/components/model-selector/model-catalog.ts"
)
FAST, GGUF, FULL = media_offers.FAST_FP8, media_offers.GGUF, media_offers.FULL


def _target(backend, dtype = torch.bfloat16):
    device = backend if backend in ("cpu", "mps") else "cuda"
    return types.SimpleNamespace(
        device = device,
        torch_device = device,
        backend = backend,
        dtype = dtype,
        ordinal = None,
        supports_default_torch_compile = backend == "cuda",
    )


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
        monkeypatch.setattr(video, "_h3_load_schemes", lambda *_a: ("int8", clip))

    answer("int8", "int8")
    return answer


@pytest.fixture
def card(monkeypatch, h3_plans):
    monkeypatch.setattr(diffusion_speed, "torch_compile_runtime_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def of(capability, dtype = torch.bfloat16):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: capability)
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


def test_a_card_that_runs_no_int8_keeps_the_order_it_had(card, h3_plans):
    h3_plans(None, None)
    offers = card((6, 1), torch.float16)
    assert offers["qwen/qwen-image-2.1"] == ([FULL, GGUF], False)
    assert not any(FAST in order for order, _ in offers.values())


def test_a_radeon_follows_what_auto_runs_on_it(monkeypatch, h3_plans):
    measured = {"qwen-image-2.1"}
    monkeypatch.setattr(
        tq, "rdna_auto_w8a8_reason", lambda _t, fam: "row" if fam in measured else None
    )
    h3_plans("int8", None)
    offers = _offers(_target("rocm"))
    assert offers["qwen/qwen-image-2.1"] == ([FAST, GGUF, FULL], False)
    assert offers["qwen/qwen-image"] == ([FULL, GGUF], False)
    assert offers["minimaxai/minimax-h3-image"] == ([FAST, GGUF, FULL], False)
    assert offers["minimaxai/minimax-h3"] == ([FULL, GGUF], False)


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
    from core.inference import diffusion_memory

    monkeypatch.setattr(diffusion_memory, "_host_ram_capacity_mib", lambda: host_gib * 1024)
    assert card((7, 5), torch.float16)["minimaxai/minimax-h3"] == (order, False)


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
    targets = {ordinal: _target("cuda") for ordinal in (0, 1)}
    for ordinal, target in targets.items():
        target.ordinal = ordinal
        assert (_offers(target)["minimaxai/minimax-h3-image"][0][0] == FAST) is (ordinal == 1)
