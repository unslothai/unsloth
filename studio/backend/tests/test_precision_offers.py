# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion as image_mod
import core.inference.diffusion_device as device_mod
import core.inference.diffusion_precision as precision
import core.inference.diffusion_precision_offers as offers
import core.inference.diffusion_te_prequant as te_prequant
import core.inference.diffusion_transformer_quant as tq
import core.inference.gpu_arbiter as gpu_arbiter
import core.inference.video as video_mod
from core import _torchao_stub as stub
from core.inference import diffusion_families, video_families
from core.inference.diffusion_device import DiffusionDeviceTarget

from .test_video_routes import (  # noqa: F401 -- fixtures
    _healthy_diffusers,
    _nvfp4_not_rerouted,
    _pin_video_fetch_to_the_named_repo,
    client,
)

H3_VIDEO = "MiniMaxAI/MiniMax-H3"
TE_MODES = ("fp8", "fp8_dynamic", "int8", "nvfp4")

CARDS = {
    "rtx50": ("cuda", torch.bfloat16, (12, 0), False, True),
    "rtx30": ("cuda", torch.bfloat16, (8, 6), False, True),
    "rtx20": ("cuda", torch.float16, (7, 5), False, True),
    "no-torchao": ("cuda", torch.bfloat16, (12, 0), False, False),
    "rdna2": ("cuda", torch.float16, (10, 3), True, False),
    "amd": ("cuda", torch.bfloat16, (11, 0), True, True),
    "mac": ("mps", torch.bfloat16, (0, 0), False, True),
}


def _families(module, cls):
    table = next(
        v
        for v in vars(module).values()
        if isinstance(v, (tuple, list)) and v and isinstance(v[0], cls)
    )
    return {fam.name: fam for fam in table}


VIDEO = _families(video_families, video_families.VideoFamily)
IMAGE = _families(diffusion_families, diffusion_families.DiffusionFamily)


@pytest.fixture
def card(monkeypatch, healthy_diffusers):
    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", raising = False)

    def use(name):
        device, dtype, capability, rocm, torchao = CARDS[name]
        target = DiffusionDeviceTarget(
            device = device,
            dtype = dtype,
            backend = "rocm" if rocm else device,
            vendor = "amd" if rocm else "nvidia",
            supports_model_cpu_offload = device == "cuda",
            supports_default_torch_compile = False,
            supports_pinned_transfer = device == "cuda",
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: capability)
        for module in (stub, precision, tq):
            monkeypatch.setattr(module, "torch_is_rocm", lambda: rocm)
        for module in (precision, video_mod, image_mod):
            monkeypatch.setattr(module, "torchao_quantize_importable", lambda: torchao)
        monkeypatch.setattr(precision, "nvfp4_weight_only_importable", lambda: torchao)
        monkeypatch.setattr(te_prequant, "te_prequant_sources_confirmed", lambda *_a, **_k: True)
        for module in (device_mod, video_mod):
            monkeypatch.setattr(module, "resolve_diffusion_device_target", lambda **_k: target)
        for module in (video_mod, image_mod):
            monkeypatch.setattr(
                module, "diffusion_device_scope", lambda *_a: contextlib.nullcontext()
            )
            monkeypatch.setattr(module, "refuse_card_without_torch_kernels", lambda *_a, **_k: None)
        for name in (
            "_h3_refuse_host_short_load",
            "refuse_video_cpu_host_ram",
            "h3_fp16_host_shortfall",
            "ltx25_fp16_host_shortfall",
            "_refuse_fp16_host_ram",
        ):
            monkeypatch.setattr(video_mod, name, lambda *_a, **_k: None)
        monkeypatch.setattr(
            image_mod.DiffusionBackend, "_target_for_ordinal", lambda *_a, **_k: target
        )
        return target

    return use


def _ask(
    fam,
    mode,
    base = None,
):
    base = base or fam.base_repo
    try:
        if fam.name in VIDEO:
            video_mod.assert_video_precision_available(
                fam, model_kind = "pipeline", checkpoint_repo = base, text_encoder_quant = mode
            )
        else:
            image_mod.DiffusionBackend().assert_precision_available(
                fam, model_kind = "pipeline", repo_id = base, text_encoder_quant = mode
            )
    except RuntimeError as exc:
        return str(exc)
    return None


@pytest.mark.parametrize("name", CARDS)
def test_the_list_and_the_refusal_agree_for_every_model(card, name):
    target = card(name)
    for fam in (*VIDEO.values(), *IMAGE.values()):
        listed = offers.text_encoder_options(
            fam, model_kind = "pipeline", base = fam.base_repo, target = target
        )
        assert set(listed) == set(TE_MODES)
        for mode in TE_MODES:
            refused = _ask(fam, mode)
            if (
                listed[mode]
                and refused is None
                and mode == "int8"
                and precision.int8_te_becomes_fp8(fam.name)
            ):
                assert "runs FP8 (storage) instead" in listed[mode]
                continue
            assert bool(listed[mode]) == bool(refused), (
                name,
                fam.name,
                mode,
                listed[mode],
                refused,
            )


@pytest.mark.parametrize("name", CARDS)
def test_the_list_never_hides_what_a_load_of_another_copy_accepts(card, name):
    target = card(name)
    for fam in (*VIDEO.values(), *IMAGE.values()):
        listed = offers.text_encoder_options(
            fam, model_kind = "pipeline", base = "someone/fine-tune", target = target
        )
        for mode in TE_MODES:
            if listed[mode] and "runs FP8 (storage) instead" not in listed[mode]:
                assert _ask(fam, mode, base = "someone/fine-tune"), (fam.name, mode, listed[mode])


def test_rocm_fp16_offers_and_loads_qwen_turbo_fp8_storage(card):
    target = card("rdna2")
    fam = IMAGE["qwen-image-2.1"]
    base = "Qwen/Qwen-Image-2.1-Turbo"
    listed = offers.text_encoder_options(fam, model_kind = "pipeline", base = base, target = target)
    assert listed["fp8"] is None and _ask(fam, "fp8", base) is None
    assert listed["fp8_dynamic"] and listed["nvfp4"]
    assert listed["int8"] is None and _ask(fam, "int8", base) is None
    sources = te_prequant.te_prequant_sources_for_base(
        fam, base, te_quant_mode = "fp8", target = target
    )
    assert sources["text_encoder"].filename == "Qwen-Image-2.1-text_encoder-FP8.safetensors"


def test_rocm_fp16_storage_does_not_change_automatic_encoder_choices(card, monkeypatch):
    target = card("rdna2")
    fam = IMAGE["qwen-image-2.1"]
    monkeypatch.delenv(te_prequant.TE_INT8_FP16_ENV, raising = False)
    with te_prequant.fp16_te_pick_scope(False):
        assert not te_prequant.te_prequant_sources(
            fam, te_quant_mode = precision.AutoTeQuant("int8"), target = target
        )


def test_rocm_fp16_does_not_turn_int8_into_fp8_storage(card):
    target = card("rdna2")
    for fam in (IMAGE["flux.1"], IMAGE["sdxl"], VIDEO["wan2.2-ti2v-5b"]):
        listed = offers.text_encoder_options(fam, model_kind = "pipeline", target = target)
        assert listed["fp8"] is None and listed["int8"]
        assert _ask(fam, "fp8") is None and "bf16" in _ask(fam, "int8")


def test_wan_5b_fp8_storage_is_opt_in_on_fp16_rocm(card):
    target = card("rdna2")
    wan = VIDEO["wan2.2-ti2v-5b"]
    listed = offers.text_encoder_options(wan, model_kind = "pipeline", target = target)
    assert listed["fp8"] is None and _ask(wan, "fp8") is None
    for request in (None, "fp8"):
        mode, auto, dropped = video_mod.settle_video_te_quant(
            wan, request, base = wan.base_repo, speed_mode = None, target = target
        )
        sources = te_prequant.te_prequant_sources_for_base(
            wan, wan.base_repo, te_quant_mode = mode, target = target
        )
        if request is None:
            assert auto and dropped and not sources
        else:
            assert not auto and not dropped
            assert sources["text_encoder"].location == "unsloth/Wan2.2-TI2V-5B-FP8"
            assert sources["text_encoder"].filename == "Wan2.2-TI2V-5B-text_encoder-FP8.safetensors"


def test_rocm_fp16_card_keeps_fp32_video_families_out_of_fp8_storage(card):
    target = card("rdna2")
    fam = VIDEO["ltx-2"]
    listed = offers.text_encoder_options(fam, model_kind = "pipeline", target = target)
    assert "fp32" in listed["fp8"] and "fp32" in _ask(fam, "fp8")
    assert not te_prequant.te_prequant_sources(fam, te_quant_mode = "fp8", target = target)


def test_a_wan_fine_tune_on_a_mac_is_refused_before_its_download(card):
    card("mac")
    wan = VIDEO["wan2.2-ti2v-5b"]
    assert _ask(wan, "int8") is None
    assert "not to this copy of the model" in _ask(wan, "int8", base = "someone/fine-tune")


@pytest.mark.parametrize("name", ["minimax-h3", "minimax-h3-image"])
def test_a_minimax_h3_gguf_is_not_said_to_run_fp8_for_int8(card, name):
    fam = VIDEO.get(name) or IMAGE[name]
    for target in (None, card("rtx50")):
        listed = offers.text_encoder_options(fam, model_kind = "gguf", target = target)
        assert not any(listed.values())


def test_the_list_judges_the_card_the_model_is_on(card, monkeypatch):
    target = card("rtx50")
    current = [0]

    @contextlib.contextmanager
    def scope(ordinal):
        before, current[0] = current[0], ordinal if ordinal is not None else current[0]
        try:
            yield
        finally:
            current[0] = before

    monkeypatch.setattr(device_mod, "diffusion_device_scope", scope)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *_a, **_k: [(8, 6), (8, 9)][current[0]]
    )
    ask = lambda ordinal: offers.text_encoder_options_on_card(
        VIDEO["wan2.2-ti2v-5b"], ordinal, model_kind = "pipeline", target = target
    )["fp8_dynamic"]
    assert ask(0) and ask(1) is None


@pytest.mark.parametrize("name", ["minimax-h3", "minimax-h3-image"])
@pytest.mark.parametrize("card_name", CARDS)
def test_minimax_h3_takes_only_its_int8_encoder_on_every_card(card, name, card_name):
    card(card_name)
    fam = VIDEO.get(name) or IMAGE[name]
    assert _ask(fam, "int8") is None
    for unset in (None, "auto", "none"):
        assert _ask(fam, unset) is None
    for mode in ("fp8", "fp8_dynamic", "nvfp4"):
        refused = _ask(fam, mode)
        # The page finds precision refusals by this phrase.
        assert "could not be used" in refused
        assert (
            "text encoder, only INT8" in refused and "INT8 or leave it unset (Default)" in refused
        )


def test_the_int8_encoder_is_not_offered_for_a_model_made_from_minimax_h3(card):
    target = card("rtx50")
    fam = VIDEO["minimax-h3"]
    refused = _ask(fam, "int8", base = "someone/MiniMax-H3-anime")
    assert "belongs to MiniMaxAI/MiniMax-H3" in refused
    listed = offers.text_encoder_options(
        fam, model_kind = "pipeline", base = "/home/me/h3-anime", target = target
    )
    assert all(listed.values()) and "/home/me" not in str(listed)


def test_hidream_is_refused_before_the_download_when_one_encoder_has_no_such_form(card):
    card("rtx50")
    for mode in ("fp8_dynamic", "nvfp4"):
        assert "mixed precisions" in _ask(IMAGE["hidream-i1"], mode)
    for mode in ("fp8", "int8"):
        assert _ask(IMAGE["hidream-i1"], mode) is None


def test_the_opt_in_fallback_still_loads_the_full_encoder(card, monkeypatch):
    target = card("rtx50")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_ALLOW_PRECISION_FALLBACK", "1")
    h3 = VIDEO["minimax-h3"]
    assert _ask(h3, "fp8") is None
    listed = offers.text_encoder_options(h3, model_kind = "pipeline", target = target)
    assert listed == dict.fromkeys(TE_MODES)
    assert _transformer(h3, target)["mxfp8"] is None


def test_the_list_needs_no_card_no_hub_and_no_torchao_import(card, monkeypatch):
    target = card("rtx50")

    def never(*_a, **_k):
        raise AssertionError("the list must not ask this")

    never.cache_info = lambda: (0, 0, 1, 0)
    monkeypatch.setattr(precision, "torchao_quantize_importable", never)
    monkeypatch.setattr(precision, "nvfp4_weight_only_importable", never)
    monkeypatch.setattr(te_prequant, "te_prequant_sources_confirmed", never)
    seen = []
    monkeypatch.setattr("importlib.util.find_spec", lambda name: seen.append(name) or object())
    listed = offers.text_encoder_options(
        VIDEO["wan2.2-ti2v-5b"], model_kind = "pipeline", target = target
    )
    assert listed == dict.fromkeys(TE_MODES) and "torchao" in seen
    h3 = offers.text_encoder_options(VIDEO["minimax-h3"], model_kind = "pipeline", target = None)
    assert h3["int8"] is None and h3["fp8"]
    assert offers.text_encoder_options(None, model_kind = "pipeline") is None


def test_the_lists_import_no_media_library():
    """The plan route asks on the event loop."""
    code = """
import sys, torch
from core.inference import diffusion_families, video_families
from core.inference import diffusion_precision_offers as offers
from core.inference.diffusion_device import diffusion_device_target_from_torch_device
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
target = diffusion_device_target_from_torch_device("cuda", torch.bfloat16)
before = set(sys.modules)
for module in (video_families, diffusion_families):
    for fam in next(v for v in vars(module).values() if isinstance(v, tuple) and v and hasattr(v[0], "base_repo")):
        offers.text_encoder_options(fam, model_kind = "pipeline", base = fam.base_repo, target = target)
        for scheme in ("int8", "fp8", "mxfp8"):
            offers.transformer_refusal(fam, scheme, model_kind = "pipeline", base = fam.base_repo, target = target)
print("NEW", sorted({"torchao", "diffusers", "transformers"} & (set(sys.modules) - before)), torch.cuda.is_initialized())
"""
    root = Path(offers.__file__).parents[2]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd = root, capture_output = True, text = True, timeout = 300
    )
    assert "NEW [] False" in done.stdout, done.stdout + done.stderr


def test_the_h3_image_schemes_are_its_loaders():
    from core.inference.diffusion_minimax_h3_image import QUANT_SCHEMES
    assert offers.H3_IMAGE_SCHEMES == QUANT_SCHEMES


def _transformer(
    fam,
    target,
    task = None,
):
    return tq.plan_precision_options(
        fam.name,
        model_kind = "pipeline",
        repo_id = fam.base_repo,
        base_repo = None,
        gpu_ordinal = None,
        target = target,
        refusal = lambda scheme: offers.transformer_refusal(
            fam,
            scheme,
            model_kind = "pipeline",
            base = fam.base_repo,
            task = task,
            target = target,
        ),
    )


def test_the_transformer_list_names_what_a_model_or_a_kind_of_card_cannot_take(card):
    target = card("rtx50")
    for task in ("fl2va", "ref2va"):
        h3 = _transformer(VIDEO["minimax-h3"], target, task)
        assert h3["int8"] is None and h3["fp8"] is None
        assert "only INT8 and FP8 are published" in h3["nvfp4"] and h3["mxfp8"]
    image = _transformer(IMAGE["minimax-h3-image"], target)
    assert image["int8"] is None and image["fp8"] is None and image["nvfp4"] and image["mxfp8"]
    assert all("unet" in reason for reason in _transformer(IMAGE["sdxl"], target).values())
    assert not any(_transformer(IMAGE["flux.1"], target).values())
    amd = _transformer(IMAGE["flux.1"], card("amd"))
    assert amd["int8"] is None and amd["fp8"] is None and amd["nvfp4"] and amd["mxfp8"]
    mac = _transformer(VIDEO["wan2.2-ti2v-5b"], card("mac"))
    assert mac["int8"] is None and mac["fp8"] and mac["mxfp8"]


@pytest.mark.parametrize("name", CARDS)
def test_the_transformer_list_never_hides_what_a_load_accepts(card, monkeypatch, name):
    target = card(name)
    monkeypatch.setattr(tq, "_scheme_supported", lambda *_a, **_k: True)
    for fam in (*VIDEO.values(), *IMAGE.values()):
        if getattr(fam, "modular_workflow", None):
            continue
        for scheme, reason in _transformer(fam, target).items():
            if reason is None:
                continue
            with pytest.raises(RuntimeError):
                if fam.name in VIDEO:
                    video_mod.assert_video_precision_available(
                        fam,
                        model_kind = "pipeline",
                        checkpoint_repo = fam.base_repo,
                        transformer_quant = scheme,
                    )
                else:
                    image_mod.DiffusionBackend().assert_precision_available(
                        fam, model_kind = "pipeline", repo_id = fam.base_repo, transformer_quant = scheme
                    )


@pytest.mark.parametrize("mode", ["fp8", "fp8_dynamic", "nvfp4"])
def test_the_video_routes_refuse_before_the_chat_model_goes(client, card, monkeypatch, mode):  # noqa: F811
    card("rtx50")
    _nvfp4_not_rerouted(monkeypatch)
    backend = video_mod.get_video_backend()
    monkeypatch.setattr(
        backend,
        "validate_load_request",
        video_mod.VideoBackend().validate_load_request,
        raising = False,
    )
    planned, unloaded = [], []
    monkeypatch.setattr(
        backend,
        "download_plan",
        lambda *_a, **k: planned.append(k) or {"entries": [], "total_bytes": 0},
        raising = False,
    )
    monkeypatch.setitem(
        gpu_arbiter._EVICTORS, gpu_arbiter.CHAT, lambda *_a, **_k: unloaded.append(1)
    )
    monkeypatch.setattr(gpu_arbiter, "_owner", gpu_arbiter.CHAT)
    body = {"model_path": H3_VIDEO, "model_kind": "pipeline", "h3_task": "fl2va"}

    answer = client.post("/api/inference/video/download-plan", json = body)
    assert answer.status_code == 200, answer.text
    listed = answer.json()["text_encoder_options"]
    assert listed["int8"] is None and "text encoder, only INT8" in listed[mode]
    assert answer.json()["precision_options"]["mxfp8"]

    planned.clear()
    for path in ("download-plan", "load"):
        answer = client.post(
            f"/api/inference/video/{path}", json = {**body, "text_encoder_quant": mode}
        )
        assert answer.status_code == 409, answer.text
        assert listed[mode] in answer.json()["detail"]
    assert not planned and not unloaded
