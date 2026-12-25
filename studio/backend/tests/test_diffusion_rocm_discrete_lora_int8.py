# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA on a discrete Radeon card whose 16-bit model does not fit: AUTO keeps INT8, as it does without the LoRA."""

from __future__ import annotations

import sys
import types

import pytest

from core.inference import diffusion as d
from core.inference.diffusion_auto_policy import family_bf16_components_gb
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_memory import DeviceMemory

from . import test_diffusion_backend as tb

fake_runtime = tb.fake_runtime

LORA = [("someone/style", 0.8)]
SAVED = (("style", "/adapters/style.safetensors", 0.8),)
RX9060XT = ("gfx1200", 16_304)
RX9070 = ("gfx1201", 16_304)
R9700 = ("gfx1201", 32_624)
ZIMAGE = "Tongyi-MAI/Z-Image-Turbo"
KLEIN = "black-forest-labs/flux-3-image-klein"
KLEIN_BASE = "black-forest-labs/flux-3-image-klein-base"
KREA = "krea/Krea-2-Turbo"


STRIX = ("gfx1151", 98_304)
STREAMS = [
    (KLEIN, RX9060XT),
    (KLEIN, RX9070),
    (KLEIN_BASE, RX9060XT),
    (KREA, R9700),
]


@pytest.fixture
def load(fake_runtime, monkeypatch, tmp_path):
    """``load_pipeline`` as a Radeon PC runs it: real choice of precision, real planner, stand-in weights."""
    from core.inference import diffusion_layer_split_plan as lsp
    from core.inference import diffusion_rocm_compile as rc
    from core.inference import rocm_bf16

    fake = sys.modules["diffusers"]
    for name in ("Krea2Pipeline", "Flux3ModularPipeline", "Flux3DistilledModularPipeline"):
        setattr(fake, name, tb._FakePipeline)
    for name in ("Krea2Transformer2DModel", "Flux3Transformer2DModel"):
        setattr(fake, name, tb._FakeTransformer)

    def files(repo):
        """The released files with their real sizes and no content."""
        root = tmp_path / repo.replace("/", "--")
        tb._write_pipeline(
            root,
            text_encoder = ["transformers", "Qwen3Model"],
            vae = ["diffusers", "AutoencoderKL"],
        )
        sizes = family_bf16_components_gb(detect_family(repo), repo)
        for part, gb in zip(("transformer", "text_encoder", "vae"), sizes):
            (root / part).mkdir(exist_ok = True)
            name = "model" if part == "text_encoder" else "diffusion_pytorch_model"
            with open(root / part / f"{name}.safetensors", "wb") as fh:
                tb.extend_sparse(fh, int(gb * 1000**3))
        return root

    def run(
        repo,
        card,
        loras = None,
        **kwargs,
    ):
        arch, total = card
        unified = card is STRIX
        backend = d.DiffusionBackend()
        quantised = tb._stub_rdna_w8a8_host(backend, monkeypatch)
        torch = sys.modules["torch"]
        props = types.SimpleNamespace(gcnArchName = arch, total_memory = total << 20)
        torch.cuda.get_device_properties = lambda index = None: props
        torch.cuda.current_device = lambda: 0
        target = types.SimpleNamespace(
            device = "cuda",
            backend = "rocm",
            vendor = "amd",
            dtype = torch.bfloat16,
            ordinal = 0,
            torch_device = "cuda:0",
            is_cuda_torch_device = True,
            supports_model_cpu_offload = True,
            supports_default_torch_compile = True,
            supports_pinned_transfer = True,
        )
        kind = "unified_memory" if unified else "discrete_vram"
        memory = DeviceMemory("rocm", "cuda", kind, total - 70, total)
        monkeypatch.setattr(backend, "_target_for_ordinal", lambda *a, **k: target)
        monkeypatch.setattr(d, "sdpa_subquadratic_confirmed", lambda *a, **k: True)
        monkeypatch.setattr(lsp, "_rocm_card_unified", lambda _ordinal: unified)
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda *a: True)
        monkeypatch.setattr(rc, "rocm_block_compile_known", lambda *a: True)
        monkeypatch.setattr(rc, "rocm_block_compile_works", lambda *a: True)
        for name in ("settled_snapshot_device_memory", "snapshot_device_memory"):
            monkeypatch.setattr(d, name, lambda *a, **k: memory)
        attached = []  # how many layers were int8 when each adapter came
        monkeypatch.setattr(
            d.DiffusionBackend, "_resolve_lora_set", staticmethod(lambda *a, **k: SAVED)
        )
        monkeypatch.setattr(
            d.lora_files, "load_adapter", lambda *a, **k: attached.append(len(quantised))
        )
        monkeypatch.setattr(d.lora_files, "set_adapter_weights", lambda *a: None)
        for name in ("load_krea2_pipeline", "load_flux3_pipeline"):
            monkeypatch.setattr(d, name, lambda *a, **k: tb._FakePipe())
        status = backend.load_pipeline(
            repo,
            model_kind = "pipeline",
            loras = loras,
            _base_local_dir = str(files(repo)),
            **kwargs,
        )
        backend.unload()
        return status, [c["act_int8"] for c in quantised], attached

    return run


@pytest.mark.parametrize("repo, card", STREAMS)
def test_auto_builds_the_same_int8_with_a_lora_as_without(load, repo, card):
    plain, build, none = load(repo, card)
    assert (plain["transformer_quant"], len(build), none) == ("int8", 1, [])
    status, with_lora, attached = load(repo, card, LORA)
    assert status["transformer_quant"] == "int8"
    assert with_lora == build  # the same kernels
    assert attached == [0]  # before the layers turn int8
    assert status["resolved"]["transformer_quant"]["source"] == "auto"
    assert status["offload_policy"] == plain["offload_policy"]


@pytest.mark.parametrize("repo", [ZIMAGE, KLEIN])
def test_a_card_that_holds_the_16_bit_model_keeps_it(load, repo):
    assert load(repo, R9700, LORA)[1:] == ([], [])


def test_shared_memory_keeps_the_16_bit_model(load):
    assert load(ZIMAGE, STRIX, LORA)[1:] == ([], [])


@pytest.mark.parametrize(
    "asked", [{"transformer_quant": "none"}, {"speed_mode": "off"}, {"memory_mode": "low_vram"}]
)
def test_a_setting_of_the_user_wins(load, asked):
    assert load(KLEIN, RX9060XT, LORA, **asked)[1:] == ([], [])


def test_the_switch_of_the_rule_covers_the_lora(load, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ROCM_DISCRETE_AUTO_INT8", "0")
    assert load(KLEIN, RX9060XT, LORA)[1:] == ([], [])


@pytest.mark.parametrize("card", [RX9060XT, RX9070])
def test_z_image_keeps_the_16_bit_model_with_a_lora(load, card):
    """Its int8 pictures were further from 16-bit with a LoRA than without one."""
    assert load(ZIMAGE, card)[0]["transformer_quant"] == "int8"
    assert load(ZIMAGE, card, LORA)[1:] == ([], [])
    assert load(ZIMAGE, card, LORA, transformer_quant = "int8")[0]["transformer_quant"] == "int8"
