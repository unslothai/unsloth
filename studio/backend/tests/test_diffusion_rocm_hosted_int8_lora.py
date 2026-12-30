# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
if not hasattr(diffusers, "ZImagePipeline"):
    pytest.skip("this diffusers has no Z-Image", allow_module_level = True)

from core.inference import diffusion as D
from core.inference import diffusion_denoiser_prequant as DP
from core.inference import diffusion_lora_files as lora_files
from core.inference import diffusion_native_quant as nq
from core.inference import diffusion_prequant as pq

from . import test_diffusion_rocm_discrete_lora_int8 as loads
from . import test_diffusion_rocm_small_gfx1201_klein as card

fake_runtime, load = loads.fake_runtime, loads.load

KLEIN, ZIMAGE = card.KLEIN, card.ZIMAGE
QWEN = ("Qwen/Qwen-Image-2.1", "qwen-image-2.1")
LORA = [("someone/style", 0.8)]
CARD = (16_304, "gfx1200")
STRIX = (98_304, "gfx1151")
DIM = 512


def _planned(monkeypatch, pair, place, **kwargs):
    """What the backend plans to fetch and load, through its real memory planner."""
    total, arch = place
    card._card(monkeypatch, arch, total)
    monkeypatch.setattr(D, "hosted_int8_takes_lora_files", lambda *a, **k: True)
    if arch == "gfx1151":
        from core.inference import diffusion_layer_split_plan as lsp

        monkeypatch.setattr(lsp, "_rocm_card_unified", lambda _ordinal: True)
        memory = D.DeviceMemory("rocm", "cuda", "unified_memory", total - 70, total)
        for name in ("snapshot_device_memory", "settled_snapshot_device_memory"):
            monkeypatch.setattr(D, name, lambda target, *a, **k: memory)
    fam = card._fam(pair)
    monkeypatch.setattr(pq, "hosted_prequant_refusal", lambda *a, **k: None)
    source = pq.resolve_prequant_source(fam, "int8", base_repo = pair[0])
    monkeypatch.setattr(D, "denoiser_prequant_source", lambda *a, **k: source)
    backend = D.DiffusionBackend.__new__(D.DiffusionBackend)
    monkeypatch.setattr(backend, "_target_for_ordinal", lambda _fam, _ord: card._target())
    asked = {**card.ARGS, "transformer_quant": None, **kwargs}
    return backend._pipeline_planned_denoiser_scheme(
        fam, base = pair[0], repo_id = pair[0], fetch_base = pair[0], **asked
    )


@pytest.mark.parametrize(
    "pair, place", [(KLEIN, CARD), (QWEN, CARD), (KLEIN, STRIX), (QWEN, STRIX), (ZIMAGE, STRIX)]
)
@pytest.mark.parametrize("asked", [None, "int8"])
def test_the_plan_with_a_lora_reads_the_file_it_reads_without(monkeypatch, pair, place, asked):
    plain = _planned(monkeypatch, pair, place, transformer_quant = asked)
    assert plain == "int8"
    assert _planned(monkeypatch, pair, place, transformer_quant = asked, loras = LORA) == plain


FAMILIES = [
    KLEIN,
    ("black-forest-labs/flux-3-image-klein-base", "flux.3-klein-base"),
    ZIMAGE,
    ("Tongyi-MAI/Z-Image", "z-image"),
    QWEN,
    ("krea/Krea-2-Turbo", "krea-2"),
    ("OpenMOSS-Team/MOSS-Image-SFT", "moss-image"),
    ("black-forest-labs/FLUX.2-klein-4B", "flux.2-klein"),
]
CARDS = [
    CARD,
    (16_304, "gfx1201"),
    (32_624, "gfx1201"),
    (8_176, "gfx1200"),
    (24_560, "gfx1100"),
    STRIX,
]


@pytest.mark.parametrize("place", CARDS)
@pytest.mark.parametrize("pair", FAMILIES)
def test_the_hosted_file_with_a_lora_only_where_it_is_used_without_one(monkeypatch, pair, place):
    for asked in (None, "int8"):
        plain = _planned(monkeypatch, pair, place, transformer_quant = asked)
        assert _planned(monkeypatch, pair, place, transformer_quant = asked, loras = LORA) == plain


def test_what_keeps_the_released_model(monkeypatch):
    assert _planned(monkeypatch, KLEIN, CARD, loras = LORA, memory_mode = "balanced") is None
    assert _planned(monkeypatch, ZIMAGE, CARD, loras = LORA) is None  # no measured file for this card
    monkeypatch.setenv(DP.HOSTED_INT8_LORA_ENV, "0")
    assert _planned(monkeypatch, KLEIN, CARD, loras = LORA) is None
    assert _planned(monkeypatch, KLEIN, CARD) == "int8"


@pytest.mark.parametrize("asked", [None, "int8"])
@pytest.mark.parametrize(
    "backend, vendor, device, dtype",
    [("cuda", "nvidia", "cuda", torch.float16), ("mps", "apple", "mps", torch.bfloat16)],
)
def test_a_t4_and_a_mac_plan_a_lora_as_before(monkeypatch, backend, vendor, device, dtype, asked):
    """They share the branch: no torchao build there either."""
    import dataclasses

    from core.inference import diffusion_transformer_quant as tq

    real = card._target
    other = lambda *_a: dataclasses.replace(  # noqa: E731
        real(), backend = backend, vendor = vendor, device = device, dtype = dtype
    )
    monkeypatch.setattr(card, "_target", other)
    setup = card._card

    def host(patch, *args):
        setup(patch, *args)
        patch.setattr(tq, "torch_is_rocm", lambda: False)

    monkeypatch.setattr(card, "_card", host)
    assert _planned(monkeypatch, KLEIN, CARD, transformer_quant = asked, loras = LORA) is None


def test_the_load_puts_the_lora_on_the_file_it_has_read(load, monkeypatch):
    read = []

    def seed(*_a, **_k):
        read.append("hosted")
        return {"transformer": loads.tb._FakeDenoiser()}

    monkeypatch.setattr(DP, "denoiser_prequant_pipe_kwargs", seed)
    # the plan tests above ask the real rule; here it has answered already
    monkeypatch.setattr(D, "_rocm_hosted_int8_route_reason", lambda *_a, **_k: "planned")
    status, built_at_load, attached = load(
        loads.KLEIN, loads.RX9060XT, LORA, _pipeline_prequant_planned = "int8"
    )
    assert (read, built_at_load, attached) == (["hosted"], [], [0])
    assert status["transformer_quant"] == "int8"
    assert status["baked_loras"] == ["style"]


def _pipe():
    torch.manual_seed(0)
    model = diffusers.ZImageTransformer2DModel(
        dim = DIM,
        n_layers = 1,
        n_refiner_layers = 1,
        n_heads = 4,
        n_kv_heads = 4,
        cap_feat_dim = 32,
        axes_dims = [32, 48, 48],
        axes_lens = [256, 32, 32],
    )
    for param in model.parameters():
        torch.nn.init.normal_(param, std = 0.02)
    return diffusers.ZImagePipeline(
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift = 3.0),
        vae = None,
        text_encoder = None,
        tokenizer = None,
        transformer = model.eval().to(torch.bfloat16),
    )


def _to_int8(pipe):
    def layers(module, name):
        return (
            isinstance(module, torch.nn.Linear)
            and "lora_" not in name
            and module.in_features % 256 == 0
        )

    return nq.apply_native_weight_quant(pipe.transformer, "int8", act_int8 = True, filter_fn = layers)


def _attach(
    pipe,
    path,
    weight = 0.8,
):
    lora_files.load_adapter(pipe, str(path), "style", "z-image")
    lora_files.set_adapter_weights(pipe, ["style"], [weight])


def _step(pipe):
    torch.manual_seed(5)
    latent = [torch.randn(16, 1, 32, 32, dtype = torch.bfloat16)]
    prompt = [torch.randn(16, 32, dtype = torch.bfloat16)]
    with torch.no_grad():
        return pipe.transformer(latent, torch.tensor([0.5], dtype = torch.bfloat16), prompt)[0][0]


@pytest.fixture
def style(tmp_path):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(1)
    shape = {"A": (4, DIM), "B": (DIM, 4)}
    save_file(
        {
            f"diffusion_model.layers.0.attention.to_{x}.lora_{ab}.weight": 0.2
            * torch.randn(*shape[ab], generator = g)
            for x in "qkv"
            for ab in "AB"
        },
        str(tmp_path / "style.safetensors"),
    )
    return tmp_path / "style.safetensors"


def test_a_lora_on_finished_int8_layers_equals_one_baked_before_the_build(style):
    built = _pipe()
    _attach(built, style)
    count = _to_int8(built)
    hosted = _pipe()
    assert _to_int8(hosted) == count > 0
    plain = _step(hosted)
    codes = {m.weight_q.data_ptr() for m in hosted.transformer.modules() if nq.is_native_linear(m)}
    _attach(hosted, style)
    layers = [m for m in hosted.transformer.modules() if nq.is_native_linear(m)]
    assert {m.weight_q.data_ptr() for m in layers} == codes  # nothing copied, nothing made wide
    with_lora = _step(hosted)
    assert torch.equal(with_lora, _step(built)) and not torch.equal(with_lora, plain)
    lora_files.set_adapter_weights(hosted, ["style"], [0.0])
    assert torch.equal(_step(hosted), plain)


def test_a_lora_that_fits_no_layer_leaves_the_model_whole(style, tmp_path):
    from safetensors.torch import load_file, save_file

    pipe = _pipe()
    count = _to_int8(pipe)
    wrong = {
        k: v[:, :64].contiguous() if "lora_A" in k else v for k, v in load_file(str(style)).items()
    }
    save_file(wrong, str(tmp_path / "wrong.safetensors"))
    with pytest.raises(Exception):
        _attach(pipe, tmp_path / "wrong.safetensors")
    assert sum(nq.is_native_linear(m) for m in pipe.transformer.modules()) == count
