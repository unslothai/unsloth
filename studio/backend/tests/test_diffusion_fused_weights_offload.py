# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A denoiser under offload hooks keeps its own weights: the hooks stream only the weights they saw at placement."""

from __future__ import annotations

import logging
import types

import pytest

from core.inference import diffusion_int8_fused as i8f
from core.inference import diffusion_memory as dm

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
zmod = pytest.importorskip("diffusers.models.transformers.transformer_z_image")


class _Denoiser(torch.nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.layers = torch.nn.ModuleList(blocks)


def _int8(model):
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    config = Int8DynamicActivationInt8WeightConfig(version = 2, set_inductor_config = False)
    quantize_(model, config, filter_fn = lambda m, _n: isinstance(m, torch.nn.Linear))
    return model


def _z_image():
    return _int8(
        _Denoiser([zmod.ZImageTransformerBlock(i, 96, 2, 2, 1e-5, True) for i in range(2)])
    )


def _offload(model):
    """Real block-level group offload with host copies (as with a copy stream), every group resident."""
    from diffusers.hooks import apply_group_offloading

    cpu = torch.device("cpu")
    apply_group_offloading(
        model,
        onload_device = cpu,
        offload_device = cpu,
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    groups = dm._offload_groups(model)
    for g in groups:
        g.stream, g.record_stream, g.low_cpu_mem_usage = (
            types.SimpleNamespace(synchronize = lambda: None),
            True,
            True,
        )
        g.cpu_param_dict = g._init_cpu_param_dict()
    assert dm._keep_groups_resident(model, 10_000, "cpu") >= 0
    assert groups and all(g._unsloth_resident for g in groups)
    return groups


@pytest.fixture(autouse = True)
def _as_on_a_card(monkeypatch):
    """The CPU stands in for a card that passed every kernel probe."""
    from core.inference import diffusion_zimage_fused as zf

    monkeypatch.delenv(zf.ZIMAGE_FUSED_ENV, raising = False)
    monkeypatch.setattr(i8f, "resident_cuda_cards", lambda _m: (0,))
    monkeypatch.setattr(i8f, "resident_cuda_device", lambda _m: torch.device("cuda", 0))
    monkeypatch.setattr(i8f, "_device_ok", lambda _i: True)
    monkeypatch.setattr(i8f, "_act_quant_device_ok", lambda _i: False)
    monkeypatch.setattr(i8f, "_op", lambda: None)
    monkeypatch.setitem(zf._FUSION, 0, None)
    yield
    zf.uninstall()


def _fuse_qkv(model):
    from core.inference import diffusion_zimage_fused as zf
    return zf.install_modules(model)["fused_qkv"]


def _fuse_mlp(model):
    i8f._finalize(model)
    return sum(i8f._SWIGLU_ATTR in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("fuse", [_fuse_qkv, _fuse_mlp], ids = ["qkv", "mlp"])
def test_the_resident_groups_can_still_stream_out(fuse, caplog):
    assert fuse(_z_image()) == 2  # without hooks the weights are joined

    model = _z_image()
    groups = _offload(model)
    before = {n: id(p) for n, p in model.named_parameters()}
    assert fuse(model) == 0
    assert {n: id(p) for n, p in model.named_parameters()} == before

    pipe = types.SimpleNamespace(components = {"transformer": model}, transformer = model)
    with caplog.at_level(logging.WARNING):
        restore = dm.release_resident_groups(pipe, 10_000, logging.getLogger("test"))
    assert restore is not None and "failed" not in caplog.text
    assert not any(g._unsloth_resident for g in groups)


def _stand_in(monkeypatch, name):
    if name == "moss":
        from core.inference import diffusion_moss_fused as mod
        from core.inference import diffusion_moss_image as moss

        block = types.SimpleNamespace(
            proj = {n: torch.nn.Linear(4, 4) for n in ("q", "k", "v", "ffn_down")},
            q_norm = torch.nn.LayerNorm(4),
            k_norm = torch.nn.LayerNorm(4),
        )
        monkeypatch.setattr(mod, "_blocks", lambda _r: [block])
        monkeypatch.setattr(mod, "_int8_runnable", lambda _l: True)
        monkeypatch.setattr(i8f, "arm_linear", lambda _d: False)
        return mod, lambda: moss.FUSED_QKV_ATTR in block.__dict__
    attn = torch.nn.Module()
    for n in ("to_q", "to_k", "to_v"):
        setattr(attn, n, torch.nn.Linear(4, 4))
    attn.to_out = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    from core.inference import diffusion_qwenimage21_fused as q21f

    monkeypatch.setattr(q21f, "_patch_prepare", lambda _l: True)
    if name == "qwen_int8":
        monkeypatch.setattr(q21f, "arch_ok", lambda *_a: True)
        monkeypatch.setattr(q21f, "_plain", lambda _l: True)
        monkeypatch.setattr(q21f, "_rotated_group", lambda _p: 0)
        monkeypatch.setattr(i8f, "arm_rotated", lambda _i: False)
        parts = [attn.to_q, attn.to_k, attn.to_v]
        monkeypatch.setattr(q21f, "_rotated_attention", lambda _r: [(attn, parts)])
        return q21f, lambda: q21f._QKV_ATTR in attn.__dict__
    from core.inference import diffusion_qwenimage21_dense_fused as dense

    fused = []
    ff = type(dense._FF_CLASS, (torch.nn.Module,), {})()
    monkeypatch.setattr(dense, "_resident_device", lambda _r: torch.device("cuda", 0))
    monkeypatch.setattr(dense, "_release_parts", lambda _r: None)
    monkeypatch.setattr(dense, "_intact", lambda _m: None)
    monkeypatch.setattr(dense, "_fuse", lambda m: fused.append(m) or True)
    monkeypatch.setattr(dense, "_test_ff", ff, raising = False)
    return dense, lambda: bool(fused)


@pytest.mark.parametrize("hooked", [False, True], ids = ["resident", "offload hooks"])
@pytest.mark.parametrize("name", ["moss", "qwen_int8", "qwen_16_bit"])
def test_the_other_models_keep_their_weights_under_hooks_too(monkeypatch, name, hooked):
    mod, joined = _stand_in(monkeypatch, name)
    root = _Denoiser([torch.nn.Linear(4, 4), getattr(mod, "_test_ff", torch.nn.Linear(4, 4))])
    if hooked:
        from core.inference import diffusion_cond_blocks as cond
        monkeypatch.setattr(cond, "_offloaded", lambda _m: "layers.0 is group offloaded")
    mod.install_modules(root)
    assert joined() is not hooked


def _ids(n, start = 0):
    ids = torch.zeros(n, 4)
    ids[:, 1] = torch.arange(start, start + n)
    return ids


def _family(name):
    """(tiny denoiser of the real class, inputs of one call)."""
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    t = torch.tensor([0.5])
    if name == "z-image":
        model = diffusers.ZImageTransformer2DModel(
            in_channels = 16,
            dim = 96,
            n_layers = 2,
            n_refiner_layers = 1,
            n_heads = 2,
            n_kv_heads = 2,
            cap_feat_dim = 64,
            axes_dims = [16, 16, 16],
            axes_lens = [512, 64, 64],
        )
        return model, dict(x = [torch.randn(16, 1, 8, 8)], t = t, cap_feats = [torch.randn(5, 64)])
    if name == "qwen-image-2.1":
        model = diffusers.QwenImage21Transformer2DModel(
            in_channels = 16,
            out_channels = 16,
            num_layers = 2,
            attention_head_dim = 16,
            num_attention_heads = 2,
            context_in_dim = 32,
            mlp_ratio = 2,
            axes_dims_rope = (4, 6, 6),
        )
        return model, dict(
            hidden_states = torch.randn(1, 16, 16),
            encoder_hidden_states = torch.randn(1, 5, 32),
            timestep = t,
            img_shapes = [[(1, 4, 4)]],
            # one slot per 2x2 group of latents after the prompt
            img_mask = torch.tensor([[False] * 5 + [True] * 4]),
        )
    if name == "moss-image":
        from core.inference.diffusion_moss_image import MOSSImageTransformer
        model = MOSSImageTransformer(dim = 256, ffn_dim = 512, num_heads = 2, num_layers = 2, text_dim = 64)
        return model, dict(
            hidden_states = torch.randn(1, 128, 4, 4),
            timestep = torch.tensor([500.0]),
            encoder_hidden_states = torch.randn(1, 7, 64),
        )
    if name == "krea-2":
        model = diffusers.Krea2Transformer2DModel(
            in_channels = 16,
            num_layers = 2,
            attention_head_dim = 16,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            intermediate_size = 128,
            timestep_embed_dim = 16,
            text_hidden_dim = 24,
            num_text_layers = 2,
            text_num_attention_heads = 3,
            text_num_key_value_heads = 3,
            text_intermediate_size = 16,
            num_layerwise_text_blocks = 1,
            num_refiner_text_blocks = 1,
            axes_dims_rope = (4, 6, 6),
        )
        return model, dict(
            hidden_states = torch.randn(1, 16, 16),
            encoder_hidden_states = torch.randn(1, 5, 2, 24),
            timestep = t,
            position_ids = _ids(21)[:, :3],
        )
    size = dict(
        num_layers = 1,
        num_single_layers = 2,
        num_attention_heads = 2,
        attention_head_dim = 32,
        axes_dims_rope = (8, 8, 8, 8),
    )
    tokens = dict(timestep = t, img_ids = _ids(16), txt_ids = _ids(5))
    if name == "flux.3-klein":
        model = diffusers.Flux3Transformer2DModel(
            in_channels = 16, cond_in_channels = 16, joint_attention_dim = 32, **size
        )
        return model, dict(
            tokens,
            hidden_states = torch.randn(1, 16, 16),
            encoder_hidden_states = torch.randn(1, 5, 32),
        )
    width = {"flux.2-klein-4b": 48, "flux.2-klein-9b": 80}[name]
    model = diffusers.Flux2Transformer2DModel(
        in_channels = 16, joint_attention_dim = width, guidance_embeds = False, **size
    )
    return model, dict(
        tokens,
        hidden_states = torch.randn(1, 16, 16),
        encoder_hidden_states = torch.randn(1, 5, width),
    )


FAMILIES = (
    "z-image",
    "qwen-image-2.1",
    "moss-image",
    "flux.2-klein-4b",
    "flux.2-klein-9b",
    "flux.3-klein",
    "krea-2",
)


@pytest.mark.parametrize("quant", ["int8", "16 bit"])
@pytest.mark.parametrize("name", FAMILIES)
def test_a_model_set_up_for_a_cut_that_stays_whole_streams_out_between_pictures(
    monkeypatch, caplog, name, quant
):
    """The speed layer runs before the placement: it expected a cut, the placement kept the denoiser whole."""
    from core.inference import diffusion_qwenimage21_dense_fused as dense
    from core.inference import diffusion_speed as speed

    model, inputs = _family(name)
    model = model.eval()
    if quant == "int8":
        _int8(model)
    cuda = torch.device("cuda", 0)
    on_card = []
    monkeypatch.setattr(i8f, "resident_cuda_cards", lambda _m: (0,) if on_card else ())
    monkeypatch.setattr(i8f, "resident_cuda_device", lambda _m: cuda if on_card else None)
    monkeypatch.setattr(dense, "_resident_device", lambda _m: cuda if on_card else None)
    expects_a_cut = dict(offload_active = False, denoiser_offloaded = False)
    speed._install_compile_patches("pre_int8", model, None, **expects_a_cut)
    i8f.install(model, None, offload_active = False)
    speed._install_compile_patches("pre_compile", model, None, **expects_a_cut)
    waiting = set(model.__dict__.get("_unsloth_first_call_hooks", {}))

    groups = _offload(model)
    on_card.append(True)
    held = {id(t) for g in groups for t in g.cpu_param_dict}
    top = {id(t) for t in model.parameters()}
    pipe = types.SimpleNamespace(components = {"transformer": model}, transformer = model)
    with torch.no_grad(), caplog.at_level(logging.WARNING):
        first = model(**inputs, return_dict = False)[0]
        assert not model.__dict__.get("_unsloth_first_call_hooks"), waiting
        assert {id(t) for t in model.parameters()} == top and held
        restore = dm.release_resident_groups(pipe, 10_000, logging.getLogger("test"))
        assert restore is not None and not any(g._unsloth_resident for g in groups)
        restore()
    assert "failed" not in caplog.text
    first = first if torch.is_tensor(first) else first[0]
    with torch.no_grad():
        second = model(**inputs, return_dict = False)[0]
    second = second if torch.is_tensor(second) else second[0]
    assert torch.equal(first, second)
    if name in ("z-image", "qwen-image-2.1", "moss-image"):
        assert waiting  # the family joins weights where nothing holds them


def test_the_int8_swap_leaves_a_linear_with_its_own_offload_hook_alone(monkeypatch):
    """Two RTX 3060: a swapped top-level Linear lost its onload, and the first 2048 px picture met a CPU weight."""
    from core.inference import diffusion_convrot_quant as crq
    from core.inference import diffusion_int8_cutlass as cut
    from core.inference import diffusion_int8_gemm as gemm

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)])
    model.embed = torch.nn.Sequential(
        torch.nn.Linear(8, 8)
    )  # hooked itself, like Z-Image's cap_embedder
    _offload(model)
    embed = model.embed[0]
    assert "_diffusers_hook" in embed.__dict__
    model.layers[0] = torch.nn.Sequential(torch.nn.Linear(8, 8))  # a Linear inside a hooked block
    asked = []
    monkeypatch.setattr(cut, "paired_rows", lambda _i: 0)
    monkeypatch.setattr(cut, "set_paired_rows", lambda _i, _t: 0)
    monkeypatch.setattr(gemm, "_split_cards", lambda _t: ())
    monkeypatch.setattr(
        gemm, "_eligible", lambda m: ("v2", None, 0, m) if type(m) is torch.nn.Linear else None
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i = 0: (8, 6))
    monkeypatch.setattr(gemm, "_sm100_route", lambda *a: False)
    monkeypatch.setattr(gemm, "_prewarm_probes", lambda *a: None)
    monkeypatch.setattr(gemm, "device_config", lambda _i: {"on": True})
    monkeypatch.setattr(crq, "rotquant_device_config", lambda _i: None)
    monkeypatch.setattr(gemm, "_card_dtypes_ok", lambda m, _r, _f: asked.append(m) and False)
    monkeypatch.setattr(gemm, "_op", lambda: None)
    gemm._swap_on(model, None, 0)
    assert model.layers[0][0] in asked and embed not in asked


@pytest.mark.parametrize("name", FAMILIES)
def test_every_streamed_group_comes_back_for_a_larger_request(monkeypatch, name):
    """Two RTX 3060, Z-Image: set up for a cut and placed whole, 1024 px pictures ran, then 2048 px met a weight that
    nothing had brought to the card."""
    from core.inference import diffusion_convrot_quant as crq
    from core.inference import diffusion_int8_cutlass as cut
    from core.inference import diffusion_int8_gemm as gemm

    monkeypatch.setattr(cut, "paired_rows", lambda _i: 0)
    monkeypatch.setattr(cut, "set_paired_rows", lambda _i, _t: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i = 0: (8, 6))
    monkeypatch.setattr(gemm, "_sm100_route", lambda *a: False)
    monkeypatch.setattr(gemm, "_prewarm_probes", lambda *a: None)
    monkeypatch.setattr(gemm, "device_config", lambda _i: {"on": True})
    monkeypatch.setattr(gemm, "_plan_or_defer", lambda *a: {})
    monkeypatch.setattr(gemm, "_v1_act_quant_matches", lambda _i: True)
    monkeypatch.setattr(gemm, "_op", lambda: object())
    monkeypatch.setattr(crq, "rotquant_device_config", lambda _i: None)

    def half(value):
        if isinstance(value, list):
            return [half(v) for v in value]
        return value.bfloat16() if torch.is_tensor(value) and value.is_floating_point() else value

    model, inputs = _family(name)
    _int8(model.eval().bfloat16())
    inputs = {k: half(v) if "ids" not in k else v for k, v in inputs.items()}
    if name == "z-image":
        assert gemm._eligible(model.cap_embedder[1])  # the swap wants it, and it is hooked itself
    groups = _offload(model)
    if name == "z-image":
        assert "_diffusers_hook" in model.cap_embedder[1].__dict__
    # the late swap, as the first forward of a load that was set up for a cut runs it
    i8f.run_on_first_call(model, "int8_gemm", lambda t: gemm._swap_on(t, None, 0))
    pipe = types.SimpleNamespace(components = {"transformer": model}, transformer = model)
    with torch.no_grad():
        model(**inputs)
        assert any(gemm._MARK in m.__dict__ for m in model.modules())
        assert dm.release_resident_groups(pipe, 10_000) is not None
        back = []
        for g in groups:
            g.onload_ = lambda _g = g: back.append(id(_g))  # the weights are on the CPU here
        if name == "z-image":
            inputs["x"] = [torch.randn(16, 1, 16, 16).bfloat16()]
        model(**inputs)
    assert set(back) == {id(g) for g in groups}
