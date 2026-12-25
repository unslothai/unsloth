# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Float32 GGUF denoisers on Turing / Volta: the LTX-2.x DiT multiplies and attends in float16 inside a float32 residual (CPU, tiny DiT)."""

from __future__ import annotations

import types

import pytest
import torch

gguf = pytest.importorskip("gguf")
pytest.importorskip("diffusers")  # Backend CI has no diffusers
from .test_video_backend import _FakeTransformer, VideoBackend, fake_runtime  # noqa: F401
from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel
from diffusers.quantizers.gguf import utils as gguf_utils

from core.inference import diffusion_flux3_half_attn as cards
from core.inference import (
    diffusion_fp16_attention,
    diffusion_gguf_fp16,
    diffusion_int8_attention_dispatch,
)

LINEAR = torch.nn.functional.linear
CONFIG = dict(
    in_channels = 8,
    out_channels = 8,
    num_attention_heads = 2,
    attention_head_dim = 32,
    cross_attention_dim = 64,
    audio_in_channels = 8,
    audio_out_channels = 8,
    audio_num_attention_heads = 2,
    audio_attention_head_dim = 16,
    audio_cross_attention_dim = 32,
    num_layers = 2,
    caption_channels = 32,
    ff_bias = False,
    gated_attn = True,
    audio_gated_attn = True,
    cross_attn_mod = True,
    audio_cross_attn_mod = True,
    perturbed_attn = True,
    use_prompt_embeddings = False,
    rope_type = "split",
)


def _quantize(linear, qtype):
    data = gguf.quants.quantize(linear.weight.detach().numpy(), qtype)
    new = gguf_utils.GGUFLinear(
        linear.in_features,
        linear.out_features,
        linear.bias is not None,
        compute_dtype = torch.float32,
    )
    new.weight = gguf_utils.GGUFParameter(torch.from_numpy(data.copy()), quant_type = qtype)
    new.bias = linear.bias
    return new


def _dit(qtype = gguf.GGMLQuantizationType.Q8_0):
    """The DiT as the GGUF load leaves it on an fp16-only card: quantized block weights, float32 compute."""
    torch.manual_seed(0)
    dit = LTX2VideoTransformer3DModel(**CONFIG).eval()
    for name, module in list(dit.transformer_blocks.named_modules()):
        if type(module) is torch.nn.Linear:
            parent, _, leaf = name.rpartition(".")
            setattr(dit.transformer_blocks.get_submodule(parent), leaf, _quantize(module, qtype))
    return types.SimpleNamespace(transformer = dit)


def _run(
    pipe,
    scale = 1.0,
    **extra,
):
    g = torch.Generator().manual_seed(1)
    frames, height, width, audio = 2, 4, 4, 6
    with torch.inference_mode():
        return pipe.transformer(
            hidden_states = scale * torch.randn(1, frames * height * width, 8, generator = g),
            audio_hidden_states = scale * torch.randn(1, audio, 8, generator = g),
            encoder_hidden_states = torch.randn(1, 5, 64, generator = g),
            audio_encoder_hidden_states = torch.randn(1, 5, 32, generator = g),
            **{"timestep": torch.tensor([700.0]), **extra},
            sigma = torch.tensor([0.7]),
            num_frames = frames,
            height = height,
            width = width,
            audio_num_frames = audio,
            fps = 24.0,
            return_dict = False,
        )


@pytest.fixture
def turing(monkeypatch):
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 2080 Ti")
    monkeypatch.delenv("UNSLOTH_DIFFUSION_GGUF_FP16", raising = False)
    yield
    diffusion_fp16_attention.uninstall()


@pytest.fixture
def matmuls(monkeypatch):
    seen = []

    def linear(
        x,
        weight,
        bias = None,
    ):
        seen.append(weight.dtype)
        return LINEAR(x, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    return seen


@pytest.fixture
def attention(monkeypatch):
    """dtypes of each call that reaches diffusers' dispatch; an earlier test may have left the int8 route installed."""
    from diffusers.models.transformers import transformer_ltx2

    seen = []
    stock = diffusion_int8_attention_dispatch.original_dispatch()
    monkeypatch.setattr(transformer_ltx2, "dispatch_attention_fn", stock)

    def dispatch(query, key, value, *args, **kwargs):
        seen.append({query.dtype, key.dtype, value.dtype})
        return stock(query, key, value, *args, **kwargs)

    monkeypatch.setitem(diffusion_int8_attention_dispatch._STATE, "original", dispatch)
    return seen


def _install(pipe, device = "cuda:0"):
    return diffusion_gguf_fp16.install_gguf_fp16(pipe, device)


def _distance(a, b):
    return max(float((x - y).norm() / y.norm()) for x, y in zip(a, b))


@pytest.mark.parametrize("qtype", ["Q8_0", "Q4_0"])
def test_every_block_matmul_runs_in_float16_and_the_streams_stay_float32(turing, matmuls, qtype):
    pipe = _dit(getattr(gguf.GGMLQuantizationType, qtype))
    linears = [
        m for m in pipe.transformer.transformer_blocks.modules() if type(m).__name__ == "GGUFLinear"
    ]
    assert _install(pipe) == len(linears) > 0
    out = _run(pipe)
    assert matmuls.count(torch.float16) == len(linears)
    assert all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in out)


def test_float16_matmuls_are_closer_to_float32_than_a_bfloat16_card(turing):
    exact = _run(_dit())
    pipe = _dit()
    _install(pipe)
    half = _distance(_run(pipe), exact)
    brain = _dit()
    for m in brain.transformer.transformer_blocks.modules():
        if type(m).__name__ == "GGUFLinear":
            m.compute_dtype = torch.bfloat16
            stock = type(m).forward
            m.forward = lambda x, m = m, stock = stock: stock(m, x.to(torch.bfloat16)).to(x.dtype)
    assert 0 < half < _distance(_run(brain), exact) / 4


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("size", [1e-6, 1.0, 3e4, 1e7])
def test_no_input_overflows_or_underflows(turing, monkeypatch, bias, size):
    torch.manual_seed(0)
    monkeypatch.setattr(diffusion_gguf_fp16, "_ROWS", 3)  # 14 rows: five parts, the last one short
    linear = _quantize(torch.nn.Linear(64, 32, bias = bias), gguf.GGMLQuantizationType.Q8_0)
    if not bias:
        assert linear.bias is None
    x = torch.randn(2, 7, 64) * size
    with torch.inference_mode():
        exact = linear(x)
        half = types.MethodType(diffusion_gguf_fp16._forward, linear)(x)
    assert half.shape == exact.shape and half.dtype == torch.float32
    assert _distance([half], [exact]) < 1e-3


def test_a_start_frame_holds_one_timestep_row_per_frame(turing, matmuls):
    from core.inference.video_ltx2_frame_rows import frame_rows

    pipe = _dit()
    assert _install(pipe) > 0
    rows = []
    for block in pipe.transformer.transformer_blocks:
        block.register_forward_pre_hook(
            lambda _m, _a, kw: rows.append(kw["temb"].shape[1]), with_kwargs = True
        )
    timestep = torch.full((1, 32), 700.0)
    timestep[:, :16] = 35.0  # the start frame's tokens
    call = dict(timestep = timestep, audio_timestep = torch.tensor([700.0]))
    want = _run(pipe, **call)
    assert rows == [32, 32]
    matmuls.clear()
    with frame_rows(pipe.transformer):
        got = _run(pipe, **call)
    assert rows[2:] == [2, 2]
    assert torch.float16 in matmuls
    # Equal here; a CPU that rounds a row by its place in the batch can flip float16 roundings behind it (3e-4).
    assert all(torch.allclose(x, y, rtol = 0, atol = 2e-3) for x, y in zip(got, want))
    plain = _run(pipe, audio_timestep = call["audio_timestep"])
    assert (plain[0] - want[0]).abs().max() > 2e-2  # what a lost start frame would change


def test_a_value_beyond_float16_survives_attention(turing, attention):
    pipe = _dit()
    _install(pipe)
    q, k = (torch.nn.functional.rms_norm(torch.randn(1, 9, 2, 16), (16,)) for _ in "qk")
    v = torch.randn(1, 9, 2, 16) * 1e7
    out = diffusion_fp16_attention._attention(q, k, v)
    exact = torch.nn.functional.scaled_dot_product_attention(
        *(t.transpose(1, 2) for t in (q, k, v))
    )
    assert attention == [{torch.float16}]
    assert _distance([out], [exact.transpose(1, 2)]) < 2e-3


def test_attention_runs_in_float16_until_the_next_load(turing, attention):
    pipe = _dit()
    _install(pipe)
    out = _run(pipe)
    assert attention and all(d == {torch.float16} for d in attention)
    assert all(x.dtype == torch.float32 for x in out)
    attention.clear()
    diffusion_fp16_attention.uninstall()
    _run(_dit())
    assert not attention  # diffusers' own dispatch again


@pytest.mark.parametrize(
    "q, k", [(1e4, 1.0), (250.0, 250.0)]
)  # one entry, or only the score, leaves float16
def test_unbounded_q_and_k_keep_float32_attention(turing, attention, matmuls, q, k):
    pipe = _dit()
    attn = pipe.transformer.transformer_blocks[0].attn1
    attn.norm_q.weight.data.fill_(q)
    attn.norm_k.weight.data.fill_(k)
    assert _install(pipe) > 0
    _run(pipe)
    assert not attention and torch.float16 in matmuls


def test_a_lora_on_a_gguf_layer_adds_its_float32_delta(turing, matmuls):
    peft = pytest.importorskip("peft")
    pipe = _dit()
    _install(pipe)
    block = pipe.transformer.transformer_blocks[0]
    x = torch.randn(1, 5, block.attn1.to_q.in_features)
    with torch.inference_mode():
        base = block.attn1.to_q(x)
    block.attn1 = peft.get_peft_model(
        block.attn1, peft.LoraConfig(target_modules = ["to_q"], init_lora_weights = "gaussian", r = 2)
    ).base_model.model
    layer = block.attn1.to_q
    layer.lora_B["default"].weight.data.fill_(0.5)
    matmuls.clear()
    with torch.inference_mode():
        delta = layer(x) - base
        want = layer.lora_B["default"](layer.lora_A["default"](x)) * layer.scaling["default"]
    assert matmuls[0] == torch.float16
    assert _distance([delta], [want]) < 1e-3


def test_other_cards_and_the_switch_keep_float32(turing, matmuls, monkeypatch):
    pipe = _dit()
    monkeypatch.setenv("UNSLOTH_DIFFUSION_GGUF_FP16", "0")
    assert _install(pipe) == 0
    monkeypatch.delenv("UNSLOTH_DIFFUSION_GGUF_FP16")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce GTX 1660 Ti")
    assert _install(pipe) == 0
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": False)
    assert _install(pipe) == 0
    _run(pipe)
    assert set(matmuls) == {torch.float32}
    assert not diffusion_fp16_attention._WRAPPED


@pytest.fixture
def ltx25_load(fake_runtime, monkeypatch, tmp_path):
    from core.inference import video, video_ltx25, video_ltx25_qk_rope, video_ltx25_stg_gates

    # Both cache processor classes bound to the torch they first see, here the fake one.
    monkeypatch.setattr(video_ltx25_qk_rope, "install_ltx2_fused_qk_rope", lambda *a, **k: 0)
    monkeypatch.setattr(video_ltx25_stg_gates, "install_ltx2_stg_gates", lambda *a, **k: 0)
    order = []
    monkeypatch.setattr(diffusion_fp16_attention, "uninstall", lambda: order.append("clear"))
    monkeypatch.setattr(
        diffusion_gguf_fp16,
        "install_gguf_fp16",
        lambda pipe, device, logger = None: order.append("fp16") or 1,
    )
    monkeypatch.setattr(
        video, "apply_memory_plan", lambda *a, **k: order.append("placement") or ("none", False)
    )
    monkeypatch.setattr(video_ltx25, "load_ltx25_transformer", lambda *a, **k: _FakeTransformer())
    monkeypatch.setattr(video_ltx25, "load_latent_upsampler", lambda *a, **k: None)
    (tmp_path / "ltx-2.5-22b-distilled-Q4_K_M.gguf").write_bytes(b"weights")
    backend = VideoBackend()

    def load(speed_mode):
        return backend.load_pipeline(
            str(tmp_path),
            gguf_filename = "ltx-2.5-22b-distilled-Q4_K_M.gguf",
            base_repo = "Lightricks/LTX-2.5-Diffusers",
            family_override = "ltx-2.5",
            speed_mode = speed_mode,
        )

    return backend, order, load


@pytest.mark.parametrize("speed_mode, installs", [(None, 1), ("off", 0)])
def test_the_gguf_load_installs_it_before_placement(ltx25_load, speed_mode, installs):
    backend, order, load = ltx25_load
    status = load(speed_mode)
    assert status["loaded"] is True
    assert order == ["clear"] + ["fp16"] * installs + ["placement"]
    assert ("gguf_fp16" in status["speed_optims"]) is bool(installs)
    order.clear()
    backend.unload()
    assert order == ["clear"]


@pytest.mark.parametrize("speed_mode, installs", [(None, 1), ("off", 0)])
def test_an_ltx2_gguf_load_installs_it_too(ltx25_load, tmp_path, speed_mode, installs):
    """LTX-2.3 has LTX-2.5's DiT class: without this its GGUF multiplies in float32 on a T4 (68 s per step)."""
    backend, order, _load = ltx25_load
    (tmp_path / "model.gguf").write_bytes(b"weights")
    status = backend.load_pipeline(
        str(tmp_path),
        gguf_filename = "model.gguf",
        base_repo = "Lightricks/LTX-2",
        family_override = "ltx-2",
        speed_mode = speed_mode,
    )
    assert status["loaded"] is True and status["family"] == "ltx-2"
    assert order == ["clear"] + ["fp16"] * installs + ["placement"]
    assert ("gguf_fp16" in status["speed_optims"]) is bool(installs)


def test_a_failed_load_puts_the_old_attention_back(ltx25_load, monkeypatch):
    from core.inference import video

    def fail(*args, **kwargs):
        raise RuntimeError("placement")

    backend, order, load = ltx25_load
    monkeypatch.setattr(video, "apply_memory_plan", fail)
    with pytest.raises(RuntimeError, match = "placement"):
        load(None)
    assert order == ["clear", "fp16"]
    backend._rollback_precommit_globals(None)  # what the load worker does with the error
    assert order == ["clear", "fp16", "clear"]


def _live_at_feed_forward(pipe):
    """Video-sized tensors alive when each block's feed-forward layer starts, and the widest activation inside it."""
    import gc

    tokens, wide = 32, [0]
    counts = []

    def enter(module, args):
        width = args[0].shape[-1]
        found = {
            t.untyped_storage().data_ptr()
            for t in gc.get_objects()
            if issubclass(type(t), torch.Tensor)  # isinstance() raises on a dead weakref.proxy
            and t.dtype == torch.float32
            and tuple(t.shape) == (1, tokens, width)
        }
        counts.append(len(found))

    def act(module, args, out):
        wide[0] = max(wide[0], out.shape[1])

    for block in pipe.transformer.transformer_blocks:
        block.ff.register_forward_pre_hook(enter)
        block.ff.net[0].register_forward_hook(act)
    out = _run(pipe)
    return out, counts, wide[0]


def test_blocks_free_video_tensors_before_the_feed_forward_layer(turing, monkeypatch):
    monkeypatch.setattr(diffusion_gguf_fp16, "_ROWS", 8)
    monkeypatch.setenv("UNSLOTH_LTX2_BLOCK_MEMORY", "0")
    stock = _dit()
    _install(stock)
    want, before, wide = _live_at_feed_forward(stock)
    assert wide == 32

    monkeypatch.delenv("UNSLOTH_LTX2_BLOCK_MEMORY")
    pipe = _dit()
    _install(pipe)
    got, after, wide = _live_at_feed_forward(pipe)
    assert wide == 8
    assert len(before) == len(after) > 0
    assert all(b - a == 4 for b, a in zip(before, after)), (before, after)
    assert all(torch.equal(x, y) for x, y in zip(got, want))
    held = "_unsloth_fp16_held_weight"
    assert not any(held in m.__dict__ for m in pipe.transformer.modules())


def test_a_changed_diffusers_block_keeps_its_forward(turing, monkeypatch):
    from core.inference import video_ltx2_block_memory

    monkeypatch.setattr(
        video_ltx2_block_memory, "_LAST_USES", (("no such line in this version", "x"),)
    )
    pipe = _dit()
    assert _install(pipe) > 0
    assert not any("forward" in b.__dict__ for b in pipe.transformer.transformer_blocks)
    assert all(torch.isfinite(x).all() for x in _run(pipe))


@pytest.mark.parametrize("target", ["ff.net.2", "attn1.to_q"])
def test_a_lora_renders_the_same_bits(turing, monkeypatch, target):
    pytest.importorskip("peft")
    from core.inference import video_gguf_lora, video_ltx2_block_memory

    monkeypatch.setattr(diffusion_gguf_fp16, "_ROWS", 8)
    out = []
    for switch in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_LTX2_BLOCK_MEMORY", switch)
        pipe = _dit()
        name = f"transformer_blocks.0.{target}"
        layer = pipe.transformer.get_submodule(name)
        g = torch.Generator().manual_seed(2)
        a = torch.randn(2, layer.in_features, generator = g)
        b = torch.randn(layer.out_features, 2, generator = g)
        video_gguf_lora.attach_(pipe.transformer, {name: [(a, b, 0.5)]})
        _install(pipe)
        before = video_ltx2_block_memory.CALLS[0]
        out.append(_run(pipe))
        pieces = video_ltx2_block_memory.CALLS[0] - before
        assert pieces == (0 if switch == "0" else 1 if target == "ff.net.2" else 2)
    assert all(torch.equal(x, y) for x, y in zip(*out))


def test_a_stop_inside_the_feed_forward_layer_drops_the_held_weights(turing, monkeypatch):
    monkeypatch.setattr(diffusion_gguf_fp16, "_ROWS", 8)
    pipe = _dit()
    _install(pipe)
    held = diffusion_gguf_fp16._HELD
    seen = []

    def stop(module, args, out):
        seen.append(held in pipe.transformer.transformer_blocks[0].ff.net[2].__dict__)
        raise KeyboardInterrupt

    pipe.transformer.transformer_blocks[0].ff.net[0].register_forward_hook(stop)
    with pytest.raises(KeyboardInterrupt):
        _run(pipe)
    assert seen == [True]
    assert not any(held in m.__dict__ for m in pipe.transformer.modules())
