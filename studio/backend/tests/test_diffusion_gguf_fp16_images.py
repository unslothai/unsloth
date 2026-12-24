# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Float32 image GGUF denoisers and Qwen-Image on Turing / Volta: block Linears and attention run in float16 (CPU, tiny models)."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import threading
import types
from typing import Any

import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "QwenImageTransformer2DModel"):
    pytest.skip(reason = "needs a diffusers release that ships Qwen-Image", allow_module_level = True)

from diffusers.quantizers.gguf import utils as gguf_utils  # noqa: E402

from core.inference import diffusion as dmod  # noqa: E402
from core.inference import diffusion_adaln_precompute as adaln  # noqa: E402
from core.inference import diffusion_flux3_half_attn as cards  # noqa: E402
from core.inference import (  # noqa: E402
    diffusion_fp16_attention,
    diffusion_gguf_fp16,
    diffusion_int8_attention_dispatch,
    diffusion_moss_image,
)

LINEAR = torch.nn.functional.linear


def _quantize_linear(linear: torch.nn.Linear, qtype: Any) -> Any:
    data = gguf.quants.quantize(linear.weight.detach().float().numpy(), qtype)
    new = gguf_utils.GGUFLinear(
        linear.in_features,
        linear.out_features,
        linear.bias is not None,
        compute_dtype = torch.float32,
    )
    new.weight = gguf_utils.GGUFParameter(torch.from_numpy(data.copy()), quant_type = qtype)
    new.bias = linear.bias
    return new


def _quantize_roots(roots: tuple, qtype: Any = gguf.GGMLQuantizationType.Q8_0) -> int:
    count = 0
    for root in roots:
        for name, module in list(root.named_modules()):
            if type(module) is torch.nn.Linear and module.in_features % 32 == 0:
                parent, _, leaf = name.rpartition(".")
                owner = root.get_submodule(parent) if parent else root
                setattr(owner, leaf, _quantize_linear(module, qtype))
                count += 1
    return count


def _qwen_dit(*, zero_cond_t: bool = False, gguf_qtype: Any = None) -> Any:
    torch.manual_seed(0)
    dit = diffusers.QwenImageTransformer2DModel(
        patch_size = 2,
        in_channels = 16,
        out_channels = 4,
        num_layers = 2,
        attention_head_dim = 32,
        num_attention_heads = 2,
        joint_attention_dim = 64,
        axes_dims_rope = (8, 12, 12),
        zero_cond_t = zero_cond_t,
    ).eval()
    if gguf_qtype is not None:
        assert _quantize_roots((dit.transformer_blocks,), gguf_qtype) > 0
    return types.SimpleNamespace(transformer = dit)


def _run_qwen(
    pipe: Any,
    *,
    masked: bool = True,
    zero_cond_t: bool = False,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    img_tokens = 16 if not zero_cond_t else 24
    shapes = [[(1, 4, 4)]] if not zero_cond_t else [[(1, 4, 4), (1, 2, 4)]]
    mask = None
    if masked:
        mask = torch.tensor([[1, 1, 1, 0, 0]], dtype = torch.long)
    with torch.inference_mode():
        return pipe.transformer(
            hidden_states = torch.randn(1, img_tokens, 16, generator = g),
            encoder_hidden_states = torch.randn(1, 5, 64, generator = g),
            encoder_hidden_states_mask = mask,
            timestep = torch.tensor([0.5]),
            img_shapes = shapes,
            return_dict = False,
        )[0]


def _krea_dit(gguf_qtype: Any = gguf.GGMLQuantizationType.Q8_0) -> Any:
    if not hasattr(diffusers, "Krea2Transformer2DModel"):
        pytest.skip("needs Krea2Transformer2DModel")
    torch.manual_seed(0)
    dit = diffusers.Krea2Transformer2DModel(
        in_channels = 8,
        num_layers = 2,
        attention_head_dim = 32,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        intermediate_size = 64,
        timestep_embed_dim = 16,
        text_hidden_dim = 64,
        num_text_layers = 3,
        text_num_attention_heads = 2,
        text_num_key_value_heads = 2,
        text_intermediate_size = 64,
        num_layerwise_text_blocks = 1,
        num_refiner_text_blocks = 1,
        axes_dims_rope = (8, 12, 12),
    ).eval()
    with torch.no_grad():
        for p in dit.parameters():
            p.normal_(0, 0.05)
    if gguf_qtype is not None:
        assert (
            _quantize_roots(
                (
                    dit.transformer_blocks,
                    dit.text_fusion.layerwise_blocks,
                    dit.text_fusion.refiner_blocks,
                ),
                gguf_qtype,
            )
            > 0
        )
    return types.SimpleNamespace(transformer = dit)


def _run_krea(pipe: Any) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    mask = torch.tensor([[True, True, True, True, False, False]])
    hh, ww = torch.meshgrid(torch.arange(4), torch.arange(4), indexing = "ij")
    img = torch.stack([torch.zeros_like(hh), hh, ww], dim = -1).reshape(-1, 3)
    pos = torch.cat([torch.zeros(6, 3, dtype = img.dtype), img])
    with torch.inference_mode():
        return pipe.transformer(
            hidden_states = torch.randn(1, 16, 8, generator = g),
            encoder_hidden_states = torch.randn(1, 6, 3, 64, generator = g),
            timestep = torch.full((1,), 0.5),
            position_ids = pos,
            encoder_attention_mask = mask,
            return_dict = False,
        )[0]


def _moss_dit(gguf_qtype: Any = gguf.GGMLQuantizationType.Q8_0) -> Any:
    torch.manual_seed(0)
    dit = diffusion_moss_image.MOSSImageTransformer(
        dim = 128,
        ffn_dim = 256,
        num_heads = 2,
        num_layers = 2,
        text_dim = 64,
    ).eval()
    if gguf_qtype is not None:
        assert _quantize_roots((dit.layers, dit.text_embedder.blocks), gguf_qtype) > 0
    return types.SimpleNamespace(transformer = dit)


def _run_moss(pipe: Any) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    with torch.inference_mode():
        return pipe.transformer(
            torch.randn(1, 128, 4, 4, generator = g),
            torch.tensor([500.0]),
            torch.randn(1, 6, 64, generator = g),
            return_dict = False,
        )[0]


def _distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.fixture
def turing(monkeypatch):
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    monkeypatch.delenv(diffusion_gguf_fp16.GGUF_FP16_ENV, raising = False)
    monkeypatch.delenv(diffusion_fp16_attention.FP16_ATTENTION_ENV, raising = False)
    monkeypatch.setattr(diffusion_gguf_fp16, "CALLS", [0])
    monkeypatch.setattr(diffusion_fp16_attention, "CALLS", [0])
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


def test_qwen_image_dense_float32_attends_in_float16_on_turing(turing):
    from diffusers.models.transformers import transformer_qwenimage

    before = transformer_qwenimage.dispatch_attention_fn
    pipe = _qwen_dit()
    exact = _run_qwen(pipe, masked = True)
    assert diffusion_fp16_attention.install_image(pipe, "cuda")
    assert transformer_qwenimage.dispatch_attention_fn is diffusion_fp16_attention._attention
    half = _run_qwen(pipe, masked = True)
    assert diffusion_fp16_attention.CALLS[0] == 2
    assert half.dtype == torch.float32 and torch.isfinite(half).all()
    assert _distance(half, exact) < 2e-3
    diffusion_fp16_attention.uninstall()
    assert transformer_qwenimage.dispatch_attention_fn is before
    assert torch.equal(_run_qwen(pipe, masked = True), exact)


def test_qwen_image_unbounded_added_norm_refuses_float16_attention(turing):
    pipe = _qwen_dit()
    head_dim = 32
    assert diffusion_fp16_attention.largest_value(pipe.transformer) == pytest.approx(
        math.sqrt(head_dim)
    )
    with torch.no_grad():
        attn = pipe.transformer.transformer_blocks[1].attn
        attn.norm_added_q.weight[0] = -800.0
        attn.norm_added_k.weight[0] = 800.0
    assert diffusion_fp16_attention.largest_value(pipe.transformer) == pytest.approx(
        800.0 * 800.0 * math.sqrt(head_dim)
    )
    assert not diffusion_fp16_attention.install_image(pipe, "cuda")


@pytest.mark.parametrize("zero_cond_t", [False, True])
@pytest.mark.parametrize("qname", ["Q8_0", "Q4_0"])
def test_qwen_image_gguf_multiplies_and_attends_in_float16(turing, matmuls, zero_cond_t, qname):
    qtype = getattr(gguf.GGMLQuantizationType, qname)
    exact = _run_qwen(_qwen_dit(zero_cond_t = zero_cond_t, gguf_qtype = qtype), zero_cond_t = zero_cond_t)
    pipe = _qwen_dit(zero_cond_t = zero_cond_t, gguf_qtype = qtype)
    linears = [
        m for m in pipe.transformer.transformer_blocks.modules() if type(m).__name__ == "GGUFLinear"
    ]
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe, "cuda:0") == len(linears) == 28
    matmuls.clear()
    out = _run_qwen(pipe, zero_cond_t = zero_cond_t)
    assert matmuls.count(torch.float16) == len(linears)
    assert diffusion_fp16_attention.CALLS[0] == 2
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert _distance(out, exact) < 2e-3

    # Closer to exact float32 than bfloat16 block compute.
    brain = _qwen_dit(zero_cond_t = zero_cond_t, gguf_qtype = qtype)
    for m in brain.transformer.transformer_blocks.modules():
        if type(m).__name__ == "GGUFLinear":
            m.compute_dtype = torch.bfloat16
            stock = type(m).forward
            m.forward = lambda x, m = m, stock = stock: stock(m, x.to(torch.bfloat16)).to(x.dtype)
    assert (
        0 < _distance(out, exact) < _distance(_run_qwen(brain, zero_cond_t = zero_cond_t), exact) / 3
    )


@pytest.mark.parametrize("family", ["krea2", "moss"])
def test_krea2_and_moss_gguf_blocks_and_text_refiners_multiply_in_float16(turing, matmuls, family):
    make, run, expected_layers, expected_attn = (
        (_krea_dit, _run_krea, 32, 4) if family == "krea2" else (_moss_dit, _run_moss, 22, 4)
    )
    exact = run(make())
    pipe = make()
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe, "cuda:0") == expected_layers
    matmuls.clear()
    out = run(pipe)
    assert matmuls.count(torch.float16) == expected_layers
    assert diffusion_fp16_attention.CALLS[0] == expected_attn
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    assert _distance(out, exact) < 2e-3


def test_adaln_precompute_and_independent_kill_switches_cooperate(turing, matmuls, monkeypatch):
    from core.inference.diffusion_autoopt import patches

    pipe = _qwen_dit(zero_cond_t = True, gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    exact = _run_qwen(
        _qwen_dit(zero_cond_t = True, gguf_qtype = gguf.GGMLQuantizationType.Q8_0), zero_cond_t = True
    )

    target = types.SimpleNamespace(torch_device = "cuda", dtype = torch.float32)
    ctx = patches.PatchContext(pipe = pipe, target = target, device = "cuda", explicit_off = False)
    assert patches.install_stage(patches.STAGE_LOAD, ctx).get("moss_fp16_attn") is True

    # Installed before gguf_fp16 so modulation GGUFLinears are not rejected as hook-bound.
    assert adaln.install(pipe.transformer, pipe, offloaded = True, requested = "on") is True
    # 2 blocks * (14 total - 2 AdaLN modulation Linears moved to host tables) = 24 live per-step Linears.
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe, "cuda", attention = False) == 24
    matmuls.clear()
    out = _run_qwen(pipe, zero_cond_t = True)
    assert matmuls.count(torch.float16) == 24
    assert diffusion_fp16_attention.CALLS[0] == 2
    assert _distance(out, exact) < 2e-3
    dmod._uninstall_fused_dit_patches()

    # UNSLOTH_DIFFUSION_GGUF_FP16=0 keeps float32 GGUF matmuls WITHOUT wiping STAGE_LOAD float16 attention.
    monkeypatch.setenv(diffusion_gguf_fp16.GGUF_FP16_ENV, "0")
    pipe2 = _qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    ctx2 = patches.PatchContext(pipe = pipe2, target = target, device = "cuda", explicit_off = False)
    assert patches.install_stage(patches.STAGE_LOAD, ctx2).get("moss_fp16_attn") is True
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe2, "cuda", attention = False) == 0
    diffusion_fp16_attention.CALLS[0] = 0
    matmuls.clear()
    _run_qwen(pipe2)
    assert torch.float16 not in matmuls
    assert diffusion_fp16_attention.CALLS[0] == 2
    dmod._uninstall_fused_dit_patches()

    # UNSLOTH_DIFFUSION_FP16_ATTENTION=0 keeps float32 attention while GGUF matmuls still run in float16.
    monkeypatch.delenv(diffusion_gguf_fp16.GGUF_FP16_ENV, raising = False)
    monkeypatch.setenv(diffusion_fp16_attention.FP16_ATTENTION_ENV, "0")
    pipe3 = _qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    ctx3 = patches.PatchContext(pipe = pipe3, target = target, device = "cuda", explicit_off = False)
    assert patches.install_stage(patches.STAGE_LOAD, ctx3).get("moss_fp16_attn") is False
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe3, "cuda", attention = False) == 28
    diffusion_fp16_attention.CALLS[0] = 0
    matmuls.clear()
    _run_qwen(pipe3)
    assert matmuls.count(torch.float16) == 28
    assert diffusion_fp16_attention.CALLS[0] == 0


def _write_qwen_gguf_fixture(tmp_path):
    base, picks = tmp_path / "base", tmp_path / "picks"
    picks.mkdir()
    model = _qwen_dit().transformer
    model.save_config(str(base / "transformer"))
    (base / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "QwenImagePipeline",
                "transformer": ["diffusers", "QwenImageTransformer2DModel"],
            }
        )
    )
    gguf_path = picks / "qwen-image-Q8_0.gguf"
    q8 = gguf.GGMLQuantizationType.Q8_0
    writer = gguf.GGUFWriter(str(gguf_path), "qwen_image")
    for name, tensor in model.state_dict().items():
        arr = tensor.detach().float().numpy()
        if arr.ndim == 2 and arr.shape[1] % 32 == 0 and name.startswith("transformer_blocks."):
            writer.add_tensor(name, gguf.quants.quantize(arr, q8), raw_dtype = q8)
        else:
            writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return base, picks


class _TinyQwenPipe:
    def __init__(self, transformer):
        self.transformer = transformer
        self.vae = None
        self.text_encoder = None
        self.scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift = 3.0)
        self.components = {"transformer": transformer, "scheduler": self.scheduler}

    def to(self, *args, **kwargs):
        return self

    def __call__(
        self,
        *,
        prompt = None,
        negative_prompt = None,
        width = 64,
        height = 64,
        num_inference_steps = 1,
        true_cfg_scale = None,
        guidance_scale = None,
        num_images_per_prompt = 1,
        callback_on_step_end = None,
        **kwargs,
    ):
        g = torch.Generator().manual_seed(7)
        out = self.transformer(
            hidden_states = torch.randn(1, 16, 16, generator = g),
            encoder_hidden_states = torch.randn(1, 5, 64, generator = g),
            encoder_hidden_states_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype = torch.long),
            timestep = torch.tensor([0.5]),
            img_shapes = [[(1, 4, 4)]],
            return_dict = False,
        )[0]
        assert out.dtype == torch.float32 and torch.isfinite(out).all()
        from PIL import Image

        return types.SimpleNamespace(
            images = [Image.new("RGB", (16, 16)) for _ in range(num_images_per_prompt)]
        )


def test_diffusion_backend_loads_gguf_on_turing_before_placement_and_restores_on_unload_or_error(
    turing, matmuls, monkeypatch, tmp_path
):
    from diffusers.models.transformers import transformer_qwenimage

    base, picks = _write_qwen_gguf_fixture(tmp_path)
    stock_dispatch = diffusion_int8_attention_dispatch.original_dispatch()
    monkeypatch.setattr(transformer_qwenimage, "dispatch_attention_fn", stock_dispatch)

    real_target = dmod.resolve_diffusion_device_target
    monkeypatch.setattr(
        dmod,
        "resolve_diffusion_device_target",
        lambda *a, **k: dataclasses.replace(real_target(*a, **k), dtype = torch.float16),
    )
    monkeypatch.setattr(
        diffusers.QwenImagePipeline,
        "from_pretrained",
        classmethod(lambda cls, repo, **kw: _TinyQwenPipe(kw["transformer"])),
    )
    order: list[str] = []
    real_install = diffusion_gguf_fp16.install_gguf_fp16

    def tracked_install(*args, **kwargs):
        n = real_install(*args, **kwargs)
        if n > 0:
            order.append(f"gguf_fp16:{n}")
        return n

    monkeypatch.setattr(diffusion_gguf_fp16, "install_gguf_fp16", tracked_install)
    monkeypatch.setattr(
        dmod,
        "apply_memory_plan",
        lambda *a, **k: order.append("placement") or ("none", False),
    )

    backend = dmod.DiffusionBackend()
    load_kw = dict(
        gguf_filename = "qwen-image-Q8_0.gguf",
        base_repo = str(base),
        family_override = "qwen-image",
        local_files_only = True,
    )
    status = backend.load_pipeline(str(picks), **load_kw)
    assert status["loaded"] is True
    assert status["dtype"] == "float32"  # promoted from target.dtype == float16
    assert "gguf_fp16" in status["speed_optims"]
    assert order == ["gguf_fp16:28", "placement"]
    assert transformer_qwenimage.dispatch_attention_fn is diffusion_fp16_attention._attention

    matmuls.clear()
    diffusion_fp16_attention.CALLS[0] = 0
    gen = backend.generate(prompt = "a red bicycle", width = 256, height = 256, steps = 1)
    assert len(gen["images"]) == 1
    assert matmuls.count(torch.float16) == 28
    assert diffusion_fp16_attention.CALLS[0] == 2

    backend.unload()
    assert transformer_qwenimage.dispatch_attention_fn is stock_dispatch

    # speed_mode="off" keeps exact float32 matmuls and attention.
    order.clear()
    status_off = backend.load_pipeline(str(picks), speed_mode = "off", **load_kw)
    assert "gguf_fp16" not in status_off["speed_optims"]
    assert order == ["placement"]
    assert transformer_qwenimage.dispatch_attention_fn is stock_dispatch
    matmuls.clear()
    backend.generate(prompt = "a red bicycle", width = 256, height = 256, steps = 1)
    assert torch.float16 not in matmuls
    backend.unload()

    # A failed placement rolls back the global attention wrapper too.
    def boom(*args, **kwargs):
        raise RuntimeError("simulated placement failure")

    monkeypatch.setattr(dmod, "apply_memory_plan", boom)
    with pytest.raises(RuntimeError, match = "simulated placement failure"):
        backend.load_pipeline(str(picks), **load_kw)
    assert transformer_qwenimage.dispatch_attention_fn is stock_dispatch


def test_qwen_image_gguf_lora_adds_float32_delta_and_non_turing_cards_stay_float32(
    turing, matmuls, monkeypatch
):
    peft = pytest.importorskip("peft")
    pipe = _qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe, "cuda:0") == 28
    block = pipe.transformer.transformer_blocks[0]
    x = torch.randn(1, 5, block.attn.to_q.in_features)
    with torch.inference_mode():
        base = block.attn.to_q(x)
    block.attn = peft.get_peft_model(
        block.attn,
        peft.LoraConfig(target_modules = ["to_q"], init_lora_weights = "gaussian", r = 2),
    ).base_model.model
    layer = block.attn.to_q
    layer.lora_B["default"].weight.data.fill_(0.5)
    matmuls.clear()
    with torch.inference_mode():
        delta = layer(x) - base
        want = layer.lora_B["default"](layer.lora_A["default"](x)) * layer.scaling["default"]
    assert matmuls[0] == torch.float16
    assert _distance(delta, want) < 1e-3
    diffusion_fp16_attention.uninstall()

    # TU11x GTX 1650 (no tensor cores) and Ampere+ bf16 cards keep exact float32.
    pipe_tu11x = _qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce GTX 1650")
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe_tu11x, "cuda:0") == 0
    assert not diffusion_fp16_attention.install_image(pipe_tu11x, "cuda:0")
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 3070")
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe_tu11x, "cuda:0") == 0
    assert not diffusion_fp16_attention.install_image(pipe_tu11x, "cuda:0")


def test_a_copy_for_a_second_card_multiplies_with_its_own_weights(turing, matmuls):
    pipe = _qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe, "cuda:0") == 28
    layer = pipe.transformer.transformer_blocks[0].attn.to_q
    weight = layer.weight
    layer.weight = None  # deepcopy of a GGUFParameter is diffusers' own problem
    twin = copy.deepcopy(layer)
    layer.weight = weight
    assert twin.forward.__self__ is twin
    twin.weight = gguf_utils.GGUFParameter(
        torch.zeros_like(weight.as_tensor()), quant_type = weight.quant_type
    )
    x = torch.randn(1, 5, layer.in_features)
    with torch.inference_mode():
        zero = torch.zeros(layer.out_features) if twin.bias is None else twin.bias
        assert torch.allclose(twin(x), zero.expand(1, 5, -1), atol = 1e-3)
        assert not torch.allclose(layer(x), twin(x), atol = 1e-3)


def test_offload_hooks_run_around_the_float16_layers(turing, matmuls):
    from diffusers.hooks import ModelHook
    from diffusers.hooks.hooks import HookRegistry

    exact = _run_qwen(_qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0))
    pipe = _qwen_dit(gguf_qtype = gguf.GGMLQuantizationType.Q8_0)
    assert diffusion_gguf_fp16.install_gguf_fp16(pipe, "cuda:0") == 28
    seen: list = []

    class Seen(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            seen.append(module)
            return args, kwargs

    for block in pipe.transformer.transformer_blocks:
        for m in block.modules():
            if type(m).__name__ == "GGUFLinear":
                HookRegistry.check_if_exists_or_initialize(m).register_hook(Seen(), "seen")
    matmuls.clear()
    out = _run_qwen(pipe)
    assert len(seen) == matmuls.count(torch.float16) == 28
    assert _distance(out, exact) < 2e-3


@pytest.mark.parametrize("peak, kept", [(63.0, True), (800.0, False)])
def test_a_controlnet_without_a_proven_bound_ends_float16_attention(
    turing, monkeypatch, tmp_path, peak, kept
):
    from core.inference.diffusion_controlnet import ResolvedControlNet
    from core.inference.diffusion_families import detect_family

    pipe = _qwen_dit()
    assert diffusion_fp16_attention.install_image(pipe, "cuda")
    net = _qwen_dit().transformer
    with torch.no_grad():
        for m in net.modules():
            if type(m).__name__ == "RMSNorm":
                m.weight.fill_(peak)
    monkeypatch.setattr(
        diffusers.QwenImageControlNetModel, "from_pretrained", classmethod(lambda cls, *a, **k: net)
    )
    backend = dmod.DiffusionBackend()
    monkeypatch.setattr(backend, "_from_pipe_no_recast", lambda pipe, cls, **kw: pipe)
    monkeypatch.setattr(dmod.prompt_cache, "install", lambda *a, **k: None)
    state = types.SimpleNamespace(
        family = detect_family("unsloth/Qwen-Image-2512-GGUF"),
        pipe = types.SimpleNamespace(transformer = pipe.transformer, encode_prompt = None),
        repo_id = "x",
        device = "cpu",
        dtype = "float32",
        hf_token = None,
        offload_policy = "none",
        cpu_offload = False,
    )
    backend._state = state
    backend._controlnet_pipe(
        state, ResolvedControlNet("x", str(tmp_path), is_local = True), threading.Event()
    )
    assert diffusion_fp16_attention.installed() is kept
