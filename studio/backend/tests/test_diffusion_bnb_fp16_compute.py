# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""bnb 4-bit image pipelines on Turing / Volta compute in float16: the published files store bfloat16 (CPU, tiny models)."""

from __future__ import annotations

import json
import sys
import types

import pytest

from core.inference import diffusion_flux3_half_attn as cards
from core.inference.diffusion import DiffusionBackend

from .test_diffusion_backend import _FakePipe, _FakePipeline, fake_runtime  # noqa: F401 - fixture

# quantization_config of unsloth/Z-Image-Turbo-unsloth-bnb-4bit and unsloth/Qwen-Image-2512-unsloth-bnb-4bit
PUBLISHED = {
    "quant_method": "bitsandbytes",
    "load_in_4bit": True,
    "load_in_8bit": False,
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_quant_storage": "uint8",
}


class _Device:
    index = None

    def __init__(self, name):
        self.type = str(name).split(":")[0]

    def __str__(self):
        return self.type


class _Bnb4bit:
    def __init__(self, dtype):
        self.compute_dtype = dtype


class _Component:
    def __init__(self, dtype):
        self.layers = [_Bnb4bit(dtype), _Bnb4bit(dtype)]

    def modules(self):
        return iter([self, *self.layers])


def _studio_load(monkeypatch, tmp_path, card_name, **kwargs):
    """The real ``load_pipeline`` on a fake float16-only card, over a fake 4-bit pipeline; its 4-bit layers."""
    torch = sys.modules["torch"]
    torch.device = _Device
    torch.cuda.get_device_name = lambda device = None: card_name
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    bnb = types.ModuleType("bitsandbytes")
    bnb.nn = types.SimpleNamespace(Linear4bit = _Bnb4bit)
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)
    pipe = _FakePipe()
    pipe.components = {n: _Component(torch.bfloat16) for n in ("text_encoder", "transformer")}
    monkeypatch.setattr(_FakePipeline, "from_pretrained", classmethod(lambda cls, base, **k: pipe))
    backend = DiffusionBackend()
    monkeypatch.setattr(backend, "_pick_device_and_dtype", lambda: ("cuda", torch.float16))
    status = backend.load_pipeline(
        "unsloth/Z-Image-Turbo-unsloth-bnb-4bit",
        model_kind = "pipeline",
        _base_local_dir = str(tmp_path),
        **kwargs,
    )
    assert status["loaded"] is True
    layers = [layer for c in pipe.components.values() for layer in c.layers]
    backend.unload()
    return torch, layers


def test_a_studio_load_on_a_turing_card_computes_in_float16(fake_runtime, monkeypatch, tmp_path):  # noqa: F811
    torch, layers = _studio_load(monkeypatch, tmp_path, "Tesla T4")
    assert [layer.compute_dtype for layer in layers] == [torch.float16] * 4


@pytest.mark.parametrize("why", ["gtx16", "speed_off", "switch"])
def test_a_studio_load_keeps_the_stored_dtype(fake_runtime, monkeypatch, tmp_path, why):  # noqa: F811
    if why == "switch":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_BNB_FP16_COMPUTE", "0")
    name = "NVIDIA GeForce GTX 1660 Ti" if why == "gtx16" else "Tesla T4"
    kwargs = {"speed_mode": "off"} if why == "speed_off" else {}
    torch, layers = _studio_load(monkeypatch, tmp_path, name, **kwargs)
    assert [layer.compute_dtype for layer in layers] == [torch.bfloat16] * 4


# Real libraries from here on.


@pytest.fixture
def bnb():
    module = pytest.importorskip("bitsandbytes")
    if not hasattr(getattr(module, "nn", None), "Params4bit"):
        pytest.skip(reason = "bitsandbytes is stubbed by a neighbouring test, no real 4-bit layer")
    return module


@pytest.fixture
def turing(monkeypatch):
    import torch
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 2070")


@pytest.fixture
def matmuls(bnb, monkeypatch):
    """dtype of the input each 4-bit matmul receives."""
    seen = []
    stock = bnb.matmul_4bit

    def matmul_4bit(A, B, *args, **kwargs):
        seen.append(A.dtype)
        return stock(A, B, *args, **kwargs)

    monkeypatch.setattr(bnb, "matmul_4bit", matmul_4bit)
    return seen


def _install(*components, **kwargs):
    from core.inference.diffusion_bnb_fp16_compute import install_bnb_fp16_compute
    pipe = types.SimpleNamespace(components = {str(i): c for i, c in enumerate(components)})
    return install_bnb_fp16_compute(pipe, "cuda:0", **kwargs)


def _four_bit(
    bnb,
    module,
    dtype,
    skip = (),
):
    """``module`` in ``dtype`` with its Linears as the published files hold them: NF4 with bfloat16 compute."""
    import torch

    module = module.eval().requires_grad_(False).to(dtype)
    for name, parent in list(module.named_modules()):
        for leaf, child in list(parent.named_children()):
            if type(child) is not torch.nn.Linear or any(s in f"{name}.{leaf}" for s in skip):
                continue
            bias = child.bias is not None
            new = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias,
                compute_dtype = torch.bfloat16,
                quant_type = "nf4",
            )
            new.weight = bnb.nn.Params4bit(
                child.weight.float().clone(), quant_type = "nf4", requires_grad = False
            )
            new.bias = child.bias
            new = new.to("cpu")
            new.support_avx512bf16_for_cpu = False  # it repacks the weight in place
            setattr(parent, leaf, new)
    return module


def _layers(bnb, module):
    return [m for m in module.modules() if isinstance(m, bnb.nn.Linear4bit)]


def _compute(bnb, module, dtype):
    for layer in _layers(bnb, module):
        layer.compute_dtype = dtype


def _distance(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def _z_image():
    import torch
    from diffusers import ZImageTransformer2DModel

    torch.manual_seed(0)
    return ZImageTransformer2DModel(
        in_channels = 4,
        dim = 64,
        n_layers = 2,
        n_refiner_layers = 1,
        n_heads = 2,
        n_kv_heads = 2,
        cap_feat_dim = 32,
        axes_dims = [8, 12, 12],
        axes_lens = [64, 32, 32],
    )


def _run_z_image(model):
    import torch

    g = torch.Generator().manual_seed(1)
    # the encoder of a pre-quantized pipeline stays in bfloat16
    caption = torch.randn(9, 32, generator = g).to(torch.bfloat16)
    image = torch.randn(4, 1, 8, 8, generator = g).to(model.dtype)
    with torch.inference_mode():
        return model([image], torch.tensor([0.4]), [caption], return_dict = False)[0][0]


def test_diffusers_keeps_the_stored_dtype_of_a_published_file(
    bnb, turing, matmuls, tmp_path, monkeypatch
):
    """The premise, on the installed diffusers: a float16 load of a 4-bit file multiplies in bfloat16."""
    import torch
    from diffusers import ZImageTransformer2DModel
    from diffusers.quantizers.bitsandbytes import BnB4BitDiffusersQuantizer as Quantizer
    from safetensors.torch import save_file

    skip = ["all_x_embedder", "cap_embedder", "t_embedder", "all_final_layer"]
    model = _four_bit(bnb, _z_image(), torch.bfloat16, skip)
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(
        state, str(tmp_path / "diffusion_pytorch_model.safetensors"), metadata = {"format": "pt"}
    )
    config = {k: v for k, v in dict(model.config).items() if not k.startswith("_")}
    config["_class_name"] = "ZImageTransformer2DModel"
    config["quantization_config"] = {**PUBLISHED, "llm_int8_skip_modules": skip}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(Quantizer, "validate_environment", lambda self, *a, **k: None)
    monkeypatch.setattr(Quantizer, "update_device_map", lambda self, device_map: {"": "cpu"})
    loaded = ZImageTransformer2DModel.from_pretrained(str(tmp_path), torch_dtype = torch.float16)
    layers = _layers(bnb, loaded)
    for layer in layers:
        layer.support_avx512bf16_for_cpu = False
    assert layers and loaded.dtype == torch.float16

    _run_z_image(loaded)
    assert matmuls == [torch.bfloat16] * len(layers)
    matmuls.clear()
    assert _install(loaded) == len(layers)
    out = _run_z_image(loaded)
    assert matmuls == [torch.float16] * len(layers)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()


def test_float16_pipeline_is_closer_to_float32_compute(bnb, turing):
    import torch
    from core.inference.diffusion_fp16_guard import install_fp16_guard

    skip = ("all_x_embedder", "cap_embedder", "t_embedder", "all_final_layer")
    model = _four_bit(bnb, _z_image(), torch.float16, skip)
    assert (
        install_fp16_guard(model, "rescale_post_norm", torch.float16) == 4
    )  # as a Turing load of Z-Image
    brain = _run_z_image(model)
    _compute(bnb, model, torch.float32)
    exact = _run_z_image(model)
    _compute(bnb, model, torch.bfloat16)
    _install(model)
    assert _distance(_run_z_image(model), exact) < 0.5 * _distance(brain, exact)


def test_float32_pipeline_multiplies_in_float16_and_stays_float32(bnb, turing, matmuls):
    import torch
    from diffusers import QwenImageTransformer2DModel

    torch.manual_seed(0)
    model = QwenImageTransformer2DModel(
        patch_size = 2,
        in_channels = 16,
        out_channels = 4,
        num_layers = 2,
        attention_head_dim = 32,
        num_attention_heads = 2,
        joint_attention_dim = 32,
        axes_dims_rope = (8, 12, 12),
    )
    model = _four_bit(
        bnb, model, torch.float32, ("img_in", "txt_in", "proj_out", "norm_out", "time_text_embed")
    )

    def run():
        g = torch.Generator().manual_seed(1)
        with torch.inference_mode():
            return model(
                hidden_states = torch.randn(1, 16, 16, generator = g),
                encoder_hidden_states = torch.randn(1, 5, 32, generator = g),
                encoder_hidden_states_mask = torch.ones(1, 5, dtype = torch.long),
                timestep = torch.tensor([0.5]),
                img_shapes = [[(1, 4, 4)]],
                return_dict = False,
            )[0]

    brain = run()
    _compute(bnb, model, torch.float32)
    exact = run()
    _compute(bnb, model, torch.bfloat16)
    count = _install(model)
    matmuls.clear()
    half = run()
    assert count == len(_layers(bnb, model)) > 0
    assert set(matmuls) == {torch.float16}
    assert half.dtype == torch.float32
    assert _distance(half, exact) < 0.5 * _distance(brain, exact)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("size", [1.0, 1e4, 1e7])
def test_large_inputs_do_not_overflow(bnb, turing, matmuls, bias, dtype, size):
    import torch

    torch.manual_seed(0)
    model = _four_bit(bnb, torch.nn.Sequential(torch.nn.Linear(64, 64, bias = bias)), torch.float32)
    x = (size * torch.randn(2, 7, 64)).to(getattr(torch, dtype))
    _compute(bnb, model, torch.float32)
    exact = model(x.float())
    _compute(bnb, model, torch.bfloat16)
    assert _install(model) == 1
    matmuls.clear()
    out = model(x)
    assert matmuls == [torch.float16]
    assert out.dtype == x.dtype and torch.isfinite(out).all()
    assert _distance(out, exact) < (2e-3 if dtype == "float32" else 4e-3)


def test_a_bfloat16_text_encoder_keeps_its_output_dtype(bnb, turing, matmuls):
    import torch
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(0)
    model = Qwen3Model(
        Qwen3Config(
            vocab_size = 32,
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 4,
            head_dim = 16,
        )
    )
    model = _four_bit(bnb, model, torch.bfloat16)
    ids = torch.arange(6)[None]
    before = model(ids).last_hidden_state
    count = _install(model)
    matmuls.clear()
    after = model(ids).last_hidden_state
    assert matmuls == [torch.float16] * count and count == 14
    assert after.dtype == torch.bfloat16 and _distance(after, before) < 0.05


def test_a_card_with_bfloat16_keeps_the_stored_dtype(bnb, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (8, 6))
    model = _four_bit(bnb, torch.nn.Sequential(torch.nn.Linear(64, 64)), torch.float32)
    assert _install(model) == 0
    assert _layers(bnb, model)[0].compute_dtype == torch.bfloat16 and "forward" not in vars(
        model[0]
    )


def test_a_lora_on_a_4_bit_layer_adds_its_delta(bnb, turing, matmuls):
    import torch

    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    model = _four_bit(bnb, torch.nn.Sequential(torch.nn.Linear(64, 64)), torch.float32)
    _install(model)
    x = torch.randn(1, 5, 64)
    with torch.inference_mode():
        base = model(x)
    tuned = peft.get_peft_model(
        model, peft.LoraConfig(target_modules = ["0"], init_lora_weights = "gaussian", r = 2)
    )
    layer = tuned.base_model.model[0]
    layer.lora_B["default"].weight.data.fill_(0.5)
    matmuls.clear()
    with torch.inference_mode():
        delta = tuned(x) - base
        want = layer.lora_B["default"](layer.lora_A["default"](x)) * layer.scaling["default"]
    assert matmuls == [torch.float16]
    assert _distance(delta, want) < 1e-3


def test_group_offload_keeps_the_float16_matmuls(bnb, turing, matmuls):
    """Hooks added after the install wrap the new forward and re-point ``weight.data`` around every call."""
    import torch
    from diffusers.hooks import HookRegistry, ModelHook

    model = _four_bit(
        bnb, torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 64)), torch.float32
    )
    x = torch.randn(1, 5, 64)
    _compute(bnb, model, torch.float32)
    exact = model(x)
    _compute(bnb, model, torch.bfloat16)
    _install(model)
    host = {p: p.data for p in model.parameters()}

    class Move(ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            for p in module.parameters():
                p.data = host[p].clone()
            return args, kwargs

        def post_forward(self, module, output):
            for p in module.parameters():
                p.data = host[p]
            return output

    for layer in model:
        HookRegistry.check_if_exists_or_initialize(layer).register_hook(Move(), "move")
    matmuls.clear()
    outs = [model(x) for _ in range(2)]
    assert matmuls == [torch.float16] * 4
    assert all(_distance(out, exact) < 2e-3 for out in outs)


@pytest.mark.parametrize("bias", [False, True])
def test_a_row_does_not_depend_on_the_rows_beside_it(bnb, turing, bias):
    """One divisor per call would flush a small picture's values beside a large one's."""
    import torch

    torch.manual_seed(0)
    model = _four_bit(bnb, torch.nn.Sequential(torch.nn.Linear(64, 64, bias = bias)), torch.float32)
    x = torch.randn(4, 7, 64) * torch.tensor([1e-3, 1.0, 1e3, 1e7]).view(4, 1, 1)
    _compute(bnb, model, torch.float32)
    exact = model(x)
    _compute(bnb, model, torch.bfloat16)
    _install(model)
    batch = model(x)
    alone = torch.cat([model(row[None]) for row in x])
    for row in range(4):
        assert _distance(batch[row], exact[row]) < 2e-3
        assert _distance(batch[row], alone[row]) < 1e-6


def test_a_merged_lora_gets_a_new_bound(bnb, turing):
    """Merging requantizes the weight: the bound of the old one would let the product overflow."""
    import torch

    torch.manual_seed(0)
    model = _four_bit(bnb, torch.nn.Sequential(torch.nn.Linear(64, 64, bias = False)), torch.float32)
    _install(model)
    layer, x = model[0], torch.full((1, 3, 64), 100.0)
    assert torch.isfinite(model(x)).all()
    # as PEFT's Linear4bit.merge does on a GPU
    merged = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state) + 50.0
    fields = {**layer.weight.__dict__, "bnb_quantized": False, "requires_grad": False}
    layer.weight = bnb.nn.Params4bit(merged, **fields).to("cpu")
    want = x @ bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state).float().T
    assert want.abs().max() > 4 * 65504
    assert _distance(model(x), want) < 2e-3
