# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-VL patch embed as a matmul: the torch / cuDNN gate, exactness against Conv3d, install rules (CPU)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from core.inference import diffusion_patch_embed as pe


class _Target:
    def __init__(self, device: str) -> None:
        self.device = device


class _Component(torch.nn.Module):
    def __init__(self, *children: torch.nn.Module) -> None:
        super().__init__()
        self.children_ = torch.nn.ModuleList(children)


class _Pipe:
    def __init__(self, **components) -> None:
        self.components = components


def _embed(
    cls_name: str = "Qwen3VLVisionPatchEmbed",
    *,
    p: int = 4,
    t: int = 2,
    out: int = 8,
    bias: bool = True,
    stride = None,
    dtype = torch.float32,
) -> torch.nn.Module:
    cls = type(cls_name, (torch.nn.Module,), {})
    module = cls()
    kernel = (t, p, p)
    module.proj = torch.nn.Conv3d(3, out, kernel, stride = stride or kernel, bias = bias).to(dtype)
    return module


@pytest.mark.parametrize(
    "version, cudnn, expected",
    [
        ("2.9.1+cu128", 91002, True),  # the pip wheel: cuDNN 9.10.2
        ("2.9.0+cu126", 91002, True),
        ("2.9.1", 90800, True),
        ("2.9.1", 91499, True),
        ("2.9.1+cu128", 91500, False),  # cuDNN 9.15+: torch 2.9 uses cuDNN again
        ("2.9.1+cu128", 92801, False),
        ("2.9.1", 90700, False),
        ("2.10.0+cu128", 91002, False),  # torch 2.10 dropped the check
        ("2.8.0+cu128", 91002, False),  # torch 2.8 never had it
        ("2.14.1+cu130", 92400, False),
        ("2.9.1", None, False),
        ("garbage", 91002, False),
    ],
)
def test_gate_matches_torch_29_use_cudnn_window(version, cudnn, expected):
    assert pe.conv3d_skips_cudnn(version, cudnn) is expected


@pytest.mark.parametrize(
    "version, runtime, compiled, expected",
    [
        (
            "2.9.0+cu128",
            91501,
            91002,
            True,
        ),  # 2.9.0 reads the compile-time 9.10.2 whatever is loaded
        ("2.9.0+cu128", 92801, 90800, True),
        ("2.9.0+cu128", 91002, 90700, False),
        ("2.9.1+cu128", 91501, 91002, False),  # 2.9.1 reads the runtime cuDNN
        ("2.9.1+cu128", 91002, 92801, True),
        ("2.9.0rc1", 91501, 91002, True),
    ],
)
def test_torch_290_gates_on_the_compile_time_cudnn(version, runtime, compiled, expected):
    assert pe.conv3d_skips_cudnn(version, runtime, compiled) is expected


@pytest.mark.parametrize(
    "p, out, bias", [(14, 1280, False), (16, 1152, True)]
)  # Qwen2.5-VL, Qwen3-VL
def test_linear_equals_conv3d(p, out, bias):
    gen = torch.Generator().manual_seed(0)
    conv = torch.nn.Conv3d(3, out, (2, p, p), stride = (2, p, p), bias = bias)
    x = torch.randn(64, 3, 2, p, p, generator = gen)
    with torch.no_grad():
        ref = conv(x)
        got = pe.patch_conv_as_linear(x, conv.weight, conv.bias)
        assert got.shape == ref.shape
        assert (got - ref).abs().max().item() < 1e-4
        x64, w64 = x.double(), conv.weight.double()
        b64 = None if conv.bias is None else conv.bias.double()
        oracle = F.conv3d(x64, w64, b64, stride = (2, p, p))
        assert (pe.patch_conv_as_linear(x64, w64, b64) - oracle).abs().max().item() < 1e-10
        xb, wb = x.bfloat16(), conv.weight.bfloat16()
        bb = None if conv.bias is None else conv.bias.bfloat16()
        got_b = pe.patch_conv_as_linear(xb, wb, bb).double()
        # bf16 matmul accumulates in fp32: within bf16 rounding of the fp64 oracle.
        assert (got_b - oracle).abs().max().item() <= 0.02 * max(1.0, oracle.abs().max().item())


def test_patched_forward_takes_the_matmul_only_for_half_cuda_patch_rows(monkeypatch):
    module = _embed(dtype = torch.bfloat16)
    pipe = _Pipe(text_encoder = _Component(module))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = True) == 1
    conv = module.proj
    x = torch.randn(5, 3, 2, 4, 4).bfloat16()
    stock = torch.nn.Conv3d.forward(conv, x)
    assert torch.equal(conv(x), stock)
    calls = []
    real = pe.patch_conv_as_linear
    monkeypatch.setattr(pe, "_is_cuda", lambda _x: True)
    monkeypatch.setattr(pe, "patch_conv_as_linear", lambda *a: calls.append(1) or real(*a))
    got = conv(x)
    assert calls == [1]
    assert got.shape == stock.shape
    assert (got.float() - stock.float()).abs().max().item() <= 0.0625
    # fp32, or a tensor that is not one patch per row, keeps the stock conv.
    conv32 = _embed().proj
    pe.install_patch_embed_linear(
        _Pipe(te = _Component(_embed_holder(conv32))), _Target("cuda"), affected = True
    )
    conv32(torch.randn(2, 3, 2, 4, 4))
    conv(torch.randn(1, 3, 4, 8, 8).bfloat16())
    assert calls == [1]


def _embed_holder(conv: torch.nn.Module) -> torch.nn.Module:
    holder = type("Qwen2_5_VisionPatchEmbed", (torch.nn.Module,), {})()
    holder.proj = conv
    return holder


def test_install_is_gated_and_idempotent(monkeypatch):
    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    module = _embed()
    pipe = _Pipe(text_encoder = _Component(module), vae = None)
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = False) == 0
    assert "forward" not in module.proj.__dict__
    assert pe.install_patch_embed_linear(pipe, _Target("mps"), affected = True) == 0
    assert pe.install_patch_embed_linear(pipe, _Target("cpu"), affected = True) == 0
    monkeypatch.setenv(pe.PATCH_EMBED_LINEAR_ENV, "0")
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = True) == 0
    monkeypatch.setenv(pe.PATCH_EMBED_LINEAR_ENV, "1")
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = False) == 1
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = False) == 0


def test_install_skips_everything_that_is_not_a_patchify_patch_embed(monkeypatch):
    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    overlapping = _embed(stride = (1, 2, 2))
    pointwise = _embed(p = 1, t = 1)
    other_class = _embed("CausalConv3dBlock")
    padded = _embed()
    padded.proj.padding = (0, 1, 1)
    pipe = _Pipe(a = _Component(overlapping, pointwise, other_class, padded))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = True) == 0


def test_real_transformers_qwen_vl_patch_embeds_are_matched():
    transformers = pytest.importorskip("transformers")
    del transformers
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionPatchEmbed
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

    q25 = Qwen2_5_VisionPatchEmbed(
        patch_size = 14, temporal_patch_size = 2, in_channels = 3, embed_dim = 32
    )
    q3 = Qwen3VLVisionPatchEmbed(Qwen3VLVisionConfig(hidden_size = 32, patch_size = 16))
    pipe = _Pipe(text_encoder = _Component(q25, q3))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), affected = True) == 2
    for embed, p in ((q25, 14), (q3, 16)):
        x = torch.randn(7, 3 * 2 * p * p)
        with torch.no_grad():
            out = embed(x)
            ref = torch.nn.Conv3d.forward(embed.proj, x.view(-1, 3, 2, p, p)).view(-1, 32)
        assert torch.equal(out, ref)


def test_diffusion_load_installs_it_after_the_vae_hooks():
    src = Path(pe.__file__).with_name("diffusion.py").read_text(encoding = "utf-8")
    tree = ast.parse(src)
    names = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "install_patch_embed_linear" in names
    assert src.index("install_vae_sync(pipe, target") < src.index(
        "install_patch_embed_linear(pipe, target"
    )


def _fake_build(monkeypatch, *, hip):
    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.13.0" if hip else "2.11.0+cu130")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


@pytest.mark.parametrize("rocm_only", [False, True])
def test_rocm_build_enables_it_in_auto_mode(monkeypatch, rocm_only):
    # A cold MIOpen solver search fails at 16384+ patches.
    _fake_build(monkeypatch, hip = "7.13.99004")
    module = _embed(p = 16, out = 1024, dtype = torch.bfloat16)
    pipe = _Pipe(text_encoder = _Component(module))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm_only = rocm_only) == 1
    assert module.proj._unsloth_patch_embed_rocm is True
    assert pe.install_patch_embed_linear(pipe, _Target("cpu")) == 0
    monkeypatch.setenv(pe.PATCH_EMBED_LINEAR_ENV, "0")
    fresh = _Pipe(text_encoder = _Component(_embed(p = 16, out = 1024)))
    assert pe.install_patch_embed_linear(fresh, _Target("cuda")) == 0


def test_cuda_builds_keep_their_gate(monkeypatch):
    _fake_build(monkeypatch, hip = None)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91002)
    pipe = _Pipe(text_encoder = _Component(_embed(dtype = torch.bfloat16)))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda")) == 0  # torch 2.11: cuDNN used
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu128")
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm_only = True) == 0
    assert pe.install_patch_embed_linear(pipe, _Target("cuda")) == 1
    assert pipe.components["text_encoder"].children_[0].proj._unsloth_patch_embed_rocm is False


def _patched_rocm_conv(monkeypatch, out, dtype):
    _fake_build(monkeypatch, hip = "7.13.99004")
    module = _embed(p = 16, out = out, dtype = dtype)
    assert pe.install_patch_embed_linear(_Pipe(te = _Component(module)), _Target("cuda")) == 1
    calls = []
    real = pe.patch_conv_as_linear
    monkeypatch.setattr(pe, "_is_cuda", lambda _x: True)
    monkeypatch.setattr(pe, "patch_conv_as_linear", lambda *a: calls.append(1) or real(*a))
    return module.proj, calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_rocm_matmul_matches_the_conv_in_every_dtype(monkeypatch, dtype):
    conv, calls = _patched_rocm_conv(monkeypatch, 1024, dtype)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(256, 3, 2, 16, 16, generator = gen).to(dtype)
    with torch.no_grad():
        got = conv(x)
        stock = torch.nn.Conv3d.forward(conv, x)
        b = conv.bias.double()
        oracle = F.conv3d(x.double(), conv.weight.double(), b, stride = (2, 16, 16))
    assert calls == [1] and got.dtype == stock.dtype == dtype and got.shape == stock.shape
    if dtype == torch.float32:
        # the same dot products, reordered: fp32 GEMM rounding only
        assert (got - stock).abs().max().item() < 1e-5
        assert (got.double() - oracle).abs().max().item() < 1e-5
    else:
        # half / bf16 output: within one output rounding of the fp64 oracle, like the conv
        tol = (2.0**-7 if dtype == torch.bfloat16 else 2.0**-10) * oracle.abs().max().item()
        assert (got.double() - oracle).abs().max().item() <= tol
        assert (stock.double() - oracle).abs().max().item() <= tol


def test_rocm_matmul_under_the_h3_float32_tower(monkeypatch):
    from core.inference.h3_vision_fp32 import _float32_mode_class

    conv, calls = _patched_rocm_conv(monkeypatch, 64, torch.bfloat16)
    x = torch.randn(32, 3, 2, 16, 16)  # float32 pixels on the bf16 weight
    with torch.no_grad(), _float32_mode_class()([]):
        got = conv(x)
        stock = torch.nn.Conv3d.forward(conv, x)
    assert calls == [1] and got.dtype == stock.dtype == torch.float32
    assert (got - stock).abs().max().item() < 1e-5
    # a tensor that is not one patch per row keeps the stock conv
    conv(torch.randn(1, 3, 4, 32, 32).bfloat16())
    assert calls == [1]


def test_video_load_installs_it_rocm_only():
    src = Path(pe.__file__).with_name("video.py").read_text(encoding = "utf-8")
    assert "install_patch_embed_linear(pipe, target, logger = logger, rocm_only = True)" in src
    assert src.index("install_frame_pad_fix(pipe, target") < src.index(
        "install_patch_embed_linear(pipe, target"
    )


def _engaged(monkeypatch, module, x):
    calls = []
    real = pe.patch_conv_as_linear
    monkeypatch.setattr(pe, "_is_cuda", lambda _x: True)
    monkeypatch.setattr(pe, "patch_conv_as_linear", lambda *a: calls.append(1) or real(*a))
    return module.proj(x), calls


def test_rocm_install_reaches_a_leaf_offloaded_projection(monkeypatch):
    # Diffusers group offload assigns ``forward`` on the instance; the matmul must still run under its hook.
    pytest.importorskip("diffusers")
    from diffusers.hooks.group_offloading import apply_group_offloading

    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    module = _embed()
    stock = _embed()
    stock.load_state_dict(module.state_dict())
    apply_group_offloading(
        module, onload_device = "cpu", offload_device = "cpu", offload_type = "leaf_level"
    )
    assert "forward" in module.proj.__dict__
    pipe = _Pipe(text_encoder = _Component(module))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm = True, rocm_only = True) == 1
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm = True, rocm_only = True) == 0
    x = torch.randn(13, 3, 2, 4, 4)
    got, calls = _engaged(monkeypatch, module, x)
    assert calls == [1]
    assert (got - stock.proj(x)).abs().max().item() < 1e-5


def test_rocm_install_reaches_an_accelerate_hooked_projection(monkeypatch):
    accelerate_hooks = pytest.importorskip("accelerate.hooks")
    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    module = _embed()
    accelerate_hooks.add_hook_to_module(module.proj, accelerate_hooks.ModelHook())
    assert "forward" in module.proj.__dict__
    pipe = _Pipe(text_encoder = _Component(module))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm = True, rocm_only = True) == 1
    _got, calls = _engaged(monkeypatch, module, torch.randn(5, 3, 2, 4, 4))
    assert calls == [1]


def test_install_skips_a_replaced_forward_that_is_not_the_conv(monkeypatch):
    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    module = _embed()
    module.proj.forward = lambda x: x
    pipe = _Pipe(text_encoder = _Component(module))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm = True, rocm_only = True) == 0


def test_h3_modular_video_load_installs_it_before_placement():
    # MiniMax-H3 returns from _load_h3_modular_pipeline, never reaching the conventional loader's call.
    import inspect

    from core.inference.video import VideoBackend

    src = inspect.getsource(VideoBackend._load_h3_modular_pipeline)
    call = "install_patch_embed_linear(pipe, umem_target, logger = logger, rocm_only = True)"
    assert call in src
    assert src.index(call) < src.index("manager.enable_auto_cpu_offload(")


def _empty_and_keyword_cases(monkeypatch, hooked):
    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    module = _embed()
    stock = _embed()
    stock.load_state_dict(module.state_dict())
    if hooked:
        accelerate_hooks = pytest.importorskip("accelerate.hooks")
        accelerate_hooks.add_hook_to_module(module.proj, accelerate_hooks.ModelHook())
    pipe = _Pipe(text_encoder = _Component(module))
    assert pe.install_patch_embed_linear(pipe, _Target("cuda"), rocm = True, rocm_only = True) == 1
    return module, stock


@pytest.mark.parametrize("hooked", [False, True])
def test_empty_patch_batch_matches_the_stock_conv(monkeypatch, hooked):
    module, stock = _empty_and_keyword_cases(monkeypatch, hooked)
    x = torch.randn(0, 3, 2, 4, 4)
    with torch.no_grad():
        got, calls = _engaged(monkeypatch, module, x)
        ref = stock.proj(x)
    assert calls == [1]
    assert got.shape == ref.shape == (0, 8, 1, 1, 1)


@pytest.mark.parametrize("hooked", [False, True])
def test_stock_input_keyword_still_works(monkeypatch, hooked):
    module, stock = _empty_and_keyword_cases(monkeypatch, hooked)
    x = torch.randn(3, 3, 2, 4, 4)
    _got, calls = _engaged(monkeypatch, module, x)
    with torch.no_grad():
        got = module.proj(input = x)
        ref = stock.proj(input = x)
    assert calls == [1, 1]
    assert (got - ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("dynamic", [False, True])
def test_matmul_compiles_without_graph_breaks(monkeypatch, dynamic):
    from torch._dynamo.testing import CompileCounter

    module, _stock = _empty_and_keyword_cases(monkeypatch, False)
    monkeypatch.setattr(pe, "_is_cuda", lambda _x: True)
    torch._dynamo.reset()
    counter = CompileCounter()
    fn = torch.compile(module.proj, backend = counter, fullgraph = True, dynamic = dynamic)
    with torch.no_grad():
        for n in (4, 7):
            x = torch.randn(n, 3, 2, 4, 4)
            assert (fn(x) - torch.nn.Conv3d.forward(module.proj, x)).abs().max().item() < 1e-5
    assert counter.frame_count >= 1
    torch._dynamo.reset()


def test_h3_image_place_text_encoder_installs_patch_embed_linear_on_rocm(monkeypatch):
    """MiniMax-H3-Image's standalone _place_text_encoder wires install_patch_embed_linear(rocm_only=True) on its
    Qwen3-VL vision tower so ROCm cold-cache MIOpen Conv3d failures at 16384+ patches are avoided."""
    import types
    from core.inference import diffusion_minimax_h3_image as h3i

    class Qwen3VLVisionPatchEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv3d(3, 8, kernel_size = (2, 4, 4), stride = (2, 4, 4))

    class _FakeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Module()
            self.visual.patch_embed = Qwen3VLVisionPatchEmbed()

        def to(self, *args, **kwargs):
            return self

    monkeypatch.delenv(pe.PATCH_EMBED_LINEAR_ENV, raising = False)
    monkeypatch.setattr(pe, "_rocm_build", lambda: True)
    encoder = _FakeEncoder()
    plan = types.SimpleNamespace(placement = h3i.PLACE_RESIDENT)
    h3i._place_text_encoder(types.SimpleNamespace(), encoder, plan, "cuda")
    assert getattr(encoder.visual.patch_embed.proj, "_unsloth_patch_embed_linear", False) is True
    assert getattr(encoder.visual.patch_embed.proj, "_unsloth_patch_embed_rocm", False) is True

    # Non-ROCm CUDA keeps stock Conv3d (rocm_only=True).
    monkeypatch.setattr(pe, "_rocm_build", lambda: False)
    encoder_cuda = _FakeEncoder()
    h3i._place_text_encoder(types.SimpleNamespace(), encoder_cuda, plan, "cuda")
    assert (
        getattr(encoder_cuda.visual.patch_embed.proj, "_unsloth_patch_embed_linear", False) is False
    )
