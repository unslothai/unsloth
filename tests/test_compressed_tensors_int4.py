# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Packed INT4/INT8 decode kernels must match compressed-tensors' own decompress bit for bit."""

import copy
import itertools
import os
import sys
import types

import pytest
import torch
from llama_patch_isolation import restore_llama_patches  # noqa: F401
from real_accelerator import accel, has_real_cuda, has_real_unsloth_accelerator, unsloth_device_type

import unsloth  # noqa: F401
from unsloth.models.compressed_tensors_bnb import _transformers_supports_weight_converters

try:
    import inspect
    from compressed_tensors.quantization.lifecycle.forward import dequantize as _ct_dequantize

    HAS_CT = True
    # compressed-tensors 0.19 dropped GPTQ activation ordering: its compressor ignores weight_g_idx.
    CT_HONOURS_G_IDX = "g_idx" in inspect.signature(_ct_dequantize).parameters
except Exception:
    HAS_CT = CT_HONOURS_G_IDX = False

DEVICE = unsloth_device_type()

HAS_CONVERTERS = _transformers_supports_weight_converters()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
needs_gpu = pytest.mark.skipif(not has_real_unsloth_accelerator(), reason = "needs a CUDA device")
needs_ct = pytest.mark.skipif(not HAS_CT, reason = "needs compressed-tensors")


def _packed_layer(
    out_f,
    in_f,
    bits,
    group_size,
    symmetric,
    actorder,
    scale_dtype,
    strategy = "group",
):
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.quantization import QuantizationScheme, QuantizationArgs
    from compressed_tensors.quantization.utils import calculate_qparams

    args = QuantizationArgs(
        num_bits = bits,
        type = "int",
        symmetric = symmetric,
        strategy = strategy,
        group_size = group_size if strategy == "group" else None,
        actorder = "weight" if actorder else None,
    )
    if actorder and not CT_HONOURS_G_IDX:
        pytest.skip("this compressed-tensors cannot write or decompress activation-ordered weights")
    scheme = QuantizationScheme(targets = ["Linear"], weights = args)
    w = torch.randn(out_f, in_f) * 0.05
    gs = group_size if strategy == "group" else in_f
    g_idx = None
    if actorder:
        g_idx = (torch.randperm(in_f) // gs).to(torch.int32)
        grouped = w[:, torch.argsort(g_idx)].reshape(out_f, in_f // gs, gs)
    else:
        grouped = w.reshape(out_f, in_f // gs, gs)
    scale, zp = calculate_qparams(grouped.amin(-1), grouped.amax(-1), args)
    state = {"weight": w, "weight_scale": scale.to(scale_dtype)}
    if not symmetric:
        state["weight_zero_point"] = zp.to(torch.int8)
    if g_idx is not None:
        state["weight_g_idx"] = g_idx
    comp = BaseCompressor.get_value_from_registry("pack-quantized")
    packed = comp.compress(state, scheme)
    ref = comp.decompress(dict(packed), scheme)["weight"].to(torch.bfloat16)
    return {k: v.to(DEVICE) for k, v in packed.items()}, ref.to(DEVICE), gs


CASES = [
    # bits, group, symmetric, actorder, scale dtype, strategy
    (4, 128, True, False, torch.bfloat16, "group"),
    (4, 64, False, False, torch.bfloat16, "group"),
    (4, 128, False, True, torch.bfloat16, "group"),
    (4, 32, True, False, torch.float32, "group"),
    (8, 128, True, False, torch.bfloat16, "group"),
    (8, 64, False, False, torch.float16, "group"),
    (2, 64, True, False, torch.bfloat16, "group"),
    (4, None, True, False, torch.bfloat16, "channel"),
]


@needs_gpu
@needs_ct
@pytest.mark.parametrize("bits,group,sym,actorder,scale_dtype,strategy", CASES)
def test_kernels_decode_bit_exact_and_multiply_like_dense(
    bits, group, sym, actorder, scale_dtype, strategy, monkeypatch
):
    from unsloth.kernels.int4_packed import (
        Int4QuantState,
        int4_dequantize,
        int4_dequantize_weight,
        int4_matmul,
        int4_matmul_t,
    )

    torch.manual_seed(0)
    out_f, in_f = 200, 512  # out_f not a multiple of the zero-point packing
    packed, ref, gs = _packed_layer(out_f, in_f, bits, group, sym, actorder, scale_dtype, strategy)
    qs = Int4QuantState(
        packed["weight_scale"],
        packed.get("weight_zero_point"),
        packed.get("weight_g_idx"),
        (out_f, in_f),
        bits,
        gs,
        torch.bfloat16,
    )
    W = packed["weight_packed"]
    assert torch.equal(int4_dequantize(W, qs), ref)
    assert torch.equal(int4_dequantize_weight(W.t(), qs), ref.t())
    import unsloth.kernels.int4_packed as ip

    for rows, gemv in itertools.product((1, 3, 5, 64), (True, False)):
        monkeypatch.setattr(ip, "GEMV_MAX_ROWS", 1 << 30 if gemv else 0)
        x = torch.randn(rows, in_f, device = DEVICE, dtype = torch.bfloat16)
        y = int4_matmul(x, W, qs)
        want = x.float() @ ref.float().t()
        assert y.shape == (rows, out_f) and y.dtype == torch.bfloat16
        assert ((y.float() - want).norm() / want.norm()) < 5e-3
        dy = torch.randn(rows, out_f, device = DEVICE, dtype = torch.bfloat16)
        dx = int4_matmul_t(dy, W, qs)
        want = dy.float() @ ref.float()
        assert ((dx.float() - want).norm() / want.norm()) < 5e-3


def _has_marlin():
    if not has_real_unsloth_accelerator():
        return False
    import unsloth.kernels.int4_packed as ip
    return bool(ip._marlin_api())


needs_sm80 = pytest.mark.skipif(
    not has_real_cuda() or torch.cuda.get_device_capability() < (8, 0),
    reason = "tensor-core layouts need sm_80+",
)


def _qs(
    ip,
    packed,
    shape,
    bits,
    gs,
    dtype = torch.bfloat16,
):
    return ip.Int4QuantState(
        packed["weight_scale"], packed.get("weight_zero_point"), None, shape, bits, gs, dtype
    )


REPACK_CASES = [
    (128, True, 256),
    (128, False, 512),
    (32, False, 256),
    (64, True, 1024),
    (256, False, 512),
]


@needs_gpu
@needs_ct
@needs_sm80
@pytest.mark.parametrize("layout", ["tinygemm", "marlin"])
@pytest.mark.parametrize("group,sym,out_f", REPACK_CASES)
def test_repacked_weights_dequantize_exactly_and_save_in_checkpoint_layout(
    layout, group, sym, out_f, monkeypatch
):
    import unsloth.kernels.int4_packed as ip

    if layout == "marlin" and (not _has_marlin() or group == 256):
        pytest.skip("needs vLLM's Marlin kernels (groups <= 128)")
    monkeypatch.setenv("UNSLOTH_INT4_LAYOUT", layout)
    torch.manual_seed(0)
    packed, ref, gs = _packed_layer(out_f, 1024, 4, group, sym, False, torch.bfloat16)
    W = packed["weight_packed"]
    checkpoint = W.clone()
    qs = _qs(ip, packed, (out_f, 1024), 4, gs)
    assert ip.int4_repack_(W, qs) == layout
    assert W.shape == checkpoint.shape and not torch.equal(W, checkpoint)
    assert torch.equal(ip.int4_dequantize(W, qs), ref)
    assert torch.equal(ip.int4_unpack(W, qs), checkpoint)
    assert ip._fast_args(W, qs) is not None
    fast = ip._fast_rows(layout, accel.current_device_index())
    for rows in (1, 3, fast, fast + 1):
        x = torch.randn(rows, 1024, device = DEVICE, dtype = torch.bfloat16)
        with torch.no_grad():
            y = ip.int4_matmul(x, W, qs)
        want = x.float() @ ref.float().t()
        assert ((y.float() - want).norm() / want.norm()) < 5e-3
    out = torch.empty(1, 1, out_f, device = DEVICE, dtype = torch.bfloat16)
    with torch.no_grad():
        got = ip.int4_matmul(x[:1].view(1, 1, 1024), W, qs, out = out)
        want = ip.int4_matmul(x[:1], W, qs)
    assert got.data_ptr() == out.data_ptr() and torch.equal(got.view(1, -1), want)
    # With grad enabled every row count decodes + cuBLAS, matching the checkpoint numerics.
    assert torch.equal(ip.int4_matmul(x, W, qs), x @ ref.t())


@needs_gpu
@needs_ct
@pytest.mark.parametrize(
    "why", ["8bit", "fp32_scale", "fp16_without_marlin", "channel", "kill_switch", "layout_changed"]
)
def test_layers_that_cannot_be_repacked_keep_the_checkpoint_layout(why, monkeypatch):
    import unsloth.kernels.int4_packed as ip

    monkeypatch.setattr(ip, "_MARLIN_API", False)
    if why == "kill_switch":
        monkeypatch.setenv("UNSLOTH_INT4_REPACK", "0")
    if why == "layout_changed":
        # A torch release that changes tinygemm's tile layout must fail the probe, not corrupt weights.
        TN, TK, nfast, bits = ip._LAYOUTS["tinygemm"]
        monkeypatch.setitem(ip._LAYOUTS, "tinygemm", (TN, TK, nfast, bits[::-1]))
        monkeypatch.setattr(ip, "_LAYOUT_OK", {})
    bits = 8 if why == "8bit" else 4
    scale_dtype = {"fp32_scale": torch.float32, "fp16_without_marlin": torch.float16}.get(
        why, torch.bfloat16
    )
    dtype = torch.float16 if why == "fp16_without_marlin" else torch.bfloat16
    strategy = "channel" if why == "channel" else "group"
    torch.manual_seed(0)
    packed, ref, gs = _packed_layer(256, 512, bits, 128, True, False, scale_dtype, strategy)
    W = packed["weight_packed"]
    checkpoint = W.clone()
    qs = _qs(ip, packed, (256, 512), bits, gs, dtype)
    assert ip.int4_repack_(W, qs) is None and qs.layout is None and torch.equal(W, checkpoint)
    x = torch.randn(2, 512, device = DEVICE, dtype = dtype)
    with torch.no_grad():
        y = ip.int4_matmul(x, W, qs)
    want = x.float() @ ref.float().t()
    assert ((y.float() - want).norm() / want.norm()) < 5e-3


@needs_gpu
@needs_ct
@needs_sm80
def test_packed_linear_state_dict_round_trips_through_the_checkpoint_layout():
    from unsloth.models.compressed_tensors_int4 import (
        Int4PackedLinear,
        finalize_int4_packed_linears,
    )
    import unsloth.kernels.int4_packed as ip

    torch.manual_seed(0)
    packed, ref, gs = _packed_layer(256, 1024, 4, 128, False, False, torch.bfloat16)
    lin = Int4PackedLinear.__new__(Int4PackedLinear)
    torch.nn.Module.__init__(lin)
    lin.in_features, lin.out_features = 1024, 256
    for name, tensor in packed.items():
        lin.register_parameter(name, torch.nn.Parameter(tensor.clone(), requires_grad = False))
    lin.register_parameter("bias", None)
    lin._int4_bits, lin._int4_group_size = 4, gs
    model = torch.nn.Sequential(lin)
    finalize_int4_packed_linears(model, torch.bfloat16)
    assert lin.quant_state.layout is not None
    assert not torch.equal(lin.weight_packed, packed["weight_packed"])
    state = model.state_dict()
    assert torch.equal(state["0.weight_packed"], packed["weight_packed"])
    assert torch.equal(lin.dequantize_weight(), ref)
    x = torch.randn(4, 1024, device = DEVICE, dtype = torch.bfloat16, requires_grad = True)
    assert torch.equal(lin(x), x @ ref.t())
    model.load_state_dict({}, strict = False)
    assert lin.quant_state.layout is not None
    model.load_state_dict(state)
    assert lin.quant_state.layout is None and torch.equal(lin.dequantize_weight(), ref)


def _repacked_linear():
    from unsloth.models.compressed_tensors_int4 import (
        Int4PackedLinear,
        finalize_int4_packed_linears,
    )

    torch.manual_seed(0)
    packed, ref, gs = _packed_layer(256, 1024, 4, 128, False, False, torch.bfloat16)
    lin = Int4PackedLinear.__new__(Int4PackedLinear)
    torch.nn.Module.__init__(lin)
    lin.in_features, lin.out_features = 1024, 256
    for name, tensor in packed.items():
        lin.register_parameter(name, torch.nn.Parameter(tensor.clone(), requires_grad = False))
    lin.register_parameter("bias", None)
    lin._int4_bits, lin._int4_group_size = 4, gs
    finalize_int4_packed_linears(torch.nn.Sequential(lin), torch.bfloat16)
    assert lin.quant_state.layout is not None
    return lin, packed, ref


@needs_gpu
@needs_ct
def test_weight_property_traces_without_a_graph_break():
    """PEFT's LoRA forward reads base_layer.weight inside Unsloth's compiled block, under the gradient
    checkpoint's higher-order op. The property read the packed parameter's __dict__, which Dynamo cannot put in
    that subgraph: one graph break per LoRA layer (compressed-tensors QLoRA, transformers 5.x)."""
    import torch.utils.checkpoint as cp
    from torch._dynamo.utils import counters

    lin, _, _ = _repacked_linear()
    x = torch.randn(4, 8, device = "cuda", requires_grad = True)

    def body(t):
        w = lin.weight
        return t * w.shape[0] + (w.quant_state is not None)

    torch._dynamo.reset()
    counters.clear()
    try:
        got = torch.compile(lambda t: cp.checkpoint(body, t, use_reentrant = False), backend = "eager")(
            x
        )
    finally:
        torch._dynamo.reset()
    assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
    torch.testing.assert_close(got, x * 256 + 1)


@needs_gpu
@needs_ct
@needs_sm80
@pytest.mark.parametrize("cast", ["float", "half"])
def test_repacked_linear_infers_after_a_dtype_cast(cast):
    # The fused layout was picked for bf16; after a cast inference must take the exact path.
    lin, _, ref = _repacked_linear()
    getattr(lin, cast)()
    dtype = lin.quant_state.dtype
    x = torch.randn(2, 1024, device = DEVICE, dtype = dtype)
    with torch.no_grad():
        y = lin(x)
    want = x.float() @ ref.float().t()
    assert y.dtype == dtype and ((y.float() - want).norm() / want.norm()) < 5e-3


@needs_gpu
@needs_ct
@needs_sm80
def test_adapter_saves_skip_unpacking_repacked_words(monkeypatch, tmp_path):
    from peft import LoraConfig, get_peft_model
    import unsloth.kernels.int4_packed as ip

    lin, packed, _ = _repacked_linear()

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = lin
            self.head = torch.nn.Linear(256, 8, device = DEVICE, dtype = torch.bfloat16)

    model = get_peft_model(Tiny(), LoraConfig(r = 4, target_modules = ["head"]))
    calls = []
    real = ip.int4_unpack
    monkeypatch.setattr(ip, "int4_unpack", lambda *a: calls.append(1) or real(*a))
    model.save_pretrained(tmp_path)
    assert calls == [] and (tmp_path / "adapter_model.safetensors").exists()
    assert torch.equal(
        model.state_dict()["base_model.model.proj.weight_packed"], packed["weight_packed"]
    )
    assert calls == [1]


@needs_gpu
@needs_ct
def test_jit_launch_fallback_matches_the_compiled_launcher(monkeypatch):
    # Triton < 3.7 launchers reject CompiledKernel[grid](*runtime_args).
    import unsloth.kernels.int4_packed as ip

    torch.manual_seed(0)
    packed, ref, gs = _packed_layer(200, 512, 4, 128, True, False, torch.bfloat16, "group")
    W = packed["weight_packed"]

    def run():
        qs = ip.Int4QuantState(
            packed["weight_scale"], None, None, (200, 512), 4, gs, torch.bfloat16
        )
        x = torch.randn(
            3,
            512,
            device = DEVICE,
            dtype = torch.bfloat16,
            generator = torch.Generator(DEVICE).manual_seed(1),
        )
        return ip.int4_dequantize(W, qs), ip.int4_matmul(x, W, qs)

    fast = run()
    monkeypatch.setattr(ip, "_FAST_LAUNCH", False)
    jit = run()
    assert torch.equal(fast[0], ref) and torch.equal(jit[0], ref)
    assert torch.equal(fast[1], jit[1])


@needs_gpu
@pytest.mark.skipif(
    not (HAS_CT and HAS_CONVERTERS), reason = "needs compressed-tensors and the transformers 5 loader"
)
@pytest.mark.parametrize("variant", ["symmetric", "asymmetric", "actorder", "int8"])
@pytest.mark.usefixtures("restore_llama_patches")
def test_packed_route_keeps_the_checkpoint_weights_exactly(variant, tmp_path, monkeypatch):
    from unsloth import FastLanguageModel
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear
    from test_compressed_tensors_bnb import _tokenizer_free_load, _write_tiny_packed_llama

    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_INT4", "packed")
    packed_dir, bf16_dir = _write_tiny_packed_llama(
        str(tmp_path),
        asymmetric = variant == "asymmetric",
        actorder = variant == "actorder",
        num_bits = 8 if variant == "int8" else 4,
    )
    for d in (packed_dir, bf16_dir):
        _tokenizer_free_load(d, str(tmp_path))
    kw = dict(max_seq_length = 64, dtype = torch.bfloat16)
    model_a, _ = FastLanguageModel.from_pretrained(packed_dir, load_in_4bit = True, **kw)
    model_b, _ = FastLanguageModel.from_pretrained(
        bf16_dir, load_in_4bit = False, load_in_16bit = True, **kw
    )
    dense = dict(model_b.named_modules())
    n = 0
    for name, m in model_a.named_modules():
        if isinstance(m, Int4PackedLinear):
            assert torch.equal(m.dequantize_weight(), dense[name].weight), name
            assert m.weight.dtype == torch.int32 and m.weight.quant_state is m.quant_state
            assert not any(p.requires_grad for p in m.parameters())
            n += 1
    assert n == 2 * 7, n
    ids = torch.randint(0, 256, (1, 16), device = f"{DEVICE}:0")
    with torch.no_grad():
        a = model_a(input_ids = ids).logits.float()
        b = model_b(input_ids = ids).logits.float()
    assert (a - b).abs().max() < 1e-2 * b.abs().max()
    lin = next(m for m in model_a.modules() if isinstance(m, Int4PackedLinear))
    scale = lin.weight_scale.clone()
    lin.to(torch.float16)
    assert torch.equal(lin.weight_scale, scale) and lin.quant_state.dtype == torch.float16


@needs_gpu
@pytest.mark.skipif(
    not (HAS_CT and HAS_CONVERTERS), reason = "needs compressed-tensors and the transformers 5 loader"
)
@pytest.mark.usefixtures("restore_llama_patches")
def test_packed_route_lora_trains_merges_and_unmerges(tmp_path, monkeypatch):
    from unsloth import FastLanguageModel
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear
    from test_compressed_tensors_bnb import _tokenizer_free_load, _write_tiny_packed_llama

    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_INT4", "packed")
    packed_dir, _ = _write_tiny_packed_llama(str(tmp_path), asymmetric = True)
    _tokenizer_free_load(packed_dir, str(tmp_path))
    model, _ = FastLanguageModel.from_pretrained(
        packed_dir, max_seq_length = 64, dtype = torch.bfloat16, load_in_4bit = True
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 4,
        lora_alpha = 8,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model.train()
    ids = torch.randint(0, 256, (2, 16), device = f"{DEVICE}:0")
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert len(grads) == 14 and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert all(g.abs().sum() > 0 for g in grads)
    layer = model.base_model.model.model.layers[0].self_attn.q_proj
    base = layer.get_base_layer()
    packed = base.weight_packed
    before = base.dequantize_weight()
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_()
    layer.merge()
    assert type(layer.get_base_layer()) is torch.nn.Linear
    assert not torch.equal(layer.get_base_layer().weight, before)
    layer.unmerge()
    assert isinstance(layer.get_base_layer(), Int4PackedLinear)
    assert layer.get_base_layer().weight_packed is packed


@needs_ct
def test_adopt_swaps_plain_linears_and_leaves_routers_to_the_decompress_converter(tmp_path):
    import re

    from safetensors.torch import save_file
    from torch import nn
    from unsloth.models.compressed_tensors_bnb import (
        _PACKED_SUFFIXES,
        _build_quantization_config,
        adopt_int4_packed_linears,
    )
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear
    from test_compressed_tensors_bnb import _w4a16

    class Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(4, 64))

    with torch.device("meta"):
        model = nn.Module()
        model.proj = nn.Linear(64, 16, bias = False)
        model.gate = Router()
    tensors = {}
    for name, rows in (("proj", 16), ("gate", 4), ("mlp.experts.0.up", 8)):
        tensors[f"{name}.weight_packed"] = torch.zeros(rows, 8, dtype = torch.int32)
        tensors[f"{name}.weight_scale"] = torch.ones(rows, 2, dtype = torch.float32)
        tensors[f"{name}.weight_shape"] = torch.tensor([rows, 64])
    path = str(tmp_path / "model.safetensors")
    save_file(tensors, path)
    ct_config = _build_quantization_config(_w4a16())
    skipped, _ = adopt_int4_packed_linears(
        copy.deepcopy(model), ct_config, [path], torch.bfloat16, skip_modules = ["proj"]
    )
    assert skipped == []
    swapped, leftover = adopt_int4_packed_linears(model, ct_config, [path], torch.bfloat16)
    assert swapped == ["proj"] and leftover == ["gate"]
    assert model.__dict__.get("_unsloth_int4_stacked_experts") is True
    assert isinstance(model.proj, Int4PackedLinear)
    assert model.proj.weight_packed.dtype == torch.int32 and model.proj.weight_packed.shape == (
        16,
        8,
    )
    assert model.proj.weight_scale.dtype == torch.float32
    assert type(model.gate) is Router
    patterns = [f"(?<={re.escape(n)}\\.){s}$" for n in leftover for s in _PACKED_SUFFIXES]
    rx = re.compile("|".join(patterns))
    m = rx.search("gate.weight_packed")
    assert m and "gate.weight_packed".replace(m.group(0), "weight", 1) == "gate.weight"
    assert rx.search("proj.weight_packed") is None


@needs_ct
@pytest.mark.parametrize(
    "weights,scale_columns,adopted",
    [
        ({"group_size": 1}, 2, False),
        ({"group_size": 16}, 2, False),
        ({"group_size": 64}, 2, False),
        ({"strategy": "channel", "group_size": None}, 1, True),
        ({"strategy": "channel", "group_size": -1}, 1, True),
    ],
)
def test_adopt_takes_a_linear_only_when_its_scale_groups_match_the_scheme(
    tmp_path, weights, scale_columns, adopted
):
    # The kernel indexes weight_scale by group_size: a mismatch reads the wrong scales, or past them (#12955).
    from safetensors.torch import save_file
    from torch import nn
    from unsloth.models.compressed_tensors_bnb import (
        _build_quantization_config,
        adopt_int4_packed_linears,
    )
    from test_compressed_tensors_bnb import _w4a16

    with torch.device("meta"):
        model = nn.Module()
        model.proj = nn.Linear(64, 16, bias = False)
    path = str(tmp_path / "model.safetensors")
    save_file(
        {
            "proj.weight_packed": torch.zeros(16, 8, dtype = torch.int32),
            "proj.weight_scale": torch.ones(16, scale_columns, dtype = torch.float32),
            "proj.weight_shape": torch.tensor([16, 64]),
        },
        path,
    )
    ct_config = _build_quantization_config(_w4a16(weights = weights))
    swapped, leftover = adopt_int4_packed_linears(model, ct_config, [path], torch.bfloat16)
    assert (swapped, leftover) == ((["proj"], []) if adopted else ([], ["proj"]))
    assert (type(model.proj) is nn.Linear) is not adopted


@needs_gpu
@needs_ct
@pytest.mark.parametrize("declared", [16, 64, None])
def test_decompress_skips_the_kernel_when_scale_groups_disagree_with_group_size(declared):
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from unsloth.models.compressed_tensors_bnb import _decompress_one_triton

    packed, ref, _ = _packed_layer(16, 128, 4, 32, True, False, torch.bfloat16)

    def decode(group_size, scale = packed["weight_scale"]):
        args = QuantizationArgs(
            num_bits = 4,
            type = "int",
            strategy = "group" if group_size else "channel",
            group_size = group_size,
        )
        return _decompress_one_triton(
            QuantizationScheme(targets = ["Linear"], weights = args),
            packed["weight_packed"],
            scale,
            packed["weight_shape"],
            None,
            None,
            torch.bfloat16,
        )

    assert torch.equal(decode(32), ref)
    assert decode(declared) is None
    assert decode(32, packed["weight_scale"][:8]) is None


def test_a_rejected_decompress_names_the_group_size_and_scale_shape_that_disagree():
    from unsloth.models.compressed_tensors_bnb import _decompress_one

    class Rejects:
        @staticmethod
        def decompress(state, scheme):
            raise ValueError("shape")

    packed = torch.zeros(16, 8, dtype = torch.int32)
    shape = torch.tensor([16, 64])

    def decode(group_size, scale_columns):
        scheme = types.SimpleNamespace(weights = types.SimpleNamespace(group_size = group_size))
        scale = torch.ones(16, scale_columns)
        return _decompress_one(Rejects, scheme, packed, scale, shape, None, None, torch.bfloat16)

    with pytest.raises(RuntimeError, match = r"group_size = 16 for a 16 x 64 .*\(16, 2\)"):
        decode(16, 2)
    # A consistent scale, or a channel scheme, keeps the decoder's own error.
    for group_size, scale_columns in ((16, 4), (None, 2), (-1, 2)):
        with pytest.raises(ValueError, match = "shape"):
            decode(group_size, scale_columns)


@needs_gpu
@pytest.mark.skipif(
    not (HAS_CT and HAS_CONVERTERS), reason = "needs compressed-tensors and the transformers 5 loader"
)
@pytest.mark.parametrize("declared", [16, 64])
@pytest.mark.usefixtures("restore_llama_patches")
def test_a_group_size_the_scales_contradict_loads_the_right_weights_or_fails_by_name(
    declared, tmp_path, monkeypatch, caplog
):
    import json
    import logging

    from unsloth import FastLanguageModel
    from test_compressed_tensors_bnb import (
        _same_linear4bit,
        _tokenizer_free_load,
        _write_tiny_packed_llama,
    )

    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_INT4", "packed")
    packed_dir, bf16_dir = _write_tiny_packed_llama(str(tmp_path))
    for d in (packed_dir, bf16_dir):
        _tokenizer_free_load(d, str(tmp_path))
    config_path = os.path.join(packed_dir, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    for group in config["quantization_config"]["config_groups"].values():
        group["weights"]["group_size"] = declared  # the scales were written for 32
    with open(config_path, "w") as f:
        json.dump(config, f)
    kw = dict(max_seq_length = 64, dtype = torch.bfloat16, load_in_4bit = True)
    # transformers reports the per-layer conversion errors on its own, non-propagating logger.
    monkeypatch.setattr(logging.getLogger("transformers"), "propagate", True)
    try:
        model_a, _ = FastLanguageModel.from_pretrained(packed_dir, **kw)
    except RuntimeError:
        # compressed-tensors 0.19+ rejects the mismatch instead of inferring the groups.
        assert f"declares group_size = {declared}" in caplog.text
        return
    model_b, _ = FastLanguageModel.from_pretrained(bf16_dir, **kw)
    assert _same_linear4bit(model_a, model_b) == 2 * 7


@needs_gpu
@pytest.mark.skipif(
    not (HAS_CT and HAS_CONVERTERS), reason = "needs compressed-tensors and the transformers 5 loader"
)
@pytest.mark.usefixtures("restore_llama_patches")
def test_a_full_save_of_the_packed_route_reloads(tmp_path, monkeypatch):
    # The saved tensors stay packed, so the saved config must be the checkpoint's.
    import json
    from transformers import AutoModelForCausalLM
    from unsloth import FastLanguageModel
    from test_compressed_tensors_bnb import _tokenizer_free_load, _write_tiny_packed_llama

    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_INT4", "packed")
    packed_dir, _ = _write_tiny_packed_llama(str(tmp_path))
    _tokenizer_free_load(packed_dir, str(tmp_path))
    kw = dict(max_seq_length = 64, dtype = torch.bfloat16)
    model, tokenizer = FastLanguageModel.from_pretrained(packed_dir, load_in_4bit = True, **kw)
    runtime = model.config.quantization_config
    out = str(tmp_path / "saved")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    assert model.config.quantization_config is runtime
    saved = json.load(open(f"{out}/config.json"))["quantization_config"]
    assert saved["quant_method"] == "compressed-tensors"
    ids = torch.randint(0, 256, (1, 16), device = f"{DEVICE}:0")
    with torch.no_grad():
        want = model(input_ids = ids).logits.float()
        again, _ = FastLanguageModel.from_pretrained(out, load_in_4bit = True, **kw)
        assert torch.equal(again(input_ids = ids).logits.float(), want)
        plain = AutoModelForCausalLM.from_pretrained(out, dtype = torch.bfloat16, device_map = {"": 0})
        got = plain(input_ids = ids).logits.float()
    assert (got - want).abs().max() < 1e-2 * want.abs().max()
    del plain, again
    merged = FastLanguageModel.get_peft_model(
        model, r = 4, target_modules = ["q_proj"]
    ).merge_and_unload()
    merged.save_pretrained(str(tmp_path / "merged"))
    tokenizer.save_pretrained(str(tmp_path / "merged"))
    assert not any("_unsloth_int4_packed_state" in m.__dict__ for m in merged.modules())
    ignore = json.load(open(f"{tmp_path}/merged/config.json"))["quantization_config"]["ignore"]
    assert (
        "model.layers.0.self_attn.q_proj" in ignore
        and "model.layers.0.self_attn.k_proj" not in ignore
    )
    with torch.no_grad():
        want = merged(input_ids = ids).logits.float()
        plain = AutoModelForCausalLM.from_pretrained(
            str(tmp_path / "merged"), dtype = torch.bfloat16, device_map = {"": 0}
        )
        got = plain(input_ids = ids).logits.float()
    assert (got - want).abs().max() < 1e-2 * want.abs().max()


@needs_gpu
@needs_ct
@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("lead", [(0,), (2, 0)])
def test_an_empty_batch_returns_an_empty_output(grad, lead):
    from unsloth.kernels.int4_packed import Int4QuantState, int4_matmul

    packed, _, gs = _packed_layer(200, 512, 4, 128, True, False, torch.bfloat16)
    qs = Int4QuantState(packed["weight_scale"], None, None, (200, 512), 4, gs, torch.bfloat16)
    x = torch.randn(*lead, 512, device = DEVICE, dtype = torch.bfloat16)
    with torch.set_grad_enabled(grad):
        assert int4_matmul(x, packed["weight_packed"], qs).shape == (*lead, 200)


def test_a_mixed_packed_layout_refuses_a_full_save():
    # Packed layers beside converted experts: no single saved config could reload them.
    from torch import nn
    from unsloth.models.compressed_tensors_int4 import (
        Int4PackedLinear,
        refuse_mixed_packed_full_save,
    )

    class Model(nn.Module):
        def save_pretrained(self, *args, **kwargs):
            return "saved"

    model = Model()
    layer = Int4PackedLinear.__new__(Int4PackedLinear)
    nn.Module.__init__(layer)
    model.layer = layer
    refuse_mixed_packed_full_save(model)
    with pytest.raises(RuntimeError, match = "full save is refused"):
        model.save_pretrained("out")
    layer.__class__ = nn.Linear  # what a LoRA merge's densify leaves behind
    assert model.save_pretrained("out") == "saved"


def test_dora_reads_the_dequantized_weight_of_a_packed_linear(monkeypatch):
    from torch import nn
    import peft
    from peft.tuners.lora import dora as peft_dora
    from peft.utils import integrations as peft_integrations
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear

    torch.manual_seed(0)
    dense = torch.randn(32, 64, dtype = torch.bfloat16)
    monkeypatch.setattr(Int4PackedLinear, "dequantize_weight", lambda self, dtype = None: dense)
    layer = Int4PackedLinear.__new__(Int4PackedLinear)
    nn.Module.__init__(layer)
    layer.in_features, layer.out_features = 64, 32
    packed = nn.Parameter(torch.zeros(32, 8, dtype = torch.int32), requires_grad = False)
    packed.quant_state = object()
    layer.register_parameter("weight_packed", packed)
    layer.register_parameter("bias", None)
    for owner in (peft_integrations, peft_dora):
        assert torch.equal(owner.dequantize_module_weight(layer), dense)
        plain = nn.Linear(64, 32, bias = False)
        assert owner.dequantize_module_weight(plain) is plain.weight

    net = nn.Sequential(layer)
    cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, use_dora = True, target_modules = ["0"], init_lora_weights = False
    )
    lora = peft.get_peft_model(net, cfg).base_model.model[0]
    A = lora.lora_A["default"].weight.float()
    B = lora.lora_B["default"].weight.float()
    expected = (dense.float() + lora.scaling["default"] * (B @ A)).norm(p = 2, dim = 1)
    magnitude = lora.lora_magnitude_vector["default"].weight
    torch.testing.assert_close(magnitude.float(), expected, msg = lambda m: f"DoRA magnitude: {m}")


@needs_gpu
@pytest.mark.skipif(
    not (HAS_CT and HAS_CONVERTERS), reason = "needs compressed-tensors and the transformers 5 loader"
)
@pytest.mark.usefixtures("restore_llama_patches")
def test_packed_route_dora_matches_the_dequantized_checkpoint(tmp_path, monkeypatch):
    from unsloth import FastLanguageModel
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear
    from test_compressed_tensors_bnb import _tokenizer_free_load, _write_tiny_packed_llama

    monkeypatch.setenv("UNSLOTH_COMPRESSED_TENSORS_INT4", "packed")
    packed_dir, bf16_dir = _write_tiny_packed_llama(str(tmp_path), asymmetric = True)
    for d in (packed_dir, bf16_dir):
        _tokenizer_free_load(d, str(tmp_path))
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    kw = dict(max_seq_length = 64, dtype = torch.bfloat16)
    lora = dict(r = 4, lora_alpha = 8, target_modules = targets, use_dora = True, random_state = 0)
    packed, _ = FastLanguageModel.from_pretrained(packed_dir, load_in_4bit = True, **kw)
    assert sum(isinstance(m, Int4PackedLinear) for m in packed.modules()) == 14
    packed = FastLanguageModel.get_peft_model(packed, **lora)
    dense, _ = FastLanguageModel.from_pretrained(
        bf16_dir, load_in_4bit = False, load_in_16bit = True, **kw
    )
    dense = FastLanguageModel.get_peft_model(dense, **lora)
    adapters = {n: p for n, p in dense.named_parameters() if p.requires_grad}
    n_magnitude = 0
    with torch.no_grad():
        for name, layer in packed.named_modules():
            base = getattr(layer, "base_layer", None)
            if isinstance(base, Int4PackedLinear) and hasattr(layer, "lora_magnitude_vector"):
                # lora_B starts at zero, so the magnitude is the row norm of the dequantized weight.
                expected = base.dequantize_weight().float().norm(p = 2, dim = 1)
                got = layer.lora_magnitude_vector["default"].weight.float()
                torch.testing.assert_close(
                    got, expected, rtol = 2e-3, atol = 1e-5, msg = lambda m: f"{name}: {m}"
                )
                n_magnitude += 1
        for name, p in packed.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_B" in name:
                p.normal_(std = 0.02)
            adapters[name].copy_(p)
    assert n_magnitude == 14, n_magnitude
    ids = torch.randint(0, 256, (2, 16), device = "cuda:0")
    packed.train()
    dense.train()
    loss_p = packed(input_ids = ids, labels = ids).loss
    loss_d = dense(input_ids = ids, labels = ids).loss
    loss_p.backward()
    loss_d.backward()
    torch.testing.assert_close(loss_p.float(), loss_d.float(), rtol = 1e-2, atol = 1e-2)
    for name, p in packed.named_parameters():
        if p.requires_grad and ("lora_B" in name or "lora_magnitude_vector" in name):
            g, ref = p.grad.float(), adapters[name].grad.float()
            assert torch.isfinite(g).all() and g.abs().sum() > 0, name
            cos = torch.nn.functional.cosine_similarity(g.flatten(), ref.flatten(), dim = 0)
            assert cos > 0.99, (name, float(cos))


@needs_gpu
@needs_ct
def test_training_single_row_forward_uses_the_backward_weights():
    # fast = False must multiply the same rounded weights int4_matmul_t uses.
    from unsloth.kernels.int4_packed import Int4QuantState, int4_dequantize, int4_matmul

    packed, _, gs = _packed_layer(200, 512, 4, 128, True, True, torch.bfloat16)
    qs = Int4QuantState(
        packed["weight_scale"], None, packed.get("weight_g_idx"), (200, 512), 4, gs, torch.bfloat16
    )
    W = packed["weight_packed"]
    x = torch.randn(1, 512, device = DEVICE, dtype = torch.bfloat16)
    want = x @ int4_dequantize(W, qs, torch.bfloat16).t()
    assert torch.equal(int4_matmul(x, W, qs, fast = False), want)


_MARLIN_SCHEMAS = {
    # vLLM 0.29 schema
    "g_idx_perm": "(Tensor a, Tensor? c_or_none, Tensor b_q_weight, Tensor? b_bias_or_none, Tensor b_scales, "
    "Tensor? a_scales, Tensor? global_scale, Tensor? b_zeros_or_none, Tensor? g_idx_or_none, Tensor? perm_or_none, "
    "Tensor workspace, int b_type_id, SymInt size_m, SymInt size_n, SymInt size_k, bool is_k_full, "
    "bool use_atomic_add, bool use_fp32_reduce, bool is_zp_float) -> Tensor",
    "no_g_idx": "(Tensor a, Tensor? c_or_none, Tensor b_q_weight, Tensor? b_bias_or_none, Tensor b_scales, "
    "Tensor? a_scales, Tensor? global_scale, Tensor? b_zeros_or_none, Tensor workspace, int b_type_id, "
    "SymInt size_m, SymInt size_n, SymInt size_k, bool use_atomic_add, bool use_fp32_reduce, "
    "bool is_zp_float) -> Tensor",
    "unknown_required": "(Tensor a, Tensor b_q_weight, Tensor b_scales, Tensor workspace, int b_type_id, "
    "Tensor new_required, SymInt size_m, SymInt size_n, SymInt size_k) -> Tensor",
}


@pytest.mark.parametrize("schema", sorted(_MARLIN_SCHEMAS))
def test_marlin_gemm_arguments_follow_the_op_schema(schema):
    import unsloth.kernels.int4_packed as ip

    lib = torch.library.Library("unsloth_marlin_schema_test", "FRAGMENT")
    name = f"marlin_gemm_{schema}"
    lib.define(name + _MARLIN_SCHEMAS[schema])
    op = getattr(torch.ops.unsloth_marlin_schema_test, name).default
    mq, ms, mz, ws = (torch.zeros(i + 1) for i in range(4))
    args = ip._marlin_gemm_args(
        op, c_or_none = None, b_q_weight = mq, b_bias_or_none = None, b_scales = ms, b_zeros_or_none = mz,
        workspace = ws, b_type_id = 7, size_n = 64, size_k = 128, is_k_full = True, use_atomic_add = False,
        use_fp32_reduce = True, is_zp_float = False,
    )  # fmt: skip
    if schema == "unknown_required":
        assert args is None
        return
    pre, post = args
    names = [a.name for a in op._schema.arguments]
    m = names.index("size_m")
    by_name = dict(zip(names[1:m], pre)) | dict(zip(names[m + 1 :], post))
    assert len(pre) == m - 1 and len(post) == len(names) - m - 1
    assert (
        by_name["b_q_weight"] is mq
        and by_name["b_scales"] is ms
        and by_name["b_zeros_or_none"] is mz
    )
    assert by_name["workspace"] is ws and by_name["b_type_id"] == 7
    assert (by_name["size_n"], by_name["size_k"], by_name["use_fp32_reduce"]) == (64, 128, True)
    assert (
        by_name["a_scales"] is None
        and by_name.get("g_idx_or_none") is None
        and by_name.get("perm_or_none") is None
    )


@needs_gpu
@needs_ct
@needs_sm80
def test_train_mode_no_grad_forward_skips_the_fused_kernel_cache():
    # Checkpointing's first forward runs under no_grad in train mode: it must match the recompute.
    from unsloth.kernels.int4_packed import int4_dequantize

    lin, _, _ = _repacked_linear()
    qs = lin.quant_state
    x = torch.randn(2, 1024, device = DEVICE, dtype = torch.bfloat16)
    want = x @ int4_dequantize(lin._parameters["weight_packed"], qs, torch.bfloat16).t()

    lin.train()
    with torch.no_grad():
        y = lin(x)
        # The fast LoRA kernels call int4_matmul directly inside their autograd forward.
        from unsloth.kernels.utils import matmul_lora
        z = matmul_lora(x, lin.weight, lin.quant_state, None, None, None)
    assert qs._fast is None and torch.equal(y, want) and torch.equal(z, want)

    lin.eval()
    with torch.no_grad():
        matmul_lora(x, lin.weight, lin.quant_state, None, None, None)
    assert qs._fast is not None
    lin.train()
    assert qs._fast is None


def _plain_linear(group = 128, symmetric = False):
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear

    torch.manual_seed(0)
    packed, ref, gs = _packed_layer(256, 1024, 4, group, symmetric, False, torch.bfloat16)
    lin = Int4PackedLinear.__new__(Int4PackedLinear)
    torch.nn.Module.__init__(lin)
    lin.in_features, lin.out_features = 1024, 256
    for name, tensor in packed.items():
        lin.register_parameter(name, torch.nn.Parameter(tensor.clone(), requires_grad = False))
    lin.register_parameter("bias", None)
    lin._int4_bits, lin._int4_group_size = 4, gs
    return lin


@needs_gpu
@needs_ct
@pytest.mark.parametrize("layout", ["checkpoint", "repacked"])
def test_training_linear_traces_inside_torch_compile(layout):
    import torch._dynamo.utils as dynamo_utils

    if layout == "repacked":
        if not has_real_cuda() or torch.cuda.get_device_capability() < (8, 0):
            pytest.skip("tensor-core layouts need sm_80+")
        lin = _repacked_linear()[0]
    else:
        lin = _plain_linear()
        assert lin.quant_state.layout is None
    lin.train()

    def step(x):
        return lin(x * 1)

    torch._dynamo.reset()
    dynamo_utils.counters.clear()
    compiled = torch.compile(step, fullgraph = True)
    try:
        for rows in (37, 64, 129, 500):
            g = torch.Generator(device = DEVICE).manual_seed(rows)
            x = torch.randn(2, rows, 1024, device = DEVICE, dtype = torch.bfloat16, generator = g)
            dy = torch.randn(2, rows, 256, device = DEVICE, dtype = torch.bfloat16, generator = g)
            xe = x.clone().requires_grad_(True)
            ye = step(xe)
            ye.backward(dy)
            xc = x.clone().requires_grad_(True)
            yc = compiled(xc)
            yc.backward(dy)
            assert torch.equal(yc, ye) and torch.equal(xc.grad, xe.grad), rows
        assert sum(dynamo_utils.counters["graph_break"].values()) == 0
    finally:
        torch._dynamo.reset()


def _random_words(
    N,
    K,
    group,
    sym,
    seed = 0,
):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    words = torch.randint(
        -(2**31), 2**31 - 1, (N, K // 8), device = "cuda", dtype = torch.int32, generator = g
    )
    scale = (torch.rand(N, K // group, device = "cuda", generator = g) * 0.01 + 1e-3).to(torch.bfloat16)
    zp = None
    if not sym:
        zp = torch.randint(
            -(2**31),
            2**31 - 1,
            ((N + 7) // 8, K // group),
            device = "cuda",
            dtype = torch.int32,
            generator = g,
        )
    return words, scale, zp


def _peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return out, (torch.cuda.max_memory_allocated() - before) / 2**20


def _marlin_words(ip, words, N, K):
    TN, TK, _, bits = ip._LAYOUTS["marlin"]
    codes = (
        (words.unsqueeze(-1) >> torch.arange(0, 32, 4, device = "cuda", dtype = torch.int32)) & 15
    ).reshape(-1)
    e = torch.arange(N * K, device = "cuda", dtype = torch.int64)
    tile, local = e // 1024, e % 1024
    tn, tk = tile % (N // TN), tile // (N // TN)
    dest = torch.zeros_like(local)
    for b, d in enumerate(bits):
        dest |= ((local >> b) & 1) << d
    v = codes[(tn * TN + dest // TK) * K + tk * TK + dest % TK].view(-1, 8).to(torch.int32)
    out = torch.zeros(v.shape[0], dtype = torch.int32, device = "cuda")
    for i in range(8):
        out |= v[:, i] << (4 * i)
    return out.view(N, K // 8)


@needs_gpu
@needs_sm80
@pytest.mark.parametrize("layout", ["tinygemm", "marlin"])
@pytest.mark.parametrize("sym", [True, False])
def test_repack_checks_every_value_in_row_chunks(layout, sym, monkeypatch):
    import unsloth.kernels.int4_packed as ip

    N, K = 1088, 1024
    words, scale, zp = _random_words(N, K, 128, sym)
    if layout == "tinygemm":
        if not hasattr(torch, "_convert_weight_to_int4pack"):
            pytest.skip(
                reason = "this torch build has no _convert_weight_to_int4pack, so no tinygemm repack to check"
            )
        good = ip._repack_words("tinygemm", words, N, K)
    else:
        good = _marlin_words(ip, words, N, K)
    monkeypatch.setattr(ip, "_pick_layout", lambda packed, qs: layout)
    monkeypatch.setattr(ip, "_layout_verified", lambda layout, device: True)
    monkeypatch.setattr(ip, "_REPACK_CHECK_BYTES", 128 * K * 2, raising = False)
    ref = ip.int4_dequantize(
        words, ip.Int4QuantState(scale, zp, None, (N, K), 4, 128, torch.bfloat16)
    )
    for row in (None, 0, N - 1):
        bad = good.clone()
        if row is not None:
            if layout == "marlin":
                bad.view(K // 16, N // 64, 128)[-1, row // 64, -1] ^= 1 << 29
            else:
                bad[row, -1] ^= 1 << 29
        monkeypatch.setattr(ip, "_repack_words", lambda *a, w = bad: w.clone())
        W = words.clone()
        qs = ip.Int4QuantState(scale, zp, None, (N, K), 4, 128, torch.bfloat16)
        got = ip.int4_repack_(W, qs)
        if row is None:
            assert got == layout and qs.layout == layout and torch.equal(W, good)
            assert torch.equal(ip.int4_dequantize(W, qs), ref)
        else:
            assert got is None and qs.layout is None and torch.equal(W, words), row


@needs_gpu
@needs_sm80
def test_repack_check_does_not_decode_the_whole_weight_twice(monkeypatch):
    import unsloth.kernels.int4_packed as ip

    N, K = 8192, 4096
    words, scale, zp = _random_words(N, K, 128, False)
    good = _marlin_words(ip, words, N, K)
    monkeypatch.setattr(ip, "_pick_layout", lambda packed, qs: "marlin")
    monkeypatch.setattr(ip, "_layout_verified", lambda layout, device: True)
    monkeypatch.setattr(ip, "_repack_words", lambda *a: good.clone())
    qs = ip.Int4QuantState(scale, zp, None, (N, K), 4, 128, torch.bfloat16)
    got, peak = _peak_mib(lambda: ip.int4_repack_(words, qs))
    assert got == "marlin"
    # 16 MiB words + 3 x 16 MiB chunk budget (chunk, two decodes) + 8 MiB mask; whole decodes took 176 MiB.
    assert peak <= words.nbytes / 2**20 + 3 * 16 + 8, peak


@needs_gpu
@needs_sm80
def test_tinygemm_repack_swaps_nibbles_in_bytes():
    import unsloth.kernels.int4_packed as ip

    if not hasattr(torch, "_convert_weight_to_int4pack"):
        pytest.skip(
            reason = "torch build lacks _convert_weight_to_int4pack, so there is no tinygemm repack to test"
        )
    N, K = 2048, 4096
    words, _, _ = _random_words(N, K, 128, True)
    # Old int32-widening swap as the reference.
    b = words.unsqueeze(-1) >> torch.arange(0, 32, 8, device = "cuda", dtype = torch.int32)
    pairs = (((b & 15) << 4) | ((b >> 4) & 15)).to(torch.uint8).reshape(N, K // 2)
    want = torch._convert_weight_to_int4pack(pairs, 8).reshape(N, K // 8)
    del b, pairs
    checkpoint = words.clone()
    got, peak = _peak_mib(lambda: ip._repack_words("tinygemm", words, N, K))
    assert torch.equal(got, want) and torch.equal(words, checkpoint)
    # Output plus two byte buffers; the old int32 widening needed 16x the words.
    assert peak <= 4 * words.nbytes / 2**20, peak
    strided = words.t().contiguous().t()
    assert torch.equal(ip._repack_words("tinygemm", strided, N, K), want)


@needs_gpu
@needs_sm80
@pytest.mark.parametrize("sym", [True, False])
def test_unpack_writes_checkpoint_words_without_dense_codes(sym, monkeypatch):
    import unsloth.kernels.int4_packed as ip

    if not hasattr(torch, "_convert_weight_to_int4pack"):
        pytest.skip(reason = "torch lacks _convert_weight_to_int4pack (tinygemm layout)")
    monkeypatch.setattr(ip, "_MARLIN_API", False)
    N, K = 2048, 4096
    words, scale, zp = _random_words(N, K, 128, sym)
    checkpoint = words.clone()
    qs = ip.Int4QuantState(scale, zp, None, (N, K), 4, 128, torch.bfloat16)
    assert ip.int4_repack_(words, qs) == "tinygemm"
    got, peak = _peak_mib(lambda: ip.int4_unpack(words, qs))
    assert got.dtype == torch.int32 and got.is_contiguous() and torch.equal(got, checkpoint)
    # Output only: dense int8 codes plus their int32 cast would be ~11x the words.
    assert peak <= 1.5 * words.nbytes / 2**20, peak


@needs_gpu
@needs_ct
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize(
    "out_f", [64, 4096]
)  # split-K (atomics) on any GPU over 8 SMs, and single-pass
def test_decode_gemv_traces_inside_torch_compile(out_f, symmetric):
    import torch._dynamo.utils as dynamo_utils
    from unsloth.kernels.int4_packed import int4_matmul
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear

    dtype = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
    torch.manual_seed(0)
    packed, _, gs = _packed_layer(out_f, 1024, 4, 128, symmetric, False, dtype)
    lin = Int4PackedLinear.__new__(Int4PackedLinear)
    torch.nn.Module.__init__(lin)
    lin.in_features, lin.out_features = 1024, out_f
    for name, tensor in packed.items():
        lin.register_parameter(name, torch.nn.Parameter(tensor.clone(), requires_grad = False))
    lin.register_parameter("bias", None)
    lin._int4_bits, lin._int4_group_size, lin._int4_dtype = 4, gs, dtype
    lin.eval()
    qs = lin.quant_state
    assert qs.layout is None and not qs.training

    def step(x):
        return lin(x * 1)

    def step_out(x, out):
        return int4_matmul(x, lin.weight, qs, out = out)

    torch._dynamo.reset()
    dynamo_utils.counters.clear()
    compiled = torch.compile(step, fullgraph = True)
    compiled_out = torch.compile(step_out, fullgraph = True)
    try:
        with torch.no_grad():
            for shape in ((1, 1, 1024), (1, 1024)):
                g = torch.Generator(device = "cuda").manual_seed(len(shape))
                x = torch.randn(*shape, device = "cuda", dtype = dtype, generator = g)
                ye = step(x)
                ref = x.float().reshape(-1, 1024) @ lin.dequantize_weight(torch.float32).t()
                assert (ye.float().reshape(-1, out_f) - ref).abs().max() < 0.05
                yc = compiled(x)
                torch.testing.assert_close(yc, ye, rtol = 0, atol = 1e-2, msg = lambda m: f"{out_f}: {m}")
                out = torch.empty((*shape[:-1], out_f), device = "cuda", dtype = dtype)
                yo = compiled_out(x, out)
                torch.testing.assert_close(
                    out, ye, rtol = 0, atol = 1e-2, msg = lambda m: f"{out_f} out=: {m}"
                )
                assert yo.data_ptr() == out.data_ptr()
        assert sum(dynamo_utils.counters["graph_break"].values()) == 0, dict(
            dynamo_utils.counters["graph_break"]
        )
    finally:
        torch._dynamo.reset()
