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

import sys

import numpy as np
import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import _block_compile as bc
from unsloth.models import gguf_packed as gp

_HIDDEN, _EXPERTS, _FFN, _VOCAB = 256, 4, 256, 512
_PLAN = [("Q4_K", "Q6_K"), ("Q5_K", "Q6_K"), ("Q4_K", "Q8_0"), ("Q2_K", "Q3_K"), ("Q4_K", "Q6_K")]
_F16_FIELDS = {
    "Q2_K": (80, 82),
    "Q3_K": (108,),
    "Q4_K": (0, 2),
    "Q5_K": (0, 2),
    "Q6_K": (208,),
    "Q8_0": (0,),
}


def _supported():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    pytest.importorskip("transformers.models.qwen3_moe")
    pytest.importorskip("gguf")
    cls = gp.gguf_expert_param_class()
    if cls is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")


def _blocks(name, rows, cols, seed):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (_EXPERTS * rows * cols // elems, size), dtype = np.uint8)
    scale = np.array([0.01], dtype = np.float16).view(np.uint8)
    for offset in _F16_FIELDS[name]:
        raw[:, offset : offset + 2] = scale
    return raw.reshape(_EXPERTS, rows, ref.row_bytes(t, cols))


def _write(path):
    import gguf

    arch = "qwen3moe"
    writer = gguf.GGUFWriter(str(path), arch)
    for key, value in {
        "context_length": 256,
        "embedding_length": _HIDDEN,
        "block_count": len(_PLAN),
        "feed_forward_length": 512,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "expert_count": _EXPERTS,
        "expert_used_count": 2,
        "expert_feed_forward_length": _FFN,
    }.items():
        writer.add_uint32(f"{arch}.{key}", value)
    writer.add_float32(f"{arch}.rope.freq_base", 1e6)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])
    rng = np.random.default_rng(0)

    def f32(*shape, norm = False):
        if norm:
            return (1 + 0.2 * rng.standard_normal(shape)).astype(np.float32)
        return (rng.standard_normal(shape) / shape[-1] ** 0.5).astype(np.float32)

    writer.add_tensor("token_embd.weight", f32(_VOCAB, _HIDDEN))
    writer.add_tensor("output.weight", f32(_VOCAB, _HIDDEN))
    writer.add_tensor("output_norm.weight", f32(_HIDDEN, norm = True))
    for layer, (gate_up, down) in enumerate(_PLAN):
        p = f"blk.{layer}."
        writer.add_tensor(p + "attn_q.weight", f32(256, _HIDDEN))
        writer.add_tensor(p + "attn_k.weight", f32(128, _HIDDEN))
        writer.add_tensor(p + "attn_v.weight", f32(128, _HIDDEN))
        writer.add_tensor(p + "attn_output.weight", f32(_HIDDEN, 256))
        writer.add_tensor(p + "attn_q_norm.weight", f32(128, norm = True))
        writer.add_tensor(p + "attn_k_norm.weight", f32(128, norm = True))
        writer.add_tensor(p + "attn_norm.weight", f32(_HIDDEN, norm = True))
        writer.add_tensor(p + "ffn_norm.weight", f32(_HIDDEN, norm = True))
        writer.add_tensor(p + "ffn_gate_inp.weight", f32(_EXPERTS, _HIDDEN))
        for leaf, name, rows, cols in (
            ("ffn_gate_exps", gate_up, _FFN, _HIDDEN),
            ("ffn_up_exps", gate_up, _FFN, _HIDDEN),
            ("ffn_down_exps", down, _HIDDEN, _FFN),
        ):
            writer.add_tensor(
                p + leaf + ".weight",
                _blocks(name, rows, cols, 10 * layer + len(leaf)),
                raw_dtype = gguf.GGMLQuantizationType(ref.GGML_TYPE_IDS[name]),
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _load(tmp_path):
    from transformers import AutoModelForCausalLM

    _write(tmp_path / "tiny.gguf")
    with gp.gguf_packed_load(str(tmp_path / "tiny.gguf")):
        model = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    return model


def _expert_mixes(layers):
    return {
        tuple(p.ggml_type for p in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj))
        for layer in layers
    }


@pytest.fixture
def pinned_cpu_bf16_native():
    # Zoo reads CPU_BF16_NATIVE lazily at the first eager MoE call once any earlier test imported
    # unsloth_zoo.cpu.runtime. A read between this test's compiled trace and its eager arm flips the
    # CPU expert compute dtype: a recompile, or a bf16 graph against a float32 eager output.
    # Resolve it before tracing, as the CPU loader does. Never import the runtime here: unloaded, both
    # arms see None, and importing it would leave later tests in the state this fixture avoids.
    runtime = sys.modules.get("unsloth_zoo.cpu.runtime")
    try:
        from unsloth_zoo import packed_experts as pe
    except ImportError:
        pe = None
    native = getattr(pe, "CPU_BF16_NATIVE", None)
    if runtime is None or native is None or native[0] is not None:
        yield
        return
    try:
        native[0] = bool(runtime.cpu_bf16_supported())
    except Exception:
        native[0] = False
    try:
        yield
    finally:
        native[0] = None


def test_mixed_expert_types_share_one_compiled_graph(tmp_path, pinned_cpu_bf16_native):
    _supported()
    from torch._dynamo.testing import CompileCounter

    cls = gp.gguf_expert_param_class()
    if not cls.packed_symbolic_ints:
        pytest.skip("this unsloth_zoo passes the type in the op's constant arguments")
    model = _load(tmp_path)
    layers = list(model.model.layers)
    assert all(type(layer.mlp.experts.gate_up_proj) is cls for layer in layers)
    assert len(_expert_mixes(layers)) == 4
    gp.choose_shared_graph(layers, 64, bc._layer_kind)
    from unsloth_zoo.temporary_patches.utils import UNSLOTH_DECODE_COMPILE

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(type(layers[0].mlp).forward, backend = counter, dynamic = None)
    for i, layer in enumerate(layers):
        x = torch.randn(2, 5, _HIDDEN, generator = torch.Generator().manual_seed(i))
        x_c, x_e = x.clone().requires_grad_(), x.clone().requires_grad_()
        # Zoo disables the MoE forward outside a compiled block; enable it for this trace.
        UNSLOTH_DECODE_COMPILE[0] = True
        try:
            with bc._gguf_dynamic_params(layer):
                out_c = compiled(layer.mlp, x_c)
        finally:
            UNSLOTH_DECODE_COMPILE[0] = False
        out_c = out_c[0] if isinstance(out_c, tuple) else out_c
        out_e = layer.mlp(x_e)
        out_e = out_e[0] if isinstance(out_e, tuple) else out_e
        out_c.square().sum().backward()
        out_e.square().sum().backward()
        assert torch.isfinite(out_e).all()
        assert torch.equal(out_c, out_e) and torch.equal(x_c.grad, x_e.grad)
    assert (
        counter.frame_count == 1
    ), f"{counter.frame_count} graphs for {len(_expert_mixes(layers))} expert type mixes"


def test_expert_stack_type_is_an_op_operand():
    _supported()
    from unsloth_zoo import packed_experts as pe

    if not hasattr(pe, "_register_own_op_v2"):
        pytest.skip("this unsloth_zoo passes the type in the op's constant arguments")
    cls = gp.gguf_expert_param_class()
    blocks = torch.from_numpy(_blocks("Q4_K", 32, 256, 0).copy())
    stack = cls(blocks, ggml_type = ref.GGML_TYPE_IDS["Q4_K"], packed_cols = 256)
    meta = pe._own_op_meta(stack)
    assert "ggml_type=@0" in meta and "ggml_type=i" not in meta
    assert stack.packed_symbolic_values() == [stack.ggml_type]
    assert stack._ggml_tag.shape == (stack.ggml_type, 0)
    rebuilt = pe._own_rebuild(
        type(stack)._unsloth_own_key,
        blocks,
        stack.packed_scales,
        stack.packed_scales.new_empty((0,)),
        meta,
        [stack.ggml_type],
    )
    assert rebuilt.ggml_type == stack.ggml_type
    assert torch.equal(rebuilt.dequantize(torch.float32), stack.dequantize(torch.float32))
    assert stack.to("meta")._ggml_tag.device.type == "meta"
