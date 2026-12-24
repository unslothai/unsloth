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
"""DeepSeek-V4.1 LoRA -> GGUF: every pair must give the delta PEFT applies, under the base GGUF's tensor name."""

import importlib.util
import json
import os
import types

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")
save_file = pytest.importorskip("safetensors.torch").save_file

_PATH = os.path.join(
    os.path.dirname(__file__), "..", "unsloth", "models", "deepseek_v41", "lora_gguf.py"
)
_spec = importlib.util.spec_from_file_location("_dsv41_lora_gguf_under_test", _PATH)
lora_gguf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lora_gguf)

E, H, F, R, G = 3, 64, 32, 4, 2
_CONFIG = types.SimpleNamespace(model_type = "deepseek_v41_text", o_groups = G)
_LINEARS = {  # module: (out, in)
    "self_attn.q_a_proj": (32, H),
    "self_attn.q_b_proj": (96, 32),
    "self_attn.kv_proj": (32, H),
    "self_attn.o_a_proj": (G * 48, 32),
    "self_attn.o_b_proj": (H, G * 48),
    "self_attn.compressor.kv_proj": (32, H),
    "self_attn.compressor.gate_proj": (32, H),
    "self_attn.indexer.k_proj": (16, 32),
    "self_attn.indexer.q_b_proj": (32, 32),
    "self_attn.indexer.weights_proj": (2, H),
    "mlp.shared_experts.gate_proj": (F, H),
    "mlp.shared_experts.up_proj": (F, H),
    "mlp.shared_experts.down_proj": (H, F),
    "engram.wkv": (5 * H, 160),
}


def _adapter(tmp_path, extra = ()):
    torch.manual_seed(0)
    pre, w = "base_model.model.model.layers.1.", {}
    for name, (out, inp) in _LINEARS.items():
        w[f"{pre}{name}.lora_A.weight"], w[f"{pre}{name}.lora_B.weight"] = (
            torch.randn(R, inp),
            torch.randn(out, R),
        )
    for name, (out, inp) in {"gate_up_proj": (2 * F, H), "down_proj": (H, F)}.items():
        w[f"{pre}mlp.experts.{name}.lora_A.weight"] = torch.randn(E, R, inp)
        w[f"{pre}mlp.experts.{name}.lora_B.weight"] = torch.randn(E, out, R)
    w.update({k: torch.randn(4, 4) for k in extra})
    save_file(w, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"lora_alpha": 8, "r": R}))
    return pre, w


def _read(path):
    reader = gguf.GGUFReader(str(path))
    fields = {k: f.contents() for k, f in reader.fields.items()}
    out = {}
    for t in reader.tensors:
        data = np.array(t.data)
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            data = torch.from_numpy(data.view(np.int16)).view(torch.bfloat16).float().numpy()
        elif t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            data = gguf.quants.dequantize(data, t.tensor_type)
        out[t.name] = (
            [int(n) for n in t.shape],
            torch.from_numpy(np.array(data, dtype = np.float32)),
        )
    return fields, out


@pytest.mark.parametrize(
    "outtype, tol", [("f32", 1e-6), ("f16", 2e-3), ("bf16", 2e-2), ("q8_0", 5e-2)]
)
def test_every_pair_is_the_peft_delta_under_the_gguf_name(tmp_path, outtype, tol):
    pre, w = _adapter(tmp_path)
    out = tmp_path / "a.gguf"
    pairs = lora_gguf.write_deepseek_v41_lora_gguf(str(tmp_path), _CONFIG, out, outtype)
    fields, got = _read(out)
    assert fields["general.architecture"] == "deepseek41" and fields["general.type"] == "adapter"
    assert fields["adapter.type"] == "lora" and fields["adapter.lora.alpha"] == 8.0
    assert pairs == len(_LINEARS) + 3 and len(got) == 2 * pairs
    a = lambda n: w[f"{pre}{n}.lora_A.weight"]  # noqa: E731
    b = lambda n: w[f"{pre}{n}.lora_B.weight"]  # noqa: E731
    want = {lora_gguf._LAYER_TENSORS[n]: b(n) @ a(n) for n in _LINEARS if n != "self_attn.o_a_proj"}
    # The grouped projection is three-dimensional in llama.cpp: one (A, B) block per group.
    want["attn_output_a"] = (b("self_attn.o_a_proj") @ a("self_attn.o_a_proj")).view(G, 48, 32)
    gate_up = b("mlp.experts.gate_up_proj") @ a("mlp.experts.gate_up_proj")
    want["ffn_gate_exps"], want["ffn_up_exps"] = gate_up.chunk(2, dim = 1)
    want["ffn_down_exps"] = b("mlp.experts.down_proj") @ a("mlp.experts.down_proj")
    for name, delta in want.items():
        (ne_a, A), (ne_b, B) = (got[f"blk.1.{name}.weight.lora_{s}"] for s in "ab")
        # llama.cpp's checks: a [in, r, n], b [r, out, n]
        assert ne_a[0] == delta.shape[-1] and ne_b[1] == delta.shape[-2] and ne_a[1] == ne_b[0] == R
        assert ne_a[2:] == ne_b[2:] == ([delta.shape[0]] if delta.dim() == 3 else [])
        assert (B @ A - delta).abs().max() <= tol * delta.abs().max(), name


def test_names_are_the_ones_the_packed_loader_reads():
    archs = pytest.importorskip("unsloth.models.gguf_packed_archs")
    try:
        transforms = archs._deepseek41(None)
    except NameError:
        pytest.skip("packed GGUF loading needs transformers 5")
    for module, tensor in {
        **lora_gguf._LAYER_TENSORS,
        "mlp.experts.down_proj": "ffn_down_exps",
    }.items():
        name = f"blk.1.{tensor}.weight"
        for t in transforms:
            name = t.rename_source_key(name)[0]
        assert name in (f"model.layers.1.{module}.weight", f"model.layers.1.{module}"), tensor


def test_a_tensor_llama_cpp_cannot_hold_is_refused_before_writing(tmp_path):
    _adapter(tmp_path, extra = ["base_model.model.model.layers.1.mlp.gate.weight"])
    out = tmp_path / "a.gguf"
    with pytest.raises(NotImplementedError, match = "mlp.gate.weight"):
        lora_gguf.write_deepseek_v41_lora_gguf(str(tmp_path), _CONFIG, out)
    assert not out.exists()


def test_a_merged_gguf_is_refused_only_with_an_adapter():
    model = types.SimpleNamespace(config = _CONFIG)
    lora_gguf.refuse_merged_deepseek_v41_gguf(model)
    model.peft_config = {"default": object()}
    with pytest.raises(NotImplementedError, match = 'save_method = "lora"'):
        lora_gguf.refuse_merged_deepseek_v41_gguf(model)
    model.config = types.SimpleNamespace(model_type = "llama")
    lora_gguf.refuse_merged_deepseek_v41_gguf(model)


def test_a_refused_merge_leaves_a_saved_adapter_in_place(tmp_path):
    save = pytest.importorskip("unsloth.save")
    _adapter(tmp_path)
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(model_type = "deepseek_v41_text", _name_or_path = "a/b")
    model.peft_config = {"default": object()}
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(NotImplementedError, match = 'save_method = "lora"'):
        save.unsloth_save_pretrained_gguf(model, str(tmp_path), tokenizer = object())
    assert sorted(p.name for p in tmp_path.iterdir()) == before
