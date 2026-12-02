# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""LoRA GGUF export of routed-expert LoRA (PEFT target_parameters on the fused mlp.experts stacks) for Qwen3-MoE and
Qwen3.5 / 3.6 MoE. The adapter copy handed to llama.cpp's convert_lora_to_gguf.py carries the per-expert Linear
names its Qwen2MoeModel stacks into ffn_{gate,up,down}_exps, and the per-expert factors it stacks give, under
llama.cpp's mul_mat_id LoRA (b[e] @ a[e] * alpha / rank), exactly PEFT's own delta. The converter step is emulated
(stack the experts of a layer, as Qwen2MoeModel.modify_tensors does), so no llama.cpp checkout is needed.
CPU, real PEFT on tiny transformers models, without `import unsloth` (which wants a GPU)."""

import ast
import json
import os
import pathlib
import re
from collections import defaultdict

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("safetensors")
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

_SAVE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "save.py"
_NAMES = {"_lora_gguf_per_expert_adapter", "_GGUF_LORA_PER_EXPERT_LEAVES", "_LORA_FACTOR_KEY"}
H, I, E, R, LAYERS, ALPHA = 64, 48, 4, 4, 2, 8
# model_type -> (block holding the experts, the per-expert gate / up / down leaves llama.cpp's converter stacks)
_LAYOUT = {
    "qwen3_moe": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "qwen3_5_moe": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "lfm2_moe": ("feed_forward", ("w1", "w3", "w2")),
}


def _helper():
    tree = ast.parse(_SAVE.read_text(encoding = "utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _NAMES:
            node.decorator_list = []
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) in _NAMES for t in node.targets
        ):
            nodes.append(node)
    namespace = {"os": os, "re": re, "torch": torch}
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    return namespace["_lora_gguf_per_expert_adapter"]


def _model(arch):
    if arch == "qwen3_moe":
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
        config = Qwen3MoeConfig(
            vocab_size = 128,
            hidden_size = H,
            intermediate_size = 96,
            moe_intermediate_size = I,
            num_hidden_layers = LAYERS,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 32,
            num_experts = E,
            num_experts_per_tok = 2,
        )
        return Qwen3MoeForCausalLM(config)
    if arch == "lfm2_moe":
        pytest.importorskip("transformers.models.lfm2_moe")
        from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

        config = Lfm2MoeConfig(
            vocab_size = 128,
            hidden_size = H,
            intermediate_size = 96,
            moe_intermediate_size = I,
            num_hidden_layers = LAYERS,
            layer_types = ["conv", "full_attention"],
            num_dense_layers = 0,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            num_experts = E,
            num_experts_per_tok = 2,
        )
        return Lfm2MoeForCausalLM(config)
    pytest.importorskip("transformers.models.qwen3_5_moe")
    from transformers import Qwen3_5MoeForCausalLM
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        vocab_size = 128,
        hidden_size = H,
        num_hidden_layers = LAYERS,
        layer_types = ["linear_attention", "full_attention"],
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        linear_num_key_heads = 1,
        linear_num_value_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        num_experts = E,
        num_experts_per_tok = 2,
        moe_intermediate_size = I,
        shared_expert_intermediate_size = 32,
    )
    return Qwen3_5MoeForCausalLM(config)


def _peft_model(
    arch,
    tmp_path,
    stacks = ("gate_up_proj", "down_proj"),
):
    torch.manual_seed(0)
    block = _LAYOUT[arch][0]
    base = _model(arch)
    if not any(n.endswith(f"{block}.experts.gate_up_proj") for n, _ in base.named_parameters()):
        pytest.skip(f"{arch} experts are per-expert Linears here (transformers < 5)")
    model = get_peft_model(
        base,
        LoraConfig(
            r = R,
            lora_alpha = ALPHA,
            target_modules = ["q_proj"],
            target_parameters = [f"{block}.experts.{stack}" for stack in stacks],
        ),
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    return model, adapter


def _peft_deltas(model):
    from peft.tuners.lora.layer import ParamWrapper

    deltas = {}
    for name, module in model.named_modules():
        if isinstance(module, ParamWrapper):
            owner = name
            while owner.endswith(".base_layer"):
                owner = owner[: -len(".base_layer")]
            layer = int(re.search(r"\.layers\.(\d+)\.", owner).group(1))
            # (experts, out, in), PEFT's alpha / r included
            deltas[(layer, module.parameter_name)] = (
                module.get_delta_weight("default").detach().double()
            )
    return deltas


def _converted(tensors):
    """What convert_lora_to_gguf.py writes for the experts: per layer and leaf, the experts' factors stacked."""
    experts = defaultdict(dict)
    rest = {}
    for key, value in tensors.items():
        m = re.match(
            r"^base_model\.model\.model\.layers\.(\d+)\.(?:mlp|feed_forward)\.experts\.(\d+)\.(\w+)\.(lora_A|lora_B)\.weight$",
            key,
        )
        if m is None:
            rest[key] = value
            continue
        layer, expert, leaf, kind = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        experts[(layer, leaf)][(expert, kind)] = value
    stacked = {}
    for (layer, leaf), parts in experts.items():
        # Qwen2MoeModel stacks a layer only once all n_experts * 3 leaves are there.
        assert sorted(parts) == sorted((e, k) for e in range(E) for k in ("lora_A", "lora_B")), (
            layer,
            leaf,
        )
        a = torch.stack(
            [parts[(e, "lora_A")] for e in range(E)]
        )  # ggml ffn_*_exps.lora_a (E, r, in)
        b = torch.stack(
            [parts[(e, "lora_B")] for e in range(E)]
        )  # ggml ffn_*_exps.lora_b (E, out, r)
        stacked[(layer, leaf)] = (a.double(), b.double())
    return stacked, rest


def _llama_cpp_delta(a, b, alpha):
    return (b @ a) * (alpha / b.shape[-1])  # build_lora_mm_id: scale = alpha / lora_b->ne[0]


def _rewrite(model, adapter, tmp_path):
    out = _helper()(model, str(adapter), str(tmp_path / "experts"))
    assert out == str(tmp_path / "experts")
    with open(os.path.join(out, "adapter_config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    return load_file(os.path.join(out, "adapter_model.safetensors")), config


@pytest.mark.parametrize("arch", ["qwen3_moe", "qwen3_5_moe", "lfm2_moe"])
def test_llama_cpp_applies_exactly_the_peft_expert_delta(arch, tmp_path):
    model, adapter = _peft_model(arch, tmp_path)
    tensors, config = _rewrite(model, adapter, tmp_path)
    stacked, rest = _converted(tensors)
    # The architecture's own leaf names, renamed to the roles they play.
    role = dict(zip(_LAYOUT[arch][1], ("gate_proj", "up_proj", "down_proj")))
    stacked = {(layer, role[leaf]): value for (layer, leaf), value in stacked.items()}
    alpha = float(config["lora_alpha"])
    assert sorted(stacked) == [
        (l, leaf) for l in range(LAYERS) for leaf in ("down_proj", "gate_proj", "up_proj")
    ]
    for (layer, leaf), (a, b) in stacked.items():
        out_features, in_features = {"gate_proj": (I, H), "up_proj": (I, H), "down_proj": (H, I)}[
            leaf
        ]
        assert tuple(a.shape) == (E, R, in_features) and tuple(b.shape) == (E, out_features, R), (
            layer,
            leaf,
        )
    deltas = _peft_deltas(model)
    assert len(deltas) == 2 * LAYERS
    for (layer, parameter), want in deltas.items():
        if parameter == "gate_up_proj":
            got = torch.cat(
                [
                    _llama_cpp_delta(*stacked[(layer, leaf)], alpha)
                    for leaf in ("gate_proj", "up_proj")
                ],
                dim = 1,
            )
        else:
            got = _llama_cpp_delta(*stacked[(layer, "down_proj")], alpha)
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6, msg = f"{layer} {parameter}")
    # Non-expert LoRA is handed on untouched, and nothing is left under the fused module name.
    saved = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    kept = {k: v for k, v in saved.items() if ".experts." not in k}
    assert rest.keys() == kept.keys()
    assert all(torch.equal(rest[k], kept[k]) for k in kept)
    assert any(".q_proj." in k for k in rest)


@pytest.mark.parametrize("adapted", ["gate_up_proj", "down_proj"])
def test_one_adapted_stack_gets_zero_factors_for_the_other(tmp_path, adapted):
    # The converter emits a layer's experts only once all n_experts x {gate, up, down} leaves are there.
    model, adapter = _peft_model("qwen3_moe", tmp_path, stacks = [adapted])
    tensors, config = _rewrite(model, adapter, tmp_path)
    stacked, _ = _converted(tensors)
    alpha = float(config["lora_alpha"])
    zero = ("down_proj",) if adapted == "gate_up_proj" else ("gate_proj", "up_proj")
    for layer in range(LAYERS):
        assert sorted(leaf for l, leaf in stacked if l == layer) == [
            "down_proj",
            "gate_proj",
            "up_proj",
        ]
        for leaf in zero:
            a, b = stacked[(layer, leaf)]
            in_features, out_features = (I, H) if leaf == "down_proj" else (H, I)
            assert tuple(a.shape) == (E, 1, in_features) and tuple(b.shape) == (E, out_features, 1)
            assert not a.any() and not b.any()
        want = _peft_deltas(model)[(layer, adapted)]
        if adapted == "gate_up_proj":
            got = torch.cat(
                [
                    _llama_cpp_delta(*stacked[(layer, leaf)], alpha)
                    for leaf in ("gate_proj", "up_proj")
                ],
                dim = 1,
            )
        else:
            got = _llama_cpp_delta(*stacked[(layer, "down_proj")], alpha)
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)


def test_transposed_pair_and_grouped_lora_b_give_the_same_gguf(tmp_path):
    """PEFT 0.18 trains an (experts, out, in) stack as the transposed pair (lora_A over `out`), and Unsloth's legacy
    lora_B packing is expert-grouped; both must come out as the same llama.cpp factors."""
    model, adapter = _peft_model("qwen3_moe", tmp_path)
    reference, _ = _rewrite(model, adapter, tmp_path)
    saved = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    variant, record = {}, {}
    for key, value in saved.items():
        if ".experts." not in key or not key.endswith("lora_A.weight"):
            if ".experts." not in key:
                variant[key] = value
            continue
        prefix = key[: -len(".lora_A.weight")]
        a = value.reshape(E, R, -1)  # (E, r, in)
        b = saved[prefix + ".lora_B.weight"]
        b = b.reshape(b.shape[0], R, E).permute(2, 0, 1)  # (E, out, r)
        # transposed pair: lora_A' (E * r, out) = b^T per expert, lora_B' (in, r * E) grouped by expert = a^T
        variant[prefix + ".lora_A.weight"] = b.transpose(1, 2).reshape(E * R, -1).contiguous()
        variant[prefix + ".lora_B.weight"] = (
            a.permute(2, 0, 1).reshape(a.shape[-1], E * R).contiguous()
        )
    record = {"lora_A_layout": "grouped_by_expert", "lora_B_layout": "grouped_by_expert"}
    folder = tmp_path / "variant"
    folder.mkdir()
    save_file(variant, str(folder / "adapter_model.safetensors"))
    config = json.loads((adapter / "adapter_config.json").read_text())
    config["unsloth_fused_expert_lora"] = record
    (folder / "adapter_config.json").write_text(json.dumps(config))
    out = _helper()(model, str(folder), str(tmp_path / "variant_out"))
    got = load_file(os.path.join(out, "adapter_model.safetensors"))
    assert got.keys() == reference.keys()
    for key in reference:
        torch.testing.assert_close(got[key], reference[key], rtol = 0, atol = 0, msg = key)


def test_other_architectures_are_left_to_the_converter(tmp_path):
    model, adapter = _peft_model("qwen3_moe", tmp_path)
    model.config.model_type = "some_other_moe"
    assert _helper()(model, str(adapter), str(tmp_path / "experts")) is None
    assert not (tmp_path / "experts").exists()
