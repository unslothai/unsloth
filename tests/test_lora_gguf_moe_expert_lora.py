# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import json
import os
import pathlib
import re
import shutil
from collections import defaultdict

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("safetensors")
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

_SAVE = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "save.py"
_NAMES = {
    "_lora_gguf_per_expert_adapter",
    "_gguf_lora_mapped_experts",
    "_stack_gpt_oss_linear_lora",
    "_lora_gguf_split_kv_b_adapter",
    "_GGUF_LORA_PER_EXPERT_LEAVES",
    "_GGUF_LORA_STACKED_EXPERT_NAMES",
    "_GGUF_LORA_INPUT_FIRST_EXPERTS",
    "_GGUF_LORA_ORIGINAL_EXPERT_STACKS",
    "_GGUF_LORA_FUSED_EXPERT_STACKS",
    "_LORA_FACTOR_KEY",
}
H, I, E, R, LAYERS, ALPHA = 64, 48, 4, 4, 2, 8
_LAYOUT = {
    "qwen3_moe": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "qwen3_5_moe": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "lfm2_moe": ("feed_forward", ("w1", "w3", "w2")),
    "glm4_moe": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "glm5_next_text": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "qwen4_exp_text": ("mlp", ("gate_proj", "up_proj", "down_proj")),
}


def _loaded():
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
    namespace = {"os": os, "re": re, "shutil": shutil, "torch": torch}
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    return namespace


def _helper():
    return _loaded()["_lora_gguf_per_expert_adapter"]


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
    if arch == "glm4_moe":
        from transformers import Glm4MoeConfig, Glm4MoeForCausalLM
        config = Glm4MoeConfig(
            vocab_size = 128,
            hidden_size = H,
            intermediate_size = 96,
            moe_intermediate_size = I,
            num_hidden_layers = LAYERS,
            first_k_dense_replace = 0,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 32,
            n_routed_experts = E,
            num_experts_per_tok = 2,
        )
        return Glm4MoeForCausalLM(config)
    if arch == "glm5_next_text":
        return _glm5_next_model()
    if arch == "qwen4_exp_text":
        return _qwen4_exp_model()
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


def _qwen4_exp_model():
    pytest.importorskip("transformers.models.qwen4_exp")
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    config = Qwen4ExpTextConfig(
        vocab_size = 128,
        hidden_size = H,
        num_hidden_layers = LAYERS,
        layer_types = ["linear_attention", "full_attention"],
        full_attention_interval = 2,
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
        ple_layer_ids = [],
        hc_count = 2,
        hc_lowrank = 8,
        indexer_n_heads = 1,
        indexer_kv_heads = 1,
        indexer_head_dim = 32,
        indexer_budget = 8,
        indexer_compress_ratio = 4,
        ngram_vocab_size_base = 97,
        ple_embed_dim = H,
        rope_parameters = {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
            "partial_rotary_factor": 0.25,
        },
    )
    return Qwen4ExpForCausalLM(config)


def _glm5_next_model():
    # Keep the `model.` prefix: it matches the GGUF loader's names for GLM-5.3-Flash.
    pytest.importorskip("transformers.models.glm5_next")
    from transformers.models.glm5_next import modeling_glm5_next as glm
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    class Glm5NextText(glm.Glm5NextPreTrainedModel):
        config_class = Glm5NextTextConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = glm.Glm5NextTextModel(config)
            self.post_init()

    config = Glm5NextTextConfig(
        vocab_size = 128,
        hidden_size = H,
        intermediate_size = 96,
        moe_intermediate_size = I,
        num_hidden_layers = LAYERS,
        layer_types = [
            "linear_attention",
            "full_attention",
        ],  # the config maps it to its own indexed type
        mlp_layer_types = ["sparse"] * LAYERS,
        indexer_types = ["full"] * LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        n_routed_experts = E,
        num_experts_per_tok = 2,
        n_shared_experts = 1,
        kv_lora_rank = 32,
        q_lora_rank = 32,
        qk_rope_head_dim = 0,
        qk_nope_head_dim = 16,
        v_head_dim = 16,
        linear_num_heads = 2,
        linear_head_dim = 16,
        linear_conv_kernel_dim = 4,
        index_n_heads = 2,
        index_head_dim = 16,
        index_topk = 8,
        index_kpool = 4,
        hc_mult = 2,
        max_position_embeddings = 128,
        bos_token_id = 0,
        eos_token_id = 1,
        pad_token_id = 2,
    )
    return Glm5NextText(config)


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
            deltas[(layer, module.parameter_name)] = (
                module.get_delta_weight("default").detach().double()
            )
    return deltas


def _converted(tensors):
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
        assert sorted(parts) == sorted((e, k) for e in range(E) for k in ("lora_A", "lora_B")), (
            layer,
            leaf,
        )
        a = torch.stack([parts[(e, "lora_A")] for e in range(E)])
        b = torch.stack([parts[(e, "lora_B")] for e in range(E)])
        stacked[(layer, leaf)] = (a.double(), b.double())
    return stacked, rest


def _llama_cpp_delta(a, b, alpha):
    return (b @ a) * (alpha / b.shape[-1])


def _rewrite(model, adapter, tmp_path):
    out = _helper()(model, str(adapter), str(tmp_path / "experts"))
    assert out == str(tmp_path / "experts")
    with open(os.path.join(out, "adapter_config.json"), encoding = "utf-8") as f:
        config = json.load(f)
    return load_file(os.path.join(out, "adapter_model.safetensors")), config


@pytest.mark.parametrize(
    "arch",
    ["qwen3_moe", "qwen3_5_moe", "lfm2_moe", "glm4_moe", "glm5_next_text", "qwen4_exp_text"],
)
def test_llama_cpp_applies_exactly_the_peft_expert_delta(arch, tmp_path):
    model, adapter = _peft_model(arch, tmp_path)
    tensors, config = _rewrite(model, adapter, tmp_path)
    stacked, rest = _converted(tensors)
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
    saved = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    kept = {k: v for k, v in saved.items() if ".experts." not in k}
    assert rest.keys() == kept.keys()
    assert all(torch.equal(rest[k], kept[k]) for k in kept)
    assert any(".q_proj." in k for k in rest)


@pytest.mark.parametrize("adapted", ["gate_up_proj", "down_proj"])
def test_one_adapted_stack_gets_zero_factors_for_the_other(tmp_path, adapted):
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
        a = value.reshape(E, R, -1)
        b = saved[prefix + ".lora_B.weight"]
        b = b.reshape(b.shape[0], R, E).permute(2, 0, 1)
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


def _gpt_oss_peft(
    tmp_path,
    ffn,
    stacks,
    is_transposed = True,
):
    from transformers import GptOssConfig, GptOssForCausalLM

    torch.manual_seed(0)
    config = GptOssConfig(
        vocab_size = 128,
        hidden_size = H,
        intermediate_size = ffn,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_local_experts = E,
        num_experts_per_tok = 2,
        layer_types = ["sliding_attention", "full_attention"],
    )
    base = GptOssForCausalLM(config)
    flagged = [module for module in base.modules() if hasattr(module, "is_transposed")]
    if is_transposed and not flagged:
        pytest.skip(
            reason = "transformers < 5 has no is_transposed flag: the peft_swapped case covers it"
        )
    # Without transformers 5's is_transposed flag, PEFT >= 0.19 swaps in / out features on gpt-oss too.
    for module in flagged:
        module.is_transposed = is_transposed
    model = get_peft_model(
        base,
        LoraConfig(
            r = R,
            lora_alpha = ALPHA,
            target_modules = ["q_proj"],
            target_parameters = [f"mlp.experts.{stack}" for stack in stacks],
        ),
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    return model, adapter


def _wrappers(model):
    from peft.tuners.lora.layer import ParamWrapper
    return [(n, m) for n, m in model.named_modules() if isinstance(m, ParamWrapper)]


_GPT_OSS_KEY = re.compile(
    r"^base_model\.model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\.(w[123])\.(lora_A|lora_B)\.weight$"
)


@pytest.mark.parametrize("ffn", [H, I], ids = ["square", "non_square"])
@pytest.mark.parametrize(
    "stacks",
    [("gate_up_proj", "down_proj"), ("gate_up_proj",), ("down_proj",)],
    ids = ["both", "gate_up", "down"],
)
@pytest.mark.parametrize("is_transposed", [True, False], ids = ["tf5", "peft_swapped"])
def test_gpt_oss_expert_lora_is_written_as_stacked_ggml_pairs(tmp_path, ffn, stacks, is_transposed):
    model, adapter = _gpt_oss_peft(tmp_path, ffn, stacks, is_transposed)
    wrappers = [module for _, module in _wrappers(model)]
    # PEFT < 0.19 never swaps, which lays B @ A out like the is_transposed case.
    peft_swaps = hasattr(wrappers[0], "_did_swap_in_out_features")
    swapped = {bool(getattr(module, "_did_swap_in_out_features", False)) for module in wrappers}
    assert swapped == {peft_swaps and not is_transposed}
    tensors, config = _rewrite(model, adapter, tmp_path)
    alpha = float(config["lora_alpha"])
    pairs, rest = defaultdict(dict), {}
    for key, value in tensors.items():
        m = _GPT_OSS_KEY.match(key)
        if m is None:
            rest[key] = value
            continue
        pairs[(int(m.group(1)), m.group(2))][m.group(3)] = value.double()
    leaves = {"gate_up_proj": ("w1", "w3"), "down_proj": ("w2",)}
    # Only the adapted stacks: the gpt-oss converter stacks nothing per expert, so no zero pairs are needed.
    assert sorted(pairs) == sorted(
        (layer, leaf) for layer in range(LAYERS) for stack in stacks for leaf in leaves[stack]
    )
    shape = {"w1": (ffn, H), "w3": (ffn, H), "w2": (H, ffn)}
    for (layer, leaf), pair in pairs.items():
        out_features, in_features = shape[leaf]
        assert tuple(pair["lora_A"].shape) == (E, R, in_features), (layer, leaf)
        assert tuple(pair["lora_B"].shape) == (E, out_features, R), (layer, leaf)
    deltas = _peft_deltas(model)
    assert len(deltas) == LAYERS * len(stacks)
    for (layer, parameter), want in deltas.items():
        # PEFT's delta is laid out like the parameter, (E, in, out); llama.cpp's b @ a is (E, out, in).
        def ggml(leaf):
            pair = pairs[(layer, leaf)]
            return _llama_cpp_delta(pair["lora_A"], pair["lora_B"], alpha).transpose(1, 2)

        if parameter == "gate_up_proj":
            got = torch.empty_like(want)
            got[..., 0::2], got[..., 1::2] = ggml("w1"), ggml("w3")
        else:
            got = ggml("w2")
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6, msg = f"{layer} {parameter}")
    saved = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    kept = {k: v for k, v in saved.items() if ".experts." not in k}
    assert rest.keys() == kept.keys()
    assert all(torch.equal(rest[k], kept[k]) for k in kept)


@pytest.mark.parametrize("rslora", [False, True])
def test_gpt_oss_bnb_4bit_expert_linears_are_stacked(tmp_path, monkeypatch, rslora):
    from types import SimpleNamespace

    layer = "base_model.model.model.layers.0"
    model = SimpleNamespace(
        peft_config = {"default": None},
        config = SimpleNamespace(model_type = "gpt_oss", num_local_experts = 4),
        named_modules = lambda: (),
    )
    # Only experts 1 and 3 are trained, expert 3 at another rank.
    ranks = {1: 4, 3: 2}
    config = dict(r = 4, lora_alpha = 8, use_rslora = rslora)
    config["rank_pattern"] = {r"experts\.(gate_up|down)_projs\.3": 2}
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    weights = {}
    for e, r in ranks.items():
        for proj, width, rows in (("gate_up", 8, 12), ("down", 6, 8)):
            name = f"{layer}.mlp.experts.{proj}_projs.{e}"
            weights[name + ".lora_A.weight"] = torch.randn(r, width)
            weights[name + ".lora_B.weight"] = torch.randn(rows, r)
    save_file(weights, tmp_path / "adapter_model.safetensors")
    convert = _converter_input(monkeypatch)
    convert.__globals__.update(_loaded())
    out = convert(model, None, str(tmp_path), str(tmp_path / "scratch"))
    got = load_file(pathlib.Path(out) / "adapter_model.safetensors")
    assert len(got) == 6
    # The Linear's output alternates gate (w1) and up (w3).
    for leaf, proj, rows in (
        ("w1", "gate_up", slice(0, None, 2)),
        ("w3", "gate_up", slice(1, None, 2)),
        ("w2", "down", slice(None)),
    ):
        stack = f"{layer}.block_sparse_moe.experts.{leaf}"
        delta = _llama_cpp_delta(got[stack + ".lora_A.weight"], got[stack + ".lora_B.weight"], 8)
        assert delta.shape[0] == 4 and not delta[[0, 2]].any()
        for e, r in ranks.items():
            name = f"{layer}.mlp.experts.{proj}_projs.{e}"
            want = weights[name + ".lora_B.weight"][rows] @ weights[name + ".lora_A.weight"]
            torch.testing.assert_close(delta[e], want * (8 / (r**0.5 if rslora else r)))


def test_gpt_oss_expert_names_map_to_the_expert_tensors():
    gguf = pytest.importorskip("gguf")
    if not hasattr(gguf.MODEL_ARCH, "GPT_OSS"):
        pytest.skip(reason = "installed gguf predates MODEL_ARCH.GPT_OSS")
    tensor_map = gguf.TensorNameMap(gguf.MODEL_ARCH.GPT_OSS, LAYERS)
    namespace = {"os": os, "re": re, "shutil": shutil, "torch": torch}
    tree = ast.parse(_SAVE.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "_GGUF_LORA_STACKED_EXPERT_NAMES" for t in n.targets)
    ]
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    gate, up, down = namespace["_GGUF_LORA_STACKED_EXPERT_NAMES"]["gpt_oss"]
    for leaf, want in ((gate, "ffn_gate_exps"), (up, "ffn_up_exps"), (down, "ffn_down_exps")):
        # GptOssModel.modify_tensors rewrites (and transposes) any name holding these, which a LoRA pair cannot take.
        assert "gate_up_proj" not in leaf and "down_proj" not in leaf
        got = tensor_map.get_name(f"model.layers.1.{leaf}.weight", try_suffixes = (".weight",))
        assert got == f"blk.1.{want}.weight", (leaf, got)


def _expert_peft(base, tmp_path, parameters, target_modules):
    if not any(n.endswith(parameters[0]) for n, _ in base.named_parameters()):
        pytest.skip("this transformers keeps the experts as modules")
    model = get_peft_model(
        base,
        LoraConfig(
            r = R,
            lora_alpha = ALPHA,
            target_modules = target_modules,
            target_parameters = list(parameters),
        ),
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    return model, adapter


# `ffn = H` makes down_proj square: its orientation cannot come from the shapes.
@pytest.mark.parametrize("ffn", [H, I], ids = ["square", "non_square"])
@pytest.mark.parametrize("arch", ["granitemoe", "granitemoehybrid"])
def test_granite_expert_lora_is_written_under_the_original_stack_names(tmp_path, arch, ffn):
    import transformers

    torch.manual_seed(0)
    common = dict(
        vocab_size = 128,
        hidden_size = H,
        intermediate_size = ffn,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        num_local_experts = E,
        num_experts_per_tok = 2,
    )
    if arch == "granitemoe":
        base = transformers.GraniteMoeForCausalLM(transformers.GraniteMoeConfig(**common))
    else:
        base = transformers.GraniteMoeHybridForCausalLM(
            transformers.GraniteMoeHybridConfig(
                shared_intermediate_size = 32,
                layer_types = ["attention"] * LAYERS,
                position_embedding_type = "rope",
                **common,
            )
        )
    names = [f"block_sparse_moe.experts.{stack}" for stack in ("gate_up_proj", "down_proj")]
    model, adapter = _expert_peft(base, tmp_path, names, ["q_proj"])
    tensors, config = _rewrite(model, adapter, tmp_path)
    pairs, rest = defaultdict(dict), {}
    for key, value in tensors.items():
        m = re.search(
            r"\.layers\.(\d+)\.block_sparse_moe\.(input|output)_linear\.(lora_[AB])\.weight$", key
        )
        if m is None:
            rest[key] = value
        else:
            parameter = "gate_up_proj" if m.group(2) == "input" else "down_proj"
            pairs[(int(m.group(1)), parameter)][m.group(3)] = value.double()
    deltas = _peft_deltas(model)
    assert len(deltas) == 2 * LAYERS and deltas.keys() == pairs.keys()
    for at, want in deltas.items():
        got = _llama_cpp_delta(
            pairs[at]["lora_A"], pairs[at]["lora_B"], float(config["lora_alpha"])
        )
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6, msg = str(at))
    assert rest and all(".experts." not in key for key in rest)


@pytest.mark.parametrize("latent", [None, 32])
def test_nemotron_h_expert_lora_is_split_per_expert_without_a_gate(tmp_path, latent):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHConfig"):
        pytest.skip("this transformers has no Nemotron-H")
    torch.manual_seed(0)
    base = transformers.NemotronHForCausalLM(
        transformers.NemotronHConfig(
            vocab_size = 128,
            hidden_size = H,
            layers_block_type = ["attention", "moe"],
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 32,
            intermediate_size = 96,
            n_routed_experts = E,
            n_shared_experts = 1,
            num_experts_per_tok = 2,
            moe_intermediate_size = I,
            moe_shared_expert_intermediate_size = 32,
            moe_latent_size = latent,
        )
    )
    names = [f"mixer.experts.{stack}" for stack in ("up_proj", "down_proj")]
    model, adapter = _expert_peft(base, tmp_path, names, ["q_proj"])
    tensors, config = _rewrite(model, adapter, tmp_path)
    parts = {}
    for key, value in tensors.items():
        m = re.search(r"\.layers\.1\.mixer\.experts\.(\d+)\.(\w+)\.(lora_[AB])\.weight$", key)
        if m is not None:
            parts[(m.group(2), int(m.group(1)), m.group(3))] = value.double()
    assert len(parts) == 2 * E * 2
    deltas = _peft_deltas(model)
    assert sorted(deltas) == [(1, "down_proj"), (1, "up_proj")]
    for (_, leaf), want in deltas.items():
        a, b = (torch.stack([parts[(leaf, e, k)] for e in range(E)]) for k in ("lora_A", "lora_B"))
        got = _llama_cpp_delta(a, b, float(config["lora_alpha"]))
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6, msg = leaf)


def _gemma4_peft(tmp_path, stacks):
    pytest.importorskip("transformers.models.gemma4")
    from transformers import Gemma4ForCausalLM
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    torch.manual_seed(0)
    config = Gemma4TextConfig(
        vocab_size = 128,
        hidden_size = H,
        intermediate_size = 96,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        global_head_dim = 64,
        num_global_key_value_heads = 1,
        attention_k_eq_v = True,
        layer_types = ["sliding_attention", "full_attention"],
        sliding_window = 64,
        enable_moe_block = True,
        num_experts = E,
        top_k_experts = 2,
        moe_intermediate_size = I,
        hidden_size_per_layer_input = 0,
        num_kv_shared_layers = 0,
    )
    base = Gemma4ForCausalLM(config)
    with torch.no_grad():
        for name, p in base.named_parameters():
            if name.endswith("router.per_expert_scale"):
                p.uniform_(0.5, 2.0)
    model = get_peft_model(
        base,
        LoraConfig(
            r = R,
            lora_alpha = ALPHA,
            target_modules = ["q_proj", "down_proj"],
            target_parameters = [f"experts.{stack}" for stack in stacks],
        ),
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    return model, adapter


_GEMMA4_KEY = re.compile(
    r"^base_model\.model\.model\.layers\.(\d+)\.experts\.(gate_up_proj|down_proj)\.(lora_A|lora_B)\.weight$"
)


@pytest.mark.parametrize(
    "stacks",
    [("gate_up_proj", "down_proj"), ("gate_up_proj",), ("down_proj",)],
    ids = ["both", "gate_up", "down"],
)
def test_gemma4_expert_lora_is_written_as_fused_ggml_stacks(tmp_path, stacks):
    model, adapter = _gemma4_peft(tmp_path, stacks)
    tensors, config = _rewrite(model, adapter, tmp_path)
    alpha = float(config["lora_alpha"])
    pairs, rest = defaultdict(dict), {}
    for key, value in tensors.items():
        m = _GEMMA4_KEY.match(key)
        if m is None:
            rest[key] = value
            continue
        pairs[(int(m.group(1)), m.group(2))][m.group(3)] = value.double()
    assert sorted(pairs) == sorted((layer, stack) for layer in range(LAYERS) for stack in stacks)
    assert not any("base_layer" in key or ".experts." in key for key in rest)
    shape = {"gate_up_proj": (2 * I, H), "down_proj": (H, I)}
    for (layer, stack), pair in pairs.items():
        out_features, in_features = shape[stack]
        assert tuple(pair["lora_A"].shape) == (E, R, in_features), (layer, stack)
        assert tuple(pair["lora_B"].shape) == (E, out_features, R), (layer, stack)
    deltas = _peft_deltas(model)
    assert len(deltas) == LAYERS * len(stacks)
    for (layer, parameter), want in deltas.items():
        got = _llama_cpp_delta(
            pairs[(layer, parameter)]["lora_A"], pairs[(layer, parameter)]["lora_B"], alpha
        )
        if parameter == "down_proj":
            scale = model.get_parameter(
                f"base_model.model.model.layers.{layer}.router.per_expert_scale"
            )
            want = want * scale.detach().double().reshape(-1, 1, 1)
            assert (scale - 1).abs().max() > 0.1
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6, msg = f"{layer} {parameter}")
    saved = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    kept = {k: v for k, v in saved.items() if ".experts." not in k}
    assert rest.keys() == kept.keys()
    assert all(torch.equal(rest[k], kept[k]) for k in kept)
    assert any(".mlp.down_proj." in k for k in rest)


def test_gemma4_expert_names_map_to_the_fused_expert_tensors():
    gguf = pytest.importorskip("gguf")
    if not hasattr(gguf.MODEL_ARCH, "GEMMA4"):
        pytest.skip(reason = "installed gguf predates MODEL_ARCH.GEMMA4")
    tensor_map = gguf.TensorNameMap(gguf.MODEL_ARCH.GEMMA4, LAYERS)
    for stack, want in (("gate_up_proj", "ffn_gate_up_exps"), ("down_proj", "ffn_down_exps")):
        got = tensor_map.get_name(
            f"model.layers.1.experts.{stack}.weight", try_suffixes = (".weight",)
        )
        if got is None and stack == "gate_up_proj":
            pytest.skip(reason = "installed gguf predates the fused gemma4 ffn_gate_up_exps tensor")
        assert got == f"blk.1.{want}.weight", (stack, got)


def test_dense_gemma4_is_left_to_the_converter(tmp_path):
    pytest.importorskip("transformers.models.gemma4")
    from transformers import Gemma4ForCausalLM
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    config = Gemma4TextConfig(
        vocab_size = 128,
        hidden_size = H,
        intermediate_size = 96,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        global_head_dim = 64,
        num_global_key_value_heads = 1,
        layer_types = ["sliding_attention", "full_attention"],
        sliding_window = 64,
        hidden_size_per_layer_input = 0,
        num_kv_shared_layers = 0,
    )
    assert config.moe_intermediate_size is None
    model = get_peft_model(
        Gemma4ForCausalLM(config),
        LoraConfig(r = R, target_modules = ["q_proj"], target_parameters = ["mlp.down_proj.weight"]),
    )
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    assert _helper()(model, str(adapter), str(tmp_path / "experts")) is None


def test_gemma4_expert_lora_reads_the_scale_of_an_offloaded_layer(tmp_path, monkeypatch):
    import contextlib
    import sys
    import types

    model, adapter = _gemma4_peft(tmp_path, ("gate_up_proj", "down_proj"))
    name = f"base_model.model.model.layers.{LAYERS - 1}.router.per_expert_scale"
    scale = model.get_parameter(name)
    real = scale.data.clone()
    scale.data = torch.empty(0, dtype = real.dtype)
    fetched = []

    @contextlib.contextmanager
    def swapped_weights_resident(module):
        held = [p for p in module.parameters() if p is scale]
        for p in held:
            p.data = real.clone()
            fetched.append(name)
        try:
            yield
        finally:
            for p in held:
                p.data = torch.empty(0, dtype = real.dtype)

    fake = types.ModuleType("unsloth_zoo.block_swap")
    fake.offload_active = lambda: True
    fake.swapped_weights_resident = swapped_weights_resident
    monkeypatch.setitem(sys.modules, "unsloth_zoo.block_swap", fake)
    tensors, config = _rewrite(model, adapter, tmp_path)
    assert fetched == [name]
    assert scale.numel() == 0
    key = f"base_model.model.model.layers.{LAYERS - 1}.experts.down_proj.lora_"
    A, B = tensors[key + "A.weight"].double(), tensors[key + "B.weight"].double()
    scale.data = real
    want = _peft_deltas(model)[(LAYERS - 1, "down_proj")] * real.double().reshape(-1, 1, 1)
    torch.testing.assert_close(
        _llama_cpp_delta(A, B, float(config["lora_alpha"])), want, rtol = 1e-5, atol = 1e-6
    )


def _converter_input(monkeypatch, residual_rows = ()):
    import contextlib
    import sys
    import types

    tree = ast.parse(_SAVE.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in ("_lora_gguf_converter_input", "_lora_gguf_adapter_name", "_lora_gguf_adapter_dir")
    ]
    utils = types.ModuleType("unsloth.models._utils")
    utils._residual_lora_rows = lambda model, adapters: residual_rows
    monkeypatch.setitem(sys.modules, "unsloth.models._utils", utils)
    namespace = {
        "__package__": "unsloth",
        "os": os,
        "RESIDUAL_INIT_LORA_WEIGHTS": (),
        "lora_saved_relative_to_original_base": lambda model: contextlib.nullcontext(False),
        "save_lora_to_custom_dir": None,
    }
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    return namespace["_lora_gguf_converter_input"]


def _cap_expert_lora_rank(monkeypatch):
    import sys
    import types

    utils_py = _SAVE.parent / "models" / "_utils.py"
    names = {
        "cap_expert_lora_rank",
        "_wrapper_chain",
        "_expert_rank_pattern_key",
        "_pattern_names",
        "_names_an_expert_stack",
        "_expert_stack_targets",
        "_expert_lora_lower_rank_opted_in",
        "EXPERT_LORA_RANK_ATTR",
    }
    tree = ast.parse(utils_py.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in names)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))
    ]
    loader_utils = types.ModuleType("unsloth.models.loader_utils")
    loader_utils.is_distributed = lambda: False
    monkeypatch.setitem(sys.modules, "unsloth.models.loader_utils", loader_utils)
    namespace = {"__package__": "unsloth.models", "os": os, "re": re, "torch": torch}
    exec(compile(ast.Module(nodes, []), str(utils_py), "exec"), namespace)
    return namespace["cap_expert_lora_rank"], namespace["EXPERT_LORA_RANK_ATTR"]


@pytest.mark.parametrize(
    "ranks", ["uniform", "rank_pattern_down_proj", "rank_pattern_gate_up_proj", "lower_rank_cap"]
)
def test_gguf_expert_export_uses_the_rank_each_stack_trained_at(tmp_path, monkeypatch, ranks):
    # rank_pattern may name an expert parameter, not the saved prefix; fold B with that rank.
    torch.manual_seed(0)
    base = _model("qwen3_moe")
    if not any(n.endswith("mlp.experts.gate_up_proj") for n, _ in base.named_parameters()):
        pytest.skip("qwen3_moe experts are per-expert Linears here (transformers < 5)")
    targets = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    rank_pattern, alpha_pattern = {}, {}
    if ranks.startswith("rank_pattern_"):
        rank_pattern = {f"mlp.experts.{ranks[len('rank_pattern_'):]}": R // 2}
    elif ranks == "lower_rank_cap":
        # UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK=1 with offload_layers = 'auto' caps the expert stacks' rank.
        monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "1")
        cap, attr = _cap_expert_lora_rank(monkeypatch)
        setattr(base, attr, R // 2)
        rank_pattern, alpha_pattern = cap(base, R, ALPHA, targets)
        assert rank_pattern
    model = get_peft_model(
        base,
        LoraConfig(
            r = R,
            lora_alpha = ALPHA,
            rank_pattern = rank_pattern,
            alpha_pattern = alpha_pattern,
            target_modules = ["q_proj"],
            target_parameters = targets,
        ),
    )
    from peft.tuners.lora.layer import ParamWrapper

    trained = {m.r["default"] for m in model.modules() if isinstance(m, ParamWrapper)}
    assert trained == (
        {R} if ranks == "uniform" else {R, R // 2} if ranks != "lower_rank_cap" else {R // 2}
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    (tmp_path / "scratch").mkdir()
    source = _converter_input(monkeypatch)(model, None, str(adapter), str(tmp_path / "scratch"))
    out = _helper()(model, source, str(tmp_path / "experts"))
    with open(os.path.join(out, "adapter_config.json"), encoding = "utf-8") as f:
        alpha = float(json.load(f)["lora_alpha"])
    stacked, _ = _converted(load_file(os.path.join(out, "adapter_model.safetensors")))
    deltas = _peft_deltas(model)
    assert len(deltas) == 2 * LAYERS
    for (layer, parameter), want in deltas.items():
        leaves = ("gate_proj", "up_proj") if parameter == "gate_up_proj" else ("down_proj",)
        got = torch.cat(
            [_llama_cpp_delta(*stacked[(layer, leaf)], alpha) for leaf in leaves], dim = 1
        )
        assert want.abs().max() > 1e-2
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6, msg = f"{layer} {parameter}")


def test_gguf_converted_residual_lora_keeps_the_saved_rank(tmp_path, monkeypatch):
    # Residual inits save rank 2r with alpha doubled, so the live rank r must not halve them.
    torch.manual_seed(0)
    model = get_peft_model(
        _model("qwen3_moe"), LoraConfig(r = R, lora_alpha = ALPHA, target_modules = ["q_proj"])
    )
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(0, 0.5)
    rows = [(m, "default", n) for n, m in model.named_modules() if n.endswith("self_attn.q_proj")]
    assert len(rows) == LAYERS
    adapter = tmp_path / "adapter"
    model.save_pretrained(adapter)
    weights = load_file(adapter / "adapter_model.safetensors")
    for key in [k for k in weights if ".lora_A." in k]:
        b = key.replace(".lora_A.", ".lora_B.")
        A0, B0 = torch.randn_like(weights[key]), torch.randn_like(weights[b])
        weights[key], weights[b] = torch.cat([weights[key], A0], 0), torch.cat([weights[b], -B0], 1)
    save_file(weights, adapter / "adapter_model.safetensors", metadata = {"format": "pt"})
    config = json.loads((adapter / "adapter_config.json").read_text(encoding = "utf-8"))
    config.update(r = 2 * R, lora_alpha = 2 * ALPHA)
    (adapter / "adapter_config.json").write_text(json.dumps(config), encoding = "utf-8")
    model._unsloth_residual_save = True
    (tmp_path / "scratch").mkdir()
    source = _converter_input(monkeypatch, rows)(
        model, None, str(adapter), str(tmp_path / "scratch")
    )
    out = load_file(os.path.join(source, "adapter_model.safetensors"))
    assert out.keys() == weights.keys()
    for key, value in weights.items():
        torch.testing.assert_close(out[key], value, rtol = 0, atol = 0, msg = key)


def _mapped_family(arch):
    transformers = pytest.importorskip("transformers")
    names, extra = {
        "olmoe": (("OlmoeConfig", "OlmoeForCausalLM"), dict(num_experts = E)),
        "mixtral": (("MixtralConfig", "MixtralForCausalLM"), dict(num_local_experts = E)),
        "qwen3_next": (
            ("Qwen3NextConfig", "Qwen3NextForCausalLM"),
            dict(
                num_experts = E,
                moe_intermediate_size = I,
                shared_expert_intermediate_size = 32,
                head_dim = 32,
                layer_types = ["linear_attention", "full_attention"],
            ),
        ),
        "deepseek_v3": (
            ("DeepseekV3Config", "DeepseekV3ForCausalLM"),
            dict(
                n_routed_experts = E,
                moe_intermediate_size = I,
                first_k_dense_replace = 1,
                n_group = 1,
                topk_group = 1,
                q_lora_rank = 16,
                kv_lora_rank = 16,
                qk_nope_head_dim = 24,
                qk_rope_head_dim = 8,
                v_head_dim = 16,
                num_key_value_heads = 2,
            ),
        ),
        "kimi_linear": (
            ("KimiLinearConfig", "KimiLinearForCausalLM"),
            dict(
                num_experts = E,
                moe_intermediate_size = I,
                first_k_dense_replace = 1,
                kv_lora_rank = 16,
                qk_nope_head_dim = 24,
                qk_rope_head_dim = 8,
                v_head_dim = 16,
                num_key_value_heads = 2,
                layer_types = ["linear_attention", "full_attention"],
            ),
        ),
    }[arch]
    if not all(hasattr(transformers, name) for name in names):
        pytest.skip(f"this transformers has no {arch}")
    settings = dict(
        vocab_size = 128,
        hidden_size = H,
        intermediate_size = I,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        num_experts_per_tok = 2,
        max_position_embeddings = 128,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
    )
    config = getattr(transformers, names[0])(**{**settings, **extra})
    return getattr(transformers, names[1])(config)


def _checkpoint(model, folder):
    model.save_pretrained(folder)
    tensors = load_file(os.path.join(folder, "model.safetensors"))
    if getattr(model.config, "first_k_dense_replace", 0):
        # save_pretrained renames Kimi-Linear's dense layer 0 too; the original checkpoint calls it `mlp`.
        return {
            k.replace("layers.0.block_sparse_moe.", "layers.0.mlp."): v for k, v in tensors.items()
        }
    return tensors


@pytest.mark.parametrize("arch", ["olmoe", "mixtral", "qwen3_next", "deepseek_v3", "kimi_linear"])
def test_expert_lora_is_written_under_the_names_of_the_original_checkpoint(arch, tmp_path):
    torch.manual_seed(0)
    base = _mapped_family(arch)
    if not any(n.endswith("experts.gate_up_proj") for n, _ in base.named_parameters()):
        pytest.skip(f"{arch} experts are per-expert Linears here (transformers < 5)")
    before = _checkpoint(base, tmp_path / "base")
    model, adapter = _expert_peft(
        base,
        tmp_path,
        ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ["o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    tensors, config = _rewrite(model, adapter, tmp_path)
    after = _checkpoint(model.merge_and_unload(), tmp_path / "merged")
    scale = config["lora_alpha"] / config["r"]
    changed = {k for k in after if not torch.equal(before[k], after[k])}
    prefix, suffix = "base_model.model.", ".lora_A.weight"
    written = {k[len(prefix) : -len(suffix)] + ".weight" for k in tensors if k.endswith(suffix)}
    assert written == changed
    assert sum(".experts." in k for k in written) >= 3 * E
    for key in written:
        stem = prefix + key[: -len(".weight")]
        delta = tensors[f"{stem}.lora_B.weight"] @ tensors[f"{stem}.lora_A.weight"] * scale
        torch.testing.assert_close(before[key] + delta, after[key], rtol = 1e-5, atol = 1e-5, msg = key)


@pytest.mark.parametrize("ffn", [I, H // 2, H], ids = ["plain", "square_gate_up", "square_down"])
def test_qwen3_vl_moe_transposed_stacks_keep_their_orientation(tmp_path, ffn):
    # Unsloth stores this family (E, in, out): a square stack looks the same either way round.
    pytest.importorskip("transformers.models.qwen3_vl_moe")
    base = _model("qwen3_moe")
    if not hasattr(base.model.layers[0].mlp.experts, "gate_up_proj"):
        pytest.skip("experts are per-expert Linears here (transformers < 5)")
    base.config.model_type = "qwen3_vl_moe"
    base.config.moe_intermediate_size = ffn
    for layer in base.model.layers:
        experts = layer.mlp.experts
        experts._unsloth_grouped_mm_format = True
        experts.gate_up_proj = torch.nn.Parameter(torch.randn(E, H, 2 * ffn))
        experts.down_proj = torch.nn.Parameter(torch.randn(E, ffn, H))
    model, adapter = _expert_peft(
        base, tmp_path, ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"], ["q_proj"]
    )
    tensors, config = _rewrite(model, adapter, tmp_path)
    stacked, _ = _converted(tensors)
    alpha = float(config["lora_alpha"])
    for (layer, parameter), want in _peft_deltas(model).items():
        leaves = ("gate_proj", "up_proj") if parameter == "gate_up_proj" else ("down_proj",)
        got = torch.cat([_llama_cpp_delta(*stacked[(layer, x)], alpha) for x in leaves], dim = 1)
        torch.testing.assert_close(got.transpose(1, 2), want, rtol = 1e-5, atol = 1e-6)


def test_only_a_plain_expert_stack_is_read_from_the_conversion_mapping(monkeypatch):
    mapping = pytest.importorskip("transformers.conversion_mapping")
    core = pytest.importorskip("transformers.core_model_loading")
    if mapping.__spec__ is None:
        pytest.skip(reason = "Unsloth stubs this module on transformers < 5")
    gate_up = dict(
        source_patterns = ["mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"],
        target_patterns = "mlp.experts.gate_up_proj",
    )
    down = core.WeightConverter(
        source_patterns = "mlp.experts.*.down_proj.weight",
        target_patterns = "mlp.experts.down_proj",
        operations = [core.MergeModulelist(dim = 0)],
    )
    merge = [core.MergeModulelist(dim = 0), core.Concatenate(dim = 1)]
    read = _loaded()["_gguf_lora_mapped_experts"]

    def leaves(*transforms):
        monkeypatch.setattr(mapping, "get_checkpoint_conversion_mapping", lambda name: transforms)
        return read("some_moe")

    plain = core.WeightConverter(operations = merge, **gate_up)
    assert leaves(plain, down) == (("gate_proj", "up_proj", "down_proj"), False)
    renamed = core.WeightRenaming(".block_sparse_moe.", ".mlp.")
    assert leaves(renamed, plain, down) == (("gate_proj", "up_proj", "down_proj"), True)
    transposed = core.WeightConverter(operations = [*merge, core.Transpose(0, 1)], **gate_up)
    assert leaves(transposed, down) == leaves(plain) == leaves() == (None, False)


def test_kv_b_proj_lora_is_split_like_the_base_weight_on_every_transformers(tmp_path):
    from types import SimpleNamespace

    heads, nope, v_dim, latent = 2, 24, 16, 20
    config = SimpleNamespace(num_attention_heads = heads, qk_nope_head_dim = nope, v_head_dim = v_dim)
    stem = "base_model.model.model.layers.0.self_attn."
    a, b = torch.randn(R, latent), torch.randn(heads * (nope + v_dim), R)
    save_file(
        {f"{stem}kv_b_proj.lora_A.weight": a, f"{stem}kv_b_proj.lora_B.weight": b},
        str(tmp_path / "adapter_model.safetensors"),
    )
    (tmp_path / "adapter_config.json").write_text("{}")
    out = _loaded()["_lora_gguf_split_kv_b_adapter"](str(tmp_path), config, str(tmp_path / "out"))
    got = load_file(os.path.join(out, "adapter_model.safetensors"))
    k_b, v_b = (
        got[f"{stem}{leaf}.lora_B.weight"] @ got[f"{stem}{leaf}.lora_A.weight"]
        for leaf in ("k_b_proj", "v_b_proj")
    )
    whole = (b @ a).view(heads, nope + v_dim, latent)
    torch.testing.assert_close(torch.cat([k_b.transpose(1, 2), v_b], dim = 1), whole)
    assert len(got) == 4


def _stacked_moe(family, ffn):
    """(model, expert block, names the converter maps for gate, up and down) with one dense layer where they exist."""
    import transformers

    common = dict(
        vocab_size = 128,
        hidden_size = H,
        num_hidden_layers = LAYERS,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        num_experts_per_tok = 2,
        pad_token_id = 0,
    )
    layers = ["dense", "sparse"]
    vision = dict(hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2)
    leaves = tuple(f"experts.{leaf}_proj" for leaf in ("gate", "up", "down"))
    if family == "llama4":
        from transformers import Llama4ForCausalLM, Llama4TextConfig
        config = Llama4TextConfig(
            intermediate_size = ffn,
            intermediate_size_mlp = 80,
            head_dim = 32,
            num_local_experts = E,
            interleave_moe_layer_step = 2,
            **common,
        )
        return Llama4ForCausalLM(config), "feed_forward", leaves
    if family == "granite_swa":
        if not hasattr(transformers, "GraniteMoeSWAConfig"):
            pytest.skip("this transformers has no Granite SWA MoE")
        config = transformers.GraniteMoeSWAConfig(
            intermediate_size = ffn,
            num_local_experts = E,
            layer_types = ["full_attention", "sliding_attention"],
            **common,
        )
        names = ("input_linear", "output_linear")
        return transformers.GraniteMoeSWAForCausalLM(config), "block_sparse_moe", names
    if family == "hy_v4":
        if not hasattr(transformers, "HYV4Config"):
            pytest.skip("this transformers has no Hy4")
        config = transformers.HYV4Config(
            intermediate_size = 80,
            moe_intermediate_size = ffn,
            head_dim = 32,
            n_routed_experts = E,
            q_lora_rank = 16,
            kv_lora_rank = 16,
            qk_nope_head_dim = 16,
            qk_rope_head_dim = 16,
            v_head_dim = 16,
            mlp_layer_types = layers,
            layer_types = ["full_attention"] * LAYERS,
            **common,
        )
        return transformers.HYV4ForCausalLM(config), "mlp", leaves
    if family == "step3p7":
        if not hasattr(transformers, "Step3p7Config"):
            pytest.skip("this transformers has no Step-3.7")
        text = dict(
            intermediate_size = 80,
            moe_intermediate_size = ffn,
            share_expert_dim = 32,
            head_dim = 32,
            n_routed_experts = E,
            layer_types = ["full_attention"] * LAYERS,
            mlp_layer_types = layers,
            **common,
        )
        config = transformers.Step3p7Config(
            text_config = text, vision_config = {**vision, "mlp_ratio": 1.0}
        )
        return transformers.Step3p7ForConditionalGeneration(config), "mlp", leaves
    assert family == "muse_spark"
    if not hasattr(transformers, "MuseSparkConfig"):
        pytest.skip("this transformers has no Muse Spark")
    text = dict(
        intermediate_size = 80,
        moe_intermediate_size = ffn,
        # The experts work on 40 features here, not on hidden_size.
        moe_hidden_size = 40 if ffn == I else H,
        head_dim = 32,
        num_local_experts = E,
        layer_types = ["sliding_attention", "full_attention"],
        layer_rope_theta = [10000.0, 0],
        mlp_layer_types = ["sparse"] * LAYERS,
        **common,
    )
    config = transformers.MuseSparkConfig(
        text_config = text,
        audio_config = dict(out_hidden_size = H, hidden_sizes = [16] * 4, depths = [1] * 4),
        vision_config = {**vision, "layer_types": ["full_attention"]},
    )
    return transformers.MuseSparkForConditionalGeneration(config), "mlp", leaves


# A square stack fits both ways round, so only the values show a wrong orientation.
@pytest.mark.parametrize("ffn", [I, H // 2, H], ids = ["plain", "square_gate_up", "square_down"])
@pytest.mark.parametrize("family", ["llama4", "granite_swa", "hy_v4", "step3p7", "muse_spark"])
def test_stacked_experts_are_written_under_names_the_converter_maps(tmp_path, family, ffn):
    torch.manual_seed(0)
    base, block, names = _stacked_moe(family, ffn)
    parameters = [f"{block}.experts.{stack}" for stack in ("gate_up_proj", "down_proj")]
    model, adapter = _expert_peft(base, tmp_path, parameters, ["q_proj", "o_proj"])
    tensors, config = _rewrite(model, adapter, tmp_path)
    assert not [key for key in tensors if "base_layer" in key]
    stem = next(key for key in tensors if ".layers." in key).split(".layers.")[0]
    deltas = _peft_deltas(model)
    assert {parameter for _, parameter in deltas} == {"gate_up_proj", "down_proj"}
    for (layer, parameter), want in deltas.items():
        parts = []
        for name in names[:-1] if parameter == "gate_up_proj" else names[-1:]:
            a, b = (
                tensors[f"{stem}.layers.{layer}.{block}.{name}.lora_{x}.weight"].double()
                for x in "AB"
            )
            parts.append(_llama_cpp_delta(a, b, float(config["lora_alpha"])))
        got = torch.cat(parts, dim = 1)
        if family == "llama4":
            got = got.transpose(1, 2)
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize(
    "ffn, experts",
    [(I, True), (H // 2, True), (H, True), (I, False)],
    ids = ["plain", "square_gate_up", "square_down", "mlps_only"],
)
def test_minimax_m3_experts_and_fused_mlps_get_the_checkpoint_names(tmp_path, ffn, experts):
    import transformers

    if not hasattr(transformers, "MiniMaxM3VLConfig"):
        pytest.skip("this transformers has no MiniMax-M3")
    torch.manual_seed(0)
    config = transformers.MiniMaxM3VLConfig(
        text_config = dict(
            vocab_size = 128,
            hidden_size = H,
            intermediate_size = ffn,
            dense_intermediate_size = 80,
            shared_intermediate_size = 32,
            num_hidden_layers = LAYERS,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 32,
            rotary_dim = 16,
            num_local_experts = E,
            num_experts_per_tok = 2,
            mlp_layer_types = ["dense", "sparse"],
            layer_types = ["full_attention"] * LAYERS,
        ),
        vision_config = dict(
            hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2
        ),
        projector_hidden_size = H,
    )
    base = transformers.MiniMaxM3SparseForConditionalGeneration(config)
    stacks = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    targets = ["mlp.gate_up_proj", "shared_experts.gate_up_proj"]
    if experts:
        model, adapter = _expert_peft(base, tmp_path, stacks, targets)
    else:
        model = get_peft_model(base, LoraConfig(r = R, lora_alpha = ALPHA, target_modules = targets))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.normal_(0, 0.5)
        adapter = tmp_path / "adapter"
        model.save_pretrained(adapter)
    tensors, adapter_config = _rewrite(model, adapter, tmp_path)
    assert not [key for key in tensors if "gate_up_proj" in key]
    stem = next(key for key in tensors if ".layers." in key).split(".layers.")[0]

    def delta(name):
        a, b = (tensors[f"{name}.lora_{x}.weight"].double() for x in "AB")
        return _llama_cpp_delta(a, b, float(adapter_config["lora_alpha"]))

    for (layer, parameter), want in _peft_deltas(model).items():
        experts = f"{stem}.layers.{layer}.block_sparse_moe.experts"
        leaves = ("w1", "w3") if parameter == "gate_up_proj" else ("w2",)
        got = torch.cat(
            [torch.stack([delta(f"{experts}.{e}.{leaf}") for e in range(E)]) for leaf in leaves],
            dim = 1,
        )
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)
    # One dense and one shared MLP.
    linears = {
        name: module.get_delta_weight("default").detach().double()
        for name, module in model.named_modules()
        if name.endswith("gate_up_proj") and hasattr(module, "get_delta_weight")
    }
    assert len(linears) == 2
    for name, want in linears.items():
        if experts:
            name = name.replace(".mlp.shared", ".block_sparse_moe.shared")
        got = torch.cat([delta(name.replace("gate_up", leaf)) for leaf in ("gate", "up")])
        torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)


def test_a_saved_phi_moe_gets_the_class_name_llama_cpp_knows(tmp_path):
    import tempfile
    from contextlib import contextmanager

    names = {
        "_converter_text_only_config",
        "_converter_base_config",
        "_gguf_converter_text_only_config",
    }
    tree = ast.parse(_SAVE.read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {"os": os, "json": json, "contextmanager": contextmanager}
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    path = tmp_path / "config.json"
    saved = {"architectures": ["PhimoeForCausalLM"], "model_type": "phimoe", "hidden_size": H}
    path.write_text(json.dumps(saved))
    wanted = {**saved, "architectures": ["PhiMoEForCausalLM"]}
    # The LoRA export reads a copy, the merged export swaps the file for its run.
    with tempfile.TemporaryDirectory() as scratch:
        base, _ = namespace["_converter_base_config"](str(tmp_path), scratch)
        assert base == scratch
        assert json.loads(pathlib.Path(base, "config.json").read_text()) == wanted
    with namespace["_gguf_converter_text_only_config"](tmp_path):
        assert json.loads(path.read_text()) == wanted
    assert json.loads(path.read_text()) == saved


def test_hy4_base_config_reaches_the_converter_without_an_indexer(tmp_path):
    import tempfile

    from transformers import AutoConfig

    names = {"_converter_text_only_config", "_converter_base_config"}
    tree = ast.parse(_SAVE.read_text(encoding = "utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {"os": os}
    exec(compile(ast.Module(nodes, []), str(_SAVE), "exec"), namespace)
    saved = {
        "architectures": ["HYV4ForCausalLM"],
        "model_type": "hy_v4",
        "num_hidden_layers": LAYERS,
        "indexer_types": ["full", "shared"],
        "layer_types": ["deepseek_sparse_attention"] * LAYERS,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(saved))
    with tempfile.TemporaryDirectory() as scratch:
        base, _ = namespace["_converter_base_config"](str(tmp_path), scratch)
        # As the converter loads it: AutoConfig, else the plain file.
        try:
            config = AutoConfig.from_pretrained(base).to_dict()
        except Exception:
            config = json.loads(pathlib.Path(base, "config.json").read_text())
    assert config["architectures"] == ["HYV4ForCausalLM"]
    assert config["num_hidden_layers"] == LAYERS
    assert not config.get("indexer_types") and not config.get("layer_types")
    assert json.loads(path.read_text()) == saved
