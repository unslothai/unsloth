# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import json
import os
import re

import pytest
import torch

import unsloth  # noqa: F401

transformers = pytest.importorskip("transformers")
pytest.importorskip("compressed_tensors")
pe = pytest.importorskip("unsloth_zoo.packed_experts")
if not hasattr(pe, "Nvfp4ExpertParam"):
    pytest.skip("needs unsloth_zoo with packed expert stacks", allow_module_level = True)
if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("fused expert stacks are transformers 5", allow_module_level = True)
try:
    from transformers.integrations.finegrained_fp8 import FP8Embedding  # noqa: F401
except Exception:
    pytest.skip("transformers without FP8Embedding", allow_module_level = True)

from safetensors.torch import save_file

from unsloth.models import modelopt_nvfp4 as mo
from unsloth.models.loader_utils import check_and_disable_bitsandbytes_loading

E, H, I, L, V = 4, 64, 32, 2, 96
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
LUT = torch.cat([E2M1, -E2M1])


def _codes(x):
    a = x.abs().clamp(max = 6.0)
    mids = (E2M1[1:] + E2M1[:-1]) / 2
    idx = torch.bucketize(a, mids)
    tie = (idx < 7) & (a == mids[idx.clamp(max = 6)]) & (idx % 2 == 1)
    idx = idx + tie.to(idx.dtype)
    return (idx | ((x < 0).to(idx.dtype) << 3)).to(torch.uint8)


def _nvfp4(w):
    """ModelOpt NVFP4: value = e2m1 * weight_scale * weight_scale_2."""
    o, i = w.shape
    ws2 = (w.float().abs().amax() / (6 * 448)).float()
    wb = w.float().view(o, i // 16, 16)
    bs = (wb.abs().amax(-1) / 6.0 / ws2).clamp(max = 448.0).to(torch.float8_e4m3fn)
    eff = bs.float() * ws2
    eff = torch.where(eff == 0, torch.ones_like(eff), eff)
    c = _codes((wb / eff.unsqueeze(-1)).view(o, i))
    packed = (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()
    lo, hi = packed & 0xF, packed >> 4
    v = LUT[torch.stack([lo, hi], -1).flatten(-2).long()]
    deq = (v.view(o, i // 16, 16) * (bs.float() * ws2).unsqueeze(-1)).view(o, i)
    return {
        "weight": packed,
        "weight_scale": bs,
        "weight_scale_2": ws2.reshape(()),
        "input_scale": torch.tensor(0.01),
    }, deq


def _fp8_table(w):
    scale = (w.float().abs().amax() / 448.0).reshape(1)
    q = (w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale, q.float() * scale


def _config():
    return transformers.Qwen3MoeConfig(
        vocab_size = V,
        hidden_size = H,
        intermediate_size = 128,
        moe_intermediate_size = I,
        num_experts = E,
        num_experts_per_tok = 2,
        num_hidden_layers = L,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        tie_word_embeddings = False,
    )


def _quant_config(fp8_targets):
    experts = [f"model.layers.{l}.mlp.experts" for l in range(L)]
    layers = {n: {"quant_algo": "NVFP4", "group_size": 16} for n in experts}
    layers.update({n: {"quant_algo": "FP8"} for n in fp8_targets})
    return {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "targets": experts,
            },
            "group_1": {
                "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "targets": list(fp8_targets),
            },
        },
        "quantized_layers": layers,
        # Attention Linears are deliberately unlisted: only the quantized_layers allow-list keeps them 16 bit.
        "ignore": ["lm_head", "model.embed_tokens", "model.layers.*.mlp.gate"],
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quant_method": "modelopt",
    }


def _write(path, fp8_targets = ("model.embed_tokens",)):
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(_config()).to(torch.bfloat16)
    state, ref = {}, {}
    for key, value in model.state_dict().items():
        if ".mlp.experts." in key:
            continue
        state[key] = value.contiguous()
    for l in range(L):
        ex = model.model.layers[l].mlp.experts
        for e in range(E):
            for name, w in (
                ("gate_proj", ex.gate_up_proj.data[e, :I]),
                ("up_proj", ex.gate_up_proj.data[e, I:]),
                ("down_proj", ex.down_proj.data[e]),
            ):
                key = f"model.layers.{l}.mlp.experts.{e}.{name}"
                tensors, ref[key] = _nvfp4(w * 20)
                for suffix, t in tensors.items():
                    state[f"{key}.{suffix}"] = t
    for name in fp8_targets:
        w = state.pop(f"{name}.weight")
        q, scale, ref[name] = _fp8_table(w * 50)
        state[f"{name}.weight"], state[f"{name}.weight_scale"] = q, scale
    os.makedirs(path, exist_ok = True)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    cfg = model.config.to_dict()
    cfg["quantization_config"] = _quant_config(fp8_targets)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f)
    return ref, {k: v.clone() for k, v in model.state_dict().items() if "self_attn" in k}


@pytest.fixture(scope = "module")
def ckpt(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("modelopt_mixed"))
    return (path,) + _write(path)


def _load(path):
    config = transformers.AutoConfig.from_pretrained(path)
    four, eight, method = check_and_disable_bitsandbytes_loading(
        config, load_in_4bit = True, model_name = path
    )
    assert (four, eight, method) == (False, False, "compressed-tensors")
    return transformers.AutoModelForCausalLM.from_pretrained(
        path, config = config, dtype = torch.bfloat16, output_loading_info = True
    )


def test_mixed_precision_config_is_recognised(ckpt):
    config = transformers.AutoConfig.from_pretrained(ckpt[0])
    assert mo.is_modelopt_nvfp4_config(config.quantization_config)
    plan = mo.modelopt_nvfp4_plan(config)
    assert plan is not None and plan["format"] == "nvfp4-pack-quantized"
    assert mo.modelopt_fp8_embedding_names(config) == ["model.embed_tokens"]
    import re

    allow = [e for e in plan["ignore"] if e.startswith("re:^(?!")][0][3:]
    assert re.match(allow, "model.layers.0.self_attn.q_proj")
    assert re.match(allow, "model.layers.10.mlp.experts.0.up_proj")
    assert not re.match(allow, "model.layers.1.mlp.experts")
    assert not re.match(allow, "model.layers.1.mlp.experts.3.down_proj")


def test_glob_entries_in_quantized_layers():
    quant = _quant_config(["model.embed_tokens"])
    quant["quantized_layers"] = {
        "model.layers.*.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
        "model.embed_tokens": {"quant_algo": "FP8"},
    }
    import re

    plan = mo.modelopt_nvfp4_plan(type("C", (), {"quantization_config": quant})())
    allow = [e for e in plan["ignore"] if e.startswith("re:^(?!")][0][3:]
    assert not re.match(allow, "model.layers.7.mlp.experts.0.gate_proj")
    assert re.match(allow, "model.layers.7.self_attn.q_proj")


def test_a_list_of_every_expert_becomes_a_few_names():
    head = "model.layers.3.mlp.experts"
    every = [f"{head}.{e}.up_proj" for e in range(300)]
    names = ["model.layers.3.mlp.up_proj", *every]
    assert len(mo._few_names_for_all_experts(names)) == 6
    # An unlisted expert keeps its 16-bit weight, so the list stays as it is.
    assert mo._few_names_for_all_experts(every[:7] + every[8:]) == every[:7] + every[8:]
    ignored = re.compile(mo._only_these_linears(names, None)[3:])
    assert [e for e in range(3100) if not ignored.match(f"{head}.{e}.up_proj")] == list(range(300))
    assert ignored.match(f"{head}.0.down_proj")
    assert not ignored.match(names[0]) and ignored.match("model.layers.13.mlp.up_proj")


@pytest.mark.parametrize("count", (1, 9, 10, 11, 20, 64, 100, 128, 512, 1000))
def test_expert_globs_match_exactly_the_listed_experts(count):
    globs = [re.compile(mo._glob_regex(g)) for g in mo._globs_below(count)]
    assert [e for e in range(1200) if any(g.match(str(e)) for g in globs)] == list(range(count))


def test_unknown_mixed_algorithm_is_not_rewritten():
    quant = _quant_config(["model.embed_tokens"])
    quant["quantized_layers"]["model.layers.0.mlp.experts"] = {"quant_algo": "W4A8_AWQ"}
    assert not mo.is_modelopt_nvfp4_config(quant)
    fp8_only = dict(quant, quantized_layers = {"model.embed_tokens": {"quant_algo": "FP8"}})
    assert not mo.is_modelopt_nvfp4_config(fp8_only)


def test_prediction_layers_may_be_stored_in_any_format(tmp_path):
    """nvidia/Qwen3.8-Flash-Next-NVFP4: only the MTP layer, which transformers does not build, is block FP8."""
    _write(tmp_path)
    file = tmp_path / "config.json"
    raw = json.loads(file.read_text())
    quant = raw["quantization_config"]
    quant["quantized_layers"]["mtp.layers.0.mlp.experts"] = {
        "quant_algo": "FP8_PB_WO",
        "group_size": 128,
    }
    block = {"dynamic": False, "num_bits": 8, "type": "float", "group_size": 128}
    quant.setdefault("config_groups", {})["mtp"] = {
        "weights": block,
        "targets": ["mtp.layers.0.mlp.experts"],
    }
    file.write_text(json.dumps(raw))
    model, info = _load(str(tmp_path))
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    assert not any(name.startswith("_unsloth_modelopt") for name in model.config.to_dict())
    # The same format in a layer the model builds is still refused.
    quant["config_groups"]["mtp"]["targets"] = ["model.layers.0.mlp.experts"]
    file.write_text(json.dumps(raw))
    config = transformers.AutoConfig.from_pretrained(tmp_path)
    assert mo.modelopt_nvfp4_plan(config) is None


def _csf(scale):
    """NVIDIA's compressed scales: a base byte per row, 4 bits per scale, and a list of the scales that do not fit."""
    raw = scale.view(torch.uint8).long()
    rows, cols = raw.shape
    base = raw.amin(1, keepdim = True).clamp(max = 240)
    code = raw - base
    out = [(r * cols + c) + (int(raw[r, c]) << 24) for r, c in (code > 15).nonzero().tolist()]
    code = torch.where(code > 15, torch.zeros_like(code), code)
    code = (code[:, 0::2] + 16 * code[:, 1::2]).to(torch.uint8)
    slabs = zip(base.to(torch.uint8).reshape(-1, 16), code.reshape(-1, 16 * (cols // 2)))
    fixed = torch.stack([torch.cat(slab) for slab in slabs])
    return fixed, torch.tensor(out, dtype = torch.int64).to(torch.uint32)


@pytest.mark.parametrize("packed", ["1", "0"])
def test_compressed_scales_are_the_plain_ones(tmp_path, monkeypatch, packed):
    from safetensors.torch import load_file

    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS", packed)
    want_dir, got_dir = tmp_path / "plain", tmp_path / "csf"
    _write(want_dir)
    _write(got_dir)
    state = load_file(got_dir / "model.safetensors")
    exceptions = 0
    for key in [k for k in state if ".experts." in k and k.endswith(".weight_scale")]:
        # One row in four spans more than 4 bits.
        scale = state.pop(key).view(torch.uint8).clone()
        scale[::4, 0] = 3
        fixed, rest = _csf(scale)
        exceptions += len(rest)
        state[f"{key}.nvfp4_csf_fixed"], state[f"{key}.nvfp4_csf_exceptions"] = fixed, rest
        plain = load_file(want_dir / "model.safetensors")
        plain[key] = scale.view(torch.float8_e4m3fn)
        save_file(plain, want_dir / "model.safetensors", metadata = {"format": "pt"})
    assert exceptions
    save_file(state, got_dir / "model.safetensors", metadata = {"format": "pt"})
    (want, _), (got, info) = _load(str(want_dir)), _load(str(got_dir))
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    want, got = want.state_dict(), got.state_dict()
    assert want.keys() == got.keys()
    for name, value in want.items():
        assert torch.equal(value, got[name]), name


@pytest.mark.parametrize("listed", ["mtp", "mtp.experts.0.gate_proj"])
def test_a_model_that_builds_an_unread_prediction_layer_stops(listed):
    model = torch.nn.Module()
    model.config = transformers.LlamaConfig()
    model.mtp = torch.nn.Module()
    model.mtp.experts = torch.nn.Module()
    model.mtp.experts.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 4, 4))
    model.config._unsloth_modelopt_not_read = [listed]
    with pytest.raises(RuntimeError, match = "in a format that cannot be read"):
        mo._before_loading(model, [])


def test_mixed_precision_loads_packed_experts_and_scaled_fp8_table(ckpt):
    path, ref, dense = ckpt
    model, info = _load(path)
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    assert not info.get("mismatched_keys"), info["mismatched_keys"]
    for l in range(L):
        ex = model.model.layers[l].mlp.experts
        for stack, names in (
            ("gate_up_proj", ("gate_proj", "up_proj")),
            ("down_proj", ("down_proj",)),
        ):
            p = ex._parameters[stack]
            assert isinstance(p, pe.Nvfp4ExpertParam), (l, stack, type(p))
            got = p.dequantize(torch.float32)
            for e in range(E):
                want = torch.cat([ref[f"model.layers.{l}.mlp.experts.{e}.{n}"] for n in names])
                assert torch.equal(got[e], want), (l, stack, e)
        attn = model.model.layers[l].self_attn
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(attn, n)
            assert type(lin) is torch.nn.Linear and lin.weight.dtype == torch.bfloat16, (
                l,
                n,
                type(lin),
            )
            assert torch.equal(lin.weight, dense[f"model.layers.{l}.self_attn.{n}.weight"])
    emb = model.model.embed_tokens
    assert type(emb).__name__ == "FP8Embedding" and emb.weight.dtype == torch.float8_e4m3fn
    ids = torch.arange(V)
    got = emb(ids).float()
    want = ref["model.embed_tokens"]
    # bf16 rounds the fp32 scale and product (2 bf16 ulps), far below the e4m3 step.
    assert ((got - want).abs() <= want.abs() * 2**-7 + 1e-6).all()
    unscaled = emb.weight[ids].float()
    assert (unscaled - want).abs().max() > 1.0
    out = model(torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(out).all()


FP8_LINEARS = ("model.layers.0.self_attn.o_proj", "model.layers.1.self_attn.q_proj")


def test_fp8_linears_in_mixed_checkpoint_are_scaled(tmp_path):
    ref, dense = _write(str(tmp_path), fp8_targets = FP8_LINEARS)
    model, info = _load(str(tmp_path))
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    for key, want in dense.items():
        name = key[: -len(".weight")]
        layer = model.get_submodule(name)
        if name in FP8_LINEARS:
            assert type(layer) is torch.nn.Linear and set(layer._parameters) == {"weight", "bias"}
            want = ref[name].to(torch.bfloat16)
        assert torch.equal(layer.weight, want), name
    assert torch.isfinite(model(torch.tensor([[1, 2, 3, 4]])).logits).all()
    # The saved base holds plain 16-bit weights there: a reload must not scale them twice.
    saved = str(tmp_path / "saved")
    model.save_pretrained(saved)
    again = transformers.AutoModelForCausalLM.from_pretrained(saved, dtype = torch.bfloat16)
    for name in FP8_LINEARS:
        assert torch.equal(again.get_submodule(name).weight, model.get_submodule(name).weight), name


def test_fp8_linear_without_its_scale_stops(tmp_path, monkeypatch):
    _write(str(tmp_path), fp8_targets = FP8_LINEARS)
    index = mo._global_scale_index
    monkeypatch.setattr(
        mo,
        "_global_scale_index",
        lambda files, suffix = ".weight_scale_2": {} if suffix == ".weight_scale" else index(files),
    )
    with pytest.raises(RuntimeError, match = "not with one scale for the layer"):
        _load(str(tmp_path))


def test_weight_only_nvfp4_entries_count_as_nvfp4():
    quant = _quant_config(["model.embed_tokens"])
    for name, spec in quant["quantized_layers"].items():
        if spec["quant_algo"] == "NVFP4":
            spec["quant_algo"] = "W4A16_NVFP4"
    assert mo.is_modelopt_nvfp4_config(quant)


def test_merged_save_is_refused(ckpt):
    import unsloth_zoo.saving_utils as zoo_saving
    mo.refuse_modelopt_nvfp4_merged_save()
    with pytest.raises(RuntimeError, match = "ModelOpt NVFP4"):
        zoo_saving.determine_base_model_source(ckpt[0], None, "merged_16bit")


def _qwen4_checkpoint(path):
    if not hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
        pytest.skip("transformers without qwen4_moe")
    from safetensors.torch import load_file

    text = dict(
        vocab_size = 512,
        hidden_size = 64,
        moe_intermediate_size = 32,
        shared_expert_intermediate_size = 32,
        num_experts = 4,
        num_experts_per_tok = 2,
        num_hidden_layers = 4,
        layer_types = ["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval = 4,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        linear_num_key_heads = 2,
        linear_num_value_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        hc_count = 4,
        hc_lowrank = 8,
        indexer_head_dim = 16,
        indexer_n_heads = 2,
        ple_embed_dim = 64,
        ple_layer_ids = [2],
        ngram_size = 3,
        heads_per_ngram = 8,
        ngram_vocab_size_base = 200,
        split_ngram_parts = 4,
        make_ngram_vocab_size_divisible_by = 64,
        rope_parameters = {
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        eos_token_id = 1,
        bos_token_id = 1,
        tie_word_embeddings = False,
    )
    vision = dict(
        depth = 1,
        hidden_size = 32,
        intermediate_size = 64,
        num_heads = 2,
        out_hidden_size = 64,
        deepstack_visual_indexes = [],
        num_position_embeddings = 16,
    )
    config = transformers.Qwen4MoeConfig(
        text_config = text, vision_config = vision, tie_word_embeddings = False
    )
    torch.manual_seed(0)
    model = transformers.Qwen4MoeForConditionalGeneration(config).to(torch.bfloat16)
    model.save_pretrained(path)
    state = load_file(os.path.join(path, "model.safetensors"))
    os.remove(os.path.join(path, "model.safetensors"))
    ref, out = {}, {}
    nv_layers = {}
    import re

    for key, value in state.items():
        # save_pretrained writes the checkpoint layout: one tensor per expert and projection.
        m = re.match(r"(.+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", key)
        if m is None:
            out[key] = value.contiguous()
            continue
        nv_layers[m.group(1)] = {"quant_algo": "NVFP4", "group_size": 16}
        tensors, ref[key[: -len(".weight")]] = _nvfp4(value.float() * 20)
        for suffix, t in tensors.items():
            out[f"{key[: -len('.weight')]}.{suffix}"] = t
    assert nv_layers, "save_pretrained no longer writes per-expert projections"
    shards = sorted(
        (k for k in out if ".ngram_embedding.shard_" in k),
        key = lambda k: int(k.split("shard_")[1].split(".")[0]),
    )
    assert shards, "save_pretrained no longer writes the n-gram table as shards"
    table_name = shards[0].split(".shard_")[0]
    q, scale, ref[table_name] = _fp8_table(torch.cat([out[k].float() for k in shards]) * 50)
    row = 0
    for k in shards:
        n = out[k].shape[0]
        out[k] = q[row : row + n].contiguous()
        row += n
    out[f"{table_name}.weight_scale"] = scale
    save_file(out, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    cfg = json.load(open(os.path.join(path, "config.json")))
    layers = dict(nv_layers, **{table_name: {"quant_algo": "FP8"}})
    cfg["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "input_activations": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "targets": sorted(nv_layers),
            },
            "group_1": {
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
                "targets": [table_name],
            },
        },
        "quantized_layers": layers,
        "ignore": [
            "lm_head",
            "model.language_model.embed_tokens",
            "model.visual*",
            "mtp*",
            "model.language_model.layers.*.mlp.gate",
            "model.language_model.layers.*.mlp.shared_expert*",
        ],
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quant_method": "modelopt",
    }
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    return ref, table_name


@pytest.mark.parametrize("table_mode", ["gpu", "ram"])
def test_qwen4_moe_nvfp4_export_layout(tmp_path, monkeypatch, table_mode):
    # The RAM store decodes fp8 rows with weight_scale itself; the MIXED_PRECISION hook must skip it.
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", table_mode)
    ref, table_name = _qwen4_checkpoint(str(tmp_path))
    config = transformers.AutoConfig.from_pretrained(str(tmp_path))
    assert check_and_disable_bitsandbytes_loading(
        config, load_in_4bit = True, model_name = str(tmp_path)
    )[2] == ("compressed-tensors")
    model, info = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
        str(tmp_path), config = config, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    lm = model.model.language_model
    for l, layer in enumerate(lm.layers):
        p = layer.mlp.experts._parameters["gate_up_proj"]
        assert isinstance(p, pe.Nvfp4ExpertParam)
        want = torch.cat(
            [
                ref[f"model.language_model.layers.{l}.mlp.experts.0.{n}"]
                for n in ("gate_proj", "up_proj")
            ]
        )
        assert torch.equal(p.dequantize(torch.float32)[0], want)
    table = model.get_submodule(table_name)
    assert type(table).__name__ == (
        "FP8Embedding" if table_mode == "gpu" else "UnslothFrozenTableEmbedding"
    )
    ids = torch.arange(0, ref[table_name].shape[0], 3)
    got, want = table(ids).float(), ref[table_name][ids]
    assert ((got - want).abs() <= want.abs() * 2**-7 + 1e-6).all()
    assert torch.isfinite(model(input_ids = torch.tensor([[3, 4, 5, 6]])).logits).all()
    # Only a resident FP8 table is recorded for a saved base: the RAM store saves decoded rows.
    recorded = getattr(model.config, mo.FP8_TABLES_SAVED_ATTR, None)
    assert recorded == ([table_name] if table_mode == "gpu" else None)


def test_glob_end_anchor_of_python_3_14(monkeypatch):
    # Python 3.14's fnmatch.translate ends with \z instead of \Z.
    real = mo.fnmatch.translate
    monkeypatch.setattr(mo.fnmatch, "translate", lambda p: real(p)[: -len("\\Z")] + "\\z")
    import re

    allow = mo._only_these_linears(["model.layers.*.self_attn"], None)[3:]
    assert not re.match(allow, "model.layers.3.self_attn.q_proj")
    assert re.match(allow, "model.layers.3.mlp.gate")


def test_text_only_names_and_saved_record():
    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ngram_embedding = torch.nn.Embedding(8, 4)

    model = torch.nn.Module()
    model.config = transformers.PretrainedConfig()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([Tower()])
    name = "model.language_model.layers.0.ngram_embedding"
    assert mo._swap_in_fp8_tables(model, [name]) == 1
    assert type(model.model.layers[0].ngram_embedding).__name__ == "FP8Embedding"
    saved = getattr(model.config, mo.FP8_TABLES_SAVED_ATTR)
    assert saved == ["model.layers.0.ngram_embedding"]
    reloaded = transformers.PretrainedConfig.from_dict(model.config.to_dict())
    assert mo.arm_saved_fp8_tables(reloaded)
    assert reloaded.__dict__[mo._FP8_TABLES_ATTR] == saved


def test_saved_base_is_16bit_with_the_table_scaled(ckpt, tmp_path):
    path, ref, _ = ckpt
    model, _ = _load(path)
    model.save_pretrained(str(tmp_path))
    config = transformers.AutoConfig.from_pretrained(str(tmp_path))
    assert getattr(config, "quantization_config", None) is None
    assert getattr(config, mo.FP8_TABLES_SAVED_ATTR, None) is None
    again = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype = torch.bfloat16)
    emb = again.model.embed_tokens
    assert type(emb).__name__ == "Embedding"
    want = ref["model.embed_tokens"]
    assert ((emb.weight.float() - want).abs() <= want.abs() * 2**-7 + 1e-6).all()


@pytest.mark.parametrize("pass_config", [True, False])
def test_a_quantized_saved_base_reloads_the_fp8_table_scaled(
    ckpt, tmp_path, monkeypatch, pass_config
):
    """Folders from before the 16-bit save keep the FP8 table, and only their config names it."""
    from unsloth.models import quantized_base_export as export

    path, ref, _ = ckpt
    model, _ = _load(path)
    with monkeypatch.context() as before:
        before.setattr(export, "quantized_base_format", lambda model: None)
        model.save_pretrained(str(tmp_path))
    config = transformers.AutoConfig.from_pretrained(str(tmp_path))
    check_and_disable_bitsandbytes_loading(config, load_in_4bit = True, model_name = str(tmp_path))
    # FastLanguageModel reloads re-read config.json: only the serialized record names the FP8 table.
    kwargs = {"config": config} if pass_config else {}
    again = transformers.AutoModelForCausalLM.from_pretrained(
        str(tmp_path), dtype = torch.bfloat16, **kwargs
    )
    emb = again.model.embed_tokens
    assert type(emb).__name__ == "FP8Embedding"
    want = ref["model.embed_tokens"]
    got = emb(torch.arange(V)).float()
    assert ((got - want).abs() <= want.abs() * 2**-7 + 1e-6).all()


@pytest.mark.parametrize("table_mode", ["gpu", "ram"])
def test_nvfp4_embedding_table_is_refused(tmp_path, monkeypatch, table_mode):
    from unsloth_zoo.frozen_table_store import UnslothFrozenTableEmbedding

    if table_mode == "ram" and getattr(UnslothFrozenTableEmbedding, "reads_block_scales", False):
        pytest.skip("this unsloth_zoo decodes the rows of an NVFP4 table as it reads them")
    # Without a decode for its rows, an NVFP4 n-gram table is refused.
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", table_mode)
    _, table_name = _qwen4_checkpoint(str(tmp_path))
    cfg_path = os.path.join(str(tmp_path), "config.json")
    cfg = json.load(open(cfg_path))
    cfg["quantization_config"]["quantized_layers"][table_name] = {
        "quant_algo": "NVFP4",
        "group_size": 16,
    }
    json.dump(cfg, open(cfg_path, "w"))
    config = transformers.AutoConfig.from_pretrained(str(tmp_path))
    check_and_disable_bitsandbytes_loading(config, load_in_4bit = True, model_name = str(tmp_path))
    with pytest.raises(RuntimeError, match = "embedding table .* in NVFP4"):
        transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
            str(tmp_path), config = config, dtype = torch.bfloat16
        )


def test_text_only_config_keeps_the_saved_fp8_table_record():
    from unsloth.models._utils import _get_text_only_config

    if not hasattr(transformers, "Qwen4MoeConfig"):
        pytest.skip("transformers without qwen4_moe")
    parent = transformers.Qwen4MoeConfig()
    parent.quantization_config = {"quant_method": "compressed-tensors"}
    names = ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"]
    setattr(parent, mo.FP8_TABLES_SAVED_ATTR, names)
    text = _get_text_only_config(parent, "x")
    assert getattr(text, mo.FP8_TABLES_SAVED_ATTR) == names
    assert mo.arm_saved_fp8_tables(text)


def test_fp8_table_glob_entry(tmp_path):
    path = str(tmp_path)
    ref, _ = _write(path)
    cfg = json.load(open(os.path.join(path, "config.json")))
    layers = cfg["quantization_config"]["quantized_layers"]
    layers["model.embed_*"] = layers.pop("model.embed_tokens")
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    model, info = _load(path)
    assert not info["unexpected_keys"], info["unexpected_keys"]
    emb = model.model.embed_tokens
    assert type(emb).__name__ == "FP8Embedding"
    want = ref["model.embed_tokens"]
    assert ((emb(torch.arange(V)).float() - want).abs() <= want.abs() * 2**-7 + 1e-6).all()


def test_serialized_globs_use_the_portable_end_anchor(monkeypatch):
    # A config saved on Python 3.14 (fnmatch ends with \z) must reload where `re` has no \z.
    real = mo.fnmatch.translate
    monkeypatch.setattr(mo.fnmatch, "translate", lambda p: real(p)[: -len("\\Z")] + "\\z")
    entries = mo._ct_ignore(["model.layers.*.self_attn"], None)
    assert any(e.startswith("re:") for e in entries)
    assert all(not e.endswith("\\z") for e in entries)


def test_stale_fp8_record_is_dropped_when_no_table_stays_resident():
    class Frozen(torch.nn.Module):
        pass

    Frozen.__name__ = "UnslothFrozenTableEmbedding"
    model = torch.nn.Module()
    model.config = transformers.PretrainedConfig()
    setattr(model.config, mo.FP8_TABLES_SAVED_ATTR, ["model.embed_tokens"])
    model.model = torch.nn.Module()
    model.model.embed_tokens = Frozen()
    mo._swap_in_fp8_tables(model, ["model.embed_tokens"])
    assert not hasattr(model.config, mo.FP8_TABLES_SAVED_ATTR)


def test_text_only_keeps_the_record_when_the_text_config_has_its_own_quant_config():
    from unsloth.models._utils import _get_text_only_config

    if not hasattr(transformers, "Qwen4MoeConfig"):
        pytest.skip("transformers without qwen4_moe")
    parent = transformers.Qwen4MoeConfig()
    parent.quantization_config = {"quant_method": "compressed-tensors"}
    parent.get_text_config().quantization_config = {"quant_method": "compressed-tensors"}
    setattr(parent, mo.FP8_TABLES_SAVED_ATTR, ["model.language_model.embed_tokens"])
    text = _get_text_only_config(parent, "x")
    assert getattr(text, mo.FP8_TABLES_SAVED_ATTR) == ["model.language_model.embed_tokens"]
    assert not hasattr(parent.get_text_config(), mo.FP8_TABLES_SAVED_ATTR) or (
        parent.get_text_config() is not text
    )


def test_ignore_entries_cover_text_only_names():
    entries = mo._ct_ignore(["model.language_model.layers.*.mlp.gate"], None)
    import re

    pats = [e[3:] for e in entries if e.startswith("re:")]
    assert any(re.match(p, "model.layers.4.mlp.gate") for p in pats)


def test_mixed_precision_validation_edges():
    quant = _quant_config(["model.embed_tokens"])
    # hf_quant_config.json style: group_size may be null here; entries hold the real one.
    quant["quantization"] = {"quant_algo": "MIXED_PRECISION", "group_size": None}
    assert mo.modelopt_nvfp4_plan(type("C", (), {"quantization_config": quant})()) is not None
    # FP8Embedding applies one scalar scale, so block / group FP8 is refused.
    blocked = _quant_config(["model.embed_tokens"])
    blocked["quantized_layers"]["model.embed_tokens"] = {
        "quant_algo": "FP8",
        "block_size": [128, 128],
    }
    assert not mo.is_modelopt_nvfp4_config(blocked)
    grouped = _quant_config(["model.embed_tokens"])
    grouped["config_groups"]["group_1"]["weights"]["strategy"] = "channel"
    assert mo.modelopt_nvfp4_plan(type("C", (), {"quantization_config": grouped})()) is None
    odd = _quant_config(["model.embed_tokens"])
    odd["quantized_layers"]["model.layers.0.mlp.experts"]["group_size"] = "sixteen"
    assert not mo.is_modelopt_nvfp4_config(odd)
