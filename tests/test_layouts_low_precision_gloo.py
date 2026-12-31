# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import _PROBE, _needs_fused_experts, _run, _tokenizer, pytestmark  # noqa: E402, F401

_VOCAB = 151936  # Transformers gives a qwen3moe file without a token list this vocabulary


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    import torch
    import transformers

    out = tmp_path_factory.mktemp("low_precision")
    shape = dict(
        vocab_size = 128,
        hidden_size = 128,  # the int8 kernels need 128 columns
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 32,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(192)
    moe = transformers.Qwen3MoeConfig(
        **shape,
        intermediate_size = 128,
        moe_intermediate_size = 256,
        num_hidden_layers = 2,
        num_experts = 8,
        num_experts_per_tok = 4,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
    )
    transformers.Qwen3MoeForCausalLM(moe).save_pretrained(out / "moe")
    dense = transformers.Qwen3Config(**shape, intermediate_size = 128, num_hidden_layers = 4)
    transformers.Qwen3ForCausalLM(dense).save_pretrained(out / "dense")
    for name in ("moe", "dense"):
        _tokenizer(out / name, 128)
    (out / "probe.py").write_text(_PROBE)
    return out


def _write_gguf(moe, out):
    gguf = pytest.importorskip("gguf")
    import torch
    import transformers
    from safetensors.torch import load_file

    out.mkdir()
    config = transformers.AutoConfig.from_pretrained(moe)
    config.vocab_size = _VOCAB
    config.save_pretrained(out)
    _tokenizer(out, 128)
    weights = load_file(moe / "model.safetensors")
    writer = gguf.GGUFWriter(out / "model.gguf", "qwen3moe")
    writer.add_block_count(config.num_hidden_layers)
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_key_length(config.head_dim)
    writer.add_value_length(config.head_dim)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    writer.add_rope_freq_base(10000.0)
    writer.add_vocab_size(_VOCAB)
    writer.add_expert_count(config.num_experts)
    writer.add_expert_used_count(config.num_experts_per_tok)
    writer.add_uint32("qwen3moe.expert_feed_forward_length", config.moe_intermediate_size)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)

    def put(
        name,
        tensor,
        quantized = True,
    ):
        kind = gguf.GGMLQuantizationType.Q8_0 if quantized else gguf.GGMLQuantizationType.F32
        data = tensor.float().numpy()
        writer.add_tensor(
            name, gguf.quants.quantize(data, kind) if quantized else data, raw_dtype = kind
        )

    for name, key in (("token_embd", "model.embed_tokens"), ("output", "lm_head")):
        rows = weights[f"{key}.weight"]
        put(
            f"{name}.weight",
            torch.cat([rows, torch.zeros(_VOCAB - rows.shape[0], rows.shape[1])]),
        )
    put("output_norm.weight", weights["model.norm.weight"], False)
    for i in range(config.num_hidden_layers):
        layer = f"model.layers.{i}."
        for key, name in (
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
            ("self_attn.q_norm", "attn_q_norm"),
            ("self_attn.k_norm", "attn_k_norm"),
            ("mlp.gate", "ffn_gate_inp"),
        ):
            put(f"blk.{i}.{name}.weight", weights[f"{layer}{key}.weight"], False)
        for key, name in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "output")):
            put(f"blk.{i}.attn_{name}.weight", weights[f"{layer}self_attn.{key}_proj.weight"])
        for key in ("gate", "up", "down"):
            stack = [
                weights[f"{layer}mlp.experts.{e}.{key}_proj.weight"]
                for e in range(config.num_experts)
            ]
            put(f"blk.{i}.ffn_{key}_exps.weight", torch.stack(stack))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _far(out, a, b):
    from safetensors.torch import load_file

    x, y = (load_file(out / f"{n}_adapter" / "adapter_model.safetensors") for n in (a, b))
    assert x.keys() == y.keys() and x
    keys = [k for k in x if "lora_B" in k]
    return (
        sum(float((x[k].double() - y[k].double()).square().sum()) for k in keys)
        / sum(float(x[k].double().square().sum()) for k in keys)
    ) ** 0.5


@pytest.mark.parametrize(
    "mode, layout, world, family, accumulate",
    [
        ("fp8", "pp=2", 2, "dense", 1),
        ("int8", "ep=2", 2, "moe", 2),
        ("int8", "cp=2", 2, "moe", 1),
        ("fp8_lora", "cp=2", 2, "moe", 1),
        ("loaded-gguf", "ep=2,tp=2", 4, "moe_gguf", 2),
        ("fp8", "ep=2,pp=2", 4, "moe", 2),
        ("loaded-gguf", "ep=2,pp=2", 4, "moe_gguf", 2),
        ("fp8", "ep=2,cp=2", 4, "moe", 2),
    ],
    ids = [
        "load_in_fp8-pp2",
        "int8-ep2",
        "int8-cp2",
        "fp8_lora-cp2",
        "gguf-ep2_tp2",
        "load_in_fp8-ep2_pp2",
        "gguf-ep2_pp2",
        "load_in_fp8-ep2_cp2",
    ],
)
def test_matches_one_process_and_resumes(work, mode, layout, world, family, accumulate):
    if mode == "fp8":
        pytest.importorskip("torchao")
    if "gguf" in mode or layout == "cp=2":
        _needs_fused_experts()
    if "gguf" in mode:
        from unsloth.models import gguf_packed
        if gguf_packed.gguf_packed_supported() is not None:
            pytest.skip("packed GGUF loading needs a newer transformers")
        if not (work / family).exists():
            _write_gguf(work / "moe", work / family)
    kwargs = dict(mode = f"{mode}-noaux", family = family)
    one = _run(work, f"{family}-{mode}-one{accumulate}", 1, accumulate = accumulate, **kwargs)[0]
    ranks = _run(work, f"{family}-{mode}-{layout}", world, layout, **kwargs)
    saved = work / f"{family}-{mode}-{layout}" / "checkpoint-2"
    resumed = _run(work, f"{family}-{mode}-{layout}-again", world, layout, resume = saved, **kwargs)
    held = "packed" if "gguf" in mode else "low"
    assert one[held] > 0 and all(r[held] > 0 for r in ranks), "a run did not hold the format"
    if held == "low":
        assert all(r["low_calls"] > 0 for r in (one, *ranks)), "a run multiplied in 16 bit"
    for r in ranks:
        assert r["stages"] == (2 if "pp" in layout else 1)
        assert "ep" not in layout or r["experts"]
        assert r["loss"] == pytest.approx(one["loss"], abs = 5e-3)
        assert r["norm"][:1] == pytest.approx(one["norm"][:1], rel = 2e-2)
    name = f"{family}-{mode}-{layout}"
    cut = "cp" in layout  # shards of a sequence add up in another order
    for r, before in zip(resumed, ranks):
        norm = pytest.approx(before["norm"][-2:], rel = 1e-6) if cut else before["norm"][-2:]
        assert r["loss"][-2:] == before["loss"][-2:] and r["norm"][-2:] == norm
    # bf16 rounding alone put 12 random FP8 models 0.03 to 0.13 apart over ep=2,pp=2.
    loose = cut or (mode, layout) == ("fp8", "ep=2,pp=2")
    assert _far(work, f"{family}-{mode}-one{accumulate}", name) < (0.15 if loose else 0.1)
    assert _far(work, name, f"{name}-again") <= (1e-7 if cut else 0.0)
