# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import hashlib
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from local_names import stored_names
from real_accelerator import has_real_cuda

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp
from unsloth.models import gguf_requant as rq
from unsloth.models import gguf_stream_merge as sm
from unsloth.models import lora_rounding

# llama.cpp ggml_quantize_chunk sha256s (CPU build, no imatrix) for `_golden_input()`.
_GGML_GOLDEN = {
    2: "c24a105bd830eddb54eadb5613a07106588f6eef17b3c6b06f86b4bdc5d794da",
    3: "cd514e9b25f010fa5b9970b23f1571008f5a08c9b9010c285e388ea971b5a29b",
    8: "b7f6a5b378254898cd481831563a42da18b7f44ef5dee531021a8370a758b914",
    12: "83c37f4179be9bf072a2f8ea53d406c87b799be4c27dc3748e492165a7e4ac69",
    13: "4b80818c589f13268e28bcbc1f5f3c560830ae33f6c2d1cf2d9a6cf8f18d81de",
    14: "bd83ce6278a5a4f5866666353028f86e7106c92a214c6cceb7a9d123a5175312",
}


def _golden_input():
    rng = np.random.default_rng(1234)
    x = (rng.standard_normal((16, 1024)) ** 3 * 0.01).astype(np.float32)
    x[0, :256] = 0
    x[1, :256] = 1e-3
    x[2] = np.abs(x[2])
    return torch.from_numpy(x)


@pytest.mark.parametrize("ggml_type", sorted(_GGML_GOLDEN))
def test_requantizer_matches_ggml_reference_bytes(ggml_type):
    blocks = rq.quantize_rows(_golden_input(), ggml_type)
    assert hashlib.sha256(blocks.numpy().tobytes()).hexdigest() == _GGML_GOLDEN[ggml_type]


def _legacy_q4_edge_input():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((64, 256)) * 0.02).astype(np.float32)
    x[0] = 0.0
    x[1, ::2] = -0.0
    x[2] = 0.75
    x[3, :32] = -1e-6
    x[4, 3], x[4, 9] = 0.5, -0.5
    x[5, 3], x[5, 9] = -0.5, 0.5
    codes = rng.integers(-16, 16, (8, 256)).astype(np.float32) * 0.0625
    codes[:, ::32] = 0.5
    x[6:14] = codes
    x[14] = 60000.0 * np.sign(x[14])
    x[15, :64] = np.abs(x[15, :64]) * 1e-5
    x[16, :32] = rng.standard_normal(32).astype(np.float32) * 1e-39
    return torch.from_numpy(x)


# ggml's quantize_row_q4_0_ref / quantize_row_q4_1_ref sha256s for `_legacy_q4_edge_input()`.
_GGML_LEGACY_Q4_EDGES = {
    2: "8240b34df1514b5d3b56b24e838883b5db4eac5fe4d2a7088bb7100d1e9939ed",
    3: "7779710230bb0e8ef3cc0fb28fa6f6bb965d057a6b1a786b2d536cfc0c804ccc",
}


@pytest.mark.parametrize("ggml_type", sorted(_GGML_LEGACY_Q4_EDGES))
def test_legacy_q4_requantizer_matches_ggml_on_edge_blocks(ggml_type):
    blocks = rq.quantize_rows(_legacy_q4_edge_input(), ggml_type)
    assert hashlib.sha256(blocks.numpy().tobytes()).hexdigest() == _GGML_LEGACY_Q4_EDGES[ggml_type]


# ggml sha256s for blocks where a 1-ulp sqrt error moves bytes (three Q4_K, last Q5_K).
_GGML_SQRT_EDGES = {
    12: "1ea193e91a3ac466eade55e03bdf72d9a18a8c37ca06cd6c96e8dc35bad3adad",
    13: "81b4407ff0f3a6ab98caaccbf94f3857df74f7b532653cc59171953caff8daff",
}


def _sqrt_edge_input():
    q4 = (np.random.default_rng(3).standard_normal((18952, 256)) * 0.02).astype(np.float32)
    q5 = (np.random.default_rng(4).standard_normal((5593, 256)) * 0.02).astype(np.float32)
    return torch.from_numpy(np.concatenate([q4[[1121, 12390, 18951]], q5[[5592]]]))


@pytest.mark.parametrize("ggml_type", sorted(_GGML_SQRT_EDGES))
def test_k_quant_weights_use_a_correctly_rounded_sqrt(ggml_type):
    # torch's vectorized CPU sqrt is 1 ulp off on some inputs; C's sqrtf and CUDA's are not.
    blocks = rq.quantize_rows(_sqrt_edge_input(), ggml_type)
    assert hashlib.sha256(blocks.numpy().tobytes()).hexdigest() == _GGML_SQRT_EDGES[ggml_type]


def test_requantizer_sqrt_is_correctly_rounded():
    x = torch.from_numpy(np.random.default_rng(0).uniform(0, 1, 1 << 16).astype(np.float32))
    exact = torch.from_numpy(np.sqrt(x.numpy()))
    assert torch.equal(rq._sqrt(x), exact)


@pytest.mark.parametrize(
    "ggml_type,limit", ((2, 0.2), (3, 0.2), (8, 0.01), (14, 0.03), (13, 0.06), (12, 0.12))
)
def test_requantizer_round_trip_error(ggml_type, limit):
    x = _golden_input()
    blocks = rq.quantize_rows(x, ggml_type)
    back = ref.dequantize_gguf(blocks, ggml_type, tuple(x.shape), torch.float32)
    error = (back - x).pow(2).mean().sqrt() / x.pow(2).mean().sqrt()
    assert error < limit


def test_requantizer_chunks_rows_without_changing_bytes():
    x = _golden_input()
    whole = rq.quantize_rows(x, 12)
    chunked = rq.quantize_rows(x, 12, chunk_elements = 1024)
    assert torch.equal(whole, chunked)


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA device")
@pytest.mark.parametrize("ggml_type", (2, 3, 8, 12, 13, 14))
def test_requantizer_on_cuda_matches_the_cpu_bytes(ggml_type):
    # CUDA's tensor / scalar multiplies by a rounded reciprocal; the GPU merge must still write ggml's bytes.
    rng = np.random.default_rng(3)
    x = torch.from_numpy((rng.standard_normal((512, 256)) * 0.02).astype(np.float32))
    x = torch.cat(
        [x, _golden_input().reshape(-1, 256), _legacy_q4_edge_input(), _sqrt_edge_input()]
    )
    cpu = rq.quantize_rows(x, ggml_type)
    assert torch.equal(rq.quantize_rows(x.cuda(), ggml_type).cpu(), cpu)


_HIDDEN, _HEADS, _KV, _HEAD_DIM, _FFN, _LAYERS, _VOCAB = 256, 2, 1, 128, 512, 2, 512
_TYPES = {
    "attn_q": "Q4_K",
    "attn_k": "Q8_0",
    "attn_v": "Q6_K",
    "attn_output": "Q5_K",
    "ffn_gate": "Q4_K",
    "ffn_up": "Q4_K",
    "ffn_down": "Q6_K",
}
_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "down_proj",
]


def _blocks(type_name, rows, cols, seed):
    rng = np.random.default_rng(seed)
    weight = torch.from_numpy((rng.standard_normal((rows, cols)) * 0.02).astype(np.float32))
    if type_name in ("Q4_0", "Q4_1"):
        # gguf-py's encoder, so the source file does not depend on the requantizer under test.
        quants = pytest.importorskip("gguf.quants")
        t = getattr(quants.GGMLQuantizationType, type_name)
        return torch.from_numpy(np.ascontiguousarray(quants.quantize(weight.numpy(), t)))
    if type_name.startswith("IQ"):  # no encoder here; zero blocks decode to zeros
        block, size = ref.GGML_BLOCK[ref.GGML_TYPE_IDS[type_name]]
        return torch.zeros((rows, cols // block * size), dtype = torch.uint8)
    return rq.quantize_rows(weight, ref.GGML_TYPE_IDS[type_name])


def _write_gguf(
    path,
    file_type = 15,
    zero_q = False,
    add_bos = None,
    merges = None,
    keep = None,
    shard = None,
    types = None,
    experts = False,
    scales = (),
):
    gguf = pytest.importorskip("gguf")
    types = types or _TYPES
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_uint32("llama.context_length", 256)
    writer.add_uint32("llama.embedding_length", _HIDDEN)
    writer.add_uint32("llama.block_count", _LAYERS)
    writer.add_uint32("llama.feed_forward_length", _FFN)
    writer.add_uint32("llama.rope.dimension_count", _HEAD_DIM)
    writer.add_uint32("llama.attention.head_count", _HEADS)
    writer.add_uint32("llama.attention.head_count_kv", _KV)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32("llama.rope.freq_base", 10000.0)
    writer.add_file_type(file_type)
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])
    writer.add_string("tokenizer.chat_template", "{{ messages }}")
    if add_bos is not None:
        writer.add_bool("tokenizer.ggml.add_bos_token", add_bos)
    if merges is not None:
        writer.add_token_merges(merges)
    if shard is not None:
        writer.add_uint16("split.no", shard[0])
        writer.add_uint16("split.count", shard[1])
        writer.add_int32("split.tensors.count", shard[2])
    rng = np.random.default_rng(0)

    def add_tensor(name, *args, **kwargs):
        if keep is None or keep(name):
            writer.add_tensor(name, *args, **kwargs)

    def quantized(name, rows, cols, type_name, seed):
        t = getattr(gguf.GGMLQuantizationType, type_name)
        blocks = _blocks(type_name, rows, cols, seed)
        if zero_q and name.endswith("attn_q.weight"):
            blocks = rq.quantize_rows(torch.zeros(rows, cols), ref.GGML_TYPE_IDS[type_name])
        add_tensor(name, blocks.numpy(), raw_dtype = t)

    for name in scales:
        add_tensor(name, np.array([2.0], dtype = np.float32))
    if experts:
        quantized("blk.0.ffn_gate_exps.weight", _FFN, _HIDDEN, "Q4_K", 3)
    quantized("token_embd.weight", _VOCAB, _HIDDEN, "Q8_0", 1)
    quantized("output.weight", _VOCAB, _HIDDEN, "Q6_K", 2)
    add_tensor("output_norm.weight", (1 + 0.1 * rng.standard_normal(_HIDDEN)).astype(np.float32))
    shapes = {
        "attn_q": (_HEADS * _HEAD_DIM, _HIDDEN),
        "attn_k": (_KV * _HEAD_DIM, _HIDDEN),
        "attn_v": (_KV * _HEAD_DIM, _HIDDEN),
        "attn_output": (_HIDDEN, _HEADS * _HEAD_DIM),
        "ffn_gate": (_FFN, _HIDDEN),
        "ffn_up": (_FFN, _HIDDEN),
        "ffn_down": (_HIDDEN, _FFN),
    }
    for layer in range(_LAYERS):
        for leaf, (rows, cols) in shapes.items():
            quantized(f"blk.{layer}.{leaf}.weight", rows, cols, types[leaf], 10 * layer + len(leaf))
        for norm in ("attn_norm", "ffn_norm"):
            add_tensor(
                f"blk.{layer}.{norm}.weight",
                (1 + 0.1 * rng.standard_normal(_HIDDEN)).astype(np.float32),
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _first_shard(name):
    return not name.startswith("blk.1.")


def _packed_lora(
    tmp_path,
    file_type = 15,
    split = False,
    **source,
):
    if gp.gguf_packed_supported() is not None:
        pytest.skip(
            reason = f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}"
        )
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM

    name = "tiny.gguf"
    if split:
        total = 3 + _LAYERS * 9 + bool(source.get("experts")) + len(source.get("scales", ()))
        name = "tiny-00001-of-00002.gguf"
        _write_gguf(tmp_path / name, file_type, keep = _first_shard, shard = (0, 2, total), **source)
        _write_gguf(
            tmp_path / "tiny-00002-of-00002.gguf",
            file_type,
            keep = lambda n: not _first_shard(n),
            shard = (1, 2, total),
            **source,
        )
    else:
        _write_gguf(tmp_path / name, file_type, **source)
    with gp.gguf_packed_load():
        packed = AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = name,
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    torch.manual_seed(0)
    model = peft.get_peft_model(
        packed,
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = _TARGETS, init_lora_weights = False),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.05)
    return model


def _tensors(path):
    gguf = pytest.importorskip("gguf")
    reader = gguf.GGUFReader(str(path))
    return reader, {t.name: t for t in reader.tensors}


def _blocks_of(merged, base, delta, name):
    if not lora_rounding.keep_lora_enabled() or lora_rounding.nearest_keeps_gguf(
        gp._resident_packed(base), base.ggml_type, delta
    ):
        return rq.quantize_rows(merged, base.ggml_type)
    return lora_rounding.merge_gguf_rows(gp._resident_packed(base), base.ggml_type, delta, name)


@pytest.mark.parametrize("rounding", ["auto", "nearest"])
def test_stream_merge_copies_untouched_tensors_and_merges_the_rest(tmp_path, monkeypatch, rounding):
    from transformers import AutoModelForCausalLM

    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", rounding)
    model = _packed_lora(tmp_path)
    source = tmp_path / "tiny.gguf"
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    assert len(plan["targets"]) == len(_TARGETS) * _LAYERS
    out = tmp_path / "merged" / "merged.gguf"
    out.parent.mkdir()
    sm.write_stream_merged_gguf(plan, out, chat_template = "{{ new }}")

    reader, merged = _tensors(out)
    _, original = _tensors(source)
    assert list(merged) == list(original)
    adapted = {info["name"] for info, *_ in plan["targets"]}
    for name, tensor in original.items():
        assert merged[name].tensor_type == tensor.tensor_type, name
        same = np.array_equal(np.asarray(merged[name].data), np.asarray(tensor.data))
        assert same == (name not in adapted), name
    field = reader.fields["tokenizer.chat_template"]
    assert bytes(field.parts[field.data[0]]).decode() == "{{ new }}"
    field = reader.fields["general.file_type"]
    assert int(field.parts[field.data[0]][0]) == 15

    # transformers undoes llama.cpp's q / k row order on read back.
    dense = AutoModelForCausalLM.from_pretrained(
        out.parent, gguf_file = out.name, dtype = torch.float32, attn_implementation = "eager"
    )
    weights = dense.state_dict()
    names = {name: info["name"] for info, name, *_ in plan["targets"]}
    for name, layer in sm._lora_layers(model):
        base = layer.get_base_layer()
        expected = base.dequantize_weight(torch.float32) + sm._lora_delta(
            layer, list(layer.active_adapters), "cpu"
        )
        blocks = _blocks_of(
            expected, base, sm._lora_delta(layer, list(layer.active_adapters), "cpu"), names[name]
        )
        requantized = ref.dequantize_gguf(
            blocks, base.ggml_type, tuple(expected.shape), torch.float32
        )
        assert torch.equal(weights[f"{name}.weight"], requantized), name
        assert not torch.equal(
            weights[f"{name}.weight"], base.dequantize_weight(torch.float32)
        ), name
    up = model.get_base_model().model.layers[0].mlp.up_proj
    assert torch.equal(
        weights["model.layers.0.mlp.up_proj.weight"], up.dequantize_weight(torch.float32)
    )


@pytest.mark.parametrize("method,type_name", (("q4_0", "Q4_0"), ("q4_1", "Q4_1")))
def test_legacy_q4_targets_merge_directly(tmp_path, method, type_name):
    model = _packed_lora(
        tmp_path, file_type = sm._METHOD_FTYPE[method], types = dict.fromkeys(_TYPES, type_name)
    )
    plan, reason = sm.plan_stream_merge(model, None, method)
    assert plan is not None, reason
    assert len(plan["targets"]) == len(_TARGETS) * _LAYERS
    assert {info["type"] for info, *_ in plan["targets"]} == {ref.GGML_TYPE_IDS[type_name]}
    out = tmp_path / "merged.gguf"
    sm.write_stream_merged_gguf(plan, out)
    _, merged = _tensors(out)
    _, original = _tensors(tmp_path / "tiny.gguf")
    assert list(merged) == list(original)
    adapted = {info["name"]: layer for info, _, layer, _ in plan["targets"]}
    for name, tensor in original.items():
        assert merged[name].tensor_type == tensor.tensor_type, name
        data = np.asarray(merged[name].data)
        if name not in adapted:
            assert np.array_equal(data, np.asarray(tensor.data)), name
            continue
        layer = adapted[name]
        base = layer.get_base_layer()
        expected = base.dequantize_weight(torch.float32) + sm._lora_delta(
            layer, list(layer.active_adapters), "cpu"
        )
        blocks = _blocks_of(
            expected, base, sm._lora_delta(layer, list(layer.active_adapters), "cpu"), name
        )
        packed = gp._resident_packed(base)
        source = torch.from_numpy(np.ascontiguousarray(tensor.data)).reshape(packed.shape)
        order = sm._row_order(packed, source, packed.shape[0], plan["config"], name)
        blocks = blocks if order is None else blocks[order]
        assert np.array_equal(data.reshape(blocks.shape), blocks.numpy()), name
        assert not np.array_equal(data, np.asarray(tensor.data)), name


@pytest.mark.parametrize("method", ["iq1_s", "iq2_xs", "iq3_xxs", "q2_0"])
def test_low_bit_sources_merge_without_an_imatrix(tmp_path, method):
    model = _packed_lora(tmp_path, file_type = sm._METHOD_FTYPE[method])
    plan, reason = sm.plan_stream_merge(model, None, method.upper())
    assert plan is not None, reason
    assert plan["method"] == method and len(plan["targets"]) == len(_TARGETS) * _LAYERS
    out = tmp_path / "merged.gguf"
    sm.write_stream_merged_gguf(plan, out)
    field = _tensors(out)[0].fields["general.file_type"]
    assert int(field.parts[field.data[0]][0]) == sm._METHOD_FTYPE[method]
    plan, reason = sm.plan_stream_merge(model, None, "q8_0")
    assert plan is None and f'quantization_method = "{method}"' in reason


@pytest.mark.parametrize("split", [False, True])
def test_adapted_tensors_stay_in_16_bit_when_they_are_a_small_part(tmp_path, monkeypatch, split):
    model = _packed_lora(tmp_path, split = split, experts = True)
    monkeypatch.setattr(sm, "_WIDE_TARGETS_SHARE", 1e9)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    out = tmp_path / "merged.gguf"
    sm.write_stream_merged_gguf(plan, out)
    _, merged = _tensors(out)
    assert out.stat().st_size - plan["added_bytes"] < 1.1 * sum(
        p.stat().st_size for p in tmp_path.glob("tiny*.gguf")
    )
    adapted = {info["name"]: layer for info, _, layer, _ in plan["targets"]}
    original = {}
    for path in sorted(tmp_path.glob("tiny*.gguf")):
        original.update(_tensors(path)[1])
    for name, tensor in merged.items():
        if name not in adapted:
            assert tensor.tensor_type == original[name].tensor_type
            assert np.array_equal(np.asarray(tensor.data), np.asarray(original[name].data)), name
            continue
        layer = adapted[name]
        want = layer.get_base_layer().dequantize_weight(torch.float32) + sm._lora_delta(
            layer, list(layer.active_adapters), "cpu"
        )
        got = torch.from_numpy(np.array(tensor.data))
        assert got.dtype == torch.float16
        if not name.endswith(sm._ROTARY_TENSORS):
            assert torch.equal(got, want.half()), name


def test_dense_models_keep_their_own_types(tmp_path, monkeypatch):
    model = _packed_lora(tmp_path)
    monkeypatch.setattr(sm, "_WIDE_TARGETS_SHARE", 1e9)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    assert plan["added_bytes"] is None
    assert all("out_type" not in info for info, *_ in plan["targets"])


def test_lora_on_an_iq_tensor_takes_the_16bit_route(tmp_path):
    types = dict(_TYPES, ffn_gate = "IQ4_XS")
    model = _packed_lora(tmp_path, file_type = 24, types = types)
    plan, reason = sm.plan_stream_merge(model, None, "iq1_s")
    assert plan is None and "cannot be requantized" in reason


def test_stream_merge_output_runs_the_merged_model(tmp_path):
    from transformers import AutoModelForCausalLM

    model = _packed_lora(tmp_path)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    out = tmp_path / "merged" / "merged.gguf"
    out.parent.mkdir()
    sm.write_stream_merged_gguf(plan, out)
    dense = AutoModelForCausalLM.from_pretrained(
        out.parent, gguf_file = out.name, dtype = torch.float32, attn_implementation = "eager"
    )
    ids = torch.randint(0, _VOCAB, (1, 12), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        merged = dense(input_ids = ids).logits
        lora = model(input_ids = ids).logits
        with model.disable_adapter():
            plain = model(input_ids = ids).logits
    assert (merged - lora).abs().max() < 0.25 * (lora - plain).abs().max()


def test_kill_switch_and_unsupported_requests_take_the_16bit_route(tmp_path, monkeypatch):
    model = _packed_lora(tmp_path)
    monkeypatch.setenv(sm.STREAM_MERGE_ENV, "0")
    assert sm.plan_stream_merge(model, None, "q4_k_m") == (None, f"{sm.STREAM_MERGE_ENV}=0")
    monkeypatch.delenv(sm.STREAM_MERGE_ENV)
    for method in ("q8_0", "fast_quantized", ["q4_k_m", "q8_0"], "f16"):
        plan, reason = sm.plan_stream_merge(model, None, method)
        assert plan is None and reason, method
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m", imatrix_file = "x.imatrix")
    assert plan is None and "imatrix" in reason
    assert sm.plan_stream_merge(model, None, ["Q4_K_M", "quantized"])[0] is not None


def test_trained_base_biases_take_the_16bit_route(tmp_path):
    model = _packed_lora(tmp_path)
    model.requires_grad_(False)
    for config in model.peft_config.values():
        config.bias = "all"
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "bias" in reason


def test_moved_source_or_changed_blocks_fall_back(tmp_path):
    model = _packed_lora(tmp_path)
    plan, _ = sm.plan_stream_merge(model, None, "q4_k_m")
    info, name, layer, adapters = plan["targets"][0]
    packed = layer.get_base_layer().weight_packed
    with torch.no_grad():
        packed[0, 0] ^= 0xFF
    with pytest.raises(sm.StreamMergeFallback):
        sm.write_stream_merged_gguf(plan, tmp_path / "bad.gguf")
    with torch.no_grad():
        packed[0, 0] ^= 0xFF
    # The copied, unchecked tensors of a rewritten file could differ from what was loaded.
    stat = os.stat(tmp_path / "tiny.gguf")
    os.utime(tmp_path / "tiny.gguf", ns = (stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "changed" in reason
    os.utime(tmp_path / "tiny.gguf", ns = (stat.st_atime_ns, stat.st_mtime_ns))
    assert sm.plan_stream_merge(model, None, "q4_k_m")[0] is not None
    os.rename(tmp_path / "tiny.gguf", tmp_path / "moved.gguf")
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "not on disk" in reason


class _Tokenizer:
    def __init__(
        self,
        tokens,
        eos_token_id = None,
    ):
        self.tokens, self.eos_token_id = list(tokens), eos_token_id

    def __len__(self):
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids):
        return [self.tokens[i] for i in ids]

    def __call__(
        self,
        text,
        add_special_tokens = True,
    ):
        return {"input_ids": [3]}


def test_tokenizer_edits_take_the_16bit_route(tmp_path):
    model = _packed_lora(tmp_path)
    tokens = [f"t{i}" for i in range(_VOCAB)]
    assert sm.plan_stream_merge(model, _Tokenizer(tokens), "q4_k_m")[0] is not None
    renamed = list(tokens)
    renamed[7] = "<|im_end|>"
    plan, reason = sm.plan_stream_merge(model, _Tokenizer(renamed), "q4_k_m")
    assert plan is None and "vocabulary" in reason
    values = {"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.eos_token_id": 2}
    assert sm._tokenizer_mismatch(_Tokenizer(tokens, eos_token_id = 2), values) is None
    named = _Tokenizer(tokens)
    named.chat_template = {"default": "{{ messages }}", "tool_use": "{{ tools }}"}
    plan, reason = sm.plan_stream_merge(model, named, "q4_k_m")
    assert plan is None and "variants" in reason
    assert "eos_token_id" in sm._tokenizer_mismatch(_Tokenizer(tokens, eos_token_id = 7), values)


def test_rope_changed_at_load_takes_the_16bit_route(tmp_path):
    model = _packed_lora(tmp_path)
    config = model.get_base_model().config
    assert sm.plan_stream_merge(model, None, "q4_k_m")[0] is not None
    config.max_position_embeddings = 512
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "context length" in reason
    config.max_position_embeddings = 256
    layout = sm.read_gguf_layout(tmp_path / "tiny.gguf")
    text = type("C", (), {"max_position_embeddings": 256, "head_dim": _HEAD_DIM})
    text.rope_parameters = {"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0}
    assert "linear" in sm._rope_mismatch(text, layout)
    text.rope_parameters = {"rope_type": "default", "rope_theta": 500000.0}
    assert "rope_theta" in sm._rope_mismatch(text, layout)
    text.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
    assert sm._rope_mismatch(text, layout) is None
    layout["values"]["llama.rope.scaling.type"] = "linear"
    assert "scales RoPE" in sm._rope_mismatch(text, layout)


def test_llama3_rope_factors_are_checked_against_rope_freqs(tmp_path):
    gguf = pytest.importorskip("gguf")
    llama3 = {
        "rope_type": "llama3",
        "factor": 8.0,
        "original_max_position_embeddings": 64,
        "rope_theta": 10000.0,
    }
    factors = sm._llama3_rope_factors(llama3, 10000.0, _HEAD_DIM)
    assert factors.min() == 1 and factors.max() == 8
    writer = gguf.GGUFWriter(str(tmp_path / "r.gguf"), "llama")
    writer.add_uint32("llama.context_length", 256)
    writer.add_float32("llama.rope.freq_base", 10000.0)
    writer.add_tensor("rope_freqs.weight", factors.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    layout = sm.read_gguf_layout(tmp_path / "r.gguf")
    text = type("C", (), {"max_position_embeddings": 256, "head_dim": _HEAD_DIM})
    text.rope_parameters = llama3
    assert sm._rope_mismatch(text, layout) is None
    text.rope_parameters = dict(llama3, factor = 16.0)
    assert "llama3" in sm._rope_mismatch(text, layout)


def test_header_rewrite_keeps_every_other_byte(tmp_path):
    _write_gguf(tmp_path / "tiny.gguf")
    layout = sm.read_gguf_layout(tmp_path / "tiny.gguf")
    assert sm._rewritten_header(layout, None) == layout["header"]
    assert sm._rewritten_header(layout, "{{ messages }}") == layout["header"]
    changed = sm._rewritten_header(layout, "x" * 1000)
    assert len(changed) == len(layout["header"]) - len("{{ messages }}") + 1000
    assert (
        changed[layout["tensor_info_start"] - len(layout["header"]) :]
        == layout["header"][layout["tensor_info_start"] - len(layout["header"]) :]
    )


def test_gguf_export_passes_no_stray_local_to_the_merge():
    """Names bound before the `dict(locals())` save snapshot must be parameters, or deleted again."""
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "unsloth" / "save.py").read_text(
        encoding = "utf-8"
    )
    function = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "unsloth_save_pretrained_gguf"
    )
    parameters = {arg.arg for arg in function.args.args + function.args.kwonlyargs}
    bound, deleted = set(), set()

    def visit(statements):
        for statement in statements:
            if isinstance(statement, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "arguments" for t in statement.targets
            ):
                return True
            if isinstance(statement, ast.If):
                for body in (statement.body, statement.orelse):
                    if not (body and isinstance(body[-1], (ast.Return, ast.Raise))):
                        if visit(body):
                            return True
                    elif any(isinstance(s, ast.If) for s in body):
                        visit([s for s in body if isinstance(s, ast.If)])
                continue
            if isinstance(statement, ast.Delete):
                deleted.update(t.id for t in statement.targets if isinstance(t, ast.Name))
                continue
            bound.update(stored_names(statement))
        return False

    assert visit(function.body)
    removed = {
        target.slice.value
        for node in ast.walk(function)
        if isinstance(node, ast.Delete)
        for target in node.targets
        if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
    }
    stray = bound - parameters - deleted - removed
    assert not stray, stray


def test_only_names_that_reach_locals_count_as_stray():
    import ast

    body = """
kept = ["bf16" if q == "mxfp4" else q for q in methods]
seen = {k: v for k, v in pairs if (last := v)}
for left in methods:
    pass
"""
    scope = {"methods": ["mxfp4"], "pairs": [(1, 2)]}
    exec(
        "def f(methods, pairs):\n"
        + "".join(f"    {line}\n" for line in body.splitlines())
        + "    return set(locals())",
        scope,
    )
    in_locals = scope["f"](scope["methods"], scope["pairs"]) - {"methods", "pairs"}
    assert stored_names(ast.parse(body)) == in_locals == {"kept", "seen", "last", "left"}


def test_kept_merge_takes_the_16bit_route():
    import ast
    import inspect

    import unsloth.save as save

    tree = ast.parse(inspect.getsource(save.unsloth_save_pretrained_gguf))
    guards = [
        node.test
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_stream_merged_gguf_export"
            for n in ast.walk(node)
        )
    ]
    assert guards and all(
        any(isinstance(n, ast.Name) and n.id == "merge_is_disposable" for n in ast.walk(g))
        for g in guards
    )


def _write(plan, path):
    sm.write_stream_merged_gguf(plan, path)
    return path.read_bytes()


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_caller_autocast_does_not_change_the_merge(tmp_path, dtype):
    model = _packed_lora(tmp_path)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    plain = _write(plan, tmp_path / "plain.gguf")
    with torch.autocast("cpu", dtype = dtype):
        cast = _write(plan, tmp_path / "cast.gguf")
    assert plain == cast


def test_non_finite_merge_falls_back(tmp_path):
    model = _packed_lora(tmp_path)
    plan, _ = sm.plan_stream_merge(model, None, "q4_k_m")
    layer = plan["targets"][0][2]
    with torch.no_grad():
        layer.lora_B["default"].weight[0, 0] = float("nan")
    with pytest.raises(sm.StreamMergeFallback, match = "not finite"):
        sm.write_stream_merged_gguf(plan, tmp_path / "nan.gguf")


def test_rows_matching_several_orders_fall_back(tmp_path):
    model = _packed_lora(tmp_path, zero_q = True)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    with pytest.raises(sm.StreamMergeFallback, match = "several row orders"):
        sm.write_stream_merged_gguf(plan, tmp_path / "zero.gguf")


def test_frozen_weight_edits_take_the_16bit_route(tmp_path):
    model = _packed_lora(tmp_path)
    assert sm.plan_stream_merge(model, None, "q4_k_m")[0] is not None
    norm = model.get_base_model().model.layers[0].input_layernorm.weight
    saved = norm.detach().clone()
    norm.data.fill_(3.0)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "input_layernorm" in reason
    norm.data.copy_(saved)
    embed = model.get_base_model().model.embed_tokens.weight
    with torch.no_grad():
        embed[[3, 4]] = embed[[4, 3]].clone()  # a row swap keeps every column sum
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "embed_tokens" in reason
    with torch.no_grad():
        embed[[3, 4]] = embed[[4, 3]].clone()
    # A dtype change that keeps the values is not an edit.
    norm.data = norm.data.double()
    assert sm.plan_stream_merge(model, None, "q4_k_m")[0] is not None


class _SpecialTokenizer(_Tokenizer):
    def __init__(
        self,
        tokens,
        bos = False,
        eos = False,
    ):
        super().__init__(tokens, eos_token_id = 2)
        self.bos_token_id, self.bos, self.eos = 1, bos, eos

    def __call__(
        self,
        text,
        add_special_tokens = True,
    ):
        ids = [3]
        if add_special_tokens:
            ids = ([1] if self.bos else []) + ids + ([2] if self.eos else [])
        return {"input_ids": ids}


def test_automatic_bos_eos_must_match_the_header():
    tokens = [f"t{i}" for i in range(_VOCAB)]
    values = {"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.add_bos_token": True}
    assert sm._tokenizer_mismatch(_SpecialTokenizer(tokens, bos = True), values) is None
    assert "BOS" in sm._tokenizer_mismatch(_SpecialTokenizer(tokens), values)
    values["tokenizer.ggml.add_bos_token"] = False
    assert "BOS" in sm._tokenizer_mismatch(_SpecialTokenizer(tokens, bos = True), values)
    assert sm._tokenizer_mismatch(_SpecialTokenizer(tokens), values) is None
    del values["tokenizer.ggml.add_bos_token"]
    assert "EOS" in sm._tokenizer_mismatch(_SpecialTokenizer(tokens, eos = True), values)
    values["tokenizer.ggml.merges"] = ["t 0"]
    assert "merges" in sm._tokenizer_mismatch(_SpecialTokenizer(tokens), values)


def test_gemma_4_leaves_bos_to_its_template():
    # Its GGUF always says add_bos_token, also when the converter writes it from this same tokenizer.
    tokens = [f"t{i}" for i in range(_VOCAB)]
    values = {
        "tokenizer.ggml.model": "gemma4",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.add_bos_token": True,
    }
    assert sm._tokenizer_mismatch(_SpecialTokenizer(tokens), values) is None
    values["tokenizer.ggml.add_bos_token"] = False
    assert "BOS" in sm._tokenizer_mismatch(_SpecialTokenizer(tokens, bos = True), values)


def test_bpe_merges_are_compared():
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    vocab = {"a": 0, "b": 1, "ab": 2}
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, [("a", "b")]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend)
    values = {"tokenizer.ggml.tokens": ["a", "b", "ab"], "tokenizer.ggml.merges": ["a b"]}
    assert sm._tokenizer_mismatch(tokenizer, values) is None
    values["tokenizer.ggml.merges"] = ["b a"]
    assert "merges" in sm._tokenizer_mismatch(tokenizer, values)
    assert sm._bpe_merge_lines(tokenizer) == [b"a b"]


def test_merges_with_newlines_are_compared():
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    vocab = {"a": 0, "\n": 1, "\n\n": 2, "a\n\n": 3}
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, [("\n", "\n"), ("a", "\n\n")]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend)

    def mismatch(merges):
        strings = [merge.encode("utf-8") for merge in merges]
        header = b"".join(struct.pack("<Q", len(s)) + s for s in strings)
        span = (len(strings), 0, len(header), [len(s) for s in strings])
        layout = {"header": header, "arrays": {"tokenizer.ggml.merges": span}}
        return sm._tokenizer_mismatch(tokenizer, {"tokenizer.ggml.tokens": list(vocab)}, layout)

    assert mismatch(["\n \n", "a \n\n"]) is None
    assert "merges" in mismatch(["a \n\n", "\n \n"])


def test_source_rewritten_after_planning_falls_back(tmp_path):
    model = _packed_lora(tmp_path)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    layout = plan["layout"]
    norm = next(t for t in layout["tensors"] if t["name"] == "output_norm.weight")
    with open(tmp_path / "tiny.gguf", "r+b") as handle:
        handle.seek(layout["data_start"] + norm["offset"])
        handle.write(np.full(_HIDDEN, 5.0, dtype = "<f4").tobytes())
    with pytest.raises(sm.StreamMergeFallback, match = "changed"):
        sm.write_stream_merged_gguf(plan, tmp_path / "raced.gguf")


def test_row_chunks_do_not_change_the_bytes(tmp_path, monkeypatch):
    model = _packed_lora(tmp_path)
    # Multiples of 2**-8 keep float32 sums exact, so any differing byte is a misplaced row.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                parameter.copy_((parameter * 256).round() / 256)
    assert any(bool(p.abs().sum()) for n, p in model.named_parameters() if "lora_B" in n)
    plan, _ = sm.plan_stream_merge(model, None, "q4_k_m")
    calls = []
    delta = sm._add_lora_delta
    monkeypatch.setattr(sm, "_add_lora_delta", lambda *a, **k: calls.append(1) or delta(*a, **k))
    whole = _write(plan, tmp_path / "whole.gguf")
    whole_calls = len(calls)
    monkeypatch.setattr(sm, "_MERGE_CHUNK_ELEMENTS", 3 * _HIDDEN)
    assert _write(plan, tmp_path / "chunked.gguf") == whole
    assert len(calls) - whole_calls > whole_calls, "the small chunk did not split any tensor"


class _RecordedFile:
    def __init__(self, handle, sizes, copying):
        self._handle, self._sizes, self._copying = handle, sizes, copying

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._handle.close()

    def _record(self, data):
        if not self._copying:
            self._sizes.append(memoryview(data).nbytes)

    def write(self, data):
        self._record(data)
        return self._handle.write(data)

    def readinto(self, buffer):
        self._record(buffer)
        return self._handle.readinto(buffer)


@pytest.mark.parametrize("rank, cols", [(8, 512), (16, 1000), (64, 256)])
def test_lora_delta_rows_do_not_depend_on_their_tile(rank, cols):
    # float32 matmul rounding depends on tile size and BLAS; the float64 delta may still differ by one ulp.
    gen = torch.Generator().manual_seed(rank)
    rows = 256
    layer = SimpleNamespace(
        lora_A = {"a": nn.Linear(cols, rank, bias = False), "b": nn.Linear(cols, rank, bias = False)},
        lora_B = {"a": nn.Linear(rank, rows, bias = False), "b": nn.Linear(rank, rows, bias = False)},
        scaling = {"a": 2.0, "b": 0.5},
    )
    with torch.no_grad():
        for module in (*layer.lora_A.values(), *layer.lora_B.values()):
            module.weight.copy_(torch.randn(module.weight.shape, generator = gen) * 0.02)
    cpu = torch.device("cpu")
    whole = sm._lora_delta(layer, ("a", "b"), cpu)
    assert whole.dtype == torch.float32 and whole.shape == (rows, cols)

    def added(part, step):
        weight = torch.zeros(part.stop - part.start, cols)
        sm._add_lora_delta(weight, layer, ("a", "b"), cpu, part, step)
        return weight

    for build in (lambda part, step: sm._lora_delta(layer, ("a", "b"), cpu, part), added):
        for step in (1, 2, 3, 7, 64):
            tiled = torch.cat(
                [
                    build(slice(start, min(start + step, rows)), step)
                    for start in range(0, rows, step)
                ]
            )
            differ = tiled != whole
            assert int(differ.sum()) <= 2, (step, int(differ.sum()))
            torch.testing.assert_close(tiled, whole, rtol = 2**-23, atol = 0)


def test_lora_delta_added_in_row_and_column_blocks_matches_the_whole_delta():
    # A high rank beside a short tile makes LoRA A's float64 slice larger, so it is cut by columns.
    gen = torch.Generator().manual_seed(0)
    rows, cols, rank = 8, 1000, 64
    layer = SimpleNamespace(
        lora_A = {"a": nn.Linear(cols, rank, bias = False), "b": nn.Linear(cols, 8, bias = False)},
        lora_B = {"a": nn.Linear(rank, 64, bias = False), "b": nn.Linear(8, 64, bias = False)},
        scaling = {"a": 2.0, "b": 0.5},
    )
    with torch.no_grad():
        for module in (*layer.lora_A.values(), *layer.lora_B.values()):
            module.weight.copy_(torch.randn(module.weight.shape, generator = gen) * 0.02)
    part = slice(16, 16 + rows)
    base = torch.randn(rows, cols, generator = gen)
    for adapters in (("a",), ("a", "b")):
        weight = base.clone()
        sm._add_lora_delta(weight, layer, adapters, torch.device("cpu"), part)
        whole = base + sm._lora_delta(layer, adapters, "cpu")[part]
        assert int((weight != whole).sum()) <= 2, adapters
        torch.testing.assert_close(weight, whole, rtol = 2**-23, atol = 0)


def test_lora_delta_falls_back_to_float32_once_per_tensor_when_float64_blocks_outgrow_the_tile(
    monkeypatch,
):
    # At this rank and tile, float64 copies of A and B would exceed the float32 path's buffers.
    gen = torch.Generator().manual_seed(0)
    rows, cols, rank = 128, 4096, 2048
    layer = SimpleNamespace(
        lora_A = {"a": nn.Linear(cols, rank, bias = False)},
        lora_B = {"a": nn.Linear(rank, rows, bias = False)},
        scaling = {"a": 2.0},
    )
    with torch.no_grad():
        for module in (*layer.lora_A.values(), *layer.lora_B.values()):
            module.weight.copy_(torch.randn(module.weight.shape, generator = gen) * 0.02)
    dtypes = []
    real = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **k: dtypes.extend(x for x in a if isinstance(x, torch.dtype))
        or real(self, *a, **k),
    )
    weight = torch.zeros(rows, cols)
    sm._add_lora_delta(weight, layer, ("a",), torch.device("cpu"), slice(0, rows))
    assert torch.float64 not in dtypes
    torch.testing.assert_close(weight, sm._lora_delta(layer, ("a",), "cpu"), rtol = 1e-5, atol = 1e-6)
    # A short last tile of a 4096-row tensor must keep the full tiles' float64 delta.
    dtypes.clear()
    weight = torch.zeros(rows, cols)
    sm._add_lora_delta(weight, layer, ("a",), torch.device("cpu"), slice(0, rows), 4096)
    monkeypatch.undo()
    assert torch.float64 in dtypes
    whole = sm._lora_delta(layer, ("a",), "cpu")
    assert int((weight != whole).sum()) <= 2
    torch.testing.assert_close(weight, whole, rtol = 2**-23, atol = 0)


@pytest.mark.parametrize("split", (False, True))
def test_model_order_targets_stream_in_row_tiles(tmp_path, monkeypatch, split):
    model = _packed_lora(tmp_path, split = split)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    whole = _write(plan, tmp_path / "whole.gguf")
    sizes, copying = [], []
    copy_range = sm._copy_range

    def recorded_copy(*args):
        copying.append(1)
        try:
            return copy_range(*args)
        finally:
            copying.pop()

    monkeypatch.setattr(sm, "_copy_range", recorded_copy)
    monkeypatch.setattr(
        sm, "open", lambda *a, **k: _RecordedFile(open(*a, **k), sizes, copying), raising = False
    )
    monkeypatch.setattr(sm, "_MERGE_CHUNK_ELEMENTS", 3 * _HIDDEN)
    assert _write(plan, tmp_path / "tiled.gguf") == whole
    rotary = ("attn_q.weight", "attn_k.weight")
    tiled = [info for info, *_ in plan["targets"] if not info["name"].endswith(rotary)]
    assert tiled
    for info in tiled:
        nbytes = sm._tensor_nbytes(info)
        rows, cols = int(info["ne"][1]), int(info["ne"][0])
        tile = max(1, 3 * _HIDDEN // cols) * (nbytes // rows)
        assert tile < nbytes
        assert nbytes not in sizes, info["name"]
        assert sizes.count(tile) >= 2, info["name"]

    info, _, layer, _ = next(t for t in plan["targets"] if t[0]["name"].endswith("ffn_down.weight"))
    with torch.no_grad():
        gp._resident_packed(layer.get_base_layer())[-1, 0] ^= 1
    with pytest.raises(sm.StreamMergeFallback, match = "not the source tensor's rows"):
        sm.write_stream_merged_gguf(plan, tmp_path / "mismatch.gguf")


@pytest.mark.parametrize("split", (False, True))
def test_rotary_targets_stream_in_row_tiles(tmp_path, monkeypatch, split):
    model = _packed_lora(tmp_path, split = split)
    # Multiples of 2**-8 keep float32 sums exact, so only row placement can differ.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                parameter.copy_((parameter * 256).round() / 256)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    rotary = ("attn_q.weight", "attn_k.weight")
    targets = [t for t in plan["targets"] if t[0]["name"].endswith(rotary)]
    assert targets
    for info, _, layer, _ in targets:
        rows = int(info["ne"][1])
        orders = [o for o in sm._llama_row_orders(rows, plan["config"]) if o is not None]
        packed = gp._resident_packed(layer.get_base_layer())
        assert any(not torch.equal(packed[o], packed) for o in orders), info["name"]
    whole = _write(plan, tmp_path / "whole.gguf")
    sizes, copying = [], []
    copy_range = sm._copy_range

    def recorded_copy(*args):
        copying.append(1)
        try:
            return copy_range(*args)
        finally:
            copying.pop()

    monkeypatch.setattr(sm, "_copy_range", recorded_copy)
    monkeypatch.setattr(
        sm, "open", lambda *a, **k: _RecordedFile(open(*a, **k), sizes, copying), raising = False
    )
    # 3 rows per tile: not a whole head, so a tile's GGUF rows split into several runs.
    monkeypatch.setattr(sm, "_MERGE_CHUNK_ELEMENTS", 3 * _HIDDEN)
    assert _write(plan, tmp_path / "tiled.gguf") == whole
    for info, *_ in targets:
        nbytes = sm._tensor_nbytes(info)
        rows = int(info["ne"][1])
        assert 3 * (nbytes // rows) < nbytes
        assert nbytes not in sizes, info["name"]

    monkeypatch.setattr(sm, "open", open, raising = False)
    info, _, layer, _ = targets[0]
    with torch.no_grad():
        gp._resident_packed(layer.get_base_layer())[-1, 0] ^= 1
    with pytest.raises(sm.StreamMergeFallback, match = "not the source tensor's rows"):
        sm.write_stream_merged_gguf(plan, tmp_path / "mismatch.gguf")


def test_empty_imatrix_takes_the_16bit_route(tmp_path):
    model = _packed_lora(tmp_path)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m", imatrix_file = "")
    assert plan is None and "imatrix" in reason


def test_stream_export_removes_a_stale_checkpoint(tmp_path):
    save = pytest.importorskip("unsloth.save")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    model = _packed_lora(tmp_path)
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(_VOCAB)}, unk_token = "t0")
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "t0")
    out = tmp_path / "export"
    out.mkdir()
    for stale in (
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model.safetensors.index.json",
    ):
        (out / stale).write_bytes(b"old")
    (out / "notes.txt").write_text("mine")
    result = save._stream_merged_gguf_export(
        model, tokenizer, str(out), "q4_k_m", None, None, "tiny", "tiny"
    )
    assert result is not None and os.path.isfile(result["gguf_files"][0])
    assert sorted(p.name for p in out.glob("model*")) == []
    assert (out / "notes.txt").read_text() == "mine"


def test_header_merges_are_checked_against_the_tokenizer(tmp_path):
    model = _packed_lora(tmp_path, merges = ["t 0", "t1 0"])
    tokens = [f"t{i}" for i in range(_VOCAB)]
    plan, reason = sm.plan_stream_merge(model, _SpecialTokenizer(tokens), "q4_k_m")
    assert plan is None and "merges" in reason
    layout = sm.read_gguf_layout(tmp_path / "tiny.gguf")
    assert sm._header_merges(layout) == ["t 0", "t1 0"]
    assert sm._header_strings_match(layout, sm._MERGES_KEY, ["t 0", "t1 0"])
    assert not sm._header_strings_match(layout, sm._MERGES_KEY, ["t 0", "t1 1"])
    assert sm._header_strings(layout, sm._TOKENS_KEY) == tokens
    assert sm.plan_stream_merge(model, None, "q4_k_m")[0] is not None


@pytest.mark.parametrize("method", ("crc32", "weighted"))
def test_fingerprints_see_value_and_position_edits(method):
    weight = torch.randn(16, 8).to(torch.bfloat16)
    before = sm._tensor_fingerprint(weight, torch.bfloat16, method)
    assert sm._same_fingerprint(
        sm._tensor_fingerprint(weight.float(), torch.bfloat16, method), before
    )
    swapped = weight[[1, 0, *range(2, 16)]]
    assert not sm._same_fingerprint(sm._tensor_fingerprint(swapped, torch.bfloat16, method), before)
    edited = weight.clone()
    edited[3, 4] += 1
    assert not sm._same_fingerprint(sm._tensor_fingerprint(edited, torch.bfloat16, method), before)


def test_a_cast_to_float16_after_the_load_is_not_an_edit(monkeypatch):
    """Gemma 4 MoE on a card without bf16: its routers are cast after the load, and float16 rounds tiny values."""
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    base = torch.nn.Module()
    weight = torch.randn(16, 8).to(torch.bfloat16)
    weight[0] *= 1e-6
    base.router = torch.nn.Linear(8, 16, bias = False)
    base.router.weight = torch.nn.Parameter(weight.clone())
    base._unsloth_gguf_dense_fingerprints = sm.dense_fingerprints(base)
    assert not torch.equal(weight.to(torch.float16).to(torch.bfloat16), weight)
    assert sm._dense_edit(base) is None
    for dtype in (torch.float16, torch.float32):
        base.router.weight.data = base.router.weight.data.to(dtype)
        assert sm._dense_edit(base) is None
    base.router.weight.data[3, 4] += 1
    assert sm._dense_edit(base) == "router.weight"


@pytest.mark.parametrize("dtype", (torch.float16, torch.float32))
def test_an_edit_smaller_than_a_bf16_step_is_found_after_a_cast(dtype):
    base = torch.nn.Module()
    base.router = torch.nn.Linear(8, 16, bias = False)
    base.router.weight = torch.nn.Parameter(torch.full((16, 8), 0.5, dtype = torch.bfloat16))
    base._unsloth_gguf_dense_fingerprints = sm.dense_fingerprints(base)
    weight = base.router.weight.data = base.router.weight.data.to(dtype)
    assert sm._dense_edit(base) is None
    weight[3, 4] *= 1.001
    assert weight[3, 4] != 0.5 and weight[3, 4].to(torch.bfloat16) == 0.5
    assert sm._dense_edit(base) == "router.weight"


def test_every_bf16_value_cast_to_float16_or_float32_is_not_an_edit(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    bits = torch.arange(-(1 << 15), 1 << 15, dtype = torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16)
    values = values[~values.isnan()].clone()
    base = torch.nn.Module()
    for dtype in (torch.float16, torch.float32):
        base.scale = torch.nn.Parameter(values.clone())
        base._unsloth_gguf_dense_fingerprints = sm.dense_fingerprints(base)
        base.scale.data = base.scale.data.to(dtype)
        assert sm._dense_edit(base) is None


def test_only_a_load_that_casts_to_float16_takes_a_second_fingerprint(monkeypatch):
    base = torch.nn.Module()
    base.scale = torch.nn.Parameter(torch.full((8,), 1e-7, dtype = torch.bfloat16))
    taken = []
    fingerprint = sm._tensor_fingerprint
    monkeypatch.setattr(sm, "_tensor_fingerprint", lambda *a: taken.append(1) or fingerprint(*a))
    for flag, count in (("0", 1), ("1", 2)):
        monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", flag)
        taken.clear()
        sm.dense_fingerprints(base)
        assert len(taken) == count


def test_gemma4_moe_cast_to_float16_still_streams_and_a_small_edit_does_not(tmp_path, monkeypatch):
    """Every layer of a load on a card without bf16: read in bf16, then each bf16 weight is cast to float16."""
    _skip_unless_packed_experts()
    peft = pytest.importorskip("peft")
    from tests import test_gguf_packed_gemma4 as tg4

    tg4._skip_unless_supported()
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    config, _, tensors = tg4._build("moe")
    routers = [name for name in tensors if name.endswith("ffn_gate_inp.weight")]
    assert len(routers) == config.num_hidden_layers > 1
    for name in routers:
        kind, value = tensors[name]
        value = value.clone()
        value[0] *= 1e-6
        tensors[name] = (kind, value)
    path = tg4._write(
        tmp_path / "gemma4.gguf",
        tg4._metadata(config, "moe") | {"general.file_type": ("u32", 15)},
        tensors,
    )
    base = tg4._gguf_load(path, torch.bfloat16)
    for parameter in base.parameters():
        if parameter.dtype == torch.bfloat16:
            parameter.data = parameter.data.to(torch.float16)
    model = peft.get_peft_model(base, peft.LoraConfig(r = 4, target_modules = ["q_proj"]))
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    assert len(plan["targets"]) == config.num_hidden_layers
    router = base.model.layers[-1].router.proj.weight.data
    loaded = router[1, 0].clone()
    router[1, 0] *= 1.002
    assert router[1, 0] != loaded and router[1, 0].bfloat16() == loaded.bfloat16()
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "router.proj.weight changed" in reason


def test_gemma4_moe_router_lora_merges_into_the_gguf(tmp_path):
    _skip_unless_packed_experts()
    peft = pytest.importorskip("peft")
    gguf = pytest.importorskip("gguf")
    save = pytest.importorskip("unsloth.save")
    from tests import test_gguf_packed_gemma4 as tg4

    tg4._skip_unless_supported()
    config, _, tensors = tg4._build("moe")
    path = tg4._write(
        tmp_path / "gemma4.gguf",
        tg4._metadata(config, "moe") | {"general.file_type": ("u32", 15)},
        tensors,
    )
    base = tg4._gguf_load(path)
    model = peft.get_peft_model(base, peft.LoraConfig(r = 4, target_modules = "all-linear"))
    save.patch_saving_functions(model)
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = gen) * 0.04)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    routers = [f"blk.{i}.ffn_gate_inp.weight" for i in range(config.num_hidden_layers)]
    assert set(routers) <= {info["name"] for info, *_ in plan["targets"]}
    want = {}
    for i, name in enumerate(routers):
        layer = model.base_model.model.model.layers[i].router.proj
        weight = layer.get_base_layer().weight.detach().float()
        want[name] = weight + layer.get_delta_weight("default").detach().float()
        assert not torch.equal(want[name], weight)
    tok = _Tokenizer([f"<t{i}>" for i in range(tg4._VOCAB)])
    tok.bos_token_id, tok.eos_token_id = config.bos_token_id, config.eos_token_id
    tok.pad_token_id = config.pad_token_id
    tok.save_pretrained = lambda *_a, **_kw: ()
    model.eval()
    saved = model.save_pretrained_gguf(str(tmp_path / "out"), tok, quantization_method = "q4_k_m")
    merged = os.fspath((saved["gguf_files"] if isinstance(saved, dict) else saved)[0])
    before, after = (
        {t.name: t for t in gguf.GGUFReader(os.fspath(file)).tensors} for file in (path, merged)
    )
    for name in routers:
        kind = after[name].tensor_type
        assert kind == before[name].tensor_type
        got = torch.from_numpy(gguf.quants.dequantize(after[name].data, kind).copy())
        torch.testing.assert_close(got.view_as(want[name]), want[name], rtol = 5e-3, atol = 1e-6)
        scale = name.replace(".weight", ".scale")
        assert after[scale].data.tobytes() == before[scale].data.tobytes()
    ids = tg4._ids()[:1, :12]
    with torch.no_grad():
        got = tg4._gguf_load(merged)(input_ids = ids).logits
        wanted = model(input_ids = ids).logits
        with model.disable_adapter():
            plain = model(input_ids = ids).logits
    _assert_keeps_the_lora(got, wanted, plain)


def test_a_real_weight_scale_still_takes_the_16bit_route(tmp_path):
    """The load folds `.scale` into the weight, so a direct merge would apply it twice."""
    llama = _packed_lora(tmp_path, scales = ("blk.0.ffn_gate.scale",))
    plan, reason = sm.plan_stream_merge(llama, None, "q4_k_m")
    assert plan is None and reason == "blk.0.ffn_gate.weight carries a weight scale"

    _skip_unless_packed_experts()
    peft = pytest.importorskip("peft")
    from tests import test_gguf_packed_gemma4 as tg4

    tg4._skip_unless_supported()
    config, _, tensors = tg4._build("moe")
    tensors["blk.0.ffn_up.scale"] = ("F32", torch.tensor([2.0]))
    (tmp_path / "gemma4").mkdir()
    path = tg4._write(
        tmp_path / "gemma4" / "gemma4.gguf",
        tg4._metadata(config, "moe") | {"general.file_type": ("u32", 15)},
        tensors,
    )
    model = peft.get_peft_model(
        tg4._gguf_load(path), peft.LoraConfig(r = 4, target_modules = "all-linear")
    )
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and reason == "blk.0.ffn_up.weight carries a weight scale"


def test_only_gemma4_router_scales_are_exempt():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    from unsloth.models import gguf_packed_archs as archs

    stems = [f"blk.0.{leaf}" for leaf in ("attn_q", "ffn_up", "ffn_gate_inp", "ffn_down_exps")]
    known = set(archs.GGUF_ARCH_PARAMETER_SCALES) | {
        "llama",
        "qwen3moe",
        "qwen4exp",
        "gpt-oss",
        None,
    }
    for arch in known:
        scales = gp._arch_parameter_scales(arch)
        exempt = {s for s in stems if not sm._has_weight_scale(s, {f"{s}.scale"}, scales)}
        assert exempt == (set(stems[2:]) if arch == "gemma4" else set()), arch
        assert all(sm._has_weight_scale(s, {f"{s}.input_scale"}, scales) for s in stems), arch
        assert not any(sm._has_weight_scale(s, {f"{s}.weight"}, scales) for s in stems), arch


def test_split_source_streams_to_the_unsplit_result(tmp_path):
    (tmp_path / "single").mkdir()
    (tmp_path / "split").mkdir()
    single = _packed_lora(tmp_path / "single")
    split = _packed_lora(tmp_path / "split", split = True)
    plans = []
    for model in (single, split):
        plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
        assert plan is not None, reason
        plans.append(plan)
    assert plans[1]["layout"].get("shards") and len(plans[1]["layout"]["shards"]) == 2
    want = _write(plans[0], tmp_path / "single.gguf")
    assert _write(plans[1], tmp_path / "split.gguf") == want
    sm.write_stream_merged_gguf(plans[0], tmp_path / "t1.gguf", chat_template = "{{ x }}")
    sm.write_stream_merged_gguf(plans[1], tmp_path / "t2.gguf", chat_template = "{{ x }}")
    assert (tmp_path / "t1.gguf").read_bytes() == (tmp_path / "t2.gguf").read_bytes()
    second = tmp_path / "split" / "tiny-00002-of-00002.gguf"
    stat = os.stat(second)
    os.utime(second, ns = (stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    plan, reason = sm.plan_stream_merge(split, None, "q4_k_m")
    assert plan is None and "changed" in reason
    with pytest.raises(sm.StreamMergeFallback, match = "changed"):
        sm.write_stream_merged_gguf(plans[1], tmp_path / "stale.gguf")


def test_empty_placeholders_fingerprint_and_fall_back(tmp_path):
    empty = torch.empty(0, dtype = torch.bfloat16)
    assert sm._same_fingerprint(sm._tensor_fingerprint(empty, torch.bfloat16), ("empty", ()))
    model = _packed_lora(tmp_path)
    plan, _ = sm.plan_stream_merge(model, None, "q4_k_m")
    layer = plan["targets"][0][2]
    packed = layer.get_base_layer().weight_packed
    saved = packed.data
    packed.data = torch.empty((0, saved.shape[1]), dtype = saved.dtype)
    with pytest.raises(sm.StreamMergeFallback, match = "shape"):
        sm.write_stream_merged_gguf(plan, tmp_path / "placeholder.gguf")
    packed.data = saved


def test_sum_fingerprint_is_chunked_and_exact():
    # 3000 x 2048 is past the 4M-element chunk: chunks must add up to the whole-tensor sums.
    weight = torch.randn(3000, 2048).to(torch.bfloat16)
    method, (columns, rows) = sm._tensor_fingerprint(weight, torch.bfloat16, "weighted")
    bits = weight.view(torch.int16).to(torch.int64)
    column_weights = sm._fingerprint_weights(0, 2048, "cpu")
    assert torch.equal(columns, bits.sum(0))
    assert torch.equal(rows, (bits * column_weights).sum(1))
    assert torch.equal(column_weights[1000:1500], sm._fingerprint_weights(1000, 500, "cpu"))
    assert bool((column_weights % 2 != 0).all()) and len(set(column_weights.tolist())) == 2048


def test_weighted_fingerprint_leaves_a_float64_weight_alone():
    weight = torch.randn(64, 32, dtype = torch.float64)
    original = weight.clone()
    sm._tensor_fingerprint(weight, torch.float64, "weighted")
    assert torch.equal(weight, original)


def test_accelerator_fingerprint_sees_a_balanced_edit():
    # +d / -d in one row and -d / +d in the next keeps every plain row and column sum of the bit patterns.
    weight = torch.randn(64, 32)
    before = sm._tensor_fingerprint(weight, torch.float32, "weighted")
    for step in (1, 65536, 1 << 22):
        edited = weight.clone()
        edited.view(torch.int32)[3:5, 3:5] += torch.tensor(
            [[step, -step], [-step, step]], dtype = torch.int32
        )
        assert torch.isfinite(edited).all() and not torch.equal(edited, weight)
        bits, edited_bits = weight.view(torch.int32).long(), edited.view(torch.int32).long()
        assert torch.equal(bits.sum(0), edited_bits.sum(0)) and torch.equal(
            bits.sum(1), edited_bits.sum(1)
        )
        after = sm._tensor_fingerprint(edited, torch.float32, "weighted")
        assert not sm._same_fingerprint(after, before), step


def test_balanced_embedding_edit_takes_the_16bit_route(tmp_path, monkeypatch):
    fingerprint = sm._tensor_fingerprint
    monkeypatch.setattr(
        sm, "_tensor_fingerprint", lambda t, d, method = None: fingerprint(t, d, method or "weighted")
    )
    model = _packed_lora(tmp_path)
    embedding = model.get_base_model().model.embed_tokens.weight
    with torch.no_grad():
        embedding.view(torch.int32)[3:5, 3:5] += torch.tensor(
            [[65536, -65536], [-65536, 65536]], dtype = torch.int32
        )
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "embed_tokens" in reason


def test_source_rewritten_during_the_load_is_not_streamed(tmp_path, monkeypatch):
    record = gp._record_gguf_base

    def rewrite_then_record(model, path, *args, **kwargs):
        # Rewrites the file between reading the weights and recording the source.
        layout = sm.read_gguf_layout(path)
        norm = next(t for t in layout["tensors"] if t["name"] == "output_norm.weight")
        stat = os.stat(path)
        with open(path, "r+b") as handle:
            handle.seek(layout["data_start"] + norm["offset"])
            handle.write(np.full(_HIDDEN, 5.0, dtype = "<f4").tobytes())
        os.utime(path, ns = (stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        return record(model, path, *args, **kwargs)

    monkeypatch.setattr(gp, "_record_gguf_base", rewrite_then_record)
    model = _packed_lora(tmp_path)
    assert float(model.get_base_model().model.norm.weight.max()) < 2
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "not on disk" in reason
    monkeypatch.setattr(gp, "_record_gguf_base", record)
    (tmp_path / "clean").mkdir()
    assert sm.plan_stream_merge(_packed_lora(tmp_path / "clean"), None, "q4_k_m")[0] is not None


@pytest.mark.parametrize("split", (False, True))
def test_absent_bos_eos_keys_are_written_for_the_tokenizer(tmp_path, split):
    gguf = pytest.importorskip("gguf")
    model = _packed_lora(tmp_path, split = split)
    tokens = [f"t{i}" for i in range(_VOCAB)]
    plan, reason = sm.plan_stream_merge(model, _SpecialTokenizer(tokens), "q4_k_m")
    assert plan is not None, reason
    out = tmp_path / "flags.gguf"
    sm.write_stream_merged_gguf(plan, out, chat_template = "{{ y }}")
    values = sm.read_gguf_layout(out)["values"]
    # llama.cpp would otherwise prepend BOS for this SentencePiece vocabulary; the tokenizer adds none.
    assert values["tokenizer.ggml.model"] == "llama"
    assert values["tokenizer.ggml.add_bos_token"] is False
    assert values["tokenizer.ggml.add_eos_token"] is False
    assert values["tokenizer.chat_template"] == "{{ y }}"
    reader, merged = _tensors(out)
    assert bool(reader.fields["tokenizer.ggml.add_bos_token"].parts[-1][0]) is False
    _, plain = _tensors(_write_plan_copy(plan, tmp_path / "plain.gguf"))
    for name, tensor in plain.items():
        assert np.array_equal(np.asarray(merged[name].data), np.asarray(tensor.data)), name
    assert gguf.GGUFReader(str(out)).fields["tokenizer.chat_template"]
    (tmp_path / "stated").mkdir()
    stated = _packed_lora(tmp_path / "stated", split = split, add_bos = False)
    plan, reason = sm.plan_stream_merge(stated, _SpecialTokenizer(tokens), "q4_k_m")
    assert plan is not None and plan["header_flags"] == {"tokenizer.ggml.add_eos_token": False}
    plan, reason = sm.plan_stream_merge(model, _SpecialTokenizer(tokens, bos = True), "q4_k_m")
    assert plan is None and "BOS" in reason


def _write_plan_copy(plan, path):
    sm.write_stream_merged_gguf(dict(plan, header_flags = {}), path)
    return path


def test_tensor_in_two_shards_takes_the_16bit_route(tmp_path, monkeypatch):
    write = _write_gguf

    def duplicate_norm(
        path,
        *args,
        keep = None,
        shard = None,
        **kwargs,
    ):
        if shard and shard[0] == 1:
            previous = keep
            keep = lambda name: name == "output_norm.weight" or previous(name)
        return write(path, *args, keep = keep, shard = shard, **kwargs)

    monkeypatch.setitem(globals(), "_write_gguf", duplicate_norm)
    try:
        model = _packed_lora(tmp_path, split = True)
    except ValueError as error:  # transformers >= 5.28 refuses such a file itself
        assert "duplicate tensor names" in str(error)
        return
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is None and "output_norm.weight more than once" in reason


@pytest.mark.parametrize("fill", (4096.0, 2000.0))
def test_merge_overflowing_the_block_scales_falls_back(tmp_path, fill):
    model = _packed_lora(tmp_path)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    _, _, layer, adapters = next(t for t in plan["targets"] if t[0]["type"] == 8)
    with torch.no_grad():
        layer.lora_A[adapters[0]].weight.fill_(fill)
        layer.lora_B[adapters[0]].weight.fill_(fill)
    # Finite in float32, past float16: Q8_0 would store an infinite block scale.
    delta = sm._lora_delta(layer, adapters, "cpu")
    assert torch.isfinite(delta).all() and float(delta.abs().max()) > 65504 * 127
    with pytest.raises(sm.StreamMergeFallback, match = "overflows"):
        sm.write_stream_merged_gguf(plan, tmp_path / "overflow.gguf")


@pytest.mark.parametrize("ggml_type", (0, 1, 2, 3, 8, 12, 13, 14, 30))
def test_encodable_bound_keeps_the_requantized_weight_finite(ggml_type):
    limit = sm._ENCODABLE_MAGNITUDE.get(ggml_type, sm._FP16_MAX)
    edge = min(limit, 3e38)
    x = torch.full((2, 256), 0.5)
    x[0, 0], x[1, 7] = edge, -edge
    blocks = rq.quantize_rows(x, ggml_type)
    assert torch.isfinite(ref.dequantize_gguf(blocks, ggml_type, (2, 256), torch.float32)).all()


def test_fsdp1_non_main_rank_leaves_the_adapter_in_place(tmp_path, monkeypatch):
    save = pytest.importorskip("unsloth.save")

    class Stop(Exception):
        pass

    in_place = []

    def stop(*args, **kwargs):
        in_place.append((tmp_path / "adapter_config.json").is_file())
        raise Stop

    (tmp_path / "adapter_config.json").write_text("{}")
    monkeypatch.setattr(save, "_is_fsdp1", lambda model: True)
    monkeypatch.setattr(save, "_is_vlm", stop)
    model = torch.nn.Linear(2, 2)
    with pytest.raises(Stop):
        save.unsloth_save_pretrained_gguf(
            model, str(tmp_path), tokenizer = object(), is_main_process = False
        )
    with pytest.raises(Stop):
        save.unsloth_save_pretrained_gguf(
            model, str(tmp_path), tokenizer = object(), is_main_process = True
        )
    assert in_place == [True, False]
    assert (tmp_path / "adapter_config.json").is_file()


def test_merged_export_moves_an_earlier_adapter_aside(tmp_path):
    save = pytest.importorskip("unsloth.save")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    model = _packed_lora(tmp_path)
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(_VOCAB)}, unk_token = "t0")
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "t0")
    reused, fresh = tmp_path / "reused", tmp_path / "fresh"
    model.save_pretrained(reused)
    adapter = (reused / "adapter_model.safetensors").read_bytes()
    (reused / "notes.txt").write_text("mine")
    paths = []
    for folder in (reused, fresh):
        result = save.unsloth_save_pretrained_gguf(
            model, str(folder), tokenizer = tokenizer, quantization_method = "q4_k_m"
        )
        assert result is not None
        paths.append(result["gguf_files"][0])
    assert not (reused / "adapter_config.json").exists()
    assert not (reused / "adapter_model.safetensors").exists()
    moved = reused / "lora_adapter_before_merge"
    assert (moved / "adapter_model.safetensors").read_bytes() == adapter
    assert (moved / "adapter_config.json").is_file()
    assert (reused / "notes.txt").read_text() == "mine"
    logits = []
    for folder, path in zip((reused, fresh), paths):
        dense = AutoModelForCausalLM.from_pretrained(
            folder,
            gguf_file = path,
            local_files_only = True,
            dtype = torch.float32,
            attn_implementation = "eager",
        )
        assert not getattr(dense, "_hf_peft_config_loaded", False)
        with torch.no_grad():
            logits.append(dense(input_ids = torch.tensor([[3, 4, 5]])).logits)
    assert torch.equal(logits[0], logits[1])
    assert save._move_aside_lora_adapter(str(reused)) is None
    model.save_pretrained(reused)
    assert save._move_aside_lora_adapter(str(reused)) == str(reused / "lora_adapter_before_merge_2")
    assert (moved / "adapter_model.safetensors").read_bytes() == adapter


def test_the_pissa_record_moves_aside_with_its_adapter(tmp_path):
    """It says how the adapter's base weights are made again: without it the moved adapter loads on other ones."""
    save = pytest.importorskip("unsloth.save")
    for name in ("adapter_config.json", "adapter_model.safetensors", "unsloth_lora_init.json"):
        (tmp_path / name).write_text(name)
    moved = save._move_aside_lora_adapter(str(tmp_path))
    assert sorted(os.listdir(moved)) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "unsloth_lora_init.json",
    ]
    assert os.listdir(tmp_path) == ["lora_adapter_before_merge"]


@pytest.mark.parametrize("partial", (False, True))
def test_buffered_range_copy_reuses_one_buffer(tmp_path, monkeypatch, partial):
    import os
    import tracemalloc

    if partial and not hasattr(os, "copy_file_range"):
        pytest.skip("needs os.copy_file_range (Linux)")
    chunk = 64 << 10
    monkeypatch.setattr(sm, "_COPY_CHUNK", chunk, raising = False)
    data = np.random.default_rng(0).integers(0, 256, 16 * chunk + 123, dtype = np.uint8).tobytes()
    source = tmp_path / "source.bin"
    source.write_bytes(data)
    if partial:
        real = os.copy_file_range
        calls = []

        def copy_file_range(*args):
            calls.append(1)
            if len(calls) > 1:
                raise OSError(18, "Invalid cross-device link")
            return real(args[0], args[1], chunk, *args[3:])

        monkeypatch.setattr(sm.os, "copy_file_range", copy_file_range, raising = False)
    else:
        monkeypatch.delattr(sm.os, "copy_file_range", raising = False)
    out = tmp_path / "out.bin"
    with open(source, "rb") as src, open(out, "wb") as dst:
        dst.write(b"HEAD")
        sm._copy_range(src, dst, 0, 0)
        tracemalloc.start()
        sm._copy_range(src, dst, 7, len(data) - 7)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        dst.write(b"TAIL")
    assert out.read_bytes() == b"HEAD" + data[7:] + b"TAIL"
    assert peak < 1.5 * chunk, peak
    with open(source, "rb") as src, open(tmp_path / "short.bin", "wb") as dst:
        with pytest.raises(sm.StreamMergeFallback, match = "ended early"):
            sm._copy_range(src, dst, 0, len(data) + 1)


def _default_device_probe():
    # set_default_device("cuda") once put the merge's CPU tensors on the card; record device-less calls.
    import sys
    from torch.overrides import TorchFunctionMode
    from torch.utils._device import _device_constructors

    class DefaultDeviceProbe(TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.hits = []

        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            kwargs = kwargs or {}
            if func in _device_constructors() and kwargs.get("device") is None:
                code = sys._getframe(1).f_code
                if code.co_filename in (sm.__file__, rq.__file__, ref.__file__):
                    self.hits.append(f"{code.co_name}: {func.__name__}")
            return func(*args, **kwargs)

    return DefaultDeviceProbe()


def test_rotary_merge_names_its_devices_under_a_default_device(tmp_path, monkeypatch):
    orders = []
    eliminate = sm._eliminate_row_orders
    monkeypatch.setattr(
        sm, "_eliminate_row_orders", lambda *a, **k: orders.append(eliminate(*a, **k)) or orders[-1]
    )
    model = _packed_lora(tmp_path)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    plain = _write(plan, tmp_path / "plain.gguf")
    # An empty table cache, so the dequant lookup tables are built under the probe too.
    monkeypatch.setattr(ref, "_TABLES", {})
    probe = _default_device_probe()
    with probe:
        probed_plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
        assert probed_plan is not None, reason
        probed = _write(probed_plan, tmp_path / "probed.gguf")
    assert any(order is not None for order in orders), "no permuted rotary tensor was merged"
    assert probe.hits == [], probe.hits
    assert probed == plain


def test_llama3_rope_check_names_its_device_under_a_default_device():
    llama3 = {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 64}
    probe = _default_device_probe()
    with probe:
        factors = sm._llama3_rope_factors(llama3, 10000.0, _HEAD_DIM)
        orders = sm._llama_row_orders(
            _HIDDEN, SimpleNamespace(num_attention_heads = 4, num_key_value_heads = 2)
        )
    assert factors.device.type == "cpu" and len(orders) > 1
    assert probe.hits == [], probe.hits


def test_merged_16bit_save_moves_an_earlier_adapter_aside(tmp_path, monkeypatch):
    save = pytest.importorskip("unsloth.save")
    from transformers import AutoModelForCausalLM

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    model = _packed_lora(tmp_path)
    assert any(bool(p.abs().sum()) for n, p in model.named_parameters() if "lora_B" in n)
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.no_grad():
        live = model(input_ids = ids).logits
    reused, fresh = tmp_path / "reused", tmp_path / "fresh"
    model.save_pretrained(reused)
    adapter = (reused / "adapter_model.safetensors").read_bytes()
    for folder in (reused, fresh):
        save.unsloth_generic_save(model, None, str(folder), save_method = "merged_16bit")
    logits = []
    for folder in (reused, fresh):
        merged = AutoModelForCausalLM.from_pretrained(
            folder, dtype = torch.float32, local_files_only = True
        )
        assert not getattr(merged, "_hf_peft_config_loaded", False)
        with torch.no_grad():
            logits.append(merged(input_ids = ids).logits)
    assert torch.equal(logits[0], logits[1])
    torch.testing.assert_close(logits[0], live, rtol = 1e-4, atol = 1e-4)
    assert not (reused / "adapter_config.json").exists()
    assert not (reused / "adapter_model.safetensors").exists()
    assert (
        reused / "lora_adapter_before_merge" / "adapter_model.safetensors"
    ).read_bytes() == adapter
    model.save_pretrained(fresh)
    save.unsloth_generic_save(model, None, str(fresh), save_method = "lora")
    assert (fresh / "adapter_config.json").is_file()
    assert not (fresh / "lora_adapter_before_merge").exists()


def _fake_disk(
    monkeypatch,
    free,
    reserved = 0,
    root = False,
):
    import shutil

    total = 1 << 50
    usage = type(shutil.disk_usage("."))(total, total - free - reserved, free)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    monkeypatch.setattr(os, "geteuid", lambda: 0 if root else 1000, raising = False)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("tail", [0, 4096])
def test_stream_merge_disk_counts_final_header_and_payload(
    tmp_path, monkeypatch, split, wide, tail
):
    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    write = _write_gguf

    def padded(path, *args, **kwargs):
        write(path, *args, **kwargs)
        with open(path, "ab") as f:
            f.write(b"\0" * tail)

    monkeypatch.setitem(globals(), "_write_gguf", padded)
    model = _packed_lora(tmp_path, split = split, experts = wide)
    if wide:
        monkeypatch.setattr(sm, "_WIDE_TARGETS_SHARE", 1e9)
    plan, reason = sm.plan_stream_merge(model, None, "q4_k_m")
    assert plan is not None, reason
    assert (plan["added_bytes"] is not None) == wide
    template = "é" * 201
    dest = tmp_path / "export"
    dest.mkdir()
    final = dest / "model.gguf"
    sm.write_stream_merged_gguf(plan, final, chat_template = template)
    need = final.stat().st_size
    scratch = dest / "model.gguf.tmp"
    _fake_disk(monkeypatch, need - 1)
    with pytest.raises(RuntimeError, match = "merged GGUF needs") as refused:
        sm.write_stream_merged_gguf(plan, scratch, chat_template = template)
    assert not isinstance(refused.value, sm.StreamMergeFallback)
    assert not scratch.exists()
    _fake_disk(monkeypatch, need)
    sm.write_stream_merged_gguf(plan, scratch, chat_template = template)
    assert scratch.read_bytes() == final.read_bytes()


def test_stream_merge_disk_never_refuses_on_an_unusable_answer(tmp_path, monkeypatch):
    import shutil

    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    scratch = tmp_path / "model.gguf.tmp"
    _fake_disk(monkeypatch, 1)
    with pytest.raises(RuntimeError, match = "merged GGUF needs"):
        sm._check_stream_merge_disk(scratch, 2)
    monkeypatch.setenv("UNSLOTH_DISK_PREFLIGHT", "0")
    sm._check_stream_merge_disk(scratch, 2)
    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT")
    scratch.write_bytes(b"old")
    sm._check_stream_merge_disk(scratch, 2)
    scratch.unlink()

    _fake_disk(monkeypatch, 0)
    sm._check_stream_merge_disk(scratch, 2)

    def unavailable(path):
        raise OSError("unavailable")

    monkeypatch.setattr(shutil, "disk_usage", unavailable)
    sm._check_stream_merge_disk(scratch, 2)


def test_stream_merge_disk_counts_the_blocks_reserved_for_root(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    scratch = tmp_path / "model.gguf.tmp"
    _fake_disk(monkeypatch, 1, reserved = 9, root = True)
    sm._check_stream_merge_disk(scratch, 10)
    with pytest.raises(RuntimeError, match = "merged GGUF needs"):
        sm._check_stream_merge_disk(scratch, 11)
    _fake_disk(monkeypatch, 1, reserved = 9)
    with pytest.raises(RuntimeError, match = "merged GGUF needs"):
        sm._check_stream_merge_disk(scratch, 10)


def test_save_pretrained_gguf_on_a_small_disk_says_so_and_keeps_the_folder(tmp_path, monkeypatch):
    save = pytest.importorskip("unsloth.save")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    model = _packed_lora(tmp_path)
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(_VOCAB)}, unk_token = "t0")
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = backend, unk_token = "t0")
    out = tmp_path / "export"
    model.save_pretrained(out)
    before = sorted(p.name for p in out.iterdir())
    monkeypatch.setattr(
        save, "_preflight_gguf_disk", lambda **_: pytest.fail("retried through a 16-bit copy")
    )
    _fake_disk(monkeypatch, 1)
    with pytest.raises(RuntimeError, match = "merged GGUF needs"):
        save.unsloth_save_pretrained_gguf(model, str(out), tokenizer, quantization_method = "q4_k_m")
    assert sorted(p.name for p in out.iterdir()) == before
    assert not list(tmp_path.glob("export*/**/*.gguf*"))


def _skip_unless_packed_experts():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(
            reason = f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}"
        )
    if gp.gguf_expert_param_class() is None:
        pytest.skip(reason = "this unsloth_zoo cannot keep GGUF expert stacks packed")


def _dense_model_weights(model):
    out = {}
    for name, module in model.named_modules():
        if getattr(type(module), "_unsloth_gguf_packed_linear", False):
            out[name + ".weight"] = module.dequantize_weight(torch.float32)
    for name, param in model.named_parameters():
        if name.endswith(".weight_packed"):
            continue
        out[name] = (
            param.dequantize(torch.float32)
            if getattr(param, "packed_format", None) == "gguf"
            else param.detach().float()
        )
    return out


def test_expert_lora_factor_orientations_and_layouts(monkeypatch):
    """Covers both `_did_swap_in_out_features` values (PEFT 0.18 vs 0.19+)."""
    E, rows, cols, rank = 3, 64, 64, 4
    gen = torch.Generator().manual_seed(11)
    want_A = torch.randn(E, rank, cols, generator = gen)
    want_B = torch.randn(E, rows, rank, generator = gen)
    for packed_transposed in (False, True):
        for did_swap in (False, True):
            for b_layout in ("rank_major", "grouped_by_expert"):
                monkeypatch.setattr(sm, "_expert_lora_b_layout", lambda _l, _a, b = b_layout: b)
                need_transpose = packed_transposed == did_swap
                A_3d = want_B.transpose(1, 2) if need_transpose else want_A
                B_3d = want_A.transpose(1, 2) if need_transpose else want_B
                A_flat = A_3d.reshape(E * rank, A_3d.shape[-1]).contiguous()
                if b_layout == "grouped_by_expert":
                    B_flat = B_3d.permute(1, 0, 2).reshape(B_3d.shape[1], E * rank).contiguous()
                else:
                    B_flat = B_3d.permute(1, 2, 0).reshape(B_3d.shape[1], rank * E).contiguous()
                la = nn.Linear(A_flat.shape[1], A_flat.shape[0], bias = False)
                lb = nn.Linear(B_flat.shape[1], B_flat.shape[0], bias = False)
                la.weight.data.copy_(A_flat)
                lb.weight.data.copy_(B_flat)
                wrapper = type(
                    "W",
                    (),
                    {
                        "lora_A": {"a": la},
                        "lora_B": {"a": lb},
                        "scaling": {"a": 2.5},
                        "_did_swap_in_out_features": did_swap,
                    },
                )()
                packed = type("P", (), {"packed_transposed": packed_transposed})()
                factors, reason = sm._expert_lora_factors(
                    wrapper, packed, ["a"], E, rows, cols, row_slice = slice(16, 48)
                )
                assert factors is not None, reason
                got_A, got_B, scale = factors[0]
                assert scale == 2.5
                torch.testing.assert_close(got_A, want_A)
                torch.testing.assert_close(got_B, want_B[:, 16:48, :])


def _refused_after(text, layout, edits):
    assert sm._rope_mismatch(text, layout) is None
    for owner, key, value in edits:
        saved = dict(owner)
        owner[key] = value
        assert sm._rope_mismatch(text, layout) is not None, (key, value)
        owner.clear()
        owner.update(saved)
    assert sm._rope_mismatch(text, layout) is None


def test_each_changed_proportional_rope_parameter_is_refused(tmp_path):
    full = {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1e6}
    sliding = {"rope_type": "default", "rope_theta": 1e4}
    text = type("C", (), {"max_position_embeddings": 256, "global_head_dim": 64})
    text.rope_parameters = {"full_attention": full, "sliding_attention": sliding}
    (tmp_path / "freqs").write_bytes(np.array([1.0] * 8 + [1e30] * 24, np.float32).tobytes())
    table = {"name": "rope_freqs.weight", "type": 0, "ne": [32], "offset": 0}
    layout = {
        "path": tmp_path / "freqs",
        "data_start": 0,
        "tensors": [table],
        "values": {
            "general.architecture": "gemma4",
            "gemma4.context_length": 256,
            "gemma4.rope.freq_base": 1e6,
            "gemma4.rope.freq_base_swa": 1e4,
        },
    }
    edits = [(full, "factor", 2.0), (full, "partial_rotary_factor", 0.5), (full, "rope_theta", 1e5)]
    edits += [(full, "rope_type", kind) for kind in ("default", "linear", "yarn", "dynamic")]
    edits += [(sliding, "rope_theta", 1e5), (sliding, "rope_type", "linear")]
    edits += [(layout, "tensors", []), (layout["values"], "gemma4.rope.scaling.type", "linear")]
    _refused_after(text, layout, edits)


def test_each_changed_yarn_rope_parameter_is_refused():
    fields = {
        "max_position_embeddings": 1024,
        "rope_theta": 1e4,
        "compress_rope_theta": 1.6e5,
        "qk_rope_head_dim": 16,
        "rope_yarn_factor": 4.0,
        "rope_yarn_original_max_position_embeddings": 64,
        "rope_yarn_beta_fast": 32.0,
        "rope_yarn_beta_slow": 1.0,
    }

    class _Text:
        def __getattr__(self, name):
            if name in fields:
                return fields[name]
            raise AttributeError(name)

    a = "deepseek41"
    values = {
        "general.architecture": a,
        f"{a}.context_length": 1024,
        f"{a}.rope.freq_base": 1e4,
        f"{a}.attention.compress_rope_freq_base": 1.6e5,
        f"{a}.rope.dimension_count": 16,
        f"{a}.rope.scaling.factor": 4.0,
        f"{a}.rope.scaling.original_context_length": 64,
        f"{a}.rope.scaling.yarn_beta_fast": 32.0,
        f"{a}.rope.scaling.yarn_beta_slow": 1.0,
    }
    layout = {"values": values, "tensors": []}
    edits = [(fields, key, value * 2) for key, value in fields.items()]
    edits.append((fields, "rope_yarn_original_max_position_embeddings", 0))
    _refused_after(_Text(), layout, edits)
    del values[f"{a}.rope.scaling.yarn_beta_fast"], values[f"{a}.rope.scaling.yarn_beta_slow"]
    _refused_after(_Text(), layout, edits)


@pytest.mark.parametrize("ggml_type, dtype", [(1, torch.float16), (30, torch.bfloat16)])
def test_a_light_lora_on_a_16bit_layer_is_not_rounded_away(monkeypatch, ggml_type, dtype):
    import io

    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1024, 256, bias = False))
    base = (torch.randn(256, 1024) * 0.02).to(dtype)
    config = peft.LoraConfig(r = 4, target_modules = ["0"], init_lora_weights = False)
    layer = peft.get_peft_model(model, config).base_model.model[0]
    size = 1e-5 if dtype == torch.bfloat16 else 1e-6
    with torch.no_grad():
        layer.lora_B["default"].weight *= size / layer.get_delta_weight("default").std()
    delta = layer.get_delta_weight("default").detach()
    info = {"name": "output.weight", "type": ggml_type, "ne": [1024, 256], "offset": 0}
    source = base.view(torch.uint8).numpy().tobytes()

    def merged():
        out = io.BytesIO()
        with torch.no_grad():
            sm._write_merged_dense_linear_tensor(out, io.BytesIO(source), info, layer, ["default"])
        return out.getvalue()

    share = {}
    for mode in ("nearest", "auto"):
        monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
        whole = merged()
        got = torch.frombuffer(bytearray(whole), dtype = dtype).view(256, 1024).float()
        share[mode] = float(((got - base.float()) * delta).sum() / delta.square().sum())
    assert share["nearest"] < 0.5
    assert 0.9 < share["auto"] < 1.1
    monkeypatch.setattr(sm, "_MERGE_CHUNK_ELEMENTS", 7 * 1024)
    assert merged() == whole


def test_sampling_the_expert_rows_is_batched(monkeypatch):
    experts, rows, cols, rank = 8, 64, 256, 16
    gen = torch.Generator().manual_seed(0)
    codes = rq.quantize_rows(torch.randn(experts * rows, cols, generator = gen), 8)
    codes = codes.view(experts, rows, -1)
    factors = [
        (
            torch.randn(experts, rank, cols, generator = gen),
            torch.randn(experts, rows, rank, generator = gen),
            s,
        )
        for s in (0.5, 2.0)
    ]
    info = {"name": "blk.0.ffn_down_exps.weight", "type": 8}
    deltas, sizes, bmm = [], [], torch.bmm
    monkeypatch.setattr(
        lora_rounding,
        "nearest_keeps_gguf",
        lambda _codes, _type, delta: deltas.append(delta) or True,
    )
    monkeypatch.setattr(torch, "bmm", lambda b, a: sizes.append(a.numel()) or bmm(b, a))
    for limit in (sm._MERGE_CHUNK_ELEMENTS, 10 * rank * cols):
        monkeypatch.setattr(sm, "_MERGE_CHUNK_ELEMENTS", limit)
        sizes.clear()
        sm._expert_rounds_by_chance(
            codes, 0, rows, codes.shape[-1], info, factors, torch.device("cpu")
        )
        assert max(sizes) <= limit
    assert len(sizes) > len(factors)
    torch.testing.assert_close(deltas[0], deltas[1], rtol = 0, atol = 1e-5)


def _assert_keeps_the_lora(got, want, plain):
    # Median over the tokens: requantizing can tip a top-k choice and send one token to another expert.
    error, effect = ((a - want).abs().amax(-1).median() for a in (got, plain))
    assert float(error) < 0.2 * float(effect)


def _wrap_packed_moe_peft(
    base,
    tok,
    target_modules,
    target_parameters,
    r = 4,
    lora_alpha = 16,
):
    peft = pytest.importorskip("peft")
    save = pytest.importorskip("unsloth.save")
    from unsloth.models.grouped_linear_lora import (
        grouped_linear_classes,
        register_grouped_linear_lora,
    )

    lora_cfg = peft.LoraConfig(
        r = r,
        lora_alpha = lora_alpha,
        target_modules = list(target_modules),
        target_parameters = list(target_parameters),
    )
    if grouped_linear_classes(base):
        register_grouped_linear_lora(lora_cfg, base)
    model = peft.get_peft_model(base, lora_cfg)
    save.patch_saving_functions(model)
    return model


def test_moe_param_wrapper_stream_merge_ud_lowbit_and_rounding(tmp_path, monkeypatch):
    _skip_unless_packed_experts()
    gguf = pytest.importorskip("gguf")
    from transformers import AutoModelForCausalLM

    from tests import test_gguf_packed_moe_export as tmoe

    qdir = tmp_path / "qwen35moe"
    qdir.mkdir()
    qpath = qdir / "tiny.gguf"
    orig_writer = gguf.GGUFWriter

    class _UDIQ3Writer(orig_writer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_file_type(23)

    monkeypatch.setattr(gguf, "GGUFWriter", _UDIQ3Writer)
    tmoe._write_qwen35moe_gguf(qpath)
    monkeypatch.setattr(gguf, "GGUFWriter", orig_writer)

    with gp.gguf_packed_load():
        base = AutoModelForCausalLM.from_pretrained(
            str(qdir),
            gguf_file = qpath.name,
            dtype = torch.float32,
            quantization_config = gp.gguf_packed_quantization_config(),
        )
    tok = _Tokenizer([f"t{i}" for i in range(tmoe._C["vocab"])])
    tok.save_pretrained = lambda *_a, **_kw: ()
    model = _wrap_packed_moe_peft(
        base,
        tok,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    tmoe._randomize_lora(model)
    model.eval()

    plan, reason = sm.plan_stream_merge(model, tok, "iq3_xxs")
    assert plan is not None, reason
    expert_targets = [info["name"] for info, *_ in plan["targets"] if "_exps." in info["name"]]
    assert len(expert_targets) == 3 * tmoe._C["layers"]

    monkeypatch.setattr(
        gp, "write_gguf_dense_base", lambda *_a, **_kw: pytest.fail("fell back to 16-bit base")
    )
    out_dir = tmp_path / "out_ud"
    saved = model.save_pretrained_gguf(str(out_dir), tok, quantization_method = "iq3_xxs")
    merged_file = os.fspath((saved["gguf_files"] if isinstance(saved, dict) else saved)[0])
    assert os.path.isfile(merged_file)
    reloaded = AutoModelForCausalLM.from_pretrained(
        os.path.dirname(merged_file), gguf_file = os.path.basename(merged_file), dtype = torch.float32
    ).eval()
    ids = torch.randint(0, tmoe._C["vocab"], (1, 10), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        got = reloaded(input_ids = ids).logits
        want = model(input_ids = ids).logits
        with model.disable_adapter():
            plain = model(input_ids = ids).logits
    assert float((want - plain).abs().max()) > 1e-2
    _assert_keeps_the_lora(got, want, plain)

    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = gen) * 2e-4)
    exp_target = next(t for t in plan["targets"] if t[0]["name"] == "blk.0.ffn_down_exps.weight")
    exp_info, _, exp_layer, exp_adapters = exp_target
    exp_packed = exp_layer.get_base_layer()._parameters[exp_layer.parameter_name]
    E, N_total, cols = exp_packed.packed_dims()
    lo, hi = exp_info["expert_slice"]
    factors, _ = sm._expert_lora_factors(
        exp_layer, exp_packed, exp_adapters, E, N_total, cols, row_slice = slice(lo, hi)
    )
    codes = exp_packed.as_subclass(torch.Tensor)
    row_bytes = sm._tensor_nbytes(exp_info) // (E * (hi - lo))
    assert sm._expert_rounds_by_chance(
        codes, lo, hi - lo, row_bytes, exp_info, factors, codes.device
    )
    small_out = tmp_path / "small_merged.gguf"
    sm.write_stream_merged_gguf(plan, small_out)
    _, orig_tensors = _tensors(qpath)
    _, small_tensors = _tensors(small_out)
    assert not np.array_equal(
        np.asarray(small_tensors["blk.0.ffn_down_exps.weight"].data),
        np.asarray(orig_tensors["blk.0.ffn_down_exps.weight"].data),
    )

    exp_mod = model.get_base_model().model.layers[0].mlp.experts.get_base_layer()
    exp_mod.down_proj.packed_scales = torch.ones(tmoe._C["experts"], dtype = torch.float32)
    declined, why = sm.plan_stream_merge(model, tok, "iq3_xxs")
    assert declined is None and "weight scale" in why
    exp_mod.down_proj.packed_scales = torch.empty(0, dtype = torch.float32)


def test_gemma4_moe_and_qwen4exp_mixed_halves_stream_merge(tmp_path):
    _skip_unless_packed_experts()
    gguf = pytest.importorskip("gguf")
    import numpy as np
    from transformers import AutoModelForCausalLM

    from tests import test_gguf_packed_gemma4 as tg4
    from tests import test_gguf_packed_qwen4exp as tq4e

    tg4._skip_unless_supported()
    gdir = tmp_path / "gemma4"
    gdir.mkdir()
    gcfg, _, gtensors = tg4._build("moe")
    for key, (kind, data) in list(gtensors.items()):
        if kind == "Q5_1":
            E, R, _ = data.shape
            val = (
                torch.randn(E * R, tg4._HIDDEN, generator = torch.Generator().manual_seed(42)) * 0.05
            )
            blocks = gguf.quants.quantize(val.numpy(), gguf.GGMLQuantizationType.Q8_0)
            p8 = (
                torch.from_numpy(np.ascontiguousarray(blocks))
                .view(torch.uint8)
                .view(E, R, -1)
                .contiguous()
            )
            gtensors[key] = ("Q8_0", p8)
    gkv = tg4._metadata(gcfg, "moe")
    gkv["general.file_type"] = ("u32", 15)
    gpath = tg4._write(gdir / "gemma4.gguf", gkv, gtensors)
    gm = tg4._gguf_load(gpath)
    gtok = _Tokenizer([f"<t{i}>" for i in range(tg4._VOCAB)])
    gtok.bos_token_id, gtok.eos_token_id, gtok.pad_token_id = (
        gcfg.bos_token_id,
        gcfg.eos_token_id,
        gcfg.pad_token_id,
    )
    gtok.save_pretrained = lambda *_a, **_kw: ()
    gpeft = _wrap_packed_moe_peft(
        gm,
        gtok,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        target_parameters = ["experts.gate_up_proj", "experts.down_proj"],
    )
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, param in gpeft.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = gen) * 0.04)
    gpeft.eval()
    gsaved = gpeft.save_pretrained_gguf(str(tmp_path / "g_out"), gtok, quantization_method = "q4_k_m")
    gmerged = os.fspath((gsaved["gguf_files"] if isinstance(gsaved, dict) else gsaved)[0])
    greloaded = tg4._gguf_load(gmerged)
    gids = tg4._ids()[:1, :12]
    with torch.no_grad():
        got = greloaded(input_ids = gids).logits
        want = gpeft(input_ids = gids).logits
        with gpeft.disable_adapter():
            plain = gpeft(input_ids = gids).logits
    _assert_keeps_the_lora(got, want, plain)

    tq4e._skip_unless_supported()
    q4dir = tmp_path / "qwen4exp"
    q4dir.mkdir()
    q4cfg, q4model, _, q4tensors = tq4e._build()
    for key, (kind, data) in list(q4tensors.items()):
        if kind == "IQ2_XXS":
            E, R, _ = data.shape
            val = (
                torch.randn(E * R, tq4e._HIDDEN, generator = torch.Generator().manual_seed(77)) * 0.05
            )
            p5 = rq.quantize_rows(val, 13).view(E, R, -1).contiguous()
            q4tensors[key] = ("Q5_K", p5)
    q4kv, _ = tq4e._metadata(q4cfg, q4model)
    q4kv["general.file_type"] = ("u32", 17)
    q4path = q4dir / "q4e.gguf"
    writer = gguf.GGUFWriter(str(q4path), "qwen4exp")
    T = gguf.GGUFValueType
    for key, (kind, value) in q4kv.items():
        if key == "general.architecture":
            continue
        if kind == "u32":
            writer.add_uint32(key, int(value))
        elif kind == "f32":
            writer.add_float32(key, float(value))
        elif kind == "str":
            writer.add_string(key, value)
        elif kind == "astr":
            writer.add_array(key, list(value))
        else:
            writer.add_key_value(
                key, list(value), T.ARRAY, {"ai32": T.INT32, "au64": T.UINT64}[kind]
            )
    for name, (kind, data) in q4tensors.items():
        raw = data.view(torch.uint8) if kind == "BF16" else data
        writer.add_tensor(name, raw.numpy(), raw_dtype = gguf.GGMLQuantizationType(tq4e._TYPES[kind]))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with gp.gguf_packed_load():
        q4m = AutoModelForCausalLM.from_pretrained(
            str(q4dir),
            gguf_file = q4path.name,
            dtype = torch.float32,
            quantization_config = gp.gguf_packed_quantization_config(),
        ).eval()
    assert gp._type_halves(q4m.model.layers[0].mlp.experts.gate_up_proj.ggml_type) == (13, 8)
    q4tok = _Tokenizer([f"<t{i}>" for i in range(tq4e._VOCAB)])
    q4tok.bos_token_id, q4tok.eos_token_id, q4tok.pad_token_id = 0, tq4e._EOS, 2
    q4tok.save_pretrained = lambda *_a, **_kw: ()
    q4peft = _wrap_packed_moe_peft(
        q4m,
        q4tok,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "out_proj",
            "key_proj",
            "value_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    gen = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for name, param in q4peft.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = gen) * 0.04)
    q4peft.eval()
    q4saved = q4peft.save_pretrained_gguf(
        str(tmp_path / "q4_out"), q4tok, quantization_method = "q5_k_m"
    )
    q4merged = os.fspath((q4saved["gguf_files"] if isinstance(q4saved, dict) else q4saved)[0])
    with gp.gguf_packed_load():
        q4reloaded = AutoModelForCausalLM.from_pretrained(
            os.path.dirname(q4merged),
            gguf_file = os.path.basename(q4merged),
            dtype = torch.float32,
            quantization_config = gp.gguf_packed_quantization_config(),
        ).eval()
    q4ids = torch.randint(3, tq4e._VOCAB, (1, 12), generator = torch.Generator().manual_seed(2))
    with torch.no_grad():
        got = q4reloaded(input_ids = q4ids).logits
        want = q4peft(input_ids = q4ids).logits
        with q4peft.disable_adapter():
            plain = q4peft(input_ids = q4ids).logits
    _assert_keeps_the_lora(got, want, plain)


def test_deepseek_v41_split_gguf_stream_merge(tmp_path, monkeypatch):
    _skip_unless_packed_experts()

    from tests import test_gguf_packed_deepseek_v41 as tdsv

    tdsv._skip_unless_supported()
    monkeypatch.setattr(tdsv, "_EXPERT_TYPES", ["Q5_K"] * len(tdsv._EXPERT_TYPES))
    orig_meta, orig_packed, orig_deq, orig_wone = (
        tdsv._metadata,
        tdsv._packed,
        tdsv._dequant,
        tdsv._write_one,
    )
    monkeypatch.setattr(
        tdsv,
        "_metadata",
        lambda cfg, primes, offsets: orig_meta(cfg, primes, offsets)
        | {"general.file_type": ("u32", 17)},
    )
    monkeypatch.setattr(
        tdsv,
        "_packed",
        lambda kind, rows, cols, seed: orig_packed(
            "Q6_K" if kind in ("IQ1_S", "IQ2_XXS") else kind, rows, cols, seed
        ),
    )
    monkeypatch.setattr(
        tdsv,
        "_dequant",
        lambda kind, packed, shape: orig_deq(
            "Q6_K" if kind in ("IQ1_S", "IQ2_XXS") else kind, packed, shape
        ),
    )
    monkeypatch.setattr(
        tdsv,
        "_write_one",
        lambda path, kv, tensors, shard, count, total: orig_wone(
            path,
            kv,
            {
                k: ("Q6_K" if v[0] in ("IQ1_S", "IQ2_XXS") else v[0], v[1], v[2])
                for k, v in tensors.items()
            },
            shard,
            count,
            total,
        ),
    )
    ddir = tmp_path / "dsv41"
    ddir.mkdir()
    paths, _, _, _ = tdsv._build(ddir)
    dm = tdsv._gguf_load(paths)
    dtok = _Tokenizer([f"<t{i}>" for i in range(tdsv._VOCAB)])
    dtok.bos_token_id, dtok.eos_token_id, dtok.pad_token_id = 0, 1, 2
    dtok.save_pretrained = lambda *_a, **_kw: ()
    dpeft = _wrap_packed_moe_peft(
        dm,
        dtok,
        target_modules = dm.unsloth_lora_target_modules(None),
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, param in dpeft.named_parameters():
            if "lora_" in name:
                param.copy_(torch.randn(param.shape, generator = gen) * 0.015)
    dpeft.eval()
    dsaved = dpeft.save_pretrained_gguf(str(tmp_path / "d_out"), dtok, quantization_method = "q5_k_m")
    dmerged = os.fspath((dsaved["gguf_files"] if isinstance(dsaved, dict) else dsaved)[0])
    assert os.path.isfile(dmerged)
    dreloaded = tdsv._gguf_load([dmerged])
    oracle = dpeft.merge_and_unload().eval()
    got_w = _dense_model_weights(dreloaded)
    want_w = _dense_model_weights(oracle)
    assert set(got_w) == set(want_w)
    for key, expected in want_w.items():
        assert float((got_w[key] - expected).abs().max()) < 0.03, key
