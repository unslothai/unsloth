# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import hashlib
import os

import numpy as np
import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp
from unsloth.models import gguf_requant as rq
from unsloth.models import gguf_stream_merge as sm

# llama.cpp ggml_quantize_chunk sha256s (CPU build, no imatrix) for `_golden_input()`.
_GGML_GOLDEN = {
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


@pytest.mark.parametrize("ggml_type,limit", ((8, 0.01), (14, 0.03), (13, 0.06), (12, 0.12)))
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
    return rq.quantize_rows(weight, ref.GGML_TYPE_IDS[type_name])


def _write_gguf(
    path,
    file_type = 15,
    zero_q = False,
    add_bos = None,
    merges = None,
    keep = None,
    shard = None,
):
    gguf = pytest.importorskip("gguf")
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
            quantized(
                f"blk.{layer}.{leaf}.weight", rows, cols, _TYPES[leaf], 10 * layer + len(leaf)
            )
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
        total = 3 + _LAYERS * 9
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


def test_stream_merge_copies_untouched_tensors_and_merges_the_rest(tmp_path):
    from transformers import AutoModelForCausalLM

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

    # Read back by transformers, which undoes llama.cpp's q / k row order.
    dense = AutoModelForCausalLM.from_pretrained(
        out.parent, gguf_file = out.name, dtype = torch.float32, attn_implementation = "eager"
    )
    weights = dense.state_dict()
    for name, layer in sm._lora_layers(model):
        base = layer.get_base_layer()
        expected = base.dequantize_weight(torch.float32) + sm._lora_delta(
            layer, list(layer.active_adapters), "cpu"
        )
        blocks = rq.quantize_rows(expected, base.ggml_type)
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
    # Follows the LoRA model, not the base: requantization error is far below the LoRA change.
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
    # Rewritten in place at the same size: the copied, unchecked tensors could differ from what was loaded.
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
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    bound.add(node.id)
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
    # A float32 `B @ A` over 3 rows and over all rows may take different BLAS kernels and sum the
    # rank in a different order (MKL's AVX2 path does), and one ulp can move a quantized byte.
    # On multiples of 2**-8 every product and every rank-4 sum is exact in float32, so any order
    # gives the same bits and a byte that differs can only be a row the chunking misplaced.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                parameter.copy_((parameter * 256).round() / 256)
    assert any(bool(p.abs().sum()) for n, p in model.named_parameters() if "lora_B" in n)
    plan, _ = sm.plan_stream_merge(model, None, "q4_k_m")
    calls = []
    delta = sm._lora_delta
    monkeypatch.setattr(sm, "_lora_delta", lambda *a, **k: calls.append(1) or delta(*a, **k))
    whole = _write(plan, tmp_path / "whole.gguf")
    whole_calls = len(calls)
    monkeypatch.setattr(sm, "_MERGE_CHUNK_ELEMENTS", 3 * _HIDDEN)
    assert _write(plan, tmp_path / "chunked.gguf") == whole
    assert len(calls) - whole_calls > whole_calls, "the small chunk did not split any tensor"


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


@pytest.mark.parametrize("method", ("crc32", "sums"))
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
    method, (columns, rows) = sm._tensor_fingerprint(weight, torch.bfloat16, "sums")
    bits = weight.view(torch.int16).to(torch.int64)
    assert torch.equal(columns, bits.sum(0)) and torch.equal(rows, bits.sum(1))
