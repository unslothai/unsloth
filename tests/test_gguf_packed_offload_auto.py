# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os

import numpy as np
import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

_HIDDEN, _HEADS, _KV, _HEAD_DIM, _FFN, _LAYERS, _VOCAB = 512, 4, 2, 128, 1024, 8, 512
_TYPES = {
    "attn_q": "Q4_0",
    "attn_k": "Q8_0",
    "attn_v": "Q8_0",
    "attn_output": "Q4_0",
    "ffn_gate": "Q4_0",
    "ffn_up": "Q4_0",
    "ffn_down": "Q6_K",
}
_SHAPES = {
    "attn_q": (_HEADS * _HEAD_DIM, _HIDDEN),
    "attn_k": (_KV * _HEAD_DIM, _HIDDEN),
    "attn_v": (_KV * _HEAD_DIM, _HIDDEN),
    "attn_output": (_HIDDEN, _HEADS * _HEAD_DIM),
    "ffn_gate": (_FFN, _HIDDEN),
    "ffn_up": (_FFN, _HIDDEN),
    "ffn_down": (_HIDDEN, _FFN),
}
_F16_FIELDS = {"Q4_0": (0,), "Q5_0": (0,), "Q8_0": (0,), "Q6_K": (208,)}


def _blocks(name, rows, cols, seed):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    scale = np.array([1e-3], dtype = np.float16).view(np.uint8)
    for offset in _F16_FIELDS[name]:
        raw[:, offset : offset + 2] = scale
    return raw.reshape(rows, ref.row_bytes(t, cols))


def _write_llama_gguf(
    path,
    types = None,
    scaled = (),
    norm_dtype = np.float32,
    scale = 1.0,
):
    types = {**_TYPES, **(types or {})}
    gguf = pytest.importorskip("gguf")
    arch = "llama"
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_uint32(f"{arch}.context_length", 256)
    writer.add_uint32(f"{arch}.embedding_length", _HIDDEN)
    writer.add_uint32(f"{arch}.block_count", _LAYERS)
    writer.add_uint32(f"{arch}.feed_forward_length", _FFN)
    writer.add_uint32(f"{arch}.rope.dimension_count", _HEAD_DIM)
    writer.add_uint32(f"{arch}.attention.head_count", _HEADS)
    writer.add_uint32(f"{arch}.attention.head_count_kv", _KV)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])
    rng = np.random.default_rng(0)

    def quantized(name, rows, cols, type_name, seed):
        t = getattr(gguf.GGMLQuantizationType, type_name)
        writer.add_tensor(name, _blocks(type_name, rows, cols, seed), raw_dtype = t)

    quantized("token_embd.weight", _VOCAB, _HIDDEN, "Q8_0", 1)
    quantized("output.weight", _VOCAB, _HIDDEN, "Q8_0", 2)
    writer.add_tensor(
        "output_norm.weight", (1 + 0.1 * rng.standard_normal(_HIDDEN)).astype(np.float32)
    )
    for layer in range(_LAYERS):
        for leaf, (rows, cols) in _SHAPES.items():
            quantized(f"blk.{layer}.{leaf}.weight", rows, cols, types[leaf], 10 * layer + len(leaf))
            if leaf in scaled:
                writer.add_tensor(f"blk.{layer}.{leaf}.scale", np.full(1, scale, dtype = np.float32))
        for norm in ("attn_norm", "ffn_norm"):
            writer.add_tensor(
                f"blk.{layer}.{norm}.weight",
                (1 + 0.1 * rng.standard_normal(_HIDDEN)).astype(norm_dtype),
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_tokenizer(folder):
    # The GGUF carries only a token list; loaders read the folder's tokenizer files first.
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({f"t{i}": i for i in range(_VOCAB)}, unk_token = "t0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "t0", pad_token = "t1", eos_token = "t2", bos_token = "t3"
    ).save_pretrained(str(folder))


def _layer_bytes_by_hand():
    per_layer = sum(
        ref.row_bytes(ref.GGML_TYPE_IDS[_TYPES[leaf]], cols) * rows
        for leaf, (rows, cols) in _SHAPES.items()
    )
    return per_layer + 2 * 4 * _HIDDEN  # two float32 norms


def _needs_packed_loading():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(
            reason = f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}"
        )
    pytest.importorskip("unsloth_zoo.device_map_planner")


def test_layer_bytes_come_from_the_gguf_header(tmp_path):
    _needs_packed_loading()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    sizes = gp.gguf_layer_bytes(str(tmp_path / "tiny.gguf"))
    assert sizes == {i: _layer_bytes_by_hand() for i in range(_LAYERS)}


def test_planner_sizes_each_layer_at_its_gguf_bytes(tmp_path):
    _needs_packed_loading()
    from transformers import AutoConfig
    from unsloth_zoo.block_swap import find_decoder_layers
    from unsloth_zoo.device_map_planner import _compute_module_sizes, _name_of_module

    _write_llama_gguf(tmp_path / "tiny.gguf")
    config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")
    kwargs = gp.gguf_packed_block_swap_plan_kwargs(
        str(tmp_path), "tiny.gguf", config, torch.bfloat16
    )
    model, sizer = kwargs["model"], kwargs["hf_quantizer"]
    assert sizer.sized_layers == _LAYERS
    packed = _compute_module_sizes(model, sizer)
    dense = _compute_module_sizes(model, None)
    layers = find_decoder_layers(model)
    assert len(layers) == _LAYERS
    for layer in layers:
        name = _name_of_module(model, layer)
        assert abs(packed[name] - _layer_bytes_by_hand()) <= 1
        assert dense[name] > 2.5 * packed[name]
    # Embeddings are dequantized at load, so they size at the load dtype, not as GGUF blocks.
    embed = model.get_input_embeddings()
    assert packed[_name_of_module(model, embed)] == _VOCAB * _HIDDEN * 2


def test_planner_needs_fewer_host_layers_than_dense_sizing(tmp_path):
    _needs_packed_loading()
    from transformers import AutoConfig
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap

    _write_llama_gguf(tmp_path / "tiny.gguf")
    config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")
    kwargs = gp.gguf_packed_block_swap_plan_kwargs(
        str(tmp_path), "tiny.gguf", config, torch.bfloat16
    )
    budget = _budget_for_some_swaps(kwargs)

    def plan(**extra):
        try:
            return plan_block_swap(
                str(tmp_path),
                max_memory = {0: budget},
                seq_len = 64,
                reserve_bytes = 0,
                placement = "spread",
                **extra,
            ).layers
        except DeviceMapInfeasible:
            return _LAYERS

    packed = plan(**kwargs)
    dense = plan(model = kwargs["model"])
    assert 0 < packed < _LAYERS - 1
    assert dense > packed


@pytest.fixture
def discrete_gpu(monkeypatch):
    """Offload at load refuses an APU by design; the swap mechanics are the same, so treat it as discrete."""
    from unsloth.models._uma_safetensors import is_integrated_unified_memory_gpu

    monkeypatch.setenv("UNSLOTH_FORCE_UMA", "0")
    is_integrated_unified_memory_gpu.cache_clear()
    yield
    is_integrated_unified_memory_gpu.cache_clear()


def _budget_for_some_swaps(kwargs):
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap
    for budget in range(1 << 20, 64 << 20, 1 << 18):
        try:
            layers = plan_block_swap(
                None,
                max_memory = {0: budget},
                seq_len = 64,
                reserve_bytes = 0,
                placement = "spread",
                **kwargs,
            ).layers
        except DeviceMapInfeasible:
            continue
        if 2 <= layers <= _LAYERS - 3:
            return budget
    raise AssertionError("no budget gives a partial plan")


@pytest.mark.skipif(not has_real_cuda(), reason = "gguf_packed loads need a CUDA GPU")
def test_auto_offload_loads_the_planned_layers_to_host_and_trains(tmp_path, discrete_gpu):
    _needs_packed_loading()
    from transformers import AutoConfig
    from unsloth import FastModel
    from unsloth_zoo.block_swap import find_decoder_layers

    _write_llama_gguf(tmp_path / "tiny.gguf")
    _write_tokenizer(tmp_path)
    config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")
    budget = _budget_for_some_swaps(
        gp.gguf_packed_block_swap_plan_kwargs(str(tmp_path), "tiny.gguf", config, torch.bfloat16)
    )
    planner = {"max_memory": {0: budget}, "reserve_bytes": 0}

    def train(offload_layers):
        model, _ = FastModel.from_pretrained(
            str(tmp_path),
            gguf_file = "tiny.gguf",
            gguf_packed = True,
            max_seq_length = 64,
            dtype = torch.bfloat16,
            offload_layers = offload_layers,
            offload_embedding = False,
            device_map_planner_kwargs = planner,
        )
        swap = getattr(find_decoder_layers(model), "_unsloth_block_swap", None)
        swapped = sorted(swap.indices) if swap is not None else []
        model = FastModel.get_peft_model(
            model,
            r = 8,
            lora_alpha = 16,
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            use_gradient_checkpointing = "unsloth",
            random_state = 3407,
        )
        torch.manual_seed(0)
        ids = torch.randint(0, _VOCAB, (2, 64), device = "cuda")
        losses = []
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(trainable, lr = 1e-2)
        for _ in range(2):
            loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(loss.item())
        del model, opt
        torch.cuda.empty_cache()
        return swapped, losses

    swapped, losses = train("auto")
    assert 2 <= len(swapped) <= _LAYERS - 3, swapped
    assert all(0 <= layer < _LAYERS for layer in swapped)
    explicit, reference = train(len(swapped))
    assert explicit == swapped
    assert losses == pytest.approx(reference, rel = 1e-5)


@pytest.mark.skipif(not has_real_cuda(), reason = "gguf_packed loads need a CUDA GPU")
@pytest.mark.parametrize("offload_layers", [3, "auto"])
def test_fast_language_model_offloads_a_packed_llama_gguf(tmp_path, offload_layers, discrete_gpu):
    _needs_packed_loading()
    from transformers import AutoConfig
    from unsloth import FastLanguageModel
    from unsloth_zoo.block_swap import find_decoder_layers

    _write_llama_gguf(tmp_path / "tiny.gguf")
    _write_tokenizer(tmp_path)
    planner = None
    if offload_layers == "auto":
        config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")
        budget = _budget_for_some_swaps(
            gp.gguf_packed_block_swap_plan_kwargs(
                str(tmp_path), "tiny.gguf", config, torch.bfloat16
            )
        )
        planner = {"max_memory": {0: budget}, "reserve_bytes": 0}
    model, _ = FastLanguageModel.from_pretrained(
        str(tmp_path),
        gguf_file = "tiny.gguf",
        gguf_packed = True,
        max_seq_length = 64,
        dtype = torch.bfloat16,
        offload_layers = offload_layers,
        offload_embedding = False,
        device_map_planner_kwargs = planner,
    )
    swap = getattr(find_decoder_layers(model), "_unsloth_block_swap", None)
    assert swap is not None
    if offload_layers == 3:
        assert len(swap.indices) == 3
    else:
        assert 2 <= len(swap.indices) <= _LAYERS - 3
    assert any(type(m).__name__ == "UnslothGGUFLinear" for m in model.modules())
    with torch.no_grad():
        ids = torch.randint(0, _VOCAB, (1, 16), device = "cuda")
        assert torch.isfinite(model(input_ids = ids).logits).all()


def _write_qwen3moe_gguf(path, up_types):
    gguf = pytest.importorskip("gguf")
    arch, hidden, experts, expert_ffn = "qwen3moe", 256, 4, 256
    writer = gguf.GGUFWriter(str(path), arch)
    for key, value in {
        "context_length": 256,
        "embedding_length": hidden,
        "block_count": len(up_types),
        "feed_forward_length": 512,
        "expert_feed_forward_length": expert_ffn,
        "expert_count": experts,
        "expert_used_count": 2,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": 128,
        "attention.value_length": 128,
    }.items():
        writer.add_uint32(f"{arch}.{key}", value)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32(f"{arch}.rope.freq_base", 10000.0)
    writer.add_string("tokenizer.ggml.model", "llama")
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(_VOCAB)])

    def quantized(
        name,
        rows,
        cols,
        type_name,
        n = 1,
    ):
        t = getattr(gguf.GGMLQuantizationType, type_name)
        block = _blocks(type_name, n * rows, cols, 0)
        writer.add_tensor(name, block.reshape(n, rows, -1) if n > 1 else block, raw_dtype = t)

    norm = np.ones(hidden, dtype = np.float32)
    quantized("token_embd.weight", _VOCAB, hidden, "Q8_0")
    quantized("output.weight", _VOCAB, hidden, "Q8_0")
    writer.add_tensor("output_norm.weight", norm)
    for i, up in enumerate(up_types):
        p = f"blk.{i}."
        quantized(p + "attn_q.weight", 256, hidden, "Q8_0")
        quantized(p + "attn_k.weight", 128, hidden, "Q8_0")
        quantized(p + "attn_v.weight", 128, hidden, "Q8_0")
        quantized(p + "attn_output.weight", hidden, 256, "Q8_0")
        for leaf in ("attn_norm", "ffn_norm"):
            writer.add_tensor(p + leaf + ".weight", norm)
        for leaf in ("attn_q_norm", "attn_k_norm"):
            writer.add_tensor(p + leaf + ".weight", norm[:128])
        writer.add_tensor(p + "ffn_gate_inp.weight", np.zeros((experts, hidden), dtype = np.float32))
        quantized(p + "ffn_gate_exps.weight", expert_ffn, hidden, "Q4_0", experts)
        quantized(p + "ffn_up_exps.weight", expert_ffn, hidden, up, experts)
        quantized(p + "ffn_down_exps.weight", hidden, expert_ffn, "Q8_0", experts)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("packs", [True, False], ids = ["packed", "old_zoo"])
def test_mixed_type_merged_experts_size_as_held(tmp_path, monkeypatch, packs):
    # gate_exps + up_exps merge into gate_up_proj: two types are padded to the wider rows, or dequantized without a
    # packed expert class.
    _needs_packed_loading()
    if not packs:
        monkeypatch.setattr(gp, "gguf_expert_param_class", lambda: None)
    elif gp.gguf_expert_param_class() is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    from transformers import AutoConfig
    from transformers.integrations.gguf.reader import GgufHeader

    _write_qwen3moe_gguf(tmp_path / "moe.gguf", ["Q8_0", "Q4_0"])
    path = str(tmp_path / "moe.gguf")
    config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "moe.gguf")
    merged = [
        info
        for info in GgufHeader.from_file(path).tensors
        if info.name in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight")
    ]
    raw = gp.gguf_layer_bytes(path)
    sized = gp.gguf_layer_bytes(path, config, torch.bfloat16)
    packed = sum(info.nbytes for info in merged)
    dense = sum(2 * int(np.prod(info.shape)) for info in merged)
    padded = 2 * max(info.nbytes for info in merged)
    assert sized[0] == raw[0] - packed + (padded if packs else dense)
    assert sized[1] == raw[1]


def test_layer_bytes_read_every_type_the_packed_load_reads(tmp_path):
    # transformers' reader lacks Q5_0 until the packed load registers it; sizing must not decline such files.
    _needs_packed_loading()
    _write_llama_gguf(tmp_path / "q5.gguf", types = {"ffn_up": "Q5_0"})
    sizes = gp.gguf_layer_bytes(str(tmp_path / "q5.gguf"))
    up_rows, up_cols = _SHAPES["ffn_up"]
    delta = up_rows * (
        ref.row_bytes(ref.GGML_TYPE_IDS["Q5_0"], up_cols)
        - ref.row_bytes(ref.GGML_TYPE_IDS["Q4_0"], up_cols)
    )
    assert sizes == {i: _layer_bytes_by_hand() + delta for i in range(_LAYERS)}


def test_scaled_weights_size_as_dequantized(tmp_path):
    # The packed load folds a 2-D weight's .scale into a dense copy of it.
    _needs_packed_loading()
    _write_llama_gguf(tmp_path / "scaled.gguf", scaled = ("attn_q",))
    sizes = gp.gguf_layer_bytes(str(tmp_path / "scaled.gguf"), dtype = torch.bfloat16)
    rows, cols = _SHAPES["attn_q"]
    packed = rows * ref.row_bytes(ref.GGML_TYPE_IDS[_TYPES["attn_q"]], cols)
    expected = _layer_bytes_by_hand() - packed + 2 * rows * cols + 4
    assert sizes == {i: expected for i in range(_LAYERS)}


def test_unpacked_tensors_size_at_the_load_dtype(tmp_path):
    # F16 norms are cast to the load dtype: 4 bytes per element in a float32 load.
    _needs_packed_loading()
    _write_llama_gguf(tmp_path / "f16.gguf", norm_dtype = np.float16)
    path = str(tmp_path / "f16.gguf")
    assert gp.gguf_layer_bytes(path, dtype = torch.float32) == {
        i: _layer_bytes_by_hand() for i in range(_LAYERS)
    }
    assert gp.gguf_layer_bytes(path, dtype = torch.bfloat16) == {
        i: _layer_bytes_by_hand() - 2 * 2 * _HIDDEN for i in range(_LAYERS)
    }


@pytest.mark.skipif(not has_real_cuda(), reason = "gguf_packed loads need a CUDA GPU")
def test_offloaded_packed_gguf_trains_with_the_llama_paths_padding(tmp_path, discrete_gpu):
    # Compare each route to its own right-padded loss: left padding shifts the loss, and the routes' kernels differ.
    _needs_packed_loading()
    from unsloth import FastLanguageModel

    _write_llama_gguf(tmp_path / "tiny.gguf")
    _write_tokenizer(tmp_path)
    texts = ["t5 t6 t7 t8 t9 t10 t11 t12 t13 t14", "t20 t21 t22"]

    def loss(model, batch):
        batch = batch.to("cuda")
        labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        with torch.no_grad():
            return model(**batch, labels = labels).loss.item()

    def run(**kwargs):
        model, tokenizer = FastLanguageModel.from_pretrained(
            str(tmp_path),
            gguf_file = "tiny.gguf",
            gguf_packed = True,
            max_seq_length = 64,
            dtype = torch.bfloat16,
            offload_embedding = False,
            **kwargs,
        )
        model = FastLanguageModel.get_peft_model(
            model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"], random_state = 3407
        )
        side = tokenizer.padding_side
        trained = loss(model, tokenizer(texts, padding = True, return_tensors = "pt"))
        right = loss(
            model, tokenizer(texts, padding = True, padding_side = "right", return_tensors = "pt")
        )
        del model
        torch.cuda.empty_cache()
        return side, trained, right

    plain_side, plain_loss, plain_right = run()
    offload_side, offload_loss, offload_right = run(offload_layers = 3)
    assert plain_loss == pytest.approx(plain_right, rel = 1e-5)
    assert offload_loss == pytest.approx(offload_right, rel = 1e-5)
    assert plain_side == "right"
    assert offload_side == plain_side


def test_plan_kwargs_carry_the_host_budget(tmp_path, monkeypatch):
    """Packed loads without a disk tier (UNSLOTH_GGUF_OFFLOAD_DISK=0) size the swapped layers against host RAM at plan
    time: a count host RAM cannot hold is refused before any weight loads, not halfway through the load."""
    _needs_packed_loading()
    monkeypatch.setenv("UNSLOTH_GGUF_OFFLOAD_DISK", "0")
    block_swap = pytest.importorskip("unsloth_zoo.block_swap")
    if not hasattr(block_swap, "host_offload_budget_bytes"):
        pytest.skip(
            reason = "this unsloth_zoo has no host_offload_budget_bytes (needs unsloth-zoo#3314)"
        )
    from transformers import AutoConfig
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap

    _write_llama_gguf(tmp_path / "tiny.gguf")
    config = AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")
    monkeypatch.setattr(block_swap, "host_offload_budget_bytes", lambda: 12345)
    kwargs = gp.gguf_packed_block_swap_plan_kwargs(
        str(tmp_path), "tiny.gguf", config, torch.bfloat16
    )
    assert kwargs["max_host_bytes"] == 12345
    budget = _budget_for_some_swaps({k: v for k, v in kwargs.items() if k != "max_host_bytes"})
    with pytest.raises(DeviceMapInfeasible, match = "host RAM is available"):
        plan_block_swap(
            str(tmp_path),
            max_memory = {0: budget},
            seq_len = 64,
            reserve_bytes = 0,
            placement = "spread",
            **kwargs,
        )
    kwargs["max_host_bytes"] = 1 << 40
    assert (
        plan_block_swap(
            str(tmp_path),
            max_memory = {0: budget},
            seq_len = 64,
            reserve_bytes = 0,
            placement = "spread",
            **kwargs,
        ).layers
        > 0
    )
