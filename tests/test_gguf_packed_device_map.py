# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""`device_map = "unsloth"` / `"unsloth_balanced"` on a packed GGUF load sizes its layers at their GGUF bytes.

Rebuilt from the config, the planner sized every layer dense (a 7.76 GB UD-IQ1_S file as 48.6 GiB) and raised
DeviceMapInfeasible on two cards the packed model fits."""

import ast
import pathlib

import pytest
import torch

from unsloth.models import gguf_packed as gp
from unsloth.models import loader_utils
from tests.test_gguf_packed_offload_auto import (
    _HIDDEN,
    _LAYERS,
    _VOCAB,
    _layer_bytes_by_hand,
    _write_llama_gguf,
)

_MiB = 1024**2
# Each tiny layer is ~1.3 MiB packed and ~4.5 MiB dense: the dense model is ~37 MiB, the packed one ~12 MiB.
_PER_CARD = 12 * _MiB
_PLANNER_KWARGS = {"safety_bytes": 0, "rows_per_chunk": 1}


def _needs_packed_loading():
    if gp.gguf_packed_supported() is not None:
        pytest.skip(f"packed GGUF loading needs transformers >= {gp.GGUF_PACKED_MIN_TRANSFORMERS}")
    pytest.importorskip("unsloth_zoo.device_map_planner")


@pytest.fixture
def two_cards(monkeypatch):
    monkeypatch.setattr(loader_utils, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(loader_utils, "is_distributed", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (_PER_CARD, 16 * 1024**3))


def _gguf_folder(tmp_path):
    from transformers import AutoConfig
    _write_llama_gguf(tmp_path / "tiny.gguf")
    return str(tmp_path), AutoConfig.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf")


def test_dense_sizing_of_the_same_gguf_does_not_fit(tmp_path, two_cards):
    """The defect: planned from the config, the packed layers are charged dense."""
    _needs_packed_loading()
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible

    folder, config = _gguf_folder(tmp_path)
    with pytest.raises(DeviceMapInfeasible):
        loader_utils.resolve_unsloth_device_map(
            loader_utils.UNSLOTH_BALANCED_DEVICE_MAP,
            folder,
            planner_kwargs = dict(_PLANNER_KWARGS),
            planner_config = config,
            dtype = torch.bfloat16,
        )


def test_packed_gguf_plans_at_its_gguf_bytes(tmp_path, two_cards):
    _needs_packed_loading()
    folder, config = _gguf_folder(tmp_path)
    calls = []

    def inputs():
        calls.append(1)
        return gp.gguf_packed_planner_inputs(folder, "tiny.gguf", config, torch.bfloat16)

    device_map = loader_utils.resolve_unsloth_device_map(
        loader_utils.UNSLOTH_BALANCED_DEVICE_MAP,
        folder,
        planner_kwargs = dict(_PLANNER_KWARGS),
        planner_config = config,
        planner_inputs = inputs,
        dtype = torch.bfloat16,
    )
    assert calls == [1]
    assert isinstance(device_map, dict)
    assert set(device_map.values()) == {0, 1}
    # Every decoder layer is placed, at its GGUF bytes.
    model, sizes, dropped = inputs()
    assert dropped == []
    assert sizes.sized_layers == _LAYERS
    assert {f"model.layers.{i}" for i in range(_LAYERS)} <= set(device_map)
    from unsloth_zoo.device_map_planner import plan_device_map

    plan = plan_device_map(
        model, max_memory = {0: _PER_CARD, 1: _PER_CARD}, hf_quantizer = sizes, **_PLANNER_KWARGS
    )
    # Layers at their GGUF bytes; only the dequantized embedding and head (and norms) on top.
    packed_layers = _LAYERS * _layer_bytes_by_hand()
    assert (
        packed_layers
        <= plan.total_weight_bytes
        <= packed_layers + 5 * _VOCAB * _HIDDEN * 2 + 64 * 1024
    )


def test_packed_output_head_sizes_at_its_gguf_bytes(tmp_path, monkeypatch):
    """The fixture's untied Q8_0 head stays packed, so the planner charges its blocks, not the load dtype."""
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import ref

    folder, config = _gguf_folder(tmp_path)
    head_bytes = ref.row_bytes(ref.GGML_TYPE_IDS["Q8_0"], _HIDDEN) * _VOCAB
    monkeypatch.setattr(gp._gguf_packed_head(), "packed_output_head_enabled", lambda: True)
    _, sizes, _ = gp.gguf_packed_planner_inputs(folder, "tiny.gguf", config, torch.bfloat16)
    assert sizes.head_weight == "lm_head.weight"
    assert sizes.head_per_element * _VOCAB * _HIDDEN == pytest.approx(head_bytes)
    # The load decodes the head when packed heads are off: dense again.
    monkeypatch.setattr(gp._gguf_packed_head(), "packed_output_head_enabled", lambda: False)
    _, sizes, _ = gp.gguf_packed_planner_inputs(folder, "tiny.gguf", config, torch.bfloat16)
    assert sizes.head_weight is None


def test_no_split_override_keeps_decoder_layers_whole(tmp_path, two_cards):
    """An empty no_split override would let the planner cut a layer the sizes only know as a whole."""
    _needs_packed_loading()
    folder, config = _gguf_folder(tmp_path)
    device_map = loader_utils.resolve_unsloth_device_map(
        loader_utils.UNSLOTH_BALANCED_DEVICE_MAP,
        folder,
        planner_kwargs = dict(_PLANNER_KWARGS, no_split_module_classes = []),
        planner_config = config,
        planner_inputs = lambda: gp.gguf_packed_planner_inputs(
            folder, "tiny.gguf", config, torch.bfloat16
        ),
        dtype = torch.bfloat16,
    )
    assert isinstance(device_map, dict)
    assert not any(".layers." in key and key.count(".") > 2 for key in device_map), device_map


def test_unreadable_gguf_falls_back_instead_of_planning_dense(tmp_path, two_cards):
    _needs_packed_loading()
    folder, config = _gguf_folder(tmp_path)

    def inputs():
        return gp.gguf_packed_planner_inputs(folder, "missing.gguf", config, torch.bfloat16)

    device_map = loader_utils.resolve_unsloth_device_map(
        loader_utils.UNSLOTH_BALANCED_DEVICE_MAP,
        folder,
        planner_kwargs = dict(_PLANNER_KWARGS),
        planner_inputs = inputs,
        dtype = torch.bfloat16,
    )
    assert device_map == loader_utils._PLANNED_DEVICE_MAPS[loader_utils.UNSLOTH_BALANCED_DEVICE_MAP]


@pytest.mark.parametrize("module", ["vision.py", "llama.py"])
def test_loaders_hand_the_planner_the_packed_sizes(module):
    """Both loaders that call the planner pass the packed GGUF view; a load without it plans dense."""
    source = (pathlib.Path(gp.__file__).parent / module).read_text(encoding = "utf-8")
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "resolve_unsloth_device_map"
    ]
    assert calls
    for call in calls:
        keyword = next((k for k in call.keywords if k.arg == "planner_inputs"), None)
        assert keyword is not None, f"{module}: resolve_unsloth_device_map gets no planner_inputs"
        assert "gguf_packed_planner_inputs" in ast.unparse(keyword.value)


def test_quantized_input_embedding_reserves_its_packed_source(tmp_path):
    """The load decodes the Q8_0 `token_embd` on its card while the packed source is still resident: charge both."""
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import ref

    folder, config = _gguf_folder(tmp_path)
    packed = ref.row_bytes(ref.GGML_TYPE_IDS["Q8_0"], _HIDDEN) * _VOCAB
    model, sizes, _ = gp.gguf_packed_planner_inputs(folder, "tiny.gguf", config, torch.bfloat16)
    weight = model.get_input_embeddings().weight
    assert sizes.param_element_size(
        model, "model.embed_tokens.weight", weight
    ) * weight.numel() == (pytest.approx(_VOCAB * _HIDDEN * 2 + packed + 4 * _VOCAB * _HIDDEN))


def _meta_llama(folder, config):
    from unsloth_zoo.device_map_planner import build_meta_model

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        return build_meta_model(folder, config = config)[0]
    finally:
        torch.set_default_dtype(previous)


def test_layer_bytes_follow_the_module_that_receives_each_tensor(tmp_path):
    """Packed only where the load keeps blocks: a Linear subclass is decoded, a non-kept F32 tensor is cast."""
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import _SHAPES, _TYPES, ref

    folder, config = _gguf_folder(tmp_path)
    path = str(tmp_path / "tiny.gguf")
    model = _meta_llama(folder, config)
    by_header = gp.gguf_layer_bytes(path, config, torch.bfloat16)
    by_module = gp.gguf_layer_bytes(path, config, torch.bfloat16, model)
    # The F32 norms load as bf16.
    assert by_header[0] - by_module[0] == 2 * _HIDDEN * 2

    class GroupedLinear(torch.nn.Linear):
        pass

    o_proj = model.model.layers[0].self_attn.o_proj
    o_proj.__class__ = GroupedLinear
    rows, cols = _SHAPES["attn_output"]
    packed = ref.row_bytes(ref.GGML_TYPE_IDS[_TYPES["attn_output"]], cols) * rows
    decoded = gp.gguf_layer_bytes(path, config, torch.bfloat16, model)
    assert decoded[0] - by_module[0] == rows * cols * 2 - packed
    assert decoded[1] == by_module[1]


def test_decoded_head_reserves_its_packed_source(tmp_path, monkeypatch):
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import ref

    folder, config = _gguf_folder(tmp_path)
    packed = ref.row_bytes(ref.GGML_TYPE_IDS["Q8_0"], _HIDDEN) * _VOCAB
    monkeypatch.setattr(gp._gguf_packed_head(), "packed_output_head_enabled", lambda: False)
    model, sizes, _ = gp.gguf_packed_planner_inputs(folder, "tiny.gguf", config, torch.bfloat16)
    weight = model.get_output_embeddings().weight
    assert sizes.param_element_size(model, "lm_head.weight", weight) * weight.numel() == (
        pytest.approx(_VOCAB * _HIDDEN * 2 + packed + 4 * _VOCAB * _HIDDEN)
    )


def test_same_sized_input_tables_keep_their_own_packed_source():
    inputs = [
        ("model.embed_tokens.weight", 131072, 139264),
        ("model.embed_tokens_per_layer.weight", 131072, 90112),
    ]
    assert (
        gp._input_table_source_bytes(inputs, "model.language_model.embed_tokens", 131072) == 139264
    )
    assert (
        gp._input_table_source_bytes(inputs, "model.language_model.embed_tokens_per_layer", 131072)
        == 90112
    )
    # Unresolved names: the larger source, never the smaller.
    assert gp._input_table_source_bytes([(None, 8, 5), (None, 8, 7)], "model.embed", 8) == 7


def test_scale_folds_per_chunk_bit_identically():
    """The scale is folded into each float32 decode chunk: same values as the whole float32 table times the scale."""
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import _blocks, ref

    rows, cols = 96, 256
    packed = torch.from_numpy(_blocks("Q8_0", rows, cols, 7).copy())
    q8 = ref.GGML_TYPE_IDS["Q8_0"]
    scale = torch.tensor([0.37], dtype = torch.float32)
    whole = gp._dequantize_gguf_rows(packed, q8, rows, cols, torch.float32)
    expected = (whole * scale.reshape(())).to(torch.bfloat16)
    folded = gp._dequantize_gguf_rows(
        packed, q8, rows, cols, torch.bfloat16, chunk_elems = 5 * cols, scale = scale
    )
    assert folded.dtype == torch.bfloat16 and torch.equal(folded, expected)


def test_scaled_layer_weight_keeps_its_packed_source_charged(tmp_path, monkeypatch):
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import _SHAPES

    folder, config = _gguf_folder(tmp_path)
    path = str(tmp_path / "tiny.gguf")
    model = _meta_llama(folder, config)
    plain = gp.gguf_layer_bytes(path, config, torch.bfloat16, model)
    monkeypatch.setattr(gp, "_weight_scale_tensors", lambda header: {"blk.0.ffn_down.weight": None})
    scaled = gp.gguf_layer_bytes(path, config, torch.bfloat16, model)
    # Dense table on top of the packed source it is folded from.
    rows, cols = _SHAPES["ffn_down"]
    assert scaled[0] - plain[0] == rows * cols * 2
    assert scaled[1] == plain[1]


def test_reader_types_restore_after_the_last_overlapping_reader():
    import transformers.integrations.gguf.dequant as dequant_module

    before = dict(dequant_module.GGML_BLOCK)
    outer = gp._gguf_reader_types()
    outer.__enter__()
    with gp._gguf_reader_types():
        pass
    # The inner exit left the registry patched for the outer reader.
    assert set(gp._ref.GGML_BLOCK) - gp._UNPACKED_TYPES <= set(dequant_module.GGML_BLOCK)
    outer.__exit__(None, None, None)
    assert dict(dequant_module.GGML_BLOCK) == before


def test_per_layer_projection_norm_follows_its_embedding_table():
    prefix = "model.language_model."
    split = {
        prefix + "embed_tokens_per_layer": 1,
        prefix + "per_layer_model_projection": 0,
        prefix + "per_layer_projection_norm": 0,
        prefix + "layers.0": 0,
    }
    out = loader_utils._colocate_per_layer_inputs(dict(split))
    assert out[prefix + "per_layer_projection_norm"] == 1
    assert {k: v for k, v in out.items() if "norm" not in k} == {
        k: v for k, v in split.items() if "norm" not in k
    }
    # A model without per-layer inputs, and a string map, pass through.
    assert loader_utils._colocate_per_layer_inputs({"model.layers.0": 0, "lm_head": 1}) == {
        "model.layers.0": 0,
        "lm_head": 1,
    }
    assert loader_utils._colocate_per_layer_inputs("sequential") == "sequential"


def test_tensors_the_load_discards_cost_nothing(tmp_path):
    """Gemma 4's KV-shared layers have no k/v projections; the GGUF still carries them and the load drops them.
    Charged anyway, they refused a split the model fits."""
    _needs_packed_loading()
    from tests.test_gguf_packed_offload_auto import _SHAPES, _TYPES, ref
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_device_map

    folder, config = _gguf_folder(tmp_path)
    path = str(tmp_path / "tiny.gguf")
    model = _meta_llama(folder, config)
    charged = gp.gguf_layer_bytes(path, config, torch.bfloat16, model)
    shared = range(_LAYERS // 2, _LAYERS)
    for i in shared:
        del model.model.layers[i].self_attn.k_proj, model.model.layers[i].self_attn.v_proj
    held = gp.gguf_layer_bytes(path, config, torch.bfloat16, model)
    kv = sum(
        ref.row_bytes(ref.GGML_TYPE_IDS[_TYPES[n]], _SHAPES[n][1]) * _SHAPES[n][0]
        for n in ("attn_k", "attn_v")
    )
    assert all(charged[i] - held[i] == (kv if i in shared else 0) for i in range(_LAYERS))

    fits = plan_device_map(
        model,
        max_memory = {0: 1 << 40, 1: 1 << 40},
        hf_quantizer = gp.GgufPackedPlannerSizes(model, held, torch.bfloat16),
        **_PLANNER_KWARGS,
    ).total_weight_bytes
    budget = {0: fits // 2 + kv, 1: fits // 2 + kv}
    with pytest.raises(DeviceMapInfeasible):
        plan_device_map(
            model,
            max_memory = budget,
            hf_quantizer = gp.GgufPackedPlannerSizes(model, charged, torch.bfloat16),
            **_PLANNER_KWARGS,
        )
    plan = plan_device_map(
        model,
        max_memory = budget,
        hf_quantizer = gp.GgufPackedPlannerSizes(model, held, torch.bfloat16),
        **_PLANNER_KWARGS,
    )
    assert set(plan.device_map.values()) == {0, 1}
