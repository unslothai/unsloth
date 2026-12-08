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
        <= packed_layers + 2 * _VOCAB * _HIDDEN * 2 + 64 * 1024
    )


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
    source = (pathlib.Path(gp.__file__).parent / module).read_text()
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
