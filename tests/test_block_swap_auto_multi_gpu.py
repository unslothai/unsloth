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

import ast
import importlib
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(HERE, "unsloth", "models")
LOADER_UTILS = os.path.join(MODELS, "loader_utils.py")
VISION = os.path.join(MODELS, "vision.py")
_FAKE_PKG = "_block_swap_auto_multi_gpu_pkg"
_GiB = 1 << 30


def _extract(
    path,
    functions,
    assigns = (),
):
    src = open(path, encoding = "utf-8").read()
    out = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            out.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in assigns:
            out.append(ast.get_source_segment(src, node))
    found = {n.name for n in ast.parse("\n\n".join(out)).body if isinstance(n, ast.FunctionDef)}
    missing = sorted(set(functions) - found)
    assert not missing, f"loader_utils.py has no {missing}"
    return "\n\n".join(out)


class _FakeCuda:
    def __init__(self, count = 2):
        self.count = count

    def is_available(self):
        return True

    def device_count(self):
        return self.count

    def current_device(self):
        return 0


def _loader_namespace(
    monkeypatch,
    count = 2,
    distributed = False,
):
    for key in ("ACCELERATE_USE_FSDP", "FSDP_VERSION", "ACCELERATE_USE_DEEPSPEED"):
        monkeypatch.delenv(key, raising = False)
    package = types.ModuleType(_FAKE_PKG)
    package.__path__ = []
    utils = types.ModuleType(f"{_FAKE_PKG}._utils")
    utils.usable_cuda_bytes = lambda device: 14 * _GiB
    utils.auto_plan_depth = lambda depth: depth
    monkeypatch.setitem(sys.modules, _FAKE_PKG, package)
    monkeypatch.setitem(sys.modules, f"{_FAKE_PKG}._utils", utils)
    fake_torch = types.SimpleNamespace(cuda = _FakeCuda(count), device = torch.device)
    ns = {
        "__name__": f"{_FAKE_PKG}.loader_utils",
        "__package__": _FAKE_PKG,
        "os": os,
        "re": __import__("re"),
        "inspect": __import__("inspect"),
        "torch": fake_torch,
        "DEVICE_TYPE_TORCH": "cuda",
        "is_distributed": lambda: distributed,
        "unsloth_logging_enabled": lambda: False,
    }
    exec(
        _extract(
            LOADER_UTILS,
            (
                "resolve_auto_block_swap",
                "auto_block_swap_spans_gpus",
                "_map_swapped_layers",
                "_sharded_data_parallel_launch",
                "_single_card_device_map",
                "_single_device_index",
                "_as_bytes",
                "expert_lora_shortfall_note",
                "_placement_report",
            ),
            (
                "_TRUTHY",
                "_SIZE_UNITS",
                "UNSLOTH_DEVICE_MAP",
                "UNSLOTH_BALANCED_DEVICE_MAP",
                "_PLANNED_DEVICE_MAPS",
                "TRANSFORMERS_PLACEMENT_STRATEGIES",
                "_BLOCK_SWAP_PLANNER_KEYS",
                "_LAST_AUTO_PLAN",
            ),
        ),
        ns,
    )
    return ns


def _meta_llama(layers = 12):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size = 2048,
        intermediate_size = 8192,
        num_hidden_layers = layers,
        num_attention_heads = 8,
        num_key_value_heads = 8,
        vocab_size = 32000,
        tie_word_embeddings = False,
    )
    with torch.device("meta"):
        model = LlamaForCausalLM(config).to(torch.float16)
    return model


@pytest.fixture
def zoo_planner(monkeypatch):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    # Other test files leave stub planner modules in sys.modules: import the real ones.
    for name in ("unsloth_zoo.device_map_planner", "unsloth_zoo.block_swap"):
        if getattr(sys.modules.get(name), "__file__", None) is None:
            monkeypatch.delitem(sys.modules, name, raising = False)
    try:
        device_map_planner = importlib.import_module("unsloth_zoo.device_map_planner")
        swap_indices = importlib.import_module("unsloth_zoo.block_swap").swap_indices
    except Exception as error:
        pytest.skip(
            reason = f"the block swap planner lives in unsloth_zoo, not importable here ({error})"
        )
    return device_map_planner, swap_indices


def test_two_gpus_plan_both_cards_and_map_the_host_layers(monkeypatch, zoo_planner):
    _, swap_indices = zoo_planner
    ns = _loader_namespace(monkeypatch)
    model = _meta_llama(12)
    budget = _GiB  # 128 MiB layers on 1 GiB cards: not all of them fit, so some go to host RAM.
    layers, device_map, _ = ns["resolve_auto_block_swap"](
        "unsloth",
        "m",
        max_seq_length = 512,
        planner_kwargs = {"max_memory": {0: budget, 1: budget}, "reserve_bytes": 1 << 27},
        placement = "spread",
        model = model,
    )
    assert 0 < layers < 12
    assert isinstance(device_map, dict)
    swapped = swap_indices(12, layers, "spread")
    assert swapped != list(range(12 - layers, 12)) or layers == 1
    layer_cards = {
        int(key.rsplit(".", 1)[1]): card
        for key, card in device_map.items()
        if key.startswith("model.layers.") and key.count(".") == 2
    }
    assert sorted(layer_cards) == list(range(12))
    head_card = device_map["lm_head"]
    assert {layer_cards[i] for i in swapped} == {head_card}
    # The last layer is always one of them: the final norm after it runs on that card too, the embedding stays.
    assert 11 in swapped and device_map["model.norm"] == head_card
    assert {layer_cards[i] for i in range(12) if i not in swapped} <= {0, 1}
    assert set(device_map.values()) == {0, 1}


def test_a_split_module_after_the_last_layer_moves_whole(monkeypatch, zoo_planner):
    ns = _loader_namespace(monkeypatch)
    plan_map = {
        "model.embed_tokens": 0,
        **{f"model.layers.{i}": 0 for i in (0, 2)},
        "model.layers.1": 1,
        "model.mixer.hc_norm": 1,
        "model.mixer.up": 1,
        "model.mixer.down": 0,
        "model.norm": 1,
        "lm_head": 0,
    }
    out = ns["_map_swapped_layers"](plan_map, 4, 1, "spread", 0)
    assert out["model.layers.3"] == 0
    assert {
        out[k] for k in ("model.mixer.hc_norm", "model.mixer.up", "model.mixer.down", "model.norm")
    } == {0}
    assert out["model.embed_tokens"] == 0 and out["model.layers.1"] == 1


def test_two_gpus_with_room_return_the_request_for_the_map_planner(monkeypatch, zoo_planner):
    ns = _loader_namespace(monkeypatch)
    layers, device_map, _ = ns["resolve_auto_block_swap"](
        "unsloth",
        "m",
        max_seq_length = 512,
        planner_kwargs = {"max_memory": {0: 40 * _GiB, 1: 40 * _GiB}, "reserve_bytes": 1 << 27},
        placement = "spread",
        model = _meta_llama(12),
    )
    assert (layers, device_map) == (0, "unsloth")


def test_a_tail_plan_still_leaves_its_host_layers_out(monkeypatch, zoo_planner):
    """FastLanguageModel never builds its tail layers at load (the config is trimmed): the map keeps leaving them out."""
    ns = _loader_namespace(monkeypatch)
    model = _meta_llama(12)
    budget = _GiB
    layers, device_map, _ = ns["resolve_auto_block_swap"](
        "unsloth",
        "m",
        max_seq_length = 512,
        planner_kwargs = {"max_memory": {0: budget, 1: budget}, "reserve_bytes": 1 << 27},
        model = model,
    )
    assert layers > 0
    present = {
        int(key.rsplit(".", 1)[1])
        for key in device_map
        if key.startswith("model.layers.") and key.count(".") == 2
    }
    assert present == set(range(12 - layers))


def _bnb_config():
    from transformers import LlamaConfig
    return LlamaConfig(
        hidden_size = 4096,
        intermediate_size = 16384,
        num_hidden_layers = 12,
        num_attention_heads = 32,
        num_key_value_heads = 8,
        vocab_size = 8192,
        tie_word_embeddings = False,
        torch_dtype = torch.float16,
    )


def _plan(ns, budget, **config):
    return ns["resolve_auto_block_swap"](
        "unsloth",
        "m",
        max_seq_length = 512,
        planner_kwargs = {"max_memory": {0: budget, 1: budget}, "reserve_bytes": 1 << 27},
        placement = "spread",
        **config,
    )


def test_two_gpus_plan_a_bnb_4bit_load_the_same_way(monkeypatch, zoo_planner):
    pytest.importorskip("bitsandbytes")
    _, swap_indices = zoo_planner
    ns = _loader_namespace(monkeypatch)
    layers, device_map, _ = _plan(ns, _GiB, config = _bnb_config(), load_in_4bit = True)
    assert 0 < layers < 12
    swapped = swap_indices(12, layers, "spread")
    layer_cards = {
        int(key.rsplit(".", 1)[1]): card
        for key, card in device_map.items()
        if key.startswith("model.layers.") and key.count(".") == 2
    }
    assert sorted(layer_cards) == list(range(12))
    assert {layer_cards[i] for i in swapped} == {device_map["lm_head"]}
    assert set(device_map.values()) == {0, 1}
    assert _plan(ns, 3 * _GiB, config = _bnb_config(), load_in_4bit = True)[:2] == (0, "unsloth")
    assert _plan(ns, 3 * _GiB, config = _bnb_config())[0] > 0


@pytest.mark.parametrize(
    "device_map, count, distributed, max_memory, expected",
    [
        ("unsloth", 2, False, None, True),
        ("unsloth_balanced", 2, False, None, True),
        ("unsloth", 1, False, None, False),
        ("unsloth", 2, True, None, False),
        ("unsloth", 2, False, {0: "10GiB"}, False),
        ("unsloth", 4, False, {0: "10GiB", 2: "10GiB"}, True),
        ("sequential", 2, False, None, False),
        ("auto", 2, False, None, False),
        ({"": 0}, 2, False, None, False),
    ],
)
def test_only_a_planned_map_over_two_cards_spans_gpus(
    monkeypatch, device_map, count, distributed, max_memory, expected
):
    ns = _loader_namespace(monkeypatch, count = count, distributed = distributed)
    kwargs = {"max_memory": max_memory} if max_memory else None
    assert ns["auto_block_swap_spans_gpus"](device_map, kwargs) is expected


def test_vision_loader_plans_the_swap_before_resolving_a_multi_gpu_map():
    src = open(VISION, encoding = "utf-8").read()
    start = src.index("_auto_offload_multi_gpu = ")
    end = src.index("_block_swap_device = block_swap_load_device(device_map)", start)
    body = src[start:end]
    # Every load kind: packed GGUF and bnb-4bit go through the same plan.
    assert "_gguf_packed_load" not in body.split("auto_block_swap_spans_gpus(")[0]
    first = body.index(
        "if not _auto_offload_multi_gpu:\n            device_map = _resolve_device_map(device_map)"
    )
    refusal = body.index(
        "and not _auto_offload_multi_gpu\n            and block_swap_load_device(device_map) is None"
    )
    swap = body.index("resolve_auto_block_swap(")
    later = body.index(
        "if _auto_offload_multi_gpu and not _offload_layers:\n                # Nothing goes to host RAM"
    )
    assert first < refusal < swap < later
    assert body.count("= _resolve_device_map(device_map)") == 2
    assert src.count("_block_swap_state is None or _swap_spans_gpus") == 2


def test_a_transformer_h_stack_maps_its_host_layers(monkeypatch, zoo_planner):
    """GPT-2 / Falcon style `transformer.h.N` stacks: host layers join the map, wte / wpe keep their card."""
    _, swap_indices = zoo_planner
    ns = _loader_namespace(monkeypatch)
    assert swap_indices(4, 2, "spread") == [1, 3]
    device_map = {
        "transformer.wte": 0,
        "transformer.wpe": 0,
        "transformer.h.0": 0,
        "transformer.h.2": 1,
        "transformer.ln_f": 0,
        "lm_head": 1,
    }
    out = ns["_map_swapped_layers"](device_map, 4, 2, "spread", 1)
    assert out == {
        "transformer.wte": 0,
        "transformer.wpe": 0,
        "transformer.h.0": 0,
        "transformer.h.2": 1,
        "transformer.ln_f": 1,
        "lm_head": 1,
        "transformer.h.1": 1,
        "transformer.h.3": 1,
    }


def test_multi_card_dispatch_leaves_host_layers_in_host_ram():
    """accelerate's dispatch of a map over several cards must not pull the layers already in host RAM back."""
    accelerate_hooks = pytest.importorskip(
        "accelerate.hooks", reason = "the dispatch hooks under test come from accelerate"
    )
    import contextlib
    import functools

    src = open(os.path.join(MODELS, "_utils.py"), encoding = "utf-8").read()
    names = ("begin_block_swap_load", "_hold_host_layers_through_dispatch")
    nodes = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names)
    layers = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(3))
    state = types.SimpleNamespace(layers = layers, done = {1}, embeddings = [])
    ns = {
        "contextlib": contextlib,
        "functools": functools,
        "load_layers_to_host": lambda n, **kw: contextlib.nullcontext(state),
    }
    lines = src.splitlines()
    for node in nodes:
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        exec("\n".join(lines[start - 1 : node.end_lineno]), ns)
    original = accelerate_hooks.AlignDevicesHook.init_hook

    def dispatch():
        for layer in layers:
            hook = accelerate_hooks.AlignDevicesHook(
                execution_device = torch.device("meta"), place_submodules = True
            )
            hook.init_hook(layer)

    with ns["begin_block_swap_load"](1, {"model.layers.0": 0, "model.layers.1": 1}) as got:
        assert got is state
        dispatch()
    assert accelerate_hooks.AlignDevicesHook.init_hook is original
    assert [layer.weight.device.type for layer in layers] == ["meta", "cpu", "meta"]
    # A one-card map keeps the zoo's own handling: the context is returned as is.
    with ns["begin_block_swap_load"](1, {"": 0}) as got:
        assert got is state
        assert accelerate_hooks.AlignDevicesHook.init_hook is original
