# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Dense FastLanguageModel loads (llama.py) build their swapped tail through attach_offload_layers. An
offload_layers = "auto" load must leave the same mark finish_block_swap_load leaves on the other loaders, or
get_peft_model never re-plans it and the trainer never arms its host-to-GPU promotion."""

import ast, os, types

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")
LLAMA = os.path.join(HERE, "unsloth", "models", "llama.py")


def _function(path, name):
    tree = ast.parse(open(path, encoding = "utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path}")


def _attach_offload_layers(swaps):
    node = _function(UTILS, "attach_offload_layers")

    def new_block_swap(layers, n, depth, device, placement):
        swap = types.SimpleNamespace(n = n, depth = depth, placement = placement)
        swaps.append(swap)
        return swap

    ns = {
        "torch": torch,
        "find_decoder_layers": lambda model: model.layers,
        "_checkpoint_tensors": lambda name, **kw: ({}, None),
        "build_host_layers": lambda make, first, count, tensors, **kw: [
            torch.nn.Linear(2, 2) for _ in range(count)
        ],
        "_new_block_swap": new_block_swap,
    }
    exec(compile(ast.Module([node], []), UTILS, "exec"), ns)
    return ns["attach_offload_layers"]


def _model():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(2)])
    model.config = types.SimpleNamespace(num_hidden_layers = 2)
    # The head names the card the tail streams onto; no real GPU is touched.
    head = types.SimpleNamespace(weight = types.SimpleNamespace(device = torch.device("cuda", 0)))
    model.get_output_embeddings = lambda: head
    return model


def test_auto_dense_load_is_marked_for_replan():
    swaps = []
    attach = _attach_offload_layers(swaps)
    for auto in (True, False):
        model = _model()
        swapper = attach(
            model, {"num_hidden_layers": 5}, "m", torch.float16, False, prefetch_depth = 2, auto = auto
        )
        assert swapper is swaps[-1] and swapper.n == 3 and swapper.placement == "tail"
        assert model._unsloth_block_swap is swapper
        assert (model.__dict__.get("_unsloth_offload_layers_load_auto") == 2) is auto


def test_no_saved_config_marks_nothing():
    attach = _attach_offload_layers([])
    model = _model()
    assert attach(model, None, "m", torch.float16, False, auto = True) is None
    assert "_unsloth_offload_layers_load_auto" not in model.__dict__


def test_llama_loader_passes_the_auto_request():
    tree = ast.parse(open(LLAMA, encoding = "utf-8").read())
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "attach_offload_layers"
    ]
    assert calls, "llama.py no longer calls attach_offload_layers"
    for call in calls:
        auto = [k for k in call.keywords if k.arg == "auto"]
        assert auto and isinstance(auto[0].value, ast.Name), "attach_offload_layers needs auto ="
        flag = auto[0].value.id
        # The flag is the caller's "auto" request, taken before resolve_auto_block_swap turns it into a count.
        assigns = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == flag for t in n.targets)
        ]
        assert any(
            isinstance(a.value, ast.Compare)
            and any(isinstance(c, ast.Constant) and c.value == "auto" for c in a.value.comparators)
            for a in assigns
        )
