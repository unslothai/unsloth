# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""attach_offload_layers from _utils.py, extracted with ast to avoid importing torch's CUDA stack."""

import ast, os, types

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)


class _Layer(torch.nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.layer_idx = idx
        self.self_attn = _Attn()
        self.mlp = torch.nn.Linear(4, 4)


class _Model(torch.nn.Module):
    def __init__(self, loaded, total):
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers = loaded)
        self.layers = torch.nn.ModuleList(_Layer(self.config, i) for i in range(loaded))
        self.lm_head = torch.nn.Linear(4, 4)
        self.total = total

    def get_output_embeddings(self):
        return self.lm_head


def _attach():
    src = open(UTILS, encoding = "utf-8").read()
    fn = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "attach_offload_layers"
    )
    ns = {
        "torch": types.SimpleNamespace(
            device = lambda *a: torch.device("cpu"),
            cuda = types.SimpleNamespace(current_device = lambda: 0),
            Tensor = torch.Tensor,
            nn = torch.nn,
        ),
        "find_decoder_layers": lambda model: model.layers,
        "_checkpoint_tensors": lambda name, **kw: ({}, None),
        "build_host_layers": lambda make, first, count, tensors, **kw: [
            make(first + i) for i in range(count)
        ],
        "_new_block_swap": lambda layers, count, depth, device, placement: object(),
    }
    exec(compile(ast.Module(body = [fn], type_ignores = []), UTILS, "exec"), ns)
    return ns["attach_offload_layers"]


def _load(marked):
    model = _Model(2, 4)
    if marked:
        # What llama.py's mark_unsloth_fast_path does to the loaded model before the tail is attached.
        for module in model.modules():
            module._unsloth_fast_path = True
    _attach()(model, {"num_hidden_layers": 4}, "repo", torch.bfloat16, False)
    return model


def test_attached_tail_layers_run_unsloths_patched_forwards():
    model = _load(marked = True)
    assert len(model.layers) == 4
    for layer in model.layers[2:]:
        for name, module in layer.named_modules():
            assert getattr(module, "_unsloth_fast_path", False), name


def test_attached_tail_layers_stay_unmarked_when_the_loaded_layers_are():
    model = _load(marked = False)
    assert len(model.layers) == 4
    for layer in model.layers[2:]:
        for module in layer.modules():
            assert "_unsloth_fast_path" not in vars(module)
