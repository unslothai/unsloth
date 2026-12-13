# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU expert parallel resume of a lora_dtype = bfloat16 run whose adapters trained (and were saved) in float32:
the rank loader upcasts the freshly built bf16 adapters before copying, as the CPU Trainer resume does for a 1-GPU
checkpoint, instead of rounding the saved float32 updates to bf16."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402,F401  (the unsloth package stub: no GPU / triton import)
from unsloth_models_loader import load_models_module  # noqa: E402

epn = load_models_module("ep_native")


class _Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.zeros(8, 8, dtype = torch.bfloat16), requires_grad = False)
        self.lora_A = torch.nn.ParameterDict(
            {"default": torch.nn.Parameter(torch.zeros(4, 8, dtype = torch.bfloat16))}
        )
        self.experts = torch.nn.Module()
        self.experts.lora_B = torch.nn.ParameterDict(
            {"default": torch.nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.bfloat16))}
        )


def _saved(model):
    g = torch.Generator().manual_seed(0)
    # float32 values with low bits a bf16 copy would round away
    return {
        n: (torch.randn(p.shape, generator = g) * 1e-3 + 0.1).float()
        for n, p in model.named_parameters()
        if ".lora_" in "." + n
    }


def test_float32_lora_of_bf16_request_loads_exactly():
    model = torch.nn.Module()
    model.layer = _Adapter()
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    weights = _saved(model)
    assert len(weights) == 2
    before = {n: p for n, p in model.named_parameters()}
    epn._load_rank_weights(model, "unused", {"weights": weights})
    after = dict(model.named_parameters())
    for n, value in weights.items():
        assert (
            after[n] is before[n]
        )  # same Parameter objects (expert metadata, optimizer references)
        assert after[n].dtype == torch.float32
        assert torch.equal(after[n].detach(), value)
    assert after["layer.base"].dtype == torch.bfloat16  # frozen base weights keep their dtype


def test_bf16_checkpoint_and_unmarked_model_keep_the_plain_copy():
    model = torch.nn.Module()
    model.layer = _Adapter()
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    weights = {n: v.to(torch.bfloat16) for n, v in _saved(model).items()}
    epn._load_rank_weights(model, "unused", {"weights": weights})
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())

    model = torch.nn.Module()
    model.layer = _Adapter()
    epn._load_rank_weights(model, "unused", {"weights": _saved(model)})
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def _real_checkpoint_probe():
    # The real _cpu_init._checkpoint_lora_is_float32, without running the CPU backend's import-time patches.
    import ast
    import types

    path = os.path.join(os.path.dirname(os.path.dirname(epn.__file__)), "_cpu_init.py")
    tree = ast.parse(open(path).read())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_checkpoint_lora_is_float32"
    )
    namespace = {"os": os}
    exec(compile(ast.Module([fn], []), path, "exec"), namespace)
    return types.SimpleNamespace(_checkpoint_lora_is_float32 = namespace[fn.name])


def test_resharded_float32_checkpoint_upcasts_before_the_copy(tmp_path, monkeypatch):
    # Another layout: the rank loader is bypassed and the 1-GPU adapter is resharded into the bf16 adapters.
    from safetensors.torch import save_file

    monkeypatch.setitem(sys.modules, "unsloth._cpu_init", _real_checkpoint_probe())
    for dtype, expect in ((torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)):
        model = torch.nn.Module()
        model.layer = _Adapter()
        model._unsloth_cpu_lora_dtype = torch.bfloat16
        ckpt = tmp_path / str(dtype)
        ckpt.mkdir()
        save_file(
            {
                f"base_model.model.{n.replace('.default', '')}": v.to(dtype)
                for n, v in _saved(model).items()
            },
            str(ckpt / "adapter_model.safetensors"),
        )
        before = dict(model.named_parameters())
        epn._float32_lora_for(model, checkpoint = str(ckpt))
        after = dict(model.named_parameters())
        assert all(after[n] is before[n] for n in before)
        assert after["layer.lora_A.default"].dtype == expect
        assert after["layer.experts.lora_B.default"].dtype == expect
        assert after["layer.base"].dtype == torch.bfloat16
    model = torch.nn.Module()
    model.layer = _Adapter()  # unmarked: no probe, plain copy
    epn._float32_lora_for(model, checkpoint = str(tmp_path / str(torch.float32)))
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
