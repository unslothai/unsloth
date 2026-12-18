# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""get_peft_model with lora_dtype unset trains MoE expert LoRA in bfloat16 when float32 adapters and gradients would
take more than a quarter of the free GPU memory (Inkling-2-Mini r 16 on a 24 GB card OOMed at 2048 tokens with float32
adapters and fits with bfloat16 ones). Dense LoRA, an explicit lora_dtype, a float16 GPU and the kill switch keep
float32. Reads the helpers from loader.py's source (CPU only)."""

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "unsloth" / "models" / "loader.py").read_text()
GIB = 2**30


def _choice():
    tree = ast.parse(SOURCE)
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name == "_auto_bf16_lora_choice")
        or (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "_AUTO_BF16_LORA_FREE_SHARE" for t in node.targets)
        )
    ]
    assert len(nodes) == 2
    namespace = {}
    exec(compile(ast.Module(body = nodes, type_ignores = []), "loader", "exec"), namespace)
    return namespace["_auto_bf16_lora_choice"]


@pytest.mark.parametrize(
    "expert, adapters, free, bf16, enabled, expected",
    [
        (
            1.48 * GIB,
            1.51 * GIB,
            8.4 * GIB,
            True,
            True,
            True,
        ),  # Inkling-2-Mini r16, 24 GB card: 36% -> bfloat16
        (
            1.48 * GIB,
            1.51 * GIB,
            60 * GIB,
            True,
            True,
            False,
        ),  # same model on an 80 GB card: 5% -> float32
        (0, 0.1 * GIB, 0.5 * GIB, True, True, False),  # dense LoRA never switches
        (
            1.48 * GIB,
            1.51 * GIB,
            8.4 * GIB,
            False,
            True,
            False,
        ),  # no bfloat16 (T4, V100)
        (
            1.48 * GIB,
            1.51 * GIB,
            8.4 * GIB,
            True,
            False,
            False,
        ),  # UNSLOTH_AUTO_BF16_LORA=0
        (1.48 * GIB, 1.51 * GIB, 0, True, True, False),  # unknown free memory
    ],
)
def test_auto_bf16_lora_choice(expert, adapters, free, bf16, enabled, expected):
    assert _choice()(expert, adapters, free, bf16, enabled) is expected


def test_wrapper_only_picks_a_dtype_when_lora_dtype_is_unset():
    body = SOURCE[SOURCE.index("def _lora_dtype_peft(fn):") :]
    body = body[: body.index("\ndef ", 10)]
    assert (
        "if dtype is None and lora_dtype is None and isinstance(model_out, torch.nn.Module):"
        in body
    )
    assert body.index("dtype = _auto_lora_dtype(model_out)") < body.index(
        "cast_lora_adapters_(model_out, dtype)"
    )


def test_auto_lora_dtype_guards():
    body = SOURCE[SOURCE.index("def _auto_lora_dtype(model):") :]
    body = body[: body.index("\ndef ")]
    for guard in (
        '"UNSLOTH_AUTO_BF16_LORA"',
        "torch.cuda.is_available()",
        "_float16_frozen_weights(model)",
        '".experts." in name',
        "_lora_free_bytes(device, distributed)",
        "distributed = is_distributed()",
        "torch.cuda.is_bf16_supported()",
    ):
        assert guard in body, guard


def _free_bytes_fn(free, totals, allocated):
    tree = ast.parse(SOURCE)
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_lora_free_bytes"
    )

    def props(index):
        return type("props", (), {"total_memory": totals[index]})

    cuda = type(
        "cuda",
        (),
        {
            "mem_get_info": staticmethod(lambda device: (free, totals[0])),
            "memory_allocated": staticmethod(lambda device: allocated),
            "device_count": staticmethod(lambda: len(totals)),
            "get_device_properties": staticmethod(props),
        },
    )
    namespace = {"torch": type("torch", (), {"cuda": cuda})}
    exec(compile(ast.Module(body = [node], type_ignores = []), "loader", "exec"), namespace)
    return namespace["_lora_free_bytes"]


def test_free_bytes_single_process_uses_live_free_memory():
    assert _free_bytes_fn(8 * GIB, [24 * GIB], 14 * GIB)(0, False) == 8 * GIB


@pytest.mark.parametrize("other_tenant", [0, 3 * GIB, 9 * GIB])
def test_free_bytes_distributed_ignores_other_processes(other_tenant):
    # Two ranks with the same model allocations but different foreign usage must get the same figure.
    free = 24 * GIB - 14 * GIB - other_tenant
    assert _free_bytes_fn(free, [24 * GIB, 24 * GIB], 14 * GIB)(0, True) == 10 * GIB


def test_free_bytes_distributed_mixed_cards_agree():
    # A 24 GB rank and an 80 GB rank read the same figure, from the smaller card.
    on_24 = _free_bytes_fn(10 * GIB, [24 * GIB, 80 * GIB], 14 * GIB)(0, True)
    on_80 = _free_bytes_fn(66 * GIB, [24 * GIB, 80 * GIB], 14 * GIB)(1, True)
    assert on_24 == on_80 == 10 * GIB


def _sr_module():
    import importlib.util

    path = ROOT / "unsloth" / "optimizers" / "bf16_stochastic_rounding.py"
    spec = importlib.util.spec_from_file_location("_test_auto_bf16_sr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _auto_cast_params():
    import torch

    auto = torch.nn.Parameter(torch.randn(4, 4, dtype = torch.bfloat16))
    auto._unsloth_auto_bf16_lora = True
    explicit = torch.nn.Parameter(torch.randn(4, 4, dtype = torch.bfloat16))
    return auto, explicit


def test_uncovered_optimizer_restores_auto_adapters_to_float32():
    import torch

    sr = _sr_module()
    auto, explicit = _auto_cast_params()
    optimizer = torch.optim.SGD([auto, explicit], lr = 0.1)
    assert sr.enable_bf16_stochastic_rounding(optimizer, verbose = False) == 0
    assert sr.restore_unrounded_auto_bf16_adapters_(optimizer) == 1
    assert auto.dtype == torch.float32  # the automatic choice is undone
    assert explicit.dtype == torch.bfloat16  # lora_dtype = torch.bfloat16 stays the caller's


def test_rounding_off_restores_auto_adapters(monkeypatch):
    import torch

    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    sr = _sr_module()
    auto, _ = _auto_cast_params()
    optimizer = torch.optim.AdamW([auto], lr = 0.1)
    assert sr.enable_bf16_stochastic_rounding(optimizer, verbose = False) == 0
    assert sr.restore_unrounded_auto_bf16_adapters_(optimizer) == 1
    assert auto.dtype == torch.float32


def test_rounded_optimizer_keeps_auto_adapters_bf16():
    import torch

    sr = _sr_module()
    auto, _ = _auto_cast_params()
    optimizer = torch.optim.AdamW([auto], lr = 0.1)
    assert sr.enable_bf16_stochastic_rounding(optimizer, verbose = False) == 1
    assert sr.restore_unrounded_auto_bf16_adapters_(optimizer) == 0
    assert auto.dtype == torch.bfloat16


def test_auto_choice_needs_the_rounding_and_tags_what_it_casts():
    body = SOURCE[SOURCE.index("def _auto_lora_dtype(model):") :]
    body = body[: body.index("\ndef ")]
    assert "not bf16_stochastic_rounding_enabled()" in body
    wrapper = SOURCE[SOURCE.index("def _lora_dtype_peft(fn):") :]
    assert "p._unsloth_auto_bf16_lora = True" in wrapper[: wrapper.index("\ndef ", 10)]
