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
SOURCE = (ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8")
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


def test_wrapper_only_tags_adapters_when_lora_dtype_is_unset():
    body = SOURCE[SOURCE.index("def _lora_dtype_peft(fn):") :]
    body = body[: body.index("\ndef ", 10)]
    auto = body[
        body.index("if dtype is None and lora_dtype is None") : body.index("if dtype is not None")
    ]
    assert "_auto_lora_dtype(model_out) is not None" in auto
    assert "p._unsloth_auto_bf16_lora = True" in auto
    # No cast at get_peft_model time: a custom training loop keeps float32 adapters.
    assert ".to(" not in auto and "cast_lora_adapters_" not in auto


def _auto_lora_dtype_source():
    """The decision and the per-process state it reads."""
    body = SOURCE[SOURCE.index("def _auto_lora_dtype(model):") :]
    return body[: body.index("def _lora_dtype_peft(fn):")]


def test_auto_lora_dtype_guards():
    body = _auto_lora_dtype_source()
    for guard in (
        '"UNSLOTH_AUTO_BF16_LORA"',
        "torch.cuda.is_available()",
        "_float16_frozen_weights(model)",
        '".experts." in name',
        "torch.cuda.mem_get_info(device)",
        "if is_distributed():",
        "torch.cuda.is_bf16_supported()",
    ):
        assert guard in body, guard


def _sr_module():
    import importlib.util

    path = ROOT / "unsloth" / "optimizers" / "bf16_stochastic_rounding.py"
    spec = importlib.util.spec_from_file_location("_test_auto_bf16_sr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trainer_setup(sr, optimizer):
    # The order Unsloth's create_scheduler hook runs them in.
    sr.cast_auto_bf16_adapters_(optimizer)
    sr.enable_bf16_stochastic_rounding(optimizer, verbose = False)
    return sr.restore_unrounded_auto_bf16_adapters_(optimizer)


def _tagged(dtype):
    import torch

    p = torch.nn.Parameter(torch.randn(4, 4, dtype = dtype))
    p._unsloth_auto_bf16_lora = True
    return p


@pytest.mark.parametrize("name", ["SGD", "Adagrad"])
def test_trainer_keeps_float32_for_optimizers_without_rounding(name):
    import torch

    sr = _sr_module()
    auto = _tagged(torch.float32)
    before = auto.detach().clone()
    optimizer = getattr(torch.optim, name)([auto], lr = 0.1)
    assert _trainer_setup(sr, optimizer) == 1
    assert auto.dtype == torch.float32
    assert torch.equal(auto.detach(), before)  # no bfloat16 round trip in the values
    assert not hasattr(auto, "_unsloth_auto_fp32")
    # Adagrad builds its state eagerly: restored all the same.
    auto.grad = torch.ones_like(auto)
    optimizer.step()


def test_trainer_casts_tagged_adapters_for_rounded_optimizers():
    import torch

    sr = _sr_module()
    auto = _tagged(torch.float32)
    optimizer = torch.optim.AdamW([auto], lr = 0.1)
    assert _trainer_setup(sr, optimizer) == 0
    assert auto.dtype == torch.bfloat16
    assert not hasattr(auto, "_unsloth_auto_fp32")  # the float32 copy is freed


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


def _own_optimizer(file, name):
    import importlib.util

    path = ROOT / "unsloth" / "optimizers" / file
    spec = importlib.util.spec_from_file_location("_test_auto_bf16_own", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


@pytest.mark.parametrize(
    "file, name, bits",
    (
        ("adamw_4bit.py", "AdamW4bitFromTrainer", 4),
        ("adamw_4bit.py", "AdamW4bitFromTrainer", 8),
        ("adamw_4bit.py", "AdamW4bitFromTrainer", 32),
        ("bf16_adamw.py", "AdamWBF16", 32),
    ),
)
def test_optimizers_that_round_themselves_keep_auto_adapters_bf16(monkeypatch, file, name, bits):
    import torch

    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    sr = _sr_module()
    rounded_itself = file == "bf16_adamw.py"  # takes bfloat16 weights only (prepare_bf16_training)
    dtype = torch.bfloat16 if rounded_itself else torch.float32
    p = torch.nn.Parameter(torch.ones((4, 4) if bits == 32 else (64, 64), dtype = dtype))
    p._unsloth_auto_bf16_lora = True
    optimizer = _own_optimizer(file, name)([p], lr = 1e-3, weight_decay = 0.0)
    if bits == 8:
        monkeypatch.setattr(optimizer, "_bits", lambda *args, **kwargs: 8)
    assert _trainer_setup(sr, optimizer) == 0
    assert p.dtype == torch.bfloat16
    assert not hasattr(p, "_unsloth_auto_fp32")
    # Each step is a quarter of the spacing below 1.0: round to nearest would never move the weight.
    for _ in range(12):
        p.grad = torch.ones_like(p)
        optimizer.step()
    state = {4: "m_codes", 8: "state1", 32: "exp_avg"}[bits]
    assert state in optimizer.state[p]
    assert float(p.detach().float().mean()) == pytest.approx(1 - 12e-3, abs = 3e-3)


def test_rounding_off_restores_auto_adapters_of_adamw_4bit(monkeypatch):
    import torch

    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    auto = _tagged(torch.float32)
    before = auto.detach().clone()
    optimizer = _own_optimizer("adamw_4bit.py", "AdamW4bitFromTrainer")([auto], lr = 1e-3)
    assert _trainer_setup(_sr_module(), optimizer) == 1
    assert auto.dtype == torch.float32 and torch.equal(auto.detach(), before)


def test_auto_choice_needs_the_rounding_and_tags_what_it_casts():
    body = _auto_lora_dtype_source()
    assert "not bf16_stochastic_rounding_enabled()" in body
    wrapper = SOURCE[SOURCE.index("def _lora_dtype_peft(fn):") :]
    assert "p._unsloth_auto_bf16_lora = True" in wrapper[: wrapper.index("\ndef ", 10)]
