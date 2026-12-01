# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import types
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).resolve().parents[1] / "unsloth/models/_global_batch.py"
    spec = importlib.util.spec_from_file_location("_test_global_batch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(
    per_device = 4,
    ga = 3,
    **extra,
):
    return types.SimpleNamespace(
        per_device_train_batch_size = per_device, gradient_accumulation_steps = ga, **extra
    )


@pytest.mark.parametrize(
    "target, per_device, dp, ga, actual",
    [
        (64, 4, 1, 16, 64),
        (64, 4, 2, 8, 64),
        (64, 4, 8, 2, 64),
        (64, 4, 16, 1, 64),
        (64, 4, 32, 1, 128),
        (60, 4, 8, 2, 64),
        (40, 4, 8, 1, 32),
        (48, 4, 8, 2, 64),
        (1, 1, 1, 1, 1),
    ],
)
def test_gradient_accumulation_arithmetic(target, per_device, dp, ga, actual):
    assert _module().global_batch_gradient_accumulation(target, per_device, dp) == (ga, actual)


def test_same_global_batch_on_any_gpu_count():
    m = _module()
    for dp in (1, 2, 4, 8):
        ga, actual = m.global_batch_gradient_accumulation(32, 2, dp)
        assert ga * 2 * dp == actual == 32


def test_off_unless_set():
    m = _module()
    a = _args()
    assert m.apply_global_batch_size(a, environ = {}) is None
    assert m.apply_global_batch_size(a, environ = {"UNSLOTH_GLOBAL_BATCH_SIZE": "0"}) is None
    assert a.gradient_accumulation_steps == 3


def test_world_size_and_context_parallel(capsys):
    m = _module()
    a = _args()
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "64", "WORLD_SIZE": "2", "RANK": "0"}
    assert m.apply_global_batch_size(a, environ = env) == (8, 64)
    assert a.gradient_accumulation_steps == 8
    assert "gradient_accumulation_steps 3 -> 8" in capsys.readouterr().out
    a = _args(context_parallel_size = 2)
    assert m.apply_global_batch_size(a, environ = dict(env, WORLD_SIZE = "4")) == (8, 64)
    capsys.readouterr()
    a = _args()
    assert m.apply_global_batch_size(a, environ = dict(env, WORLD_SIZE = "8", RANK = "3")) == (2, 64)
    assert capsys.readouterr().out == ""


def test_tensor_parallel_layout_uses_its_dp():
    m = _module()
    a = _args()
    tp_env = types.SimpleNamespace(dp = 2, tp = 4)
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "64", "WORLD_SIZE": "8"}
    assert m.apply_global_batch_size(a, tp_env, environ = env) == (8, 64)
    a = _args()
    pure_tp = types.SimpleNamespace(dp = 1)
    assert m.apply_global_batch_size(a, pure_tp, environ = env) == (16, 64)


def test_manual_tensor_parallel_model_uses_its_dp_mesh():
    src = (Path(__file__).resolve().parents[1] / "unsloth/models/_utils.py").read_text()
    block = src[src.index("from ._global_batch import apply_global_batch_size") :]
    block = block[: block.index("_original_trainer_init(self, *args, **kwargs)")]
    assert "_is_unsloth_tensor_parallel(model)" in block and "_tp_meshes(model)" in block


def test_inexact_target_reports_the_batch_it_uses(capsys):
    m = _module()
    a = _args()
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "60", "WORLD_SIZE": "8"}
    assert m.apply_global_batch_size(a, environ = env) == (2, 64)
    assert "global batch 64" in capsys.readouterr().out


def test_grpo_style_config_is_left_alone():
    m = _module()
    a = _args(steps_per_generation = 3)
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "64", "WORLD_SIZE": "2"}
    assert m.apply_global_batch_size(a, environ = env) is None
    assert a.gradient_accumulation_steps == 3


@pytest.mark.parametrize("raw", ["-4", "abc", "1.5"])
def test_bad_values_are_refused(raw):
    with pytest.raises(ValueError, match = "UNSLOTH_GLOBAL_BATCH_SIZE"):
        _module().apply_global_batch_size(_args(), environ = {"UNSLOTH_GLOBAL_BATCH_SIZE": raw})


def test_real_training_arguments_round_trip():
    transformers = pytest.importorskip("transformers")
    args = transformers.TrainingArguments(
        output_dir = "unused",
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        report_to = "none",
    )
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "16", "WORLD_SIZE": "2"}
    assert _module().apply_global_batch_size(args, environ = env) == (4, 16)
    assert args.gradient_accumulation_steps == 4


def test_accelerator_config_num_steps_yields():
    transformers = pytest.importorskip("transformers")
    from accelerate import Accelerator

    args = transformers.TrainingArguments(
        output_dir = "unused",
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        accelerator_config = {
            "gradient_accumulation_kwargs": {"num_steps": 4, "sync_each_batch": True}
        },
        report_to = "none",
    )
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "16", "WORLD_SIZE": "1"}
    assert _module().apply_global_batch_size(args, environ = env) == (8, 16)
    assert args.gradient_accumulation_steps == 8
    assert args.accelerator_config.gradient_accumulation_kwargs == {"sync_each_batch": True}
    model = transformers.AutoModelForCausalLM.from_config(
        transformers.GPT2Config(n_layer = 1, n_embd = 8, n_head = 2, vocab_size = 16)
    )
    trainer = transformers.Trainer(model = model, args = args)
    assert trainer.args.gradient_accumulation_steps == 8
    assert isinstance(trainer.accelerator, Accelerator)


def test_trainer_init_calls_it():
    src = (Path(__file__).resolve().parents[1] / "unsloth/models/_utils.py").read_text()
    call = src.index("apply_global_batch_size(")
    assert call < src.index("_original_trainer_init(self, *args, **kwargs)", call)


@pytest.mark.parametrize("ds_ga", ["auto", 1])
def test_deepspeed_config_follows(ds_ga):
    pytest.importorskip("deepspeed")
    transformers = pytest.importorskip("transformers")
    ds = {
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": ds_ga,
        "train_batch_size": "auto",
        "zero_optimization": {"stage": 2},
    }
    args = transformers.TrainingArguments(
        output_dir = "unused",
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        deepspeed = ds,
        report_to = "none",
    )
    env = {"UNSLOTH_GLOBAL_BATCH_SIZE": "16", "WORLD_SIZE": "1"}
    assert _module().apply_global_batch_size(args, environ = env) == (8, 16)
    config = args.hf_deepspeed_config
    assert args.deepspeed_plugin.hf_ds_config is config
    if ds_ga == "auto":
        assert config.config["gradient_accumulation_steps"] == 8
        assert config.config["train_batch_size"] == 16
        assert config.mismatches == []
    else:  # a fixed ds value now mismatches; transformers refuses it at deepspeed_init
        assert any("gradient_accumulation_steps" in m for m in config.mismatches)
