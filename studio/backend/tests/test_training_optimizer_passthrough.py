# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""max_grad_norm and AdamW betas from the start request reach every CUDA trainer config."""

from __future__ import annotations

import contextlib
import inspect
import math
import os
import re
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import importlib  # noqa: E402
import types  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402


_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - stub unusable imports
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

from core.training import trainer as tmod  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

NOTEBOOK = {"max_grad_norm": 0.1, "adam_beta1": 0.85, "adam_beta2": 0.99}


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(tmod, "should_use_mlx_training_backend", lambda *a, **k: False)
    t = tmod.UnslothTrainer()
    t.model_name = "unsloth/csm-1b"
    return t


def _sft_config_args(trainer, tmp_path, monkeypatch, **extra):
    captured = {}

    class _FakeSFTConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class _FakeSFTTrainer:
        def __init__(self, **kwargs):
            pass

        def add_callback(self, cb):
            pass

        def train(self, **kwargs):
            pass

    muon = types.ModuleType("unsloth.optimizers.muon")
    muon.build_training_args = lambda args_cls, **kwargs: args_cls(**kwargs)
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.muon", muon)
    monkeypatch.setattr(tmod, "SFTConfig", _FakeSFTConfig, raising = False)
    monkeypatch.setattr(tmod, "SFTTrainer", _FakeSFTTrainer, raising = False)
    monkeypatch.setattr(tmod, "resolve_output_dir", lambda p: tmp_path, raising = True)
    monkeypatch.setattr(tmod, "ensure_dir", lambda p: p, raising = True)
    monkeypatch.setattr(tmod, "_drop_hf_stdout_callbacks", lambda trainer: None, raising = True)
    monkeypatch.setattr(
        tmod.UnslothTrainer, "_finalize_training", lambda self, *a, **k: None, raising = True
    )
    monkeypatch.setattr(
        tmod.UnslothTrainer, "_preflight_first_batch", lambda self: None, raising = True
    )
    trainer._audio_type = "bicodec"
    trainer.model = object()
    trainer.tokenizer = object()
    trainer.model_name = "unsloth/spark-tts"
    with contextlib.suppress(AttributeError, TypeError, ValueError, KeyError):
        trainer._train_worker(
            {"dataset": [{"text": "a"}, {"text": "b"}], "final_format": "audio_bicodec"},
            batch_size = 2,
            gradient_accumulation_steps = 1,
            max_steps = 8,
            warmup_steps = 0,
            output_dir = str(tmp_path),
            **extra,
        )
    assert captured, "the config was never built, so this asserts nothing"
    return captured


def test_explicit_grad_norm_and_adam_betas_reach_the_sft_config(trainer, tmp_path, monkeypatch):
    args = _sft_config_args(trainer, tmp_path, monkeypatch, **NOTEBOOK)
    assert {k: args.get(k) for k in NOTEBOOK} == NOTEBOOK


def test_unset_optimizer_settings_keep_the_trainer_defaults(trainer, tmp_path, monkeypatch):
    args = _sft_config_args(
        trainer, tmp_path, monkeypatch, max_grad_norm = None, adam_beta1 = None, adam_beta2 = None
    )
    assert not set(NOTEBOOK) & set(args)


def test_explicit_grad_norm_overrides_the_vision_default(trainer, tmp_path, monkeypatch):
    collator = types.ModuleType("unsloth.trainer")
    collator.UnslothVisionDataCollator = MagicMock()
    monkeypatch.setitem(sys.modules, "unsloth.trainer", collator)
    monkeypatch.setattr(tmod, "FastVisionModel", MagicMock(), raising = False)
    trainer.is_vlm = True
    assert _sft_config_args(trainer, tmp_path, monkeypatch)["max_grad_norm"] == 0.3
    trainer.is_vlm = True
    args = _sft_config_args(trainer, tmp_path, monkeypatch, max_grad_norm = 1.0)
    assert args["max_grad_norm"] == 1.0


@pytest.mark.parametrize(
    "is_vlm, settings, scheduler",
    [
        (False, {}, "linear"),
        (True, {}, "cosine"),  # `unsloth train` sends no scheduler
        (True, {"lr_scheduler_type": "linear"}, "linear"),
    ],
)
def test_a_vision_run_without_a_scheduler_defaults_to_cosine(
    trainer, tmp_path, monkeypatch, is_vlm, settings, scheduler
):
    collator = types.ModuleType("unsloth.trainer")
    collator.UnslothVisionDataCollator = MagicMock()
    monkeypatch.setitem(sys.modules, "unsloth.trainer", collator)
    monkeypatch.setattr(tmod, "FastVisionModel", MagicMock(), raising = False)
    trainer.is_vlm = is_vlm
    args = _sft_config_args(trainer, tmp_path, monkeypatch, **settings)
    assert args["lr_scheduler_type"] == scheduler


def test_a_full_warmup_ratio_covers_the_whole_text_run(trainer, tmp_path, monkeypatch):
    # transformers reads a ratio of 1.0 as one warmup step.
    args = _sft_config_args(trainer, tmp_path, monkeypatch, warmup_ratio = 1.0)
    assert args.get("warmup_ratio", args.get("warmup_steps")) == math.nextafter(1.0, 0.0)


def test_the_callback_gets_the_chosen_wandb_project_without_a_token(trainer, tmp_path, monkeypatch):
    # transformers looks wandb up while it loads, so load it before the stand-in.
    from transformers import TrainingArguments  # noqa: F401

    inits = []
    wandb = types.SimpleNamespace(init = lambda **kwargs: inits.append(kwargs))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    args = _sft_config_args(
        trainer, tmp_path, monkeypatch, enable_wandb = True, wandb_project = "my-project"
    )
    assert inits == []
    assert os.environ["WANDB_PROJECT"] == "my-project"
    assert args["report_to"] == ["wandb"]


def test_every_project_name_studio_fills_in_yields_to_the_variable(monkeypatch):
    configs = (_BACKEND / "assets" / "configs").rglob("*.yaml")
    names = {
        re.search(r"wandb_project:\s*[\"']?([\w-]+)", path.read_text(encoding = "utf-8"))[1]
        for path in configs
        if "wandb_project:" in path.read_text(encoding = "utf-8")
    }
    form = (_BACKEND.parent / "frontend/src/config/training.ts").read_text(encoding = "utf-8")
    names.add(re.search(r'wandbProject: "([\w-]+)"', form)[1])
    assert len(names) >= 4
    for name in names:
        for keep, opened in ((True, "from-env"), (False, name)):
            monkeypatch.setenv("WANDB_PROJECT", "from-env")
            tmod._set_wandb_env({"enable_wandb": True, "wandb_project": name}, keep_variable = keep)
            assert os.environ["WANDB_PROJECT"] == opened


def test_a_filled_in_wandb_project_still_wins_when_a_key_is_passed(trainer, tmp_path, monkeypatch):
    from transformers import TrainingArguments  # noqa: F401

    inits = []
    wandb = types.SimpleNamespace(init = lambda **kwargs: inits.append(kwargs))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    monkeypatch.setenv("WANDB_API_KEY", "host-login")
    _sft_config_args(
        trainer,
        tmp_path,
        monkeypatch,
        enable_wandb = True,
        wandb_token = "job-token",
        wandb_project = "llm-finetuning",
    )
    assert inits == [{"project": "llm-finetuning"}]
    assert os.environ["WANDB_API_KEY"] == "job-token"


def test_audio_config_takes_explicit_optimizer_settings(trainer, tmp_path):
    config = trainer._build_audio_training_args(
        {"max_steps": 8, "max_grad_norm": 0.5, "adam_beta2": 0.95}, str(tmp_path)
    )
    assert config["max_grad_norm"] == 0.5 and config["adam_beta2"] == 0.95
    assert "adam_beta1" not in config


def test_worker_hands_optimizer_settings_to_the_cuda_trainer():
    text = (_BACKEND / "core/training/worker.py").read_text(encoding = "utf-8")
    call = text[text.index("trainer._train_worker(") :]
    call = call[: call.index("resume_from_checkpoint = resume_from_checkpoint")]
    for key in NOTEBOOK:
        assert f'{key} = config.get("{key}")' in call


def test_route_forwards_optimizer_settings():
    text = (_BACKEND / "routes/training.py").read_text(encoding = "utf-8")
    for key in NOTEBOOK:
        assert f'"{key}": request.{key},' in text


def test_start_request_leaves_optimizer_settings_unset():
    from models.training import TrainingStartRequest

    fields = TrainingStartRequest.model_fields
    assert all(fields[k].default is None for k in NOTEBOOK)
    assert "fixed thresholds" not in fields["max_grad_norm"].description
    for key in ("adam_beta1", "adam_beta2"):
        with pytest.raises(ValidationError) as exc:
            TrainingStartRequest(model_name = "m", **{key: 1.0})
        assert any(err["loc"] == (key,) for err in exc.value.errors())


def test_worker_config_keeps_optimizer_settings():
    from core.training.training import _build_training_worker_config

    config = _build_training_worker_config({"model_name": "m", **NOTEBOOK})
    assert {k: config[k] for k in NOTEBOOK} == NOTEBOOK
    unset = _build_training_worker_config({"model_name": "m"})
    assert all(unset[k] is None for k in NOTEBOOK)
    with pytest.raises(ValueError, match = "adam_beta2"):
        _build_training_worker_config({"model_name": "m", "adam_beta2": 1.5})


def test_batched_lora_optimizer_takes_the_betas():
    from core.training.multi_lora_trainer import _adam_betas

    assert _adam_betas({}) == (0.9, 0.999)
    assert _adam_betas(NOTEBOOK) == (0.85, 0.99)
    assert _adam_betas({"adam_beta1": 0.0}) == (0.0, 0.999)


def test_every_batched_adamw_gets_the_betas():
    from core.training import multi_lora_trainer

    source = inspect.getsource(multi_lora_trainer)
    block = source[source.index("def create_optimizer(") : source.index("def create_scheduler(")]
    for ctor in ("bnb.optim.AdamW8bit(", "AdamW4bit(", "torch.optim.AdamW("):
        call = block[block.index(f"self.optimizer = {ctor}") :]
        assert "betas = _adam_betas(config)" in call[: call.index(")\n")]


def test_decision_arguments_take_the_optimizer_settings():
    from core.training import decision_trainer

    source = inspect.getsource(decision_trainer)
    block = source[source.index("arguments = {") : source.index("TrainingArguments, **arguments)")]
    assert "arguments.update(_optimizer_overrides(config))" in block
