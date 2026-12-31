# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import importlib.util
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.training import training
from core.training.training import _tensorboard_overrides
from utils.paths import tensorboard_root

_TRAINER = Path(__file__).resolve().parent.parent / "core" / "training" / "trainer.py"


@pytest.fixture(autouse = True)
def _studio_home(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("TENSORBOARD_LOGGING_DIR", "from-an-earlier-run")


@pytest.fixture(autouse = True)
def _clock(monkeypatch):
    """Each run starts a second after the last."""
    starts = (datetime(2026, 1, 2, 3, 4, 5) + timedelta(seconds = n) for n in range(60))
    monkeypatch.setattr(training, "datetime", SimpleNamespace(now = lambda: next(starts)))
    monkeypatch.setattr(training.socket, "gethostname", lambda: "host")


def _fake_arguments(monkeypatch, *fields):
    # The first lazy load on transformers 5.15 replaces the module, so load before patching.
    from transformers import TrainingArguments  # noqa: F401
    import transformers

    fake = SimpleNamespace(__dataclass_fields__ = dict.fromkeys(fields))
    monkeypatch.setattr(transformers, "TrainingArguments", fake)


def test_the_folder_reaches_the_variable_and_the_field(monkeypatch):
    _fake_arguments(monkeypatch, "logging_dir")
    folder = str(tensorboard_root() / "chosen")
    settings = {"enable_tensorboard": True, "tensorboard_dir": "chosen"}
    assert _tensorboard_overrides(settings) == {"logging_dir": folder}
    assert os.environ["TENSORBOARD_LOGGING_DIR"] == folder


def test_a_transformers_without_the_field_is_not_sent_it(monkeypatch):
    _fake_arguments(monkeypatch)
    assert _tensorboard_overrides({"enable_tensorboard": True, "tensorboard_dir": "chosen"}) == {}
    assert os.environ["TENSORBOARD_LOGGING_DIR"] == str(tensorboard_root() / "chosen")


@pytest.mark.parametrize("default", [None, "", "runs", "{root}", "{root}/runs"])
def test_each_run_on_the_default_folder_gets_its_own_subfolder(monkeypatch, default):
    _fake_arguments(monkeypatch, "logging_dir")
    root = tensorboard_root()
    parent = root / "runs" if default == "{root}/runs" else root
    settings = {
        "enable_tensorboard": True,
        "tensorboard_dir": default and default.format(root = root),
    }
    for name in ("Jan02_03-04-05_host", "Jan02_03-04-06_host"):
        assert _tensorboard_overrides(settings) == {"logging_dir": str(parent / name)}
        assert os.environ["TENSORBOARD_LOGGING_DIR"] == str(parent / name)


def test_tensorboard_off_changes_nothing():
    assert _tensorboard_overrides({"tensorboard_dir": "chosen"}) == {}
    assert os.environ["TENSORBOARD_LOGGING_DIR"] == "from-an-earlier-run"


@pytest.mark.skipif(
    not any(importlib.util.find_spec(name) for name in ("tensorboard", "tensorboardX")),
    reason = "needs tensorboard",
)
def test_the_installed_callback_writes_each_run_to_its_own_folder(tmp_path):
    from transformers import TrainerControl, TrainerState, TrainingArguments
    from transformers.integrations import TensorBoardCallback

    def run(**settings):
        args = TrainingArguments(
            output_dir = str(tmp_path / "out"),
            report_to = "none",
            **_tensorboard_overrides({"enable_tensorboard": True, **settings}),
        )
        callback, state = TensorBoardCallback(), TrainerState(is_world_process_zero = True)
        callback.on_train_begin(args, state, TrainerControl())
        callback.on_train_end(args, state, TrainerControl())
        return {path.parent for path in tmp_path.rglob("events.out.tfevents.*")}

    chosen = tensorboard_root() / "chosen"
    assert run(tensorboard_dir = "chosen") == {chosen}
    first, second = (tensorboard_root() / f"Jan02_03-04-0{n}_host" for n in (5, 6))
    assert run() == {chosen, first}
    assert run() == {chosen, first, second}


def test_every_trainer_path_uses_the_shared_helper():
    functions = {
        node.name: ast.unparse(node)
        for node in ast.walk(ast.parse(_TRAINER.read_text(encoding = "utf-8")))
        if isinstance(node, ast.FunctionDef)
    }
    assert "**_tensorboard_overrides(training_args)" in functions["_base_training_args"]
    for name in ("_build_audio_training_args", "_train_worker", "_rl_training_args"):
        assert "_base_training_args(training_args, " in functions[name], name
    for name in ("_train_grpo", "_train_preference"):
        assert "self._rl_training_args(" in functions[name], name


def test_a_mac_run_logs_under_the_studio_home(monkeypatch, tmp_path):
    from core.training import worker

    folders = []
    writer = SimpleNamespace(SummaryWriter = lambda log_dir: folders.append(log_dir) or log_dir)
    monkeypatch.setitem(sys.modules, "tensorboardX", writer)
    monkeypatch.setattr(worker, "_run_mlx_main_process_action", lambda _trainer, act, _what: act())
    monkeypatch.chdir(tmp_path)
    for folder in ("runs", "runs", "chosen"):
        config = {"enable_tensorboard": True, "tensorboard_dir": folder}
        worker._setup_mlx_tracking(None, config, lambda *_a, **said: pytest.fail(str(said)))
    root = tensorboard_root()
    names = ("Jan02_03-04-05_host", "Jan02_03-04-06_host", "chosen")
    assert folders == [str(root / name) for name in names]


@pytest.mark.parametrize(
    "project, variable, opened",
    [("mine", "from-env", "mine"), ("", "from-env", "from-env"), ("", "", "unsloth-mlx")],
)
def test_a_mac_run_opens_the_named_wandb_project(monkeypatch, project, variable, opened):
    from core.training import worker

    inits = []
    wandb = SimpleNamespace(init = lambda **kwargs: inits.append(kwargs["project"]))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setattr(worker, "_run_mlx_main_process_action", lambda _trainer, act, _what: act())
    monkeypatch.setenv("WANDB_PROJECT", variable)
    worker._setup_mlx_tracking(None, {"enable_wandb": True, "wandb_project": project}, None)
    assert inits == [opened]
