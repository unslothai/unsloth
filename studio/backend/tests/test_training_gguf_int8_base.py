# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF int8 base in Unsloth Studio training: the request field, the worker config, and the
UNSLOTH_GGUF_LORA_INT8 value the training worker sets before importing unsloth."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.training.training import _build_training_worker_config
from core.training.worker import _apply_gguf_int8_base
from models.training import TrainingStartRequest

ENV = "UNSLOTH_GGUF_LORA_INT8"


def _request(**kwargs) -> TrainingStartRequest:
    return TrainingStartRequest(
        model_name = "unsloth/Qwen3-4B-GGUF",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        **kwargs,
    )


def test_defaults_to_auto():
    assert _request().gguf_int8_base == "auto"


@pytest.mark.parametrize("value", ["auto", "on", "off"])
def test_takes_auto_on_off(value):
    assert _request(gguf_int8_base = value).gguf_int8_base == value


@pytest.mark.parametrize("value", ["1", "yes", "", None])
def test_refuses_other_values(value):
    with pytest.raises(ValidationError):
        _request(gguf_int8_base = value)


@pytest.mark.parametrize("value", ["auto", "on", "off"])
def test_reaches_the_worker_config(value):
    config = _build_training_worker_config(_request(gguf_int8_base = value).model_dump())
    assert config["gguf_int8_base"] == value


def test_worker_config_default_for_older_payloads():
    values = _request().model_dump()
    values.pop("gguf_int8_base")
    assert _build_training_worker_config(values)["gguf_int8_base"] == "auto"


@pytest.mark.parametrize("choice, env", [("on", "1"), ("off", "0"), ("ON", "1")])
def test_on_and_off_set_the_env(monkeypatch, choice, env):
    monkeypatch.setenv(ENV, "auto")
    _apply_gguf_int8_base({"gguf_int8_base": choice})
    assert __import__("os").environ[ENV] == env


@pytest.mark.parametrize("config", [{"gguf_int8_base": "auto"}, {}, {"gguf_int8_base": None}])
def test_auto_keeps_the_users_environment(monkeypatch, config):
    monkeypatch.delenv(ENV, raising = False)
    _apply_gguf_int8_base(config)
    assert ENV not in __import__("os").environ
    monkeypatch.setenv(ENV, "1")
    _apply_gguf_int8_base(config)
    assert __import__("os").environ[ENV] == "1"


def test_worker_sets_it_before_importing_unsloth():
    # unsloth reads UNSLOTH_GGUF_LORA_INT8 once at import, so the worker must set it first.
    import inspect
    import re

    from core.training import worker

    source = inspect.getsource(worker.run_training_process)
    applied = source.index("_apply_gguf_int8_base(config)")
    # Every import in the worker entrypoint (the trainer, and with it unsloth, loads later).
    first_import = re.search(r"^\s*(from [\w.]+ import|import [\w.]+)", source, re.M)
    assert first_import is not None and applied < first_import.start()


def test_start_route_forwards_it():
    # /api/train/start builds training_kwargs field by field; the choice must be one of them.
    import ast
    import inspect

    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = [
        ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "gguf_int8_base"
    ]
    assert found == ["request.gguf_int8_base"]
