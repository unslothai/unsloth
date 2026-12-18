# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""grpo.kl_cap reaches the training worker as UNSLOTH_GRPO_KL_CAP; unset changes nothing."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from models.training import TrainingStartRequest  # noqa: E402

_ENV = "UNSLOTH_GRPO_KL_CAP"
_REWARDS = [{"type": "numeric_match", "weight": 2.0}]


def _request(**grpo):
    return TrainingStartRequest(
        model_name = "m",
        format_type = "auto",
        training_type = "GRPO",
        eval_steps = 0,
        grpo = {"rewards": _REWARDS, **grpo},
    )


def _worker_config(request):
    # The route hands the worker request.grpo.model_dump(), through _build_training_worker_config.
    from core.training.training import _build_training_worker_config
    return _build_training_worker_config(
        {
            "model_name": "m",
            "rl_method": request.rl_method,
            "grpo": request.grpo.model_dump() if request.grpo is not None else None,
        }
    )


def _apply(config):
    from core.training import worker
    worker._apply_grpo_kl_cap(config)


@pytest.mark.parametrize("value", ["clamp", "linear", "none", " Linear "])
def test_kl_cap_values_are_accepted(value):
    assert _request(kl_cap = value).grpo.kl_cap == value.strip().lower()


@pytest.mark.parametrize("value", ["tanh", "off", 1, True])
def test_bad_kl_cap_is_rejected(value):
    with pytest.raises(ValidationError) as exc:
        _request(kl_cap = value)
    assert any(err["loc"][-1] == "kl_cap" for err in exc.value.errors())


def test_kl_cap_values_match_unsloth_zoo():
    # unsloth_zoo.rl_replacements accepts exactly these (and defaults to clamp).
    from models.training import GRPOSettings

    annotation = GRPOSettings.model_fields["kl_cap"].annotation
    assert set(annotation.__args__[0].__args__) == {"clamp", "linear", "none"}
    assert GRPOSettings.model_fields["kl_cap"].default is None


@pytest.mark.parametrize("value", ["clamp", "linear", "none"])
def test_kl_cap_reaches_the_worker_env(monkeypatch, value):
    monkeypatch.delenv(_ENV, raising = False)
    config = _worker_config(_request(kl_cap = value))
    assert config["grpo"]["kl_cap"] == value
    _apply(config)
    assert os.environ.get(_ENV) == value


def test_kl_cap_overrides_a_server_env(monkeypatch):
    monkeypatch.setenv(_ENV, "clamp")
    _apply(_worker_config(_request(kl_cap = "linear")))
    assert os.environ[_ENV] == "linear"


@pytest.mark.parametrize("preset", [None, "linear"])
def test_unset_kl_cap_leaves_the_env_alone(monkeypatch, preset):
    if preset is None:
        monkeypatch.delenv(_ENV, raising = False)
    else:
        monkeypatch.setenv(_ENV, preset)
    config = _worker_config(_request())
    assert config["grpo"]["kl_cap"] is None
    _apply(config)
    assert os.environ.get(_ENV) == preset


def test_non_grpo_runs_never_set_the_env(monkeypatch):
    monkeypatch.delenv(_ENV, raising = False)
    _apply({"rl_method": None, "grpo": {"kl_cap": "linear"}})
    _apply({"rl_method": "dpo", "grpo": None})
    _apply({})
    assert _ENV not in os.environ


def test_worker_applies_kl_cap_before_unsloth_loads():
    source = (_BACKEND / "core/training/worker.py").read_text(encoding = "utf-8")
    start = source.index("def run_training_process(")
    apply_at = source.index("    _apply_grpo_kl_cap(config)\n", start)
    assert apply_at < source.index("_install_metadata_scan_cache()", start)
