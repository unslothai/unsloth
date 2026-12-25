# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The worker files activation records under the run, so its config has to carry the run id."""

import importlib
import queue
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from core.training.training import TrainingBackend


class _DummyProcess:
    pid = 4321

    def start(self):
        return None

    def is_alive(self):
        return True


class _DummyThread:
    def start(self):
        return None

    def is_alive(self):
        return True


def _start(**kwargs):
    seen = {}

    def spec(module, function, cache_env, payload):
        seen.update(payload["config"])
        return (), {}

    with (
        patch("core.training.training.prepare_gpu_selection", return_value = ([0], {})),
        patch("core.training.training._CTX.Queue", side_effect = [object(), object()]),
        patch("core.training.training._CTX.Process", return_value = _DummyProcess()),
        patch("core.training.training.threading.Thread", return_value = _DummyThread()),
        patch("core.training.training.account_process_spec", side_effect = spec),
        # A CUDA host: capture is cleared on the MLX trainer.
        patch("core.training.training.is_apple_silicon_training_platform", return_value = False),
        patch("core.training.training.get_device", return_value = SimpleNamespace(value = "cuda")),
    ):
        assert TrainingBackend().start_training(
            job_id = "run-123",
            model_name = "unsloth/test",
            training_type = "LoRA/QLoRA",
            enable_activation_capture = True,
            **kwargs,
        )
    return seen


def test_the_worker_config_carries_the_job_id():
    seen = _start()
    assert seen["job_id"] == "run-123"
    assert seen["enable_activation_capture"] is True


def test_a_multi_lora_batch_runs_without_capture():
    # The multi-LoRA trainer has no capture hooks, so neither the batch nor a member may claim it.
    member = {
        "model_name": "unsloth/test",
        "training_type": "LoRA/QLoRA",
        "enable_activation_capture": True,
    }
    seen = _start(batch_members = [{"run_id": "run-123", **member}, {"run_id": "run-456", **member}])
    assert seen["enable_activation_capture"] is False
    assert all(m["config"]["enable_activation_capture"] is False for m in seen["batch_members"])


def _load_capture():
    """The real capture module without the unsloth package import, which needs unsloth_zoo."""
    package = ModuleType("_capture_under_test")
    package.__path__ = [str(Path(__file__).resolve().parents[3] / "unsloth")]
    sys.modules.setdefault(package.__name__, package)
    return importlib.import_module("_capture_under_test.activation_capture")


def _attach(
    rank = 0,
    is_audio = False,
    model = None,
    **config,
):
    from core.training import worker

    if model is None:
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(2, 2))])
    trainer = SimpleNamespace(
        is_audio = is_audio, is_audio_vlm = False, model = model, extra_hf_callbacks = []
    )
    events = queue.Queue()
    config = {"enable_activation_capture": True, "job_id": "run-123", **config}
    modules = {"unsloth": ModuleType("unsloth"), "unsloth.activation_capture": _load_capture()}
    with (
        patch.dict(sys.modules, modules),
        patch("core.training.parallel_launch.rank", return_value = rank),
    ):
        worker._attach_activation_capture(config, trainer, events)
    return len(trainer.extra_hf_callbacks), [e["message"] for e in events.queue]


@pytest.mark.parametrize("spec", ["", "dp=2", "tp=2", "tp=2,cp=1"])
def test_the_main_rank_captures(monkeypatch, spec):
    monkeypatch.setenv("UNSLOTH_PARALLEL", spec)
    assert _attach() == (1, [])


def test_other_ranks_and_runs_without_the_setting_stay_silent():
    assert _attach(rank = 1) == (0, [])
    assert _attach(rank = 1, is_audio = True) == (0, [])
    assert _attach(enable_activation_capture = False) == (0, [])


@pytest.mark.parametrize(
    "spec, layout",
    [
        ("pp=2", "pipeline-parallel"),
        ("dp=2,pp=2", "pipeline-parallel"),
        ("cp=2", "context-parallel"),
        ("fsdp=1,cp_size=2", "context-parallel"),
    ],
)
def test_a_run_whose_main_rank_sees_only_part_of_the_model_or_text_records_nothing(
    monkeypatch, spec, layout
):
    monkeypatch.setenv("UNSLOTH_PARALLEL", spec)
    attached, (message,) = _attach()
    assert attached == 0 and layout in message


def test_an_audio_model_or_one_without_decoder_layers_is_told_too():
    for kwargs in ({"is_audio": True}, {"model": torch.nn.Linear(2, 2)}):
        attached, (message,) = _attach(**kwargs)
        assert attached == 0 and "Interpretability" in message
