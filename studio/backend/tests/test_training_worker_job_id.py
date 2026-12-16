# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The worker files activation records under the run, so its config has to carry the run id."""

from types import SimpleNamespace
from unittest.mock import patch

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


def test_only_the_main_rank_captures_activations():
    from core.training import worker

    trainer = SimpleNamespace(is_audio = False, is_audio_vlm = False)
    config = {"enable_activation_capture": True}
    with patch("core.training.parallel_launch.rank", return_value = 0):
        assert worker._activation_capture_on_this_rank(config, trainer)
    with patch("core.training.parallel_launch.rank", return_value = 1):
        assert not worker._activation_capture_on_this_rank(config, trainer)
    with patch("core.training.parallel_launch.rank", return_value = 0):
        assert not worker._activation_capture_on_this_rank({}, trainer)
        assert not worker._activation_capture_on_this_rank(
            config, SimpleNamespace(is_audio = True, is_audio_vlm = False)
        )


def test_pipeline_parallel_runs_do_not_capture(monkeypatch):
    from core.training import worker

    trainer = SimpleNamespace(is_audio = False, is_audio_vlm = False)
    config = {"enable_activation_capture": True}
    with patch("core.training.parallel_launch.rank", return_value = 0):
        for spec, expected in (
            ("pp=2", False),
            ("dp=2,pp=2", False),
            ("dp=2", True),
            ("tp=2", True),
            ("", True),
        ):
            monkeypatch.setenv("UNSLOTH_PARALLEL", spec)
            assert worker._activation_capture_on_this_rank(config, trainer) is expected, spec
