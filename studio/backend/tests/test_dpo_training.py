# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from datasets import Dataset
from fastapi import HTTPException
from pydantic import ValidationError

from core.training.training import TrainingBackend, _build_training_worker_config
from models.training import TrainingStartRequest
from storage import studio_db
from utils.datasets.preference import (
    check_preference_dataset_format,
    format_preference_dataset,
)
from utils.hardware import hardware

_stubbed: list[str] = []
try:
    importlib.import_module("unsloth")
except Exception:
    _unsloth = types.ModuleType("unsloth")
    _unsloth.__spec__ = None
    for _name in ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"):
        setattr(_unsloth, _name, MagicMock())
    sys.modules["unsloth"] = _unsloth
    _stubbed.append("unsloth")

from core.training.trainer import UnslothTrainer  # noqa: E402

for _name in reversed(_stubbed):
    sys.modules.pop(_name, None)


def _request(**overrides) -> dict:
    return {
        "model_name": "unsloth/test-model",
        "training_type": "DPO",
        "format_type": "preference",
        **overrides,
    }


def _preference_dataset() -> Dataset:
    return Dataset.from_list(
        [
            {"question": "What is 2 + 2?", "good": "4", "bad": "5"},
            {"question": "Name a color.", "good": "blue", "bad": "green"},
        ]
    )


def test_preference_dataset_maps_custom_columns_to_trl_schema():
    dataset = format_preference_dataset(
        _preference_dataset(),
        {"question": "prompt", "good": "chosen", "bad": "rejected"},
    )["dataset"]

    assert dataset.column_names == ["prompt", "chosen", "rejected"]
    assert dataset[0] == {
        "prompt": "What is 2 + 2?",
        "chosen": "4",
        "rejected": "5",
    }


def test_preference_check_reports_missing_roles():
    result = check_preference_dataset_format(Dataset.from_dict({"prompt": ["p"]}))

    assert result["requires_manual_mapping"] is True
    assert result["detected_format"] == "preference"
    assert "chosen" in result["warning"]
    assert "rejected" in result["warning"]


def test_preference_check_rejects_duplicate_role_mappings():
    dataset = Dataset.from_dict(
        {"prompt": ["p"], "chosen_a": ["a"], "chosen_b": ["b"], "rejected": ["r"]}
    )
    result = check_preference_dataset_format(
        dataset,
        {"chosen_a": "chosen", "chosen_b": "chosen"},
    )

    assert result["requires_manual_mapping"] is True
    assert result["suggested_mapping"] is None
    assert "mapped more than once" in result["warning"]


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": [{"type": "image", "url": "image.png"}]}],
        [{"role": "user", "content": [{"type": "audio", "url": "audio.wav"}]}],
        [{"role": "user", "content": []}],
        [{"role": "user", "content": 42}],
    ],
)
def test_preference_dataset_rejects_non_text_chat_content(messages):
    prompt = [{"role": "user", "content": "p"}]
    rejected = [{"role": "assistant", "content": "r"}]
    dataset = Dataset.from_dict(
        {"prompt": [prompt], "chosen": [messages], "rejected": [rejected]}
    )

    with pytest.raises(ValueError, match = "text-only chat content"):
        format_preference_dataset(dataset)


def test_preference_dataset_accepts_text_parts_in_chat_content():
    prompt = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Explain this answer."}],
        }
    ]
    chosen = [{"role": "assistant", "content": [{"type": "text", "text": "yes"}]}]
    rejected = [{"role": "assistant", "content": "no"}]
    dataset = Dataset.from_dict(
        {"prompt": [prompt], "chosen": [chosen], "rejected": [rejected]}
    )

    formatted = format_preference_dataset(dataset)["dataset"]
    assert formatted[0] == {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }


@pytest.mark.parametrize(
    ("prompt", "chosen", "rejected"),
    [
        ([{"role": "user", "content": "p"}], "yes", "no"),
        ("p", [{"role": "assistant", "content": "yes"}], "no"),
        ("p", "yes", [{"role": "assistant", "content": "no"}]),
    ],
)
def test_preference_dataset_rejects_mixed_representations(prompt, chosen, rejected):
    dataset = Dataset.from_dict(
        {"prompt": [prompt], "chosen": [chosen], "rejected": [rejected]}
    )

    with pytest.raises(ValueError, match = "same representation"):
        format_preference_dataset(dataset)


def test_preference_dataset_requires_chat_message_roles():
    messages = [{"content": "Missing role"}]
    dataset = Dataset.from_dict(
        {
            "prompt": [messages],
            "chosen": [messages],
            "rejected": [messages],
        }
    )

    with pytest.raises(ValueError, match = "non-empty role"):
        format_preference_dataset(dataset)


def test_dpo_request_defaults_learning_rate_and_beta():
    request = TrainingStartRequest.model_validate(_request())

    assert float(request.learning_rate) == pytest.approx(5e-6)
    assert request.dpo_beta == pytest.approx(0.1)
    assert request.load_in_4bit is True


def test_dpo_request_preserves_explicit_learning_rate_and_positive_beta():
    request = TrainingStartRequest.model_validate(
        _request(learning_rate = "1e-5", dpo_beta = 0.2)
    )

    assert float(request.learning_rate) == pytest.approx(1e-5)
    assert request.dpo_beta == 0.2


def test_dpo_request_accepts_one_explicit_gpu():
    request = TrainingStartRequest.model_validate(
        _request(parallel_mode = "single", gpu_ids = [3])
    )

    assert request.parallel_mode == "single"
    assert request.gpu_ids == [3]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_lora": False}, "adapter method"),
        ({"is_decision": True}, "text generation"),
        ({"drafter": {"enabled": True}}, "Drafter"),
        ({"dataset_streaming": True}, "streaming"),
        ({"is_dataset_image": True}, "text-only"),
        ({"is_dataset_audio": True}, "text-only"),
        ({"is_embedding": True}, "text-only"),
        ({"format_type": "alpaca"}, "format_type"),
        ({"packing": True}, "Packing"),
        ({"train_on_completions": True}, "Packing"),
        ({"gpu_ids": [0, 1]}, "one GPU"),
        ({"parallel_mode": "ddp"}, "single-GPU"),
        (
            {"parallel_mode": "custom", "parallel_spec": "dp=1,tp=1"},
            "single-GPU",
        ),
        ({"vision_image_size": 512}, "vision_image_size"),
    ],
)
def test_dpo_request_rejects_unsupported_options(overrides, message):
    with pytest.raises(ValidationError, match = message):
        TrainingStartRequest.model_validate(_request(**overrides))


@pytest.mark.parametrize("beta", [0.0, -0.01, 1.01, float("nan"), float("inf")])
def test_dpo_request_rejects_invalid_beta(beta):
    with pytest.raises(ValidationError):
        TrainingStartRequest.model_validate(_request(dpo_beta = beta))


def test_worker_config_forwards_dpo_options():
    config = _build_training_worker_config(
        {
            "model_name": "unsloth/test-model",
            "training_type": "DPO",
            "format_type": "preference",
            "load_in_4bit": True,
            "learning_rate": "5e-6",
            "dpo_beta": 0.25,
        }
    )

    assert config["training_type"] == "DPO"
    assert config["load_in_4bit"] is True
    assert config["dpo_beta"] == pytest.approx(0.25)
    assert config["learning_rate"] == "5e-6"


def test_dpo_rejects_mlx_platform(monkeypatch):
    monkeypatch.delenv("NO_PROXY", raising = False)
    monkeypatch.delenv("no_proxy", raising = False)
    from routes import training as training_routes

    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType.MLX)

    with pytest.raises(HTTPException, match = "MLX"):
        training_routes._validate_training_platform(
            TrainingStartRequest.model_validate(_request())
        )


def test_dpo_gpu_selection_rejects_explicit_multigpu():
    with pytest.raises(ValueError, match = "one GPU"):
        hardware.prepare_gpu_selection(
            [0, 1], model_name = "unsloth/test-model", training_type = "DPO"
        )


def test_dpo_gpu_selection_rejects_automatic_multigpu(monkeypatch):
    monkeypatch.setattr(
        hardware,
        "auto_select_gpu_ids",
        lambda *args, **kwargs: ([0, 1], {"selection_mode": "auto"}),
    )

    with pytest.raises(ValueError, match = "automatic selection requires 2 GPUs"):
        hardware.prepare_gpu_selection(
            None, model_name = "unsloth/test-model", training_type = "DPO"
        )


def test_dpo_automatic_gpu_selection_uses_capacity_checked_path(monkeypatch):
    captured = {}

    def auto_select(*args, **kwargs):
        captured.update(kwargs)
        return [2], {"selection_mode": "auto", "required_gb": 12.0}

    monkeypatch.setattr(hardware, "auto_select_gpu_ids", auto_select)

    selected, metadata = hardware.prepare_gpu_selection(
        None,
        model_name = "unsloth/test-model",
        training_type = "DPO",
        load_in_4bit = True,
        batch_size = 2,
        max_seq_length = 4096,
    )

    assert selected == [2]
    assert metadata["required_gb"] == 12.0
    assert captured["training_type"] == "DPO"
    assert captured["load_in_4bit"] is True
    assert captured["max_seq_length"] == 4096


def test_dpo_gpu_selection_rejects_unresolved_multigpu_visibility(monkeypatch):
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.CUDA)
    monkeypatch.setattr(hardware, "get_visible_gpu_count", lambda: 2)
    monkeypatch.setattr(
        hardware,
        "auto_select_gpu_ids",
        lambda *args, **kwargs: (None, {"selection_mode": "inherit_parent_visible"}),
    )

    with pytest.raises(ValueError, match = "single visible GPU"):
        hardware.prepare_gpu_selection(
            None, model_name = "unsloth/test-model", training_type = "DPO"
        )


def test_vision_capability_survives_text_only_dataset_detection(monkeypatch):
    import transformers

    import core.training.trainer as trainer_module

    monkeypatch.setattr(
        trainer_module, "detect_audio_type_checked", lambda *args, **kwargs: (None, True)
    )
    monkeypatch.setattr(trainer_module, "is_vision_model", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    trainer = UnslothTrainer()

    trainer.pre_detect_and_load_tokenizer(
        "unsloth/test-vision-model", is_dataset_image = False
    )

    assert trainer._is_vision_model is True
    assert trainer.is_vlm is False


def test_dpo_trainer_uses_preference_config_without_sft_collation(
    tmp_path, monkeypatch
):
    import trl

    captured = {}

    class FakeDPOConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class FakeDPOTrainer:
        def __init__(self, **kwargs):
            captured["trainer"] = kwargs
            self.resume_from_checkpoint = None

        def add_callback(self, callback):
            pass

        def remove_callback(self, callback_cls):
            pass

        def train(self, resume_from_checkpoint = None):
            self.resume_from_checkpoint = resume_from_checkpoint

    FakeDPOTrainer.__name__ = "UnslothDPOTrainer"
    monkeypatch.setattr(trl, "DPOConfig", FakeDPOConfig)
    monkeypatch.setattr(trl, "DPOTrainer", FakeDPOTrainer)
    monkeypatch.setattr("core.training.trainer.is_bfloat16_supported", lambda: True)
    monkeypatch.setattr(
        "utils.datasets.online_tokenization.host_memory_snapshot", lambda: (2, 1)
    )
    monkeypatch.setattr(
        "utils.datasets.online_tokenization.host_memory_fork_veto",
        lambda *_: "host memory pressure",
    )
    worker_requests = []

    def fake_dataset_map_num_proc(desired = None, *, serial_as_none = True):
        worker_requests.append((desired, serial_as_none))
        return desired

    monkeypatch.setattr(
        "core.training.trainer.dataset_map_num_proc", fake_dataset_map_num_proc
    )

    trainer = UnslothTrainer()
    trainer.model = SimpleNamespace(max_seq_length = 4096)
    trainer.tokenizer = object()
    trainer._use_gradient_checkpointing = "none"
    trainer._create_progress_callback = lambda: object()
    trainer._preflight_first_batch = lambda: None
    finalized = []
    trainer._finalize_training = lambda output_dir, label: finalized.append(label)
    dataset = _preference_dataset()

    trainer._train_dpo(
        {"dataset": dataset},
        str(tmp_path),
        {
            "max_seq_length": 8192,
            "batch_size": 2,
            "gradient_accumulation_steps": 3,
            "num_epochs": 2,
            "learning_rate": "5e-6",
            "dpo_beta": 0.2,
            "max_grad_norm": 0,
            "resume_from_checkpoint": "checkpoint-10",
        },
    )

    config = captured["config"]
    assert config["max_length"] == 4096
    assert config["truncation_mode"] == "keep_end"
    assert config["beta"] == pytest.approx(0.2)
    assert config["gradient_checkpointing"] is False
    assert config["dataset_num_proc"] == 1
    assert worker_requests == [(1, False)]
    assert "max_grad_norm" not in config
    assert "packing" not in config
    assert captured["trainer"]["train_dataset"] is dataset
    assert "data_collator" not in captured["trainer"]
    assert trainer.trainer.resume_from_checkpoint == "checkpoint-10"
    assert finalized == ["DPO"]

    with pytest.raises(ValueError, match = "greater than 0"):
        trainer._train_dpo(
            {"dataset": dataset},
            str(tmp_path),
            {"dpo_beta": 0},
        )


def test_dpo_trainer_attaches_early_stopping_and_restores_best_weights(tmp_path, monkeypatch):
    import torch
    import trl

    class FakeDPOConfig(SimpleNamespace):
        pass

    class FakeDPOTrainer:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            self.args = kwargs["args"]
            self.eval_dataset = kwargs.get("eval_dataset")
            self.callbacks = []
            self.early_stopping = None
            self.stop_control = None

        def add_callback(self, callback):
            self.callbacks.append(callback)

        def remove_callback(self, callback_cls):
            pass

        def train(self, resume_from_checkpoint = None):
            callback = next(
                callback
                for callback in self.callbacks
                if hasattr(callback, "early_stopping_patience")
                or hasattr(callback, "patience")
            )
            self.early_stopping = callback
            state = SimpleNamespace(
                global_step = 1,
                max_steps = 10,
                is_world_process_zero = True,
            )
            control = SimpleNamespace(should_training_stop = False)
            callback.on_evaluate(
                None,
                state,
                control,
                metrics = {"eval_loss": 1.0},
                model = self.model,
            )
            with torch.no_grad():
                self.model.weight.fill_(2.0)
            state.global_step = 2
            callback.on_evaluate(
                None,
                state,
                control,
                metrics = {"eval_loss": 2.0},
                model = self.model,
            )
            callback.on_train_end(None, state, control, model = self.model)
            self.stop_control = control

    FakeDPOTrainer.__name__ = "UnslothDPOTrainer"
    monkeypatch.setattr(trl, "DPOConfig", FakeDPOConfig)
    monkeypatch.setattr(trl, "DPOTrainer", FakeDPOTrainer)
    monkeypatch.setattr("core.training.trainer.is_bfloat16_supported", lambda: True)

    weight = torch.nn.Parameter(torch.tensor([1.0]))
    trainer = UnslothTrainer()
    trainer.model = SimpleNamespace(
        max_seq_length = 4096,
        weight = weight,
        named_parameters = lambda: iter([("weight", weight)]),
    )
    trainer.tokenizer = object()
    trainer._create_progress_callback = lambda: object()
    trainer._preflight_first_batch = lambda: None
    trainer._finalize_training = lambda output_dir, label: None

    trainer._train_dpo(
        _preference_dataset(),
        str(tmp_path),
        {
            "eval_dataset": _preference_dataset(),
            "eval_steps": 0.5,
            "early_stopping_patience": 1,
            "dpo_beta": 0.1,
        },
    )

    callback = trainer.trainer.early_stopping
    assert callback is not None
    assert callback.best_step == 1
    assert callback.stopped_at == 2
    assert callback.restored is True
    assert trainer.trainer.stop_control.should_training_stop is True
    assert weight.item() == pytest.approx(1.0)


def test_dpo_trainer_disables_empty_evaluation_dataset(tmp_path, monkeypatch):
    import trl

    captured = {}

    class FakeDPOConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class FakeDPOTrainer:
        def __init__(self, **kwargs):
            captured["trainer"] = kwargs

        def add_callback(self, callback):
            pass

        def remove_callback(self, callback_cls):
            pass

        def train(self, resume_from_checkpoint = None):
            pass

    FakeDPOTrainer.__name__ = "UnslothDPOTrainer"
    monkeypatch.setattr(trl, "DPOConfig", FakeDPOConfig)
    monkeypatch.setattr(trl, "DPOTrainer", FakeDPOTrainer)
    monkeypatch.setattr("core.training.trainer.is_bfloat16_supported", lambda: True)

    trainer = UnslothTrainer()
    trainer.model = SimpleNamespace(max_seq_length = "unknown")
    trainer.tokenizer = object()
    trainer._create_progress_callback = lambda: object()
    trainer._preflight_first_batch = lambda: None
    trainer._finalize_training = lambda output_dir, label: None

    trainer._train_dpo(
        _preference_dataset(),
        str(tmp_path),
        {"eval_dataset": [], "eval_steps": 0.5},
    )

    assert "eval_dataset" not in captured["trainer"]
    assert "eval_strategy" not in captured["config"]
    assert any("empty" in warning for warning in trainer.training_progress.warnings)


def test_dpo_reward_metrics_are_filtered_and_deduplicated():
    backend = TrainingBackend()

    def event(step, metrics):
        return {
            "type": "progress",
            "step": step,
            "loss": 0.5,
            "learning_rate": 5e-6,
            "epoch": 0.1,
            "total_steps": 10,
            "dpo_metrics": metrics,
        }

    backend._handle_event(
        event(
            1,
            {
                "dpo_chosen_rewards": 0.2,
                "dpo_rejected_rewards": -0.1,
                "dpo_reward_margins": float("nan"),
                "not_dpo": 4,
            },
        )
    )
    backend._handle_event(event(1, {"dpo_chosen_rewards": 0.3}))
    backend._handle_event(event(2, {"dpo_chosen_rewards": 0.4}))

    assert backend._progress.dpo_metrics == {"dpo_chosen_rewards": 0.4}
    assert backend.dpo_metric_history["dpo_chosen_rewards"] == [0.3, 0.4]
    assert backend.dpo_metric_step_history["dpo_chosen_rewards"] == [1, 2]
    assert backend.dpo_metric_history["dpo_rejected_rewards"] == [-0.1]


def test_dpo_progress_callback_preserves_eval_reward_metrics():
    trainer = UnslothTrainer()
    trainer.training_start_time = None
    trainer.training_progress = SimpleNamespace(total_steps = 10)
    captured = {}
    trainer._update_progress = lambda **kwargs: captured.update(kwargs)
    callback = trainer._create_progress_callback()
    state = SimpleNamespace(global_step = 2, epoch = 0.1, num_input_tokens_seen = 100)

    callback.on_log(
        None,
        state,
        None,
        logs = {
            "eval_loss": 0.4,
            "eval_rewards/chosen": 0.2,
            "eval_rewards/rejected": -0.1,
            "eval_rewards/margins": 0.3,
            "eval_rewards/accuracies": 0.75,
        },
    )

    assert captured["dpo_metrics"] == {
        "dpo_eval_chosen_rewards": 0.2,
        "dpo_eval_rejected_rewards": -0.1,
        "dpo_eval_reward_margins": 0.3,
        "dpo_eval_reward_accuracies": 0.75,
    }


def test_dpo_status_and_metrics_routes_preserve_per_metric_steps(monkeypatch):
    monkeypatch.delenv("NO_PROXY", raising = False)
    monkeypatch.delenv("no_proxy", raising = False)
    from routes import training as training_routes

    backend = TrainingBackend()
    backend.current_job_id = "dpo-job"
    backend.step_history.extend([1, 3])
    backend.dpo_metric_history["dpo_chosen_rewards"] = [0.2, 0.4]
    backend.dpo_metric_step_history["dpo_chosen_rewards"] = [1, 3]
    backend.dpo_metric_history["dpo_rejected_rewards"] = [-0.1]
    backend.dpo_metric_step_history["dpo_rejected_rewards"] = [2]
    monkeypatch.setattr(training_routes, "get_training_backend", lambda: backend)
    monkeypatch.setattr(training_routes, "job_is_foreign", lambda current: False)

    status = training_routes._build_training_status(
        backend, training_routes._training_status_identity(backend), False
    )
    metrics = asyncio.run(
        training_routes.get_training_metrics(
            expected_job_id = "dpo-job", current_subject = "test"
        )
    )

    assert status.metric_history["dpo_chosen_rewards"] == [0.2, 0.4]
    assert status.metric_history["dpo_chosen_rewards_steps"] == [1, 3]
    assert status.metric_history["dpo_rejected_rewards_steps"] == [2]
    assert metrics.dpo_metric_history["dpo_chosen_rewards"] == [0.2, 0.4]
    assert metrics.dpo_metric_step_history["dpo_chosen_rewards"] == [1, 3]
    assert metrics.dpo_metric_step_history["dpo_rejected_rewards"] == [2]


def test_dpo_sse_replay_uses_each_steps_recorded_metrics(monkeypatch):
    monkeypatch.delenv("NO_PROXY", raising = False)
    monkeypatch.delenv("no_proxy", raising = False)
    from routes import training as training_routes

    class ReplayRequest:
        headers = {"last-event-id": "1"}

        async def is_disconnected(self):
            return False

    backend = TrainingBackend()
    backend.current_job_id = "dpo-job"
    backend.step_history.extend([1, 2, 3])
    backend.loss_history.extend([0.5, 0.4, 0.3])
    backend.lr_history.extend([5e-6, 5e-6, 5e-6])
    backend.dpo_metric_history.update(
        {
            "dpo_chosen_rewards": [0.1, 0.2, 0.4],
            "dpo_rejected_rewards": [-0.1, -0.2],
        }
    )
    backend.dpo_metric_step_history.update(
        {
            "dpo_chosen_rewards": [1, 2, 3],
            "dpo_rejected_rewards": [1, 2],
        }
    )
    backend._progress = SimpleNamespace(
        step = 3,
        total_steps = 10,
        epoch = 0.3,
        dpo_metrics = {
            "dpo_chosen_rewards": 0.4,
            "dpo_rejected_rewards": -0.2,
        },
    )
    backend.is_training_active = lambda: False
    monkeypatch.setattr(training_routes, "get_training_backend", lambda: backend)
    monkeypatch.setattr(training_routes, "job_is_foreign", lambda current: False)

    async def collect():
        response = await training_routes.stream_training_progress(
            ReplayRequest(),
            expected_job_id = "dpo-job",
            current_subject = "test",
        )
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        return "".join(chunks)

    raw = asyncio.run(asyncio.wait_for(collect(), 5))
    replayed = []
    for block in raw.split("\n\n"):
        data = next(
            (line[6:] for line in block.splitlines() if line.startswith("data: ")),
            None,
        )
        event = next(
            (line[7:] for line in block.splitlines() if line.startswith("event: ")),
            None,
        )
        if event == "progress" and data is not None:
            payload = json.loads(data)
            if payload["step"] > 1:
                replayed.append(payload)

    assert [payload["step"] for payload in replayed] == [2, 3]
    assert replayed[0]["dpo_metrics"] == {
        "dpo_chosen_rewards": 0.2,
        "dpo_rejected_rewards": -0.2,
    }
    assert replayed[1]["dpo_metrics"] == {"dpo_chosen_rewards": 0.4}


def test_dpo_metric_upsert_merges_partial_snapshots():
    studio_db.create_run(
        "dpo-run",
        "unsloth/test-model",
        "test-dataset",
        "{}",
        "2026-01-01T00:00:00Z",
        2,
    )
    studio_db.insert_metrics_batch(
        "dpo-run",
        [
            {
                "step": 1,
                "loss": 0.5,
                "extra_metrics": {
                    "dpo_chosen_rewards": 0.2,
                    "dpo_rejected_rewards": -0.1,
                },
            }
        ],
    )
    studio_db.insert_metrics_batch(
        "dpo-run", [{"step": 1, "extra_metrics": {"dpo_chosen_rewards": 0.3}}]
    )
    studio_db.insert_metrics_batch("dpo-run", [{"step": 1, "extra_metrics": {}}])

    metrics = studio_db.get_run_metrics("dpo-run")
    assert metrics["dpo_metric_history"] == {
        "dpo_chosen_rewards": [0.3],
        "dpo_rejected_rewards": [-0.1],
    }
    assert metrics["dpo_metric_step_history"] == {
        "dpo_chosen_rewards": [1],
        "dpo_rejected_rewards": [1],
    }


def test_dpo_metric_upsert_merges_duplicate_steps_in_one_batch():
    studio_db.create_run(
        "dpo-batch-run",
        "unsloth/test-model",
        "test-dataset",
        "{}",
        "2026-01-01T00:00:00Z",
        1,
    )
    studio_db.insert_metrics_batch(
        "dpo-batch-run",
        [
            {
                "step": 1,
                "loss": 0.5,
                "extra_metrics": {
                    "dpo_chosen_rewards": 0.2,
                    "dpo_rejected_rewards": -0.1,
                },
            },
            {"step": 1, "eval_loss": 0.4, "extra_metrics": {}},
            {"step": 1, "extra_metrics": {"dpo_chosen_rewards": 0.3}},
        ],
    )

    metrics = studio_db.get_run_metrics("dpo-batch-run")
    assert metrics["dpo_metric_history"] == {
        "dpo_chosen_rewards": [0.3],
        "dpo_rejected_rewards": [-0.1],
    }
    assert metrics["dpo_metric_step_history"] == {
        "dpo_chosen_rewards": [1],
        "dpo_rejected_rewards": [1],
    }


def test_dpo_metric_batch_preserves_newer_values_over_existing_row():
    studio_db.create_run(
        "dpo-existing-batch-run",
        "unsloth/test-model",
        "test-dataset",
        "{}",
        "2026-01-01T00:00:00Z",
        1,
    )
    studio_db.insert_metrics_batch(
        "dpo-existing-batch-run",
        [
            {
                "step": 1,
                "extra_metrics": {
                    "dpo_chosen_rewards": 0.1,
                    "dpo_rejected_rewards": -0.2,
                },
            }
        ],
    )
    studio_db.insert_metrics_batch(
        "dpo-existing-batch-run",
        [
            {"step": 1, "extra_metrics": {"dpo_chosen_rewards": 0.2}},
            {"step": 1, "extra_metrics": {}},
        ],
    )

    metrics = studio_db.get_run_metrics("dpo-existing-batch-run")
    assert metrics["dpo_metric_history"] == {
        "dpo_chosen_rewards": [0.2],
        "dpo_rejected_rewards": [-0.2],
    }
    assert metrics["dpo_metric_step_history"] == {
        "dpo_chosen_rewards": [1],
        "dpo_rejected_rewards": [1],
    }


def test_dpo_adapter_metadata_marks_training_method(tmp_path):
    adapter_path = tmp_path / "adapter_config.json"
    adapter_path.write_text(json.dumps({"r": 16}), encoding = "utf-8")
    trainer = UnslothTrainer()
    trainer.is_dpo = True

    trainer._patch_adapter_config(str(tmp_path))

    assert json.loads(adapter_path.read_text(encoding = "utf-8"))[
        "unsloth_training_method"
    ] == "DPO"
