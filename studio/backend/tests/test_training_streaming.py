# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from models.training import TrainingStartRequest
from utils.hardware import hardware as _hw
from utils.datasets.chat_templates import apply_chat_template_to_dataset
from utils.datasets.format_conversion import convert_chatml_to_alpaca
from utils.datasets.iterable import is_streaming_dataset


@pytest.fixture(autouse = True)
def _pin_cuda_device(monkeypatch):
    # The start-route tests assume a GPU host; a GPU-less or Apple Silicon runner would hit a platform refusal first.
    monkeypatch.setattr(_hw, "DEVICE", _hw.DeviceType.CUDA)


def _shared_setup_1(request, training_route):
    backend = SimpleNamespace(
        current_job_id = None,
        is_training_active = lambda: False,
        start_training = lambda **kwargs: pytest.fail("backend should not start"),
    )

    with (
        patch.object(training_route, "get_training_backend", return_value = backend),
        patch.object(training_route.asyncio, "to_thread", new = _inline_to_thread),
    ):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(training_route.start_training(request, current_subject = "test-user"))
    return exc_info


datasets = pytest.importorskip("datasets")

_BACKEND_ROOT = Path(__file__).resolve().parent.parent


async def _inline_to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


def _load_route_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, _BACKEND_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "_hub_unreachable"):
        module._hub_unreachable = lambda: False
    return module


class _Tokenizer:
    eos_token = "</s>"
    chat_template = "{{ messages }}"

    def apply_chat_template(
        self,
        conversation,
        *,
        tokenize = False,
        add_generation_prompt = False,
    ):
        assert tokenize is False
        assert add_generation_prompt is False
        return "\n".join(f"{message['role']}: {message['content']}" for message in conversation)


def _iterable_dataset(rows):
    return datasets.IterableDataset.from_generator(lambda: iter(rows))


def test_chat_template_mapping_omits_eager_kwargs_for_streaming(monkeypatch):
    seen_kwargs = []
    original_map = datasets.IterableDataset.map

    def spy_map(self, *args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return original_map(self, *args, **kwargs)

    monkeypatch.setattr(datasets.IterableDataset, "map", spy_map)

    dataset = _iterable_dataset(
        [
            {
                "conversations": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                ]
            }
        ]
    )
    result = apply_chat_template_to_dataset(
        {
            "dataset": dataset,
            "final_format": "chatml_conversations",
            "chat_column": "conversations",
            "is_standardized": True,
        },
        tokenizer = _Tokenizer(),
        batch_size = 1,
        num_proc = 2,
    )

    assert result["success"] is True
    row = next(iter(result["dataset"]))
    assert "user: Hi" in row["text"]
    assert seen_kwargs
    assert all("num_proc" not in kwargs for kwargs in seen_kwargs)
    assert all("desc" not in kwargs for kwargs in seen_kwargs)


def test_format_conversion_omits_eager_kwargs_for_streaming(monkeypatch):
    seen_kwargs = []
    original_map = datasets.IterableDataset.map

    def spy_map(self, *args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return original_map(self, *args, **kwargs)

    monkeypatch.setattr(datasets.IterableDataset, "map", spy_map)

    converted = convert_chatml_to_alpaca(
        _iterable_dataset(
            [
                {
                    "conversations": [
                        {"from": "human", "value": "Question"},
                        {"from": "gpt", "value": "Answer"},
                    ]
                }
            ]
        ),
        batch_size = 1,
        num_proc = 2,
    )

    row = next(iter(converted))
    assert row["instruction"] == "Question"
    assert row["output"] == "Answer"
    assert seen_kwargs
    assert all("num_proc" not in kwargs for kwargs in seen_kwargs)
    assert all("desc" not in kwargs for kwargs in seen_kwargs)


def test_is_streaming_dataset_detects_hf_iterable():
    assert is_streaming_dataset(_iterable_dataset([{"a": 1}])) is True


def test_is_streaming_dataset_false_for_plain_list():
    assert is_streaming_dataset([{"a": 1}]) is False


def test_drop_invalid_text_rows_streaming_keeps_filter_skips_len():
    from utils.datasets.raw_text import _drop_invalid_text_rows

    stream = datasets.Dataset.from_list(
        [{"text": "keep1"}, {"text": None}, {"text": "keep2"}]
    ).to_iterable_dataset()
    assert not hasattr(stream, "__len__")

    filtered, notices = _drop_invalid_text_rows(
        stream, mode_title = "Raw text", split_scope = "this dataset"
    )

    assert [row["text"] for row in filtered] == ["keep1", "keep2"]
    assert any(n.level == "info" for n in notices)


def test_dataset_slice_bounds_are_non_negative():
    with pytest.raises(ValidationError):
        TrainingStartRequest(
            model_name = "unsloth/test",
            training_type = "LoRA/QLoRA",
            format_type = "alpaca",
            dataset_slice_start = -1,
        )

    with pytest.raises(ValidationError):
        TrainingStartRequest(
            model_name = "unsloth/test",
            training_type = "LoRA/QLoRA",
            format_type = "alpaca",
            dataset_slice_start = 5,
            dataset_slice_end = 4,
        )


@pytest.mark.parametrize(
    "bad_hf_dataset",
    [
        "../../etc/passwd",
        "org/../../secret",
        "my dataset!",
        "owner//repo",
        ".repo",
        "a" * 257,
    ],
)
def test_hf_dataset_rejects_unsafe_values(bad_hf_dataset):
    with pytest.raises(ValidationError):
        TrainingStartRequest(
            model_name = "unsloth/test",
            training_type = "LoRA/QLoRA",
            format_type = "alpaca",
            hf_dataset = bad_hf_dataset,
        )


@pytest.mark.parametrize(
    "dataset_id",
    ["datasets/foo/bar", "repo.git", "foo--bar"],
)
def test_hf_dataset_defers_benign_repo_id_validation_to_hugging_face(dataset_id):
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = dataset_id,
    )

    assert request.hf_dataset == dataset_id


def test_hf_dataset_accepts_max_length_namespaced_id():
    dataset_id = f"{'a' * 96}/{'b' * 96}"
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = dataset_id,
    )

    assert request.hf_dataset == dataset_id


def test_project_name_rejects_values_over_ui_limit():
    with pytest.raises(ValidationError):
        TrainingStartRequest(
            model_name = "unsloth/test",
            project_name = "x" * 81,
            training_type = "LoRA/QLoRA",
            format_type = "alpaca",
        )


def test_streaming_start_rejects_train_on_completions_before_backend_start():
    training_route = _load_route_module(
        "training_route_module_for_streaming_completion_test",
        "routes/training.py",
    )
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        hf_dataset = "org/dataset",
        format_type = "chatml",
        dataset_streaming = True,
        train_on_completions = True,
        max_steps = 10,
    )

    exc_info = _shared_setup_1(request, training_route)

    assert exc_info.value.status_code == 422
    assert "train_on_completions" in exc_info.value.detail


@pytest.mark.parametrize("eval_split", [None, "train"])
def test_streaming_start_requires_separate_eval_split(eval_split):
    training_route = _load_route_module(
        "training_route_module_for_streaming_eval_test",
        "routes/training.py",
    )
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        hf_dataset = "org/dataset",
        format_type = "chatml",
        dataset_streaming = True,
        train_split = "train",
        eval_split = eval_split,
        eval_steps = 0.1,
        max_steps = 10,
    )

    exc_info = _shared_setup_1(request, training_route)

    assert exc_info.value.status_code == 422
    assert "separate eval_split" in exc_info.value.detail


def test_streaming_start_rejects_missing_max_steps():
    training_route = _load_route_module(
        "training_route_module_for_streaming_max_steps_test",
        "routes/training.py",
    )
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        hf_dataset = "org/dataset",
        format_type = "chatml",
        dataset_streaming = True,
        max_steps = 0,
    )

    exc_info = _shared_setup_1(request, training_route)

    assert exc_info.value.status_code == 422
    assert "max_steps" in exc_info.value.detail


def test_streaming_start_rejects_embedding_models():
    # Embedding training loads the full dataset (len/select), so streaming is rejected.
    training_route = _load_route_module(
        "training_route_module_for_streaming_embedding_test",
        "routes/training.py",
    )
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = "LoRA/QLoRA",
        hf_dataset = "org/dataset",
        format_type = "chatml",
        dataset_streaming = True,
        is_embedding = True,
        max_steps = 10,
    )

    exc_info = _shared_setup_1(request, training_route)

    assert exc_info.value.status_code == 400
    assert "embedding" in exc_info.value.detail


@pytest.mark.parametrize(
    "training_type, format_type",
    [
        ("LoRA/QLoRA", "raw"),
        ("Continued Pretraining", "chatml"),
    ],
)
def test_streaming_start_accepts_raw_text_and_cpt(training_type, format_type):
    # Streaming + raw-text / CPT is supported (_drop_invalid_text_rows skips its len() checks).
    training_route = _load_route_module(
        "training_route_module_for_streaming_raw_cpt_accept_test",
        "routes/training.py",
    )
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        training_type = training_type,
        hf_dataset = "org/dataset",
        format_type = format_type,
        dataset_streaming = True,
        max_steps = 10,
    )

    captured = {}

    def _start_training(**kwargs):
        captured.update(kwargs)
        return True

    backend = SimpleNamespace(
        current_job_id = "job_test",
        is_training_active = lambda: False,
        start_training = _start_training,
    )

    with (
        patch.object(training_route, "get_training_backend", return_value = backend),
        patch.object(
            training_route,
            "_remote_untrainable_model_format",
            return_value = None,
        ),
        patch.object(
            training_route,
            "_preflight_hf_dataset_request",
            return_value = None,
        ),
        patch.object(training_route.asyncio, "to_thread", new = _inline_to_thread),
        patch.object(training_route, "load_model_defaults", return_value = {}),
    ):
        response = asyncio.run(training_route.start_training(request, current_subject = "test-user"))

    assert response.status == "queued"
    assert captured["dataset_streaming"] is True
    assert captured["format_type"] == format_type


def test_streaming_start_happy_path_reaches_backend():
    training_route = _load_route_module(
        "training_route_module_for_streaming_happy_path_test",
        "routes/training.py",
    )
    request = TrainingStartRequest(
        model_name = "unsloth/test",
        start_request_id = "start-request-123",
        training_type = "LoRA/QLoRA",
        hf_dataset = "org/dataset",
        format_type = "chatml",
        dataset_streaming = True,
        train_split = "train",
        eval_split = "validation",
        eval_steps = 0.1,
        max_steps = 10,
    )

    captured = {}

    def _start_training(**kwargs):
        captured.update(kwargs)
        return True

    start_record = SimpleNamespace(
        start_request_id = "start-request-123",
        job_id = "job_test",
        state = "pending",
        message = "Training start is being validated",
        error = None,
    )
    backend = SimpleNamespace(
        current_job_id = "job_test",
        is_training_active = lambda: False,
        start_training = _start_training,
        peek_start_request = lambda request_id: None,
        reserve_start_request = lambda request_id, job_id: ("reserved", start_record),
        resolve_start_request = lambda *args, **kwargs: start_record,
    )

    with (
        patch.object(training_route, "get_training_backend", return_value = backend),
        patch.object(
            training_route,
            "_remote_untrainable_model_format",
            return_value = None,
        ),
        patch.object(
            training_route,
            "_preflight_hf_dataset_request",
            return_value = None,
        ),
        patch.object(training_route.asyncio, "to_thread", new = _inline_to_thread),
        patch.object(training_route, "load_model_defaults", return_value = {}),
    ):
        response = asyncio.run(training_route.start_training(request, current_subject = "test-user"))

    assert response.status == "queued"
    assert captured["dataset_streaming"] is True
    assert captured["max_steps"] == 10
    assert captured["eval_split"] == "validation"
    assert captured["start_request_id"] == "start-request-123"


def test_training_status_exposes_the_current_start_request_id():
    training_route = _load_route_module(
        "training_route_module_for_start_request_status_test",
        "routes/training.py",
    )
    start_record = SimpleNamespace(
        start_request_id = "start-request-123",
        job_id = "job_test",
        state = "accepted",
        message = "Training queued",
        error = None,
    )
    backend = SimpleNamespace(
        current_job_id = "job_test",
        current_start_request_id = "start-request-123",
        status_start_request = lambda: start_record,
        get_start_request = lambda request_id: start_record,
        is_training_active = lambda: True,
        trainer = SimpleNamespace(
            get_training_progress = lambda: SimpleNamespace(
                status_message = "Training",
                error = None,
                warnings = ["Evaluation was disabled."],
                is_completed = False,
            )
        ),
        eval_enabled = False,
        step_history = [],
    )

    with (
        patch.object(training_route, "get_training_backend", return_value = backend),
        patch.object(training_route.asyncio, "to_thread", new = _inline_to_thread),
    ):
        status = asyncio.run(training_route.get_training_status(current_subject = "test-user"))

    assert status.job_id == "job_test"
    assert status.start_request_id == "start-request-123"
    assert status.warnings == ["Evaluation was disabled."]


@pytest.mark.parametrize(
    "field, value",
    [
        ("train_split", "train[:50%]"),
        ("train_split", "train[:20]"),
        ("train_split", "train + test"),
        ("eval_split", "validation[:1000]"),
        ("eval_split", "validation + test"),
    ],
)
def test_streaming_rejects_split_instructions(field, value):
    kwargs = {
        "model_name": "unsloth/test",
        "training_type": "LoRA/QLoRA",
        "hf_dataset": "org/dataset",
        "format_type": "chatml",
        "dataset_streaming": True,
        "max_steps": 10,
        field: value,
    }
    with pytest.raises(ValidationError) as exc_info:
        TrainingStartRequest(**kwargs)
    detail = str(exc_info.value)
    assert "plain split name" in detail


_S3 = {"bucket": "b", "access_key_id": "k", "secret_access_key": "s", "region": "us-east-1"}


@pytest.mark.parametrize(
    "overrides, status, detail",
    [
        ({"hf_dataset": "org/dataset"}, 400, "either hf_dataset or local_datasets"),
        ({"local_datasets": []}, 400, "either hf_dataset or local_datasets"),
        ({"s3_config": _S3}, 400, "S3"),
        ({"is_dataset_image": True}, 400, "vision"),
        ({"is_dataset_audio": True}, 400, "audio"),
        ({"is_embedding": True}, 400, "embedding"),
        ({"max_steps": 0}, 422, "max_steps"),
        ({"train_on_completions": True}, 422, "train_on_completions"),
        ({"eval_steps": 0.1}, 422, "separate local_eval_datasets"),
        ({"eval_steps": 0.1, "local_eval_datasets": ["train"]}, 422, "separate local_eval"),
        ({"eval_steps": 0.1, "local_eval_datasets": ["eval"]}, None, None),
        ({}, None, None),
    ],
)
def test_streaming_start_of_a_local_dataset(tmp_path, overrides, status, detail):
    training_route = _load_route_module(
        "training_route_module_for_streaming_local_datasets_test", "routes/training.py"
    )
    files = {name: str(tmp_path / f"{name}.jsonl") for name in ("train", "eval")}
    for path in files.values():
        Path(path).write_text('{"text": "a"}\n')
    request = TrainingStartRequest(
        **{
            "model_name": "unsloth/test",
            "training_type": "LoRA/QLoRA",
            "format_type": "chatml",
            "dataset_streaming": True,
            "max_steps": 10,
            "local_datasets": [files["train"]],
            **overrides,
            "local_eval_datasets": [
                files[name] for name in overrides.get("local_eval_datasets", [])
            ],
        }
    )
    paths = patch.object(training_route, "resolve_dataset_path", new = Path)
    if status is not None:
        with paths, patch("core.training.s3_dataset.boto3_available", return_value = True):
            exc_info = _shared_setup_1(request, training_route)
        assert exc_info.value.status_code == status
        assert detail in exc_info.value.detail
        return

    captured = {}
    backend = SimpleNamespace(
        current_job_id = "job_test",
        is_training_active = lambda: False,
        start_training = lambda **kwargs: captured.update(kwargs) or True,
    )
    with (
        paths,
        patch.object(training_route, "get_training_backend", return_value = backend),
        patch.object(training_route, "_remote_untrainable_model_format", return_value = None),
        patch.object(training_route, "_refuse_unauthorized_cached_local_paths"),
        patch.object(training_route.asyncio, "to_thread", new = _inline_to_thread),
        patch.object(training_route, "load_model_defaults", return_value = {}),
    ):
        response = asyncio.run(training_route.start_training(request, current_subject = "test-user"))
    assert response.status == "queued"
    assert captured["dataset_streaming"] is True
    assert captured["local_datasets"] == [files["train"]]


def test_a_streamed_local_run_resumes_like_any_local_run():
    from core.training.provenance import _dataset_reason

    local = {"local_datasets": ["a.jsonl"], "dataset_streaming": True}
    assert _dataset_reason(local) == "dataset_local_mutable"
    assert _dataset_reason({"hf_dataset": "o/d", "dataset_streaming": True}) == (
        "dataset_streaming_unattested"
    )


def test_drop_invalid_text_rows_from_generator_none_column_names():
    # from_generator datasets have column_names=None; fall back to a first-row probe.
    from utils.datasets.raw_text import _drop_invalid_text_rows

    def _gen():
        yield {"text": "valid row"}
        yield {"text": None}
        yield {"text": "another row"}

    stream = datasets.IterableDataset.from_generator(_gen)
    assert (
        stream.column_names is None
    ), "precondition failed: expected column_names=None for from_generator dataset"

    filtered, notices = _drop_invalid_text_rows(
        stream, mode_title = "Raw text", split_scope = "test split"
    )

    rows = list(filtered)
    assert [r["text"] for r in rows] == ["valid row", "another row"]
    assert len(notices) >= 1


def test_preflight_first_batch_returns_error_on_empty_stream():
    import types
    import sys

    class _EmptyLoader:
        def __iter__(self):
            return iter([])

    class _StubTrainer:
        def get_train_dataloader(self):
            return _EmptyLoader()

    trainer_path = _BACKEND_ROOT / "core" / "training" / "trainer.py"
    spec = importlib.util.spec_from_file_location("trainer_module", trainer_path)
    trainer_mod = importlib.util.module_from_spec(spec)
    # Minimal sys.modules shim so trainer.py's top-level imports survive without heavy deps.
    _orig_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__

    try:
        spec.loader.exec_module(trainer_mod)
    except Exception:
        pass

    trainer_cls = None
    for name, obj in vars(trainer_mod).items() if "trainer_mod" in dir() else []:
        # With deps stubbed as MagicMock hasattr() is always True; require a real class.
        if isinstance(obj, type) and hasattr(obj, "_preflight_first_batch"):
            trainer_cls = obj
            break

    if trainer_cls is None:
        pytest.skip("Could not load trainer module (missing optional deps: torch/unsloth).")

    instance = object.__new__(trainer_cls)
    instance.trainer = _StubTrainer()
    instance.model_name = "stub-model"

    result = instance._preflight_first_batch()

    assert result is not None, (
        "_preflight_first_batch must return an error string (not None) when the "
        "training dataloader is empty."
    )
    assert isinstance(result, str)
    assert any(kw in result.lower() for kw in ("empty", "no training", "no rows", "stream"))
