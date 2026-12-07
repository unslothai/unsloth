# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An unset offload_layers is Auto where Auto can run (it swaps nothing when the model fits) and 0
elsewhere; an explicit 0 or a count is never overridden."""

from pathlib import Path

import pytest

from core.training.offload_default import checkpointing_is_off, default_offload_layers

BACKEND = Path(__file__).resolve().parent.parent


def _default(**overrides):
    kwargs = dict(
        full_finetuning = False,
        use_gradient_checkpointing = "unsloth",
        is_dataset_audio = False,
        gpu_ids = [0],
        hardware_supported = True,
    )
    kwargs.update(overrides)
    return default_offload_layers(**kwargs)


def test_a_lora_run_on_one_supported_card_gets_auto():
    assert _default() == "auto"
    assert _default(use_gradient_checkpointing = True) == "auto"
    assert _default(gpu_ids = None) == "auto"


@pytest.mark.parametrize(
    "overrides",
    [
        {"full_finetuning": True},
        {"is_dataset_audio": True},
        {"use_gradient_checkpointing": False},
        {"use_gradient_checkpointing": "none"},
        {"gpu_ids": [0, 1]},
        {"hardware_supported": False},
    ],
)
def test_every_setup_that_cannot_swap_keeps_offload_off(overrides):
    assert _default(**overrides) == 0


@pytest.mark.parametrize(
    "value, off",
    [
        ("unsloth", False),
        ("", False),
        (True, False),
        ("true", False),
        (False, True),
        ("none", True),
        ("Off", True),
        ("0", True),
    ],
)
def test_checkpointing_off_matches_the_requests_own_list(value, off):
    assert checkpointing_is_off(value) is off


def test_the_request_leaves_offload_unset_and_still_takes_an_explicit_choice():
    from models.training import TrainingStartRequest

    base = dict(
        model_name = "unsloth/Qwen3-0.6B",
        format_type = "auto",
        training_type = "LoRA/QLoRA",
        gradient_checkpointing = "unsloth",
    )
    assert TrainingStartRequest(**base).offload_layers is None
    assert TrainingStartRequest(**base, offload_layers = 0).offload_layers == 0
    assert TrainingStartRequest(**base, offload_layers = "auto").offload_layers == "auto"
    # An unset value is not a request for offload, so it never trips the checkpointing rule.
    unchecked = {**base, "gradient_checkpointing": "none"}
    TrainingStartRequest(**unchecked)
    with pytest.raises(ValueError):
        TrainingStartRequest(**unchecked, offload_layers = "auto")


def test_the_worker_config_keeps_unset_and_explicit_zero_apart():
    from core.training.training import _build_training_worker_config

    values = {"model_name": "unsloth/Qwen3-0.6B"}
    assert _build_training_worker_config(values)["offload_layers"] is None
    assert _build_training_worker_config({**values, "offload_layers": 0})["offload_layers"] == 0
    assert (
        _build_training_worker_config({**values, "offload_layers": "auto"})["offload_layers"]
        == "auto"
    )


def test_the_loader_and_worker_resolve_the_default_and_batch_runs_stay_off():
    trainer = (BACKEND / "core/training/trainer.py").read_text(encoding = "utf-8")
    assert "offload_layers: Union[int, str, None] = None" in trainer
    assert "default_offload_layers(" in trainer
    worker = (BACKEND / "core/training/worker.py").read_text(encoding = "utf-8")
    assert worker.count('offload_layers = config.get("offload_layers"),') == 2
    resolve = worker.index('if config.get("offload_layers") is None:')
    assert resolve < worker.index('if config.get("offload_layers"):')
    block = worker[resolve : resolve + 900]
    for skipped in ("is_decision", "is_embedding", "batch_members"):
        assert skipped in block
    multi = (BACKEND / "core/training/multi_lora_trainer.py").read_text(encoding = "utf-8")
    assert 'offload_layers = config.get("offload_layers") or 0,' in multi


@pytest.mark.parametrize(
    "available, hip, count, integrated, expected",
    [
        (True, None, 1, False, True),
        (False, None, 1, False, False),
        (True, "6.2", 1, False, False),
        (True, None, 2, False, False),
        (True, None, 1, True, False),
    ],
)
def test_only_one_discrete_nvidia_card_counts_as_supported(
    monkeypatch, available, hip, count, integrated, expected
):
    import torch
    from types import SimpleNamespace

    from core.training.offload_default import nvidia_single_gpu_supports_offload

    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(is_integrated = integrated)
    )
    monkeypatch.setattr(torch.version, "hip", hip)
    assert nvidia_single_gpu_supports_offload() is expected
    # The caller's own selection wins over what torch counts.
    assert nvidia_single_gpu_supports_offload(gpu_count = 2) is False
