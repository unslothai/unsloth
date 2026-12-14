# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


def _fake_torch(
    monkeypatch,
    *,
    available,
    hip,
    count,
    props,
    version = "2.10.0",
):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch, "__version__", version)


@pytest.mark.parametrize(
    "available, hip, count, integrated, arch, expected",
    [
        (True, None, 1, False, "", True),
        (False, None, 1, False, "", False),
        (True, None, 2, False, "", False),
        (True, None, 1, True, "", False),
        # A discrete ROCm card swaps like a CUDA one (install_block_swap takes CUDA or ROCm).
        (True, "6.4", 1, False, "gfx1201", True),
        (True, "6.4", 1, False, "gfx942:sramecc+:xnack-", True),
        (True, "6.4", 2, False, "gfx1201", False),
        # APUs share host RAM: by the driver flag, or by arch when the flag is left 0.
        (True, "6.4", 1, True, "gfx1201", False),
        (True, "6.4", 1, False, "gfx1151", False),
        (True, "6.4", 1, False, "gfx1103", False),
        # No arch attribute: the device name decides, as for the page's unified_memory flag.
        (True, "6.4", 1, False, "", True),
        (True, "6.4", 1, False, "780M", False),
    ],
)
def test_one_discrete_cuda_or_rocm_card_counts_as_supported(
    monkeypatch, available, hip, count, integrated, arch, expected
):
    from types import SimpleNamespace

    # The name main shipped, so the same rows run against it.
    from core.training.offload_default import nvidia_single_gpu_supports_offload as supported

    name = "AMD Radeon " + arch if arch.endswith("M") else "AMD Radeon"
    arch = "" if arch.endswith("M") else arch
    props = SimpleNamespace(is_integrated = integrated, gcnArchName = arch, name = name)
    _fake_torch(monkeypatch, available = available, hip = hip, count = count, props = props)
    assert supported() is expected
    assert supported(gpu_count = 2) is False


def test_the_old_name_is_the_new_check():
    from core.training import offload_default
    assert (
        offload_default.nvidia_single_gpu_supports_offload
        is offload_default.single_gpu_supports_offload
    )


def test_a_rocm_wheel_without_version_hip_is_still_classified_as_rocm(monkeypatch):
    from types import SimpleNamespace

    from core.training.offload_default import nvidia_single_gpu_supports_offload as supported

    apu = SimpleNamespace(is_integrated = 0, gcnArchName = "gfx1151", name = "AMD Radeon 8060S")
    _fake_torch(monkeypatch, available = True, hip = None, count = 1, props = apu, version = "2.9.1+rocm7.1")
    assert supported() is False


def test_the_default_on_a_discrete_rocm_card_matches_what_the_training_page_sends(monkeypatch):
    """The page sends Auto on a ROCm card whose unified_memory flag is false; an API caller that omits it gets the same."""
    from types import SimpleNamespace

    card = SimpleNamespace(is_integrated = 0, gcnArchName = "gfx1201", name = "AMD Radeon AI PRO R9700")
    _fake_torch(monkeypatch, available = True, hip = "6.4", count = 1, props = card)
    kwargs = dict(full_finetuning = False, use_gradient_checkpointing = "unsloth", gpu_ids = [0])
    assert default_offload_layers(**kwargs) == "auto"
    apu = SimpleNamespace(is_integrated = 0, gcnArchName = "gfx1151", name = "AMD Radeon 8060S")
    _fake_torch(monkeypatch, available = True, hip = "6.4", count = 1, props = apu)
    assert default_offload_layers(**kwargs) == 0
    frontend = (BACKEND.parent / "frontend/src/features/training/api/mappers.ts").read_text(
        encoding = "utf-8"
    )
    assert 'system.device_backend !== "rocm"' in frontend
    assert "device.unified_memory !== true" in frontend
