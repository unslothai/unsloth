# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regression: Chat reloaded a LoRA's FP8 / NVFP4 / MXFP4 base in 16-bit, two to four times the memory it was trained with."""

import inspect
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import core.training.low_precision as low_precision
from core.training.low_precision import (
    BASE_PRECISION_NOTE,
    applied_base_precision,
    base_precision_for_chat,
    base_precision_load_kwargs,
    copy_base_precision_note,
    recorded_base_precision,
    write_base_precision_note,
)
from utils.hardware import hardware, nvidia

from ._stub_unsloth import stubbed_unsloth

CUDA = hardware.DeviceType.CUDA


def _adapter(folder, **notes):
    folder.mkdir(parents = True, exist_ok = True)
    config = {"peft_type": "LORA", "base_model_name_or_path": "org/base"}
    (folder / "adapter_config.json").write_text(json.dumps({**config, **notes}))
    return SimpleNamespace(is_lora = True, path = str(folder), base_model = "org/base")


def _studio_adapter(folder, precision):
    config = _adapter(folder, unsloth_training_method = "lora", unsloth_load_in_4bit = False)
    write_base_precision_note(folder, precision)
    return config


@pytest.fixture
def card(monkeypatch):
    def use(
        device = CUDA,
        capability = (8, 9),
        rocm = False,
        torchao = (0, 18),
    ):
        monkeypatch.setattr(hardware, "get_device", lambda: device)
        monkeypatch.setattr(hardware, "IS_ROCM", rocm)
        monkeypatch.setattr(nvidia, "_min_compute_capability", lambda: capability)
        monkeypatch.setattr(
            low_precision, "_installed", lambda name, needed: name == "torch" or torchao >= needed
        )

    use()
    return use


@pytest.mark.parametrize(
    "precision, note",
    [
        ("fp8", {"load_in_fp8": True}),
        ("fp8_block", {"load_in_fp8": "block"}),
        ("fp8_block_experts", {"load_in_fp8": "block", "moe_experts_quantize": "fp8_block"}),
        ("nvfp4", {"load_in_4bit": "nvfp4"}),
        ("mxfp4", {"load_in_4bit": "mxfp4"}),
    ],
)
def test_the_finished_lora_has_a_note_of_its_base_format(tmp_path, precision, note):
    with stubbed_unsloth():
        from core.training.trainer import UnslothTrainer

    _adapter(tmp_path)
    trainer = SimpleNamespace(
        is_cpt = False, load_in_4bit = False, gguf_file = None, _applied_base_precision = precision
    )
    UnslothTrainer._patch_adapter_config(trainer, str(tmp_path))
    written = json.loads((tmp_path / BASE_PRECISION_NOTE).read_text())
    assert written == {**note, "model_name": "org/base", "revision": None}
    assert recorded_base_precision(tmp_path) == precision
    trainer._applied_base_precision = None
    UnslothTrainer._patch_adapter_config(trainer, str(tmp_path))
    assert not (tmp_path / BASE_PRECISION_NOTE).exists()


def test_the_note_core_wrote_is_read_and_keeps_its_revision(tmp_path):
    _adapter(tmp_path)
    core = {"load_in_fp8": True, "model_name": "org/base", "revision": "v1.0"}
    (tmp_path / BASE_PRECISION_NOTE).write_text(json.dumps(core))
    assert recorded_base_precision(tmp_path) == "fp8"
    write_base_precision_note(tmp_path, "fp8")
    assert json.loads((tmp_path / BASE_PRECISION_NOTE).read_text()) == core


def test_cores_note_of_a_pinned_revision_stays(tmp_path):
    _adapter(tmp_path)
    core = {"load_in_fp8": False, "model_name": "org/base", "revision": "abc"}
    (tmp_path / BASE_PRECISION_NOTE).write_text(json.dumps(core))
    write_base_precision_note(tmp_path, None)
    assert json.loads((tmp_path / BASE_PRECISION_NOTE).read_text()) == core
    assert recorded_base_precision(tmp_path) is None


def test_a_note_of_another_base_or_a_newer_format_is_ignored(tmp_path):
    _adapter(tmp_path)
    for note in (
        {"load_in_fp8": True, "model_name": "org/other"},
        {"load_in_4bit": "something-newer", "model_name": "org/base"},
        ["fp8"],
    ):
        (tmp_path / BASE_PRECISION_NOTE).write_text(json.dumps(note))
        assert recorded_base_precision(tmp_path) is None


@pytest.mark.parametrize(
    "precision, layers, recorded",
    [
        ("fp8", {"Linear[Float8Tensor]": 3}, "fp8"),
        ("fp8_block", {"Linear[float8_e4m3fn]": 3}, "fp8_block"),
        ("mxfp4", {"_UnslothNVFP4Linear": 3}, "mxfp4"),
        ("fp8", {}, None),
        ("nvfp4", {}, None),
        ("fp8_lora", {"Linear[fp8_lora]": 3}, None),
        ("default", {"Linear[Float8Tensor]": 3}, None),
    ],
)
def test_only_a_format_that_was_applied_is_recorded(precision, layers, recorded):
    assert applied_base_precision(precision, layers) == recorded


def test_chat_uses_the_recorded_format_and_the_switch_still_picks_16bit(tmp_path, card):
    config = _studio_adapter(tmp_path, "nvfp4")
    assert base_precision_for_chat(config, True) == "nvfp4"
    assert base_precision_for_chat(config, False) is None


def test_a_checkpoint_folder_reads_the_note_of_its_run(tmp_path, card):
    _studio_adapter(tmp_path / "run", "fp8")
    assert base_precision_for_chat(_adapter(tmp_path / "run" / "checkpoint-3"), True) == "fp8"


@pytest.mark.parametrize(
    "notes",
    [
        {},
        {"unsloth_training_method": "lora", "unsloth_load_in_4bit": False},
        {"unsloth_training_method": "qlora", "unsloth_load_in_4bit": True},
    ],
)
def test_a_lora_without_the_note_loads_as_before(tmp_path, card, notes):
    assert base_precision_for_chat(_adapter(tmp_path, **notes), True) is None


@pytest.mark.parametrize(
    "precision, where, kept",
    [
        ("fp8", dict(capability = (8, 6)), False),
        ("nvfp4", dict(capability = (8, 6)), True),
        ("fp8", dict(rocm = True), False),
        ("fp8", dict(torchao = (0, 14)), False),
        ("nvfp4", dict(torchao = (0, 14)), True),
        ("fp8", dict(torchao = (0, 15)), True),
        ("fp8", dict(device = hardware.DeviceType.XPU), True),
        ("fp8", dict(device = hardware.DeviceType.XPU, torchao = (0, 17)), False),
        ("fp8", dict(capability = None), True),  # unreadable: Core's own check decides at the load
        ("nvfp4", dict(device = hardware.DeviceType.MLX), False),
        ("fp8", dict(device = hardware.DeviceType.CPU), False),
    ],
)
def test_a_card_without_the_format_gets_16bit_and_a_line(
    tmp_path, card, monkeypatch, precision, where, kept
):
    card(**where)
    lines = []
    monkeypatch.setattr(low_precision.logger, "warning", lines.append)
    result = base_precision_for_chat(_studio_adapter(tmp_path, precision), True)
    assert result == (precision if kept else None)
    assert [("loads in 16-bit" in line and precision in line) for line in lines] == [True] * (
        not kept
    )


def test_unsloth_eval_asks_for_the_format_only_where_it_runs(tmp_path, card):
    pytest.importorskip("typer")
    from unsloth_cli.commands.eval import _trained_base_kwargs

    _studio_adapter(tmp_path, "nvfp4")
    assert _trained_base_kwargs(str(tmp_path)) == {"load_in_4bit": "nvfp4"}
    for device in (hardware.DeviceType.MLX, hardware.DeviceType.CPU):
        card(device = device)
        assert _trained_base_kwargs(str(tmp_path)) == {}


def test_core_refusing_fp8_at_the_load_falls_back(monkeypatch):
    # A stand-in, so this also runs where Core cannot be imported. Its real file still has the function.
    core = Path(__file__).resolve().parents[3] / "unsloth" / "models" / "loader_utils.py"
    assert "def _get_fp8_mode_and_check_settings(" in core.read_text(encoding = "utf-8")
    loader_utils = ModuleType("unsloth.models.loader_utils")
    for name in ("unsloth", "unsloth.models"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, loader_utils.__name__, loader_utils)

    def refuse(*_args):
        raise ValueError("this GPU cannot multiply in FP8")

    loader_utils._get_fp8_mode_and_check_settings = refuse
    assert base_precision_load_kwargs("fp8") is None
    assert base_precision_load_kwargs("nvfp4") == {"load_in_4bit": "nvfp4"}
    loader_utils._get_fp8_mode_and_check_settings = lambda *_args: "row"
    assert base_precision_load_kwargs("fp8") == {"load_in_4bit": False, "load_in_fp8": True}


_DENSE = dict(
    hidden_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    intermediate_size = 128,
    vocab_size = 100,
)
_MOE = dict(_DENSE, num_experts = 8, moe_intermediate_size = 32)


@pytest.mark.parametrize(
    "precision, base, most",
    [
        (None, _DENSE, 30.0),
        ("fp8", _DENSE, 18.5),
        ("nvfp4", _DENSE, 12.5),
        ("fp8", _MOE, 30.0),
        ("fp8_block", _MOE, 30.0),
        ("fp8_block_experts", _MOE, 18.5),
        ("nvfp4", _MOE, 12.5),
        ("fp8", None, 30.0),
    ],
)
def test_the_memory_check_counts_the_format(monkeypatch, precision, base, most):
    gb = 1024**3
    base = base and SimpleNamespace(**base)
    monkeypatch.setattr(
        hardware, "estimate_fp16_model_size_bytes", lambda *_a, **_k: (20 * gb, "test")
    )
    monkeypatch.setattr(
        hardware, "_resolve_model_identifier_for_gpu_estimate", lambda name, **_k: name
    )
    monkeypatch.setattr(hardware, "_load_config_for_gpu_estimate", lambda *_a, **_k: base)
    needed, _ = hardware.estimate_required_model_memory_gb(
        "org/base", load_in_4bit = False, lora_base_precision = precision
    )
    assert most * 0.8 < needed <= most


@pytest.mark.parametrize(
    "precision, base, offloads",
    [(None, _DENSE, True), ("fp8", _DENSE, False), ("fp8", _MOE, True), ("nvfp4", _MOE, False)]
    + [("nvfp4", dict(_DENSE, quantization_config = {"quant_method": "x"}), True)],
)
def test_the_offload_check_counts_the_format(monkeypatch, precision, base, offloads):
    from core.inference import diffusion_memory

    with stubbed_unsloth():
        from core.inference import inference

    gb = 1024**3
    cuda = SimpleNamespace(is_available = lambda: True, device_count = lambda: 1)
    monkeypatch.setattr(inference, "torch", SimpleNamespace(cuda = cuda))
    monkeypatch.setattr(diffusion_memory, "cuda_mem_get_info", lambda _i: (20 * gb, 0))
    monkeypatch.setattr(inference, "_checkpoint_bytes", lambda *_a: 20 * gb)
    monkeypatch.setattr(
        hardware, "_load_config_for_gpu_estimate", lambda *_a, **_k: SimpleNamespace(**base)
    )
    kwargs = inference._offload_kwargs_for_fit(
        "org/base", "sequential", False, mapped = False, lora_base_precision = precision
    )
    assert bool(kwargs) == offloads


def test_the_exported_lora_keeps_the_note(tmp_path):
    _studio_adapter(tmp_path / "run", "mxfp4")
    _adapter(tmp_path / "exported")
    copy_base_precision_note(tmp_path / "run", tmp_path / "exported")
    assert recorded_base_precision(tmp_path / "exported") == "mxfp4"
    _adapter(tmp_path / "plain")
    copy_base_precision_note(tmp_path / "plain", tmp_path / "plain")
    assert not (tmp_path / "plain" / BASE_PRECISION_NOTE).exists()


def test_the_note_reaches_the_loader():
    from core.inference.inference import InferenceBackend
    from core.inference.orchestrator import InferenceOrchestrator
    for backend in (InferenceBackend, InferenceOrchestrator):
        assert "lora_base_precision" in inspect.signature(backend.load_model).parameters
