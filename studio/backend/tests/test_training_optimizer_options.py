# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every optimizer the Studio UI offers is a name the trainer accepts and the backend routes."""

import importlib.util
import re
from pathlib import Path

import pytest

_STUDIO = Path(__file__).resolve().parents[2]
_FRONTEND = _STUDIO / "frontend" / "src"


def _en_catalog():
    """The shared English catalog reader, so the test does not depend on which part holds a key."""
    path = _STUDIO.parent / "tests" / "studio" / "_en_catalog.py"
    spec = importlib.util.spec_from_file_location("_en_catalog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Not transformers OptimizerNames: Unsloth registers them when it loads.
_UNSLOTH_OPTIMIZERS = {"adamw_4bit_unsloth", "muon", "muon_8bit"}
_NEW_OPTIONS = (
    "adamw_torch_8bit",
    "lion_8bit",
    "paged_lion_8bit",
    "ademamix_8bit",
    "paged_ademamix_8bit",
)


def _ui_optimizers():
    source = (_FRONTEND / "config" / "training.ts").read_text(encoding = "utf-8")
    block = re.search(r"export const OPTIMIZER_OPTIONS[^=]*= \[(.*?)\n\];", source, re.S)
    assert block is not None
    return re.findall(r'value: "([^"]+)"', block.group(1))


def test_ui_lists_the_new_optimizers():
    values = _ui_optimizers()
    assert len(values) == len(set(values))
    for name in (*_NEW_OPTIONS, "adamw_4bit_unsloth", "adamw_bnb_8bit"):
        assert name in values


def test_ui_optimizers_are_transformers_optimizer_names():
    from transformers.training_args import OptimizerNames

    known = {member.value for member in OptimizerNames}
    unknown = [name for name in _ui_optimizers() if name not in known | _UNSLOTH_OPTIMIZERS]
    assert unknown == []


@pytest.mark.parametrize("name", _NEW_OPTIONS)
def test_training_arguments_accept_the_new_optimizers(name, tmp_path):
    from transformers import TrainingArguments
    args = TrainingArguments(output_dir = str(tmp_path), optim = name, report_to = "none")
    assert getattr(args.optim, "value", args.optim) == name


def test_every_ui_optimizer_has_a_translated_label():
    section = (
        _FRONTEND / "features" / "studio" / "sections" / "training-hyperparameters-section.tsx"
    ).read_text(encoding = "utf-8")
    catalog = _en_catalog()
    for name in _ui_optimizers():
        case = re.search(
            rf'case "{name}":\s*return t\("studio\.params\.optimizerOptions\.(\w+)"\)', section
        )
        assert case is not None, name
        assert catalog.en_string(f"studio.params.optimizerOptions.{case.group(1)}"), name
    assert 'adamwBnb8bit: "AdamW BNB' not in catalog.en_source()


@pytest.mark.parametrize("name", ("adamw_torch_8bit", "adamw_torch_4bit"))
@pytest.mark.parametrize("stubbed", (True, False))
def test_torchao_optimizer_falls_back_without_a_working_torchao(monkeypatch, stubbed, name):
    import importlib.util

    import core._torchao_stub as stub
    from core.training import training

    real_find_spec = importlib.util.find_spec
    if stubbed:
        monkeypatch.setattr(stub, "_is_windows_rocm", lambda: True)
    else:
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a: None if name == "torchao" else real_find_spec(name, *a),
        )
    swapped = training.normalize_training_optimizer_for_device(name, device_backend = "cuda")
    assert swapped == training.DEFAULT_TRAINING_OPTIMIZER
    on_xpu = training.normalize_training_optimizer_for_device(
        name, device_backend = training.XPU_DEVICE_BACKEND
    )
    assert on_xpu == training.XPU_SAFE_TRAINING_OPTIMIZER
    monkeypatch.undo()
    assert (
        training.normalize_training_optimizer_for_device("lion_8bit", device_backend = "cuda")
        == "lion_8bit"
    )


@pytest.mark.parametrize("name", _NEW_OPTIONS)
def test_xpu_swaps_the_bitsandbytes_lion_and_ademamix_optimizers(name, monkeypatch):
    from core.training import training
    from core.training.training import (
        XPU_DEVICE_BACKEND,
        XPU_SAFE_TRAINING_OPTIMIZER,
        normalize_training_optimizer_for_device,
    )

    monkeypatch.setattr(training, "_torchao_usable", lambda: True)
    on_xpu = normalize_training_optimizer_for_device(name, device_backend = XPU_DEVICE_BACKEND)
    expected = name if name in training.TORCHAO_TRAINING_OPTIMIZERS else XPU_SAFE_TRAINING_OPTIMIZER
    assert on_xpu == expected
    assert normalize_training_optimizer_for_device(name, device_backend = "cuda") == name


def test_vram_estimate_charges_ademamix_its_third_state():
    from utils.hardware.vram_estimation import compute_optimizer_bytes
    per_state = compute_optimizer_bytes(1000, "adamw_8bit") / 2
    for name, states in (
        ("lion_8bit", 1),
        ("paged_lion_8bit", 1),
        ("adamw_8bit", 2),
        ("ademamix_8bit", 3),
        ("paged_ademamix_8bit", 3),
    ):
        assert compute_optimizer_bytes(1000, name) == states * per_state, name


def test_torchao_4bit_kept_when_torchao_works(monkeypatch):
    from core.training import training
    monkeypatch.setattr(training, "_torchao_usable", lambda: True)
    for device in ("cuda", training.XPU_DEVICE_BACKEND):
        assert (
            training.normalize_training_optimizer_for_device(
                "AdamW-Torch-4bit", device_backend = device
            )
            == "AdamW-Torch-4bit"
        )


def test_mlx_maps_torchao_4bit_to_adamw(monkeypatch):
    import builtins

    from core.training import worker

    real_import = builtins.__import__

    def no_zoo_mlx(name, *args, **kwargs):
        if name.startswith("unsloth_zoo.mlx"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_zoo_mlx)
    assert worker._normalize_mlx_studio_optimizer("adamw_torch_4bit") == "adamw"


def test_vram_estimate_prices_torchao_4bit_like_unsloth_4bit():
    from utils.hardware.vram_estimation import compute_optimizer_bytes
    assert compute_optimizer_bytes(1000, "adamw_torch_4bit") == compute_optimizer_bytes(
        1000, "adamw_4bit_unsloth"
    )
    assert compute_optimizer_bytes(1000, "adamw_torch_4bit") < compute_optimizer_bytes(
        1000, "adamw_torch_8bit"
    )
