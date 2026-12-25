# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Full Finetuning precision 'int8' (Core float8_training = 'int8'): request validation, the worker hand-off,
the load kwargs, and the /api/system capability flag. Hermetic: Core and nvidia-smi are stubbed."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import types
import typing

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from core.training import low_precision
from core.training.training import _build_training_worker_config
from models.training import TrainingStartRequest
from utils.hardware import nvidia

from ._stub_unsloth import stubbed_unsloth


def _request(**kwargs) -> TrainingStartRequest:
    kwargs.setdefault("training_type", "Full Finetuning")
    return TrainingStartRequest(model_name = "unsloth/Qwen3-0.6B", format_type = "alpaca", **kwargs)


def test_default_and_choices():
    assert _request().full_finetuning_precision == "default"
    literal = TrainingStartRequest.model_fields["full_finetuning_precision"].annotation
    assert set(typing.get_args(literal)) == {
        "default",
        *low_precision.FULL_FINETUNING_PRECISION_RECIPES,
    }
    assert _request(full_finetuning_precision = "int8").full_finetuning_precision == "int8"
    with pytest.raises(ValidationError):
        _request(full_finetuning_precision = "int4")


@pytest.mark.parametrize("training_type", ["LoRA/QLoRA", "Continued Pretraining"])
def test_refused_outside_full_finetuning(training_type):
    with pytest.raises(ValidationError, match = "Full Finetuning only"):
        _request(full_finetuning_precision = "int8", training_type = training_type)


def test_refused_with_qat():
    with pytest.raises(ValidationError, match = "cannot be combined"):
        _request(full_finetuning_precision = "int8", qat_scheme = "int4")


@pytest.mark.parametrize("flag", ["is_embedding", "is_decision", "is_dataset_audio"])
def test_refused_for_models_without_the_option(flag):
    with pytest.raises(ValidationError, match = "full_finetuning_precision 'int8' is not available"):
        _request(full_finetuning_precision = "int8", **{flag: True})


def test_reaches_the_worker_config():
    config = _build_training_worker_config(_request(full_finetuning_precision = "int8").model_dump())
    assert config["full_finetuning_precision"] == "int8"
    values = _request().model_dump()
    values.pop("full_finetuning_precision")
    assert _build_training_worker_config(values)["full_finetuning_precision"] == "default"


def test_start_and_resume_routes_carry_it():
    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = [
        ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "full_finetuning_precision"
    ]
    assert found == ["request.full_finetuning_precision"]
    source = inspect.getsource(training_routes)
    assert (
        'request.full_finetuning_precision = stored.get("full_finetuning_precision") or "default"'
        in source
    )


def test_worker_hands_it_to_the_trainer():
    from core.training import worker
    assert (
        'trainer.full_finetuning_precision = config.get("full_finetuning_precision") or "default"'
        in inspect.getsource(worker)
    )


def test_platform_refusals(monkeypatch):
    from routes.training import _validate_low_precision_platform
    from utils.hardware import hardware as hw

    request = _request(full_finetuning_precision = "int8")
    monkeypatch.setattr(hw, "IS_ROCM", False)
    for device in (hw.DeviceType.MLX, hw.DeviceType.CPU, hw.DeviceType.XPU):
        monkeypatch.setattr(hw, "DEVICE", device)
        with pytest.raises(HTTPException) as err:
            _validate_low_precision_platform(request, {})
        assert err.value.status_code == 400 and "NVIDIA" in err.value.detail
    monkeypatch.setattr(hw, "DEVICE", hw.DeviceType.CUDA)
    _validate_low_precision_platform(request, {})
    monkeypatch.setattr(hw, "IS_ROCM", True)
    with pytest.raises(HTTPException, match = "NVIDIA GPUs only"):
        _validate_low_precision_platform(request, {})
    monkeypatch.setattr(hw, "IS_ROCM", False)
    with pytest.raises(HTTPException, match = "one process"):
        _validate_low_precision_platform(request, {"parallel": {"launcher": "multi_process"}})


@pytest.fixture
def core(monkeypatch):
    """A stub Core whose resolve_float8_training knows 'int8' when ``has_int8`` is set."""

    # The trainer imports the real Core first; only the lazy float8_training lookup sees the stub.
    with stubbed_unsloth():
        import core.training.trainer  # noqa: F401

    def install(has_int8: bool):
        def resolve_float8_training(value, dtype = None):
            if value == "int8" and has_int8:
                return "int8_rotated_full"
            raise ValueError(f"Unsloth: float8_training = '{value}' is not supported.")

        f8t = types.ModuleType("unsloth.models.float8_training")
        f8t.resolve_float8_training = resolve_float8_training
        models = types.ModuleType("unsloth.models")
        models.float8_training = f8t
        monkeypatch.setitem(sys.modules, "unsloth.models.float8_training", f8t)
        real_models = sys.modules.get("unsloth.models")
        if real_models is not None:
            monkeypatch.setattr(real_models, "float8_training", f8t, raising = False)
        else:
            monkeypatch.setitem(sys.modules, "unsloth.models", models)

    return install


def _trainer(full_precision = "int8", qat = None):
    from core.training.trainer import UnslothTrainer

    t = UnslothTrainer.__new__(UnslothTrainer)
    t.lora_base_precision = "default"
    t.qat_scheme = qat
    t.full_finetuning_precision = full_precision
    return t


def test_trainer_passes_float8_training_int8(core):
    core(True)
    assert _trainer()._precision_load_kwargs(False, True) == {
        "load_in_4bit": False,
        "float8_training": "int8",
    }
    assert _trainer("default")._precision_load_kwargs(False, True) == {"load_in_4bit": False}
    with pytest.raises(ValueError, match = "Full Finetuning only"):
        _trainer()._precision_load_kwargs(False, False)
    assert _trainer()._low_precision_requested() == "full_finetuning_precision 'int8'"
    with pytest.raises(ValueError, match = "only available for text and vision"):
        _trainer()._refuse_low_precision("audio models")


def test_trainer_refuses_a_core_without_int8(core):
    core(False)
    with pytest.raises(RuntimeError, match = "needs a newer Unsloth"):
        _trainer()._precision_load_kwargs(False, True)


def test_engaged_layers_are_counted():
    torch = pytest.importorskip("torch")

    class Int8TrainingLinear(torch.nn.Linear):
        pass

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4), Int8TrainingLinear(4, 4), Int8TrainingLinear(4, 4)
    )
    assert low_precision.low_precision_module_counts(model) == {"Int8TrainingLinear": 2}


def _fake_core_tree(tmp_path, monkeypatch, with_kernel: bool):
    root = tmp_path / "unsloth"
    (root / "kernels").mkdir(parents = True)
    if with_kernel:
        (root / "kernels" / "int8_training.py").write_text("")
    spec = types.SimpleNamespace(submodule_search_locations = [str(root)])
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: spec if name == "unsloth" else None
    )


def test_core_detection_is_a_file_check(tmp_path, monkeypatch):
    _fake_core_tree(tmp_path, monkeypatch, True)
    assert low_precision.core_has_int8_full_finetuning() is True
    _fake_core_tree(tmp_path / "old", monkeypatch, False)
    assert low_precision.core_has_int8_full_finetuning() is False
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert low_precision.core_has_int8_full_finetuning() is False


def _smi(
    monkeypatch,
    caps: str,
    returncode: int = 0,
):
    stdout = "".join(f"{i}, {cap}\n" for i, cap in enumerate(caps.splitlines()))
    monkeypatch.setattr(
        nvidia.gpu_query,
        "run_nvidia_smi",
        lambda argv, **_kw: types.SimpleNamespace(returncode = returncode, stdout = stdout),
    )


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("7.5\n", False),  # T4: no bfloat16, a full finetune upcasts to float32
        ("8.0\n", True),  # A100
        ("8.6\n", True),  # RTX 3090
        ("12.0\n", True),  # RTX 5090
        ("7.0\n", False),  # V100: no int8 tensor cores the kernels use
        ("12.0\n7.0\n", False),  # the least capable card answers
        ("[N/A]\n8.6\n", True),
        ("", False),
        ("garbage\n", False),
    ],
)
def test_hardware_gate(monkeypatch, stdout, expected):
    _smi(monkeypatch, stdout)
    assert nvidia.int8_full_finetuning_hardware() is expected


def test_hardware_gate_on_a_failed_query(monkeypatch):
    _smi(monkeypatch, "8.6\n", returncode = 6)
    assert nvidia.int8_full_finetuning_hardware() is False


@pytest.mark.parametrize(
    ("backend", "smi", "kernel", "expected"),
    [
        ("cuda", "8.6\n", True, True),
        ("cuda", "8.6\n", False, False),  # Core without the int8 kernels
        ("cuda", "7.0\n", True, False),
        ("rocm", "8.6\n", True, False),
        ("cpu", "8.6\n", True, False),  # CPU-only torch with cards nvidia-smi still sees
        ("mlx", "", True, False),
    ],
)
def test_system_route_flag(monkeypatch, tmp_path, backend, smi, kernel, expected):
    import main
    from utils.hardware import hardware

    _smi(monkeypatch, smi)
    _fake_core_tree(tmp_path, monkeypatch, kernel)
    monkeypatch.setattr(hardware, "_backend_label", lambda _device: backend)
    assert main._int8_full_finetuning() is expected
    src = open(main.__file__, encoding = "utf-8").read()
    assert '"int8_full_finetuning": _int8_full_finetuning(),' in src
