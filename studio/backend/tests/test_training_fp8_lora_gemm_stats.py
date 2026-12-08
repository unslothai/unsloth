# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import sys
import types

import pytest

from core.training import low_precision
from core.training.low_precision import fp8_lora_gemm_summary


def _stats(**counts):
    base = {
        "fwd": 0,
        "dgrad": 0,
        "dgrad_16bit": 0,
        "fwd_16bit": 0,
        "quantize": 0,
        "transpose_opaque": 0,
    }
    base.update(counts)
    return base


def test_summary_counts_fp8_and_fallbacks():
    line, fallback = fp8_lora_gemm_summary(_stats(fwd = 6, dgrad = 2, fwd_16bit = 1, dgrad_16bit = 1))
    assert fallback == 2
    assert "forward 6, backward 2" in line
    assert "forward 1, backward 1" in line
    assert "20.0%" in line


def test_summary_all_fp8_has_no_fallback():
    line, fallback = fp8_lora_gemm_summary(_stats(fwd = 4, dgrad = 4, quantize = 3))
    assert fallback == 0
    assert "0.0%" in line


def test_summary_under_compile_does_not_claim_a_share():
    line, fallback = fp8_lora_gemm_summary(_stats(fwd = 784, dgrad = 392), compiled = True)
    assert fallback == 0
    assert "%" not in line and "not counted" in line


def test_summary_none_without_gemms_or_counters(monkeypatch):
    assert fp8_lora_gemm_summary(_stats(quantize = 5)) is None
    assert fp8_lora_gemm_summary({"fwd": "x"}) is None
    monkeypatch.delitem(sys.modules, low_precision._FP8_LORA_KERNELS, raising = False)
    assert fp8_lora_gemm_summary() is None
    assert low_precision._FP8_LORA_KERNELS not in sys.modules
    assert fp8_lora_gemm_summary({"fwd": 100, "dgrad": 0, "quantize": 28}) is None


def test_summary_reads_imported_core_module(monkeypatch):
    module = types.ModuleType(low_precision._FP8_LORA_KERNELS)
    module.FP8_LORA_STATS = _stats(fwd = 3, fwd_16bit = 1)
    monkeypatch.setitem(sys.modules, low_precision._FP8_LORA_KERNELS, module)
    line, fallback = fp8_lora_gemm_summary()
    assert fallback == 1 and "25.0%" in line


def _trainer(precision, model = None):
    pytest.importorskip("unsloth")
    pytest.importorskip("trl")
    from core.training.trainer import UnslothTrainer

    trainer = object.__new__(UnslothTrainer)
    trainer.lora_base_precision = precision
    trainer.model = model
    return trainer


def test_trainer_logs_fallbacks_as_warning(monkeypatch):
    from core.training import (
        trainer as trainer_module,
    )  # before the fake kernel module shadows Core's

    module = types.ModuleType(low_precision._FP8_LORA_KERNELS)
    module.FP8_LORA_STATS = _stats(fwd = 3, dgrad_16bit = 3)
    monkeypatch.setitem(sys.modules, low_precision._FP8_LORA_KERNELS, module)
    records = []
    monkeypatch.setattr(
        trainer_module.logger, "warning", lambda msg, *a: records.append(("w", msg))
    )
    monkeypatch.setattr(trainer_module.logger, "info", lambda msg, *a: records.append(("i", msg)))
    _trainer("fp8_lora")._report_fp8_lora_gemms()
    assert len(records) == 1 and records[0][0] == "w" and "FP8 LoRA" in records[0][1]
    records.clear()
    _trainer("fp8")._report_fp8_lora_gemms()
    _trainer("default")._report_fp8_lora_gemms()
    assert records == []
    module.FP8_LORA_STATS = _stats(fwd = 3, dgrad = 3)
    _trainer("fp8_lora")._report_fp8_lora_gemms()
    assert len(records) == 1 and records[0][0] == "i" and "0.0%" in records[0][1]
    records.clear()
    layer = types.SimpleNamespace()
    layer._unsloth_block_compile_installed = True
    compiled_model = types.SimpleNamespace(modules = lambda: [types.SimpleNamespace(), layer])
    _trainer("fp8_lora", compiled_model)._report_fp8_lora_gemms()
    assert len(records) == 1 and "not counted" in records[0][1] and "%" not in records[0][1]


def test_finalize_reports_before_any_save():
    pytest.importorskip("unsloth")
    pytest.importorskip("trl")
    from core.training.trainer import UnslothTrainer

    source = inspect.getsource(UnslothTrainer._finalize_training)
    assert "self._report_fp8_lora_gemms()" in source
    assert source.index("self._report_fp8_lora_gemms()") < source.index("save_model")
