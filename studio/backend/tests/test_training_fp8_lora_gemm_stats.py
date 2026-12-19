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
    line, warn = fp8_lora_gemm_summary(_stats(fwd = 6, dgrad = 2, fwd_16bit = 1, dgrad_16bit = 1))
    assert warn is True
    assert "forward 6, backward 2" in line
    assert "forward 1, backward 1" in line
    assert "%" not in line and "counted GEMMs only" in line


def test_summary_all_fp8_has_no_fallback():
    line, warn = fp8_lora_gemm_summary(_stats(fwd = 4, dgrad = 4, quantize = 3))
    assert warn is False
    assert "16-bit fallbacks forward 0, backward 0" in line


def test_summary_under_compile_with_nothing_counted_still_warns():
    line, warn = fp8_lora_gemm_summary(_stats(), compiled = True)
    assert warn is True and "no base GEMM was counted" in line
    assert fp8_lora_gemm_summary(_stats(quantize = 5)) == (
        "FP8 LoRA: no base GEMM was counted",
        False,
    )


def test_summary_none_without_gemms_or_counters(monkeypatch):
    assert fp8_lora_gemm_summary({"fwd": "x"}) is None
    monkeypatch.delitem(sys.modules, low_precision._FP8_LORA_KERNELS, raising = False)
    assert fp8_lora_gemm_summary() is None
    assert low_precision._FP8_LORA_KERNELS not in sys.modules
    assert fp8_lora_gemm_summary({"fwd": 100, "dgrad": 0, "quantize": 28}) is None
    old = types.ModuleType(low_precision._FP8_LORA_KERNELS)
    old.FP8_LORA_STATS = _stats(fwd = 3, dgrad = 3)
    monkeypatch.setitem(sys.modules, low_precision._FP8_LORA_KERNELS, old)
    assert fp8_lora_gemm_summary() is None


def test_summary_reads_imported_core_module(monkeypatch):
    module = _core(_stats(fwd = 3, fwd_16bit = 1))
    monkeypatch.setitem(sys.modules, low_precision._FP8_LORA_KERNELS, module)
    line, warn = fp8_lora_gemm_summary()
    assert warn is True and "16-bit fallbacks forward 1" in line


def _core(stats):
    module = types.ModuleType(low_precision._FP8_LORA_KERNELS)
    module.FP8_LORA_STATS_VERSION = 2
    module.FP8_LORA_STATS = stats
    return module


def _needs_trainer():
    # A submodule, with ImportError: other files stub `unsloth` as a plain module, and an install without
    # unsloth_zoo raises ImportError (not ModuleNotFoundError) from the package init.
    pytest.importorskip("unsloth.models.loader", exc_type = ImportError)
    pytest.importorskip("trl", exc_type = ImportError)


def _trainer(precision, model = None):
    from core.training.trainer import UnslothTrainer

    trainer = object.__new__(UnslothTrainer)
    trainer.lora_base_precision = precision
    trainer.model = model
    return trainer


def test_trainer_logs_fallbacks_as_warning(monkeypatch):
    _needs_trainer()
    from core.training import (
        trainer as trainer_module,
    )

    module = _core(_stats(fwd = 3, dgrad_16bit = 3))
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
    assert len(records) == 1 and records[0][0] == "i"
    records.clear()
    layer = types.SimpleNamespace()
    layer._unsloth_block_compile_installed = True
    compiled_model = types.SimpleNamespace(modules = lambda: [types.SimpleNamespace(), layer])
    _trainer("fp8_lora", compiled_model)._report_fp8_lora_gemms()
    assert len(records) == 1 and records[0][0] == "i"
    records.clear()
    module.FP8_LORA_STATS = _stats()
    _trainer("fp8_lora", compiled_model)._report_fp8_lora_gemms()
    assert len(records) == 1 and records[0][0] == "w"
    records.clear()
    monkeypatch.setattr(trainer_module._parallel_launch, "is_multi_process", lambda: True)
    monkeypatch.setattr(trainer_module._parallel_launch, "rank", lambda: 1)
    _trainer("fp8_lora", compiled_model)._report_fp8_lora_gemms()
    assert len(records) == 1 and records[0][1].startswith("rank 1: FP8 LoRA")


def test_finalize_reports_before_any_save():
    _needs_trainer()
    from core.training.trainer import UnslothTrainer

    source = inspect.getsource(UnslothTrainer._finalize_training)
    assert "self._report_fp8_lora_gemms()" in source
    assert source.index("self._report_fp8_lora_gemms()") < source.index("save_model")
