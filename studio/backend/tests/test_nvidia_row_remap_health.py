# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""NVIDIA row-remap health: pending and failure become warnings; unsupported or silent stays unknown."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from utils.hardware import nvidia  # noqa: E402

TWO_GPUS = (
    "GPU-aaaaaaaa-0000-0000-0000-000000000001, 00000000:07:00.0, 0, 0, No, Yes\n"
    "GPU-bbbbbbbb-0000-0000-0000-000000000002, 00000000:0F:00.0, 2, 1, Yes, No\n"
)


def _fake_smi(
    monkeypatch,
    *,
    stdout = "",
    returncode = 0,
    exc = None,
):
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if exc is not None:
            raise exc
        return subprocess.CompletedProcess(argv, returncode, stdout = stdout, stderr = "")

    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", run)
    monkeypatch.setattr(nvidia, "_nvidia_smi_executable", lambda: "nvidia-smi")
    return calls


def test_failure_with_zero_counts_and_pending_are_warnings(monkeypatch):
    calls = _fake_smi(monkeypatch, stdout = TWO_GPUS)
    health = nvidia.get_row_remap_health()
    assert calls[0][1].startswith("--query-remapped-rows=gpu_uuid,gpu_bus_id,")
    assert health["status"] == "warning"
    first, second = health["devices"]
    assert first["remapped_rows_correctable"] == 0 and first["remapped_rows_uncorrectable"] == 0
    assert first["remap_failure"] is True and first["warnings"] == [nvidia.REMAP_FAILURE_WARNING]
    assert second["remap_pending"] is True
    assert second["warnings"] == [nvidia.REMAP_PENDING_WARNING]
    assert (second["remapped_rows_correctable"], second["remapped_rows_uncorrectable"]) == (2, 1)
    assert health["warnings"] == [
        "GPU-aaaaaaaa-0000-0000-0000-000000000001: row remap failure",
        "GPU-bbbbbbbb-0000-0000-0000-000000000002: pending row remap: reboot the GPU",
    ]


def test_numeric_flags_and_healthy_cards(monkeypatch):
    _fake_smi(monkeypatch, stdout = "GPU-c, 00000000:07:00.0, 0, 0, 0, 0\n")
    health = nvidia.get_row_remap_health()
    assert health["status"] == "ok" and health["warnings"] == []
    assert health["devices"][0]["status"] == "ok"


def test_not_supported_fields_stay_unknown(monkeypatch):
    _fake_smi(
        monkeypatch,
        stdout = "GPU-d, 00000000:01:00.0, [N/A], [N/A], [Not Supported], [Not Supported]\n",
    )
    health = nvidia.get_row_remap_health()
    device = health["devices"][0]
    assert device["status"] == "unknown"
    assert device["remap_pending"] is None and device["remapped_rows_correctable"] is None
    assert health["status"] == "unknown" and health["warnings"] == []


def test_refused_query_is_unknown_not_healthy(monkeypatch):
    _fake_smi(
        monkeypatch, stdout = 'Field "remapped_rows.pending" is not a valid field\n', returncode = 2
    )
    health = nvidia.get_row_remap_health()
    assert (
        health["status"] == "unknown"
        and health["devices"] == []
        and health["error"] == "unsupported"
    )


def test_timeout_and_missing_cli_are_unknown(monkeypatch):
    _fake_smi(monkeypatch, exc = subprocess.TimeoutExpired("nvidia-smi", 5))
    assert nvidia.get_row_remap_health()["status"] == "unknown"
    _fake_smi(monkeypatch, exc = FileNotFoundError("nvidia-smi"))
    health = nvidia.get_row_remap_health()
    assert health["status"] == "unknown" and health["error"] == "FileNotFoundError"
