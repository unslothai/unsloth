# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: another SDK's rocBLAS kernels are used only by a prebuilt that has none of its own."""

from __future__ import annotations

import sys
import types as _types
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

_loggers_stub = _types.ModuleType("loggers")
_loggers_stub.get_logger = lambda name: __import__("logging").getLogger(name)
sys.modules.setdefault("loggers", _loggers_stub)
_structlog_stub = _types.ModuleType("structlog")
_structlog_stub.get_logger = lambda *a, **k: __import__("logging").getLogger("structlog")
sys.modules.setdefault("structlog", _structlog_stub)
if not hasattr(sys.modules["structlog"], "get_logger"):
    sys.modules["structlog"].get_logger = _structlog_stub.get_logger

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

ENV = "ROCBLAS_TENSILE_LIBPATH"


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A Windows host with a HIP SDK, and a ROCm prebuilt without kernels."""
    bin_dir = tmp_path / "llama.cpp" / "build" / "bin"
    bin_dir.mkdir(parents = True)
    (bin_dir / "llama-server.exe").write_text("")
    sdk = tmp_path / "sdk"
    sdk_kernels = sdk / "bin" / "rocblas" / "library"
    sdk_kernels.mkdir(parents = True)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("HIP_PATH", str(sdk))
    monkeypatch.delenv("ROCM_PATH", raising = False)
    monkeypatch.delenv(ENV, raising = False)
    return bin_dir, sdk, sdk_kernels


def _env_for(bin_dir):
    return LlamaCppBackend._llama_server_env_for_binary(str(bin_dir / "llama-server.exe"))


def test_bundled_kernels_are_not_replaced(host):
    bin_dir, _, _ = host
    (bin_dir / "rocblas" / "library").mkdir(parents = True)
    assert ENV not in _env_for(bin_dir)


def test_prebuilt_without_kernels_uses_the_sdk(host):
    bin_dir, _, sdk_kernels = host
    assert _env_for(bin_dir)[ENV] == str(sdk_kernels)


def test_rocm_path_is_the_second_choice(host, monkeypatch):
    bin_dir, sdk, sdk_kernels = host
    monkeypatch.delenv("HIP_PATH")
    monkeypatch.setenv("ROCM_PATH", str(sdk))
    assert _env_for(bin_dir)[ENV] == str(sdk_kernels)
    (bin_dir / "rocblas" / "library").mkdir(parents = True)
    assert ENV not in _env_for(bin_dir)


@pytest.mark.parametrize("bundled", [False, True])
def test_users_own_value_wins(host, monkeypatch, bundled):
    bin_dir, _, _ = host
    if bundled:
        (bin_dir / "rocblas" / "library").mkdir(parents = True)
    monkeypatch.setenv(ENV, "D:\\kernels")
    assert _env_for(bin_dir)[ENV] == "D:\\kernels"


def test_no_sdk_sets_nothing(host, monkeypatch):
    bin_dir, _, _ = host
    monkeypatch.delenv("HIP_PATH")
    assert ENV not in _env_for(bin_dir)
