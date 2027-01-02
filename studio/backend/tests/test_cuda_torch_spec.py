# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch is capped at 2.11.x so companion wheels do not ABI-mismatch on 2.12; the generic rocm7.2 spec is wider."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

_INSTALL_SCRIPT = Path(__file__).resolve().parents[2] / "install_python_stack.py"


def _load_module(monkeypatch):
    sys.modules.pop("install_python_stack", None)
    monkeypatch.syspath_prepend(str(_INSTALL_SCRIPT.parent))
    import install_python_stack

    return install_python_stack


def _spec_of(pkg_spec: str):
    return Requirement(pkg_spec).specifier


@pytest.mark.parametrize(
    "index, allowed, rejected",
    [
        (0, ["2.11.0", "2.11.2", "2.10.0", "2.4.0"], ["2.12.0", "2.3.0", "1.13.1"]),
        (1, ["0.26.0", "0.26.1", "0.19.0"], ["0.27.0", "0.18.0"]),
        (2, ["2.11.0", "2.10.0", "2.4.0"], ["2.12.0", "2.3.0"]),
    ],
)
def test_cuda_spec_bounds(monkeypatch, index, allowed, rejected):
    mod = _load_module(monkeypatch)
    spec = _spec_of(mod._CUDA_TORCH_PKG_SPEC[index])
    for v in allowed:
        assert spec.contains(v, prereleases = True), f"{v} should satisfy {spec}"
    for v in rejected:
        assert not spec.contains(v, prereleases = True), f"{v} should not satisfy {spec}"


def test_cuda_spec_matches_rocm_211_upper_bound(monkeypatch):
    mod = _load_module(monkeypatch)
    rocm211 = mod._ROCM_TORCH211_PKG_SPEC

    def _upper(pkg_spec: str) -> str:
        for clause in _spec_of(pkg_spec):
            if clause.operator == "<":
                return clause.version
        raise AssertionError(f"no upper bound in {pkg_spec!r}")

    for cuda_pkg, rocm_pkg in zip(mod._CUDA_TORCH_PKG_SPEC, rocm211, strict = True):
        assert _upper(cuda_pkg) == _upper(
            rocm_pkg
        ), f"CUDA {cuda_pkg!r} upper bound must match ROCm 2.11 {rocm_pkg!r}"
