# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Patch entry point: the unsloth import retry must not fire where it cannot succeed."""

from __future__ import annotations

import sys
import types

import pytest

import core.inference.diffusion_patch_backend as pb

_SENTINEL_ERROR = ImportError("Please install Unsloth via `pip install unsloth`!")


@pytest.fixture(autouse = True)
def _reset_memo(monkeypatch):
    pb._HELPERS = None
    monkeypatch.delenv("UNSLOTH_ALLOW_CPU", raising = False)
    yield
    pb._HELPERS = None


def _torch(*, cuda = False, xpu = False):
    return types.SimpleNamespace(
        cuda = types.SimpleNamespace(is_available = lambda: cuda),
        xpu = types.SimpleNamespace(is_available = lambda: xpu),
    )


def _modules(
    monkeypatch,
    *,
    torch = None,
    unsloth = False,
):
    """Stub sys.modules so the gate sees a chosen torch / unsloth state."""
    mods = dict(sys.modules)
    mods.pop("unsloth", None)
    mods.pop("torch", None)
    if torch is not None:
        mods["torch"] = torch
    if unsloth:
        mods["unsloth"] = types.ModuleType("unsloth")
    monkeypatch.setattr(sys, "modules", mods)


def test_retry_skipped_without_a_supported_accelerator(monkeypatch):
    # importing unsloth on CPU/MPS costs ~940 MB RSS and OOMed CI runners
    _modules(monkeypatch, torch = _torch())
    assert pb._retry_could_help(_SENTINEL_ERROR) is False


def test_retry_skipped_when_torch_is_not_loaded(monkeypatch):
    # the retry must never be what imports torch
    _modules(monkeypatch, torch = None)
    assert pb._retry_could_help(_SENTINEL_ERROR) is False


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_retry_runs_on_an_accelerator_unsloth_supports(monkeypatch, device):
    _modules(monkeypatch, torch = _torch(**{device: True}))
    assert pb._retry_could_help(_SENTINEL_ERROR) is True


def test_retry_runs_on_cpu_when_explicitly_allowed(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    _modules(monkeypatch, torch = _torch())
    assert pb._retry_could_help(_SENTINEL_ERROR) is True


def test_retry_skipped_when_unsloth_is_already_imported(monkeypatch):
    # unsloth already imported: re-importing cannot fix the failure
    _modules(monkeypatch, torch = _torch(cuda = True), unsloth = True)
    assert pb._retry_could_help(_SENTINEL_ERROR) is False


def test_retry_skipped_for_a_non_import_failure(monkeypatch):
    _modules(monkeypatch, torch = _torch(cuda = True))
    assert pb._retry_could_help(RuntimeError("boom")) is False


def test_retry_skipped_when_the_device_probe_raises(monkeypatch):
    # unprobeable device: fail closed rather than pay the import
    broken = types.SimpleNamespace(
        cuda = types.SimpleNamespace(is_available = lambda: (_ for _ in ()).throw(RuntimeError())),
        xpu = None,
    )
    _modules(monkeypatch, torch = broken)
    assert pb._retry_could_help(_SENTINEL_ERROR) is False


def test_helpers_memoises_the_unavailable_result(monkeypatch):
    # resolution can import unsloth, so try it at most once per process
    attempts: list[int] = []

    def _boom():
        attempts.append(1)
        raise _SENTINEL_ERROR

    monkeypatch.setattr(pb, "_retry_could_help", lambda exc: False)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.temporary_patches.utils", None)
    _modules(monkeypatch, torch = _torch())
    assert pb._helpers() is None
    assert pb._helpers() is None


def test_apply_and_revert_are_no_ops_when_helpers_are_unavailable(monkeypatch):
    monkeypatch.setattr(pb, "_helpers", lambda: None)
    target = types.SimpleNamespace(fn = lambda: 1)
    assert pb.apply_patch(target, "fn", lambda: 2) is False
    assert pb.revert_patch(target, "fn") is False
    assert target.fn() == 1


def _fake_zoo_import(monkeypatch, imported: list[str]):
    """Route `import unsloth` / the zoo helper import through a recorder: the zoo refuses without the sentinel,
    and `import unsloth` sets it the way the real package does (and would apply its temporary patches)."""
    import builtins

    real_import = builtins.__import__
    utils = types.ModuleType("unsloth_zoo.temporary_patches.utils")
    utils.patch_function = lambda *a, **k: True
    utils.restore_original = lambda *a, **k: True

    def _import(
        name,
        globals = None,
        locals = None,
        fromlist = (),
        level = 0,
    ):
        if name == "unsloth":
            imported.append(name)
            import os

            os.environ["UNSLOTH_IS_PRESENT"] = "1"
            return types.ModuleType("unsloth")
        if name == "unsloth_zoo.temporary_patches.utils":
            import os

            if "UNSLOTH_IS_PRESENT" not in os.environ:
                raise _SENTINEL_ERROR
            imported.append(name)
            return utils
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _import)
    return utils


def test_helpers_retry_never_imports_unsloth(monkeypatch):
    # `import unsloth` patches transformers' Gemma 3 attention / RMSNorm process-wide, which moved the in-process
    # LTX-2.3 text encoder's prompt embeddings; the retry only needs the zoo sentinel.
    monkeypatch.delenv("UNSLOTH_IS_PRESENT", raising = False)
    monkeypatch.setattr(pb, "_retry_could_help", lambda exc: True)
    imported: list[str] = []
    utils = _fake_zoo_import(monkeypatch, imported)
    helpers = pb._helpers()
    assert helpers is not None and helpers["patch"] is utils.patch_function
    assert "unsloth" not in imported
    assert imported == ["unsloth_zoo.temporary_patches.utils"]


def test_helpers_retry_skipped_leaves_the_sentinel_unset(monkeypatch):
    monkeypatch.delenv("UNSLOTH_IS_PRESENT", raising = False)
    monkeypatch.setattr(pb, "_retry_could_help", lambda exc: False)
    imported: list[str] = []
    _fake_zoo_import(monkeypatch, imported)
    assert pb._helpers() is None
    import os

    assert "UNSLOTH_IS_PRESENT" not in os.environ
    assert imported == []
