# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Torchaudio is absent on a CUDA mismatch rather than patched, because its CUDA ops are unusable."""

from __future__ import annotations

import sys

import pytest


# The repair mutates the real transformers/datasets modules, so snapshot them too.
_PATCH_SITES = (
    ("transformers.utils.import_utils", "_torchaudio_available"),
    ("transformers.utils.import_utils", "is_torchaudio_available"),
    ("transformers.utils.import_utils", "is_speech_available"),
    ("datasets.config", "TORCHAUDIO_AVAILABLE"),
)

_MISSING = object()


@pytest.fixture
def fresh(monkeypatch):
    """Import the repair without importing unsloth's whole init."""
    import importlib

    module = importlib.import_module("unsloth.import_fixes")
    saved = {k: v for k, v in sys.modules.items() if k.startswith("torchaudio")}

    flags = []
    for mod_name, attr in _PATCH_SITES:
        try:
            owner = importlib.import_module(mod_name)
        except ImportError:
            continue
        flags.append((owner, attr, getattr(owner, attr, _MISSING)))

    yield module

    for key in [k for k in sys.modules if k.startswith("torchaudio")]:
        sys.modules.pop(key, None)
    sys.modules.update(saved)
    for owner, attr, value in flags:
        if value is _MISSING:
            if hasattr(owner, attr):
                delattr(owner, attr)
        else:
            setattr(owner, attr, value)


def _stage(monkeypatch, fresh, error):
    """Present a torchaudio that resolves and then fails at init."""
    import importlib.util

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == "torchaudio" else None,
    )

    real_import = (
        __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__
    )

    def fake_import(name, *args, **kwargs):
        if name == "torchaudio" or name.startswith("torchaudio."):
            if error is None:
                module = type(sys)("torchaudio")
                sys.modules["torchaudio"] = module
                return module
            raise error
        return real_import(name, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "torchaudio", None)
    sys.modules.pop("torchaudio")
    monkeypatch.setattr("builtins.__import__", fake_import)
    monkeypatch.setattr(fresh, "_torchaudio_build_matches_torch", lambda: False)


MISMATCH = RuntimeError(
    "Detected that PyTorch and TorchAudio were compiled with different CUDA "
    "versions. PyTorch has CUDA version 12.8 whereas TorchAudio has CUDA "
    "version 12.6."
)


def test_a_mismatched_torchaudio_is_made_absent(monkeypatch, fresh):
    _stage(monkeypatch, fresh, MISMATCH)
    with pytest.warns(UserWarning, match = "torchaudio cannot initialise"):
        fresh.disable_torchaudio_if_cuda_mismatched()
    assert sys.modules.get("torchaudio", "missing") is None


def test_the_speech_backend_goes_down_with_torchaudio(monkeypatch, fresh):
    """The speech backend is torchaudio renamed, so its cached availability must be cleared with it."""
    from functools import lru_cache

    tf_iu = pytest.importorskip("transformers.utils.import_utils")

    # Build the 5.x shape explicitly; on 4.x both readers share one global, so it cannot fail.
    monkeypatch.delattr(tf_iu, "_torchaudio_available", raising = False)
    monkeypatch.setattr(tf_iu, "is_torchaudio_available", lru_cache(lambda: True))
    monkeypatch.setattr(
        tf_iu, "is_speech_available", lru_cache(lambda: tf_iu.is_torchaudio_available())
    )

    _stage(monkeypatch, fresh, MISMATCH)
    assert tf_iu.is_speech_available() is True
    with pytest.warns(UserWarning, match = "torchaudio cannot initialise"):
        fresh.disable_torchaudio_if_cuda_mismatched()
    assert tf_iu.is_torchaudio_available() is False
    assert tf_iu.is_speech_available() is False


def test_a_healthy_torchaudio_is_left_alone(monkeypatch, fresh):
    """The repair must not cost anything on the machines that are fine."""
    _stage(monkeypatch, fresh, None)
    fresh.disable_torchaudio_if_cuda_mismatched()
    assert sys.modules.get("torchaudio") is not None


def _versions(monkeypatch, fresh, torch_version, audio_version):
    def version(name):
        found = {"torch": torch_version, "torchaudio": audio_version}.get(name)
        if found is None:
            raise fresh.PackageNotFoundError(name)
        return found

    monkeypatch.setattr(fresh, "importlib_version", version)
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    sys.modules["torch"].__version__ = torch_version


@pytest.mark.parametrize(
    "torch_version, audio_version, matches",
    [
        ("2.14.1+cu126", "2.14.1+cu126", True),
        ("2.14.1+cu128", "2.14.1+cu126", False),
        ("2.14.1", "2.14.1+cu126", False),
        ("2.10.1+cu126", "2.10.0+cu126", False),
        ("2.15.0.dev20261201+cu128", "2.15.0.dev20261130+cu128", False),
        ("2.14.1+cu126", "2.11.1+cu126", True),
        ("2.14.1+cu130", "2.11.0+cu130", True),
        ("2.14.1+cu128", "2.11.1+cu126", False),
        ("2.14.1", "2.11.1", False),
        ("2.11.0+cu126", "2.11.1+cu126", False),
        ("2.12.0+cu126", "2.10.0+cu126", False),
        ("2.15.0.dev20261201+cu128", "2.11.1+cu128", False),
        ("2.14.1+cu126", None, False),
    ],
)
def test_only_an_identical_version_pair_counts_as_matched(
    monkeypatch, fresh, torch_version, audio_version, matches
):
    _versions(monkeypatch, fresh, torch_version, audio_version)
    assert fresh._torchaudio_build_matches_torch() is matches


def test_a_matched_pair_is_never_loaded(monkeypatch, fresh):
    real_check = fresh._torchaudio_build_matches_torch
    _stage(monkeypatch, fresh, AssertionError("torchaudio was imported"))
    _versions(monkeypatch, fresh, "2.14.1+cu126", "2.14.1+cu126")
    monkeypatch.setattr(fresh, "_torchaudio_build_matches_torch", real_check)
    monkeypatch.setattr(fresh, "_transformers_imports_torchaudio_at_import", lambda: False)
    fresh.disable_torchaudio_if_cuda_mismatched()
    assert "torchaudio" not in sys.modules


def test_a_matched_pair_is_still_checked_when_transformers_imports_it(monkeypatch, fresh):
    _stage(
        monkeypatch, fresh, OSError("Could not load this library: torchaudio/lib/libtorchaudio.pyd")
    )
    monkeypatch.setattr(fresh, "_torchaudio_build_matches_torch", lambda: True)
    monkeypatch.setattr(fresh, "_transformers_imports_torchaudio_at_import", lambda: True)
    with pytest.warns(UserWarning, match = "torchaudio cannot initialise"):
        fresh.disable_torchaudio_if_cuda_mismatched()
    assert sys.modules.get("torchaudio", "missing") is None


@pytest.mark.parametrize(
    "source, eager",
    [
        (
            "from .utils import is_torchaudio_available\nif is_torchaudio_available():\n    import torchaudio\n",
            True,
        ),
        ("import torchaudio.functional as F\n", True),
        ("def load():\n    import torchaudio\n", False),
        ("class A:\n    def f(self):\n        from torchaudio import load\n", False),
        ("import numpy\n", False),
        (None, True),
    ],
)
def test_transformers_eager_torchaudio_import_is_read_from_source(
    monkeypatch, fresh, tmp_path, source, eager
):
    if source is not None:
        (tmp_path / "audio_utils.py").write_text(source, encoding = "utf-8")
    package = type(sys)("transformers")
    package.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "transformers", package)
    assert fresh._transformers_imports_torchaudio_at_import() is eager


def test_a_mismatched_pair_still_runs_the_import_check(monkeypatch, fresh):
    real_check = fresh._torchaudio_build_matches_torch
    _stage(monkeypatch, fresh, MISMATCH)
    _versions(monkeypatch, fresh, "2.14.1+cu128", "2.14.1+cu126")
    monkeypatch.setattr(fresh, "_torchaudio_build_matches_torch", real_check)
    with pytest.warns(UserWarning, match = "torchaudio cannot initialise"):
        fresh.disable_torchaudio_if_cuda_mismatched()
    assert sys.modules.get("torchaudio", "missing") is None


def test_an_absent_torchaudio_is_not_invented(monkeypatch, fresh):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda *a, **k: None)
    fresh.disable_torchaudio_if_cuda_mismatched()
    assert "torchaudio" not in sys.modules or sys.modules["torchaudio"] is not None


def test_an_unrelated_failure_is_re_raised(monkeypatch, fresh):
    """Unrelated errors must propagate, not hide behind a CUDA-version message."""
    _stage(monkeypatch, fresh, RuntimeError("something else entirely"))
    with pytest.raises(RuntimeError, match = "something else entirely"):
        fresh.disable_torchaudio_if_cuda_mismatched()


def test_warning_filters_promoted_to_errors_do_not_abort_the_repair(monkeypatch, fresh):
    """PYTHONWARNINGS=error and `pytest -W error` are both real. The repair is
    more important than its own announcement."""
    import warnings

    _stage(monkeypatch, fresh, MISMATCH)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fresh.disable_torchaudio_if_cuda_mismatched()
    assert sys.modules.get("torchaudio", "missing") is None


def test_the_check_itself_is_never_patched_out():
    """Patching _check_cuda_version would leave broken CUDA ops importable; the package must go absent."""
    import ast
    import inspect
    import textwrap

    from unsloth import import_fixes

    func = import_fixes.disable_torchaudio_if_cuda_mismatched
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    # The docstring names it on purpose; strip it via AST, only the body is a claim.
    body = tree.body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    code = "\n".join(ast.unparse(node) for node in body)
    assert "_check_cuda_version" not in code


def test_it_runs_before_the_torchcodec_repair_because_it_has_to():
    """Torchaudio is imported eagerly, long before the torchcodec repair, so its guard must run first."""
    from pathlib import Path

    init = (Path(import_fixes_dir()) / "_gpu_init.py").read_text()
    assert init.index("disable_torchaudio_if_cuda_mismatched()") < init.index(
        "disable_torchcodec_if_broken()"
    )


def import_fixes_dir():
    import unsloth
    from pathlib import Path
    return Path(unsloth.__file__).parent


def test_the_guard_runs_before_anything_can_import_torchaudio():
    """The torchaudio guard must run before the unsloth_zoo import, which itself reaches torchaudio."""
    from pathlib import Path

    src = (
        (Path(__file__).resolve().parents[1] / "unsloth" / "_gpu_init.py")
        .read_text(encoding = "utf-8")
        .splitlines()
    )

    def line_of(predicate):
        for i, line in enumerate(src):
            if predicate(line):
                return i
        return None

    call = line_of(lambda l: l.strip() == "disable_torchaudio_if_cuda_mismatched()")
    zoo = line_of(lambda l: l.strip() == "import unsloth_zoo")
    assert call is not None, "the guard is never called"
    assert zoo is not None, "could not find the unsloth_zoo import"
    assert call < zoo, (
        f"disable_torchaudio_if_cuda_mismatched() runs at line {call + 1}, "
        f"after `import unsloth_zoo` at line {zoo + 1}; torchaudio is already "
        f"imported by then and the guard cannot help"
    )
