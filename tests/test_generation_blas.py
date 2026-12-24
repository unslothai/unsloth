# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate() enters unsloth_zoo's generation BLAS scope (Radeon) and keeps its name, result and errors."""

import contextlib
import inspect

import pytest

import unsloth  # noqa: F401
from unsloth.models import _generation_blas as gb
from unsloth.models import llama, vision


def test_generate_runs_inside_the_scope(monkeypatch):
    log = []

    @contextlib.contextmanager
    def scope():
        log.append("in")
        try:
            yield
        finally:
            log.append("out")

    monkeypatch.setattr(gb, "generation_blas", scope)

    def unsloth_fast_generate(
        self,
        x,
        fail = False,
    ):
        log.append(x)
        if fail:
            raise ValueError(x)
        return x + 1

    wrapped = gb.with_generation_blas(unsloth_fast_generate)
    assert wrapped.__name__ == "unsloth_fast_generate"
    assert wrapped(None, 1) == 2
    with pytest.raises(ValueError):
        wrapped(None, 2, fail = True)
    assert log == ["in", 1, "out", "in", 2, "out"]


def test_older_zoo_changes_nothing(monkeypatch):
    monkeypatch.setattr(gb, "generation_blas", None)
    assert gb.with_generation_blas(len) is len


def test_both_generate_installs_use_it():
    for module in (llama, vision):
        source = inspect.getsource(module)
        assert "with_generation_blas(\n" in source
