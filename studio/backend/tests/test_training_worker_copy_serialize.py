# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from utils.rocm_pal_env import (
    AMD_SERIALIZE_COPY_ENV,
    AMD_SERIALIZE_COPY_MARKER_ENV,
    PAL_DISABLE_SDMA_ENV,
    apply_windows_rocm_copy_serialize_default,
    apply_windows_rocm_runtime_defaults,
    training_worker_copy_serialize_env,
)

ROCM = lambda: "2.11.0+rocm7.14.0"  # noqa: E731
TRAINING = Path(__file__).resolve().parent.parent / "core" / "training" / "training.py"


def test_studio_default_becomes_explicit_zero():
    env = {
        AMD_SERIALIZE_COPY_ENV: "3",
        AMD_SERIALIZE_COPY_MARKER_ENV: "1",
        PAL_DISABLE_SDMA_ENV: "1",
    }
    assert training_worker_copy_serialize_env(env) == {AMD_SERIALIZE_COPY_ENV: "0"}
    assert env == {
        AMD_SERIALIZE_COPY_ENV: "3",
        AMD_SERIALIZE_COPY_MARKER_ENV: "1",
        PAL_DISABLE_SDMA_ENV: "1",
    }


@pytest.mark.parametrize(
    "env",
    [
        {},
        {AMD_SERIALIZE_COPY_ENV: "3"},
        {AMD_SERIALIZE_COPY_ENV: "1", AMD_SERIALIZE_COPY_MARKER_ENV: "1"},
        {AMD_SERIALIZE_COPY_ENV: "0"},
        {AMD_SERIALIZE_COPY_MARKER_ENV: "1"},
    ],
)
def test_user_or_absent_values_are_left_alone(env):
    assert training_worker_copy_serialize_env(env) == {}


def test_never_raises():
    class Boom(dict):
        def get(self, *a, **k):
            raise RuntimeError("boom")

    assert training_worker_copy_serialize_env(Boom()) == {}


def test_startup_default_round_trip(monkeypatch):
    monkeypatch.delenv(AMD_SERIALIZE_COPY_ENV, raising = False)
    monkeypatch.delenv(AMD_SERIALIZE_COPY_MARKER_ENV, raising = False)
    import os

    assert apply_windows_rocm_copy_serialize_default(platform = "win32", torch_version = ROCM)
    assert training_worker_copy_serialize_env() == {AMD_SERIALIZE_COPY_ENV: "0"}
    assert os.environ[AMD_SERIALIZE_COPY_ENV] == "3"


def test_worker_side_reapply_keeps_the_zero():
    env = {AMD_SERIALIZE_COPY_ENV: "0", AMD_SERIALIZE_COPY_MARKER_ENV: "1"}
    apply_windows_rocm_runtime_defaults(env, platform = "win32", torch_version = ROCM)
    assert env[AMD_SERIALIZE_COPY_ENV] == "0"
    assert env[PAL_DISABLE_SDMA_ENV] == "1"


def _functions_calling(tree, callee):
    hits = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = {
                getattr(n.func, "id", getattr(n.func, "attr", None))
                for n in ast.walk(fn)
                if isinstance(n, ast.Call)
            }
            if callee in names:
                hits.append(fn)
    return hits


def test_every_training_worker_spawn_applies_the_override():
    tree = ast.parse(TRAINING.read_text(encoding = "utf-8"))
    spawners = _functions_calling(tree, "child_environment_for_spawn")
    assert len(spawners) >= 2
    for fn in spawners:
        lines = {
            getattr(n.func, "id", getattr(n.func, "attr", None)): n.lineno
            for n in ast.walk(fn)
            if isinstance(n, ast.Call)
        }
        assert "training_worker_copy_serialize_env" in lines, fn.name
        assert (
            lines["training_worker_copy_serialize_env"] < lines["child_environment_for_spawn"]
        ), fn.name
