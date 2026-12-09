# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""NCCL_GRAPH_REGISTER=0 is set only for Ulysses context parallelism on NCCL < 2.32.3, and never over a
user value."""

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_UNSLOTH = Path(__file__).resolve().parents[1] / "unsloth"
_NAME = "NCCL_GRAPH_REGISTER"
_OLD = (2, 30, 7)  # torch 2.15 wheels
_FIXED = (2, 32, 3)


def _module():
    spec = importlib.util.spec_from_file_location("_unsloth_nccl_env_gr", _UNSLOTH / "nccl_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "env",
    [
        {"UNSLOTH_CP_SIZE": "2"},
        {"UNSLOTH_CP_SIZE": "4", "UNSLOTH_CP_BACKEND": "ulysses"},
        {"UNSLOTH_CP_SIZE": "2", "UNSLOTH_CP_BACKEND": "Auto"},
    ],
)
def test_set_for_ulysses_on_old_nccl(env):
    env = dict(env)
    assert _module().apply_ulysses_graph_register_env(env, nccl_version = _OLD) is True
    assert env[_NAME] == "0"


@pytest.mark.parametrize(
    "env, version",
    [
        ({}, _OLD),
        ({"UNSLOTH_CP_SIZE": "1"}, _OLD),
        ({"UNSLOTH_CP_SIZE": "2", "UNSLOTH_CP_BACKEND": "ring"}, _OLD),
        ({"UNSLOTH_CP_SIZE": "2"}, _FIXED),
        ({"UNSLOTH_CP_SIZE": "2"}, (2, 33, 0)),
        ({"UNSLOTH_CP_SIZE": "bad"}, _OLD),
    ],
)
def test_untouched_otherwise(env, version):
    env = dict(env)
    before = dict(env)
    assert _module().apply_ulysses_graph_register_env(env, nccl_version = version) is False
    assert env == before


@pytest.mark.parametrize("value", ["0", "1", ""])
def test_user_value_wins(value):
    env = {"UNSLOTH_CP_SIZE": "2", _NAME: value}
    assert _module().apply_ulysses_graph_register_env(env, nccl_version = _OLD) is False
    assert env[_NAME] == value


def test_no_nccl_leaves_it_alone(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "_nccl_version", lambda: None)
    env = {"UNSLOTH_CP_SIZE": "2"}
    assert mod.apply_ulysses_graph_register_env(env) is False
    assert _NAME not in env


def test_reads_the_library_version(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "_nccl_version", lambda: _OLD)
    env = {"UNSLOTH_CP_SIZE": "2"}
    assert mod.apply_ulysses_graph_register_env(env) is True
    monkeypatch.setattr(mod, "_nccl_version", lambda: _FIXED)
    env = {"UNSLOTH_CP_SIZE": "2"}
    assert mod.apply_ulysses_graph_register_env(env) is False


def test_set_after_the_process_group_exists(monkeypatch):
    # NCCL first reads it at the first captured collective, so a config-only request still gets it.
    fake = types.ModuleType("torch.distributed")
    fake.is_available = lambda: True
    fake.is_initialized = lambda: True
    monkeypatch.setitem(sys.modules, "torch.distributed", fake)
    env = {"UNSLOTH_CP_SIZE": "2"}
    assert _module().apply_ulysses_graph_register_env(env, nccl_version = _OLD) is True
    assert env[_NAME] == "0"


@pytest.mark.parametrize("ulysses, expected", [(True, True), (False, False)])
def test_explicit_backend_overrides_the_env(ulysses, expected):
    env = {"UNSLOTH_CP_SIZE": "1"} if ulysses else {"UNSLOTH_CP_SIZE": "2"}
    assert (
        _module().apply_ulysses_graph_register_env(env, nccl_version = _OLD, ulysses = ulysses)
        is expected
    )
    assert (env.get(_NAME) == "0") is expected
    env = {_NAME: "1"}
    assert _module().apply_ulysses_graph_register_env(env, nccl_version = _OLD, ulysses = True) is False
    assert env[_NAME] == "1"


def _top_level_functions_calling(path, name):
    """Names of the module-level functions with a nested `name(..., ulysses = True)` call."""
    found = set()
    for fn in ast.parse(path.read_text(encoding = "utf-8")).body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for sub in ast.walk(fn):
            if (
                isinstance(sub, ast.Call)
                and getattr(sub.func, "id", getattr(sub.func, "attr", None)) == name
                and any(
                    kw.arg == "ulysses" and getattr(kw.value, "value", None) is True
                    for kw in sub.keywords
                )
            ):
                found.add(fn.name)
    return found


def test_config_only_ulysses_trainer_applies_it():
    # SFTTrainer and DPOTrainer / GRPOTrainer all enable Ulysses from context_parallel_size in the config alone,
    # with no UNSLOTH_CP_SIZE at import.
    found = _top_level_functions_calling(
        _UNSLOTH / "context_parallel.py", "apply_ulysses_graph_register_env"
    )
    assert {"patch_sft_trainer", "patch_rl_trainer"} <= found, found


def test_nccl_version_does_not_start_cuda():
    torch = pytest.importorskip("torch")
    version = _module()._nccl_version()
    if version is not None:
        assert len(version) == 3 and all(isinstance(x, int) for x in version)
    assert not torch.cuda.is_initialized()


def test_init_process_group_wrapper_applies_it(monkeypatch):
    torch = pytest.importorskip("torch")
    mod = _module()
    seen = {}
    monkeypatch.setattr(mod, "_nccl_version", lambda: _OLD)
    monkeypatch.setenv("UNSLOTH_CP_SIZE", "2")
    monkeypatch.delenv(_NAME, raising = False)
    monkeypatch.setattr(
        torch.distributed,
        "init_process_group",
        lambda backend = None, **kw: seen.setdefault("value", __import__("os").environ.get(_NAME)),
    )
    mod.init_default_process_group("nccl")
    assert seen["value"] == "0"


def test_import_unsloth_applies_it_after_the_layout_variables():
    """unsloth/__init__.py calls it after apply_parallel_env (which writes UNSLOTH_CP_SIZE) and before
    anything that can create a process group (the device binding, model code)."""
    tree = ast.parse((_UNSLOTH / "__init__.py").read_text(encoding = "utf-8"))
    calls = {}
    for node in tree.body:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                f = sub.func
                name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
                calls.setdefault(name, sub.lineno)
    assert calls["_apply_parallel_env"] < calls["_apply_ulysses_graph_register_env"]
    assert calls["_apply_ulysses_graph_register_env"] < calls["_bind_local_cuda_device"]
    # _nccl_version imports torch: ROCm's AMDGPU_ASIC_ID_TABLE_PATH must already be set (libdrm reads it then).
    assert calls["_configure_amdgpu_ids"] < calls["_apply_ulysses_graph_register_env"]
    parallel_env = (_UNSLOTH / "parallel_env.py").read_text(encoding = "utf-8")
    assert "apply_ulysses_graph_register_env()" in parallel_env
