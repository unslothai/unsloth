# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


class _Cfg:
    def __init__(self, block):
        self.BLOCK_SIZE_M = block


@pytest.fixture
def ac(monkeypatch, tmp_path):
    # Skip unsloth/__init__.py (needs a GPU).
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
        ("unsloth.kernels.moe", ROOT / "unsloth" / "kernels" / "moe"),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_MOE_AUTOTUNE_FORK_RNG", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    module = importlib.import_module("unsloth.kernels.moe.autotune_cache")
    yield module
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


def test_reader_during_save_never_loses_the_record(ac, monkeypatch):
    key = "k"
    ac.save_cached_config(key, _Cfg(64), _Cfg(64), _Cfg(64))
    seen = []
    real_dump = json.dump

    def slow_dump(obj, f, **kwargs):
        text = json.dumps(obj, **kwargs)
        f.write(text[:20])
        f.flush()
        seen.append(ac.load_cached_config(key))
        f.write(text[20:])

    monkeypatch.setattr(json, "dump", slow_dump)
    ac.save_cached_config(key, _Cfg(128), _Cfg(128), _Cfg(128))
    monkeypatch.setattr(json, "dump", real_dump)

    assert seen[0] is not None and seen[0]["config_fwd"] == {"BLOCK_SIZE_M": 64}
    loaded = ac.load_cached_config(key)
    assert loaded is not None and loaded["config_fwd"] == {"BLOCK_SIZE_M": 128}
    cache_dir = os.path.dirname(ac._get_cache_file_path(key))
    assert not [p for p in os.listdir(cache_dir) if p.endswith(".tmp")]


def test_unparseable_file_is_not_unlinked(ac):
    path = ac._get_cache_file_path("bad")
    with open(path, "w", encoding = "utf-8") as f:
        f.write('{"device_capa')
    assert ac.load_cached_config("bad") is None
    assert os.path.exists(path)


def _fake_tuner(*args, **kwargs):
    torch.randn(16)
    return ("fwd", "dx", "dw")


@pytest.mark.parametrize("fork", ["1", "0"])
def test_cold_tuning_does_not_advance_the_rng(ac, monkeypatch, fork):
    monkeypatch.setenv("UNSLOTH_MOE_AUTOTUNE_FORK_RNG", fork)
    monkeypatch.setattr(ac, "_run_moe_autotuning_on", _fake_tuner)
    torch.manual_seed(1234)
    warm = torch.randn(4)
    torch.manual_seed(1234)
    assert ac._run_moe_autotuning(8, 64, 32, 2, torch.bfloat16, 8192) == ("fwd", "dx", "dw")
    cold = torch.randn(4)
    assert torch.equal(warm, cold) == (fork == "1")


def test_replace_retries_a_transient_permission_error(ac, monkeypatch):
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append(src)
        if len(calls) < 3:
            raise PermissionError("in use")
        real_replace(src, dst)

    monkeypatch.setattr(ac.time, "sleep", lambda s: None)
    monkeypatch.setattr(os, "replace", flaky_replace)
    ac.save_cached_config("w", _Cfg(32), _Cfg(32), _Cfg(32))
    monkeypatch.setattr(os, "replace", real_replace)
    assert len(calls) == 3
    assert ac.load_cached_config("w")["config_fwd"] == {"BLOCK_SIZE_M": 32}
