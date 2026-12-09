# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The FLA autotuner fast path latches its config once; another thread can read it mid latch.

CPU only: a stand-in `fla.ops.utils.cache` module carries a minimal CachedAutotuner, since the
patch only replaces `CachedAutotuner.run`. The interleaving is forced deterministically: when the
config attribute is stored, a second launch runs before the latching call continues, which is
what a thread switch at that point does.
"""

import sys
import types

import pytest

U = pytest.importorskip("unsloth.models._utils")
PATCHER = getattr(U, "patch_fla_autotuner_fast_path", None)


class _Config:
    pre_hook = None

    def all_kwargs(self):
        return {"BLOCK": 64, "num_warps": 4}


class _Fn:
    def __init__(self):
        self.calls = []

    def run(self, *args, **kwargs):
        self.calls.append(kwargs)


@pytest.fixture
def fake_fla(monkeypatch):
    class CachedAutotuner:
        def __init__(self):
            self.configs = [_Config()]
            self.cache = {}
            self.fn = _Fn()

        def run(self, *args, **kwargs):  # the original path; not reached with one config
            raise AssertionError("single-config launches must take the fast path")

    mod = types.ModuleType("fla.ops.utils.cache")
    mod.CachedAutotuner = CachedAutotuner
    for name in ("fla", "fla.ops", "fla.ops.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.utils.cache", mod)
    return CachedAutotuner


@pytest.mark.skipif(PATCHER is None, reason = "no patch_fla_autotuner_fast_path")
def test_launch_racing_the_latch_sees_a_complete_config(fake_fla):
    PATCHER()
    assert getattr(fake_fla.run, "_unsloth_fast_path", False)

    racing_errors = []

    class Racing(fake_fla):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if name == "_unsloth_fixed_config" and not getattr(self, "_raced", False):
                object.__setattr__(self, "_raced", True)
                try:
                    self.run("x", 8)  # the other thread's launch, between the two stores
                except Exception as exc:
                    racing_errors.append(exc)

    tuner = Racing()
    tuner.run("x", 8)
    assert racing_errors == []
    assert tuner.fn.calls == [{"BLOCK": 64, "num_warps": 4}] * 2
