# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The NF4 dequant cache's auto mode stays off while a vLLM engine runs in this process, not merely while vllm
is imported: `import unsloth` probes vllm whenever it is installed, which turned auto mode off for every QLoRA
run on such a machine. Loads dequant_cache.py from its file (no unsloth import)."""

import importlib.util
import os
import sys

import pytest

pytest.importorskip("torch")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(HERE, "unsloth", "kernels", "dequant_cache.py")


@pytest.fixture(scope = "module")
def dc():
    spec = importlib.util.spec_from_file_location("_test_dequant_cache_vllm_engine", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _vllm(monkeypatch, case):
    for name in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state"):
        monkeypatch.delitem(sys.modules, name, raising = False)
    monkeypatch.delenv("UNSLOTH_VLLM_STANDBY", raising = False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    if case == "absent":
        return
    monkeypatch.setitem(sys.modules, "vllm", type(sys)("vllm"))
    if case == "imported":
        return
    state = type(sys)("vllm.distributed.parallel_state")
    state._WORLD = None
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", state)
    if case == "engine":
        state._WORLD = (
            object()
        )  # set by init_distributed_environment in an in-process engine's worker
    if case == "standby":
        monkeypatch.setenv("UNSLOTH_VLLM_STANDBY", "1")


@pytest.mark.parametrize(
    "case, engine",
    [
        ("absent", False),
        ("imported", False),
        ("state_no_world", False),
        ("engine", True),
        ("standby", True),
    ],
)
def test_auto_mode_follows_a_loaded_engine_not_the_import(dc, monkeypatch, case, engine):
    _vllm(monkeypatch, case)
    assert dc._auto_allowed() is (not engine)
    assert dc.vllm_engine_loaded() is engine


def test_engine_started_mid_training_turns_auto_off_at_the_next_safe_point(dc, monkeypatch):
    """The check runs at every optimizer step, so an engine built after training starts still clears the cache."""
    _vllm(monkeypatch, "state_no_world")
    assert dc._auto_allowed()
    sys.modules["vllm.distributed.parallel_state"]._WORLD = object()
    assert not dc._auto_allowed()
    cleared = []
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_ACTIVE", 1)
    monkeypatch.setattr(dc, "_SEEN", {0})
    monkeypatch.setattr(dc, "_CACHE", {"entry": None})
    monkeypatch.setattr(dc, "clear_dequant_cache", lambda release = False: cleared.append(release))
    dc._on_optimizer_step(None, (), {})
    assert cleared == [True]
