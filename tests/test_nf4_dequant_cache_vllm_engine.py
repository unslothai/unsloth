# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The NF4 dequant cache's auto mode stays off while a vLLM engine runs in this process, not merely while vllm
is imported: `import unsloth` probes vllm whenever it is installed, which turned auto mode off for every QLoRA
run on such a machine. Loads dequant_cache.py from its file (no unsloth import)."""

import gc
import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(HERE, "unsloth", "kernels", "dequant_cache.py")


@pytest.fixture(scope = "module")
def dc():
    from torch.optim import optimizer

    spec = importlib.util.spec_from_file_location("_test_dequant_cache_vllm_engine", PATH)
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, spec.name, module)
        patch.setattr(
            optimizer, "_global_optimizer_post_hooks", optimizer._global_optimizer_post_hooks.copy()
        )
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            callback = getattr(module, "_sweep_after_gc", None)
            if callback in gc.callbacks:
                gc.callbacks.remove(callback)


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


def test_engine_started_with_empty_cache_drops_the_budget(dc, monkeypatch):
    """An engine built mid-training while the cache is empty must not leave a positive budget behind."""
    _vllm(monkeypatch, "state_no_world")
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_ACTIVE", 1)
    monkeypatch.setattr(dc, "_SEEN", {0})
    monkeypatch.setattr(dc, "_CACHE", {})
    monkeypatch.setattr(dc, "_HELD", {})
    monkeypatch.setattr(dc, "_BUDGET", {0: 7 << 30})
    sys.modules["vllm.distributed.parallel_state"]._WORLD = object()
    dc._on_optimizer_step(None, (), {})
    assert dc._BUDGET.get(0, 0) == 0
    assert not dc._auto_allowed()


@pytest.mark.parametrize("cached", [False, True])
def test_inactive_step_does_not_probe_cuda_and_still_releases_cache(dc, monkeypatch, cached):
    probes, cleared = [], []
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_ACTIVE", 0)
    monkeypatch.setattr(dc, "_SEEN", {0})
    monkeypatch.setattr(dc, "_CACHE", {"entry": None} if cached else {})
    monkeypatch.setattr(dc, "_auto_allowed", lambda: probes.append(True) or True)

    def clear(release = False):
        cleared.append(release)
        dc._CACHE.clear()

    monkeypatch.setattr(dc, "clear_dequant_cache", clear)
    dc._on_optimizer_step(None, (), {})
    assert probes == []
    assert cleared == ([True] if cached else [])


def test_inactive_hook_compiles_after_a_cache_has_seen_weights(dc, monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False)
    monkeypatch.setattr(dc, "_MODE", "auto")
    monkeypatch.setattr(dc, "_DISABLED", False)
    monkeypatch.setattr(dc, "_ACTIVE", 0)
    monkeypatch.setattr(dc, "_SEEN", {0})
    monkeypatch.setattr(dc, "_CACHE", {})
    monkeypatch.delenv("UNSLOTH_VLLM_STANDBY", raising = False)
    monkeypatch.delitem(sys.modules, "vllm.distributed.parallel_state", raising = False)

    def step(value):
        dc._on_optimizer_step(None, (), {})
        return value + 1

    torch._dynamo.reset()
    try:
        compiled = torch.compile(step, backend = "eager", fullgraph = True)
        torch.testing.assert_close(compiled(torch.ones(2)), torch.full((2,), 2.0))
    finally:
        torch._dynamo.reset()
