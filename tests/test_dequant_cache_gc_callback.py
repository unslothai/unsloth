# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The NF4 dequant cache holds its gc callback only while something is cached: with any gc callback registered,
loading and saving run all their full gc.collect() passes instead of stopping after an empty one."""

import gc
import importlib.util
import sys
import threading
import time

import pytest
import torch
from unsloth._gc_passes import collect_garbage
from unsloth.kernels import dequant_cache as dc


class _Dense:
    """Stands in for the dense copy: only its device index and size are read."""

    device = torch.device("cpu")

    def numel(self):
        return 128

    def element_size(self):
        return 2


def _admit(W):
    with dc._lock:
        dc._put(
            (W.data_ptr(), torch.bfloat16),
            [dc._storage_ref(W), W._version, None, None, _Dense(), dc._owner_ref(W)],
        )


def _weight():
    return torch.nn.Parameter(torch.zeros(8, 8, dtype = torch.uint8), requires_grad = False)


def _registered():
    return gc.callbacks.count(dc._sweep_after_gc)


@pytest.fixture
def quiet_gc():
    """No callback but the cache's, no automatic collection, and a heap with nothing left to find."""
    dc.clear_dequant_cache()
    others = [c for c in gc.callbacks if c is not dc._sweep_after_gc]
    for callback in others:
        gc.callbacks.remove(callback)
    was_enabled = gc.isenabled()
    gc.disable()
    for _ in range(10):
        if gc.collect() == 0:
            break
    try:
        yield
    finally:
        dc.clear_dequant_cache()
        gc.callbacks.extend(others)
        if was_enabled:
            gc.enable()


def _passes():
    before = gc.get_stats()[2]["collections"]
    collect_garbage()
    return gc.get_stats()[2]["collections"] - before


def test_the_import_registers_nothing(quiet_gc, monkeypatch):
    from torch.optim import optimizer

    hooks = optimizer._global_optimizer_post_hooks.copy()
    monkeypatch.setattr(optimizer, "_global_optimizer_post_hooks", hooks)
    before = list(gc.callbacks)
    spec = importlib.util.spec_from_file_location("_test_dequant_cache_gc_import", dc.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    try:
        spec.loader.exec_module(module)
        assert gc.callbacks == before
    finally:
        gc.callbacks[:] = before


def test_an_empty_cache_lets_the_collect_passes_stop_early(quiet_gc):
    assert dc.cached_count() == 0
    assert _registered() == 0
    assert _passes() == 1


def test_registered_once_while_cached_and_removed_by_a_clear(quiet_gc):
    weights = [_weight() for _ in range(3)]
    for W in weights:
        _admit(W)
    assert dc.cached_count() == 3 and _registered() == 1
    dc.clear_dequant_cache()
    assert _registered() == 0 and _passes() == 1
    dc.clear_dequant_cache()  # nothing cached: a no-op
    assert _registered() == 0
    _admit(weights[0])  # the next training run
    assert _registered() == 1


def test_a_deleted_weight_is_freed_by_the_next_collect_after_a_refill(quiet_gc):
    keep, gone = _weight(), _weight()
    _admit(keep)
    dc.clear_dequant_cache()
    _admit(keep)
    _admit(gone)
    del gone
    gc.collect()
    assert dc.cached_count() == 1
    del keep
    gc.collect()
    assert dc.cached_count() == 0


def test_emptied_entry_by_entry_then_filled_again(quiet_gc):
    keep, gone = _weight(), _weight()
    _admit(gone)
    del gone
    gc.collect()  # the sweep itself drops the last entry and stays registered
    assert dc.cached_count() == 0 and _registered() == 1
    _admit(keep)
    with dc._lock:
        dc._evict(None, 0)
    assert dc.cached_count() == 0
    _admit(keep)
    assert _registered() == 1
    del keep
    gc.collect()
    assert dc.cached_count() == 0
    dc.clear_dequant_cache()
    assert _registered() == 0 and _passes() == 1


@pytest.mark.parametrize("cache_first", [True, False])
@pytest.mark.parametrize("when", ["start", "stop"])
def test_a_clear_and_refill_while_python_walks_the_callbacks(quiet_gc, when, cache_first):
    keep, gone = _weight(), _weight()
    fired = []

    def other(phase, info):
        if phase == when and not fired:
            fired.append(phase)
            dc.clear_dequant_cache()
            _admit(gone)

    if cache_first:
        _admit(keep)
    gc.callbacks.append(other)
    try:
        _admit(keep)
        gc.collect()
        assert fired == [when] and dc.cached_count() == 1 and _registered() == 1
        del gone
        gc.collect()
        assert dc.cached_count() == 0
    finally:
        gc.callbacks.remove(other)


def test_a_finalizer_that_clears_during_a_collection(quiet_gc):
    class Cycle:
        def __init__(self):
            self.me = self

        def __del__(self):
            dc.clear_dequant_cache()

    W = _weight()
    _admit(W)
    Cycle()
    gc.collect()
    assert dc.cached_count() == 0 and _registered() == 0
    _admit(W)
    del W
    gc.collect()
    assert dc.cached_count() == 0


def test_threads_that_fill_and_clear_never_leave_an_unswept_entry(quiet_gc):
    weights = [_weight() for _ in range(4)]
    errors = []
    deadline = time.monotonic() + 120

    def work(W):
        try:
            for _ in range(200):
                _admit(W)
                with dc._lock:
                    if _registered() != (1 if dc.cached_count() else 0):
                        errors.append((_registered(), dc.cached_count()))
                dc.clear_dequant_cache()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target = work, args = (W,), daemon = True) for W in weights]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads) and time.monotonic() < deadline:
        gc.collect(0)  # walks the callbacks while the others change the list
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert dc.cached_count() == 0 and _registered() == 0
