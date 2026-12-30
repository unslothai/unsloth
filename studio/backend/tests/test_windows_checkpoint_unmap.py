# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native Windows: the token table an encoder keeps in RAM must not keep its whole checkpoint mapped."""

import gc
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_memory as dm


def _encoder(table, streamed):
    module = torch.nn.Module()
    module.table = torch.nn.Parameter(table, requires_grad = False)
    group = types.SimpleNamespace(cpu_param_dict = streamed)
    return module, group


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 1000)


@pytest.mark.parametrize("case", ["alone", "read", "heap", "packed", "no_ram", "linux"])
def test_only_a_table_that_alone_holds_its_file_gets_its_own_copy(windows, monkeypatch, case):
    table, other = torch.arange(64.0), torch.ones(8)
    base = None if case == "heap" else 4096
    monkeypatch.setattr(dm, "_mapped_file_base", lambda _address: base)
    trimmed = []
    monkeypatch.setattr(dm, "_trim_mapping", trimmed.append)
    streamed = {"read": {"w": other}, "packed": {"w": object()}}.get(case, {})
    if case == "no_ram":
        monkeypatch.setattr(dm, "_pin_budget_mib", lambda: None)
    if case == "linux":
        monkeypatch.setattr(dm.sys, "platform", "linux")
    module, group = _encoder(table, streamed)
    monkeypatch.setattr(dm, "_offload_groups", lambda _m: [group])
    own = dm.own_copies_of_mapped_leftovers(module)
    assert [t is module.table for t, _copy in own] == ([True] if case == "alone" else [])
    assert trimmed == ([4096] if case == "alone" else [])
    if own:
        assert own[0][1].tolist() == table.tolist() and own[0][1].data_ptr() != table.data_ptr()


def test_the_idle_job_swaps_the_table_under_the_generation_lock(windows, monkeypatch):
    module, _ = _encoder(torch.arange(8.0), {})
    fresh = torch.arange(8.0)
    lock, seen = threading.Lock(), []
    monkeypatch.setattr(dm, "own_copies_of_mapped_leftovers", lambda m: [(m.table, fresh)])
    monkeypatch.setattr(dm, "_encoder_slab_pins", lambda: True)
    job = dm._BackgroundHostCopy(module, [module], lock, lambda: False, None)
    table = module.table.data_ptr()

    def wait_quiet():
        seen.append((lock.locked(), module.table.data_ptr() == table))
        if len(seen) == 3:
            lock.release()  # the render ends
        return True

    monkeypatch.setattr(job, "_wait_quiet", wait_quiet)
    monkeypatch.setattr(job, "_next_group", lambda: None)
    lock.acquire()
    job._run()
    assert module.table.data_ptr() == fresh.data_ptr() and not lock.locked()
    assert seen[:3] == [(True, True)] * 3, "the table moved while a render held the lock"


def test_the_trim_walks_every_region_of_its_file_and_no_other(monkeypatch):
    import ctypes

    calls = []

    class _Unlock:
        def __call__(self, at, size):
            calls.append((at, size))

    kernel32 = types.SimpleNamespace(VirtualUnlock = _Unlock())
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: kernel32, raising = False)
    regions = {4096: (4096, 8192), 8192: (4096, 20480), 20480: (20480, 24576)}
    monkeypatch.setattr(dm, "_mapped_region", regions.get)
    dm._trim_mapping(4096)
    assert calls == [(4096, 4096), (8192, 12288)]


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows file mappings")
def test_a_real_checkpoint_is_unmapped(monkeypatch, tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "encoder.safetensors"
    save_file({"table": torch.arange(1 << 20).float(), "layer": torch.ones(64 << 20)}, str(path))
    with safe_open(str(path), framework = "pt", device = "cpu") as handle:
        table, layer = handle.get_tensor("table"), handle.get_tensor("layer")
    assert dm._mapped_file_base(table.data_ptr()) == dm._mapped_file_base(layer.data_ptr())
    assert dm._mapped_file_base(table.data_ptr()) is not None
    assert dm._mapped_file_base(torch.ones(1 << 22).data_ptr()) is None
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 1000)
    module, group = _encoder(table, {"layer": layer})
    monkeypatch.setattr(dm, "_offload_groups", lambda _m: [group])
    del table
    assert dm.own_copies_of_mapped_leftovers(module) == []  # the layer still reads the file
    group.cpu_param_dict.clear()
    del layer
    gc.collect()
    address = module.table.data_ptr()
    file = dm._mapped_file_base(address)
    assert file is not None  # the table alone keeps the file mapped
    for tensor, copy in dm.own_copies_of_mapped_leftovers(module):
        tensor.data = copy
    tensor = copy = None
    assert dm._mapped_file_base(address) != file
    assert module.table[-1].item() == (1 << 20) - 1
