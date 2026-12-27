# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import types
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from utils import host_memory
from core.inference import diffusion_memory as dm

GIB = 1024**3
MIB = 1024**2


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(text, encoding = "utf-8")


def _stat(directory: Path, **counters) -> None:
    _write(directory / "memory.stat", "".join(f"{k} {v}\n" for k, v in counters.items()))


@pytest.fixture
def cg(tmp_path, monkeypatch):
    root = tmp_path / "cgroup"
    root.mkdir()
    proc = tmp_path / "proc_self_cgroup"
    monkeypatch.setattr(host_memory, "CGROUP_ROOT", str(root))
    monkeypatch.setattr(host_memory, "PROC_SELF_CGROUP", str(proc))
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(llama_cpp, "_PROC_SELF_CGROUP", str(proc))
    monkeypatch.delenv(dm.PIN_CREDIT_MAPPED_ENV, raising = False)
    # no Windows commit limit below
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: 1 << 30)

    import psutil

    host = {"total": 94 * GIB, "available": 80 * GIB}
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(
            total = host["total"], available = host["available"], percent = 20.0
        ),
    )
    return types.SimpleNamespace(root = root, proc = proc, host = host)


def _scope(cg, *, limit, current, **stat) -> Path:
    cg.proc.write_text("0::/app.slice/run-x.scope\n", encoding = "utf-8")
    d = cg.root / "app.slice" / "run-x.scope"
    _write(d / "memory.max", str(limit))
    _write(d / "memory.current", str(current))
    _stat(d, **stat)
    return d


def _reserve(limit_gib: int) -> int:
    return max(dm._PIN_RESERVE_MIN_MIB, int(limit_gib * 1024 * dm._PIN_RESERVE_FRACTION))


def test_same_live_set_reads_the_same_budget_on_either_lru_list(cg):
    common = dict(anon = 40 * GIB, file_mapped = 20 * GIB, file_dirty = 0, file_writeback = 0)
    _scope(cg, limit = 70 * GIB, current = 60 * GIB, inactive_file = 20 * GIB, active_file = 0, **common)
    on_inactive = dm._pin_budget_mib()
    _scope(cg, limit = 70 * GIB, current = 60 * GIB, inactive_file = 0, active_file = 20 * GIB, **common)
    on_active = dm._pin_budget_mib()
    assert on_inactive == on_active == 30 * 1024 - _reserve(70)
    # The general reader is stricter.
    assert host_memory.cgroup_headroom_mib() == 10 * 1024


def test_kill_switch_restores_the_uncredited_budget(cg, monkeypatch):
    _scope(
        cg,
        limit = 70 * GIB,
        current = 60 * GIB,
        anon = 40 * GIB,
        inactive_file = 0,
        active_file = 20 * GIB,
        file_mapped = 20 * GIB,
    )
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")
    assert dm._pin_budget_mib() == 0  # 10 GiB is under the 10.5 GiB reserve
    monkeypatch.delenv(dm.PIN_CREDIT_MAPPED_ENV)
    assert dm._pin_budget_mib() == 30 * 1024 - _reserve(70)


def test_an_earlier_reading_is_not_added_to_the_credited_one(cg, monkeypatch):
    _scope(
        cg,
        limit = 70 * GIB,
        current = 60 * GIB,
        anon = 40 * GIB,
        inactive_file = 0,
        active_file = 20 * GIB,
        file_mapped = 20 * GIB,
    )
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 30 * 1024)
    assert dm._pin_budget_mib() == 30 * 1024 - _reserve(70)


def test_dirty_and_writeback_pages_stay_uncredited(cg):
    _scope(
        cg,
        limit = 32 * GIB,
        current = 30 * GIB,
        inactive_file = 2 * GIB,
        active_file = 10 * GIB,
        file_mapped = 4 * GIB,
        file_dirty = 1 * GIB,
        file_writeback = 1 * GIB,
    )
    assert host_memory.cgroup_headroom_mib() == 8 * 1024
    assert host_memory.credited_cgroup_headroom_mib() == 12 * 1024
    assert dm._pin_budget_mib() == 12 * 1024 - _reserve(32)


def test_shmem_is_never_credited(cg):
    """Mapped tmpfs pages count in file_mapped but are on the anon LRU."""
    _scope(
        cg,
        limit = 32 * GIB,
        current = 24 * GIB,
        shmem = 12 * GIB,
        inactive_file = 2 * GIB,
        active_file = 0,
        file_mapped = 12 * GIB,
    )
    assert host_memory.credited_cgroup_headroom_mib() == 10 * 1024
    assert dm._pin_budget_mib() == 10 * 1024 - _reserve(32)


def test_host_memavailable_still_bounds_the_credit(cg):
    _scope(
        cg,
        limit = 70 * GIB,
        current = 60 * GIB,
        inactive_file = 0,
        active_file = 20 * GIB,
        file_mapped = 20 * GIB,
    )
    cg.host["available"] = 15 * GIB
    assert dm._pin_budget_mib() == 15 * 1024 - _reserve(70)
    cg.host["available"] = 6 * GIB  # Below the cgroup: no credit.
    assert dm._pin_budget_mib() == 0


def test_tightest_level_binds_with_the_credit(cg):
    leaf = _scope(
        cg,
        limit = 70 * GIB,
        current = 60 * GIB,
        inactive_file = 0,
        active_file = 20 * GIB,
        file_mapped = 20 * GIB,
    )
    parent = leaf.parent
    _write(parent / "memory.max", str(72 * GIB))
    _write(parent / "memory.current", str(68 * GIB))
    _stat(parent, inactive_file = 0, active_file = 20 * GIB, file_mapped = 20 * GIB)
    # leaf 70 - 40 = 30, parent 72 - 48 = 24 GiB.
    assert dm._pin_budget_mib() == 24 * 1024 - _reserve(70)


def test_no_limit_is_unchanged(cg):
    cg.proc.write_text("0::/\n", encoding = "utf-8")
    assert host_memory.credited_cgroup_headroom_mib() is None
    assert dm._pin_budget_mib() == 80 * 1024 - int(94 * 1024 * dm._PIN_RESERVE_FRACTION)


def test_v1_hierarchical_mapped_pages_are_credited(cg):
    cg.proc.write_text("12:memory:/docker/abc\n", encoding = "utf-8")
    d = cg.root / "memory" / "docker" / "abc"
    _write(d / "memory.limit_in_bytes", str(64 * GIB))
    _write(d / "memory.usage_in_bytes", str(60 * GIB))
    _stat(
        d,
        inactive_file = 50 * GIB,
        active_file = 50 * GIB,
        mapped_file = 50 * GIB,
        total_inactive_file = 2 * GIB,
        total_active_file = 18 * GIB,
        total_mapped_file = 16 * GIB,
        total_dirty = 1 * GIB,
        total_writeback = 0,
    )
    # Uncredited: 64 - (60 - 2 - 1) = 7 GiB. Credited: 64 - (60 - 2 - 17) = 23 GiB.
    assert host_memory.cgroup_headroom_mib() == 7 * 1024
    assert host_memory.credited_cgroup_headroom_mib() == 23 * 1024
    assert dm._pin_budget_mib() == 23 * 1024 - _reserve(64)


def test_v1_level_counters_without_totals(cg):
    cg.proc.write_text("12:memory:/docker/abc\n", encoding = "utf-8")
    d = cg.root / "memory" / "docker" / "abc"
    _write(d / "memory.limit_in_bytes", str(16 * GIB))
    _write(d / "memory.usage_in_bytes", str(14 * GIB))
    _stat(d, inactive_file = 1 * GIB, active_file = 6 * GIB, mapped_file = 2 * GIB)
    assert host_memory.cgroup_headroom_mib() == 7 * 1024
    assert host_memory.credited_cgroup_headroom_mib() == 9 * 1024


def test_unreadable_stat_never_raises(cg):
    d = _scope(cg, limit = 32 * GIB, current = 20 * GIB)
    _write(d / "memory.stat", "garbage\nactive_file x\n")
    assert host_memory.credited_cgroup_headroom_mib() == 12 * 1024
    assert dm._pin_budget_mib() == 12 * 1024 - _reserve(32)


def test_integrated_gpu_still_never_pins(cg, monkeypatch):
    _scope(
        cg,
        limit = 70 * GIB,
        current = 60 * GIB,
        inactive_file = 0,
        active_file = 20 * GIB,
        file_mapped = 20 * GIB,
    )
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda device = None: False)
    monkeypatch.delenv(dm.GROUP_OFFLOAD_PIN_ENV, raising = False)
    assert dm._streamed_pin_plan(1024, 1024) == (False, False)


def _a_loaded_model(cg):
    """Refused in 42.5 GB: "8.2 GB is free now" beside 16 GB of mapped weights."""
    return _scope(
        cg,
        limit = 45_656_047_616,
        current = 45_656_047_616 - 8_396 * MIB,
        anon = 17_500 * MIB,
        inactive_file = 0,
        active_file = 16_000 * MIB,
        file_mapped = 16_000 * MIB,
    )


def test_new_buffers_may_take_the_place_of_mapped_model_files(cg, monkeypatch):
    _a_loaded_model(cg)
    assert dm._available_system_memory_mib() == 8_396
    assert dm._allocatable_host_memory_mib() == 8_396 + 16_000
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")
    assert dm._allocatable_host_memory_mib() == 8_396


def test_the_host_still_limits_the_credit_and_no_limit_changes_nothing(cg):
    _a_loaded_model(cg)
    cg.host["available"] = 9 * GIB
    assert dm._allocatable_host_memory_mib() == 9 * 1024
    cg.proc.write_text("0::/\n", encoding = "utf-8")
    assert dm._allocatable_host_memory_mib() == dm._available_system_memory_mib() == 9 * 1024


def test_an_edit_stores_its_pictures_in_that_memory(cg, monkeypatch):
    from core.inference import diffusion_q21_host_prefix as host_prefix

    _a_loaded_model(cg)
    released = []
    monkeypatch.setattr(dm, "release_pinned_host_memory", lambda: released.append(1))
    needed = 10 * 1024 - host_prefix._HOST_RESERVE_MIB  # "would also run with 10.0 GB"
    pipe = types.SimpleNamespace()
    assert host_prefix._free_host_mib(pipe, needed) >= 10 * 1024 and not released
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")
    assert host_prefix._free_host_mib(pipe, needed) == 8_396 and released


def _mapped_linear(tmp_path, monkeypatch, name, mib):
    """A Linear over a view of a file; ``_file_mapped_ranges`` is stated for every OS."""
    import torch

    from ._sparse_file import extend_sparse
    from core.inference import video_load_host_ram as host_ram

    count = mib * MIB // 4
    path = tmp_path / name
    with open(path, "wb") as f:
        extend_sparse(f, count * 4)
    module = torch.nn.Linear(1, 1, bias = False)
    module.weight = torch.nn.Parameter(
        torch.from_file(str(path), shared = False, size = count).view(1, -1), requires_grad = False
    )
    start = module.weight.data_ptr()
    ranges = [*host_ram._file_mapped_ranges(), (start, start + count * 4)]
    monkeypatch.setattr(host_ram, "_file_mapped_ranges", lambda: sorted(set(ranges)))
    return module


def test_weights_read_in_every_step_are_not_free(cg, tmp_path, monkeypatch):
    from core.inference import diffusion, diffusion_vae_oom, video_ltx25_te_worker as worker

    _a_loaded_model(cg)
    pipe = types.SimpleNamespace(
        transformer = _mapped_linear(tmp_path, monkeypatch, "denoiser", 64),
        text_encoder = _mapped_linear(tmp_path, monkeypatch, "encoder", 32),
    )
    keep = dm._mapped_denoiser_mib(pipe)
    assert keep == 64
    assert dm._allocatable_host_memory_mib(keep) == 8_396 + 16_000 - 64
    assert diffusion_vae_oom._host_free_mib(keep) == 8_396 + 16_000 - 64
    assert dm._allocatable_host_memory_mib(20_000) == 8_396  # never below the plain one
    monkeypatch.setattr(worker, "_SERVER_MAPPED_MIB", [keep])
    monkeypatch.setattr(sys, "platform", "linux")
    assert worker._host_headroom(True)[0] >> 20 == 8_396 + 16_000 - 64

    from core.inference import diffusion_q21_host_prefix as host_prefix

    monkeypatch.setattr(dm, "release_pinned_host_memory", lambda: None)
    assert host_prefix._free_host_mib(pipe, 1024) == 8_396 + 16_000 - 64
    monkeypatch.setattr(dm, "_mapped_denoiser_mib", lambda pipe: 16_000)
    monkeypatch.setattr(diffusion, "_release_failed_load_memory", lambda: None)
    assert host_prefix._free_host_mib(pipe, 1024) == 8_396
    assert diffusion._controlnet_ram_short(9_000, pipe) == 8_396


def test_whole_module_offload_reads_the_file_before_the_steps(tmp_path, monkeypatch):
    class CpuOffload:
        pass

    denoiser = _mapped_linear(tmp_path, monkeypatch, "denoiser", 8)
    denoiser._hf_hook = CpuOffload()
    assert dm._mapped_denoiser_mib(types.SimpleNamespace(transformer = denoiser)) == 0
    assert dm._mapped_denoiser_mib(None) == 0


@pytest.mark.parametrize("reserve_mib, room", [(24_300, True), (24_301, False)])
def test_a_lora_merge_pays_for_the_mapped_weights_it_writes(
    cg, tmp_path, monkeypatch, reserve_mib, room
):
    """The backup is new memory, and a write makes the mapped page process memory: 48 MiB each."""
    from core.inference import diffusion_lora_quant_merge as merge

    _a_loaded_model(cg)
    module = _mapped_linear(tmp_path, monkeypatch, "denoiser", 48)
    monkeypatch.setattr(merge, "_HOST_RESERVE", reserve_mib * MIB)
    assert merge._host_room([types.SimpleNamespace(module = module)]) is room


@pytest.fixture
def unread_model(cg, tmp_path, monkeypatch):
    """A 20 GiB model file in the page cache of a 48 GiB container, mapped but not yet read through the mapping."""
    monkeypatch.setattr(dm.sys, "platform", "linux")
    cached = dict(active_file = 0, file_mapped = 0, file_dirty = 0, file_writeback = 0)
    _scope(cg, limit = 48 * GIB, current = 24 * GIB, anon = 4 * GIB, inactive_file = 20 * GIB, **cached)
    assert dm._available_system_memory_mib() == 44 * 1024
    return _mapped_linear(tmp_path, monkeypatch, "denoiser", 20 * 1024)


@pytest.mark.parametrize("reserve_gib, room", [(4, True), (5, False)])
def test_cached_weights_that_a_lora_merge_writes_are_not_free(
    unread_model, monkeypatch, reserve_gib, room
):
    """44 GiB look free; the backup takes 20 and the written pages 20."""
    from core.inference import diffusion_lora_quant_merge as merge

    monkeypatch.setattr(merge, "_HOST_RESERVE", reserve_gib * GIB)
    assert merge._host_room([types.SimpleNamespace(module = unread_model)]) is room


@pytest.mark.parametrize("reserve_gib, room", [(4, True), (5, False)])
def test_cached_weights_that_a_lora_fold_writes_are_not_free(
    unread_model, monkeypatch, reserve_gib, room
):
    import torch

    from core.inference import diffusion_lora_fuse as fuse
    from core.inference import diffusion_small_host

    monkeypatch.setattr(diffusion_small_host, "host_reserve_mib", lambda _total: reserve_gib * 1024)
    plan = [(unread_model, ["k"], unread_model.weight)]
    written = fuse._mapped_mib(torch.device("cpu"), plan)
    assert written == 20 * 1024
    assert fuse._host_backup_fits(20 * GIB, written) is room
    # Weights on a card were copied there; folding them writes nothing to the file's pages.
    assert fuse._mapped_mib(torch.device("cuda"), plan) == 0


def test_other_systems_do_not_count_a_mapped_file_as_free(unread_model, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert dm._host_memory_after_writing_mib(20 * 1024) == dm._available_system_memory_mib()


@pytest.mark.parametrize("size_mib, short", [(9_000, False), (24_000, True)])
def test_a_controlnet_is_refused_only_for_memory_that_is_not_there(
    cg, monkeypatch, size_mib, short
):
    from core.inference import diffusion

    _a_loaded_model(cg)
    monkeypatch.setattr(diffusion, "_release_failed_load_memory", lambda: None)
    assert (diffusion._controlnet_ram_short(size_mib) is not None) == short
