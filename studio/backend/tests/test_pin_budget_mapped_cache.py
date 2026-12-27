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
    """A 64 MiB model file in the page cache of a 256 MiB container, mapped but not yet read through the mapping."""
    monkeypatch.setattr(dm.sys, "platform", "linux")
    cached = dict(active_file = 0, file_mapped = 0, file_dirty = 0, file_writeback = 0)
    _scope(cg, limit = 256 * MIB, current = 128 * MIB, anon = 64 * MIB, inactive_file = 64 * MIB, **cached)
    assert dm._available_system_memory_mib() == 192
    return _mapped_linear(tmp_path, monkeypatch, "denoiser", 64)


@pytest.mark.parametrize("reserve_mib, room", [(64, True), (65, False)])
def test_cached_weights_that_a_lora_merge_writes_are_not_free(
    unread_model, monkeypatch, reserve_mib, room
):
    """192 MiB look free; the backup takes 64 and the written pages 64."""
    from core.inference import diffusion_lora_quant_merge as merge

    monkeypatch.setattr(merge, "_HOST_RESERVE", reserve_mib * MIB)
    assert merge._host_room([types.SimpleNamespace(module = unread_model)]) is room


@pytest.mark.parametrize("reserve_mib, room", [(64, True), (65, False)])
def test_cached_weights_that_a_lora_fold_writes_are_not_free(
    unread_model, monkeypatch, reserve_mib, room
):
    import torch

    from core.inference import diffusion_lora_fuse as fuse
    from core.inference import diffusion_small_host

    monkeypatch.setattr(diffusion_small_host, "host_reserve_mib", lambda _total: reserve_mib)
    plan = [(unread_model, ["k"], unread_model.weight)]
    written = fuse._mapped_mib(torch.device("cpu"), plan)
    assert written == 64
    assert fuse._host_backup_fits(64 * MIB, written) is room
    # Weights on a card were copied there; folding them writes nothing to the file's pages.
    assert fuse._mapped_mib(torch.device("cuda"), plan) == 0


def test_other_systems_do_not_count_a_mapped_file_as_free(unread_model, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert dm._host_memory_after_writing_mib(64) == dm._available_system_memory_mib()


@pytest.mark.parametrize("size_mib, short", [(9_000, False), (24_000, True)])
def test_a_controlnet_is_refused_only_for_memory_that_is_not_there(
    cg, monkeypatch, size_mib, short
):
    from core.inference import diffusion

    _a_loaded_model(cg)
    monkeypatch.setattr(diffusion, "_release_failed_load_memory", lambda: None)
    assert (diffusion._controlnet_ram_short(size_mib) is not None) == short


def test_a_load_counts_mapped_model_files_as_free(cg, tmp_path, monkeypatch):
    from core.inference import diffusion_single_file_converters as sfc
    from core.inference import diffusion_small_host as small_host

    _a_loaded_model(cg)
    path = tmp_path / "flux1-dev-fp8.safetensors"
    path.write_bytes(b"0")

    def budget():
        return sfc.HostRamBudget(str(path), "widening its weights", fp8_widen_chosen = True)

    assert small_host.host_ram_mib() == (43_541, 8_396 + 16_000)
    assert small_host.host_ram_mib(12_000) == (43_541, 8_396 + 4_000)
    budget().check(14 * GIB)
    budget().charge(14 * GIB)
    with pytest.raises(sfc.HostRamShortfallError):
        budget().check(22 * GIB)
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")
    assert small_host.host_ram_mib() == (43_541, 8_396)
    with pytest.raises(sfc.HostRamShortfallError):
        budget().check(14 * GIB)


@pytest.mark.parametrize("credit", [True, False])
def test_the_plan_widens_an_fp8_file_that_the_load_would_accept(cg, tmp_path, monkeypatch, credit):
    from core.inference import diffusion as d
    from core.inference.diffusion_device import resolve_diffusion_device_target

    _a_loaded_model(cg)
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "1" if credit else "0")
    path = str(tmp_path / "flux1-dev-fp8.safetensors")
    backend = d.DiffusionBackend()
    for name, value in (
        ("_companion_cache_bytes", lambda *a, **k: 0),
        ("_text_encoder_cache_bytes", lambda *a, **k: 0),
        ("_supplied_component_mib", lambda *a, **k: None),
        (
            "_comfy_single_file_resident_mib",
            lambda *a, fp8_storage = False, **k: 7_000 if fp8_storage else 14_000,
        ),
    ):
        monkeypatch.setattr(d.DiffusionBackend, name, staticmethod(value))
    monkeypatch.setattr(d, "file_size_mib", lambda _path: 7_000)
    monkeypatch.setattr(d, "plan_diffusion_memory", lambda **_k: types.SimpleNamespace())
    monkeypatch.setattr(d, "plan_keeps_transformer_resident", lambda _plan: True)
    monkeypatch.setattr(d, "mps_plan_tight", lambda _plan: False)
    monkeypatch.setattr(d, "comfy_fp8_storage", lambda *a, **k: True)
    family = types.SimpleNamespace(name = "flux.1", single_file_is_pipeline = False)
    backend._plan_memory(
        resolve_diffusion_device_target(),
        path,
        "base/repo",
        family,
        None,
        False,
        kind = "single_file",
    )
    assert (backend._fp8_widen_picks[path], backend._fp8_storage_picks[path]) == (
        credit,
        not credit,
    )


@pytest.mark.parametrize("denoiser_mib, copied", [(96, True), (16_000, False)])
def test_an_encoder_is_not_copied_over_the_mapped_denoiser(
    cg, tmp_path, monkeypatch, denoiser_mib, copied
):
    from core.inference import diffusion as d
    from core.inference import diffusion_small_host as small_host

    _a_loaded_model(cg)
    seen = []
    monkeypatch.setattr(small_host, "streamed_encoder_mib", lambda _module: 12_000)
    monkeypatch.setattr(
        small_host,
        "materialize_streamed_encoder_",
        lambda module, _cancel: seen.append(module) or 1,
    )
    pipe = types.SimpleNamespace(
        transformer = _mapped_linear(tmp_path, monkeypatch, "denoiser", denoiser_mib),
        text_encoder = object(),
    )
    decision = types.SimpleNamespace(storage_dtypes = {"text_encoder": "bfloat16"})
    d.DiffusionBackend()._small_host_encoders_resident(pipe, decision, {"components": {}}, d.logger)
    assert bool(seen) == copied


def test_video_compile_workers_subtract_mapped_weights_once(cg, monkeypatch):
    from core.inference import diffusion_compile_config, video_load_host_ram as host_ram

    _a_loaded_model(cg)
    knob = {"compile_threads": 16}
    monkeypatch.delenv("TORCHINDUCTOR_COMPILE_THREADS", raising = False)
    monkeypatch.setattr(diffusion_compile_config, "get_knob", lambda _module, name: knob[name])
    monkeypatch.setattr(
        diffusion_compile_config,
        "set_knob",
        lambda _module, name, value: knob.update({name: value}),
    )
    monkeypatch.setattr(host_ram, "_inductor_default_threads", lambda: 16)
    monkeypatch.setattr(host_ram, "_pin_gate_reserve_mib", lambda _device = None: 6_531)
    monkeypatch.setattr(host_ram, "mapped_host_mib", lambda modules: 12_000 if modules else 0)
    monkeypatch.setattr(host_ram, "_capped_to", None)
    monkeypatch.setattr(host_ram, "_original_threads", None)
    pipe = types.SimpleNamespace(components = {"text_encoder": object()})
    assert host_ram._cap_compile_workers(pipe) == (24_396 - 12_000 - 6_531) // 400
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")
    assert host_ram._cap_compile_workers(pipe) == 1


@pytest.mark.parametrize("denoiser_mib, room_mib", [(0, 24_396), (12_000, 12_396)])
def test_an_h3_conditioner_is_not_copied_over_a_mapped_denoiser(
    cg, tmp_path, monkeypatch, denoiser_mib, room_mib
):
    from core.inference import diffusion_small_host as small_host
    from core.inference import video_minimax_h3_te as te

    _a_loaded_model(cg)
    seen = []
    monkeypatch.setattr(te, "_streamed_host_tensors", lambda *_a: [])
    monkeypatch.setattr(te, "_stays_mapped_on_windows", lambda *_a: False)
    monkeypatch.setattr(
        small_host,
        "encoder_resident_share_mib",
        lambda _need, *, host_available_mib, **_k: seen.append(host_available_mib) or (0, ""),
    )
    monkeypatch.setattr(te, "_host_mib", lambda _hosts: 20_000)
    encoder = types.SimpleNamespace(model = types.SimpleNamespace())
    denoiser = _mapped_linear(tmp_path, monkeypatch, "h3", denoiser_mib) if denoiser_mib else None
    te.keep_h3_te_resident(encoder, denoiser = denoiser)
    te.top_up_h3_te_resident(encoder, denoiser = denoiser)
    assert seen == [room_mib] * 2


def test_the_engine_denoiser_is_not_pushed_out_by_the_torch_decoder(cg):
    from core.inference import sd_cpp_torch_vae as torch_vae

    _a_loaded_model(cg)
    side = 2048  # 12.8 GB to decode, 1 GB kept: between the plain reading and the credited one
    assert torch_vae.fits_host_ram(side, side)
    assert not torch_vae.fits_host_ram(side, side, 12_000)
    assert torch_vae.fits_host_ram(512, 512, 40_000)
