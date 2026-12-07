# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``resident_mib``: the best-effort per-model size the Loaded models card shows.

Decoration only, so every path that cannot measure answers None instead of raising.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import routes.inference as inference_route
from core.inference import gpu_arbiter as arb
from core.inference import gpu_residency as gr
from core.inference.llama_cpp import LlamaCppBackend
from models.inference import (
    DiffusionStatusResponse,
    InferenceStatusResponse,
    VideoStatusResponse,
)


class _Alive:
    pid = 4242

    def poll(self):
        return None


def _backend(process = None):
    backend = LlamaCppBackend(manages_processes = False)
    backend._process = process
    return backend


def test_no_process_has_no_size():
    assert _backend().resident_memory_mib() is None


def test_gpu_buffers_win_over_rss():
    backend = _backend(_Alive())
    with patch.object(backend, "gpu_footprint_gb", return_value = {0: 4.0, 1: 1.5}):
        assert backend.resident_memory_mib() == 5632


def test_cpu_load_reports_child_rss():
    pytest.importorskip("psutil")
    backend = _backend(_Alive())
    fake = SimpleNamespace(memory_info = lambda: SimpleNamespace(rss = 3 * 1024 * 1024 * 1024))
    with (
        patch.object(backend, "gpu_footprint_gb", return_value = None),
        patch("psutil.Process", return_value = fake) as process,
    ):
        assert backend.resident_memory_mib() == 3072
    process.assert_called_once_with(4242)


class _CountingLines(list):
    copies = 0

    def __iter__(self):
        type(self).copies += 1
        return super().__iter__()


def test_buffer_scan_runs_once_per_healthy_process():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (1, 3)
    backend._healthy = True
    _CountingLines.copies = 0
    backend._stdout_lines = _CountingLines(
        ["noise"] * 20000
        + [
            "load_tensors: CUDA0 model buffer size = 2048.0 MiB",
            "load_tensors: CUDA1 model buffer size = 1024.0 MiB",
        ]
    )
    for _ in range(5):
        assert backend.reclaimable_gpu_memory_gb() == {1: 2.0, 3: 1.0}
    assert _CountingLines.copies == 1
    # A new process (reload) is scanned afresh.
    backend._process = _Alive()
    backend._stdout_lines = _CountingLines(["load_tensors: CUDA0 model buffer size = 512.0 MiB"])
    assert backend.reclaimable_gpu_memory_gb() == {1: 0.5}


def test_buffer_scan_is_not_memoised_while_loading():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (0,)
    backend._healthy = False
    backend._stdout_lines = ["load_tensors: CUDA0 model buffer size = 1024.0 MiB"]
    assert backend.reclaimable_gpu_memory_gb() == {0: 1.0}
    backend._stdout_lines.append("load_tensors: CUDA0 model buffer size = 1024.0 MiB")
    assert backend.reclaimable_gpu_memory_gb() == {0: 2.0}


_SPLIT_LOAD = [
    "load_tensors:        CUDA0 model buffer size =  3900.00 MiB",
    "load_tensors:        CUDA1 model buffer size =  3790.00 MiB",
    "load_tensors:   CPU_Mapped model buffer size =   400.00 MiB",
    "llama_context:  CUDA_Host  output buffer size =     0.58 MiB",
    "llama_kv_cache:      CUDA0 KV buffer size =  6400.00 MiB",
    "llama_kv_cache:      CUDA1 KV buffer size =  5600.00 MiB",
    "sched_reserve: reserving ...",
    "sched_reserve:      CUDA0 compute buffer size =   900.00 MiB",
    "sched_reserve:      CUDA1 compute buffer size =   850.00 MiB",
    "sched_reserve:  CUDA_Host compute buffer size =    72.00 MiB",
    "sched_reserve: reserving ...",
    "sched_reserve:      CUDA0 compute buffer size =   900.00 MiB",
    "sched_reserve:      CUDA1 compute buffer size =   850.00 MiB",
    "sched_reserve: reserving ...",
    "sched_reserve:      CUDA0 compute buffer size =   900.00 MiB",
    "sched_reserve:      CUDA1 compute buffer size =   850.00 MiB",
]


def _split_backend():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (0, 1)
    backend._healthy = True
    backend._stdout_lines = list(_SPLIT_LOAD)
    return backend


def test_footprint_counts_kv_cache_and_compute_on_every_gpu():
    backend = _split_backend()
    assert backend.gpu_footprint_gb() == {
        0: (3900 + 6400 + 900) / 1024,
        1: (3790 + 5600 + 850) / 1024,
    }
    assert backend.resident_memory_mib() == 3900 + 3790 + 6400 + 5600 + 900 + 850


def test_reclaimable_stays_weights_only():
    backend = _split_backend()
    assert backend.reclaimable_gpu_memory_gb() == {0: 3900 / 1024, 1: 3790 / 1024}
    assert backend.gpu_footprint_gb()[0] == (3900 + 6400 + 900) / 1024
    assert backend.reclaimable_gpu_memory_gb() == {0: 3900 / 1024, 1: 3790 / 1024}


def test_footprint_counts_recurrent_lora_and_device_output_buffers():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (2,)
    backend._stdout_lines = [
        "load_tensors:        CUDA0 model buffer size =  1000.00 MiB",
        "llama_memory_recurrent:      CUDA0 RS buffer size =    20.00 MiB",
        "llama_adapter_lora_init_impl:      CUDA0 LoRA buffer size =    12.00 MiB",
        "llama_context:      CUDA0  output buffer size =     4.00 MiB",
    ]
    assert backend.gpu_footprint_gb() == {2: 1036 / 1024}


# Real llama-server --verbosity 4 output (Gemma 4 E2B + mmproj + MTP drafter, 32k ctx, L4).
_GEMMA4_MMPROJ_MTP = [
    "0.01.663.748 I load_tensors:   CPU_Mapped model buffer size =  1540.00 MiB",
    "0.01.663.748 I load_tensors:        CUDA0 model buffer size =  1407.73 MiB",
    "0.01.830.463 I llama_context: constructing llama_context",
    "0.01.831.831 I llama_context:  CUDA_Host  output buffer size =     1.00 MiB",
    "0.01.832.668 I llama_kv_cache:      CUDA0 KV buffer size =   192.00 MiB",
    "0.01.832.668 I llama_kv_cache:      CUDA0 KV buffer size =    12.00 MiB",
    "0.01.861.577 I sched_reserve:      CUDA0 compute buffer size =   109.78 MiB",
    "0.01.861.602 I sched_reserve:  CUDA_Host compute buffer size =    62.79 MiB",
    "0.02.100.000 I load_tensors:        CUDA0 model buffer size =    78.25 MiB",
    "0.02.105.000 I llama_context: constructing llama_context",
    "0.02.110.000 I sched_reserve:      CUDA0 compute buffer size =    51.00 MiB",
    "0.02.900.000 I load_hparams: model size:         939.89 MiB",
    "0.03.000.000 I mtmd_context:      CUDA0 compute buffer size =   143.65 MiB",
    "0.03.000.001 I mtmd_context:        CPU compute buffer size =     6.77 MiB",
    "0.03.100.000 I sched_reserve:      CUDA0 compute buffer size =    51.00 MiB",
    "0.03.100.001 I sched_reserve:      CUDA0 compute buffer size =   109.78 MiB",
]


def test_resident_counts_kv_and_each_contexts_compute_peak():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (0,)
    backend._healthy = True
    backend._stdout_lines = list(_GEMMA4_MMPROJ_MTP)
    assert backend.resident_memory_mib() == round(1407.73 + 192 + 12 + 78.25 + 109.78 + 51 + 143.65)
    assert backend.reclaimable_gpu_memory_gb() == pytest.approx({0: (1407.73 + 78.25) / 1024})


def test_drafter_with_the_targets_compute_size_still_counts():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (0,)
    backend._stdout_lines = [
        "load_tensors:        CUDA0 model buffer size =  1000.00 MiB",
        "llama_context: constructing llama_context",
        "sched_reserve:      CUDA0 compute buffer size =    64.00 MiB",
        "load_tensors:        CUDA0 model buffer size =   100.00 MiB",
        "llama_context: constructing llama_context",
        "sched_reserve:      CUDA0 compute buffer size =    64.00 MiB",
        "sched_reserve:      CUDA0 compute buffer size =    64.00 MiB",
        "sched_reserve:      CUDA0 compute buffer size =    64.00 MiB",
    ]
    assert backend.gpu_footprint_gb() == {0: (1000 + 100 + 64 + 64) / 1024}


def test_target_reprint_after_a_cpu_drafter_is_not_counted_twice():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (0,)
    backend._stdout_lines = [
        "load_tensors:        CUDA0 model buffer size =  1000.00 MiB",
        "llama_context: constructing llama_context",
        "sched_reserve: reserving ...",
        "sched_reserve:      CUDA0 compute buffer size =    64.00 MiB",
        "load_tensors:          CPU model buffer size =   100.00 MiB",
        "llama_context: constructing llama_context",
        "sched_reserve: reserving ...",
        "sched_reserve:        CPU compute buffer size =    32.00 MiB",
        "sched_reserve: reserving ...",
        "sched_reserve:      CUDA0 compute buffer size =    64.00 MiB",
    ]
    assert backend.gpu_footprint_gb() == {0: 1064 / 1024}


def test_footprint_without_gpu_model_buffers_is_none():
    backend = _backend(_Alive())
    backend._child_gpu_physical_ids = (0,)
    backend._stdout_lines = ["load_tensors:   CPU_Mapped model buffer size =  1000.00 MiB"]
    assert backend.gpu_footprint_gb() is None
    assert backend.reclaimable_gpu_memory_gb() is None


# A pinned Vulkan llama-server keeps the global ordinal (--device Vulkan1 logs Vulkan1).
_VULKAN_LOAD = [
    "load_tensors:   CPU_Mapped model buffer size =  1540.00 MiB",
    "load_tensors:      Vulkan1 model buffer size =  1407.73 MiB",
    "llama_context: Vulkan_Host  output buffer size =     4.00 MiB",
    "llama_kv_cache:    Vulkan1 KV buffer size =    24.00 MiB",
    "llama_kv_cache:    Vulkan1 KV buffer size =    30.00 MiB",
    "sched_reserve: reserving ...",
    "sched_reserve:    Vulkan1 compute buffer size =    91.18 MiB",
    "sched_reserve: Vulkan_Host compute buffer size =    36.18 MiB",
]


def _types(discrete = (), integrated = ()):
    from core.inference.llama_cpp import _VulkanCardTypes
    return _VulkanCardTypes(frozenset(discrete), frozenset(integrated))


def test_vulkan_buffers_size_the_model_on_its_card():
    backend = _backend(_Alive())
    backend._vulkan_child_card_types = _types(discrete = {0, 1})
    backend._stdout_lines = list(_VULKAN_LOAD)
    assert backend.vulkan_gpu_footprint_gb() == {1: (1407.73 + 24 + 30 + 91.18) / 1024}
    assert backend.resident_memory_mib() == 1553
    # The planner's CUDA readings are untouched: Vulkan has no physical-id map there.
    assert backend.gpu_footprint_gb() is None
    assert backend.reclaimable_gpu_memory_gb() is None


def test_vulkan_buffers_count_only_on_cards_known_to_be_discrete():
    backend = _backend(_Alive())
    backend._stdout_lines = list(_VULKAN_LOAD)
    # Not a Vulkan launch (or a CUDA + Vulkan build, which the CUDA scan owns).
    assert backend.vulkan_gpu_footprint_gb() is None
    # An iGPU's buffers are host RAM: typed, but not VRAM.
    backend._vulkan_child_card_types = _types(discrete = {0}, integrated = {1})
    assert backend.vulkan_gpu_footprint_gb() is None
    # A device the probe could not type (a failed or older probe): no sizes at all.
    backend._vulkan_footprint_cache = None
    backend._vulkan_child_card_types = _types()
    assert backend.vulkan_gpu_footprint_gb() is None


def test_one_untyped_card_makes_the_whole_measurement_unknown(monkeypatch):
    # 1 GiB on a typed discrete card, 8 GiB on one whose type lookup failed: 1 GiB is not the answer.
    backend = _backend(_Alive())
    backend._vulkan_child_card_types = _types(discrete = {0})
    backend._stdout_lines = [
        "load_tensors:      Vulkan0 model buffer size =  1024.00 MiB",
        "load_tensors:      Vulkan1 model buffer size =  8192.00 MiB",
    ]
    assert backend.vulkan_gpu_footprint_gb() is None
    monkeypatch.setattr(LlamaCppBackend, "_backend_lacks_gpu_lib", staticmethod(lambda: False))
    fake = SimpleNamespace(memory_info = lambda: SimpleNamespace(rss = 2441 * 1024 * 1024))
    loaded = SimpleNamespace(
        is_loaded = True,
        resident_memory_mib = backend.resident_memory_mib,
        reclaimable_gpu_memory_gb = backend.reclaimable_gpu_memory_gb,
        vulkan_gpu_footprint_gb = backend.vulkan_gpu_footprint_gb,
    )
    with patch("psutil.Process", return_value = fake):
        status = _run_status(monkeypatch, loaded)
    # Unknown pool, so every display path (Vulkan-only too) leaves the VRAM bar unsplit.
    assert (status.resident_mib, status.resident_on_gpu, status.resident_vulkan_mib) == (
        2441,
        None,
        None,
    )
    # Typed, the same log is complete: the iGPU's buffers are host RAM, not missing VRAM.
    backend._vulkan_footprint_cache = None
    backend._vulkan_child_card_types = _types(discrete = {0}, integrated = {1})
    status = _run_status(monkeypatch, loaded)
    assert (status.resident_mib, status.resident_on_gpu, status.resident_vulkan_mib) == (
        1024,
        True,
        {0: 1024},
    )


_TYPED_ROWS = [
    {"index": 0, "is_igpu": False, "type_known": True},
    {"index": 1, "is_igpu": True, "type_known": True},
    # is_igpu reads False when the type lookup failed: unknown, not discrete.
    {"index": 2, "is_igpu": False, "type_known": False},
]


def test_card_types_need_a_read_device_type():
    from core.inference import llama_cpp
    with llama_cpp._load_probe_memo_scope():
        llama_cpp._load_probe_memo_put("vulkan", "/bin/llama-server", _TYPED_ROWS)
        assert LlamaCppBackend._vulkan_card_types("/bin/llama-server") == _types({0}, {1})
        # No probe of this binary in this load: nothing is typed.
        assert LlamaCppBackend._vulkan_card_types("/other/llama-server") == _types()
    # Nor outside a load: an earlier load's enumeration may no longer hold.
    assert LlamaCppBackend._vulkan_card_types("/bin/llama-server") == _types()


def test_a_failed_probe_in_this_load_classifies_nothing(monkeypatch, tmp_path):
    from core.inference import llama_cpp
    binary = str(tmp_path / "llama-server")
    with llama_cpp._load_probe_memo_scope():
        llama_cpp._load_probe_memo_put("vulkan", binary, _TYPED_ROWS)
        assert LlamaCppBackend._vulkan_card_types(binary) == _types({0}, {1})
        # The same binary probed again and failing (here: its Vulkan lib is gone) returns no rows.
        monkeypatch.setattr(llama_cpp, "_lib_dir_has_ggml_backend", lambda *_a: False)
        assert LlamaCppBackend._run_vulkan_probe(binary) == []
        assert LlamaCppBackend._vulkan_card_types(binary) == _types()


def test_every_spawn_records_the_vulkan_cards(monkeypatch, tmp_path):
    from core.inference import llama_cpp

    backend = _backend()
    monkeypatch.setattr(llama_cpp, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(backend, "_kill_process", lambda **_kw: None)
    # Stops right before Popen, after the launch records are written.
    monkeypatch.setattr(backend, "_spawn_is_stale", lambda: True)
    assert not backend._start_llama_process(
        ["llama-server"], {}, child_gpu_physical_ids = None, vulkan_card_types = _types({0})
    )
    assert backend._vulkan_child_card_types == _types({0})
    # The text-only retry, which spawns through this helper, hands over the load's cards.
    src = Path(llama_cpp.__file__).read_text()
    retry = src[src.index("if not self._start_llama_process(") :][:400]
    assert "vulkan_card_types = _vulkan_card_types" in retry


def test_vulkan_scan_runs_once_per_healthy_process():
    backend = _backend(_Alive())
    backend._vulkan_child_card_types = _types({1})
    backend._healthy = True
    _CountingLines.copies = 0
    backend._stdout_lines = _CountingLines(_VULKAN_LOAD)
    for _ in range(5):
        assert backend.vulkan_gpu_footprint_gb()
    assert _CountingLines.copies == 1


def test_unreadable_child_is_none_not_an_error():
    psutil = pytest.importorskip("psutil")
    backend = _backend(_Alive())
    with (
        patch.object(backend, "gpu_footprint_gb", return_value = None),
        patch("psutil.Process", side_effect = psutil.NoSuchProcess(4242)),
    ):
        assert backend.resident_memory_mib() is None


@pytest.fixture
def media_needs():
    saved = arb._owner, arb._residents, arb._media_needs
    arb._owner, arb._residents, arb._media_needs = None, {}, {}
    with patch.object(gr, "_loaded_or_loading", return_value = True):
        yield arb
    arb._owner, arb._residents, arb._media_needs = saved


def test_media_owner_sums_its_own_gpus_only(media_needs):
    media_needs._residents = {arb.DIFFUSION: frozenset({0, 1}), arb.VIDEO: frozenset({0})}
    media_needs._owner = arb.DIFFUSION
    media_needs._media_needs = {arb.DIFFUSION: {0: 7000, 1: 500}, arb.VIDEO: {0: 9000}}
    assert gr.media_owner_held_mib(arb.DIFFUSION) == 7500
    assert gr.media_owner_held_mib(arb.VIDEO) == 9000


class _Need(dict):
    headroom_mib = 3000


def test_an_idle_media_owner_holds_its_weights_not_its_generation_headroom(
    media_needs, monkeypatch
):
    media_needs._residents = {arb.DIFFUSION: frozenset({0})}
    media_needs._owner = arb.DIFFUSION
    media_needs._media_needs = {arb.DIFFUSION: _Need({0: 7000})}
    monkeypatch.setattr(gr, "_media_busy", lambda owner: (False, False))
    assert gr.media_owner_held_mib(arb.DIFFUSION) == 4000
    monkeypatch.setattr(gr, "_media_busy", lambda owner: (False, True))
    assert gr.media_owner_held_mib(arb.DIFFUSION) == 7000
    monkeypatch.setattr(gr, "_media_busy", lambda owner: (True, False))
    assert gr.media_owner_held_mib(arb.DIFFUSION) is None


def test_unpriced_media_owner_is_none(media_needs):
    assert gr.media_owner_held_mib(arb.VIDEO) is None
    media_needs._media_needs = {arb.VIDEO: {0: "lots"}}
    media_needs._residents = {arb.VIDEO: frozenset({0})}
    assert gr.media_owner_held_mib(arb.VIDEO) is None


def test_status_models_default_to_unknown():
    assert InferenceStatusResponse().resident_mib is None
    assert DiffusionStatusResponse().resident_mib is None
    assert VideoStatusResponse().resident_mib is None


def _run_status(
    monkeypatch,
    backend,
    *,
    is_gguf = True,
):
    async def _slot_status(_subject):
        return InferenceStatusResponse(active_model = "org/A-GGUF", is_gguf = is_gguf)

    monkeypatch.setattr(inference_route, "_slot_status", _slot_status)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    return asyncio.run(inference_route.get_status("tester"))


def test_gguf_status_carries_the_llama_size(monkeypatch):
    backend = SimpleNamespace(is_loaded = True, resident_memory_mib = lambda: 2048)
    assert _run_status(monkeypatch, backend).resident_mib == 2048


def test_a_failing_probe_leaves_the_size_unknown(monkeypatch):
    def _boom():
        raise RuntimeError("gone")

    backend = SimpleNamespace(is_loaded = True, resident_memory_mib = _boom)
    assert _run_status(monkeypatch, backend).resident_mib is None


def test_a_non_gguf_status_is_not_sized_from_llama(monkeypatch):
    backend = SimpleNamespace(is_loaded = True, resident_memory_mib = lambda: 2048)
    assert _run_status(monkeypatch, backend, is_gguf = False).resident_mib is None


def test_status_says_whether_the_size_is_gpu_buffers_or_unknown(monkeypatch):
    # RSS (a CPU run) or unparsed buffers (Vulkan) are not known to sit on the reported GPUs.
    on_gpu = SimpleNamespace(
        is_loaded = True,
        resident_memory_mib = lambda: 4096,
        reclaimable_gpu_memory_gb = lambda: {0: 4.0},
    )
    status = _run_status(monkeypatch, on_gpu)
    assert (status.resident_mib, status.resident_on_gpu) == (4096, True)
    on_cpu = SimpleNamespace(
        is_loaded = True,
        resident_memory_mib = lambda: 3072,
        reclaimable_gpu_memory_gb = lambda: None,
    )
    monkeypatch.setattr(LlamaCppBackend, "_backend_lacks_gpu_lib", staticmethod(lambda: True))
    status = _run_status(monkeypatch, on_cpu)
    assert (status.resident_mib, status.resident_on_gpu) == (3072, False)
    # A GPU build with no parsed buffers says nothing about which pool holds the model.
    monkeypatch.setattr(LlamaCppBackend, "_backend_lacks_gpu_lib", staticmethod(lambda: False))
    status = _run_status(monkeypatch, on_cpu)
    assert (status.resident_mib, status.resident_on_gpu) == (3072, None)
    # A Vulkan build's device buffers do: they sit on a discrete card.
    on_vulkan = SimpleNamespace(
        is_loaded = True,
        resident_memory_mib = lambda: 1553,
        reclaimable_gpu_memory_gb = lambda: None,
        vulkan_gpu_footprint_gb = lambda: {1: 1.52},
    )
    status = _run_status(monkeypatch, on_vulkan)
    assert (status.resident_mib, status.resident_on_gpu) == (1553, True)
    # Per Vulkan ordinal, so the monitor bills only the displayed cards among them.
    assert status.resident_vulkan_mib == {1: 1556}
    assert _run_status(monkeypatch, on_gpu).resident_vulkan_mib is None


def test_an_unknown_size_says_nothing_about_its_pool(monkeypatch):
    backend = SimpleNamespace(
        is_loaded = True,
        resident_memory_mib = lambda: None,
        reclaimable_gpu_memory_gb = lambda: None,
    )
    status = _run_status(monkeypatch, backend)
    assert (status.resident_mib, status.resident_on_gpu) == (None, None)


def _npu_status(
    monkeypatch,
    *,
    size_gb,
    rss_by_pid,
    children = (11, 12),
):
    """A resident NPU model: lemond (pid 10) runs FastFlowLM under it, all in system RAM."""
    psutil = pytest.importorskip("psutil")
    from core.inference import npu_backend as nb

    model = nb.NpuModel(
        id = "qwen3.5-9b-FLM",
        checkpoint = "qwen3.5:9b",
        size_gb = size_gb,
        downloaded = True,
        labels = ("chat",),
        max_context_length = 32768,
    )
    npu = SimpleNamespace(
        resident = lambda: SimpleNamespace(model = model),
        _server = SimpleNamespace(pid = 10),
    )

    def _process(pid):
        if pid not in rss_by_pid:
            raise psutil.NoSuchProcess(pid)
        return SimpleNamespace(
            pid = pid,
            memory_info = lambda: SimpleNamespace(rss = rss_by_pid[pid]),
            children = lambda recursive = False: [_process(c) for c in children],
        )

    async def _slot_status(_subject):
        return InferenceStatusResponse(
            active_model = model.id, model_identifier = model.model_path, is_npu = True
        )

    monkeypatch.setattr(inference_route, "_slot_status", _slot_status)
    monkeypatch.setattr(nb, "peek_npu_backend", lambda: npu)
    monkeypatch.setattr("utils.process_tree.linux_descendant_pids", lambda pid: None)
    monkeypatch.setattr(psutil, "Process", _process)
    return asyncio.run(inference_route.get_status("tester"))


def test_npu_status_sizes_the_model_from_lemonds_process_tree(monkeypatch):
    gib = 1024**3
    status = _npu_status(
        monkeypatch, size_gb = 5.4, rss_by_pid = {10: gib // 4, 11: 6 * gib, 12: gib // 4}
    )
    assert (status.resident_mib, status.resident_on_gpu) == (6656, False)


def test_npu_status_floors_at_the_catalog_size_when_rss_misses_the_buffers(monkeypatch):
    status = _npu_status(monkeypatch, size_gb = 5.4, rss_by_pid = {10: 50 * 1024**2})
    assert (status.resident_mib, status.resident_on_gpu) == (5149, False)


def test_npu_status_without_a_resident_model_is_unsized(monkeypatch):
    from core.inference import npu_backend as nb

    async def _slot_status(_subject):
        return InferenceStatusResponse(active_model = "qwen3.5-9b-FLM", is_npu = True)

    monkeypatch.setattr(inference_route, "_slot_status", _slot_status)
    monkeypatch.setattr(nb, "peek_npu_backend", lambda: None)
    status = asyncio.run(inference_route.get_status("tester"))
    assert (status.resident_mib, status.resident_on_gpu) == (None, None)
