# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm: a failed image load stamps its error before it releases its memory, releases the pinned host cache before
the device sync, and the next load waits for that release (RX 7900 XTX, 15 GB host, Krea-2-Turbo setup OOM)."""

import sys
import threading
import types

import pytest

from core.inference import diffusion as dmod
from core.inference import diffusion_memory as mem
from core.inference.diffusion import DiffusionBackend, _LoadingState
from utils.hardware import hardware as hw

_DETECTED = (
    "IS_ROCM",
    "DEVICE",
    "CHAT_ONLY",
    "CHAT_ONLY_REASON",
    "CHAT_ONLY_DETAIL",
    "CHAT_ONLY_MISMATCH_VENDORS",
    "_CPU_TRAINING_REASON",
    "_MLX_BLOCKERS_MEASURED",
)


@pytest.fixture(autouse = True)
def _restore_hardware_detection(monkeypatch):
    # A detection pass under the fake ROCm torch sets IS_ROCM for every later test in the run.
    for name in _DETECTED:
        if hasattr(hw, name):
            monkeypatch.setattr(hw, name, getattr(hw, name))


def _torch(hip):
    torch = types.ModuleType("torch")
    torch.__version__ = "2.11.0+rocm7.2" if hip else "2.11.0+cu130"
    torch.version = types.SimpleNamespace(
        hip = "7.2.26015" if hip else None, cuda = None if hip else "13.0"
    )
    torch.cuda = types.SimpleNamespace(is_available = lambda: True)
    return torch


def _failing_run_load(
    monkeypatch,
    *,
    hip,
    env = None,
):
    """``_run_load`` whose load raises; returns the ordered cleanup events and the backend."""
    monkeypatch.setitem(sys.modules, "torch", _torch(hip))
    if env is None:
        monkeypatch.delenv("UNSLOTH_DIFFUSION_ROCM_DEFERRED_FAILURE_CLEANUP", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DIFFUSION_ROCM_DEFERRED_FAILURE_CLEANUP", env)
    monkeypatch.setattr(dmod, "_resolve_base_repo", lambda *a, **k: "Tongyi-MAI/Z-Image-Turbo")
    monkeypatch.setattr(
        DiffusionBackend, "_te_prequant_plan_files", staticmethod(lambda *a, **k: {})
    )
    monkeypatch.setattr(DiffusionBackend, "_prefetch_files", lambda self, *a, **k: None)
    monkeypatch.setattr(
        DiffusionBackend, "_estimate_download_bytes", staticmethod(lambda *a, **k: (0, []))
    )
    backend = DiffusionBackend()
    events: list = []

    def _load(self, **kw):
        raise RuntimeError("group offload setup ran out of GPU memory; refusing the load")

    def _clear():
        events.append(("clear_gpu_cache", backend._loading.error is not None))

    def _pinned():
        events.append(("release_pinned", backend._loading.error is not None))

    monkeypatch.setattr(DiffusionBackend, "load_pipeline", _load)
    monkeypatch.setattr(dmod, "clear_gpu_cache", _clear)
    monkeypatch.setattr(mem, "release_pinned_host_memory", _pinned)
    monkeypatch.setattr(dmod, "release_pinned_host_memory", _pinned)
    monkeypatch.setattr(
        mem, "reclaim_host_memory", lambda logger = None: events.append(("reclaim", None))
    )
    backend._loading = _LoadingState(repo_id = "unsloth/Z-Image-Turbo-GGUF", base_repo = None)
    backend._load_token = 7
    backend._run_load(
        _load_token = 7,
        repo_id = "unsloth/Z-Image-Turbo-GGUF",
        gguf_filename = "z-image-turbo-Q8_0.gguf",
        model_kind = "gguf",
    )
    return events, backend


def test_rocm_failed_load_stamps_the_error_before_releasing_memory(monkeypatch):
    events, backend = _failing_run_load(monkeypatch, hip = True)
    assert "refusing the load" in backend._loading.error
    # every release step ran after the client could read the error
    assert events and all(stamped is not False for _name, stamped in events), events
    names = [name for name, _ in events]
    assert "release_pinned" in names


def test_rocm_failed_load_frees_pinned_host_memory_before_the_device_sync(monkeypatch):
    events, _backend = _failing_run_load(monkeypatch, hip = True)
    names = [name for name, _ in events]
    assert "release_pinned" in names and "clear_gpu_cache" in names, names
    assert names.index("release_pinned") < names.index("clear_gpu_cache")
    assert names.index("reclaim") < names.index("clear_gpu_cache")


def test_next_load_waits_for_the_failed_loads_release(monkeypatch):
    from core.inference import diffusion_failed_load_cleanup as flc

    flc.begin()
    released = threading.Event()
    waited: list = []

    def _waiter():
        waited.append(flc.wait_idle(timeout = 10))
        waited.append(released.is_set())

    th = threading.Thread(target = _waiter)
    th.start()
    th.join(0.3)
    assert th.is_alive(), "the next load planned before the failed load released its memory"

    def _clear():
        released.set()

    monkeypatch.setattr(mem, "release_pinned_host_memory", lambda: None)
    monkeypatch.setattr(mem, "reclaim_host_memory", lambda logger = None: None)
    flc.release(_clear)
    th.join(5)
    assert waited == [True, True]


def test_a_raising_release_still_lets_the_next_load_run(monkeypatch):
    from core.inference import diffusion_failed_load_cleanup as flc

    def _boom():
        raise RuntimeError("sticky fault")

    monkeypatch.setattr(mem, "release_pinned_host_memory", _boom)
    flc.begin()
    flc.release(lambda: None)
    assert flc.wait_idle(timeout = 0)


@pytest.mark.parametrize("hip, env", [(False, None), (True, "0")])
def test_cuda_and_the_kill_switch_keep_the_inline_cleanup(monkeypatch, hip, env):
    events, backend = _failing_run_load(monkeypatch, hip = hip, env = env)
    assert "refusing the load" in backend._loading.error
    # one device cleanup, then torch's cached page-locked blocks, before the error is stamped
    assert events == [("clear_gpu_cache", False), ("release_pinned", False)]


def test_a_load_that_fails_after_its_pins_started_returns_the_locked_ram(
    fake_runtime, tmp_path, monkeypatch
):
    """Windows pins in blocks of torch's allocator, which keeps them cached until they are released."""
    import gc
    import weakref

    (tmp_path / "model.gguf").write_bytes(b"x")
    copies: list = []
    alive_at_release: list = []

    class _Block:
        pass

    class _Pinner:
        idle = False

        def __init__(self):
            self.block, self.stopped = _Block(), False
            self.cycle = self  # as the offload hooks: only a collection frees it
            copies.append(weakref.ref(self.block))

        def start(self):
            pass

        def stop(self, timeout = None):
            self.stopped = True

    def _apply(pipe, *_a, **_k):
        setattr(pipe, mem._PENDING_PINS_ATTR, [_Pinner()])
        raise RuntimeError("placement boom")

    monkeypatch.setattr(dmod, "apply_memory_plan", _apply)
    monkeypatch.setattr(dmod, "clear_gpu_cache", gc.collect)
    monkeypatch.setattr(
        dmod,
        "release_pinned_host_memory",
        lambda: alive_at_release.append([ref() is not None for ref in copies]),
    )
    gc.disable()
    try:
        with pytest.raises(RuntimeError, match = "placement boom"):
            DiffusionBackend().load_pipeline(
                str(tmp_path),
                gguf_filename = "model.gguf",
                family_override = "z-image",
                base_repo = "base/repo",
            )
    finally:
        gc.enable()
    assert alive_at_release == [[False]]


def test_inner_cleanup_is_left_to_the_requesting_caller_on_rocm(
    fake_runtime, tmp_path, monkeypatch
):
    from core.inference import diffusion_failed_load_cleanup as flc

    (tmp_path / "model.gguf").write_bytes(b"x")
    cleared: list = []
    monkeypatch.setattr(dmod, "clear_gpu_cache", lambda: cleared.append(1))

    def _boom(*_a, **_k):
        raise RuntimeError("placement boom")

    monkeypatch.setattr(dmod, "apply_memory_plan", _boom)
    monkeypatch.setattr(flc, "wanted", lambda: True)

    def _load():
        with pytest.raises(RuntimeError, match = "placement boom"):
            DiffusionBackend().load_pipeline(
                str(tmp_path),
                gguf_filename = "model.gguf",
                family_override = "z-image",
                base_repo = "base/repo",
            )

    _load()
    assert cleared == [1]  # no requesting caller: inline, as before
    token = flc.request()
    try:
        _load()
    finally:
        flc.reset(token)
    assert cleared == [1]  # _run_load releases it after stamping the error


from .test_diffusion_backend import fake_runtime  # noqa: E402,F401 - fixture


def _real_rocm_torch():
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    if not (getattr(torch.version, "hip", None) and torch.cuda.is_available()):
        return None
    if not hasattr(torch.cuda, "host_memory_stats"):
        return None
    return torch


def test_real_rocm_release_frees_the_pinned_host_cache():
    torch = _real_rocm_torch()
    if torch is None:
        pytest.skip("needs a ROCm GPU and torch.cuda.host_memory_stats")
    from core.inference import diffusion_failed_load_cleanup as flc

    token = flc.request()
    try:
        assert flc.deferred()
    finally:
        flc.reset(token)
    assert not flc.deferred()

    pinned = [torch.empty(64 << 20, dtype = torch.uint8, pin_memory = True) for _ in range(4)]
    del pinned
    held = torch.cuda.host_memory_stats().get("allocated_bytes.current")
    if held is None:
        pytest.skip("this torch reports no pinned allocator bytes")
    assert held >= 256 << 20
    flc.begin()
    flc.release(lambda: torch.cuda.empty_cache())
    assert flc.wait_idle(timeout = 0)
    assert torch.cuda.host_memory_stats()["allocated_bytes.current"] < held
