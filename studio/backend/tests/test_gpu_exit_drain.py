# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: drain the GPU before os._exit, else the HIP runtime's DLL detach spins forever."""

from __future__ import annotations

import atexit
import runpy
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

import pytest  # noqa: E402

from utils import gpu_exit_drain  # noqa: E402


class _FakeCuda:
    def __init__(
        self,
        initialized = True,
        devices = 2,
        block: threading.Event | None = None,
        raises = False,
    ):
        self.initialized = initialized
        self.devices = devices
        self.block = block
        self.raises = raises
        self.synced: list[int] = []

    def is_initialized(self):
        return self.initialized

    def device_count(self):
        return self.devices

    def synchronize(self, index):
        if self.block is not None:
            self.block.wait(5)
        if self.raises:
            raise RuntimeError("HIP error: an illegal memory access was encountered")
        self.synced.append(index)


def _install(
    monkeypatch,
    *,
    hip = "7.14.60850",
    platform = "win32",
    **cuda_kwargs,
):
    cuda = _FakeCuda(**cuda_kwargs)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version = SimpleNamespace(hip = hip), cuda = cuda)
    )
    monkeypatch.setattr(gpu_exit_drain.sys, "platform", platform)
    terminated: list[int] = []
    monkeypatch.setattr(gpu_exit_drain, "_terminate_current_process", terminated.append)
    return cuda, terminated


def test_windows_rocm_synchronizes_every_device_before_exit(monkeypatch):
    cuda, terminated = _install(monkeypatch)

    assert gpu_exit_drain.drain_gpu_before_exit(0) is True
    assert cuda.synced == [0, 1]
    assert terminated == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"platform": "linux"},
        {"hip": None},
        {"initialized": False},
    ],
    ids = ["linux", "cuda_torch", "hip_never_used"],
)
def test_no_drain_off_windows_rocm_or_before_any_hip_use(monkeypatch, kwargs):
    cuda, terminated = _install(monkeypatch, **kwargs)

    assert gpu_exit_drain.drain_gpu_before_exit(0) is True
    assert cuda.synced == []
    assert terminated == []


def test_torch_never_imported_is_left_alone(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising = False)
    monkeypatch.setattr(gpu_exit_drain.sys, "platform", "win32")
    terminated: list[int] = []
    monkeypatch.setattr(gpu_exit_drain, "_terminate_current_process", terminated.append)

    assert gpu_exit_drain.drain_gpu_before_exit(0) is True
    assert "torch" not in sys.modules
    assert terminated == []


def test_a_device_that_does_not_drain_terminates_with_the_exit_status(monkeypatch):
    release = threading.Event()
    _, terminated = _install(monkeypatch, block = release)
    try:
        gpu_exit_drain.drain_gpu_before_exit(120, timeout = 0.2)
    finally:
        release.set()
    assert terminated == [120]


def test_a_failed_synchronize_terminates_instead_of_os_exit(monkeypatch):
    _, terminated = _install(monkeypatch, raises = True)

    gpu_exit_drain.drain_gpu_before_exit(0)
    assert terminated == [0]


def test_server_and_worker_exits_drain_before_os_exit(monkeypatch):
    import run
    from core.inference import worker

    order: list[str] = []
    monkeypatch.setattr(
        gpu_exit_drain,
        "drain_gpu_before_exit",
        lambda status = 0, **_: order.append(f"drain {status}"),
    )
    monkeypatch.setattr(run.os, "_exit", lambda code: order.append(f"exit {code}"))
    monkeypatch.setattr(threading, "_shutdown", lambda: None)
    monkeypatch.setattr(atexit, "_run_exitfuncs", lambda: None)
    run._exit_without_finalizing()
    assert order == ["drain 0", "exit 0"]

    order.clear()
    monkeypatch.setattr(worker.os, "_exit", lambda code: order.append(f"exit {code}"))
    worker._exit_after_shutdown(SimpleNamespace(close = lambda: None, join_thread = lambda: None))
    assert order == ["drain 0", "exit 0"]


def test_conv3d_prebuild_child_fault_exit_terminates_with_the_fault_status(monkeypatch):
    from core.inference import diffusion_rocm_triton_conv3d as conv3d

    _, terminated = _install(monkeypatch, raises = True)
    monkeypatch.setattr(conv3d.os, "_exit", lambda code: None)

    conv3d._child_abort(conv3d.FAULT_EXIT)
    assert terminated == [conv3d.FAULT_EXIT]


def _record_child_end(monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(threading, "_shutdown", lambda: order.append("threads"))
    monkeypatch.setattr(atexit, "_run_exitfuncs", lambda: order.append("exit handlers"))
    monkeypatch.setattr(gpu_exit_drain.os, "_exit", lambda code: order.append(f"exit {code}"))
    return order


def test_a_child_runs_the_exit_handlers_then_drains_then_ends(monkeypatch):
    cuda, terminated = _install(monkeypatch)
    order = _record_child_end(monkeypatch)
    monkeypatch.setattr(cuda, "synchronize", lambda index: order.append(f"sync {index}"))

    gpu_exit_drain.end_child_on_windows_rocm()
    assert order == ["threads", "exit handlers", "sync 0", "sync 1", "exit 0"]
    assert terminated == []


@pytest.mark.parametrize(
    "kwargs", [{"platform": "linux"}, {"hip": None}, {"initialized": False}], ids = str
)
def test_a_child_ends_as_before_off_windows_rocm(monkeypatch, kwargs):
    _install(monkeypatch, **kwargs)
    order = _record_child_end(monkeypatch)

    gpu_exit_drain.end_child_on_windows_rocm()
    assert order == []


@pytest.mark.parametrize("account", [None, object()], ids = ["owner", "account"])
def test_the_image_training_child_ends_through_the_drain(monkeypatch, account):
    from core.training import account_jobs
    from core.training import diffusion_training_service as service
    from utils import native_path_leases

    order: list[str] = []
    monkeypatch.setattr(
        native_path_leases,
        "run_without_native_path_secret",
        lambda target, **_: order.append(target.__name__),
    )
    monkeypatch.setattr(
        gpu_exit_drain, "end_child_on_windows_rocm", lambda status = 0: order.append("end")
    )
    ran = service._run_diffusion_child if account is None else account_jobs.run_account_child

    def run():
        config = {} if account is None else {"_job_account": account}
        service._default_target(event_queue = None, stop_queue = None, config = config)

    monkeypatch.setattr(service.mp, "parent_process", lambda: None)
    run()
    assert order == [ran.__name__]  # called in process: the caller must live on

    order.clear()
    monkeypatch.setattr(service.mp, "parent_process", object)
    run()
    assert order == [ran.__name__, "end"]


def test_the_rocm_attention_check_replies_then_ends_through_the_drain(monkeypatch, capsys):
    pytest.importorskip("torch")
    from core.inference import rocm_sdpa_probe

    replies: list[str] = []
    monkeypatch.setattr(
        gpu_exit_drain,
        "end_child_on_windows_rocm",
        lambda status = 0: replies.append(capsys.readouterr().out),
    )
    monkeypatch.setattr(sys, "argv", ["rocm_sdpa_probe.py", "cpu", "float32", "MATH"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    runpy.run_path(rocm_sdpa_probe.__file__, run_name = "__main__")
    assert replies == [f'{rocm_sdpa_probe.RESULT_PREFIX}"available"\n']


@pytest.mark.skipif(sys.platform != "win32", reason = "TerminateProcess is Windows only")
def test_terminate_current_process_ends_with_the_status():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from utils.gpu_exit_drain import _terminate_current_process;"
        "_terminate_current_process(7); print('survived')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(_BACKEND_ROOT)], capture_output = True, text = True, timeout = 60
    )
    assert proc.returncode == 7
    assert "survived" not in proc.stdout
