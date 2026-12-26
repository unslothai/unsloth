# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Switch and update both run on the update job, so they never write to the same install at once."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import utils.llama_cpp_freshness as freshness  # noqa: E402
import utils.llama_cpp_update as upd  # noqa: E402
import utils.whisper_cpp_update as whisper_upd  # noqa: E402

MARKER = "UNSLOTH_PREBUILT_INFO.json"

# Captured before the autouse fixture stubs them out on the module.
_whisper_phase_plan = upd._whisper_phase_plan
_resolve_backends_for_host = upd._resolve_backends_for_host


class _FakeInstallerPopen:
    def __init__(
        self,
        cmd,
        *,
        on_start = None,
        returncode = 0,
        lines = None,
        **kwargs,
    ):
        if on_start is not None:
            on_start(list(cmd), kwargs)
        self.pid = 424242
        self.returncode = returncode
        self.stdout = iter(lines or ["installed\n"])

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode

    def kill(self):
        pass


def _patch_installer(
    monkeypatch,
    *,
    on_start = None,
    returncode = 0,
):
    monkeypatch.setattr(
        upd.subprocess,
        "Popen",
        lambda cmd, **kw: _FakeInstallerPopen(cmd, on_start = on_start, returncode = returncode, **kw),
    )


def _write_install(dir_: Path, **marker_fields) -> str:
    bin_dir = dir_ / "build" / "bin"
    bin_dir.mkdir(parents = True, exist_ok = True)
    binary = bin_dir / "llama-server"
    binary.write_text("#!/bin/sh\necho stub\n")
    marker = {
        "tag": "b9596",
        "release_tag": "b9596-mix-abc",
        "published_repo": "unslothai/llama.cpp",
        "installed_at_utc": "2020-01-01T00:00:00Z",
        "asset": "app-b9596-mix-abc-linux-x64-cuda12.tar.gz",
        "install_kind": "linux-cuda",
        "backend": "cuda",
        "backend_request": "auto",
    }
    marker.update(marker_fields)
    (dir_ / MARKER).write_text(json.dumps(marker))
    return str(binary)


def _write_vulkan_install(
    *args,
    asset = "app-b9596-mix-abc-linux-x64-vulkan.tar.gz",
    backend = "vulkan",
    backend_request = "auto",
    install_kind = "linux-vulkan",
    **kwargs,
):
    """_write_install for the stock linux vulkan build."""
    return _write_install(
        *args,
        asset = asset,
        backend = backend,
        backend_request = backend_request,
        install_kind = install_kind,
        **kwargs,
    )


@pytest.fixture(autouse = True)
def _clean_state(monkeypatch, tmp_path):
    freshness.reset_caches()
    upd._reset_job_for_tests()
    upd._resolve_memo.clear()
    upd._backends_memo.clear()
    monkeypatch.setattr(freshness, "_cache_dir", lambda: tmp_path / ".freshness_cache")
    for name in ("UNSLOTH_LLAMA_CPP_BACKEND", "UNSLOTH_FORCE_VULKAN"):
        monkeypatch.delenv(name, raising = False)
    # nothing here may touch the network or the real whisper install
    monkeypatch.setattr(freshness, "_fetch_latest_release_tag", lambda repo, timeout = 5.0: None)
    monkeypatch.setattr(upd, "_whisper_phase_plan", lambda *a, **k: {})
    monkeypatch.setattr(
        upd,
        "_resolve_backends_for_host",
        lambda install_dir, **kwargs: {
            "backends": [
                {
                    "backend": backend,
                    "available": True,
                    "resolved_backend": "cuda" if backend == "auto" else backend,
                    "asset": (
                        "app-b9596-mix-abc-linux-x64-cuda12.tar.gz"
                        if backend in ("auto", "cuda")
                        else f"app-b9596-mix-abc-linux-x64-{backend}.tar.gz"
                    ),
                }
                for backend in ("auto", "cpu", "cuda", "rocm", "vulkan")
            ]
        },
    )


def _install(monkeypatch, tmp_path, **marker_fields) -> Path:
    install_dir = tmp_path / "llama.cpp"
    binary = _write_install(install_dir, **marker_fields)
    monkeypatch.setattr(upd, "_find_binary", lambda: binary)
    monkeypatch.setattr(upd, "_installer_script", lambda: tmp_path / "install_llama_prebuilt.py")
    return install_dir


def _await_job(state = ("success", "error")) -> dict:
    deadline = time.time() + 10
    while time.time() < deadline:
        job = upd.get_update_status()["job"]
        if job["state"] in state:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job never reached {state}: {upd.get_update_status()['job']}")


def _drifted(monkeypatch, resolved_backend = "vulkan"):
    """Detection now resolves somewhere other than what the marker records."""
    monkeypatch.setattr(
        upd,
        "_resolve_backends_for_host",
        lambda install_dir, **kwargs: {
            "backends": [
                {
                    "backend": backend,
                    "available": True,
                    "resolved_backend": (resolved_backend if backend == "auto" else backend),
                    "asset": f"app-b9596-mix-abc-linux-x64-{backend}.tar.gz",
                }
                for backend in ("auto", "cpu", "cuda", "rocm", "vulkan")
            ]
        },
    )


def test_a_drifted_automatic_install_is_offered_as_an_update(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)
    status = upd.get_update_status()
    assert status["update_available"] is False
    assert status["backend_migration_available"] is True
    assert (status["from_backend"], status["to_backend"]) == ("rocm", "vulkan")


def test_a_deliberate_backend_choice_is_never_offered_a_migration(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "rocm")
    _drifted(monkeypatch)
    status = upd.get_update_status()
    assert status["backend_migration_available"] is False
    assert status["to_backend"] is None


def test_an_undrifted_automatic_install_is_offered_nothing(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend = "cuda", backend_request = "auto")
    status = upd.get_update_status()
    assert status["backend_migration_available"] is False


def test_an_environment_override_suppresses_the_migration_offer(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "rocm")
    _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)
    assert upd.get_update_status()["backend_migration_available"] is False


def test_applying_a_migration_re_applies_auto_and_stays_an_update(monkeypatch, tmp_path):
    # "auto", not "vulkan": naming it stores a choice nobody made and drops rocm_gfx
    install_dir = _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)
    seen: dict = {}

    def _on_start(cmd, kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs.get("env") or {}
        _write_vulkan_install(install_dir)

    _patch_installer(monkeypatch, on_start = _on_start)

    assert upd.start_update()["started"] is True
    job = _await_job()

    assert job["state"] == "success", job
    assert job["operation"] == "update"
    assert job["requested_backend"] == "auto"
    assert seen["cmd"][seen["cmd"].index("--llama-backend") + 1] == "auto"
    assert seen["cmd"][seen["cmd"].index("--published-release-tag") + 1] == "b9596-mix-abc"


def test_a_migration_that_lands_back_on_the_old_backend_says_so(monkeypatch, tmp_path):
    install_dir = _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)

    def _on_start(cmd, kwargs):
        _write_install(install_dir, backend = "rocm", backend_request = "auto")

    _patch_installer(monkeypatch, on_start = _on_start)

    assert upd.start_update()["started"] is True
    job = _await_job()

    assert job["state"] == "success", job
    assert "could not be moved to vulkan" in job["message"]
    assert "now running on rocm" not in job["message"]


def test_a_migration_that_lands_on_its_target_reports_the_new_backend(monkeypatch, tmp_path):
    install_dir = _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)
    _patch_installer(
        monkeypatch,
        on_start = lambda cmd, kwargs: _write_vulkan_install(install_dir),
    )

    assert upd.start_update()["started"] is True
    job = _await_job()

    assert job["state"] == "success", job
    assert "now running on vulkan" in job["message"]


def test_an_up_to_date_install_with_no_drift_still_refuses(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend = "cuda", backend_request = "auto")
    result = upd.start_update()
    assert result["started"] is False
    assert result["reason"] == "up_to_date"


def test_a_switch_names_the_backend_and_keeps_the_installed_release(monkeypatch, tmp_path):
    """A switch keeps the installed release, because the paired whisper.cpp borrows its ggml modules."""
    install_dir = _install(monkeypatch, tmp_path)
    seen: dict = {}

    def _on_start(cmd, kwargs):
        seen["cmd"] = cmd
        seen["env"] = kwargs.get("env") or {}
        _write_vulkan_install(install_dir, backend_request = "vulkan")

    _patch_installer(monkeypatch, on_start = _on_start)

    assert upd.start_backend_switch("vulkan")["started"] is True
    job = _await_job()

    assert job["state"] == "success", job
    assert job["operation"] == "switch"
    assert job["requested_backend"] == "vulkan"
    assert seen["cmd"][seen["cmd"].index("--llama-backend") + 1] == "vulkan"
    assert seen["cmd"][seen["cmd"].index("--published-release-tag") + 1] == "b9596-mix-abc"
    assert seen["env"]["UNSLOTH_LLAMA_CPP_BACKEND"] == "vulkan"
    assert job["message"] == "Unsloth optimized llama.cpp is now running on vulkan."


@pytest.mark.parametrize(
    "name,value,expected",
    [
        ("UNSLOTH_LLAMA_CPP_BACKEND", "cpu", "cpu"),
        ("UNSLOTH_LLAMA_CPP_BACKEND", "auto", "auto"),
        ("UNSLOTH_FORCE_VULKAN", "1", "vulkan"),
    ],
)
def test_environment_override_refuses_a_switch(monkeypatch, tmp_path, name, value, expected):
    _install(monkeypatch, tmp_path)
    monkeypatch.setenv(name, value)

    action = upd.start_backend_switch("vulkan")

    assert action["started"] is False
    assert action["reason"] == "environment_override"
    assert expected in action["message"]


def test_a_backend_with_no_build_here_is_reported_by_name(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    _patch_installer(monkeypatch, returncode = upd._EXIT_BACKEND_UNAVAILABLE)

    assert upd.start_backend_switch("rocm")["started"] is True
    job = _await_job()

    assert job["state"] == "error"
    assert (
        "Could not install the rocm Unsloth optimized llama.cpp build on this machine"
        in job["error"]
    )


@pytest.mark.parametrize(
    "name,value,expected",
    [
        ("UNSLOTH_LLAMA_CPP_BACKEND", "cpu", "cpu"),
        ("UNSLOTH_FORCE_VULKAN", "1", "vulkan"),
    ],
)
def test_update_failure_names_the_environment_pinned_backend(
    monkeypatch, tmp_path, name, value, expected
):
    install_dir = _install(monkeypatch, tmp_path)
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        upd,
        "_plan_llama_phase",
        lambda backend_request = None: {
            "spec": {
                "install_dir": install_dir,
                "repo": "unslothai/llama.cpp",
                "asset": None,
                "script": tmp_path / "install_llama_prebuilt.py",
                "pin_release_tag": "b9597-mix-new",
                "from_tag": "b9596-mix-abc",
                "llama_backend": "auto",
                "rocm_gfx": None,
                "backend_request": None,
            }
        },
    )
    _patch_installer(monkeypatch, returncode = upd._EXIT_BACKEND_UNAVAILABLE)

    assert upd.start_update()["started"] is True
    job = _await_job()

    assert job["state"] == "error"
    assert (
        f"Could not install the {expected} Unsloth optimized llama.cpp build on this machine"
        in job["error"]
    )


def test_an_automatic_update_does_not_blame_a_backend_nobody_requested(monkeypatch, tmp_path):
    """An automatic update has no backend_request, so its failure must not blame a requested backend."""
    install_dir = _install(monkeypatch, tmp_path)
    monkeypatch.setattr(
        upd,
        "_plan_llama_phase",
        lambda backend_request = None: {
            "spec": {
                "install_dir": install_dir,
                "repo": "unslothai/llama.cpp",
                "asset": None,
                "script": tmp_path / "install_llama_prebuilt.py",
                "pin_release_tag": "b9597-mix-new",
                "from_tag": "b9596-mix-abc",
                "llama_backend": "auto",
                "rocm_gfx": None,
                "backend_request": None,
            }
        },
    )
    _patch_installer(monkeypatch, returncode = upd._EXIT_BACKEND_UNAVAILABLE)

    assert upd.start_update()["started"] is True
    job = _await_job()

    assert job["state"] == "error"
    assert "Could not install the Unsloth optimized llama.cpp build on this machine" in job["error"]
    assert "requested" not in job["error"]


def test_a_switch_rejects_a_cross_repository_result(monkeypatch, tmp_path):
    install_dir = _install(monkeypatch, tmp_path)

    def _on_start(cmd, kwargs):
        _write_vulkan_install(
            install_dir,
            release_tag = "b9596",
            published_repo = "ggml-org/llama.cpp",
            asset = "llama-b9596-bin-ubuntu-vulkan-arm64.tar.gz",
            backend_request = "vulkan",
        )

    _patch_installer(monkeypatch, on_start = _on_start)

    assert upd.start_backend_switch("vulkan")["started"] is True
    job = _await_job()

    assert job["state"] == "error"
    assert "backend switch must preserve" in job["error"]


def test_switching_to_the_recorded_choice_is_refused(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        tmp_path,
        asset = "app-b9596-mix-abc-linux-x64-vulkan.tar.gz",
        backend = "vulkan",
        backend_request = "vulkan",
    )

    action = upd.start_backend_switch("vulkan")

    assert action["started"] is False
    assert action["reason"] == "already_selected"


def test_a_failed_whisper_repair_can_be_retried_from_the_same_selection(monkeypatch):
    """Retrying a failed whisper repair must start a job even though the backend is already selected."""
    monkeypatch.setattr(whisper_upd, "slim_pairing_is_stale", lambda: True)
    monkeypatch.setattr(whisper_upd, "repair_pairing_plan", lambda: {"phase": {"repair": True}})

    plan = _whisper_phase_plan("cuda", llama_will_run = False, llama_skip_reason = "already_selected")

    assert plan["phase"]["repair"] is True


def test_an_already_selected_request_with_a_healthy_pairing_stays_refused(monkeypatch):
    """Only a stale pairing is an owed repair; a healthy re-selection must stay refused, not succeed."""
    planned = []
    monkeypatch.setattr(
        whisper_upd, "repair_pairing_plan", lambda: planned.append(1) or {"phase": {"repair": True}}
    )

    monkeypatch.setattr(whisper_upd, "slim_pairing_is_stale", lambda: False)
    assert (
        _whisper_phase_plan("cuda", llama_will_run = False, llama_skip_reason = "already_selected")
        == {}
    )

    monkeypatch.setattr(whisper_upd, "slim_pairing_is_stale", lambda: True)
    assert _whisper_phase_plan("cuda", llama_will_run = False, llama_skip_reason = "local_link") == {}
    assert planned == []


def test_re_selecting_a_backend_is_refused_even_when_its_asset_moved(monkeypatch, tmp_path):
    """Re-selecting the installed backend is refused even if its asset moved; updates own that."""
    _install(
        monkeypatch,
        tmp_path,
        asset = "app-b9596-mix-abc-linux-x64-cuda12-old.tar.gz",
        backend = "cuda",
        backend_request = "cuda",
    )
    monkeypatch.setattr(
        upd,
        "_resolve_backends_for_host",
        lambda install_dir, **kwargs: {
            "backends": [
                {
                    "backend": "cuda",
                    "available": True,
                    "resolved_backend": "cuda",
                    "asset": "app-b9596-mix-abc-linux-x64-cuda13.tar.gz",
                }
            ]
        },
    )

    action = upd.start_backend_switch("cuda")

    assert action["started"] is False
    assert action["reason"] == "already_selected"


def test_auto_reapplies_when_hardware_detection_changes(monkeypatch, tmp_path):
    install_dir = _install(monkeypatch, tmp_path, backend = "cpu", backend_request = "auto")
    _patch_installer(
        monkeypatch,
        on_start = lambda cmd, kwargs: _write_install(
            install_dir, backend = "cuda", backend_request = "auto"
        ),
    )

    assert upd.start_backend_switch("auto")["started"] is True
    assert _await_job()["state"] == "success"


def test_pinning_a_detected_install_to_its_own_backend_is_a_real_change(monkeypatch, tmp_path):
    """Pinning auto to cuda reinstalls the same bundle but stops later updates re-detecting."""
    install_dir = _install(monkeypatch, tmp_path, backend = "cuda", backend_request = "auto")
    _patch_installer(
        monkeypatch,
        on_start = lambda cmd, kwargs: _write_install(
            install_dir, backend = "cuda", backend_request = "cuda"
        ),
    )

    assert upd.start_backend_switch("cuda")["started"] is True
    assert _await_job()["state"] == "success"


def test_unavailable_backend_is_refused_before_the_runtime_is_unloaded(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(
        upd,
        "_resolve_backends_for_host",
        lambda install_dir, **kwargs: {
            "backends": [{"backend": "vulkan", "available": False, "resolved_backend": None}]
        },
    )
    installer_started = False

    def _unexpected_installer(cmd, kwargs):
        nonlocal installer_started
        installer_started = True

    _patch_installer(monkeypatch, on_start = _unexpected_installer)

    action = upd.start_backend_switch("vulkan")

    assert action["started"] is False
    assert action["reason"] == "backend_unavailable"
    assert installer_started is False


def test_switch_preflight_uses_the_install_recorded_repository(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, published_repo = "owner/custom-llama")
    seen = {}

    def _resolve(install_dir, **kwargs):
        seen.update(kwargs)
        return {"backends": [{"backend": "cpu", "available": False, "resolved_backend": None}]}

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve)

    action = upd.start_backend_switch("cpu")

    assert action["started"] is False
    assert seen["published_repo"] == "owner/custom-llama"


def test_switch_fails_if_the_installer_does_not_record_the_requested_backend(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend = "cuda", backend_request = "auto")
    _patch_installer(monkeypatch)

    assert upd.start_backend_switch("cpu")["started"] is True
    job = _await_job()

    assert job["state"] == "error"
    assert "requested cpu" in job["error"]


def test_an_unknown_backend_is_refused_without_starting_a_job(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)

    action = upd.start_backend_switch("sycl")

    assert action["started"] is False
    assert action["reason"] == "unknown_backend"
    assert action["job"]["state"] == "idle"


def test_a_source_build_has_no_backend_to_switch(monkeypatch, tmp_path):
    install_dir = tmp_path / "llama.cpp"
    (install_dir / "build" / "bin").mkdir(parents = True)
    binary = install_dir / "build" / "bin" / "llama-server"
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setattr(upd, "_find_binary", lambda: str(binary))
    monkeypatch.setattr(upd, "_installer_script", lambda: tmp_path / "install.py")

    action = upd.start_backend_switch("cpu")

    assert action["started"] is False
    assert action["reason"] == "not_prebuilt"


def test_a_switch_and_an_update_cannot_run_at_once(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    with upd._job_lock:
        upd._job.update(state = upd._JOB_RUNNING, message = "busy")
    try:
        switch = upd.start_backend_switch("cpu")
        update = upd.start_update()
        assert switch["reason"] == "already_running"
        assert update["reason"] == "already_running"
        assert (
            switch["message"] == "Another Unsloth optimized llama.cpp install is already running."
        )
        assert (
            update["message"] == "Another Unsloth optimized llama.cpp install is already running."
        )
    finally:
        upd._reset_job_for_tests()


def test_backend_resolution_is_part_of_the_serialized_operation(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    with upd._job_lock:
        upd._job.update(
            state = upd._JOB_SUCCESS,
            message = "old completed job",
            finished_at = "2020-01-01T00:00:00Z",
        )
    entered = threading.Event()
    release = threading.Event()

    def _resolve(*args, **kwargs):
        entered.set()
        assert release.wait(timeout = 5)
        return {"backends": [{"backend": "rocm", "available": False, "resolved_backend": None}]}

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve)
    first: dict = {}
    thread = threading.Thread(
        target = lambda: first.update(upd.start_backend_switch("rocm")), daemon = True
    )
    thread.start()
    assert entered.wait(timeout = 5)

    second = upd.start_update()
    assert second["reason"] == "already_running"
    assert second["job"]["state"] == "running"
    assert second["job"]["operation"] == "switch"
    assert second["job"]["requested_backend"] == "rocm"
    assert second["job"]["finished_at"] is None
    release.set()
    thread.join(timeout = 5)

    assert first["reason"] == "backend_unavailable"
    assert first["job"]["state"] == "error"
    assert not upd._operation_lock.locked()


def test_status_reports_the_install_and_the_options(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(
        upd,
        "_resolve_backends_for_host",
        lambda install_dir, **kwargs: {
            "backends": [
                {
                    "backend": "auto",
                    "available": True,
                    "resolved_backend": "cuda",
                    "release_tag": "b9596-mix-abc",
                    "asset": "app-b9596-mix-abc-linux-x64-cuda12.tar.gz",
                },
                {"backend": "rocm", "available": False, "reason": "unavailable"},
                {"backend": "sycl", "available": True},
            ]
        },
    )
    monkeypatch.setattr(
        # The update module binds this at import, so patching the freshness copy misses it.
        upd,
        "latest_release_assets",
        lambda repo, force_refresh = False: {"app-b9596-mix-abc-linux-x64-cuda12.tar.gz": 1234},
    )

    status = upd.get_backend_status()

    assert status["supported"] is True
    assert status["backend"] == "cuda"
    assert status["backend_request"] == "auto"
    assert status["selection_applied"] is True
    assert status["installed_tag"] == "b9596-mix-abc"
    by_backend = {option["backend"]: option for option in status["options"]}
    assert by_backend["auto"]["resolved_backend"] == "cuda"
    assert by_backend["auto"]["download_size_bytes"] == 1234
    assert by_backend["rocm"]["available"] is False
    assert "sycl" not in by_backend


@pytest.mark.parametrize("inside", [False, True], ids = ["beside", "mounted"])
def test_status_reports_no_download_for_a_build_a_switch_kept(monkeypatch, tmp_path, inside):
    install_dir = _install(monkeypatch, tmp_path)
    parked = (install_dir if inside else tmp_path) / ".backend-cache" / "llama.cpp.cpu"
    parked.mkdir(parents = True)
    (parked / MARKER).write_text(
        json.dumps({"asset": "app-linux-x64-cpu.tar.gz", "release_tag": "b9596-mix-abc"})
    )
    assets = {"app-linux-x64-cpu.tar.gz": 10, "app-linux-x64-vulkan.tar.gz": 20}
    monkeypatch.setattr(
        upd,
        "_resolve_backends_for_host",
        lambda install_dir, **kwargs: {
            "backends": [
                {
                    "backend": backend,
                    "available": True,
                    "resolved_backend": backend,
                    "release_tag": "b9596-mix-abc",
                    "asset": f"app-linux-x64-{backend}.tar.gz",
                }
                for backend in ("cpu", "vulkan")
            ]
        },
    )
    monkeypatch.setattr(upd, "latest_release_assets", lambda repo, force_refresh = False: assets)

    by_backend = {option["backend"]: option for option in upd.get_backend_status()["options"]}

    assert by_backend["cpu"]["download_size_bytes"] is None
    assert by_backend["vulkan"]["download_size_bytes"] == 20


def test_status_skips_the_resolver_when_update_checks_disabled(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setenv("UNSLOTH_DISABLE_UPDATE_CHECK", "1")

    def _no_resolve(*args, **kwargs):
        raise AssertionError("resolved backends despite UNSLOTH_DISABLE_UPDATE_CHECK=1")

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _no_resolve)
    monkeypatch.setattr(upd, "latest_release_assets", _no_resolve)

    status = upd.get_backend_status(force_refresh = True)

    assert status["supported"] is False
    assert status["reason"] == "update_checks_disabled"
    assert status["backend"] == "cuda"
    assert status["options"] == []


def test_status_reports_when_auto_now_resolves_to_another_backend(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend = "cpu", backend_request = "auto")

    status = upd.get_backend_status()

    assert status["backend"] == "cpu"
    assert status["backend_request"] == "auto"
    assert status["selection_applied"] is False


def test_status_keeps_a_concrete_choice_applied_when_its_asset_moves(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        tmp_path,
        asset = "app-b9596-mix-abc-linux-x64-cuda12-old.tar.gz",
        backend = "cuda",
        backend_request = "cuda",
    )

    status = upd.get_backend_status()

    assert status["backend"] == "cuda"
    assert status["backend_request"] == "cuda"
    assert status["selection_applied"] is True


def test_a_switch_that_installs_nothing_plans_no_whisper_phase(monkeypatch):
    # whisper re-pairs only because llama's ggml is replaced; no llama phase, nothing to re-pair
    planned = []
    monkeypatch.setattr(
        whisper_upd, "repair_pairing_plan", lambda: planned.append(1) or {"phase": {"repair": True}}
    )

    assert _whisper_phase_plan("cuda", llama_will_run = False) == {}
    assert planned == []
    assert _whisper_phase_plan("cuda", llama_will_run = True)["phase"]["repair"] is True


def _slim_whisper(
    monkeypatch,
    tmp_path,
    install_kind = "slim",
) -> str:
    whisper_dir = tmp_path / f"whisper.cpp-{install_kind}"
    binary = _write_install(whisper_dir, install_kind = install_kind)
    (whisper_dir / MARKER).rename(whisper_dir / whisper_upd._INSTALL_MARKER_NAME)
    monkeypatch.setattr(whisper_upd, "_find_binary", lambda: binary)
    monkeypatch.setattr(
        whisper_upd, "_installer_script", lambda: tmp_path / "install_whisper_prebuilt.py"
    )
    return binary


def test_only_a_slim_whisper_install_is_re_paired(monkeypatch, tmp_path):
    _slim_whisper(monkeypatch, tmp_path)
    assert whisper_upd.repair_pairing_plan()["phase"]["repair"] is True

    _slim_whisper(monkeypatch, tmp_path, install_kind = "fat")
    # a fat bundle ships its own ggml, so llama's backend is not its backend
    assert whisper_upd.repair_pairing_plan()["skip_reason"] == "self_contained"


def test_whisper_repair_installs_the_backend_llama_landed_on(monkeypatch, tmp_path):
    _slim_whisper(monkeypatch, tmp_path)
    monkeypatch.setattr(
        whisper_upd,
        "_installed_llama_bundle",
        lambda: ("rocm", "app-b9596-linux-x64-rocm-gfx1100.tar.gz"),
    )
    calls = []
    monkeypatch.setattr(
        whisper_upd,
        "_install_latest",
        lambda *args, **kwargs: calls.append(args) or {},
    )

    result = whisper_upd.run_repair_phase(
        {"install_dir": tmp_path, "repo": "unslothai/whisper.cpp", "script": tmp_path / "i.py"},
        lambda progress: None,
    )

    assert calls[0][2] == "app-b9596-linux-x64-rocm-gfx1100.tar.gz"
    assert calls[0][3] == "rocm"
    assert "rocm backend" in result["message"]


def test_whisper_repair_skips_a_backend_it_is_already_built_against(monkeypatch, tmp_path):
    # _slim_whisper records marker backend "cuda"
    _slim_whisper(monkeypatch, tmp_path)
    monkeypatch.setattr(whisper_upd, "_installed_llama_bundle", lambda: ("cuda", "asset.tar.gz"))
    monkeypatch.setattr(
        whisper_upd, "_install_latest", lambda *a, **k: pytest.fail("reinstalled needlessly")
    )

    assert whisper_upd.run_repair_phase({}, lambda progress: None) == {}


def test_whisper_repair_treats_only_incompatibility_as_unavailable(monkeypatch, tmp_path):
    _slim_whisper(monkeypatch, tmp_path)
    monkeypatch.setattr(whisper_upd, "_installed_llama_bundle", lambda: ("vulkan", "asset.tar.gz"))
    monkeypatch.setattr(
        whisper_upd,
        "_install_latest",
        lambda *a, **k: (_ for _ in ()).throw(whisper_upd._flow.InstallerExit(2, "incompatible")),
    )

    result = whisper_upd.run_repair_phase(
        {"install_dir": tmp_path, "repo": "r", "script": tmp_path / "i.py"}, lambda p: None
    )

    assert "no whisper.cpp build is published" in result["message"]


@pytest.mark.parametrize("returncode", [1, 3])
def test_whisper_repair_surfaces_retryable_installer_failures(monkeypatch, tmp_path, returncode):
    _slim_whisper(monkeypatch, tmp_path)
    monkeypatch.setattr(whisper_upd, "_installed_llama_bundle", lambda: ("vulkan", "asset.tar.gz"))
    monkeypatch.setattr(
        whisper_upd,
        "_install_latest",
        lambda *a, **k: (_ for _ in ()).throw(
            whisper_upd._flow.InstallerExit(returncode, "retryable")
        ),
    )

    with pytest.raises(whisper_upd._flow.InstallerExit) as raised:
        whisper_upd.run_repair_phase(
            {"install_dir": tmp_path, "repo": "r", "script": tmp_path / "i.py"}, lambda p: None
        )

    assert raised.value.returncode == returncode


def test_status_surfaces_an_environment_pin(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "vulkan")
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(upd, "_resolve_backends_for_host", lambda install_dir, **kwargs: {})

    status = upd.get_backend_status()

    assert status["env_backend"] == "vulkan"


def test_status_says_why_an_unmanaged_install_cannot_be_switched(monkeypatch, tmp_path):
    monkeypatch.setattr(upd, "_find_binary", lambda: None)

    status = upd.get_backend_status()

    assert status["supported"] is False
    assert status["reason"] == "not_installed"
    assert status["options"] == []


def test_status_degrades_when_the_options_cannot_be_resolved(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(upd, "_resolve_backends_for_host", lambda install_dir, **kwargs: None)

    status = upd.get_backend_status()

    assert status["reason"] == "unresolved"
    assert status["supported"] is False
    assert status["backend"] == "cuda"
    assert status["options"] == []


def test_backend_resolution_failures_are_not_cached(monkeypatch, tmp_path):
    memo = {}
    responses = [
        (1, ""),
        (
            0,
            json.dumps(
                {"backends": [{"backend": "auto", "available": True, "resolved_backend": "cuda"}]}
            ),
        ),
    ]

    def _run(cmd, **kwargs):
        returncode, stdout = responses.pop(0)
        return type("Result", (), {"returncode": returncode, "stdout": stdout})()

    monkeypatch.setattr(upd.subprocess, "run", _run)

    kwargs = {
        "force_refresh": False,
        "memo": memo,
        "installer_script": lambda: tmp_path / "install.py",
        "log_message": "test resolver failed",
        "mode": ("--resolve-backends", "latest"),
    }
    assert upd._flow.resolve_prebuilt_for_host(**kwargs) is None
    resolved = upd._flow.resolve_prebuilt_for_host(**kwargs)
    assert resolved["backends"][0]["available"] is True
    assert responses == []


def test_the_migration_resolver_replays_the_arch_the_marker_recorded(monkeypatch, tmp_path):
    """Replay the marker's arch, or a working ROCm install reads as drifted and offers a CPU migration."""
    install_dir = _install(
        monkeypatch,
        tmp_path,
        backend = "rocm",
        install_kind = "linux-rocm",
        asset = "app-b9596-mix-abc-linux-x64-rocm-gfx1151.tar.gz",
        rocm_gfx = "gfx1151",
    )
    marker = upd.read_install_marker(upd._find_binary())
    seen: list = []

    def _resolver(**kwargs):
        seen.append(kwargs.get("extra_env"))
        gfx = (kwargs.get("extra_env") or {}).get("UNSLOTH_ROCM_GFX_REMEMBERED")
        resolved = "rocm" if gfx else "cpu"
        return {"backends": [{"backend": "auto", "available": True, "resolved_backend": resolved}]}

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    upd._backends_memo.clear()

    assert upd._pending_backend_migration(upd._find_binary(), marker) is None
    assert seen == [{"UNSLOTH_ROCM_GFX_REMEMBERED": "gfx1151"}]
    assert install_dir.exists()


def test_a_marker_with_no_recorded_arch_passes_no_replay(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    marker = upd.read_install_marker(upd._find_binary())
    seen: list = []

    def _resolver(**kwargs):
        seen.append(kwargs.get("extra_env"))
        return {"backends": [{"backend": "auto", "available": True, "resolved_backend": "cpu"}]}

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    upd._backends_memo.clear()

    upd._pending_backend_migration(upd._find_binary(), marker)
    assert seen == [None]


def test_the_picker_describes_the_same_host_the_update_check_does(monkeypatch, tmp_path):
    """The picker's resolve must replay the recovered arch, or it reads an AMD host as CPU-only."""
    _install(
        monkeypatch,
        tmp_path,
        backend = "rocm",
        backend_request = "auto",
        install_kind = "windows-rocm",
        asset = "app-b9596-mix-abc-windows-x64-rocm-gfx1151.zip",
    )
    assert upd.read_install_marker(upd._find_binary()).get("rocm_gfx") is None

    def _resolver(**kwargs):
        gfx = (kwargs.get("extra_env") or {}).get("UNSLOTH_ROCM_GFX_REMEMBERED")
        return {
            "backends": [
                {
                    "backend": backend,
                    "available": bool(gfx) or backend in ("auto", "cpu", "vulkan"),
                    "resolved_backend": (
                        ("vulkan" if gfx else "cpu") if backend == "auto" else backend
                    ),
                }
                for backend in ("auto", "cpu", "rocm", "vulkan")
            ]
        }

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    monkeypatch.setattr(upd, "latest_release_assets", lambda repo, force_refresh = False: {})
    upd._backends_memo.clear()

    status = upd.get_backend_status()
    by_backend = {option["backend"]: option for option in status["options"]}
    assert by_backend["auto"]["resolved_backend"] == "vulkan"
    assert by_backend["rocm"]["available"] is True


def test_the_arch_is_recovered_from_the_installed_bundle_when_none_was_recorded(
    monkeypatch, tmp_path
):
    _install(
        monkeypatch,
        tmp_path,
        backend = "rocm",
        install_kind = "windows-rocm",
        asset = "app-b9596-mix-abc-windows-x64-rocm-gfx1151.zip",
    )
    marker = upd.read_install_marker(upd._find_binary())
    assert marker.get("rocm_gfx") is None
    seen: list = []

    def _resolver(**kwargs):
        seen.append(kwargs.get("extra_env"))
        gfx = (kwargs.get("extra_env") or {}).get("UNSLOTH_ROCM_GFX_REMEMBERED")
        return {
            "backends": [
                {
                    "backend": "auto",
                    "available": True,
                    "resolved_backend": "rocm" if gfx else "cpu",
                }
            ]
        }

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    upd._backends_memo.clear()

    assert upd._pending_backend_migration(upd._find_binary(), marker) is None
    assert seen == [{"UNSLOTH_ROCM_GFX_REMEMBERED": "gfx1151"}]


def test_a_gpu_install_is_never_offered_a_migration_onto_cpu(monkeypatch, tmp_path):
    # an empty probe and a host that lost its GPU look the same here; Settings still can
    _install(
        monkeypatch,
        tmp_path,
        backend = "rocm",
        install_kind = "linux-rocm",
        asset = "app-b9596-mix-abc-linux-x64-rocm-gfx1151.tar.gz",
        rocm_gfx = "gfx1151",
    )
    marker = upd.read_install_marker(upd._find_binary())

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(
        upd._flow,
        "resolve_prebuilt_for_host",
        lambda **_kw: {
            "backends": [{"backend": "auto", "available": True, "resolved_backend": "cpu"}]
        },
    )
    upd._backends_memo.clear()
    assert upd._pending_backend_migration(upd._find_binary(), marker) is None

    monkeypatch.setattr(
        upd._flow,
        "resolve_prebuilt_for_host",
        lambda **_kw: {
            "backends": [{"backend": "auto", "available": True, "resolved_backend": "vulkan"}]
        },
    )
    upd._backends_memo.clear()
    assert upd._pending_backend_migration(upd._find_binary(), marker) == "vulkan"


def test_applying_a_migration_replays_the_arch_the_offer_was_made_with(monkeypatch, tmp_path):
    """Apply must re-resolve with the offer's arch, or it reads as already applied and refuses silently."""
    install_dir = _install(
        monkeypatch,
        tmp_path,
        backend = "rocm",
        backend_request = "auto",
        install_kind = "linux-rocm",
        asset = "app-b9596-mix-abc-linux-x64-rocm-gfx1151.tar.gz",
        rocm_gfx = "gfx1151",
    )

    def _resolver(**kwargs):
        gfx = (kwargs.get("extra_env") or {}).get("UNSLOTH_ROCM_GFX_REMEMBERED")
        auto = "vulkan" if gfx else "rocm"
        return {
            "backends": [
                {
                    "backend": backend,
                    "available": True,
                    "resolved_backend": (auto if backend == "auto" else backend),
                    "asset": f"app-b9596-mix-abc-linux-x64-{backend}.tar.gz",
                }
                for backend in ("auto", "cpu", "rocm", "vulkan")
            ]
        }

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    upd._backends_memo.clear()

    assert upd.get_update_status()["backend_migration_available"] is True

    seen: dict = {}

    def _on_start(cmd, kwargs):
        seen["cmd"] = cmd
        _write_vulkan_install(install_dir)

    _patch_installer(monkeypatch, on_start = _on_start)

    result = upd.start_update()
    assert result["started"] is True, result
    job = _await_job()
    assert job["state"] == "success", job
    assert seen["cmd"][seen["cmd"].index("--llama-backend") + 1] == "auto"


def test_applying_a_migration_replays_an_arch_only_the_bundle_names(monkeypatch, tmp_path):
    """Apply must use the same recovered arch as the offer, including one only the bundle names."""
    install_dir = _install(
        monkeypatch,
        tmp_path,
        backend = "rocm",
        backend_request = "auto",
        install_kind = "linux-rocm",
        asset = "app-b9596-mix-abc-linux-x64-rocm-gfx1151.tar.gz",
    )
    assert upd.read_install_marker(upd._find_binary()).get("rocm_gfx") is None

    def _resolver(**kwargs):
        gfx = (kwargs.get("extra_env") or {}).get("UNSLOTH_ROCM_GFX_REMEMBERED")
        auto = "vulkan" if gfx else "rocm"
        return {
            "backends": [
                {
                    "backend": backend,
                    "available": True,
                    "resolved_backend": (auto if backend == "auto" else backend),
                    "asset": f"app-b9596-mix-abc-linux-x64-{backend}.tar.gz",
                }
                for backend in ("auto", "cpu", "rocm", "vulkan")
            ]
        }

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    upd._backends_memo.clear()

    assert upd.get_update_status()["backend_migration_available"] is True

    def _on_start(cmd, kwargs):
        _write_vulkan_install(install_dir)

    _patch_installer(monkeypatch, on_start = _on_start)

    result = upd.start_update()
    assert result["started"] is True, result
    job = _await_job()
    assert job["state"] == "success", job


def test_an_apply_that_no_longer_drifts_still_refuses(monkeypatch, tmp_path):
    _install(
        monkeypatch,
        tmp_path,
        backend = "vulkan",
        backend_request = "auto",
        install_kind = "linux-vulkan",
        asset = "app-b9596-mix-abc-linux-x64-vulkan.tar.gz",
        rocm_gfx = "gfx1151",
    )

    def _resolver(**kwargs):
        return {
            "backends": [
                {
                    "backend": backend,
                    "available": True,
                    "resolved_backend": ("vulkan" if backend == "auto" else backend),
                    "asset": f"app-b9596-mix-abc-linux-x64-{backend}.tar.gz",
                }
                for backend in ("auto", "cpu", "rocm", "vulkan")
            ]
        }

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    monkeypatch.setattr(upd._flow, "resolve_prebuilt_for_host", _resolver)
    upd._backends_memo.clear()

    result = upd.start_update()
    assert result["started"] is False
    assert result["reason"] == "up_to_date"


def test_running_job_status_does_not_resolve_options_again(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)

    def _unexpected_resolver(*args, **kwargs):
        raise AssertionError("resolver raced the running installer")

    monkeypatch.setattr(upd, "_resolve_backends_for_host", _unexpected_resolver)
    with upd._job_lock:
        upd._job.update(state = upd._JOB_RUNNING, operation = "update")
    try:
        status = upd.get_backend_status()
    finally:
        upd._reset_job_for_tests()

    assert status["job"]["state"] == "running"
    assert status["options"] == []


def test_an_explicit_auto_in_the_environment_still_gets_the_migration(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "auto")
    _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)
    assert upd.get_update_status()["backend_migration_available"] is True


def test_an_explicit_recheck_re_resolves_the_backend(monkeypatch, tmp_path):
    # Resolver is memoized for 24h, so force_refresh must reach it or a recheck stays stale.
    _install(monkeypatch, tmp_path, backend = "rocm", backend_request = "auto")
    _drifted(monkeypatch)
    seen: list = []
    real = upd._pending_backend_migration

    def _spy(
        binary,
        marker,
        *,
        force_refresh = False,
    ):
        seen.append(force_refresh)
        return real(binary, marker, force_refresh = force_refresh)

    monkeypatch.setattr(upd, "_pending_backend_migration", _spy)
    upd.get_update_status(force_refresh = True)
    assert seen == [True], seen


def test_a_migration_keeps_a_pending_whisper_update(monkeypatch):
    chained = {"phase": {"kind": "whisper", "tag": "w2"}, "update_available": True}
    monkeypatch.setattr(upd, "_whisper_chain_status", lambda **kw: chained)
    repair_calls = []
    monkeypatch.setattr(
        whisper_upd, "repair_pairing_plan", lambda: (repair_calls.append(True), {})[1]
    )
    monkeypatch.setattr(whisper_upd, "slim_pairing_is_stale", lambda: True)

    plan = _whisper_phase_plan("auto", llama_will_run = True, migration = True)
    assert plan == chained, plan
    assert repair_calls == [], "a migration must not take the repair-only branch"


def test_a_plain_update_that_can_move_the_backend_still_re_pairs_whisper(monkeypatch, tmp_path):
    # an update passes no --llama-backend, so the "auto" default can move under it
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(upd, "_whisper_chain_status", lambda **kw: {"skip_reason": "up_to_date"})
    repair = {"update_available": True, "phase": {"repair": True}}
    monkeypatch.setattr(whisper_upd, "repair_pairing_plan", lambda: repair)

    assert _whisper_phase_plan(None, llama_will_run = True) is repair
    assert _whisper_phase_plan(None, llama_will_run = False)["skip_reason"] == "up_to_date"


def test_a_recorded_backend_choice_does_not_schedule_a_re_pair(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path, backend_request = "cuda")
    monkeypatch.setattr(upd, "_whisper_chain_status", lambda **kw: {"skip_reason": "up_to_date"})
    monkeypatch.setattr(whisper_upd, "repair_pairing_plan", lambda: {"phase": {"repair": True}})
    assert _whisper_phase_plan(None, llama_will_run = True)["skip_reason"] == "up_to_date"


def test_a_self_contained_whisper_keeps_its_up_to_date_reason(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(upd, "_whisper_chain_status", lambda **kw: {"skip_reason": "up_to_date"})
    monkeypatch.setattr(
        whisper_upd, "repair_pairing_plan", lambda: {"skip_reason": "self_contained", "phase": None}
    )
    assert _whisper_phase_plan(None, llama_will_run = True)["skip_reason"] == "up_to_date"


def test_a_deliberate_switch_still_takes_the_repair_branch(monkeypatch):
    monkeypatch.setattr(upd, "_whisper_chain_status", lambda **kw: {"phase": {"kind": "whisper"}})
    marker = {"repaired": True}
    monkeypatch.setattr(whisper_upd, "repair_pairing_plan", lambda: marker)
    monkeypatch.setattr(whisper_upd, "slim_pairing_is_stale", lambda: True)
    assert _whisper_phase_plan("vulkan", llama_will_run = True) is marker


def test_a_sycl_llama_runtime_pairs_with_the_cpu_slim_whisper(monkeypatch, tmp_path):
    import utils.llama_cpp_freshness as llama_freshness

    whisper_binary = _slim_whisper(monkeypatch, tmp_path)
    marker_path = Path(whisper_binary).parents[2] / whisper_upd._INSTALL_MARKER_NAME
    marker_path.write_text(
        json.dumps({**json.loads(marker_path.read_text()), "backend": "cpu"}), encoding = "utf-8"
    )
    monkeypatch.setattr(upd, "_find_binary", lambda: "llama-server")
    monkeypatch.setattr(
        llama_freshness,
        "read_install_marker",
        lambda _binary: {"backend": "sycl", "asset": "app-b1-linux-x64-sycl.tar.gz"},
    )
    monkeypatch.setattr(
        whisper_upd, "_install_latest", lambda *a, **k: pytest.fail("whisper has no sycl build")
    )

    assert whisper_upd.slim_pairing_is_stale() is False
    assert whisper_upd.run_repair_phase({}, lambda progress: None) == {}


import utils.hardware.amd as amd_hw  # noqa: E402
import utils.llama_cpp_path_settings as path_settings  # noqa: E402

_MIXED_HOST_PAYLOAD = {
    "backends": [
        {
            "backend": "auto",
            "available": True,
            "resolved_backend": "cuda",
            "release_tag": "b9596-mix-abc",
            "asset": "app-b9596-mix-abc-linux-x64-cuda12.tar.gz",
        },
        {"backend": "cpu", "available": True, "resolved_backend": "cpu"},
        {"backend": "cuda", "available": True, "resolved_backend": "cuda"},
        {
            "backend": "rocm",
            "available": False,
            "reason": "unavailable",
            "detail": "no rocm prebuilt bundle attempts were available",
        },
        {"backend": "vulkan", "available": False, "reason": "no_prebuilt", "detail": "x"},
    ]
}


def _host(
    monkeypatch,
    tmp_path,
    *,
    vendors,
    rocm_tools = True,
    nodes_block = False,
    hint = None,
):
    """Pins every host probe the status reads, so the answer is the same on any runner."""
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(upd, "_resolve_backends_for_host", lambda *a, **k: _MIXED_HOST_PAYLOAD)
    monkeypatch.setattr(upd, "latest_release_assets", lambda repo, force_refresh = False: {})
    monkeypatch.setattr(
        path_settings,
        "host_gpu_vendors",
        lambda *, reachable = True: None if vendors is None else set(vendors),
    )
    monkeypatch.setattr(amd_hw.platform, "system", lambda: "Linux")
    monkeypatch.setattr(amd_hw, "_rocm_detectable", lambda: rocm_tools)
    monkeypatch.setattr(amd_hw, "amd_closed_nodes_block_the_runtime", lambda **k: nodes_block)
    monkeypatch.setattr(amd_hw, "amd_node_permission_hint", lambda **k: hint)
    return {option["backend"]: option for option in upd.get_backend_status()["options"]}


def test_rocm_on_an_amd_card_without_rocm_installed_says_install_rocm(monkeypatch, tmp_path):
    options = _host(monkeypatch, tmp_path, vendors = {"nvidia", "amd"}, rocm_tools = False)

    rocm = options["rocm"]
    assert rocm["available"] is False
    assert rocm["applies_to_host"] is True
    assert rocm["unavailable_reason"] == "rocm_not_installed"
    assert "install ROCm" in rocm["unavailable_hint"]
    # The resolver's own message still reaches the API.
    assert rocm["unavailable_detail"] == "no rocm prebuilt bundle attempts were available"
    assert options["cuda"]["applies_to_host"] is True
    assert options["vulkan"]["applies_to_host"] is True
    assert options["vulkan"]["unavailable_hint"] is None


def test_rocm_behind_a_closed_kfd_or_render_node_gives_the_group_repair(monkeypatch, tmp_path):
    repair = (
        "Add the account to the render,video groups ...: sudo usermod -a -G render,video someone"
    )
    options = _host(monkeypatch, tmp_path, vendors = {"amd"}, nodes_block = True, hint = repair)

    assert options["rocm"]["unavailable_reason"] == "rocm_no_access"
    assert options["rocm"]["unavailable_hint"] == repair


def test_a_closed_node_with_no_specific_hint_still_names_render_and_video(monkeypatch, tmp_path):
    options = _host(monkeypatch, tmp_path, vendors = {"amd"}, nodes_block = True, hint = None)

    assert options["rocm"]["unavailable_reason"] == "rocm_no_access"
    assert "render and video" in options["rocm"]["unavailable_hint"]


def test_rocm_with_rocm_working_but_no_build_keeps_the_resolver_reason(monkeypatch, tmp_path):
    options = _host(monkeypatch, tmp_path, vendors = {"amd"})

    assert options["rocm"]["applies_to_host"] is True
    assert options["rocm"]["unavailable_reason"] == "unavailable"
    assert options["rocm"]["unavailable_hint"] is None


def test_the_installers_cuda_reason_reaches_the_page(monkeypatch):
    # No vendor found, as in WSL2: it has no NVIDIA device node, but the installer saw the card.
    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda reachable = True: set())
    entries = [{"backend": "cuda", "hint": "the driver is old"}, {"backend": "cuda", "hint": None}]
    options = upd._backend_options({"backends": entries})
    upd._explain_unavailable_options(options)
    shown = [(option["unavailable_hint"], option["applies_to_host"]) for option in options]
    assert shown == [("the driver is old", True), (None, False)]


def test_rocm_is_not_offered_on_a_host_with_no_amd_card(monkeypatch, tmp_path):
    options = _host(monkeypatch, tmp_path, vendors = {"nvidia"}, rocm_tools = False)

    assert options["rocm"]["applies_to_host"] is False
    # No AMD card, so no ROCm advice either.
    assert options["rocm"]["unavailable_reason"] == "unavailable"
    assert options["rocm"]["unavailable_hint"] is None


def test_unknown_gpus_keep_unavailable_gpu_backends_hidden(monkeypatch, tmp_path):
    options = _host(monkeypatch, tmp_path, vendors = None)

    assert options["rocm"]["applies_to_host"] is False
    assert options["vulkan"]["applies_to_host"] is False
    assert options["cpu"]["applies_to_host"] is True


def test_the_rocm_blocker_is_linux_only(monkeypatch):
    monkeypatch.setattr(amd_hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(amd_hw, "_rocm_detectable", lambda: False)

    assert amd_hw.rocm_runtime_blocker() is None


def test_physical_vendors_keep_an_amd_card_whose_kfd_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(path_settings.sys, "platform", "linux")
    monkeypatch.setattr(path_settings.os.path, "isdir", lambda p: False)
    monkeypatch.setattr(path_settings.os.path, "exists", lambda p: p == "/dev/nvidiactl")
    monkeypatch.setattr(path_settings, "_DRM_ROOT", str(tmp_path))
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising = False)
    for card, vendor in (("card0", "0x1002"), ("card1", "0x10de")):
        (tmp_path / card / "device").mkdir(parents = True)
        (tmp_path / card / "device" / "vendor").write_text(vendor + "\n", encoding = "utf-8")

    assert path_settings.host_gpu_vendors() == {"nvidia"}
    assert path_settings.host_gpu_vendors(reachable = False) == {"amd", "nvidia"}


def test_windows_dlls_are_not_physical_gpu_evidence(tmp_path, monkeypatch):
    # The HIP SDK ships amdhip64.dll on hosts with no AMD card.
    system32 = tmp_path / "System32"
    system32.mkdir()
    (system32 / "amdhip64_6.dll").write_bytes(b"")
    monkeypatch.setattr(path_settings.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))

    assert path_settings.host_gpu_vendors() == {"amd"}
    assert path_settings.host_gpu_vendors(reachable = False) is None


def _hold_until_joined(waiters: int) -> None:
    """Block the leader until ``waiters`` callers are parked on it (a fixed sleep raced slow thread start-up)."""
    from utils.prebuilt import single_flight

    deadline = time.time() + 10
    while time.time() < deadline:
        with single_flight._lock:
            entries = list(single_flight._inflight.values())
        # Event.wait parks each joiner on the event's condition (CPython keeps them in _waiters).
        if entries and all(len(e["done"]._cond._waiters) >= waiters for e in entries):
            return
        time.sleep(0.01)
    raise AssertionError(f"{waiters} callers never joined the in-flight call")


def _counting_resolver_run(
    monkeypatch,
    *,
    delay = 0.0,
    hold_for = 0,
):
    calls: list = []

    def _run(cmd, **kwargs):
        calls.append(list(cmd))
        if hold_for and len(calls) == 1:
            _hold_until_joined(hold_for)
        time.sleep(delay)
        payload = {"backends": [{"backend": "auto", "available": True, "resolved_backend": "cuda"}]}
        return type("Result", (), {"returncode": 0, "stdout": json.dumps(payload)})()

    monkeypatch.setattr(upd._flow.subprocess, "run", _run)
    return calls


def _resolver_kwargs(tmp_path, memo, **overrides):
    kwargs = {
        "force_refresh": True,
        "memo": memo,
        "installer_script": lambda: tmp_path / "install.py",
        "log_message": "test resolver failed",
        "mode": ("--resolve-backends", "latest"),
    }
    kwargs.update(overrides)
    return kwargs


def test_concurrent_forced_resolves_share_one_child(monkeypatch, tmp_path):
    calls = _counting_resolver_run(monkeypatch, hold_for = 2)
    memo: dict = {}
    results: list = []
    threads = [
        threading.Thread(
            target = lambda: results.append(
                upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo))
            )
        )
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len(results) == 3 and all(r == results[0] and r for r in results)
    upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo))
    assert len(calls) == 2


def test_concurrent_resolves_with_different_keys_do_not_share(monkeypatch, tmp_path):
    calls = _counting_resolver_run(monkeypatch, delay = 0.2)
    memo: dict = {}
    threads = [
        threading.Thread(
            target = upd._flow.resolve_prebuilt_for_host,
            kwargs = _resolver_kwargs(tmp_path, memo, extra_env = env),
        )
        for env in (None, {"UNSLOTH_ROCM_GFX_REMEMBERED": "gfx1151"})
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 2


def test_a_forced_resolve_reuses_only_within_max_age(monkeypatch, tmp_path):
    calls = _counting_resolver_run(monkeypatch)
    memo: dict = {}
    first = upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo))
    assert len(calls) == 1
    # Forced without max_age: always a fresh child (folder change, install poll, apply).
    upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo))
    assert len(calls) == 2
    # Forced with max_age and a young answer: reused, same payload.
    assert (
        upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo, max_age = 120))
        == first
    )
    assert len(calls) == 2
    # Older than max_age, or from the future (clock moved back): re-resolved.
    memo["at"] -= 121
    upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo, max_age = 120))
    assert len(calls) == 3
    memo["at"] += 3600
    upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo, max_age = 120))
    assert len(calls) == 4
    upd._flow.resolve_prebuilt_for_host(
        **_resolver_kwargs(tmp_path, memo, max_age = 120, extra_args = ("--install-dir", "x"))
    )
    assert len(calls) == 5


def test_concurrent_forced_asset_reads_share_one_fetch(monkeypatch):
    fetched: list = []

    def _fetch(repo, timeout = 5.0):
        fetched.append(repo)
        if len(fetched) == 1:
            _hold_until_joined(1)
        return {"a.tar.gz": 1}

    monkeypatch.setattr(freshness, "_fetch_latest_release_assets", _fetch)
    results: list = []
    threads = [
        threading.Thread(
            target = lambda: results.append(
                freshness.latest_release_assets("unslothai/llama.cpp", force_refresh = True)
            )
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert fetched == ["unslothai/llama.cpp"]
    assert results == [{"a.tar.gz": 1}, {"a.tar.gz": 1}]
    # max_age reuses the young list; a plain forced read fetches again.
    freshness.latest_release_assets("unslothai/llama.cpp", force_refresh = True, max_age = 120)
    assert len(fetched) == 1
    freshness.latest_release_assets("unslothai/llama.cpp", force_refresh = True)
    assert len(fetched) == 2


def test_an_install_during_a_resolve_drops_its_pre_install_answer(monkeypatch, tmp_path):
    release_first = threading.Event()
    first_started = threading.Event()
    calls: list = []

    def _run(cmd, **kwargs):
        calls.append(len(calls))
        n = len(calls)
        if n == 1:
            first_started.set()
            assert release_first.wait(10)
        payload = {"backends": [], "run": n}
        return type("Result", (), {"returncode": 0, "stdout": json.dumps(payload)})()

    monkeypatch.setattr(upd._flow.subprocess, "run", _run)
    memo: dict = {}
    results: dict = {}
    before = threading.Thread(
        target = lambda: results.__setitem__(
            "before", upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo))
        )
    )
    before.start()
    assert first_started.wait(10)
    # The install finishes while that child still runs.
    upd.single_flight.invalidate(memo)
    # A caller after the install does not join the pre-install flight: it runs its own child.
    after = upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo, max_age = 120))
    assert after["run"] == 2 and len(calls) == 2
    release_first.set()
    before.join(10)
    assert not before.is_alive()
    # The pre-install caller still gets its own answer, but it is never stored or reused.
    assert results["before"]["run"] == 1
    assert memo["value"]["run"] == 2
    assert (
        upd._flow.resolve_prebuilt_for_host(**_resolver_kwargs(tmp_path, memo, max_age = 120))["run"]
        == 2
    )
    assert len(calls) == 2


def test_an_install_during_an_asset_read_drops_its_pre_install_sizes(monkeypatch):
    release_first = threading.Event()
    first_started = threading.Event()
    fetched: list = []

    def _fetch(repo, timeout = 5.0):
        fetched.append(repo)
        n = len(fetched)
        if n == 1:
            first_started.set()
            assert release_first.wait(10)
        return {"a.tar.gz": n}

    monkeypatch.setattr(freshness, "_fetch_latest_release_assets", _fetch)
    repo = "unslothai/llama.cpp"
    results: dict = {}
    before = threading.Thread(
        target = lambda: results.__setitem__(
            "before", freshness.latest_release_assets(repo, force_refresh = True)
        )
    )
    before.start()
    assert first_started.wait(10)
    freshness.reset_caches()
    after = freshness.latest_release_assets(repo, force_refresh = True, max_age = 120)
    assert after == {"a.tar.gz": 2} and len(fetched) == 2
    release_first.set()
    before.join(10)
    assert not before.is_alive()
    assert results["before"] == {"a.tar.gz": 1}
    assert freshness._assets_memo[repo][1] == {"a.tar.gz": 2}
    assert freshness.latest_release_assets(repo, force_refresh = True, max_age = 120) == {"a.tar.gz": 2}
    assert len(fetched) == 2


def test_a_re_entrant_same_key_single_flight_call_returns(monkeypatch):
    from utils.prebuilt import single_flight

    out: dict = {}

    def _inner():
        return "inner"

    def _outer():
        return ("outer", single_flight.run(("reentry-test",), _inner))

    worker = threading.Thread(
        target = lambda: out.__setitem__("v", single_flight.run(("reentry-test",), _outer)),
        daemon = True,
    )
    worker.start()
    worker.join(5)
    assert not worker.is_alive(), "re-entrant single_flight.run deadlocked"
    assert out["v"] == ("outer", "inner")
    assert ("reentry-test",) not in single_flight._inflight


def test_the_install_path_invalidates_the_backends_memo():
    import inspect

    source = inspect.getsource(upd._run_llama_phase)
    assert "single_flight.invalidate(_backends_memo)" in source
    assert "_backends_memo.clear()" not in source


# Captured at import, before the autouse fixture stubs it out.
_fetch_latest_release_tag = freshness._fetch_latest_release_tag


def test_the_release_tag_read_keeps_the_same_release_asset_sizes(monkeypatch):
    monkeypatch.setattr(freshness, "_fetch_latest_release_tag", _fetch_latest_release_tag)
    release = {
        "tag_name": "b9600",
        "assets": [{"name": "app-b9600-linux-x64-cpu.tar.gz", "size": 7}],
    }
    monkeypatch.setattr(freshness._flow, "_fetch_newest_published_release", lambda *a, **k: release)
    monkeypatch.setattr(
        freshness,
        "_fetch_latest_release_assets",
        lambda *a, **k: pytest.fail("the asset list must come from the tag read"),
    )
    assert freshness.latest_published_release("unslothai/llama.cpp", force_refresh = True) == "b9600"
    assert freshness.latest_release_assets(
        "unslothai/llama.cpp", force_refresh = True, max_age = 120
    ) == {"app-b9600-linux-x64-cpu.tar.gz": 7}


def _picker_counts(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    monkeypatch.setattr(upd, "_resolve_backends_for_host", _resolve_backends_for_host)
    calls = _counting_resolver_run(monkeypatch)
    fetched: list = []

    def _fetch(repo, timeout = 5.0):
        fetched.append(repo)
        return {"app-b9596-mix-abc-linux-x64-cuda12.tar.gz": 5}

    monkeypatch.setattr(freshness, "_fetch_latest_release_assets", _fetch)
    return calls, fetched


def test_opening_the_picker_after_the_update_check_reuses_its_resolve(monkeypatch, tmp_path):
    calls, fetched = _picker_counts(monkeypatch, tmp_path)
    marker = upd.read_install_marker(upd._find_binary())
    # The page-load forced update check runs the same resolve for an automatic install.
    upd._pending_backend_migration(upd._find_binary(), marker, force_refresh = True)
    assert len(calls) == 1
    forced = upd.get_backend_status(force_refresh = True)
    assert len(calls) == 2 and len(fetched) == 1
    opened = upd.get_backend_status(force_refresh = True, max_age = 120)
    assert len(calls) == 2 and len(fetched) == 1
    assert opened == forced
    # Folder change / apply / poll stay forced.
    upd.get_backend_status(force_refresh = True)
    assert len(calls) == 3 and len(fetched) == 2
    upd._backends_memo["at"] -= upd._BACKEND_STATUS_MAX_AGE_CAP_SECONDS + 1
    freshness._assets_memo["unslothai/llama.cpp"] = (
        freshness._assets_memo["unslothai/llama.cpp"][0]
        - upd._BACKEND_STATUS_MAX_AGE_CAP_SECONDS
        - 1,
        freshness._assets_memo["unslothai/llama.cpp"][1],
    )
    upd.get_backend_status(force_refresh = True, max_age = 10**9)
    assert len(calls) == 4 and len(fetched) == 3


def test_a_finished_install_is_never_answered_from_the_reuse_window(monkeypatch, tmp_path):
    calls, _ = _picker_counts(monkeypatch, tmp_path)
    upd.get_backend_status(force_refresh = True)
    assert len(calls) == 1
    # _run_llama_phase drops both caches after the installer swaps the tree.
    freshness.reset_caches(drop_disk = True)
    upd.single_flight.invalidate(upd._backends_memo)
    upd.get_backend_status(force_refresh = True, max_age = 120)
    assert len(calls) == 2


def test_the_backend_route_passes_the_reuse_window_only_when_asked(monkeypatch):
    import asyncio

    import routes.llama as llama_routes

    seen: list = []

    def _status(**kwargs):
        seen.append(kwargs)
        return {"supported": False, "reason": "not_installed", "job": {}}

    monkeypatch.setattr(llama_routes, "get_backend_status", _status)
    asyncio.run(
        llama_routes.llama_backend_status(
            force_refresh = True, max_age_seconds = None, current_subject = "u"
        )
    )
    asyncio.run(
        llama_routes.llama_backend_status(
            force_refresh = True, max_age_seconds = 120, current_subject = "u"
        )
    )
    assert seen == [
        {"force_refresh": True, "max_age": None},
        {"force_refresh": True, "max_age": 120},
    ]


@pytest.mark.parametrize(
    ("tools", "opt_rocm", "kfd", "expected"),
    [
        ((), (), [], False),
        (("amd-smi",), (), [], True),
        ((), ("amd-smi",), [], True),
        ((), ("rocminfo",), [], True),
        ((), (), ["gfx1201"], True),
        ((), (), None, False),
    ],
)
def test_rocm_detectable_matches_what_the_resolver_accepts(
    monkeypatch, tmp_path, tools, opt_rocm, kfd, expected
):
    for var in ("HIP_PATH", "ROCM_PATH"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setattr(
        amd_hw.shutil, "which", lambda name: f"/usr/bin/{name}" if name in tools else None
    )
    monkeypatch.setattr(
        amd_hw.os,
        "access",
        lambda path, mode: any(path == f"/opt/rocm/bin/{name}" for name in opt_rocm),
    )
    monkeypatch.setattr(amd_hw, "amd_kfd_gpu_gfx_targets", lambda *a, **k: kfd)
    assert amd_hw._rocm_detectable() is expected
