# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading

import pytest

import core.inference.stt_ggml_sidecar as ggml
import core.inference.stt_sidecar as transformers
import routes.inference as ri
import utils.llama_cpp_update as upd
import utils.whisper_cpp_update as wupd


@pytest.fixture
def host(monkeypatch, tmp_path):
    for name in (*wupd._SETUP_SKIP_VARS, "UNSLOTH_SKIP_WHISPER_INSTALL"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.delenv("UNSLOTH_DISABLE_UPDATE_CHECK", raising = False)
    (tmp_path / "whisper-installer.py").write_text("")

    class Host:
        steps: list[str] = []
        fits = True
        transformers_files: set[str] = set()
        ggml_files: set[str] = set()
        download_works = True
        transformers_downloading = False

        def run(self, model = None) -> bool:
            started = wupd.heal_missing_install(model)
            for thread in threading.enumerate():
                if thread.name == "whisper-cpp-heal":
                    thread.join(timeout = 10)
            return started

    h = Host()
    h.steps, h.transformers_files, h.ggml_files = [], set(), set()

    def resolve(**kwargs):
        h.steps.append("resolve")
        return {"prebuilt_available": h.fits}

    def install(phase, set_progress):
        assert phase["pin_release_tag"] is None
        assert not upd._operation_lock.acquire(blocking = False)
        h.steps.append("install")
        return {"message": "Installed"}

    def download(model_id):
        h.steps.append(f"download {model_id}")
        if h.download_works:
            h.ggml_files.add(model_id)

    monkeypatch.setattr(wupd, "_heal_not_before", 0.0)
    monkeypatch.setattr(wupd, "_find_binary", lambda: None)
    monkeypatch.setattr(wupd, "_choice_record", lambda: tmp_path / "choice")
    monkeypatch.setattr(ggml, "_managed_whisper_cpp_dir", lambda: tmp_path / "whisper.cpp")
    monkeypatch.setattr(wupd, "_installer_script", lambda: tmp_path / "whisper-installer.py")
    monkeypatch.setattr(wupd, "latest_published_release", lambda *a, **k: "v1.9.6-unsloth.22")
    monkeypatch.setattr(wupd, "latest_release_assets", lambda *a, **k: None)
    monkeypatch.setattr(wupd, "_resolve_prebuilt_for_host", resolve)
    monkeypatch.setattr(wupd, "run_first_install_phase", install)
    monkeypatch.setattr(transformers, "is_model_downloaded", lambda m: m in h.transformers_files)
    monkeypatch.setattr(
        transformers, "download_status", lambda: {"downloading": h.transformers_downloading}
    )
    monkeypatch.setattr(ggml, "_cached_model_path", lambda m: m if m in h.ggml_files else None)
    monkeypatch.setattr(ggml, "start_model_download", download)
    monkeypatch.setattr(ggml, "download_status", lambda: {"downloading": False})
    return h


def test_a_missing_whisper_is_installed_and_the_lock_released(host):
    assert host.run() is True
    assert host.steps == ["resolve", "install"]
    assert upd._operation_lock.acquire(blocking = False)
    upd._operation_lock.release()


def test_no_partner_yet_is_tried_again_later_not_on_every_poll(host, monkeypatch):
    host.fits = False
    assert host.run() is True
    assert host.run() is False
    assert host.steps == ["resolve"]
    host.fits = True
    monkeypatch.setattr(wupd, "_heal_not_before", 0.0)
    host.run()
    assert host.steps == ["resolve", "resolve", "install"]


def test_the_model_in_use_is_there_before_the_engine_takes_over(host):
    host.transformers_files = {"small"}
    host.run()
    assert host.steps == []
    host.run("small")
    assert host.steps == ["resolve", "download small", "install"]


def test_every_model_only_transformers_has_is_fetched_the_one_in_use_first(host):
    host.transformers_files = {"small", "tiny", "base"}
    host.ggml_files = {"base"}
    host.run("small")
    assert host.steps == ["resolve", "download small", "download tiny", "install"]


def test_a_failed_model_download_keeps_transformers(host):
    host.transformers_files, host.download_works = {"small"}, False
    host.run("small")
    assert host.steps == ["resolve", "download small"]


@pytest.mark.parametrize("model", [None, "small"])
def test_a_running_transformers_download_is_not_stranded(host, model):
    host.transformers_downloading = True
    host.run(model)
    assert host.steps == []
    host.transformers_downloading, host.transformers_files = False, {"small"}
    host.run()
    assert host.steps == []
    host.run("small")
    assert host.steps == ["resolve", "download small", "install"]


@pytest.mark.parametrize("model", [None, "small"])
@pytest.mark.parametrize("finished", [True, False])
def test_a_transformers_download_during_the_lookup_is_not_stranded(
    host, monkeypatch, model, finished
):
    acquire = upd._operation_lock.acquire

    class Lock:
        def acquire(self, blocking = True):
            host.transformers_downloading = not finished
            host.transformers_files = {"small"} if finished else set()
            return acquire(blocking = blocking)

        locked, release = upd._operation_lock.locked, upd._operation_lock.release

    monkeypatch.setattr(upd, "_operation_lock", Lock())
    host.run(model)
    assert host.steps == ["resolve"]
    assert wupd._heal_not_before == 0.0


def test_a_running_update_is_left_alone(host):
    with upd._operation_lock:
        assert [host.run() for _ in range(3)] == [False] * 3
    assert host.steps == []
    host.run()
    assert host.steps == ["resolve", "install"]


def test_an_update_that_starts_during_the_lookup_is_left_alone(host, monkeypatch):
    resolve = wupd._resolve_prebuilt_for_host

    def update_starts(**kwargs):
        assert upd._operation_lock.acquire(blocking = False)
        return resolve(**kwargs)

    monkeypatch.setattr(wupd, "_resolve_prebuilt_for_host", update_starts)
    try:
        host.run()
    finally:
        upd._operation_lock.release()
    assert host.steps == ["resolve"]
    monkeypatch.setattr(wupd, "_resolve_prebuilt_for_host", resolve)
    host.run()
    assert host.steps[-1] == "install"


@pytest.mark.parametrize("reason", ["present", "declined", "checks_off", "foreign_folder"])
def test_nothing_happens_when_whisper_is_there_or_not_wanted(host, monkeypatch, tmp_path, reason):
    if reason == "present":
        monkeypatch.setattr(wupd, "_find_binary", lambda: "whisper-server")
    elif reason == "declined":
        (tmp_path / "choice").write_text("skipped")
    elif reason == "checks_off":
        monkeypatch.setenv("UNSLOTH_DISABLE_UPDATE_CHECK", "1")
    else:
        (tmp_path / "whisper.cpp").mkdir()
        (tmp_path / "whisper.cpp" / "mine").write_text("")
    host.run()
    assert host.steps == []


def test_a_request_moved_to_transformers_starts_the_healing(monkeypatch):
    asked: list = []
    monkeypatch.setattr(wupd, "heal_missing_install", asked.append)
    monkeypatch.setattr(ggml, "runtime_inference_failure", lambda: None)
    ri._prepare_runtime_fallback_checkpoint("gguf", "gguf", "small")
    ri._prepare_runtime_fallback_checkpoint("transformers", "transformers", "small")
    assert asked == []
    ri._prepare_runtime_fallback_checkpoint("gguf", "transformers", "tiny")
    assert asked == ["tiny"]
