# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fake lemond child is a shell script, so these NPU lifecycle tests run on POSIX only."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from core.inference import flm_files as ff
from core.inference import npu_backend as nb
from core.inference.lemonade_server import LemonadeServer, LemonadeUnavailable

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "shell-script lemond stand-in")

_FAKE = Path(__file__).parent / "fixtures" / "fake_lemond.py"


def _binary(tmp_path: Path) -> Path:
    binary = tmp_path / "bin" / "lemond"
    binary.parent.mkdir(parents = True)
    binary.write_text(
        textwrap.dedent(
            f"""\
            #!/bin/sh
            exec "{sys.executable}" "{_FAKE}" "$@"
            """
        ),
        encoding = "utf-8",
    )
    binary.chmod(0o755)
    return binary


class _Installer:
    def __init__(self, binary: Path) -> None:
        self.binary = binary
        self.installs = 0

    def installed_lemond(self, root):
        return self.binary

    def install(
        self,
        root,
        cancel = None,
    ):
        self.installs += 1
        return self.binary


@pytest.fixture
def npu(tmp_path, monkeypatch):
    installer = _Installer(_binary(tmp_path))
    monkeypatch.setattr(nb, "_installer_module", lambda: installer)
    monkeypatch.setattr(
        nb,
        "detect_amd_npu",
        lambda: {"present": True, "supported": True, "family": "XDNA2", "name": "NPU Strix Halo"},
    )
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    backend.installer = installer
    yield backend
    backend.shutdown()


def _requests(backend) -> list[dict]:
    path = backend.root / "cache" / "requests.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _wait_until(condition, tries: int = 300) -> None:
    """Poll a condition a test thread brings about. Counts polls: no clock in the assertion."""
    for _ in range(tries):
        if condition():
            return
        time.sleep(0.05)
    pytest.fail("the condition never held")


def _returns_promptly(call, within: float = 30.0) -> None:
    """Run ``call`` on a thread and require it back well inside the 60 s stall it must cut short."""
    import threading

    thread = threading.Thread(target = call, daemon = True)
    thread.start()
    thread.join(timeout = within)
    assert not thread.is_alive(), f"{call} waited out the stall"


def test_enable_installs_starts_and_validates(npu):
    status = npu.enable()
    assert status["state"] == "ready"
    assert status["runtime_running"] is True
    assert status["validation"]["ready"] is True
    assert npu.installer.installs == 1
    assert [r["body"] for r in _requests(npu) if r["path"] == "/v1/install"] == [
        {"recipe": "flm", "backend": "npu", "stream": False}
    ]


def test_config_is_private_and_quiet(npu):
    npu.enable()
    config = json.loads((npu.root / "config" / "config.json").read_text())
    assert config["broadcast"] is False
    assert config["auto_check_model_updates"] is False
    assert config["host"] == "127.0.0.1"
    assert config["models_dir"] == str(npu.root / "cache" / "models")
    assert config["flm"]["prefer_system"] is False


def test_validation_failure_names_the_fix(npu, monkeypatch):
    monkeypatch.setenv(
        "FAKE_FLM_VALIDATE", '{"ready": false, "memlock_ok": false, "all_fw_ok": true}'
    )
    with pytest.raises(nb.NpuError, match = "locked-memory limit"):
        npu.enable()
    status = npu.status()
    assert status["state"] == "failed"
    assert "memlock" in status["error"]


def test_unsupported_npu_is_refused_before_any_download(tmp_path, monkeypatch):
    installer = _Installer(_binary(tmp_path))
    monkeypatch.setattr(nb, "_installer_module", lambda: installer)
    monkeypatch.setattr(
        nb, "detect_amd_npu", lambda: {"present": True, "supported": False, "family": "XDNA1"}
    )
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    with pytest.raises(nb.NpuError, match = "XDNA 2"):
        backend.enable()
    assert installer.installs == 0


@pytest.mark.parametrize("call", ["enable", "catalog"])
def test_an_npu_left_off_is_refused_with_the_flag_named(tmp_path, monkeypatch, call):
    # catalog: a runtime enabled before the flag went off must not start again.
    installer = _Installer(_binary(tmp_path))
    monkeypatch.setattr(nb, "_installer_module", lambda: installer)
    monkeypatch.setattr(
        nb,
        "detect_amd_npu",
        lambda: {"present": True, "enabled": False, "supported": False, "family": "XDNA2"},
    )
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    with pytest.raises(nb.NpuError, match = "UNSLOTH_STUDIO_ENABLE_NPU. Unset it"):
        getattr(backend, call)()
    assert installer.installs == 0
    assert backend.status()["supported"] is False


def test_catalog_keeps_flm_chat_models_only(npu):
    npu.enable()
    ids = [model.id for model in npu.catalog()]
    assert ids == sorted(
        ["gemma3-4b-FLM", "qwen3-0.6b-FLM", "qwen3-it-4b-FLM", "qwen3.8-mtp-27b-FLM"]
    )
    by_id = {model.id: model for model in npu.catalog()}
    assert by_id["gemma3-4b-FLM"].vision and not by_id["gemma3-4b-FLM"].tools
    assert by_id["qwen3-it-4b-FLM"].tools
    assert by_id["qwen3-0.6b-FLM"].reasoning
    assert by_id["qwen3-0.6b-FLM"].model_path == "lemonade:qwen3-0.6b-FLM"


def test_catalog_rows_name_their_model_card_repo(npu):
    npu.enable()
    (npu._flm_binary().parent / "model_list.json").write_text(
        json.dumps(
            {
                "model_path": "models",
                "models": {
                    "qwen3": {
                        "0.6b": {
                            "name": "Qwen3-0.6B-NPU2",
                            "url": "https://huggingface.co/FastFlowLM/Qwen3-0.6B-NPU2/resolve/v2",
                        }
                    }
                },
            }
        )
    )
    by_id = {model.id: model.to_json() for model in npu.catalog()}
    assert by_id["qwen3-0.6b-FLM"]["hf_repo"] == "FastFlowLM/Qwen3-0.6B-NPU2"
    assert by_id["qwen3-0.6b-FLM"]["hf_revision"] == "v2"
    assert by_id["gemma3-4b-FLM"]["hf_repo"] is None
    assert by_id["gemma3-4b-FLM"]["hf_revision"] is None


def test_download_relays_progress_then_completes(npu):
    npu.enable()
    events = list(npu.download("qwen3-0.6b-FLM"))
    assert events[0]["percent"] == 40
    assert events[-1]["event"] == "complete"
    assert {m.id: m.downloaded for m in npu.catalog()}["qwen3-0.6b-FLM"] is True


@pytest.mark.parametrize("delete_fails", [False, True])
def test_a_pull_clears_what_an_interrupted_one_left(npu, monkeypatch, delete_fails):
    # FastFlowLM would skip the partial file as complete and report the model downloaded.
    if delete_fails:
        monkeypatch.setenv("FAKE_LEMOND_DELETE_FAILS", "1")
    npu.enable()
    assert list(npu.download("qwen3-0.6b-FLM"))[-1]["event"] == "complete"
    paths = [r["path"] for r in _requests(npu) if r["path"] in ("/v1/delete", "/v1/pull")]
    assert paths == ["/v1/delete", "/v1/pull"]


def test_pulling_a_downloaded_model_keeps_its_files(npu, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM"]')
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    assert "/v1/delete" not in [r["path"] for r in _requests(npu)]


@pytest.fixture
def flm_manifest(npu, monkeypatch):
    """FastFlowLM's file list for qwen3:0.6b, pointing at a local server, next to the fake flm."""
    from .test_flm_files import CONFIG, WEIGHTS, _Files

    monkeypatch.setattr(ff, "_RETRY_DELAY_SECONDS", 0.0)
    server = _Files()
    npu.enable()
    bin_dir = npu._flm_binary().parent
    (bin_dir / "model_list.json").write_text(
        json.dumps(
            {
                "model_path": "models",
                "models": {
                    "qwen3": {
                        "0.6b": {
                            "name": "Qwen3-0.6B-NPU2",
                            "url": server.url,
                            "files": ["config.json", "model.q4nx"],
                        }
                    }
                },
            }
        )
    )
    blob = hashlib.sha1(f"blob {len(CONFIG)}\0".encode() + CONFIG).hexdigest()
    (bin_dir / "model_info.json").write_text(
        json.dumps(
            {
                "qwen3:0.6b": [
                    {"path": "config.json", "size": len(CONFIG), "oid": blob},
                    {
                        "path": "model.q4nx",
                        "size": len(WEIGHTS),
                        "oid": "unused",
                        "lfs": {"oid": hashlib.sha256(WEIGHTS).hexdigest()},
                    },
                ]
            }
        )
    )
    yield server
    server.server.shutdown()
    server.server.server_close()


def test_studio_downloads_the_files_and_lemond_only_registers_them(npu, flm_manifest):
    from .test_flm_files import WEIGHTS

    events = list(npu.download("qwen3-0.6b-FLM"))
    folder = npu.root / "flm" / "models" / "Qwen3-0.6B-NPU2"
    assert (folder / "model.q4nx").read_bytes() == WEIGHTS
    percents = [event["percent"] for event in events]
    assert percents == sorted(percents) and percents[-1] == 100
    assert events[-1] == {"event": "complete", "model": "qwen3-0.6b-FLM", "percent": 100}
    assert events[-2] == {"event": "finishing", "percent": 99}
    pulls = [r for r in _requests(npu) if r["path"] in ("/v1/delete", "/v1/pull")]
    assert pulls == [
        {
            "path": "/v1/pull",
            "body": {"model_name": "qwen3-0.6b-FLM", "stream": True, "do_not_upgrade": True},
        }
    ]
    assert {m.id: m.downloaded for m in npu.catalog()}["qwen3-0.6b-FLM"] is True


def test_a_cancelled_download_keeps_its_partial_and_never_registers(npu, flm_manifest):
    import threading

    from .test_flm_files import CONFIG

    cancel = threading.Event()
    with pytest.raises(nb.NpuDownloadCancelled, match = "was cancelled"):
        for event in npu.download("qwen3-0.6b-FLM", cancel = cancel):
            # Once the weights have bytes on disk: a cancel before the first byte leaves no partial.
            if event.get("file") == "model.q4nx" and event["bytes_downloaded"] > len(CONFIG):
                cancel.set()
    folder = npu.root / "flm" / "models" / "Qwen3-0.6B-NPU2"
    assert (folder / "model.q4nx.partial").stat().st_size > 0
    assert not any(r["path"] == "/v1/pull" for r in _requests(npu))
    assert {m.id: m.resume_percent for m in npu.catalog()}["qwen3-0.6b-FLM"] > 0
    assert (folder / "config.json").read_bytes() == CONFIG


def test_the_catalog_offers_to_resume_an_interrupted_download(npu, flm_manifest):
    flm_manifest.cut_after = [None, 1 << 20] + [0] * 10
    with pytest.raises(nb.NpuError, match = "model.q4nx failed"):
        list(npu.download("qwen3-0.6b-FLM"))
    by_id = {m.id: m for m in npu.catalog()}
    assert by_id["qwen3-0.6b-FLM"].resume_percent == 33
    assert by_id["gemma3-4b-FLM"].resume_percent is None
    flm_manifest.cut_after = []
    assert list(npu.download("qwen3-0.6b-FLM"))[-1]["event"] == "complete"
    assert flm_manifest.ranges[-1] == f"bytes={1 << 20}-"
    assert {m.id: m.resume_percent for m in npu.catalog()}["qwen3-0.6b-FLM"] is None


@pytest.mark.parametrize(
    "pull, message", [("truncated", "ended before it completed"), ("error", "disk full")]
)
def test_a_download_without_lemonds_complete_event_fails(npu, monkeypatch, pull, message):
    monkeypatch.setenv("FAKE_LEMOND_PULL", pull)
    npu.enable()
    with pytest.raises(nb.NpuError, match = message):
        list(npu.download("qwen3-0.6b-FLM"))
    assert {m.id: m.downloaded for m in npu.catalog()}["qwen3-0.6b-FLM"] is False


def test_the_validator_is_tracked_while_it_runs(npu, monkeypatch):
    adopted: list[int] = []
    forgotten: list[int] = []
    monkeypatch.setattr(nb, "adopt_pid", adopted.append)
    monkeypatch.setattr(nb, "forget_pid", forgotten.append)
    npu.enable()
    assert len(adopted) == 1 and forgotten == adopted


def test_load_requires_a_download(npu):
    npu.enable()
    with pytest.raises(nb.NpuError, match = "not downloaded"):
        npu.load("qwen3-0.6b-FLM")
    assert not npu.is_loaded


def test_load_reports_the_context_lemond_started_with(npu, monkeypatch):
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    assert npu.is_loaded
    assert npu.loaded_context_length == nb.DEFAULT_CONTEXT_LENGTH
    load = [r["body"] for r in _requests(npu) if r["path"] == "/v1/load"][-1]
    assert load == {"model_name": "qwen3-0.6b-FLM", "ctx_size": 8192, "save_options": False}

    npu.load("qwen3-0.6b-FLM", 100_000)
    assert npu.loaded_context_length == 32768
    upstream = npu.upstream()
    assert upstream.model == "qwen3-0.6b-FLM"
    assert upstream.public_model == "lemonade:qwen3-0.6b-FLM"
    assert upstream.base_url.startswith("http://127.0.0.1:")
    assert upstream.api_key


def test_qwen38_is_held_to_its_engine_limit_not_its_checkpoint_metadata(npu, monkeypatch):
    # Checkpoint metadata is 262k; since FastFlowLM 1.0.13 the engine stops at 16377 (#19066).
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3.8-mtp-27b-FLM"]')
    npu.enable()
    by_id = {model.id: model for model in npu.catalog()}
    assert by_id["qwen3.8-mtp-27b-FLM"].max_context_length == 16377
    assert by_id["qwen3-0.6b-FLM"].max_context_length == 32768

    npu.load("qwen3.8-mtp-27b-FLM", 262144)
    load = [r["body"] for r in _requests(npu) if r["path"] == "/v1/load"][-1]
    assert load["ctx_size"] == 16377
    assert npu.loaded_context_length == 16377
    assert npu.resident().requested_context_length == 262144


@pytest.mark.parametrize(
    "reported, expected",
    [(262144, 16377), (8192, 8192), (4096, 4096), (None, 16377), (0, 16377)],
)
def test_a_runtime_limit_caps_whatever_lemond_reports(reported, expected):
    assert nb._max_context_length("qwen3.8-mtp:27b", reported) == expected
    assert nb._max_context_length("qwen3.8-dflash2:27b", reported) == expected
    assert nb._max_context_length("unlisted:tag", reported) == (reported or None)


def test_the_resident_reports_what_its_load_asked_for(npu):
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    assert npu.resident().context_length == nb.DEFAULT_CONTEXT_LENGTH
    assert npu.resident().requested_context_length is None
    npu.load("qwen3-0.6b-FLM", 16384)
    assert npu.resident().requested_context_length == 16384


def test_a_reader_racing_an_unload_does_not_crash(npu):
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    server = npu._server
    alive = server.is_alive

    def _unloaded_meanwhile():
        npu._loaded = None
        return alive()

    server.is_alive = _unloaded_meanwhile
    try:
        assert npu.loaded_model.id == "qwen3-0.6b-FLM"
        assert npu.loaded_model is None
    finally:
        del server.is_alive


def test_a_catalog_error_body_is_an_error_not_an_empty_catalog(npu, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_MODELS_FAILS", "1")
    npu.enable()
    with pytest.raises(nb.NpuError, match = "catalog unavailable"):
        npu.catalog()


def _restarted(npu) -> nb.LemonadeNpuBackend:
    npu.enable()
    npu.shutdown()
    restarted = nb.LemonadeNpuBackend(root = npu.root)
    assert restarted.status()["ready"] is True
    return restarted


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX execute bit")
def test_a_lemond_that_cannot_be_spawned_is_an_npu_error(npu):
    restarted = _restarted(npu)
    lemond = npu.installer.binary
    lemond.chmod(0o644)
    try:
        with pytest.raises(
            nb.NpuError, match = "The NPU runtime could not start .*Permission denied"
        ):
            restarted.catalog()
    finally:
        lemond.chmod(0o755)
        restarted.shutdown()


def test_a_lemond_that_stops_answering_is_an_npu_error(npu, monkeypatch):
    npu.enable()

    def gone(self, method, path, **kwargs):
        raise LemonadeUnavailable(f"Lemonade request {path} failed: Connection refused")

    monkeypatch.setattr(LemonadeServer, "request", gone)
    with pytest.raises(nb.NpuError, match = "Listing NPU models failed: .*Connection refused"):
        npu.catalog()


def _raising(error: Exception):
    def start(self, timeout = 60.0):
        raise error

    return start


def _exited(returncode: int) -> LemonadeUnavailable:
    error = LemonadeUnavailable("Lemonade did not start. Last output:\n")
    error.returncode = returncode
    return error


@pytest.mark.parametrize(
    "error",
    [
        OSError(22, "An Application Control policy has blocked this file", None, 4551),
        _exited(0xC0E90002),
    ],
)
def test_a_windows_code_integrity_block_names_its_fix(npu, monkeypatch, error):
    restarted = _restarted(npu)

    monkeypatch.setattr(LemonadeServer, "start", _raising(error))
    with pytest.raises(
        nb.NpuError, match = "Windows blocked part of the local model runtime"
    ) as caught:
        restarted.catalog()
    assert "Smart App Control" in str(caught.value)
    assert str(npu.installer.binary.parent) in str(caught.value)
    restarted.shutdown()


def test_a_fail_fast_exit_alone_is_a_crash_not_a_policy_block(npu, monkeypatch):
    restarted = _restarted(npu)
    crashed = _exited(0xC0000602)
    monkeypatch.setattr(LemonadeServer, "start", _raising(crashed))
    with pytest.raises(nb.NpuError, match = "lemond exited with status") as caught:
        restarted.catalog()
    assert "Smart App Control" not in str(caught.value)

    for output in (
        "This program was blocked by Smart App Control",
        # The status in the output too: the classifier matches it before the policy wording.
        "exit 0xC0000602: This program was blocked by Smart App Control",
    ):
        refused = LemonadeUnavailable(f"Lemonade did not start. Last output:\n{output}")
        refused.returncode = 0xC0000602
        monkeypatch.setattr(LemonadeServer, "start", _raising(refused))
        with pytest.raises(nb.NpuError, match = "Smart App Control has no per-application exception"):
            restarted.catalog()
    restarted.shutdown()


def test_unload_then_delete(npu):
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    with pytest.raises(nb.NpuError, match = "Unload"):
        npu.delete("qwen3-0.6b-FLM")
    assert npu.unload() == "lemonade:qwen3-0.6b-FLM"
    assert not npu.is_loaded
    assert npu.unload() is None
    npu.delete("qwen3-0.6b-FLM")
    assert {m.id: m.downloaded for m in npu.catalog()}["qwen3-0.6b-FLM"] is False


@pytest.mark.parametrize("failure", ["1", "200"])
def test_a_rejected_unload_stops_lemond(npu, monkeypatch, failure):
    monkeypatch.setenv("FAKE_LEMOND_UNLOAD_FAILS", failure)
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM"]')
    npu.enable()
    npu.load("qwen3-0.6b-FLM")
    process = npu._server._process
    assert npu.unload() == "lemonade:qwen3-0.6b-FLM"
    assert process.poll() is not None
    assert not npu.is_loaded
    npu.load("qwen3-0.6b-FLM")
    assert npu.is_loaded


@pytest.mark.parametrize("stop", ["cancel_load", "shutdown"])
def test_a_slow_load_can_be_stopped(npu, monkeypatch, stop):
    import threading

    monkeypatch.setenv("FAKE_LEMOND_LOAD_SECONDS", "60")
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    errors: list[BaseException] = []

    def _load():
        try:
            npu.load("qwen3-0.6b-FLM")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target = _load)
    thread.start()
    _wait_until(lambda: any(r["path"] == "/v1/load" for r in _requests(npu)))
    assert npu.cancel_load("other-FLM") is False
    if stop == "cancel_load":
        _returns_promptly(lambda: npu.cancel_load("qwen3-0.6b-FLM"))
    else:
        _returns_promptly(npu.shutdown)
    thread.join(timeout = 30)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], nb.NpuLoadCancelled)
    assert not npu.is_loaded
    assert npu.loading_model is None


@pytest.mark.parametrize("phase", ["download", "installing_flm", "validating"])
def test_shutdown_does_not_wait_for_enable(npu, monkeypatch, phase):
    import threading

    if phase == "download":
        original = npu.installer.install

        def _slow_download(root, cancel = None):
            assert cancel is not None and cancel.wait(60)
            raise RuntimeError("Lemonade download cancelled.")

        npu.installer.install = _slow_download
    elif phase == "installing_flm":
        monkeypatch.setenv("FAKE_LEMOND_INSTALL_SECONDS", "60")
    else:
        monkeypatch.setenv("FAKE_FLM_VALIDATE_SECONDS", "60")
    errors: list[BaseException] = []

    def _enable():
        try:
            npu.enable()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target = _enable)
    thread.start()
    target = "installing" if phase == "download" else phase
    _wait_until(
        lambda: npu.status()["state"] == target
        and (phase != "validating" or npu._validate_process is not None)
    )
    _returns_promptly(npu.shutdown)
    thread.join(timeout = 30)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], nb.NpuError)
    assert npu.status()["runtime_running"] is False
    assert npu.status()["ready"] is False
    if phase == "download":
        npu.installer.install = original


def test_readiness_survives_a_restart_only_after_validation(npu, monkeypatch):
    npu.enable()
    assert npu.status()["ready"] is True
    npu.shutdown()
    restarted = nb.LemonadeNpuBackend(root = npu.root)
    assert restarted.status()["state"] == "idle"
    assert restarted.status()["ready"] is True

    monkeypatch.setenv("FAKE_FLM_VALIDATE", '{"ready": false, "memlock_ok": false}')
    with pytest.raises(nb.NpuError):
        restarted.enable()
    restarted.shutdown()
    assert nb.LemonadeNpuBackend(root = npu.root).status()["ready"] is False


class _PinsMoved(_Installer):
    def __init__(self, binary: Path) -> None:
        super().__init__(binary)
        self.current = False

    def installed_lemond(self, root):
        return self.binary if self.current else None

    def install(
        self,
        root,
        cancel = None,
    ):
        self.current = True
        return super().install(root, cancel = cancel)


def _move_the_pins(npu, monkeypatch) -> nb.LemonadeNpuBackend:
    """Enable, then restart as a Studio update would, with the runtime's pins moved."""
    npu.enable()
    npu.shutdown()
    moved = _PinsMoved(npu.installer.binary)
    monkeypatch.setattr(nb, "_installer_module", lambda: moved)
    restarted = nb.LemonadeNpuBackend(root = npu.root)
    restarted.installer = moved
    return restarted


def test_an_enabled_npu_upgrades_on_first_use_after_the_pins_move(npu, monkeypatch):
    restarted = _move_the_pins(npu, monkeypatch)
    try:
        status = restarted.status()
        assert status["ready"] is True and status["runtime_installed"] is True
        installs_before = len([r for r in _requests(restarted) if r["path"] == "/v1/install"])
        assert [model.id for model in restarted.catalog()]
        assert restarted.installer.installs == 1
        installs = [r for r in _requests(restarted) if r["path"] == "/v1/install"]
        assert len(installs) == installs_before + 1
        assert restarted.status()["ready"] is True
        restarted.catalog()
        assert restarted.installer.installs == 1
    finally:
        restarted.shutdown()
    again = nb.LemonadeNpuBackend(root = npu.root)
    assert again.status()["ready"] is True


def test_the_status_names_the_installed_runtime_versions(npu, monkeypatch):
    monkeypatch.setenv("FAKE_FLM_VERSION", "v1.0.7")
    npu.installer.installed_version = lambda lemond: "2026.41.1"
    real, runs = npu._flm_version, []
    monkeypatch.setattr(npu, "_flm_version", lambda *args: runs.append(1) or real(*args))
    npu.enable()
    assert npu.status()["versions"] == {"lemonade": "2026.41.1", "fastflowlm": "1.0.7"}
    npu.status()
    # The post-install check, then one status read: an unchanged flm binary is not rerun.
    assert len(runs) == 2


def test_a_pending_upgrade_reports_the_versions_it_replaces_until_first_use(npu, monkeypatch):
    monkeypatch.setenv("FAKE_FLM_VERSION", "1.0.3")
    restarted = _move_the_pins(npu, monkeypatch)
    restarted.installer.installed_version = lambda lemond: (
        "2026.41.1" if restarted.installer.current else "11.9.0"
    )
    try:
        assert restarted.status()["versions"] == {"lemonade": "11.9.0", "fastflowlm": "1.0.3"}
        monkeypatch.setenv("FAKE_FLM_VERSION", "1.0.7")
        restarted.catalog()
        assert restarted.status()["versions"] == {"lemonade": "2026.41.1", "fastflowlm": "1.0.7"}
    finally:
        restarted.shutdown()


def _enable_in_background(npu):
    import threading

    thread = threading.Thread(target = npu.enable, daemon = True)
    thread.start()
    return thread


def test_enable_waits_for_a_version_probe_already_running(npu, monkeypatch):
    import threading

    monkeypatch.setenv("FAKE_LEMOND_INSTALL_SECONDS", "3")
    npu.enable()
    npu._flm_version_cache = None
    probing, release, state_at_probe_end = threading.Event(), threading.Event(), []
    real = npu._flm_version

    def slow_probe(*args):
        if threading.current_thread().name == "status-reader":
            probing.set()
            release.wait(30)
            state_at_probe_end.append(npu._state)
        return real(*args)

    monkeypatch.setattr(npu, "_flm_version", slow_probe)
    reader = threading.Thread(target = npu.status, name = "status-reader", daemon = True)
    reader.start()
    assert probing.wait(30)
    enabling = _enable_in_background(npu)
    # Without the lock, Enable reaches the FastFlowLM install within these polls.
    for _ in range(40):
        if npu._state != "ready":
            break
        time.sleep(0.05)
    release.set()
    reader.join(30)
    enabling.join(60)
    assert state_at_probe_end == ["ready"]
    assert npu.status()["state"] == "ready"


def test_a_status_read_during_enable_runs_no_probe_and_keeps_the_last_versions(npu, monkeypatch):
    import threading

    monkeypatch.setenv("FAKE_FLM_VERSION", "1.0.7")
    monkeypatch.setenv("FAKE_LEMOND_INSTALL_SECONDS", "3")
    npu.installer.installed_version = lambda lemond: "11.9.0"
    npu.enable()
    assert npu.status()["versions"] == {"lemonade": "11.9.0", "fastflowlm": "1.0.7"}
    npu._flm_version_cache = None
    real, probes = npu._flm_version, []

    def counted(*args):
        probes.append(threading.current_thread().name)
        return real(*args)

    monkeypatch.setattr(npu, "_flm_version", counted)
    enabling = _enable_in_background(npu)
    _wait_until(lambda: npu._state == "installing_flm")
    status = npu.status()
    assert status["state"] == "installing_flm"
    assert status["versions"] == {"lemonade": "11.9.0", "fastflowlm": "1.0.7"}
    assert threading.current_thread().name not in probes
    enabling.join(60)
    assert npu.status()["state"] == "ready"


def test_an_upgrade_that_fails_validation_asks_to_try_again(npu, monkeypatch):
    restarted = _move_the_pins(npu, monkeypatch)
    try:
        monkeypatch.setenv("FAKE_FLM_VALIDATE", '{"ready": false, "all_fw_ok": false}')
        with pytest.raises(nb.NpuError, match = "firmware"):
            restarted.catalog()
        status = restarted.status()
        assert status["state"] == "failed" and status["ready"] is False
    finally:
        restarted.shutdown()


def test_a_runtime_never_enabled_is_not_installed_behind_the_owners_back(tmp_path, monkeypatch):
    installer = _PinsMoved(_binary(tmp_path))
    monkeypatch.setattr(nb, "_installer_module", lambda: installer)
    monkeypatch.setattr(
        nb, "detect_amd_npu", lambda: {"present": True, "supported": True, "family": "XDNA2"}
    )
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    assert backend.status()["ready"] is False
    assert backend.status()["runtime_installed"] is False
    with pytest.raises(nb.NpuError, match = "Enable it first"):
        backend.catalog()
    assert installer.installs == 0


@pytest.mark.parametrize("installed, ok", [("1.0.7", True), ("1.0.3", False)])
def test_an_update_lemond_could_not_download_is_not_recorded_as_done(
    npu, monkeypatch, installed, ok
):
    npu.installer.load_pins = lambda: {"fastflowlm": {"version": "v1.0.7"}}
    monkeypatch.setenv("FAKE_FLM_VERSION", installed)
    if ok:
        assert npu.enable()["ready"] is True
        return
    with pytest.raises(nb.NpuError, match = r"v1\.0\.7 failed; v1\.0\.3 is still installed"):
        npu.enable()
    assert npu.status()["state"] == "failed"
    assert nb.LemonadeNpuBackend(root = npu.root).status()["ready"] is False


def test_a_marker_without_an_install_path_does_not_start_an_upgrade(tmp_path, monkeypatch):
    installer = _PinsMoved(_binary(tmp_path))
    monkeypatch.setattr(nb, "_installer_module", lambda: installer)
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    backend.root.mkdir(parents = True)
    (backend.root / "npu_validated.json").write_text('{"lemond": false}', encoding = "utf-8")
    assert backend._upgrade_pending(None) is False


def test_a_failed_replacement_leaves_nothing_on_the_npu(npu, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM", "gemma3-4b-FLM"]')
    monkeypatch.setenv("FAKE_LEMOND_LOAD_FAILS_FOR", "gemma3-4b-FLM")
    npu.enable()
    npu.load("qwen3-0.6b-FLM")
    process = npu._server._process
    with pytest.raises(nb.NpuError, match = "flm failed to start"):
        npu.load("gemma3-4b-FLM")
    assert not npu.is_loaded
    assert process.poll() is not None
    npu.load("qwen3-0.6b-FLM")
    assert npu.is_loaded


def test_a_load_refused_before_touching_the_npu_keeps_the_resident(npu):
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    with pytest.raises(nb.NpuError, match = "not downloaded"):
        npu.load("gemma3-4b-FLM")
    assert npu.loaded_model.id == "qwen3-0.6b-FLM"


def test_a_cancel_during_the_final_health_check_wins(npu, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM"]')
    npu.enable()
    resident_context = npu._resident_context

    def _cancelled_meanwhile(server, model_id):
        ctx = resident_context(server, model_id)
        assert npu.cancel_load(model_id) is True
        return ctx

    npu._resident_context = _cancelled_meanwhile
    with pytest.raises(nb.NpuLoadCancelled):
        npu.load("qwen3-0.6b-FLM")
    assert npu._loaded is None
    assert npu.loading_model is None
    del npu._resident_context
    npu.load("qwen3-0.6b-FLM")
    assert npu.cancel_load("qwen3-0.6b-FLM") is False
    assert npu.is_loaded


def test_a_cancel_landing_as_the_load_starts_is_kept(npu, monkeypatch):
    import threading

    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM"]')
    npu.enable()
    event = npu._load_cancelled
    results: list[bool] = []

    class _CancelledAsTheLoadStarts:
        def clear(self):
            thread = threading.Thread(
                target = lambda: results.append(npu.cancel_load("qwen3-0.6b-FLM"))
            )
            thread.start()
            thread.join(timeout = 0.5)
            event.clear()

        def __getattr__(self, name):
            return getattr(event, name)

    npu._load_cancelled = _CancelledAsTheLoadStarts()
    with pytest.raises(nb.NpuLoadCancelled):
        npu.load("qwen3-0.6b-FLM")
    assert results == [True]
    assert npu._loaded is None


def test_a_refused_delete_is_reported(npu, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_DELETE_FAILS", "1")
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    with pytest.raises(nb.NpuError, match = "file in use"):
        npu.delete("qwen3-0.6b-FLM")
    assert {m.id: m.downloaded for m in npu.catalog()}["qwen3-0.6b-FLM"] is True


def test_a_restarted_runtime_reports_nothing_loaded(npu):
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    npu._server._process.kill()
    npu._server._process.wait()
    assert not npu.is_loaded
    assert npu.catalog()
    assert npu.status()["loaded_model"] is None


def test_requests_without_the_key_are_refused(npu):
    import httpx

    npu.enable()
    base = npu._server.base_url
    assert httpx.get(f"{base}/v1/health", trust_env = False).status_code == 401
    assert httpx.get(f"{base}/live", trust_env = False).status_code == 200


def test_stop_ends_the_process(npu):
    npu.enable()
    process = npu._server._process
    npu.shutdown()
    assert process.poll() is not None
    assert npu.status()["runtime_running"] is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "PR_SET_PDEATHSIG is Linux")
def test_lemond_dies_with_a_killed_owner_even_if_it_ignores_sigterm(tmp_path):
    """lemond ignores SIGTERM."""
    import signal
    import subprocess
    import time

    binary = _binary(tmp_path)
    owner_src = textwrap.dedent(
        f"""\
        import sys, time
        from pathlib import Path
        sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
        from core.inference.lemonade_server import LemonadeServer
        root = Path({str(tmp_path)!r})
        server = LemonadeServer(
            Path({str(binary)!r}),
            cache_dir = root / "cache",
            config_dir = root / "config",
            flm_model_dir = root / "flm",
        )
        server.start(timeout = 30)
        print(server.pid, flush = True)
        time.sleep(600)
        """
    )
    env = dict(os.environ, FAKE_LEMOND_IGNORE_SIGTERM = "1")
    owner = subprocess.Popen(
        [sys.executable, "-c", owner_src], stdout = subprocess.PIPE, text = True, env = env
    )
    try:
        lemond_pid = int(owner.stdout.readline())
        owner.send_signal(signal.SIGKILL)
        owner.wait(timeout = 10)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                os.kill(lemond_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(lemond_pid, signal.SIGKILL)
            pytest.fail("lemond outlived its SIGKILLed owner")
    finally:
        if owner.poll() is None:
            owner.kill()


def test_a_server_that_never_answers_is_reported(tmp_path):
    binary = tmp_path / "lemond"
    binary.write_text("#!/bin/sh\necho 'bind failed'\nexit 3\n", encoding = "utf-8")
    binary.chmod(0o755)
    server = LemonadeServer(
        binary,
        cache_dir = tmp_path / "cache",
        config_dir = tmp_path / "config",
        flm_model_dir = tmp_path / "flm",
    )
    with pytest.raises(LemonadeUnavailable, match = "bind failed"):
        server.start(timeout = 10)
    assert not server.is_alive()


def _held_port():
    """A port another process could have taken between _find_free_port and lemond's bind."""
    import socket

    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    return holder, holder.getsockname()[1]


def _server(tmp_path, binary):
    return LemonadeServer(
        binary,
        cache_dir = tmp_path / "cache",
        config_dir = tmp_path / "config",
        flm_model_dir = tmp_path / "flm",
    )


def test_a_port_taken_before_lemond_binds_it_is_retried_on_a_new_one(tmp_path, monkeypatch):
    """The release-then-bind window lost a CI start to another xdist worker (#12493's run)."""
    holder, taken = _held_port()
    original = LemonadeServer._find_free_port
    handed = []

    def _find_free_port():
        port = taken if not handed else original()
        handed.append(port)
        return port

    monkeypatch.setattr(LemonadeServer, "_find_free_port", staticmethod(_find_free_port))
    server = _server(tmp_path, _binary(tmp_path))
    try:
        server.start(timeout = 30)
        assert server.is_alive()
        assert handed[0] == taken and server.port == handed[-1] != taken
        assert len(handed) == 2
    finally:
        holder.close()
        server.close()


def test_a_squatter_answering_health_never_sees_the_key(tmp_path, monkeypatch):
    seen = []

    class Squatter(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    squatter = ThreadingHTTPServer(("127.0.0.1", 0), Squatter)
    threading.Thread(target = squatter.serve_forever, daemon = True).start()
    ports = [squatter.server_port, LemonadeServer._find_free_port()]
    monkeypatch.setattr(LemonadeServer, "_find_free_port", staticmethod(lambda: ports.pop(0)))
    server = _server(tmp_path, _binary(tmp_path))
    try:
        server.start(timeout = 30)
        assert server.port != squatter.server_port
        assert server.request("GET", "/v1/health").json()["status"] == "ok"
        assert seen == []
    finally:
        server.close()
        squatter.shutdown()
        squatter.server_close()


def test_a_start_whose_port_owner_is_unknown_goes_on(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")

    def denied(*args, **kwargs):
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil.Process, "net_connections", denied, raising = False)
    monkeypatch.setattr(psutil, "net_connections", denied)
    server = _server(tmp_path, _binary(tmp_path))
    try:
        server.start(timeout = 30)
        assert server.is_alive()
    finally:
        server.close()


def test_a_port_that_stays_taken_gives_up_after_the_attempts(tmp_path, monkeypatch):
    holder, taken = _held_port()
    handed = []
    monkeypatch.setattr(
        LemonadeServer,
        "_find_free_port",
        staticmethod(lambda: handed.append(taken) or taken),
    )
    server = _server(tmp_path, _binary(tmp_path))
    try:
        with pytest.raises(LemonadeUnavailable, match = "Address already in use"):
            server.start(timeout = 30)
        assert len(handed) == 3
        assert not server.is_alive()
    finally:
        holder.close()
        server.close()


@pytest.mark.parametrize(
    "tail, collision",
    [
        ("OSError: [Errno 98] Address already in use", True),
        ("bind: EADDRINUSE", True),
        ("OSError: [WinError 10048] Normalerweise darf jede Socketadresse nur einmal", True),
        ("socket error 10048", True),
        ("PermissionError: [WinError 10013] Der Zugriff auf einen Socket war unzulässig", True),
        ("Only one usage of each socket address is normally permitted", True),
        ("listening on port 10048", False),
        ("bind failed", False),
        ("flm validate: memlock too low", False),
    ],
)
def test_the_collision_pattern(tail, collision):
    from core.inference.lemonade_server import _PORT_TAKEN
    assert bool(_PORT_TAKEN.search(tail)) is collision


def test_an_exit_that_is_not_a_port_collision_is_not_retried(tmp_path):
    spawns = tmp_path / "spawns"
    binary = tmp_path / "lemond"
    binary.write_text(
        f"#!/bin/sh\necho x >> '{spawns}'\necho 'bind failed'\nexit 3\n", encoding = "utf-8"
    )
    binary.chmod(0o755)
    server = _server(tmp_path, binary)
    with pytest.raises(LemonadeUnavailable, match = "bind failed"):
        server.start(timeout = 10)
    assert spawns.read_text(encoding = "utf-8").count("x") == 1
    server.close()


def test_stop_interrupts_a_start_that_never_becomes_ready(tmp_path):
    import threading

    binary = tmp_path / "lemond"
    binary.write_text("#!/bin/sh\nexec sleep 60\n", encoding = "utf-8")
    binary.chmod(0o755)
    server = LemonadeServer(
        binary,
        cache_dir = tmp_path / "cache",
        config_dir = tmp_path / "config",
        flm_model_dir = tmp_path / "flm",
    )
    errors: list[BaseException] = []

    def _start():
        try:
            server.start(timeout = 60)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target = _start)
    thread.start()
    _wait_until(server.is_alive)
    _returns_promptly(server.stop)
    thread.join(timeout = 30)
    assert len(errors) == 1 and isinstance(errors[0], LemonadeUnavailable)
    assert not server.is_alive()
    server.close()


@pytest.mark.skipif(sys.platform == "win32", reason = "POSIX shell stand-in for lemond")
@pytest.mark.parametrize(
    "script, returncode, reason",
    [
        ("exec sleep 60", None, "did not answer its health check within 1 s"),
        ("exit 3", 3, "did not start"),
    ],
)
def test_a_failed_start_reports_lemonds_own_exit_status(tmp_path, script, returncode, reason):
    binary = tmp_path / "lemond"
    binary.write_text(f"#!/bin/sh\n{script}\n", encoding = "utf-8")
    binary.chmod(0o755)
    server = LemonadeServer(
        binary,
        cache_dir = tmp_path / "cache",
        config_dir = tmp_path / "config",
        flm_model_dir = tmp_path / "flm",
    )
    with pytest.raises(LemonadeUnavailable, match = reason) as caught:
        server.start(timeout = 1)
    assert caught.value.returncode == returncode
    message = nb._lemonade_start_error(binary, caught.value)
    if returncode is None:
        assert "exited with status" not in message
    else:
        assert "lemond exited with status 3." in message
    server.close()


@pytest.mark.parametrize(
    "path, expected",
    [
        ("lemonade:qwen3-0.6b-FLM", "qwen3-0.6b-FLM"),
        ("lemonade:  gemma3-4b-FLM ", "gemma3-4b-FLM"),
    ],
)
def test_model_id_from_path(path, expected):
    assert nb.is_npu_model_path(path)
    assert nb.model_id_from_path(path) == expected


@pytest.mark.parametrize("path", ["lemonade:", "lemonade:../x", "lemonade:a/b"])
def test_model_id_from_path_rejects_non_ids(path):
    with pytest.raises(nb.NpuError):
        nb.model_id_from_path(path)


def test_other_model_paths_are_not_npu():
    assert not nb.is_npu_model_path("unsloth/Qwen3-0.6B-GGUF")
    assert not nb.is_npu_model_path(None)


def test_reloading_the_resident_model_restarts_it_in_lemond(npu):
    # lemond treats a load of what it already holds as done, so Reload model must unload first.
    npu.enable()
    list(npu.download("qwen3-0.6b-FLM"))
    npu.load("qwen3-0.6b-FLM")
    assert not [r for r in _requests(npu) if r["path"] == "/v1/unload"]
    npu.load("qwen3-0.6b-FLM")
    paths = [r["path"] for r in _requests(npu) if r["path"] in ("/v1/load", "/v1/unload")]
    assert paths == ["/v1/load", "/v1/unload", "/v1/load"]
    assert npu.is_loaded


def test_the_name_the_app_shows_resolves_to_the_lemonade_id(npu):
    npu.enable()
    (npu._flm_binary().parent / "model_list.json").write_text(
        json.dumps(
            {
                "model_path": "models",
                "models": {
                    "qwen3": {
                        "0.6b": {
                            "url": "https://huggingface.co/FastFlowLM/Qwen3-0.6B-NPU2/resolve/v2"
                        }
                    }
                },
            }
        )
    )
    for name in (
        "Qwen3-0.6B-NPU2",
        "qwen3-0.6b-npu2",
        "FastFlowLM/Qwen3-0.6B-NPU2",
        " fastflowlm/QWEN3-0.6B-NPU2 ",
    ):
        assert npu.model_path_for_name(name, start_runtime = False) == "lemonade:qwen3-0.6b-FLM"
    # No repo on record, another owner, or not a display name at all.
    for name in (
        "Gemma3-4B-NPU2",
        "someone/Qwen3-0.6B-NPU2",
        "unsloth/Qwen3-0.6B-GGUF",
        "qwen3-0.6b-FLM",
    ):
        assert npu.model_path_for_name(name, start_runtime = False) is None
    by_id = {model.id: model for model in npu.catalog()}
    assert by_id["qwen3-0.6b-FLM"].display_name == "Qwen3-0.6B-NPU2"
    assert by_id["gemma3-4b-FLM"].display_name is None


def test_a_display_name_starts_the_runtime_only_when_allowed(npu):
    assert npu.can_run()
    assert npu.model_path_for_name("Qwen3-0.6B-NPU2", start_runtime = False) is None
    assert npu._server is None
    assert not _requests(npu)


def test_a_display_name_two_models_share_is_refused(npu, monkeypatch):
    def _model(model_id):
        return nb.NpuModel(
            id = model_id,
            checkpoint = "qwen3:0.6b",
            size_gb = 0.66,
            downloaded = True,
            labels = ("chat",),
            max_context_length = 40960,
            hf_repo = "FastFlowLM/Qwen3-0.6B-NPU2",
        )

    monkeypatch.setattr(npu, "catalog", lambda: [_model("b-FLM"), _model("a-FLM")])
    with pytest.raises(nb.NpuError, match = "lemonade:a-FLM, lemonade:b-FLM"):
        npu.model_path_for_name("Qwen3-0.6B-NPU2", start_runtime = True)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Qwen3.6-35B-A3B-NPU2", True),
        ("FastFlowLM/Qwen3.6-35B-A3B-NPU2", True),
        ("fastflowlm/anything", True),
        ("Qwen3-0.6B-npu", True),
        ("lemonade:qwen3-0.6b-FLM", False),
        ("unsloth/Qwen3-0.6B-NPU2", False),
        ("FastFlowLM/a/b", False),
        ("unsloth/Qwen3-0.6B-GGUF:Q4_K_M", False),
        ("Qwen3-0.6B", False),
        (None, False),
    ],
)
def test_which_names_are_tried_as_npu_display_names(name, expected):
    assert nb.looks_like_npu_display_name(name) is expected


# flm_host's answers when flm.exe exits 0xC0E90002 (a DLL Smart App Control refused) with no output.
_SILENT_REFUSAL = "exit code 3236495362 (0xC0E90002)"


def test_a_refused_dll_at_install_is_named_not_left_blank(npu, monkeypatch):
    monkeypatch.setenv(
        "FAKE_LEMOND_INSTALL_ERROR", f"FastFlowLM does not run: [ERROR] {_SILENT_REFUSAL}"
    )
    with pytest.raises(nb.NpuError, match = "Smart App Control") as info:
        npu.enable()
    assert str(npu._flm_binary().parent) in str(info.value)


def test_a_refused_dll_at_load_is_named(npu, monkeypatch):
    monkeypatch.setenv("FAKE_LEMOND_DOWNLOADED", '["qwen3-0.6b-FLM"]')
    monkeypatch.setenv("FAKE_LEMOND_LOAD_FAILS_FOR", "qwen3-0.6b-FLM")
    monkeypatch.setenv(
        "FAKE_LEMOND_LOAD_ERROR",
        f"Failed to load model 'qwen3-0.6b-FLM': FastFlowLM failed to start: {_SILENT_REFUSAL}",
    )
    npu.enable()
    with pytest.raises(nb.NpuError, match = "Smart App Control") as info:
        npu.load("qwen3-0.6b-FLM")


def test_an_ordinary_install_failure_keeps_its_reason(npu, monkeypatch):
    monkeypatch.setenv(
        "FAKE_LEMOND_INSTALL_ERROR", "FastFlowLM does not run: [ERROR] exit code 1 (0x00000001)"
    )
    with pytest.raises(nb.NpuError, match = "Installing FastFlowLM failed: .*0x00000001"):
        npu.enable()
