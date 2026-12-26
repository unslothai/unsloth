# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Hub that takes a request and never answers must not hold a GGUF load, and a method without a drafter is named."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import core.inference.llama_cpp as llama_cpp
from core.inference.llama_cpp import LlamaCppBackend

huggingface_hub = pytest.importorskip("huggingface_hub")

MUSE = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
MUSE_FILES = [
    "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    "dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf",
    "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
]
# Longer than any wait below, so a lookup that does wait fails the test instead of passing late.
HELD_S = 30.0


@pytest.fixture
def silent_hub(monkeypatch):
    released = threading.Event()
    asked = []

    def held(*args, **kwargs):
        asked.append(args)
        released.wait(HELD_S)
        raise ConnectionError("released")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", held)
    monkeypatch.setattr(huggingface_hub, "model_info", held)
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", held)
    monkeypatch.setattr(llama_cpp, "_hub_download_in_flight", lambda repo: False)
    monkeypatch.setattr(llama_cpp, "hf_env_offline", lambda: False)
    monkeypatch.setattr(llama_cpp, "_COMPANION_LISTING_DEADLINE_S", 0.5, raising = False)
    monkeypatch.setattr(llama_cpp, "_COMPANION_SIZE_TIMEOUT_S", 0.5, raising = False)
    yield asked
    released.set()


def _backend():
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._cancel_event = threading.Event()
    return backend


def _lookup(
    backend,
    label = "DSpark drafter",
    cancel_event = None,
):
    outcome: dict = {}
    failures: list = []
    started = time.monotonic()
    found = backend._download_companion_gguf(
        hf_repo = MUSE,
        hf_token = None,
        pick = llama_cpp._pick_dspark,
        label = label,
        cancel_event = cancel_event or threading.Event(),
        outcome = outcome,
        on_transient_failure = lambda: failures.append(label),
    )
    return found, outcome, failures, time.monotonic() - started


def test_a_silent_hub_ends_the_lookup_and_stays_retryable(silent_hub):
    found, outcome, failures, took = _lookup(_backend())
    assert took < 10
    # Not "listed": False, which would report the drafter as not published.
    assert (found, outcome, failures) == (None, {}, ["DSpark drafter"])


def test_a_silent_hub_is_asked_once_per_load(silent_hub):
    backend = _backend()
    with llama_cpp._load_probe_memo_scope():
        for label in ("mmproj", "MTP drafter", "DSpark drafter", "DFlash drafter"):
            found, _, failures, took = _lookup(backend, label)
            assert (found, failures) == (None, [label])
            assert took < 10
    assert len(silent_hub) == 1


def test_cancel_ends_a_lookup_that_waits_on_the_hub(silent_hub, monkeypatch):
    monkeypatch.setattr(llama_cpp, "_COMPANION_LISTING_DEADLINE_S", HELD_S, raising = False)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    found, outcome, failures, took = _lookup(_backend(), cancel_event = cancel)
    assert took < 10
    assert (found, outcome, failures) == (None, {}, [])


def test_the_size_reads_of_a_drafter_download_end(silent_hub, tmp_path):
    started = time.monotonic()
    assert LlamaCppBackend._remote_root_gguf_sizes(MUSE) == {}
    download = llama_cpp._CompanionDownload(MUSE, [MUSE_FILES[1]], None, str(tmp_path))
    assert download.name == MUSE_FILES[1]
    assert time.monotonic() - started < 10


def test_an_answer_and_an_error_pass_through():
    assert llama_cpp._hub_read_with_deadline(lambda: 7, 5.0) == 7
    with pytest.raises(KeyError):
        llama_cpp._hub_read_with_deadline(lambda: {}["x"], 5.0)


@pytest.fixture
def mute_server():
    server = socket.create_server(("127.0.0.1", 0))
    server.listen(8)
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    server.close()


@pytest.mark.skipif(
    not hasattr(huggingface_hub, "set_client_factory"), reason = "requests-based huggingface_hub"
)
def test_hub_reads_without_a_timeout_are_bounded(monkeypatch, mute_server):
    from huggingface_hub.utils import _http
    from utils import hub_http_timeout

    monkeypatch.setattr(hub_http_timeout, "READ_TIMEOUT_S", 0.5)
    try:
        assert hub_http_timeout.install() is True
        for read in (
            lambda api: list(api.list_repo_files(MUSE)),
            lambda api: api.get_paths_info(MUSE, [MUSE_FILES[0]]),
        ):
            started = time.monotonic()
            with pytest.raises(Exception) as caught:
                read(huggingface_hub.HfApi(endpoint = mute_server))
            assert "Timeout" in type(caught.value).__name__
            assert time.monotonic() - started < HELD_S
    finally:
        huggingface_hub.set_client_factory(_http.default_client_factory)


@pytest.mark.skipif(
    not hasattr(huggingface_hub, "set_client_factory"), reason = "requests-based huggingface_hub"
)
def test_uploads_and_chosen_timeouts_are_left_alone():
    from utils.hub_http_timeout import READ_TIMEOUT_S, _bound_read

    def after(method, path, timeout):
        request = SimpleNamespace(
            method = method, url = SimpleNamespace(path = path), extensions = {"timeout": timeout}
        )
        _bound_read(request)
        return request.extensions["timeout"]["read"]

    unset = {"connect": None, "read": None, "write": None, "pool": None}
    assert after("GET", "/api/models/a/b/tree/main", dict(unset)) == READ_TIMEOUT_S
    assert after("POST", "/api/models/a/b/paths-info/main", dict(unset)) == READ_TIMEOUT_S
    assert after("POST", "/api/models/a/b/commit/main", dict(unset)) is None
    assert after("PUT", "/a/b/lfs", dict(unset)) is None
    assert after("GET", "/api/models/a/b", {**unset, "connect": 5.0, "read": 600.0}) == 600.0


def test_a_hub_that_let_the_first_listing_time_out_is_not_asked_again(monkeypatch):
    from utils.models import model_config

    asked = []

    def silent(repo_id, *args, **kwargs):
        asked.append(repo_id)
        raise TimeoutError("read timed out")

    monkeypatch.setattr(model_config, "_hub_model_info", silent)
    monkeypatch.setattr(model_config, "hf_env_offline", lambda: False)
    monkeypatch.setattr(model_config.time, "sleep", lambda _s: None)
    monkeypatch.setattr(model_config, "_hub_silent_since", {})
    monkeypatch.setattr(model_config, "_detect_gguf_from_hf_cache", lambda repo: MUSE_FILES[0])
    monkeypatch.setattr(model_config, "_list_gguf_variants_from_hf_cache", lambda repo: ([], True))
    assert model_config.detect_gguf_model_remote(MUSE) == MUSE_FILES[0]
    tries = len(asked)
    assert tries == len(model_config._GGUF_LISTING_TIMEOUTS)
    assert model_config.list_gguf_variants(MUSE) == ([], True)
    assert model_config.detect_gguf_model_remote(MUSE) == MUSE_FILES[0]
    assert len(asked) == tries
    # Without a cached copy the Hub decides, so it is asked.
    monkeypatch.setattr(model_config, "_list_gguf_variants_from_hf_cache", lambda repo: None)
    with pytest.raises(TimeoutError):
        model_config.list_gguf_variants(MUSE)
    assert len(asked) > tries


@pytest.mark.parametrize(
    ("repo", "names", "kinds"),
    [
        (MUSE, MUSE_FILES, ["dflash"]),
        # A nested dflash-* file is an ordinary weight to the loader.
        (MUSE, [MUSE_FILES[0], *MUSE_FILES[2:]], []),
        ("org/Plain-GGUF", ["Plain-Q4_K_M.gguf", "mtp-Plain-Q8_0.gguf"], []),
        ("org/Spark-GGUF", ["Spark-Q4_K_M.gguf", "dspark/Spark-Q8_0.gguf"], ["dspark"]),
        (
            "org/Both-GGUF",
            ["Both-Q4_K_M.gguf", "dspark-Both-Q8_0.gguf", "dflash-Both-Q8_0.gguf"],
            ["dspark", "dflash"],
        ),
        ("org/Half-GGUF", ["Half-Q4_K_M.gguf", "dflash-Half-Q8_0-00001-of-00002.gguf"], []),
        (
            "org/Qwen4-8B-GGUF",
            ["Qwen4-8B-Q4_K_M.gguf", "MTP/dflash-Qwen4-8B-Q8_0.gguf"],
            ["dflash"],
        ),
        ("org/Other-GGUF", ["Other-Q4_K_M.gguf", "MTP/dflash-Other-Q8_0.gguf"], []),
    ],
)
def test_drafter_kinds_are_the_files_the_loader_accepts(repo, names, kinds):
    from hub.utils.gguf_plan import separate_drafter_kinds
    assert separate_drafter_kinds(names, repo) == kinds
    assert (llama_cpp._pick_dspark(names) is not None) == ("dspark" in kinds)


def test_the_variants_answer_names_the_drafter_kinds(monkeypatch, tmp_path):
    from hub.services.models import gguf_variants

    class _Api:
        def __init__(self, *args, **kwargs):
            pass

        def model_info(self, *args, **kwargs):
            return SimpleNamespace(
                sha = "a" * 40,
                tags = ["gguf"],
                library_name = "gguf",
                pipeline_tag = "text-generation",
                siblings = [
                    SimpleNamespace(rfilename = name, size = 1000, lfs = {"sha256": f"sha-{name}"})
                    for name in MUSE_FILES
                ],
            )

    monkeypatch.setattr("huggingface_hub.HfApi", _Api)
    monkeypatch.setattr("utils.utils.hf_cache_snapshot_dir_for_repo", lambda repo: None)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    answer = asyncio.run(gguf_variants.get_gguf_variants_answer(MUSE, hf_token = None))
    assert answer.response.drafter_kinds == ["dflash"]


@pytest.mark.parametrize("mode", ["mtp", "mtp+ngram"])
def test_mtp_on_a_model_without_mtp_says_so(monkeypatch, mode):
    backend = LlamaCppBackend()
    backend._nextn_predict_layers = None
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_ngram_mod": True, "mtp_token": "mtp"}),
    )
    flags = backend._build_speculative_flags(
        speculative_type = mode,
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/Plain-30B-GGUF",
        model_path = None,
        gpus = True,
        binary = None,
    )
    assert "draft-mtp" not in " ".join(flags)
    assert backend.spec_fallback_reason == "mtp_not_in_model"
    backend._build_speculative_flags(
        speculative_type = "auto",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/Plain-30B-GGUF",
        model_path = None,
        gpus = True,
        binary = None,
    )
    assert backend.spec_fallback_reason is None


def _forced_mtp_reason(backend):
    backend._build_speculative_flags(
        speculative_type = "mtp",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/Plain-30B-GGUF",
        model_path = None,
        gpus = True,
        binary = None,
    )
    return backend.spec_fallback_reason


def test_an_unanswered_mtp_lookup_does_not_claim_there_is_no_mtp(silent_hub):
    backend = LlamaCppBackend()
    assert backend._download_mtp(hf_repo = "org/Plain-30B-GGUF") is None
    assert _forced_mtp_reason(backend) is None


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        (["Plain-30B-Q4_K_M.gguf"], "mtp_not_in_model"),
        # Published, but its download fails.
        (["Plain-30B-Q4_K_M.gguf", "mtp-Plain-30B-Q8_0.gguf"], None),
    ],
)
def test_only_an_answered_listing_proves_there_is_no_mtp(silent_hub, monkeypatch, files, reason):
    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: list(files))
    monkeypatch.setattr(llama_cpp, "hf_hub_download_with_xet_fallback", no_space)
    backend = LlamaCppBackend()
    assert backend._download_mtp(hf_repo = "org/Plain-30B-GGUF") is None
    assert _forced_mtp_reason(backend) == reason


def test_an_outdated_binary_is_still_named_when_mtp_ngram_has_neither(monkeypatch):
    backend = LlamaCppBackend()
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(lambda cls, binary = None: {"supports_ngram_mod": False, "mtp_token": "mtp"}),
    )
    backend._build_speculative_flags(
        speculative_type = "mtp+ngram",
        spec_draft_n_max = None,
        extra_args = None,
        model_identifier = "org/Plain-30B-GGUF",
        model_path = None,
        gpus = True,
        binary = None,
    )
    assert backend.spec_fallback_reason == "binary_outdated"


_WORKER_PROBE = """
import queue, sys
import core.inference.worker as worker
import utils.hub_http_timeout as bound
import utils.transformers_version as versions

seen = []
versions._remote_lora_base = lambda *a, **k: None
worker._activate_transformers_version = lambda *a: seen.append("huggingface_hub" in sys.modules)
bound.install = lambda: seen.append("bounded")
worker._native_audio_security_targets_or_error = lambda *a: None
worker.run_inference_process(
    cmd_queue = queue.Queue(), resp_queue = queue.Queue(), cancel_event = None,
    config = {"model_name": sys.argv[1], "resolved_gpu_ids": None},
)
print("SEEN", seen)
"""


@pytest.mark.skipif(sys.platform == "darwin", reason = "the MLX path activates earlier")
def test_the_worker_imports_the_hub_only_after_the_transformers_sidecar(tmp_path):
    """Activation only prepends a path, so an earlier import would keep the wrong huggingface_hub."""
    (tmp_path / "config.json").write_text('{"model_type": "llama"}', encoding = "utf-8")
    ran = subprocess.run(
        [sys.executable, "-c", _WORKER_PROBE, str(tmp_path)],
        cwd = Path(__file__).resolve().parents[1],
        env = {**os.environ, "HF_HUB_OFFLINE": "1"},
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert "SEEN [False, 'bounded']" in ran.stdout, ran.stdout + ran.stderr[-4000:]
