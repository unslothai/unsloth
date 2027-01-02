# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import os
import socket
import sys
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import huggingface_hub
import pytest

import core.inference.llama_cpp as lc
import utils.hf_cache_settings as hf_cache_settings
from core.inference.engram_tables import EngramTable
from core.inference.llama_cpp import GgufLoadIntent
from core.inference.tensor_fallback import DamagedModelFile, load_with_tensor_fallback
from hub.services.models import gguf_variants
from hub.utils import download_manifest, snapshot_reuse
from hub.utils.download_manifest import ExpectedFile, read_manifest, write_manifest

from .test_llama_cpp_placement import _backend, _launch, _write_gguf

REPO = "unsloth/Tiny-GGUF"
VARIANT = "UD-Q4_K_XL"
MAIN = f"Tiny-{VARIANT}.gguf"
COMMIT = "a" * 40


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(
        hf_cache_settings, "get_hf_cache_paths", lambda: SimpleNamespace(hub_cache = root)
    )
    monkeypatch.setattr(lc, "_hf_offline_if_unreachable", nullcontext)
    monkeypatch.setattr(snapshot_reuse, "hub_remote_digests", lambda *_a: lambda *_b: {})
    monkeypatch.setattr(lc, "_HUB_CHECKSUMS_ASKED", {})
    monkeypatch.setattr(gguf_variants, "_VARIANT_REQUIREMENT_LAST_KNOWN", OrderedDict())
    monkeypatch.setattr(gguf_variants, "_VARIANT_REQUIREMENT_FORGOTTEN", False)
    snapshot = root / f"models--{REPO.replace('/', '--')}" / "snapshots" / COMMIT
    blobs = snapshot.parent.parent / "blobs"
    blobs.mkdir(parents = True)
    refs = snapshot.parent.parent / "refs"
    refs.mkdir()
    (refs / "main").write_text(COMMIT, encoding = "utf-8")

    def download(
        *names,
        skip = (),
        symlinks = True,
    ):
        expected = []
        for index, name in enumerate(names):
            kind = "dflash" if name.startswith("dflash-") else "llama"
            source = _write_gguf(tmp_path / "source.gguf", kind).read_bytes()
            data = source + bytes([index]) * (32 if index else 256)
            digest = hashlib.sha256(data).hexdigest()
            if name in skip:
                continue
            link = snapshot / name
            link.parent.mkdir(parents = True, exist_ok = True)
            if symlinks:
                blob = blobs / digest
                if symlinks == "shared":
                    # huggingface_hub >= 1.32: the blob links on to a store with its own names.
                    blob = root / "xet" / hashlib.sha256(digest.encode()).hexdigest()
                    blob.parent.mkdir(exist_ok = True)
                    (blobs / digest).symlink_to(blob)
                blob.write_bytes(data)
                link.symlink_to(blobs / digest)
            else:
                link.write_bytes(data)
            expected.append(ExpectedFile(name, len(data), digest))
        assert write_manifest(
            "model",
            REPO,
            VARIANT,
            expected,
            hub_cache = root,
            commit_hash = COMMIT,
            metadata_derived = True,
        )
        return snapshot

    return download


@pytest.fixture
def backend(tmp_path):
    backend, _ = _backend(tmp_path, vulkan = False, memory = [(0, 24_000, 24_000)])
    backend._remote_non_chat_gguf_refusal = lambda **_k: None
    backend._non_chat_gguf_refusal_for_path = lambda *_a, **_k: None
    probe = backend.probe_server_capabilities
    backend.probe_server_capabilities = lambda binary = None: {
        **probe(binary),
        "mtp_token": "draft-mtp",
        "supports_dspark": True,
        "supports_dflash": True,
        "supports_ple": True,
    }
    return backend


def _hub_lists(monkeypatch, *names):
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: list(names))


def _load(backend, monkeypatch, **settings):
    # _launch always names a path; a Hub load names only the repo.
    load = backend.load_model
    backend.load_model = lambda intent: load(lc.replace(intent, gguf_path = None))
    return _launch(
        backend,
        "",
        REPO,
        hf_repo = REPO,
        hf_variant = VARIANT,
        **settings,
    )["cmd"]


def _reload(backend, **settings):
    settings.setdefault("speculative_type", "off")
    return _launch(
        backend, "", REPO, hf_repo = REPO, hf_variant = VARIANT, force_reload = True, **settings
    )


def _check(paths, unused_shard, variant, cancelled):
    check = lc._FileCheck(cancelled)
    check.add(paths, unused_shard, variant)
    check.wait()


def _damage(path):
    blob = path.resolve()
    blob.write_bytes(blob.read_bytes()[:-1] + b"\xff")


@pytest.fixture
def hashed(monkeypatch):
    read, names = snapshot_reuse.file_digest, []
    monkeypatch.setattr(
        snapshot_reuse,
        "file_digest",
        lambda path, *a, **k: names.append(path.name) or read(path, *a, **k),
    )
    return names


SHARDS = tuple(f"Tiny-{VARIANT}-0000{i}-of-00002.gguf" for i in (1, 2))


@pytest.mark.parametrize("symlinks", [True, "shared", False])
@pytest.mark.parametrize("damaged", [SHARDS[1], "mmproj-BF16.gguf", "dspark-Tiny.gguf"])
def test_a_damaged_file_is_named(cache, backend, monkeypatch, damaged, symlinks):
    names = (*SHARDS, "mmproj-BF16.gguf", "dspark-Tiny.gguf")
    snapshot = cache(*names, symlinks = symlinks)
    _hub_lists(monkeypatch, *names)
    backend._resolve_launch_mmproj_path = lambda *, mmproj_path = None, **_k: mmproj_path
    settings = {"is_vision": True, "speculative_type": "dspark"}
    cmd = _load(backend, monkeypatch, **settings)
    assert cmd[cmd.index("-m") + 1] == str(snapshot / SHARDS[0])
    assert "--mmproj" in cmd and "--model-draft" in cmd
    _damage(snapshot / damaged)
    with pytest.raises(DamagedModelFile, match = f"{damaged}.*custom folder"):
        _reload(backend, **settings)


def test_a_load_by_path_uses_the_download_record(cache, backend, monkeypatch):
    snapshot = cache(MAIN, "mmproj-BF16.gguf", symlinks = False)
    monkeypatch.chdir(snapshot)
    _launch(backend, MAIN, REPO, speculative_type = "off")
    paths = [str(snapshot / MAIN), str(snapshot / "mmproj-BF16.gguf")]
    intent = GgufLoadIntent(REPO, gguf_path = paths[0], speculative_type = "off")
    _launch(backend, paths[0], REPO, speculative_type = "off")
    label = lc._snapshot_variant(paths[0])
    _check(paths, None, label, lambda: False)
    for path in map(Path, paths):
        whole = path.read_bytes()
        _damage(path)
        with pytest.raises(DamagedModelFile, match = path.name):
            _check(paths, None, label, lambda: False)
        path.write_bytes(whole)
    _damage(Path(paths[0]))
    with pytest.raises(DamagedModelFile, match = MAIN):
        backend.load_model(lc.replace(intent, force_reload = True))


def test_a_shared_store_name_is_not_a_checksum(cache):
    snapshot = cache(MAIN, symlinks = "shared")
    link = snapshot / MAIN
    store = link.resolve()
    link.unlink()
    link.symlink_to(store)
    _check([str(link)], None, "Q2_K", lambda: False)


def test_an_older_copy_is_checked_against_its_own_checksums(cache):
    snapshot = cache(MAIN, symlinks = False)
    record = read_manifest("model", REPO, VARIANT, hub_cache = snapshot.parents[2])
    assert write_manifest(
        "model",
        REPO,
        VARIANT,
        [ExpectedFile(MAIN, 1, "0" * 64)],
        hub_cache = snapshot.parents[2],
        commit_hash = "b" * 40,
        metadata_derived = True,
        older_copies = {COMMIT: record.expected_files},
    )
    _check([str(snapshot / MAIN)], None, VARIANT, lambda: False)
    _damage(snapshot / MAIN)
    with pytest.raises(DamagedModelFile):
        _check([str(snapshot / MAIN)], None, VARIANT, lambda: False)


@pytest.mark.parametrize("flag", ["-md", "--model-draft", "--spec-draft-model"])
def test_every_shard_of_a_draft_named_in_the_arguments_is_checked(
    cache, backend, monkeypatch, flag
):
    draft = [f"draft/Small-Q8_0-0000{i}-of-00002.gguf" for i in (1, 2)]
    snapshot = cache(MAIN, *draft)
    _hub_lists(monkeypatch, MAIN, *draft)
    args = ["--spec-type", "draft-simple", flag, str(snapshot / draft[0])]
    assert str(snapshot / draft[0]) in _load(backend, monkeypatch, extra_args = args)
    _damage(snapshot / draft[1])
    with pytest.raises(DamagedModelFile, match = "Small-Q8_0-00002"):
        _reload(backend, speculative_type = None, extra_args = args)


def test_an_unchanged_file_is_read_once(cache, backend, monkeypatch, hashed):
    snapshot = cache(MAIN)
    _hub_lists(monkeypatch, MAIN)
    _load(backend, monkeypatch, speculative_type = "off")
    assert hashed == [MAIN]
    _load(backend, monkeypatch, speculative_type = "off", force_reload = True)
    assert hashed == [MAIN]
    _damage(snapshot / MAIN)
    for _ in range(2):
        with pytest.raises(DamagedModelFile):
            _reload(backend)
    assert hashed == [MAIN, MAIN]


def test_a_cancelled_check_opens_no_further_file(cache, hashed):
    snapshot = cache(*SHARDS)
    _check([str(snapshot / SHARDS[0])], None, VARIANT, lambda: True)
    assert hashed == []


@pytest.mark.parametrize("stop", ["request", "unload"])
def test_a_check_can_be_cancelled(cache, backend, monkeypatch, stop):
    cache(MAIN)
    _hub_lists(monkeypatch, MAIN)
    request = threading.Event()
    read = snapshot_reuse.file_digest

    def cancelled_midway(*args, **kwargs):
        (request if stop == "request" else backend._cancel_event).set()
        return read(*args, **kwargs)

    monkeypatch.setattr(snapshot_reuse, "file_digest", cancelled_midway)
    # The server may be up before the read notices the cancel.
    load = backend.load_model
    backend.load_model = lambda intent: load(intent, load_cancel_event = request) is False
    _reload(backend)
    assert not backend.is_loaded
    assert not snapshot_reuse._load_digest_cache()


def test_a_replaced_engram_shard_is_not_checked(cache, backend, monkeypatch):
    shards = [f"Tiny-{VARIANT}-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    table = "engram/Tiny-engram-Q8_0.gguf_file"
    snapshot = cache(*shards, table, skip = shards[2:])
    monkeypatch.setattr(
        lc,
        "_resolve_engram_swap",
        lambda *a, **k: lc.EngramSwap(EngramTable("Q8_0", table, 1), shards[2]),
    )
    monkeypatch.setattr(lc, "_engram_table_unfetchable_reason", lambda *a: None)
    backend._download_gguf = lambda **k: str(snapshot / shards[0])
    backend._download_engram_table = lambda **k: str(snapshot / table)
    cmd = _load(backend, monkeypatch, engram_precision = "Q8_0", speculative_type = "off")
    assert cmd[cmd.index("--ple") + 1] == str(snapshot / table)

    _damage(snapshot / table)
    with pytest.raises(RuntimeError, match = "engram-Q8_0.gguf_file is damaged"):
        _reload(backend, engram_precision = "Q8_0")


def test_a_damaged_file_is_not_taken_for_a_failed_tensor_split(monkeypatch):
    monkeypatch.setattr(lc.LlamaCppBackend, "_auto_tensor_split_failed", set())
    calls = []

    def load(
        self,
        _intent,
        load_cancel_event = None,
    ):
        calls.append(1)
        self._auto_tensor_launch_key = ("binary", "model", "binary", "model")
        raise DamagedModelFile("damaged")

    backend = SimpleNamespace(_cancel_event = threading.Event())
    with pytest.raises(DamagedModelFile):
        lc._retry_failed_auto_tensor_split(load)(backend, GgufLoadIntent(REPO))
    assert calls == [1]
    assert not lc.LlamaCppBackend._auto_tensor_split_failed


def test_a_damaged_file_is_not_retried_without_tensor_parallelism():
    tries = []

    async def load(tensor, _extra_args):
        tries.append(tensor)
        raise DamagedModelFile("damaged")

    with pytest.raises(DamagedModelFile):
        asyncio.run(load_with_tensor_fallback(load, requested_tensor = True, extra_args = None))
    assert tries == [True]


def test_a_snapshot_link_to_another_valid_blob_is_rejected(cache):
    link = cache(MAIN) / MAIN
    data = link.read_bytes()[:-1] + b"X"
    other = link.resolve().parent / hashlib.sha256(data).hexdigest()
    other.write_bytes(data)
    link.unlink()
    link.symlink_to(other)
    with pytest.raises(DamagedModelFile, match = MAIN):
        _check([str(link)], None, VARIANT, lambda: False)


def test_a_failed_checksum_read_stops_the_load(cache, backend, monkeypatch):
    path = cache(MAIN, symlinks = False) / MAIN
    _damage(path)

    def unreadable(*_args, **_kwargs):
        raise OSError("transient read error")

    monkeypatch.setattr(snapshot_reuse, "file_digest", unreadable)
    with pytest.raises(DamagedModelFile, match = MAIN):
        _launch(backend, str(path), REPO, speculative_type = "off")
    assert not snapshot_reuse._load_digest_cache()


@pytest.mark.parametrize("symlinks", [True, False])
def test_without_a_recorded_digest_only_a_blob_has_a_checksum(cache, symlinks):
    snapshot = cache(MAIN, symlinks = symlinks)
    path = snapshot / MAIN
    assert write_manifest(
        "model",
        REPO,
        VARIANT,
        [ExpectedFile(MAIN, path.stat().st_size)],
        hub_cache = snapshot.parents[2],
        commit_hash = COMMIT,
        metadata_derived = True,
    )
    _damage(path)
    if symlinks:
        with pytest.raises(DamagedModelFile, match = MAIN):
            _check([str(path)], None, VARIANT, lambda: False)
    else:
        _check([str(path)], None, VARIANT, lambda: False)


class _Hub:
    """Answers with the checksums of ``root``; ``fault`` delays the answer or takes its place."""

    def __init__(self, root):
        self.root, self.fault, self.asked, self.threads = root, lambda: None, [], []

    def __call__(self, kind, repo, _token):
        def ask(commit, paths):
            self.asked.append((kind, repo, commit, sorted(paths)))
            self.threads.append(threading.current_thread())
            digests = {n: hashlib.sha256((self.root / n).read_bytes()).hexdigest() for n in paths}
            self.fault()
            return digests

        return ask

    def ended(self):
        for thread in self.threads:
            thread.join(10)


@pytest.fixture
def hub(cache, monkeypatch):
    """Files as a load itself downloads them where links are refused: no record and no blob."""
    snapshot = cache(*SHARDS, "mmproj-BF16.gguf", symlinks = False)
    monkeypatch.setattr(download_manifest, "read_manifest", lambda *_a, **_k: None)
    monkeypatch.setattr(snapshot_reuse, "hub_remote_digests", hub := _Hub(snapshot))
    return hub


def _refused(status):
    request = httpx.Request("POST", "https://huggingface.co")
    raise httpx.HTTPStatusError(
        "refused", request = request, response = httpx.Response(status, request = request)
    )


QUESTION = ("model", REPO, COMMIT, sorted(SHARDS))


def _forget_the_run(monkeypatch):
    monkeypatch.setattr(lc, "_HUB_CHECKSUMS_ASKED", {})


def test_a_file_the_load_and_the_hubs_answer_take_at_once_is_read_once(hub, monkeypatch):
    path = hub.root / SHARDS[0]
    checksums = {path: hashlib.sha256(path.read_bytes()).hexdigest()}
    check, meet, unread = lc._FileCheck(lambda: False), threading.Barrier(2, timeout = 10), []
    known = snapshot_reuse.cached_file_digest

    def both_here(*args, **kwargs):
        meet.wait()
        return known(*args, **kwargs)

    monkeypatch.setattr(snapshot_reuse, "cached_file_digest", both_here)
    takers = [
        threading.Thread(target = lambda: unread.extend(check._expect(checksums, dict)))
        for _ in range(2)
    ]
    for thread in takers:
        thread.start()
    for thread in takers:
        thread.join(20)
    assert unread == [path]


def test_a_second_taker_does_not_hide_a_change_of_the_file(hub):
    path = hub.root / SHARDS[0]
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    check = lc._FileCheck(lambda: False)
    check._expect({path: checksum}, dict)
    path.write_bytes(path.read_bytes() + b"more")
    check._expect({path: checksum}, dict)
    check._found[path] = checksum
    with pytest.raises(lc.DamagedModelFile, match = "was changed while it was loading"):
        check._refuse_damaged()


def test_without_a_record_the_hub_is_asked_once_for_good(hub, backend, monkeypatch, hashed):
    path = str(hub.root / SHARDS[0])
    check = lc._FileCheck(lambda: False)
    check.add([path], None, VARIANT)
    check.add([path], None, VARIANT)
    hub.ended()
    check.wait()
    assert hub.asked == [QUESTION] and sorted(hashed) == sorted(SHARDS)
    _forget_the_run(monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _damage(hub.root / SHARDS[1])
    with pytest.raises(DamagedModelFile, match = SHARDS[1]):
        _launch(backend, path, REPO, speculative_type = "off")
    assert hub.asked == [QUESTION]


def test_a_late_answer_does_not_hold_up_the_load_and_serves_the_next(hub, backend, monkeypatch):
    path, answered = str(hub.root / SHARDS[0]), threading.Event()
    hub.fault = lambda: answered.wait(60)
    began = time.monotonic()
    _launch(backend, path, REPO, speculative_type = "off")
    assert backend.is_loaded and not backend._file_check.pending
    assert time.monotonic() - began < 30
    _launch(backend, path, REPO, speculative_type = "off", force_reload = True)
    answered.set()
    hub.ended()
    assert backend.is_loaded and hub.asked == [QUESTION]
    _damage(hub.root / SHARDS[0])
    with pytest.raises(DamagedModelFile, match = SHARDS[0]):
        _launch(backend, path, REPO, speculative_type = "off", force_reload = True)
    assert hub.asked == [QUESTION]


@pytest.mark.parametrize("status", [401, 403, 404, 429, 503, 0])
def test_a_refusal_or_no_answer_is_asked_for_again_after_a_new_start(
    hub, monkeypatch, status, hashed
):
    # A refused token is followed by the same question without it.
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)

    def fault():
        if not status:
            raise httpx.ConnectError("no network")
        _refused(status)

    hub.fault = fault
    for _ in range(2):
        for _ in range(2):
            _check([str(hub.root / SHARDS[0])], None, VARIANT, lambda: False)
            hub.ended()
        _forget_the_run(monkeypatch)
    assert hub.asked == [QUESTION] * 2
    assert not hashed


@pytest.mark.parametrize("saved", [False, True])
def test_a_token_added_after_a_refusal_asks_again(hub, monkeypatch, saved):
    token = None
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: token if saved else None)

    def load():
        check = lc._FileCheck(lambda: False, None if saved else token)
        check.add([str(hub.root / SHARDS[0])], None, VARIANT)
        hub.ended()
        check.wait()

    hub.fault = lambda: _refused(403)
    load()
    token, hub.fault = "hf_added", lambda: None
    load()
    assert hub.asked == [QUESTION] * 2
    _damage(hub.root / SHARDS[1])
    with pytest.raises(DamagedModelFile, match = SHARDS[1]):
        load()
    assert hub.asked == [QUESTION] * 2


@pytest.mark.parametrize("how", ["setting", "unreachable"])
def test_nothing_is_asked_offline(hub, monkeypatch, how):
    from utils.utils import hub_scope

    if how == "setting":
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with hub_scope(True) if how == "unreachable" else nullcontext():
        _check([str(hub.root / SHARDS[0])], None, VARIANT, lambda: False)
    assert not hub.asked and not lc._HUB_CHECKSUMS_ASKED


@pytest.mark.parametrize("server_began", [False, True])
def test_on_a_hard_disk_an_answer_after_the_server_began_is_left_for_the_next_load(
    hub, monkeypatch, server_began, hashed
):
    monkeypatch.setattr(lc, "_seek_ms", lambda _paths: 9.0)
    answered = threading.Event()
    hub.fault = lambda: answered.wait(60)
    check = lc._FileCheck(lambda: False)
    check.add([str(hub.root / SHARDS[0])], None, VARIANT)
    if server_began:
        check.before_server()
    answered.set()
    hub.ended()
    check.before_server()
    check.wait()
    assert sorted(hashed) == ([] if server_began else sorted(SHARDS))


def test_the_shards_of_a_model_share_one_read_of_the_record(cache, monkeypatch):
    names = [f"Tiny-{VARIANT}-{i:05d}-of-00004.gguf" for i in range(1, 5)]
    first = cache(*names) / names[0]
    reads = []
    monkeypatch.setattr(
        download_manifest,
        "read_manifest",
        lambda *a, **kw: reads.append(a) or read_manifest(*a, **kw),
    )
    _check([str(first)], None, VARIANT, lambda: False)
    assert len(reads) == 1


def test_a_missing_shard_is_named_as_missing(cache):
    names = [f"Tiny-{VARIANT}-{i:05d}-of-00002.gguf" for i in (1, 2)]
    snapshot = cache(*names)
    (snapshot / names[1]).unlink()
    with pytest.raises(DamagedModelFile, match = f"{names[1]} is missing"):
        _check([str(snapshot / names[0])], None, VARIANT, lambda: False)


@pytest.fixture
def slow_read(cache, backend, monkeypatch):
    """A cached model whose file is read only after ``read`` is set, beside a server that is healthy at once."""
    snapshot = cache(MAIN)
    _hub_lists(monkeypatch, MAIN)
    monkeypatch.setattr(lc, "_seek_ms", lambda _paths: 0.1)
    real, events = snapshot_reuse.file_digest, []
    state = SimpleNamespace(
        path = snapshot / MAIN, events = events, read = threading.Event(), up = threading.Event()
    )

    def digest(
        path,
        kind,
        cancel = None,
        *args,
        **kwargs,
    ):
        events.append("read begins")
        while not state.read.wait(0.01):
            if cancel():
                events.append("read cancelled")
                raise snapshot_reuse.HashCancelled(path)
        found = real(path, kind, cancel, *args, **kwargs)
        events.append("read ends")
        return found

    def health(**_kw):
        events.append("server up")
        state.up.set()
        return state.healthy

    state.healthy = True
    kill = backend._kill_process
    monkeypatch.setattr(snapshot_reuse, "file_digest", digest)
    backend._wait_for_health = health
    backend._kill_process = lambda **kw: events.append("stopped") or kill(**kw)
    state.start = lambda: state.up.wait(20) and state.read.set()
    yield state
    state.read.set()


def _load_in_thread(backend, monkeypatch, **settings):
    result = {}

    def run():
        try:
            result["cmd"] = _load(backend, monkeypatch, speculative_type = "off", **settings)
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            result["error"] = exc

    thread = threading.Thread(target = run)
    thread.start()
    return thread, result


def test_the_server_starts_beside_the_check_and_is_ready_after_it(backend, monkeypatch, slow_read):
    thread, result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20), "the server waits for the whole file"
    while (backend.load_progress() or {}).get("phase") != "check":
        assert thread.is_alive()
    assert not backend.is_loaded
    slow_read.read.set()
    thread.join(20)
    assert "cmd" in result and backend.is_loaded
    assert slow_read.events[-1] == "read ends"


@pytest.mark.parametrize("healthy", [True, False])
def test_a_damaged_file_ends_the_server_and_is_named(backend, monkeypatch, slow_read, healthy):
    _damage(slow_read.path)
    slow_read.healthy = healthy
    thread, result = _load_in_thread(backend, monkeypatch)
    slow_read.start()
    thread.join(20)
    assert isinstance(result["error"], DamagedModelFile)
    assert slow_read.events.count("server up") == 1, "a crash is not retried with a damaged file"
    assert slow_read.events[slow_read.events.index("read ends") + 1] == "stopped"
    assert not backend.is_loaded
    assert backend.load_progress() is None


def test_a_load_is_cancelled_while_only_the_check_is_left(backend, monkeypatch, slow_read):
    cancel = threading.Event()
    load = backend.load_model
    backend.load_model = lambda intent: load(intent, load_cancel_event = cancel) or cancel.is_set()
    thread, _result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20)
    cancel.set()
    thread.join(20)
    assert not thread.is_alive() and not backend.is_loaded
    assert slow_read.events[-1] == "stopped" or "read cancelled" in slow_read.events
    assert not snapshot_reuse._load_digest_cache()


@pytest.mark.parametrize("crashed, cancelled", [(True, True), (False, True), (True, False)])
def test_a_cancel_during_the_check_ends_a_load_whose_server_failed(
    backend, monkeypatch, slow_read, crashed, cancelled
):
    slow_read.healthy, cancel, results = False, threading.Event(), []
    load, health = backend.load_model, backend._wait_for_health

    def ended(**kwargs):
        if crashed and not slow_read.healthy:
            type(backend._process).poll = lambda _self: 1
            backend._process.returncode = 1
        return health(**kwargs)

    def cancellable(intent):
        results.append(load(intent, load_cancel_event = cancel))
        return True

    backend._wait_for_health, backend.load_model = ended, cancellable
    thread, result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20)
    while (backend.load_progress() or {}).get("phase") != "check":
        assert thread.is_alive()
    slow_read.healthy = True
    (cancel if cancelled else slow_read.read).set()
    thread.join(20)
    assert not thread.is_alive() and "error" not in result, result
    assert results == [not cancelled] and backend.is_loaded is not cancelled
    assert slow_read.events.count("server up") == (1 if cancelled else 2)


def test_no_request_reaches_the_server_before_the_check_has_passed(backend, monkeypatch, slow_read):
    """A chat with tool calls outlives the former model and asks for the address before each reply."""
    thread, result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20)
    with socket.create_server(("127.0.0.1", 0)) as server:
        backend._port = server.getsockname()[1]
        with pytest.raises(httpx.ConnectError):
            httpx.get(f"{backend.base_url}/slots", timeout = 10, trust_env = False)
        slow_read.read.set()
        thread.join(20)
        assert "cmd" in result
        assert backend.base_url == f"http://127.0.0.1:{backend._port}"


def test_the_former_server_can_be_asked_until_it_has_stopped(
    cache, backend, monkeypatch, slow_read
):
    """Before it is stopped, it is asked whether its last reply has ended."""
    slow_read.read.set()
    _load(backend, monkeypatch, speculative_type = "off")
    slow_read.path.write_bytes(slow_read.path.read_bytes())
    kill, asked = backend._kill_process, []
    backend._kill_process = lambda **kw: asked.append((backend.base_url, backend._port)) or kill(
        **kw
    )
    _reload(backend)
    assert asked[0][0] == f"http://127.0.0.1:{asked[0][1]}"
    assert slow_read.events.count("read ends") == 2


@pytest.mark.parametrize("when", ["read", "known"])
def test_a_file_that_is_replaced_during_the_load_is_refused(backend, monkeypatch, slow_read, when):
    if when == "known":
        slow_read.read.set()
        _load(backend, monkeypatch, speculative_type = "off")
    health = backend._wait_for_health

    def replaced(**kwargs):
        path = slow_read.path
        path.unlink()
        path.write_bytes(b"GGUF another file")
        return health(**kwargs)

    backend._wait_for_health = replaced
    if when == "known":
        with pytest.raises(DamagedModelFile, match = f"{MAIN} was changed"):
            _reload(backend)
    else:
        thread, result = _load_in_thread(backend, monkeypatch)
        slow_read.start()
        thread.join(20)
        assert MAIN in str(result["error"]) and isinstance(result["error"], DamagedModelFile)
    assert not backend.is_loaded and slow_read.events[-1] == "stopped"


def test_closing_the_app_ends_the_check(backend, monkeypatch, slow_read):
    from utils import process_lifetime

    closing = threading.Event()
    monkeypatch.setattr(process_lifetime, "is_process_shutting_down", closing.is_set)
    load = backend.load_model
    backend.load_model = lambda intent: load(intent) or closing.is_set()
    thread, _result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20)
    closing.set()
    thread.join(20)
    assert not thread.is_alive() and not backend.is_loaded
    assert slow_read.events.count("server up") == 1


def test_a_second_load_does_not_end_the_check_of_the_first(backend, monkeypatch, slow_read):
    _damage(slow_read.path)
    first, result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20)
    errors = []

    def again():
        try:
            backend.load_model(GgufLoadIntent(REPO, hf_repo = REPO, hf_variant = VARIANT))
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            errors.append(exc)

    second = threading.Thread(target = again)
    second.start()
    slow_read.read.set()
    first.join(20)
    second.join(20)
    assert isinstance(result.get("error"), DamagedModelFile)
    assert [type(error) for error in errors] == [DamagedModelFile] and not backend.is_loaded


def test_a_damaged_diffusion_model_is_refused(cache, monkeypatch, tmp_path):
    from .test_diffusion_auto_fit_ngl import _launch as launch_diffusion

    path = cache(MAIN) / MAIN
    _damage(path)
    check = lc._FileCheck(lambda: False)
    check.add([str(path)], None, VARIANT)
    monkeypatch.setattr(lc.LlamaCppBackend, "_file_check", check, raising = False)
    with pytest.raises(DamagedModelFile, match = MAIN):
        launch_diffusion(monkeypatch, tmp_path, [(0, 7_800, 8_188)], runner_log = [])


def test_a_file_known_as_damaged_leaves_the_former_model_running(backend, monkeypatch, slow_read):
    slow_read.read.set()
    _load(backend, monkeypatch, speculative_type = "off")
    _damage(slow_read.path)
    with pytest.raises(DamagedModelFile):
        _reload(backend)
    slow_read.events.clear()
    with pytest.raises(DamagedModelFile):
        _reload(backend)
    assert slow_read.events == []


def test_a_load_that_waits_for_its_turn_leaves_the_running_check_alone(
    backend, monkeypatch, slow_read
):
    _damage(slow_read.path)
    thread, result = _load_in_thread(backend, monkeypatch)
    assert slow_read.up.wait(20)
    gate = threading.Event()
    waiting = threading.Thread(
        target = lc._with_gguf_load_marker(lambda *_a, **_k: gate.wait(20)),
        args = (backend, GgufLoadIntent(REPO, gguf_path = str(slow_read.path))),
    )
    waiting.start()
    slow_read.read.set()
    thread.join(20)
    gate.set()
    waiting.join(20)
    assert isinstance(result.get("error"), DamagedModelFile)


def test_the_check_tells_how_much_is_read(cache):
    snapshot = cache(*SHARDS)
    total = sum((snapshot / name).stat().st_size for name in SHARDS)
    check = lc._FileCheck(lambda: False)
    check.add([str(snapshot / SHARDS[0])], None, VARIANT)
    check.wait()
    assert check.progress() == {
        "phase": "check",
        "bytes_loaded": total,
        "bytes_total": total,
        "fraction": 1.0,
    }


@pytest.mark.parametrize("fast, readers", [(True, 2), (False, 1)])
def test_a_hard_disk_gets_one_reader(cache, monkeypatch, fast, readers):
    import core.inference.page_read_ahead as ahead

    snapshot = cache(*SHARDS)
    monkeypatch.setattr(ahead, "_drive_is_fast", lambda _path: fast)
    monkeypatch.setattr(sys, "platform", "linux")
    together, reading, most = threading.Lock(), [0], [0]
    read, gate = snapshot_reuse.file_digest, threading.Event()

    def digest(*args, **kwargs):
        with together:
            reading[0] += 1
            most[0] = max(most[0], reading[0])
            if most[0] >= readers:
                gate.set()
        gate.wait(20)
        try:
            return read(*args, **kwargs)
        finally:
            with together:
                reading[0] -= 1

    monkeypatch.setattr(snapshot_reuse, "file_digest", digest)
    _check([str(snapshot / SHARDS[0])], None, VARIANT, lambda: False)
    assert most == [readers]


def test_on_a_hard_disk_the_server_starts_after_the_check(backend, monkeypatch, slow_read):
    monkeypatch.setattr(lc, "_seek_ms", lambda _paths: 9.0)
    thread, result = _load_in_thread(backend, monkeypatch)
    deadline = time.monotonic() + 20
    while (backend.load_progress() or {}).get("phase") != "check":
        assert thread.is_alive() and time.monotonic() < deadline
        time.sleep(0.01)
    assert not slow_read.up.is_set()
    slow_read.read.set()
    thread.join(20)
    assert "cmd" in result and backend.is_loaded
    assert slow_read.events.index("read ends") < slow_read.events.index("server up")


@pytest.mark.parametrize(
    "reads, alone",
    [
        ([10], True),
        ([4], True),
        ([3.9], False),
        ([0], False),
        ([0, 0, 10], False),
        ([90], True),
        ([OSError()], False),
    ],
    ids = [
        "hard-disk",
        "fast-hard-disk",
        "slow-ssd",
        "ram",
        "mostly-in-ram",
        "network-drive",
        "unreadable",
    ],
)
def test_only_measured_seeks_make_the_server_wait(cache, monkeypatch, reads, alone):
    """Whatever the drive says about itself: a virtual disk with an SSD behind it calls itself a hard disk."""
    import core.inference.page_read_ahead as ahead

    snapshot, now, count = cache(MAIN), [0.0], itertools.count()

    class Disk(io.FileIO):
        def read(self, size = -1):
            took = reads[next(count) % len(reads)]
            if isinstance(took, OSError):
                raise took
            now[0] += took / 1000
            return super().read(size)

    path = snapshot / MAIN
    with monkeypatch.context() as patched:
        patched.setattr(ahead, "_open_shared", Disk)
        patched.setattr(lc.time, "perf_counter", lambda: now[0])
        seek = lc._seek_ms([path])
    assert now[0] <= 0.3
    monkeypatch.setattr(lc, "_seek_ms", lambda _paths: seek)
    check = lc._FileCheck(lambda: False)
    check.add([str(path)], None, VARIANT)
    assert check._reads_alone is alone
    check.wait()


@pytest.mark.parametrize("cores, yields", [(2, True), (4, False)])
def test_on_few_cores_the_check_yields_to_the_server(cache, monkeypatch, cores, yields):
    monkeypatch.setattr(lc, "_seek_ms", lambda _paths: 0.1)
    snapshot, calls = cache(MAIN), []
    monkeypatch.setattr(lc, "_set_check_priority", lambda thread, low: low and calls.append(thread))
    monkeypatch.setattr(lc.os, "cpu_count", lambda: cores)
    _check([str(snapshot / MAIN)], None, VARIANT, lambda: False)
    assert len(calls) == yields and threading.get_native_id() not in calls


@pytest.mark.skipif(sys.platform != "win32", reason = "a raised priority needs rights on Linux")
def test_the_priority_of_the_check_is_raised_again():
    import ctypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    kernel.GetThreadPriority.argtypes = [ctypes.c_void_p]
    seen = []
    for low in (True, False):
        lc._set_check_priority(threading.get_native_id(), low)
        seen.append(kernel.GetThreadPriority(kernel.GetCurrentThread()))
    assert seen == [-2, 0]
