# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from hub.services import snapshot_progress  # noqa: E402
from hub.utils import download_heartbeat, shared_files, snapshot_reuse  # noqa: E402
from hub.utils.download_manifest import ExpectedFile  # noqa: E402

A, B = "Org/Family-Turbo", "Org/Family-Base"
REV = {A: "a" * 40, B: "b" * 40}
MIB = 1024 * 1024


def _bytes(seed: int, size: int) -> bytes:
    block = hashlib.sha256(str(seed).encode()).digest()
    return (block * (size // 32 + 1))[:size]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


ENCODER, VAE = _bytes(1, 3 * MIB), _bytes(2, 2 * MIB)
FILES = {
    A: {
        "text_encoder/model.safetensors": ENCODER,
        "vae/vae.safetensors": VAE,
        "transformer.safetensors": _bytes(3, 2 * MIB + 7),
        "config.json": b"{}",
    },
    B: {
        "te/encoder.safetensors": ENCODER,
        "vae/vae.safetensors": VAE,
        "transformer.safetensors": _bytes(4, 2 * MIB + 7),
        "config.json": b"{}",
    },
}


class _Hub:
    def __init__(self):
        self.files = {repo: dict(files) for repo, files in FILES.items()}
        self.fetched: dict[tuple[str, str], int] = {}
        self.gated: set[str] = set()
        self.xet: dict[str, str] = {}
        self.ranges = False
        self.digests = True
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(
                self,
                payload,
                code = 200,
                **headers,
            ):
                body = json.dumps(payload).encode()
                self.send_response(code)
                for key, value in headers.items():
                    self.send_header(key.replace("_", "-"), value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _entry(self, path, data):
                lfs = {"sha256": _sha(data), "oid": _sha(data), "size": len(data), "pointerSize": 1}
                entry = {"type": "file", "path": path, "oid": "0" * 40, "size": len(data)}
                if _sha(data) in hub.xet:
                    entry["xetHash"] = hub.xet[_sha(data)]
                return {**entry, "lfs": lfs} if hub.digests and len(data) > 1000 else entry

            def do_GET(self):
                parts = unquote(urlsplit(self.path).path).split("/")
                if parts[1] == "api":
                    repo = "/".join(parts[3:5])
                    if repo not in hub.files:
                        return self._json({}, 404)
                    entries = [self._entry(p, d) for p, d in hub.files[repo].items()]
                    if parts[5:6] == ["tree"]:
                        return self._json(entries)
                    siblings = [
                        {"rfilename": e["path"], "size": e["size"], "blobId": e["oid"]}
                        | ({"lfs": e["lfs"]} if "lfs" in e else {})
                        for e in entries
                    ]
                    return self._json(
                        {"id": repo, "modelId": repo, "sha": REV[repo], "siblings": siblings}
                    )
                repo, name = "/".join(parts[1:3]), "/".join(parts[5:])
                if repo in hub.gated:
                    return self._json({"error": "gated"}, 403, X_Error_Code = "GatedRepo")
                data = hub.files.get(repo, {}).get(name)
                if data is None:
                    return self._json({}, 404, X_Error_Code = "EntryNotFound")
                wanted = self.headers.get("Range") if hub.ranges else None
                self.send_response(206 if wanted else 200)
                self.send_header("X-Repo-Commit", REV[repo])
                self.send_header("ETag", f'"{_sha(data)}"')
                if _sha(data) in hub.xet:
                    self.send_header("X-Xet-Hash", hub.xet[_sha(data)])
                    self.send_header("X-Xet-Refresh-Route", f"{hub.url}/xet")
                if wanted:
                    start, _, end = wanted.removeprefix("bytes=").partition("-")
                    total, end = len(data), int(end or len(data) - 1)
                    data = data[int(start) : end + 1]
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command == "GET":
                    self.wfile.write(data)
                    hub.fetched[repo, name] = hub.fetched.get((repo, name), 0) + len(data)

            do_HEAD = do_GET

            def do_POST(self):
                form = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
                repo = "/".join(unquote(urlsplit(self.path).path).split("/")[3:5])
                asked = json.loads(form)["paths"] if form[:1] == "{" else parse_qs(form)["paths"]
                files = hub.files[repo]
                self._json([self._entry(p, files[p]) for p in asked if p in files])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target = self.server.serve_forever, daemon = True).start()


@pytest.fixture
def hub():
    server = _Hub()
    yield server
    server.server.shutdown()


_WORKER = textwrap.dedent(
    """
    import os, sys
    sys.path.insert(0, sys.argv[1])
    if sys.argv[3] == "none":
        # What Windows answers without Developer Mode; huggingface_hub probes with this very call.
        def refused(*args, **kwargs):
            raise OSError(1314, "A required privilege is not held by the client")
        os.symlink = refused
    if os.environ.get("TEST_FREE_BYTES"):
        from utils import download_capacity
        download_capacity.download_free_bytes = lambda _path: int(os.environ["TEST_FREE_BYTES"])
    from hub.workers import hf_download
    sys.argv = ["hf_download", "--repo-id", sys.argv[2], *sys.argv[4:]]
    hf_download.main()
    """
)


def _download(
    tmp_path,
    hub,
    repo,
    *args,
    symlinks = "none",
    ok = True,
    xet = False,
    free = None,
    no_store = False,
):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING", "UNSLOTH_"))}
    env.update(
        HF_ENDPOINT = hub.url,
        HF_HOME = str(tmp_path / "home"),
        HF_HUB_CACHE = str(tmp_path / "hub"),
        HF_HUB_DISABLE_XET = "0" if xet else "1",
        HF_HUB_DISABLE_SHARED_BLOBS = "1" if no_store else "0",
        HF_HUB_DISABLE_TELEMETRY = "1",
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
        NO_PROXY = "127.0.0.1",
    )
    if free is not None:
        env["TEST_FREE_BYTES"] = str(free)
    done = subprocess.run(
        [sys.executable, "-c", _WORKER, str(_BACKEND_DIR), repo, symlinks, *args],
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert (done.returncode == 0) is ok, done.stderr[-3000:]
    return done.stderr


def _snapshot(tmp_path, repo) -> Path:
    return tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / REV[repo]


@pytest.mark.parametrize("kind", ["whole model", "chosen files"])
def test_the_second_model_fetches_only_what_is_new(tmp_path, hub, kind):
    def args(repo):
        if kind == "whole model":
            return ()
        listed = tmp_path / "files.json"
        listed.write_text(json.dumps(sorted(FILES[repo])))
        return ("--variant", "@diffusion", "--files-json", str(listed))

    _download(tmp_path, hub, A, *args(A))
    assert sum(hub.fetched.values()) == sum(map(len, FILES[A].values()))
    hub.fetched.clear()

    said = _download(tmp_path, hub, B, *args(B))

    assert set(hub.fetched) == {(B, "transformer.safetensors"), (B, "config.json")}
    assert f"the same file as in {A}" in said
    a, b = _snapshot(tmp_path, A), _snapshot(tmp_path, B)
    assert (a / "text_encoder/model.safetensors").samefile(b / "te/encoder.safetensors")
    assert (a / "vae/vae.safetensors").samefile(b / "vae/vae.safetensors")
    for name, data in FILES[B].items():
        assert (b / name).read_bytes() == data
    assert not [p for p in b.rglob(".*") if p.is_file()]


def test_with_symlinks_nothing_changes(tmp_path, hub):
    try:
        (tmp_path / "probe").symlink_to(tmp_path)
    except OSError:
        pytest.skip(reason = "this account cannot make symlinks")
    _download(tmp_path, hub, A, symlinks = "yes")
    said = _download(tmp_path, hub, B, symlinks = "yes")
    assert "the same file as in" not in said
    assert (_snapshot(tmp_path, B) / "te/encoder.safetensors").is_symlink()


def test_an_update_or_a_delete_of_one_model_leaves_the_other(tmp_path, hub):
    _download(tmp_path, hub, A)
    _download(tmp_path, hub, B)
    encoder = _snapshot(tmp_path, B) / "te/encoder.safetensors"
    other = _snapshot(tmp_path, A) / "text_encoder/model.safetensors"
    assert encoder.samefile(other)

    from huggingface_hub.file_download import _chmod_and_move

    fresh = tmp_path / "hub" / "fresh.incomplete"
    fresh.write_bytes(b"new")
    _chmod_and_move(fresh, encoder)
    assert encoder.read_bytes() == b"new"
    assert other.read_bytes() == ENCODER

    other.unlink()
    vae = "vae/vae.safetensors"
    (_snapshot(tmp_path, A) / vae).unlink()
    assert (_snapshot(tmp_path, B) / vae).read_bytes() == VAE


def test_a_gated_file_is_not_handed_out_through_its_twin(tmp_path, hub):
    _download(tmp_path, hub, A)
    hub.gated.add(B)
    _download(tmp_path, hub, B, ok = False)
    snapshot = _snapshot(tmp_path, B)
    assert not [p for p in snapshot.rglob("*.safetensors")]


def test_delete_says_what_it_frees(tmp_path, hub):
    from huggingface_hub import scan_cache_dir
    from hub.services.models.companion_cleanup import _repo_blob_bytes

    _download(tmp_path, hub, A)
    _download(tmp_path, hub, B)
    repos = {repo.repo_id: repo for repo in scan_cache_dir(tmp_path / "hub").repos}
    whole = sum(map(len, FILES[B].values()))
    assert _repo_blob_bytes(repos[B]) == whole
    assert _repo_blob_bytes(repos[B], freed = True) == whole - len(ENCODER) - len(VAE)
    for path in _snapshot(tmp_path, A).rglob("*.safetensors"):
        path.unlink()
    assert _repo_blob_bytes(repos[B], freed = True) == whole


@pytest.fixture
def cache(tmp_path, monkeypatch):
    from huggingface_hub import constants, file_download
    from hub.utils import state_dir

    root = tmp_path / "hub"
    folder = root / "models--Org--Family-Turbo" / "snapshots" / REV[A]
    folder.mkdir(parents = True)
    (folder / "encoder.safetensors").write_bytes(ENCODER)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(root))
    monkeypatch.setattr(file_download, "are_symlinks_supported", lambda *_: False)
    monkeypatch.setattr(shared_files, "_hub_caches", lambda root: [root])
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(state_dir, "state_root", lambda create = False: state)
    source = folder / "encoder.safetensors"
    return SimpleNamespace(
        root = root,
        source = source,
        target = root / "models--Org--Family-Base" / "snapshots" / REV[B] / "te.safetensors",
        names = lambda repo, commit, paths: {p: _sha(ENCODER) for p in paths},
    )


def _share(cache, **kwargs):
    kwargs.setdefault("ask", cache.names)
    kwargs.setdefault("allowed", lambda path: _sha(ENCODER))
    wanted = [ExpectedFile("te.safetensors", len(ENCODER), _sha(ENCODER))]
    return shared_files.link_files_of_other_models(B, REV[B], wanted, **kwargs)


def test_a_changed_file_is_read_again_though_its_times_are_the_same(cache, monkeypatch):
    key = snapshot_reuse._digest_cache_key
    monkeypatch.setattr(snapshot_reuse, "_digest_cache_key", lambda *a: key(*a).rpartition("|")[0])
    assert _share(cache) == [("te.safetensors", A, len(ENCODER))]
    assert cache.target.samefile(cache.source)
    cache.target.unlink()
    before = os.stat(cache.source)
    with open(cache.source, "r+b") as f:
        f.write(b"damage")
    os.utime(cache.source, ns = (before.st_atime_ns, before.st_mtime_ns))
    assert _share(cache) == []


def test_a_checksum_is_kept_only_for_bytes_that_reached_the_disk(cache, monkeypatch):
    def refused(_path):
        raise OSError("no flush")

    monkeypatch.setattr(snapshot_reuse, "_flush", refused)
    assert _share(cache)
    assert not [key for key in snapshot_reuse._load_digest_cache() if key.startswith("sha256|")]


def test_a_damaged_file_is_not_taken_whatever_the_hub_says(cache):
    data = bytearray(ENCODER)
    data[5000] ^= 1
    cache.source.write_bytes(data)
    assert _share(cache) == []
    assert not cache.target.exists()


def test_a_file_of_the_same_size_that_the_hub_names_differently_is_not_read(cache, monkeypatch):
    monkeypatch.setattr(snapshot_reuse, "file_digest", lambda *a: pytest.fail("read for nothing"))
    asked = []

    def ask(repo, commit, paths):
        asked.append(repo)
        return {p: "f" * 64 for p in paths}

    assert _share(cache, ask = ask) == [] == _share(cache, ask = ask)
    assert asked == [A]


@pytest.mark.parametrize("answer", ["refused", "another file"])
def test_the_access_is_asked_before_the_file_is_read(cache, monkeypatch, answer):
    monkeypatch.setattr(snapshot_reuse, "file_digest", lambda *a: pytest.fail("read for nothing"))

    def allowed(path):
        if answer == "refused":
            raise PermissionError("gated")
        return "e" * 64

    assert _share(cache, allowed = allowed) == []


def test_a_file_that_others_may_write_is_not_taken(cache):
    if os.name == "nt":
        subprocess.run(
            ["icacls", str(cache.source), "/grant", "*S-1-1-0:(M)"], check = True, capture_output = True
        )
    else:
        cache.source.chmod(0o666)
    assert _share(cache) == []


def test_no_hard_links_means_a_download_and_no_long_read(cache, monkeypatch):
    def refused(*_args):
        raise OSError("not on this file system")

    monkeypatch.setattr(os, "link", refused)
    monkeypatch.setattr(snapshot_reuse, "file_digest", lambda *a: pytest.fail("read for nothing"))
    assert _share(cache) == []
    assert not list(cache.target.parent.iterdir())


def test_a_disk_slower_than_the_line_is_left_alone(cache, monkeypatch):
    clock = SimpleNamespace(monotonic = itertools.count(0, 10).__next__)
    monkeypatch.setattr(shared_files, "time", clock)
    monkeypatch.setattr(snapshot_reuse, "_HASH_CHUNK", MIB)
    assert _share(cache, speed = 1e9) == []
    assert _share(cache, speed = 1.0)


def test_a_file_changed_during_the_read_is_not_taken(cache):
    def changed(n):
        if n:
            os.utime(cache.source, ns = (1, 1))

    assert _share(cache, on_read = changed) == []


def test_an_unfinished_download_of_the_file_goes_and_one_that_runs_stays(cache):
    from filelock import FileLock

    repo = cache.target.parents[2]
    partial = repo / "blobs" / f"{_sha(ENCODER)}.incomplete"
    partial.parent.mkdir(parents = True)
    partial.write_bytes(b"half")
    lock = cache.root / ".locks" / repo.name / f"{_sha(ENCODER)}.lock"
    lock.parent.mkdir(parents = True)
    with FileLock(str(lock)):
        assert _share(cache) == []
    assert partial.exists()
    assert _share(cache)
    assert not partial.exists()


def test_the_read_shows_as_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(download_heartbeat.tempfile, "gettempdir", lambda: str(tmp_path))
    registry = SimpleNamespace(get_process = lambda key: SimpleNamespace(pid = 77))
    assert snapshot_progress._bytes_checked(registry, "k") == 0
    download_heartbeat.HeartbeatWriter(download_heartbeat.checked_path(77)).add(5)
    assert snapshot_progress._bytes_checked(registry, "k") == 5


@pytest.fixture
def window(tmp_path, hub, monkeypatch):
    """The server beside the downloads of this file: one cache, one Hub, no symlinks."""
    from huggingface_hub import constants, file_download
    from hub.utils import state_dir
    from utils import hf_cache_settings

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setattr(constants, "ENDPOINT", hub.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(root))
    monkeypatch.setattr(file_download, "are_symlinks_supported", lambda *_: False)
    monkeypatch.setattr(shared_files, "_hub_caches", lambda root: [root])
    monkeypatch.setattr(shared_files, "_hub_files", {})
    monkeypatch.setattr(shared_files, "_WINDOW_WAIT_SECONDS", 60)
    state = tmp_path / "window-state"
    state.mkdir()
    monkeypatch.setattr(state_dir, "state_root", lambda create = False: state)
    size = sum(map(len, FILES[B].values()))
    entry = {"repo_id": B, "files": list(FILES[B]), "bytes": size, "checkpoint": True}
    return SimpleNamespace(plan = {"entries": [entry], "total_bytes": size}, size = size, root = root)


def test_the_window_names_what_the_download_fetches(tmp_path, hub, window):
    assert shared_files.less_shared_files(window.plan) == window.plan
    _download(tmp_path, hub, A)
    plan = shared_files.less_shared_files(window.plan, "")
    whole = shared_files.shared_repo_bytes(B)
    _download(tmp_path, hub, B)
    fetched = sum(n for (repo, _name), n in hub.fetched.items() if repo == B)
    assert plan["total_bytes"] == plan["entries"][0]["bytes"] == fetched
    assert whole == (len(ENCODER) + len(VAE), fetched)
    assert plan["entries"][0]["shared_bytes"] == window.size - fetched == len(ENCODER) + len(VAE)
    # Now it has the files itself, and a plan leaves those out before.
    assert shared_files.less_shared_files(window.plan) == window.plan


@pytest.mark.parametrize("known, linked", [("f" * 64, True), (None, False)])
def test_an_older_file_of_the_model_with_the_same_size(tmp_path, hub, window, known, linked):
    from hub.utils import snapshot_reuse

    _download(tmp_path, hub, A)
    name, commit = "vae/vae.safetensors", "9" * 40
    old = window.root / f"models--{B.replace('/', '--')}" / "snapshots" / commit / name
    old.parent.mkdir(parents = True)
    old.write_bytes(bytes(len(VAE)))
    if known:
        snapshot_reuse._remember_digests({f"hub|{B}|{commit}|{name}": known})
    shared = shared_files.less_shared_files(window.plan)["entries"][0]["shared_bytes"]
    assert shared == len(ENCODER) + (len(VAE) if linked else 0)


def test_a_file_that_is_shared_whole_is_still_a_download(tmp_path, hub, window):
    _download(tmp_path, hub, A)
    entry = {"repo_id": B, "files": ["vae/vae.safetensors"], "bytes": len(VAE)}
    plan = shared_files.less_shared_files({"entries": [entry], "total_bytes": len(VAE)})
    assert plan["total_bytes"] == 1 and plan["entries"][0]["shared_bytes"] == len(VAE)


@pytest.mark.parametrize("why", ["symlinks", "no hard links", "slow", "offline"])
def test_the_window_names_the_full_size_when_the_file_will_be_fetched(
    tmp_path, hub, window, monkeypatch, why
):
    from huggingface_hub import file_download

    _download(tmp_path, hub, A)
    if why == "symlinks":
        monkeypatch.setattr(file_download, "are_symlinks_supported", lambda *_: True)
    elif why == "no hard links":

        def refused(*_args, **_kwargs):
            raise OSError("no hard links here")

        monkeypatch.setattr(os, "link", refused)
    elif why == "slow":
        hold = threading.Event()
        monkeypatch.setattr(shared_files, "_WINDOW_WAIT_SECONDS", 0.2)
        monkeypatch.setattr(shared_files, "files_to_share", lambda _root: hold.wait(20) and {})
    else:
        hub.server.shutdown()
        hub.server.server_close()
    assert shared_files.less_shared_files(window.plan) == window.plan
    if why == "slow":
        hold.set()


def test_the_hub_is_asked_once_for_the_next_windows(tmp_path, hub, window, monkeypatch):
    from huggingface_hub import HfApi

    _download(tmp_path, hub, A)
    asked = []
    real = HfApi.get_paths_info
    monkeypatch.setattr(
        HfApi, "get_paths_info", lambda *a, **k: asked.append(a[1]) or real(*a, **k)
    )
    first = shared_files.less_shared_files(window.plan)
    assert asked == [B, A]
    assert shared_files.less_shared_files(window.plan) == first
    assert asked == [B, A]


@pytest.mark.parametrize("damaged", [False, True])
def test_a_damaged_file_never_starts_a_download_that_cannot_fit(
    tmp_path, hub, window, monkeypatch, damaged
):
    _download(tmp_path, hub, A)
    named = shared_files.less_shared_files(window.plan)["total_bytes"]
    if damaged:
        encoder = _snapshot(tmp_path, A) / "text_encoder/model.safetensors"
        encoder.chmod(0o644)
        encoder.write_bytes(bytes(len(ENCODER)))
    free = f"from utils import download_capacity as d\nd.download_free_bytes = lambda _p: {named}\n"
    monkeypatch.setitem(
        globals(), "_WORKER", _WORKER.replace("from hub.workers", free + "from hub.workers", 1)
    )
    said = _download(tmp_path, hub, B, ok = not damaged)
    fetched = sum(n for (repo, _name), n in hub.fetched.items() if repo == B)
    assert fetched == (0 if damaged else named)
    assert ("Not enough disk space" in said) is damaged
