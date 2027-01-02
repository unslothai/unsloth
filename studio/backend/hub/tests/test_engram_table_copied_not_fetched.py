# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A quant's table shard and the repo's standalone Engram table differ in a few header bytes (#29594)."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_common_store_sizes import _LOAD  # noqa: E402
from test_shared_files import (  # noqa: E402, F401
    _BACKEND_DIR,
    MIB,
    A,
    _bytes,
    _download,
    _sha,
    _snapshot,
    hub,
)

PLE = b"per_layer_token_embd.weight"
TYPES = {"Q8_0": 8, "IQ4_NL": 20, "F16": 1}


def _key(name: bytes, value: int) -> bytes:
    return struct.pack("<Q", len(name)) + name + struct.pack("<IH", 2, value)


def _gguf(tensor: bytes, dims: tuple, kind: int, data: bytes, split: tuple) -> bytes:
    names = (b"split.no", b"split.count", b"split.tensors.count")
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 3)
    head += b"".join(_key(name, value) for name, value in zip(names, split))
    head += struct.pack("<Q", len(tensor)) + tensor + struct.pack("<I", len(dims))
    head += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", kind, 0)
    return head + b"\0" * (-len(head) % 32) + data


def _table(
    precision: str,
    split = (1, 2, 912),
    seed = 7,
) -> bytes:
    dims = (128, 8192 if precision == "Q8_0" else 16384)
    return _gguf(PLE, dims, TYPES[precision], _bytes(seed, 3 * MIB), split)


def _weights(seed: int) -> bytes:
    return _gguf(b"token_embd.weight", (64, 64), 0, _bytes(seed, MIB), (0, 2, 912))


def _shard(quant: str, index: int) -> str:
    return f"{quant}/Model-{quant}-{index:05d}-of-00002.gguf"


STANDALONE = "engram/Model-engram-Q8_0.gguf_file"
TABLE, SHARD = _table("Q8_0", (0, 1, 882)), _table("Q8_0")


@pytest.fixture
def repo(hub):  # noqa: F811
    hub.ranges = True
    hub.files[A] = {
        _shard("UD-Q6_K", 1): _weights(1),
        _shard("UD-Q6_K", 2): SHARD,
        _shard("UD-Q4_K_XL", 1): _weights(2),
        _shard("UD-Q4_K_XL", 2): _table("IQ4_NL", seed = 8)[:-MIB],
        STANDALONE: TABLE,
        "engram/Model-engram-IQ4_NL.gguf_file": _table("IQ4_NL", (0, 1, 882), seed = 8)[:-MIB],
    }
    return hub.files[A]


def _quant(tmp_path, hub, quant, *args, **kwargs):  # noqa: F811
    hub.fetched.clear()
    return _download(tmp_path, hub, A, "--variant", quant, *args, **kwargs)


def _blob_names(tmp_path) -> list[str]:
    return [p.name for p in (_snapshot(tmp_path, A).parents[1] / "blobs").glob("*")]


def _only_header(hub, name) -> bool:  # noqa: F811
    return 0 < hub.fetched[A, name] < MIB


links = pytest.mark.parametrize("symlinks", ["none", "yes"])


@links
def test_the_table_shard_comes_from_the_standalone_table(tmp_path, hub, repo, symlinks):  # noqa: F811
    if symlinks == "yes" and os.name == "nt":
        pytest.skip(reason = "this account cannot make symlinks")
    # As the reporter had it: another quant with the Q8_0 table in place of its own.
    _quant(tmp_path, hub, "UD-Q4_K_XL", "--engram", "Q8_0", symlinks = symlinks)
    assert hub.fetched[A, STANDALONE] == len(TABLE)

    said = _quant(tmp_path, hub, "UD-Q6_K", symlinks = symlinks)

    assert _only_header(hub, _shard("UD-Q6_K", 2)) and "on this PC" in said
    assert hub.fetched[A, _shard("UD-Q6_K", 1)] == len(_weights(1))
    snapshot = _snapshot(tmp_path, A)
    made = snapshot / _shard("UD-Q6_K", 2)
    # The very file of the Hub, so deleting the table leaves the quant whole.
    assert _sha(made.read_bytes()) == _sha(SHARD)
    assert made.is_symlink() is (symlinks == "yes")
    os.unlink(os.path.realpath(snapshot / STANDALONE))
    assert made.read_bytes() == SHARD
    assert not any(".incomplete" in name for name in _blob_names(tmp_path))
    _quant(tmp_path, hub, "UD-Q6_K", symlinks = symlinks)
    assert not hub.fetched


@links
def test_the_standalone_table_comes_from_a_table_shard(tmp_path, hub, repo, symlinks):  # noqa: F811
    if symlinks == "yes" and os.name == "nt":
        pytest.skip(reason = "this account cannot make symlinks")
    _quant(tmp_path, hub, "UD-Q6_K", symlinks = symlinks)
    _quant(tmp_path, hub, "UD-Q4_K_XL", "--engram", "Q8_0", symlinks = symlinks)
    assert _only_header(hub, STANDALONE)
    assert (_snapshot(tmp_path, A) / STANDALONE).read_bytes() == TABLE


@pytest.mark.parametrize(
    "why", ["damaged", "other precision", "cut off", "no ranges", "no digest", "gated", "no room"]
)
def test_what_is_not_the_table_is_downloaded(tmp_path, hub, repo, why):  # noqa: F811
    path = _snapshot(tmp_path, A) / STANDALONE
    path.parent.mkdir(parents = True)
    data = TABLE
    if why == "damaged":
        data = TABLE[:MIB] + bytes([TABLE[MIB] ^ 1]) + TABLE[MIB + 1 :]
    elif why == "other precision":
        data = _table("F16", (0, 1, 882))
        assert len(data) == len(SHARD)
    elif why == "cut off":
        data = TABLE[:-MIB]
    path.write_bytes(data)
    hub.ranges = why != "no ranges"
    hub.digests = why != "no digest"
    if why == "gated":
        hub.gated.add(A)
    extra = {"ok": False} if why == "gated" else {}
    if why == "no room":
        extra = {"free": len(_weights(1)) + len(SHARD) - 1, "ok": False}

    said = _quant(tmp_path, hub, "UD-Q6_K", **extra)

    if why == "gated":
        assert not hub.fetched and not (_snapshot(tmp_path, A) / _shard("UD-Q6_K", 2)).exists()
        return
    if why == "no room":
        # As much room as a download needs, and refused in the same words.
        assert "Not enough disk space" in said
        assert not hub.fetched and not (_snapshot(tmp_path, A) / _shard("UD-Q6_K", 2)).exists()
        return
    assert hub.fetched[A, _shard("UD-Q6_K", 2)] >= len(SHARD)
    assert (_snapshot(tmp_path, A) / _shard("UD-Q6_K", 2)).read_bytes() == SHARD
    assert path.read_bytes() == data
    assert not any(".incomplete" in name for name in _blob_names(tmp_path))


def test_a_stopped_download_ends_with_the_copy(tmp_path, hub, repo):  # noqa: F811
    _quant(tmp_path, hub, "UD-Q4_K_XL", "--engram", "Q8_0")
    blobs = _snapshot(tmp_path, A).parents[1] / "blobs"
    blobs.mkdir(exist_ok = True)
    digest = _sha(SHARD)
    (blobs / f"{digest}.incomplete").write_bytes(SHARD[:MIB])  # a download that was stopped
    stopped = blobs / f"{digest}.0123abcd.incomplete"  # a copy that was stopped
    stopped.write_bytes(SHARD[:MIB])
    long_ago = time.time() - 30 * 86400
    os.utime(stopped, (long_ago, long_ago))

    _quant(tmp_path, hub, "UD-Q6_K")

    assert _only_header(hub, _shard("UD-Q6_K", 2))
    assert (_snapshot(tmp_path, A) / _shard("UD-Q6_K", 2)).read_bytes() == SHARD
    assert not any(".incomplete" in name for name in _blob_names(tmp_path))


@pytest.mark.parametrize("have", ["the table", "no table", "the table, offline"])
def test_a_load_from_the_chat_copies_it_too(tmp_path, hub, repo, have):  # noqa: F811
    if have == "no table":
        _quant(tmp_path, hub, "UD-Q4_K_XL")
    else:
        _quant(tmp_path, hub, "UD-Q4_K_XL", "--engram", "Q8_0")
    hub.fetched.clear()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING", "UNSLOTH_"))}
    env.update(
        HF_ENDPOINT = hub.url,
        HF_HOME = str(tmp_path / "home"),
        HF_HUB_CACHE = str(tmp_path / "hub"),
        HF_HUB_DISABLE_XET = "1",
        HF_HUB_DISABLE_TELEMETRY = "1",
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
        NO_PROXY = "127.0.0.1",
    )
    if "offline" in have:
        env["HF_HUB_OFFLINE"] = "1"
    names = [_shard("UD-Q6_K", 1), _shard("UD-Q6_K", 2)]
    done = subprocess.run(
        [sys.executable, "-c", _LOAD, str(_BACKEND_DIR), "load", str(1 << 40), A, *names],
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    if "offline" in have:
        assert done.returncode != 0 and not hub.fetched
        assert not (_snapshot(tmp_path, A) / names[1]).exists()
        return
    assert done.returncode == 0, done.stderr[-3000:]
    loaded = Path(done.stdout.split("LOADED", 1)[1].strip())
    assert loaded.read_bytes() == _weights(1)
    assert (loaded.parents[1] / names[1]).read_bytes() == SHARD
    if have == "the table":
        assert _only_header(hub, names[1])
    else:
        assert hub.fetched[A, names[1]] == len(SHARD)


def test_a_refused_download_leaves_no_copy_in_the_room_of_another(tmp_path, hub, repo):  # noqa: F811
    from filelock import FileLock

    _quant(tmp_path, hub, "UD-Q4_K_XL", "--engram", "Q8_0")
    need = len(_weights(1)) + len(SHARD)
    other = tmp_path / "other"
    other.mkdir()
    entry = {"device": os.stat(tmp_path / "hub").st_dev, "root": str(other), "commit_hash": None}
    entry.update(repo_type = "model", repo_id = "Org/Other", files = [("f" * 64, "x", 5 * MIB)])
    (reservations,) = (tmp_path / "studio").rglob("reservations")
    path = reservations / "1.json"
    path.write_text(json.dumps(entry))
    with FileLock(f"{path}.lock"):
        said = _quant(tmp_path, hub, "UD-Q6_K", free = need + 5 * MIB - 1, ok = False)
        assert "already in progress" in said and not hub.fetched
        assert not (_snapshot(tmp_path, A) / _shard("UD-Q6_K", 2)).exists()
        _quant(tmp_path, hub, "UD-Q6_K", free = need + 5 * MIB)
    assert _only_header(hub, _shard("UD-Q6_K", 2))


@pytest.fixture
def rebuild(tmp_path, monkeypatch):
    from hub.utils import gguf_header_delta as delta
    from hub.utils import hf_cache_state

    repo_dir = tmp_path / "models--Org--Repo"
    (repo_dir / "blobs").mkdir(parents = True)
    monkeypatch.setattr(delta, "_COPY_CHUNK", MIB)
    monkeypatch.setattr(delta, "_clone", lambda *_: False)
    monkeypatch.setattr(delta, "last_speed", lambda: None)
    monkeypatch.setattr(hf_cache_state, "hf_partials_are_resumable", lambda *_: True)
    fetched = []

    def fetch(start, end):
        fetched.append(end + 1 - start)
        return SHARD[start : end + 1]

    def run(*tables, **kwargs):
        paths = []
        for i, data in enumerate(tables):
            paths.append(tmp_path / f"table-{i}")
            paths[-1].write_bytes(data)
        args = (repo_dir, "a" * 40, "q/m-00002-of-00002.gguf", len(SHARD), _sha(SHARD), fetch)
        return delta.rebuild_from_older_snapshot(*args, tables = paths, **kwargs)

    run.delta, run.fetched, run.repo_dir = delta, fetched, repo_dir
    run.made = repo_dir / "snapshots" / ("a" * 40) / "q/m-00002-of-00002.gguf"
    return run


def test_the_table_of_an_older_revision_is_told_before_it_is_copied(rebuild):
    older, copied = _table("Q8_0", (0, 1, 882), seed = 9), []
    assert not rebuild(older, on_write = copied.append).placed
    assert not copied and sum(rebuild.fetched) < MIB
    assert rebuild(older, TABLE).placed
    assert rebuild.made.read_bytes() == SHARD


@pytest.mark.parametrize("have", [0, 95])
def test_a_copy_slower_than_the_rest_of_the_download_stops(rebuild, monkeypatch, have):
    clock = itertools.count(0, 10)
    times = SimpleNamespace(monotonic = clock.__next__, perf_counter = time.perf_counter)
    monkeypatch.setattr(rebuild.delta, "time", times)
    monkeypatch.setattr(rebuild.delta, "last_speed", lambda: len(SHARD) / 100)
    partial = rebuild.repo_dir / "blobs" / f"{_sha(SHARD)}.incomplete"
    partial.write_bytes(SHARD[: len(SHARD) * have // 100])
    assert rebuild(TABLE).placed is (have == 0)
    assert partial.exists() is (have == 95)
    monkeypatch.setattr(rebuild.delta, "last_speed", lambda: len(SHARD))
    rebuild.made.unlink(missing_ok = True)
    assert not rebuild(TABLE).placed


def test_a_copy_gets_its_name_only_once_it_is_on_the_disk(rebuild, monkeypatch):
    def refused(_fd):
        assert not rebuild.made.exists()
        raise OSError("no flush")

    monkeypatch.setattr(rebuild.delta, "_FLUSH_EVERY", 2 * MIB)
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", refused)
        assert not rebuild(TABLE).placed
    assert not rebuild.made.exists() and not list((rebuild.repo_dir / "blobs").iterdir())
    assert rebuild(TABLE).placed


@pytest.mark.parametrize("cloned", [True, False])
def test_a_clone_gets_the_new_header_and_leaves_the_table_alone(tmp_path, monkeypatch, cloned):
    from hub.utils import gguf_header_delta as delta

    source, made = tmp_path / "table", tmp_path / "shard"
    source.write_bytes(TABLE)
    copied = []
    monkeypatch.setattr(
        delta,
        "_clone",
        lambda old, new: cloned and bool(copied.append(new) or shutil.copyfile(old, new)),
    )
    head = len(SHARD) - 3 * MIB
    args = (source, head, SHARD[:head], made, len(SHARD))
    assert delta._build(*args, _sha(SHARD), None)
    assert made.read_bytes() == SHARD and source.read_bytes() == TABLE
    assert bool(copied) is cloned
    assert not delta._build(*args, _sha(TABLE), None)


@pytest.mark.skipif(sys.platform != "darwin", reason = "APFS")
def test_a_mac_clones_the_table(tmp_path):
    from hub.utils import gguf_header_delta as delta

    (tmp_path / "table").write_bytes(TABLE)
    assert delta._clone(tmp_path / "table", tmp_path / "shard")
    assert (tmp_path / "shard").read_bytes() == TABLE
