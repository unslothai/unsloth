# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import os
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path

import pytest

from hub.services.models import local_inventory
from hub.utils import partial_verdict_cache

QUANTS = ("Q2_K", "Q4_0", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")


def _gguf(arch: bytes = b"qwen3") -> bytes:
    key = b"general.architecture"
    return (
        b"GGUF"
        + struct.pack("<IQQQ", 3, 0, 1, len(key))
        + key
        + struct.pack("<IQ", 8, len(arch))
        + arch
    )


def _repo(
    hub: Path,
    name: str,
    files: dict[str, bytes],
    commit: str = "c" * 40,
) -> Path:
    repo = hub / f"models--org--{name}"
    (repo / "blobs").mkdir(parents = True, exist_ok = True)
    (repo / "refs").mkdir(exist_ok = True)
    (repo / "refs" / "main").write_text(commit)
    snapshot = repo / "snapshots" / commit
    for index, (file, data) in enumerate(files.items()):
        target = snapshot / file
        target.parent.mkdir(parents = True, exist_ok = True)
        blob = repo / "blobs" / f"{index:064x}"
        blob.write_bytes(data)
        try:
            target.symlink_to(os.path.relpath(blob, target.parent))
        except OSError:
            blob.replace(target)
    return snapshot


def _sharded(present) -> dict[str, bytes]:
    names = [f"model-{index:05d}-of-00003.safetensors" for index in (1, 2, 3)]
    weight_map = {f"w{index}": name for index, name in enumerate(names)}
    return {
        "config.json": b'{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}',
        "model.safetensors.index.json": json.dumps({"weight_map": weight_map}).encode(),
        **{names[index]: b"weights" for index in present},
    }


@pytest.fixture
def folders(monkeypatch, tmp_path):
    hub, custom = tmp_path / "hub", tmp_path / "custom"
    hub.mkdir()
    custom.mkdir()
    sources = local_inventory._LocalInventorySources(
        hf_cache_dir = hub,
        legacy_hf = tmp_path / "legacy",
        hf_default = tmp_path / "default",
        lm_dirs = (),
        ollama_dirs = (),
        hermes_dirs = (),
        known_hf_caches = (hub,),
    )
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)
    monkeypatch.setattr(
        local_inventory, "list_scan_folders", lambda: [{"id": 1, "path": str(custom)}]
    )
    monkeypatch.setattr(local_inventory, "studio_root", lambda: tmp_path)
    partial_verdict_cache.invalidate()
    return hub, custom


def _list(tmp_path: Path) -> dict[str, dict]:
    response = asyncio.run(
        local_inventory.list_local_models_response(models_dir = str(tmp_path / "models"))
    )
    return {Path(row.path).name: row.model_dump(mode = "json") for row in response.models}


def test_each_weight_file_is_looked_up_once_or_twice(folders, tmp_path, monkeypatch):
    hub, _custom = folders
    for index in range(3):
        _repo(hub, f"Quants{index}-GGUF", {f"m-{quant}.gguf": _gguf() for quant in QUANTS})
        _repo(hub, f"Shards{index}", _sharded((0, 1, 2)))
    assert len(_list(tmp_path)) == 6

    asked: Counter = Counter()
    for name in ("stat", "lstat", "readlink", "scandir"):

        def counted(
            path = ".",
            *args,
            _real = getattr(os, name),
            _name = name,
            **kwargs,
        ):
            asked[(_name, os.fspath(path))] += 1
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, counted)
    assert len(_list(tmp_path)) == 6
    monkeypatch.undo()

    weights = {
        key: count
        for key, count in asked.items()
        if Path(key[1]).suffix in (".gguf", ".safetensors")
    }
    assert weights and max(weights.values()) <= 2, Counter(weights).most_common(3)
    assert not [key for key in weights if key[0] == "lstat"]


def test_programs_are_searched_once_per_request(folders, tmp_path, monkeypatch):
    from core.inference import audio_cpp_server

    hub, _custom = folders
    for index in range(4):
        _repo(hub, f"Quants{index}-GGUF", {f"m-{quant}.gguf": _gguf() for quant in QUANTS})
        _repo(hub, f"Shards{index}", _sharded((0, 1, 2)))
    searched: Counter = Counter()
    real_which = shutil.which

    def which(name, *args, **kwargs):
        searched[name] += 1
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr(audio_cpp_server, "managed_audio_cpp_dir", lambda: tmp_path / "none")
    for name in ("AUDIOCPP_SERVER_PATH", "UNSLOTH_AUDIO_CPP_PATH"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(shutil, "which", which)
    assert len(_list(tmp_path)) == 8
    assert set(searched.values()) == {1}, searched
    _list(tmp_path)
    assert searched[audio_cpp_server.BINARY_NAME] == 2


def test_changes_between_two_requests_show_at_once(folders, tmp_path):
    hub, custom = folders
    quants = _repo(hub, "Quants-GGUF", {f"m-{quant}.gguf": _gguf() for quant in QUANTS})
    local = custom / "Local"
    local.mkdir()
    for name, data in _sharded((0, 1)).items():
        (local / name).write_bytes(data)

    before = _list(tmp_path)
    assert before["Local"]["partial"] and not before["models--org--Quants-GGUF"]["partial"]

    size = before["models--org--Quants-GGUF"]["size_bytes"]
    (quants / "m-Q8_0.gguf").unlink()
    (local / "model-00003-of-00003.safetensors").write_bytes(b"weights")
    _repo(hub, "Added-GGUF", {"a-Q4_0.gguf": _gguf()})
    after = _list(tmp_path)
    assert after["models--org--Quants-GGUF"]["size_bytes"] == size - len(_gguf())
    assert not after["Local"]["partial"]
    assert "models--org--Added-GGUF" in after

    file = local.parent / "loose-Q4_0.gguf"
    file.write_bytes(_gguf(b"qwen3"))
    stamp = file.stat()
    row = _list(tmp_path)["loose-Q4_0.gguf"]
    assert "'qwenX'" not in str(row["capabilities"]["train_block_reason"])
    file.unlink()
    file.write_bytes(_gguf(b"qwenX"))
    os.utime(file, ns = (stamp.st_atime_ns, stamp.st_mtime_ns))
    row = _list(tmp_path)["loose-Q4_0.gguf"]
    assert "'qwenX'" in row["capabilities"]["train_block_reason"]


def test_a_download_that_ends_during_a_scan_is_whole_on_the_next_one(
    folders, tmp_path, monkeypatch
):
    hub, custom = folders
    monkeypatch.setattr(partial_verdict_cache, "_RACY_NS", 5_000_000)
    snapshot = _repo(hub, "Shards", _sharded((0, 1, 2)))
    waiting = snapshot.parent.parent / "blobs" / ("f" * 64 + ".incomplete")
    waiting.write_bytes(b"x")
    local = custom / "Local"
    local.mkdir()
    for name, data in _sharded((0, 1)).items():
        (local / name).write_bytes(data)
    last = local / "model-00003-of-00003.safetensors"
    last.touch()
    real_index = local_inventory.download_manifest.build_variant_state_index
    real_judge = local_inventory._apply_payload_partial
    done = []

    def finish_download(*args, **kwargs):
        if waiting.exists():
            waiting.unlink()
        return real_index(*args, **kwargs)

    def finish_copy(path, rows):
        if path == local and not done:
            done.append(path)
            last.write_bytes(b"weights")
        return real_judge(path, rows)

    monkeypatch.setattr(
        local_inventory.download_manifest, "build_variant_state_index", finish_download
    )
    monkeypatch.setattr(local_inventory, "_apply_payload_partial", finish_copy)
    _list(tmp_path)
    assert done and not waiting.exists()
    rows = _list(tmp_path)
    assert not rows["models--org--Shards"]["partial"]
    assert not rows["Local"]["partial"]


INDEX = "model.safetensors.index.json"


def test_a_locked_index_is_read_again_on_the_next_request(folders, tmp_path):
    _hub, custom = folders
    local = custom / "Local"
    local.mkdir()
    for name, data in _sharded((0, 1, 2)).items():
        (local / name).write_bytes(data)
    real_open = Path.open

    def refused(self, *args, **kwargs):
        if self.name == INDEX:
            raise PermissionError(13, "in use by another program", str(self))
        return real_open(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "open", refused)
        assert _list(tmp_path)["Local"]["partial"]
    assert not _list(tmp_path)["Local"]["partial"]


def test_an_answer_from_a_failed_listing_is_not_kept(folders, tmp_path, monkeypatch):
    hub, _custom = folders
    monkeypatch.setattr(partial_verdict_cache, "_RACY_NS", 1)
    blobs = _repo(hub, "Shards", _sharded((0, 1, 2))).parent.parent / "blobs"
    (blobs / ("f" * 64 + ".incomplete")).write_bytes(b"x")
    real_scandir, failed = os.scandir, []

    def scandir(path = "."):
        if Path(path) == blobs and not failed:
            failed.append(path)
            raise OSError(24, "Too many open files", str(path))
        return real_scandir(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        assert not _list(tmp_path)["models--org--Shards"]["partial"]
    assert failed
    assert _list(tmp_path)["models--org--Shards"]["partial"]


def test_an_index_rewritten_with_equal_size_and_time_is_read_again(folders, tmp_path):
    _hub, custom = folders
    local = custom / "Local"
    local.mkdir()
    for name, data in _sharded((0, 1, 2)).items():
        (local / name).write_bytes(data)
    assert not _list(tmp_path)["Local"]["partial"]
    index = local / INDEX
    stamp = index.stat()
    with index.open("r+b") as handle:
        handle.write(index.read_bytes().replace(b"00003-of", b"00009-of"))
    os.utime(index, ns = (stamp.st_atime_ns, stamp.st_mtime_ns))
    assert index.stat().st_size == stamp.st_size
    assert _list(tmp_path)["Local"]["partial"]


def _link_folder(link: Path, target: Path, kind: str) -> None:
    if kind == "junction":
        if os.name != "nt":
            pytest.skip("junctions exist on Windows only")
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return
    try:
        link.symlink_to(target, target_is_directory = True)
    except OSError:
        pytest.skip("no right to make links")


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_shards_behind_a_linked_folder_are_judged_on_every_request(folders, tmp_path, kind):
    _hub, custom = folders
    local, other = custom / "Local", tmp_path / "other"
    local.mkdir()
    other.mkdir()
    shards = [f"model-{index:05d}-of-00002.safetensors" for index in (1, 2)]
    weight_map = {"w0": "head.safetensors", **{name: f"weights/{name}" for name in shards}}
    (local / "config.json").write_bytes(_sharded(())["config.json"])
    (local / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    (local / "head.safetensors").write_bytes(b"weights")
    _link_folder(local / "weights", other, kind)
    (other / shards[0]).write_bytes(b"weights")
    assert _list(tmp_path)["Local"]["partial"]
    (other / shards[1]).write_bytes(b"weights")
    assert not _list(tmp_path)["Local"]["partial"]
    (other / shards[1]).unlink()
    assert _list(tmp_path)["Local"]["partial"]


def test_a_big_folder_that_is_no_model_is_not_listed_whole(folders, monkeypatch):
    _hub, custom = folders
    photos = custom / "photos"
    photos.mkdir()
    for index in range(250):
        (photos / f"{index}.png").touch()
    from utils.scan_memo import remembered, scan_memo

    with scan_memo():
        assert not local_inventory._has_immediate_model_signal(photos)
        assert remembered(("scan_folder", str(photos))) is None


def test_listing_helpers_answer_like_pathlib(tmp_path):
    from utils.scan_listing import (
        folder_entries,
        scan_exists,
        scan_is_dir,
        scan_is_file,
        tree_entries,
    )
    from utils.scan_memo import scan_memo

    for name in ("a/one/x.bin", "a/two/y.bin", "b/z.bin", "Config.json"):
        (tmp_path / name).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / name).write_bytes(b"1")
    names = ["Config.json", "config.json", "a", "gone", "..", "link", "dead"]
    try:
        (tmp_path / "link").symlink_to("a", target_is_directory = True)
        (tmp_path / "dead").symlink_to("nowhere")
    except OSError:
        names = names[:-2]
    paths = [Path(tmp_path.anchor), *(tmp_path / name for name in names)]
    plain = [(path.is_file(), path.is_dir(), path.exists()) for path in paths]

    def asked() -> list:
        return [(scan_is_file(path), scan_is_dir(path), scan_exists(path)) for path in paths]

    assert asked() == plain
    with scan_memo():
        assert asked() == plain
    with scan_memo():
        entries = folder_entries(tmp_path)
        folder_entries(Path(tmp_path.anchor))
        assert asked() == plain
        assert {entry.name: (entry.is_file(), entry.is_dir()) for entry in entries} == {
            path.name: (path.is_file(), path.is_dir()) for path in tmp_path.iterdir()
        }
        listed = [entry.path for entry in tree_entries(tmp_path)]
        found = list(tmp_path.rglob("*"))
        assert listed == found if sys.version_info >= (3, 13) else sorted(listed) == sorted(found)
        (tmp_path / "gone").write_bytes(b"1")
    assert scan_is_file(tmp_path / "gone")
    assert "gone" in {entry.name for entry in folder_entries(tmp_path)}


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_linked_folders_are_listed_like_pathlib(tmp_path, kind):
    from utils.scan_listing import folder_entries, tree_entries
    from utils.scan_memo import scan_memo

    root, target, gone = tmp_path / "root", tmp_path / "target", tmp_path / "gone"
    for folder in (root / "sub", target, gone):
        folder.mkdir(parents = True)
    (target / "x.gguf").write_bytes(b"1")
    _link_folder(root / "live", target, kind)
    _link_folder(root / "dead", gone, kind)
    _link_folder(root / "sub" / "loop", root, kind)
    gone.rmdir()
    with scan_memo():
        assert {
            entry.name: (entry.is_file(), entry.is_dir()) for entry in folder_entries(root)
        } == {path.name: (path.is_file(), path.is_dir()) for path in root.iterdir()}
        assert sorted(entry.path for entry in tree_entries(root)) == sorted(root.rglob("*"))


def test_relative_name_is_relative_to(tmp_path):
    from utils.scan_listing import relative_name
    for path, folder in [("a/b/c.gguf", "a"), ("a/c.gguf", "a"), ("a/c", "."), ("a", "a")]:
        for root in (Path(), tmp_path):
            path_, folder_ = root / path, root / folder
            assert relative_name(path_, folder_) == path_.relative_to(folder_).as_posix()
    with pytest.raises(ValueError):
        relative_name(tmp_path / "ab" / "c", tmp_path / "a")
