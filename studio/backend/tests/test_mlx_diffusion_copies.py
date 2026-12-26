# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Apple Silicon image engine writes gigabytes per GGUF: they are listed, cleared and replaced."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from core.inference import mlx_diffusion_backend as mb
from core.inference import mlx_diffusion_convert as conv
from core.inference import mlx_diffusion_copies as copies
from hub.services.models import account_access, deletion, local_model_actions
from hub.utils import hf_cache_state
from utils import cache_inventory

REPO = "unsloth/Z-Image-Turbo-GGUF"
Q4 = "z-image-turbo-Q4_0.gguf"
Q8 = "z-image-turbo-Q8_0.gguf"
BACKEND_DIR = Path(__file__).resolve().parents[1]

needs_locks = pytest.mark.skipif(sys.platform == "win32", reason = "the MLX engine has no Windows")


@pytest.fixture(autouse = True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(cache_inventory, "_size_cache", {})
    monkeypatch.setattr(cache_inventory, "_size_epochs", {})
    return tmp_path


def _finish(
    copy: Path,
    source: Path,
    size = 1000,
) -> Path:
    folder = copy / "transformer"
    folder.mkdir(parents = True, exist_ok = True)
    (folder / conv.OUTPUT_FILENAME).write_bytes(b"x" * size)
    stat = source.stat()
    (folder / conv.MARKER_FILENAME).write_text(
        json.dumps(
            {
                "converter_version": conv.CONVERTER_VERSION,
                "output_bytes": size,
                "source_size": stat.st_size,
                "source_mtime": stat.st_mtime,
            }
        ),
        encoding = "utf-8",
    )
    return copy


def _copy(
    revision: str,
    name: str,
    source: Path,
    repo = REPO,
    bits = 4,
) -> Path:
    return _finish(conv.cache_dir_for(repo, revision, name, dense_bits = bits), source)


def _source(
    root: Path,
    revision: str,
    name: str,
    body = b"GGUF",
) -> Path:
    path = root / "snapshots" / revision / name
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_bytes(body)
    return path


def _entry() -> dict:
    return cache_inventory.describe_cache(cache_inventory.definition_for("mlx_diffusion"))


def test_the_storage_page_lists_and_clears_the_converted_copies(home):
    assert _entry()["present"] is False
    source = _source(home / "hub", "a1", Q4)
    kept = _source(home / "base", "b1", "text_encoder/model.safetensors")
    copy = _copy("a1", Q4, source)
    _copy("a1", Q8, source)
    try:
        os.symlink(kept.parent, copy / "text_encoder", target_is_directory = True)
    except OSError:  # Windows without the right to create links
        pass
    entry = _entry()
    assert entry["present"] and entry["purgeable"] and not entry["opt_in"]
    assert entry["group"] == "models" and entry["size_bytes"] > 2000

    result = cache_inventory.purge_cache("mlx_diffusion")
    assert result["errors"] == [] and result["removed_entries"] == 2
    assert result["freed_bytes"] == entry["size_bytes"]
    assert _entry()["size_bytes"] == 0
    assert source.exists() and kept.read_bytes() == b"GGUF"


@needs_locks
def test_a_clear_leaves_the_copy_of_a_loaded_model(home):
    source = _source(home / "hub", "a1", Q4)
    loaded, idle = _copy("a1", Q4, source), _copy("a1", Q8, source)
    _dir, lease = conv.claim_copy(loaded, source_path = source)
    result = cache_inventory.purge_cache("mlx_diffusion")
    assert loaded.is_dir() and not idle.exists()
    assert len(result["errors"]) == 1 and "loaded image model" in result["errors"][0]
    del lease
    assert cache_inventory.purge_cache("mlx_diffusion")["errors"] == []
    assert not loaded.exists()


@needs_locks
def test_another_studio_process_keeps_its_copy(home):
    from core.inference.mlx_diffusion_copies import remove_copy

    copy = _copy("a1", Q4, _source(home / "hub", "a1", Q4))
    code = (
        "import sys; from pathlib import Path\n"
        "from core.inference.mlx_diffusion_copies import CopyLease\n"
        "lease = CopyLease(Path(sys.argv[1])); print('held', flush = True); sys.stdin.read()"
    )
    other = subprocess.Popen(
        [sys.executable, "-c", code, str(copy)],
        cwd = BACKEND_DIR,
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        text = True,
    )
    try:
        assert any(line.strip() == "held" for line in iter(other.stdout.readline, ""))
        assert remove_copy(copy) is False and conv.conversion_complete(copy)
    finally:
        # Killed, not closed: a crash must give the copy free as well.
        other.kill()
        other.communicate()
    assert remove_copy(copy) is True and not copy.exists()


def test_a_linked_cache_folder_is_never_followed(home):
    from core.inference.mlx_diffusion_copies import copies_root, list_copies

    source = _source(home / "hub", "a1", Q4)
    outside = home / "elsewhere"
    victim = _finish(outside / f"{conv._safe(REPO)}@a1" / "z-image-turbo-Q4_0-d4-bf16", source)
    copies_root().mkdir(parents = True)
    try:
        os.symlink(outside / victim.parent.name, copies_root() / victim.parent.name, True)
    except OSError:
        pytest.skip("no right to create links")
    assert list_copies(copies_root()) == []
    cache_inventory.purge_cache("mlx_diffusion")
    copies_root().joinpath(victim.parent.name).unlink()
    copies_root().rmdir()
    os.symlink(outside, copies_root(), True)
    assert list_copies(copies_root()) == [] and _entry()["purgeable"] is False
    assert "symlink" in cache_inventory.purge_cache("mlx_diffusion")["errors"][0]
    assert conv.conversion_complete(victim)


class _Runtime:
    def __init__(self):
        self.builds = []

    def build(self, model_path, **_kwargs):
        self.builds.append(Path(model_path))
        return {}

    def cache_text_encodings(self, _model):
        pass

    def free(self):
        pass


@pytest.fixture
def engine(home, monkeypatch):
    """The real load path; only the Hub, mflux and the tensor work are fakes."""
    base = home / "base"
    for sub in ("text_encoder", "tokenizer", "vae"):
        (base / sub).mkdir(parents = True)
    picked = {}
    converted = []

    def _convert(gguf, out_dir, **_kwargs):
        converted.append(Path(out_dir))
        _finish(Path(out_dir), Path(gguf))
        return {}

    monkeypatch.setattr(mb, "fetch_gguf", lambda *_a, **_k: str(picked["path"]))
    monkeypatch.setattr(mb, "fetch_base_snapshot", lambda *_a, **_k: str(base))
    monkeypatch.setattr(mb, "resolve_variant_base", lambda *_a, fallback, **_k: fallback)
    monkeypatch.setattr(mb, "resolve_int8_prefill", lambda *_a: ({}, None))
    monkeypatch.setattr(mb, "_link_base_components", lambda *_a: None)
    monkeypatch.setattr(mb.convert, "convert_gguf_to_mflux", _convert)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_PRECISION", "fp16")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_TE_BITS", "4")
    monkeypatch.setenv("UNSLOTH_DIFFUSION_MLX_DENSE_BITS", "4")
    runtime = _Runtime()
    backend = mb.MlxDiffusionBackend(runtime_factory = lambda: runtime)

    def load(path: Path) -> Path:
        picked["path"] = path
        backend.begin_load(REPO, gguf_filename = path.name, model_kind = "gguf")
        backend._load_thread.join(20)
        assert backend.load_progress()["phase"] == "ready", backend.load_progress()
        return runtime.builds[-1]

    return backend, load, converted


def test_a_changed_file_replaces_its_old_copy_and_keeps_the_other_quants(engine, home):
    backend, load, converted = engine
    hub = home / "hub"
    old = load(_source(hub, "a1", Q4))
    other_quant = load(_source(hub, "a1", Q8))
    other_repo = _copy("a1", Q4, hub / "snapshots" / "a1" / Q4, repo = "someone/Z-Image-GGUF")
    new = load(_source(hub, "b2", Q4, b"GGUF, changed"))
    assert len(converted) == 3 and new != old
    assert not old.exists()
    assert all(conv.conversion_complete(c) for c in (new, other_quant, other_repo))


def test_a_commit_that_left_the_file_alone_converts_nothing(engine, home):
    _backend, load, converted = engine
    hub = home / "hub"
    first = _source(hub, "a1", Q4)
    old = load(first)
    # A readme commit: the new snapshot links the same blob, so size and time are the same.
    second = _source(hub, "b2", Q4)
    os.utime(second, ns = (first.stat().st_atime_ns, first.stat().st_mtime_ns))
    assert load(second) == old and load(second) == old
    assert converted == [old] and conv.conversion_complete(old)


def test_two_full_copies_of_one_file_become_one(engine, home):
    _backend, load, converted = engine
    source = _source(home / "hub", "b2", Q4)
    old, new = _copy("a1", Q4, source), _copy("b2", Q4, source)
    other_bits, stale_bits = _copy("a1", Q4, source, bits = 8), _copy("a0", Q4, source, bits = 0)
    (stale_bits / "transformer" / conv.MARKER_FILENAME).unlink()
    assert load(source) == new and converted == []
    assert not old.exists() and not stale_bits.exists()
    assert conv.conversion_complete(other_bits)


def test_a_cleanup_that_fails_leaves_the_loaded_model(engine, home, monkeypatch):
    backend, load, _converted = engine
    source = _source(home / "hub", "b2", Q4)
    _copy("a1", Q4, source)

    def _broken(_copy):
        raise RuntimeError("disk went away")

    monkeypatch.setattr(conv, "remove_copy", _broken)
    load(source)
    assert backend.is_loaded and backend.load_progress()["error"] is None


@needs_locks
def test_a_loaded_model_holds_its_copy_until_it_is_unloaded(engine, home):
    from core.inference.mlx_diffusion_copies import remove_copy

    backend, load, _converted = engine
    copy = load(_source(home / "hub", "a1", Q4))
    assert remove_copy(copy) is False and copy.is_dir()
    backend.unload()
    assert remove_copy(copy) is True


@needs_locks
def test_a_failed_load_gives_its_copy_free(engine, home, monkeypatch):
    from core.inference.mlx_diffusion_copies import remove_copy

    backend, load, _converted = engine
    copy = load(_source(home / "hub", "a1", Q4))
    backend.unload()

    def _boom(*_a, **_k):
        raise RuntimeError("no memory")

    monkeypatch.setattr(backend._rt(), "build", _boom)
    with pytest.raises(AssertionError, match = "error"):
        load(home / "hub" / "snapshots" / "a1" / Q4)
    assert remove_copy(copy) is True


@needs_locks
def test_a_load_waits_for_a_delete_and_converts_again(home):
    import fcntl

    source = _source(home / "hub", "a1", Q4)
    copy = _copy("a1", Q4, source)
    fd = os.open(copy, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    claimed = []
    worker = threading.Thread(
        target = lambda: claimed.append(conv.claim_copy(copy, source_path = source))
    )
    worker.start()
    time.sleep(0.2)
    assert claimed == []
    shutil.rmtree(copy)
    os.close(fd)
    worker.join(10)
    folder, lease = claimed[0]
    assert folder == copy and copy.is_dir() and not conv.conversion_complete(copy)
    assert os.path.samestat(os.fstat(lease._fd), os.stat(copy))


@pytest.fixture
def hub_cache(home, monkeypatch):
    roots = [home / "hub", home / "old_hub"]
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *_a, **_k: roots)
    monkeypatch.setattr(account_access, "require_installation_owner", lambda: None)
    return [root / ("models--" + REPO.replace("/", "--")) for root in roots]


def test_deleting_one_quant_takes_only_its_copy(hub_cache):
    active, _old = hub_cache
    source = _source(active, "a1", Q4)
    _source(active, "a1", Q8)
    gone, kept = _copy("a1", Q4, source), _copy("a1", Q8, source)
    source.unlink()
    deletion._remove_mlx_copies([REPO.lower()])
    assert not gone.exists() and kept.is_dir()


def test_a_copy_stays_while_another_cache_folder_holds_the_file(hub_cache):
    active, old = hub_cache
    source = _source(old, "a1", Q4)
    active.mkdir(parents = True)
    copy = _copy("a1", Q4, source)
    neighbour = _copy("a1", Q4, source, repo = REPO + "-v2")
    deletion._remove_mlx_copies([REPO])
    assert copy.is_dir()
    source.unlink()
    deletion._remove_mlx_copies([REPO])
    assert not copy.exists() and not copy.parent.exists() and neighbour.is_dir()


@pytest.mark.parametrize("fails", [False, True])
def test_the_delete_route_removes_the_copies(hub_cache, monkeypatch, fails):
    active, _old = hub_cache
    copy = _copy("a1", Q4, _source(active, "a1", Q4))

    def _delete(repo_id, *_a, **_k):
        (active / "snapshots" / "a1" / Q4).unlink()
        return {"status": "deleted", "repo_id": repo_id}

    monkeypatch.setattr(deletion, "_delete_cached_model_blocking", _delete)
    if fails:

        def _broken(*_a):
            raise OSError("disk went away")

        monkeypatch.setattr(deletion, "_remove_mlx_copies", _broken)
    result = asyncio.run(deletion.delete_cached_model_response(REPO))
    assert result == {"status": "deleted", "repo_id": REPO}
    assert copy.exists() is fails


def test_deleting_a_local_file_or_folder_takes_its_copies(home):
    folder = home / "models" / "z"
    folder.mkdir(parents = True)
    for name in (Q4, Q8):
        (folder / name).write_bytes(b"GGUF")
    first = _copy("local-1-1", Q4, folder / Q4, repo = str(folder))
    second = _copy("local-1-1", Q8, folder / Q8, repo = str(folder))
    local_model_actions._remove_mlx_copies(folder / Q4)
    assert not first.exists() and second.is_dir()
    local_model_actions._remove_mlx_copies(folder)
    assert not second.exists()


ODD_NAMES = [
    ("/Users/me/モデル", "/Users/me/模型"),
    ("/Users/me/my models", "/Users/me/my_models"),
    ("/Users/me/a--b", "/Users/me/a/b"),
    ("/Users/me/" + "x" * 300 + "1", "/Users/me/" + "x" * 300 + "2"),
    ("/Users/me/🎨", "/Users/me/🖼"),
]


@pytest.mark.parametrize(("one", "two"), ODD_NAMES)
def test_odd_names_never_share_a_copy(home, one, two):
    source = _source(home / "hub", "a1", Q4)
    mine, other = _copy("local-1-1", Q4, source, repo = one), _copy("local-2-2", Q4, source, repo = two)
    conv.remove_replaced_copies(other, source_path = source)
    assert mine.is_dir() and copies.list_copies(copies.copies_root(), [one]) == [mine]
    first, second = (Path(p).name + ".gguf" for p in (one, two))
    mine, other = _copy("a1", first, source), _copy("b2", second, source)
    if first != second:
        conv.remove_replaced_copies(other, source_path = source)
        assert mine.is_dir() and copies.file_key(first) == copies.file_key_of(mine)
    assert all(len(c.name.encode()) <= 255 for c in (mine, mine.parent))


def test_composed_and_decomposed_names_are_one_file():
    assert (
        copies.safe_name("mode\u0301le").split("~")[1]
        == copies.safe_name("mod\u00e9le").split("~")[1]
    )


def _add_everything_studio_writes(copy: Path, base: Path) -> None:
    for name in ("text_encoder", "tokenizer", "vae"):
        (base / name).mkdir(parents = True, exist_ok = True)
        (base / name / "model.safetensors").write_bytes(b"base")
        os.symlink(base / name, copy / name, target_is_directory = True)
    te = "unsloth_text_encoder_q4-0123456789ab.safetensors"
    (copy / te).write_bytes(b"t" * 70)
    (copy / (te + ".partial.safetensors")).write_bytes(b"t" * 30)
    (copy / "transformer" / ".0.safetensors.123.tmp").write_bytes(b"p" * 50)
    (copy / ".DS_Store").write_bytes(b"d" * 5)


@needs_locks
def test_files_that_studio_did_not_write_stay(home):
    source = _source(home / "hub", "a1", Q4)
    copy = _copy("a1", Q4, source)
    _add_everything_studio_writes(copy, home / "base")
    root = copies.copies_root()
    mine = [
        copy / "my-model.gguf",
        copy / "transformer" / "diffusion_model.safetensors",
        copy.parent / "notes.txt",
        copy.parent / "other" / "0.safetensors",
        root / "models--someone--x" / "snapshots" / "model.gguf",
        root / "a@b" / "transformer" / "0.safetensors",
        root / "loose.gguf",
    ]
    for path in mine:
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"mine")
    size = _entry()["size_bytes"]
    result = cache_inventory.purge_cache("mlx_diffusion")
    assert result["errors"] == [] and result["freed_bytes"] == size > 1150
    assert all(path.read_bytes() == b"mine" for path in mine)
    assert sorted(p.name for p in copy.rglob("*")) == sorted(
        ["my-model.gguf", "transformer", "diffusion_model.safetensors"]
    )
    assert len(list((home / "base").rglob("*.safetensors"))) == 3 and source.exists()
    assert _entry()["size_bytes"] == 0


@needs_locks
@pytest.mark.parametrize("linked", ["transformer", "0.safetensors", "copy"])
def test_links_inside_or_to_a_copy_are_cut_not_followed(home, linked):
    source = _source(home / "hub", "a1", Q4)
    copy = _copy("a1", Q4, source)
    target = {"transformer": copy / "transformer", "copy": copy}.get(
        linked, copy / "transformer" / "0.safetensors"
    )
    outside = home / "disk2" / target.name
    outside.parent.mkdir()
    shutil.move(target, outside)
    os.symlink(outside, target)
    size = _entry()["size_bytes"]
    assert cache_inventory.purge_cache("mlx_diffusion")["freed_bytes"] == size < 1000
    kept = [p for p in (outside, *outside.rglob("*")) if p.name == "0.safetensors"]
    assert len(kept) == 1 and kept[0].stat().st_size == 1000


@needs_locks
def test_a_cache_folder_moved_to_another_disk_is_cleared_there(home, monkeypatch):
    source = _source(home / "hub", "a1", Q4)
    copy = _copy("a1", Q4, source)
    (copies.copies_root().parent / "mine.gguf").write_bytes(b"mine")
    moved = home / "disk2" / "cache"
    moved.parent.mkdir()
    shutil.move(copies.copies_root().parent, moved)
    os.symlink(moved, copies.copies_root().parent)
    # A Hugging Face cache that shares the folder.
    monkeypatch.setenv("HF_HUB_CACHE", str(moved / "hub"))
    model = _source(moved / "hub" / "models--a--b", "a1", Q4)
    size = _entry()["size_bytes"]
    result = cache_inventory.purge_cache("mlx_diffusion")
    assert result["errors"] == [] and result["freed_bytes"] == size > 1000
    assert not copy.exists() and model.exists() and (moved / "mine.gguf").exists()


@needs_locks
def test_a_hugging_face_cache_inside_the_copy_folder_blocks_the_clear(home, monkeypatch):
    copy = _copy("a1", Q4, _source(home / "hub", "a1", Q4))
    monkeypatch.setenv("HF_HOME", str(copies.copies_root()))
    assert _entry()["purgeable"] is False
    result = cache_inventory.purge_cache("mlx_diffusion")
    assert result["errors"] and result["freed_bytes"] == 0 and conv.conversion_complete(copy)


CONVERT = """
import sys, time
from pathlib import Path
from core.inference import mlx_diffusion_convert as conv
gguf, out = Path(sys.argv[1]), Path(sys.argv[2])
out, lease = conv.claim_copy(out, source_path = gguf)
def progress(done, total):
    if done == 1:
        print("writing", flush = True)
        time.sleep(float(sys.argv[3]))
conv.convert_gguf_to_mflux(gguf, out, dense_bits = 0, progress = progress)
print("done", flush = True)
"""


def _converting(source: Path, copy: Path, pause: float) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-c", CONVERT, str(source), str(copy), str(pause)],
        cwd = BACKEND_DIR,
        stdout = subprocess.PIPE,
        text = True,
    )
    assert any(line.strip() == "writing" for line in iter(process.stdout.readline, ""))
    return process


def _small_gguf(path: Path) -> Path:
    import numpy as np
    from gguf import GGUFWriter

    path.parent.mkdir(parents = True, exist_ok = True)
    writer = GGUFWriter(str(path), "z_image")
    for index in range(3):
        writer.add_tensor(f"norm{index}.weight", np.ones((4, 32), dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@needs_locks
def test_a_copy_that_another_process_writes_is_left_until_it_crashes(home):
    source = _small_gguf(home / "hub" / "snapshots" / "a1" / Q4)
    copy = conv.cache_dir_for(REPO, "a1", Q4, dense_bits = 0)
    writer = _converting(source, copy, 60)
    try:
        part = next((copy / "transformer").glob(".0.safetensors.*.tmp"))
        result = cache_inventory.purge_cache("mlx_diffusion")
        assert result["freed_bytes"] == 0 and len(result["errors"]) == 1 and part.exists()
    finally:
        writer.kill()
        writer.communicate()
    assert part.exists() and not conv.conversion_complete(copy)
    conv.convert_gguf_to_mflux(source, copy)
    assert not part.exists() and conv.conversion_complete(copy, source_path = source)
    size = _entry()["size_bytes"]
    assert size > 0 and cache_inventory.purge_cache("mlx_diffusion")["freed_bytes"] == size


@needs_locks
def test_two_processes_that_convert_one_file_both_finish(home):
    source = _small_gguf(home / "hub" / "snapshots" / "a1" / Q4)
    copy = conv.cache_dir_for(REPO, "a1", Q4, dense_bits = 0)
    writers = [_converting(source, copy, 1) for _ in range(2)]
    conv._remove_crashed_parts(copy / "transformer")
    assert [w.communicate(timeout = 60)[0].strip() for w in writers] == ["done", "done"]
    assert conv.conversion_complete(copy, source_path = source)
    assert not list((copy / "transformer").glob(".*.tmp"))


def test_an_interrupted_conversion_keeps_the_finished_file(home):
    source = _small_gguf(home / "hub" / "snapshots" / "a1" / Q4)
    copy = conv.cache_dir_for(REPO, "a1", Q4, dense_bits = 0)
    conv.convert_gguf_to_mflux(source, copy)
    stop = threading.Event()
    stop.set()
    with pytest.raises(RuntimeError, match = "cancelled"):
        conv.convert_gguf_to_mflux(source, copy, cancel_event = stop)
    assert conv.conversion_complete(copy, source_path = source)


@needs_locks
@pytest.mark.parametrize("step", ["convert", "build", "cancel"])
def test_a_load_that_does_not_finish_keeps_the_last_good_copy(engine, home, monkeypatch, step):
    backend, load, _converted = engine
    good = load(_source(home / "hub", "a1", Q4))
    backend.unload()

    def _boom(*_a, **_k):
        if step == "cancel":
            backend._cancel_event.set()
            return {}
        raise RuntimeError("disk full")

    if step == "build":
        monkeypatch.setattr(backend._rt(), "build", _boom)
    else:
        monkeypatch.setattr(mb.convert, "convert_gguf_to_mflux", _boom)
    with pytest.raises(AssertionError):
        load(_source(home / "hub", "b2", Q4, b"GGUF, changed"))
    assert conv.conversion_complete(good)


@needs_locks
def test_a_delete_that_stops_half_way_leaves_nothing_that_looks_finished(home, monkeypatch):
    source = _source(home / "hub", "a1", Q4)
    copy = _copy("a1", Q4, source)
    size = _entry()["size_bytes"]
    unlink = Path.unlink

    def _refuse(path, *a, **k):
        if path.name == conv.OUTPUT_FILENAME:
            raise PermissionError(13, "refused", str(path))
        unlink(path, *a, **k)

    monkeypatch.setattr(Path, "unlink", _refuse)
    result = cache_inventory.purge_cache("mlx_diffusion")
    assert "Could not remove" in result["errors"][0]
    assert result["freed_bytes"] == size - _entry()["size_bytes"] < 1000
    assert not conv.conversion_complete(copy)


@needs_locks
def test_a_disk_without_locks_keeps_its_copies(home, monkeypatch):
    import errno
    import fcntl

    def _unsupported(*_a):
        raise OSError(errno.ENOTSUP, "not supported")

    source = _source(home / "hub", "a1", Q4)
    copy = _copy("a1", Q4, source)
    monkeypatch.setattr(fcntl, "flock", _unsupported)
    assert conv.claim_copy(copy, source_path = source)[0] == copy
    result = cache_inventory.purge_cache("mlx_diffusion")
    assert result["freed_bytes"] == 0 and result["errors"] and conv.conversion_complete(copy)
