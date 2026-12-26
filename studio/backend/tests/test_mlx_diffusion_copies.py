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
