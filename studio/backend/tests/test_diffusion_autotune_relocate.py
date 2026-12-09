# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A kernel restored from a compile-cache bundle reads and writes its tuned config under this
process's inductor cache dir, not the dir of the process that compiled it."""

from __future__ import annotations

import ast
import os
import pickle
from pathlib import Path
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")
autotune_cache = pytest.importorskip("torch._inductor.runtime.autotune_cache")
cache_dir_utils = pytest.importorskip("torch._inductor.runtime.cache_dir_utils")

from core.inference import diffusion_aot_cache as aot  # noqa: E402

AutotuneCache = autotune_cache.AutotuneCache
# Torch that rebases unpickled paths itself (pytorch/pytorch#208677): the patch stands down, the behaviour holds.
PATCHED = not aot._torch_relocates(autotune_cache)
META = {
    "autotune_local_cache": True,
    "autotune_remote_cache": False,
    "coordinate_descent_tuning": False,
    "is_fbcode": False,
}


class _Config:
    kwargs = {"XBLOCK": 128}
    num_warps = 4
    num_stages = 1


def _heuristics():
    try:
        from torch._inductor.runtime import triton_heuristics
    except Exception:  # noqa: BLE001 - no triton on this build
        return None
    return triton_heuristics


@pytest.fixture(autouse = True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.delenv(aot._RELOCATE_ENV, raising = False)
    aot._uninstall_relocation()
    yield
    aot._uninstall_relocation()


def _dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Compile dir A sits in a holder that is made read-only once A is gone, as after a moved install."""
    holder = tmp_path / "old_home"
    return holder, holder / "inductor", tmp_path / "new_home" / "inductor"


def _lock(holder: Path) -> None:
    import shutil

    shutil.rmtree(holder / "inductor", ignore_errors = True)
    holder.mkdir(parents = True, exist_ok = True)
    holder.chmod(0o555)


@pytest.fixture
def unlock(tmp_path):
    yield
    holder = tmp_path / "old_home"
    if holder.exists():
        holder.chmod(0o755)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason = "POSIX non-root mode bits",
)
def test_unpickled_autotune_cache_saves_under_this_cache_dir(monkeypatch, tmp_path, unlock):
    holder, old, new = _dirs(tmp_path)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(old))
    blob = pickle.dumps(AutotuneCache.create(META, str(old / "ab" / "ckernel.py"), "h"))
    _lock(holder)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(new))

    assert aot.relocate_pickled_autotune_paths() is PATCHED
    restored = pickle.loads(blob)
    restored.save(_Config(), time_taken_ns = 1_000_000)

    key = restored.local_cache[1]
    assert os.path.dirname(key) == str(new / "ab")
    assert os.path.isfile(key)
    assert not (holder / "inductor").exists()


def test_unpickled_autotune_cache_keeps_its_path_when_the_dir_is_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "same"))
    cache = AutotuneCache.create(META, str(tmp_path / "same" / "ab" / "ckernel.py"), "h")
    assert aot.relocate_pickled_autotune_paths() is PATCHED
    assert pickle.loads(pickle.dumps(cache)).local_cache[1] == cache.local_cache[1]


def test_restored_kernel_hits_the_relocated_best_config(monkeypatch, tmp_path):
    heuristics = _heuristics()
    if heuristics is None:
        pytest.skip("no triton")
    # triton_heuristics imports without triton (triton_compat stubs).
    triton = pytest.importorskip("triton")
    tl = pytest.importorskip("triton.language")
    from torch._inductor.runtime.hints import DeviceProperties, HeuristicType

    @triton.jit
    def kernel(XBLOCK: tl.constexpr):
        pass

    configs = [triton.Config({"XBLOCK": x}, num_warps = 4, num_stages = 1) for x in (64, 128)]
    _, old, new = _dirs(tmp_path)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(old))
    tuner = heuristics.CachingAutotuner(
        fn = kernel,
        triton_meta = {
            "device": DeviceProperties(
                type = "cuda",
                index = 0,
                multi_processor_count = 1,
                cc = 80,
                warp_size = 32,
                max_threads_per_block = 1024,
            ),
            "signature": {},
            "constants": {},
        },
        configs = configs,
        save_cache_hook = None,
        mutated_arg_names = [],
        optimize_mem = True,
        heuristic_type = HeuristicType.POINTWISE,
        inductor_meta = META,
        filename = str(old / "ab" / "ckernel.py"),
    )
    tuner.prepare_for_pickle()
    blob = pickle.dumps(tuner)
    # What load_cache_artifacts restores: the tuned config under this process's cache dir.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(new))
    filename = str(new / "ab" / "ckernel.py")
    AutotuneCache.create(META, filename, heuristics.hash_configs(configs)).save(configs[1], 1000)

    assert aot.relocate_pickled_autotune_paths() is PATCHED
    restored = pickle.loads(blob)
    restored.restore_after_unpickle(old_values = None)
    results = [MagicMock(config = cfg) for cfg in configs]
    restored.compile_results = results
    restored.is_statically_launchable = lambda: True
    restored.recheck_autotune_cache(MagicMock(side_effect = AssertionError("unexpected compile")))

    assert restored.filename == filename
    assert restored.autotune_cache_info["autotune_cache_state"] == "hit"
    assert restored.compile_results == [results[1]]


def test_skipped_when_torch_relocates_itself(monkeypatch):
    stock = AutotuneCache.__dict__["__setstate__"]
    monkeypatch.setattr(
        cache_dir_utils,
        "relocate_to_cache_dir",
        lambda path: os.path.join(cache_dir_utils.cache_dir(), *path.split(os.sep)[-2:]),
        raising = False,
    )
    assert aot.relocate_pickled_autotune_paths() is False
    assert AutotuneCache.__dict__["__setstate__"] is stock


def test_skipped_when_unpickling_already_relocates(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "here"))
    stock = AutotuneCache.__dict__["__setstate__"]

    def fixed(self, state):
        stock(self, state)
        cache, key = self.local_cache
        self.local_cache = (
            cache,
            os.path.join(cache_dir_utils.cache_dir(), *key.split(os.sep)[-2:]),
        )

    monkeypatch.setattr(AutotuneCache, "__setstate__", fixed)
    assert aot.relocate_pickled_autotune_paths() is False
    assert AutotuneCache.__dict__["__setstate__"] is fixed


@pytest.mark.skipif(not PATCHED, reason = "torch rebases unpickled paths itself")
def test_env_off_and_idempotent(monkeypatch):
    stock = AutotuneCache.__dict__["__setstate__"]
    monkeypatch.setenv(aot._RELOCATE_ENV, "0")
    assert aot.relocate_pickled_autotune_paths() is False
    assert AutotuneCache.__dict__["__setstate__"] is stock
    monkeypatch.delenv(aot._RELOCATE_ENV)
    assert aot.relocate_pickled_autotune_paths() is True
    patched = AutotuneCache.__dict__["__setstate__"]
    assert aot.relocate_pickled_autotune_paths() is True
    assert AutotuneCache.__dict__["__setstate__"] is patched


def _calls(path: Path, func: str) -> set:
    for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            return {
                getattr(c.func, "attr", getattr(c.func, "id", None))
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
            }
    raise AssertionError(func)


def test_wired_into_both_compile_entry_points():
    inference = Path(aot.__file__).parent
    assert "relocate_pickled_autotune_paths" in _calls(
        inference / "diffusion_speed.py", "_compile_repeated_blocks"
    )
    assert "relocate_pickled_autotune_paths" in _calls(
        inference / "diffusion_compile_cache.py", "begin"
    )
