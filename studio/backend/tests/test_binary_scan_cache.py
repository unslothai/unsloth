# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io as io_module
import mmap
import os
import re
import sys
import threading
from pathlib import Path

import pytest

import builtins

import core.inference.llama_cpp as lc
from utils import llama_cpp_freshness as freshness

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

_ROLLBACK = b"\0%s: NemoChonk GDP layers roll back rejected drafts in place\n\0"
_MTP_FIX = b"\0NemoChonk MTP draft context keeps its indexer cache\0"
_ENVS = b"\0LLAMA_KV_HOST_FALLBACK\0LLAMA_FA_POS_MASK\0LLAMA_MOE_CACHE_PROMPT_REUSE\0"


def _keep_inode(path):
    """Linux may give the inode of a replaced file to the new one. Windows does not, and replaces no open file."""
    return open(path, "rb") if sys.platform != "win32" else io_module.BytesIO()


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
        return
    for name in (
        "_lib_matches",
        "_lib_cuda_toolkit",
        "_binary_has_marker",
        "_binary_has_any_marker",
    ):
        getattr(getattr(lc, name), "cache_clear", lambda: None)()
    getattr(lc, "_LINKED_LIB_NAMES_CACHE", {}).clear()


@pytest.fixture(autouse = True)
def _fresh_cache():
    _clear()
    yield
    _clear()


@pytest.fixture
def reads(monkeypatch):
    seen: list[str] = []
    real_open = builtins.open
    real_mmap = mmap.mmap

    def counting_open(
        path,
        mode = "r",
        *a,
        **k,
    ):
        if isinstance(path, (str, os.PathLike)) and "b" in mode and "r" in mode:
            seen.append(os.path.basename(os.fspath(path)))
        return real_open(path, mode, *a, **k)

    def counting_mmap(*a, **k):
        seen.append("<mmap>")
        return real_mmap(*a, **k)

    monkeypatch.setattr(builtins, "open", counting_open)
    monkeypatch.setattr(io_module, "open", counting_open)
    monkeypatch.setattr(mmap, "mmap", counting_mmap)
    return seen


def _lib(
    tmp_path: Path,
    data: bytes,
    name = "libllama.so.1.1.1",
) -> Path:
    lib = tmp_path / name
    lib.write_bytes(b"\x7fELF" + b"\0" * 64 + data + b"\0" * 64)
    link = tmp_path / "libllama.so.1"
    if not link.exists():
        link.symlink_to(name)
    return lib


def _markers(tmp_path: Path) -> dict[str, bool]:
    reads_env = lambda name: lc._lib_reads_env(tmp_path, lc._LLAMA_LIB_GLOBS, name)  # noqa: E731
    return {
        "rollback": lc._lib_dir_matches(
            tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE
        ),
        "mtp_fix": lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_FIX_RE),
        "kv_host": lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._KV_HOST_FALLBACK_RE),
        "qsa_rows": lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._QSA_KV_ROWS_RE),
        "fa_pos": reads_env("LLAMA_FA_POS_MASK"),
        "prompt_reuse": reads_env("LLAMA_MOE_CACHE_PROMPT_REUSE"),
        "made_up": reads_env("LLAMA_NOT_A_REAL_SWITCH"),
        "made_up_hit": reads_env("LLAMA_KV_HOST_FALLBACK"),
    }


def test_hits_and_misses(tmp_path):
    _lib(tmp_path, _ROLLBACK + _ENVS)
    assert _markers(tmp_path) == {
        "rollback": True,
        "mtp_fix": False,
        "kv_host": True,
        "qsa_rows": False,
        "fa_pos": True,
        "prompt_reuse": True,
        "made_up": False,
        "made_up_hit": True,
    }
    assert lc._llama_lib_has_nemochonk_rollback(str(tmp_path / "llama-server"))
    assert not lc._llama_lib_has_nemochonk_mtp_fix(str(tmp_path / "llama-server"))


def test_one_read_per_file_version_for_every_marker(tmp_path, reads):
    _lib(tmp_path, _ROLLBACK + _ENVS)
    first = _markers(tmp_path)
    assert reads.count("<mmap>") <= 4
    before = len(reads)
    for _ in range(20):
        assert _markers(tmp_path) == first
    assert len(reads) == before


def test_a_new_version_answers_every_marker_seen_so_far_in_one_read(tmp_path, reads):
    lib = _lib(tmp_path, _ROLLBACK + _ENVS)
    _markers(tmp_path)
    lib.write_bytes(b"\x7fELF" + _MTP_FIX + b"padding" * 4)
    before = reads.count("<mmap>")
    assert _markers(tmp_path) == {
        "rollback": False,
        "mtp_fix": True,
        "kv_host": False,
        "qsa_rows": False,
        "fa_pos": False,
        "prompt_reuse": False,
        "made_up": False,
        "made_up_hit": False,
    }
    assert reads.count("<mmap>") - before == 1


def test_in_place_rewrite_with_a_new_mtime_rescans(tmp_path):
    lib = _lib(tmp_path, _ROLLBACK)
    assert lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    st = lib.stat()
    data = lib.read_bytes().replace(b"roll back", b"rollXback")
    with open(lib, "r+b") as f:
        f.write(data)
    os.utime(lib, ns = (st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert lib.stat().st_ino == st.st_ino and lib.stat().st_size == st.st_size
    assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)


def test_in_place_rewrite_with_a_new_size_rescans(tmp_path):
    lib = _lib(tmp_path, _MTP_FIX)
    st = lib.stat()
    assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    with open(lib, "ab") as f:
        f.write(_ROLLBACK)
    os.utime(lib, ns = (st.st_atime_ns, st.st_mtime_ns))
    assert lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)


def test_replace_by_rename_with_the_same_mtime_and_size_rescans(tmp_path):
    lib = _lib(tmp_path, _ROLLBACK)
    assert lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    st = lib.stat()
    staged = tmp_path / "staged.tmp"
    staged.write_bytes(lib.read_bytes().replace(b"roll back", b"rollXback"))
    os.utime(staged, ns = (st.st_atime_ns, st.st_mtime_ns))
    held = _keep_inode(lib)
    try:
        os.replace(staged, lib)
        new = lib.stat()
        assert (new.st_size, new.st_mtime_ns) == (st.st_size, st.st_mtime_ns)
        assert new.st_ino != st.st_ino
        assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    finally:
        held.close()


def test_a_relinked_soname_and_a_new_library_are_seen(tmp_path):
    _lib(tmp_path, _MTP_FIX)
    assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    (tmp_path / "libllama.so.1.2.0").write_bytes(b"\x7fELF" + _ROLLBACK)
    link = tmp_path / "libllama.so.1"
    link.unlink()
    link.symlink_to("libllama.so.1.2.0")
    (tmp_path / "libllama.so.1.1.1").unlink()
    assert lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    (tmp_path / "libllama.so.1.2.0").unlink()
    link.unlink()
    assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)


def test_the_links_are_followed_once_until_they_name_another_file(tmp_path, monkeypatch):
    _lib(tmp_path, _ROLLBACK)
    _lib(tmp_path, _ENVS, "libllama.so.2")
    link = tmp_path / "libllama.so.1"
    followed, real = [], lc._binary_scan.file_identity
    monkeypatch.setattr(
        lc._binary_scan, "file_identity", lambda path: followed.append(path) or real(path)
    )

    def has():
        return [lc._binary_scan.contains(link, mark) for mark in (b"LLAMA_FA_POS_MASK", _ROLLBACK)]

    assert has() == [False, True]
    before = len(followed)
    assert has() == [False, True] and len(followed) == before
    link.unlink()
    link.symlink_to("libllama.so.2")
    assert has() == [True, False] and len(followed) > before


def test_a_switch_is_not_found_in_a_longer_name(tmp_path):
    _lib(tmp_path, b"\0LLAMA_ZZ_SWITCH_MIB\0")
    reads = [
        lc._lib_reads_env(tmp_path, lc._LLAMA_LIB_GLOBS, name)
        for name in ("LLAMA_ZZ_SWITCH", "LLAMA_ZZ_SWITCH_MIB")
    ]
    assert reads == [False, True]


def test_unreadable_files_fail_closed(tmp_path):
    assert not lc._lib_dir_matches(
        tmp_path / "missing", lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE
    )
    (tmp_path / "libllama.so").write_bytes(b"")
    assert not lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, lc._NEMOCHONK_MTP_ROLLBACK_RE)
    (tmp_path / "libllama.so.d").mkdir()
    assert not lc._lib_dir_matches(tmp_path, ("libllama.so*",), lc._NEMOCHONK_MTP_ROLLBACK_RE)
    assert lc._lib_cuda_toolkit(str(tmp_path / "nope.so"), 0, 0) is None
    assert binary_scan.search_groups(tmp_path / "libllama.so", lc._CUDA_TOOLKIT_STAMP_RE) is None


def test_cuda_toolkit_stamp_and_binary_markers(tmp_path, reads):
    cuda = tmp_path / "libggml-cuda.so"
    cuda.write_bytes(b"x\0Cuda compilation tools, release 13.0, V13.0.88\0")
    for _ in range(5):
        assert lc._ggml_cuda_toolkit(tmp_path) == (13, 0)
    server = tmp_path / "llama-server"
    server.write_bytes(b"\0libllama-common.so.1\0multi_gpu_split\0")
    for _ in range(5):
        assert lc._binary_has_marker(str(server), 0, 0, b"multi_gpu_split")
        assert not lc._binary_has_marker(str(server), 0, 0, b"nope")
        assert lc._binary_has_any_marker(str(server), 0, 0, (b"nope", b"multi_gpu_split"))
    assert reads.count("libggml-cuda.so") == 1
    assert reads.count("llama-server") <= 3


def test_concurrent_queries_read_once_and_agree(tmp_path, reads):
    _lib(tmp_path, _ROLLBACK + _ENVS)
    expected = None
    results: list = []
    errors: list = []
    start = threading.Barrier(16)

    def worker():
        try:
            start.wait()
            for _ in range(25):
                results.append(_markers(tmp_path))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target = worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    expected = _markers(tmp_path)
    assert all(r == expected for r in results)
    assert reads.count("<mmap>") <= 4


def test_cached_answers_hold_no_file_bytes(tmp_path):
    _lib(tmp_path, _ROLLBACK + b"A" * (1 << 20))
    _markers(tmp_path)
    for entry in binary_scan._results.values():
        for value in entry.values():
            assert value is None or isinstance(value, (bool, tuple))


def test_linked_library_names_are_read_once_per_server_version(tmp_path, reads):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\0libllama-common.so.0\0" * 4)
    lib = tmp_path / "libllama-common.so.0"
    lib.write_bytes(b"lib")
    for _ in range(3):
        assert lc._linked_llama_libs(server, tmp_path) == [lib]
    assert reads.count("llama-server") == 1
    lib.unlink()
    assert lc._linked_llama_libs(server, tmp_path) == []
    assert reads.count("llama-server") == 1


def test_probe_cache_key_moves_with_inode(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"one")
    st = binary.stat()
    key = lc.LlamaCppBackend._probe_cache_key(str(binary))
    staged = tmp_path / "new"
    staged.write_bytes(b"two")
    os.utime(staged, ns = (st.st_atime_ns, st.st_mtime_ns))
    held = _keep_inode(binary)
    try:
        os.replace(staged, binary)
        assert lc.LlamaCppBackend._probe_cache_key(str(binary)) != key
    finally:
        held.close()
    assert lc.LlamaCppBackend._probe_cache_key(str(tmp_path / "missing")) is None


def test_install_marker_is_reread_after_an_update(tmp_path):
    freshness._marker_cache.clear()
    bin_dir = tmp_path / "build" / "bin"
    bin_dir.mkdir(parents = True)
    binary = bin_dir / "llama-server"
    binary.write_bytes(b"x")
    marker = tmp_path / "UNSLOTH_PREBUILT_INFO.json"
    marker.write_text('{"release_tag": "b1"}')
    assert freshness.read_install_marker(str(binary))["release_tag"] == "b1"
    staged = tmp_path / "staged.json"
    staged.write_text('{"release_tag": "b2"}')
    os.replace(staged, marker)
    assert freshness.read_install_marker(str(binary))["release_tag"] == "b2"
    marker.unlink()
    assert freshness.read_install_marker(str(binary)) is None
    freshness._marker_cache.clear()


def test_the_dir_listing_cache_keys_on_the_directory(tmp_path):
    (tmp_path / "libllama.so").write_bytes(b"a")
    assert binary_scan.glob_dir(tmp_path, "libllama.so*") == [tmp_path / "libllama.so"]
    (tmp_path / "libllama.so.1").write_bytes(b"b")
    assert binary_scan.glob_dir(tmp_path, "libllama.so*") == [
        tmp_path / "libllama.so",
        tmp_path / "libllama.so.1",
    ]
    assert binary_scan.glob_dir(tmp_path / "missing", "libllama.so*") == []


@pytest.mark.parametrize(
    "pattern",
    [re.compile(rb"NemoChonk GDP layers roll back"), re.compile(rb"indexer_sel_rows")],
)
def test_answers_match_a_direct_regex_search(tmp_path, pattern):
    data = b"\x7fELF" + _ROLLBACK + b"\0indexer_sel_rows\0"
    _lib(tmp_path, data)
    assert lc._lib_dir_matches(tmp_path, lc._LLAMA_LIB_GLOBS, pattern) == (
        pattern.search(data) is not None
    )


@pytest.mark.skipif(binary_scan is None, reason = "new scanner only")
@pytest.mark.parametrize("window", [7, 64, 4 << 20])
def test_the_windowed_pass_agrees_with_a_whole_file_search(tmp_path, monkeypatch, window):
    import random

    monkeypatch.setattr(binary_scan, "_WINDOW", window)
    rng = random.Random(window)
    words = [b"LLAMA_A\0", b"GGML_CUDA_B\0", b"indexer_sel_rows", b"roll back rejected", b"zz"]
    queries = [
        *words,
        *(re.compile(re.escape(w)) for w in words),
        re.compile(rb"flash_attn_ext_banded\w*ggml_type8E"),
        re.compile(rb"release (\d)\.(\d)"),
        re.compile(rb"x[0-9]{2}y"),
        re.compile(rb"LLAMA_[AB]\x00"),
    ]
    for trial in range(12):
        parts = [bytes(rng.randrange(256) for _ in range(rng.randrange(1, 40))) for _ in range(20)]
        for w in rng.sample(
            words + [b"flash_attn_ext_banded_q8ggml_type8E", b"release 1.2", b"x42y"], 4
        ):
            parts.insert(rng.randrange(len(parts)), w)
        data = b"".join(parts)
        lib = tmp_path / f"lib{trial}.so"
        lib.write_bytes(data)
        got = binary_scan.contains_each(lib, queries)
        want = [
            (q in data) if isinstance(q, bytes) else q.search(data) is not None for q in queries
        ]
        assert got == want
        for q in queries[-2:]:
            m = q.search(data)
            assert binary_scan.search_groups(lib, q) == (m.groups() if m else None)


@pytest.mark.skipif(binary_scan is None, reason = "new scanner only")
def test_a_match_cut_by_the_window_end_waits_for_the_next_window(tmp_path, monkeypatch):
    monkeypatch.setattr(binary_scan, "_WINDOW", 8)
    data = b"a" * 9 + b"v123" + b"b" * 20
    lib = tmp_path / "libtail.so"
    lib.write_bytes(data)
    groups = re.compile(rb"v(\d{1,3})")
    lookahead = re.compile(rb"v1(?!2)")
    assert binary_scan.search_groups(lib, groups) == (b"123",)
    assert binary_scan.contains_each(lib, [lookahead, groups]) == [False, True]
