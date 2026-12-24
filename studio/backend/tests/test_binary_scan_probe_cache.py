# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Probe-output cache, file-name marker families, and the scanners routed through binary_scan."""

from __future__ import annotations

import os
import re
import types

import pytest

from utils import binary_scan


@pytest.fixture(autouse = True)
def _fresh():
    binary_scan.clear()
    binary_scan.map_counts.clear()
    yield
    binary_scan.clear()


def _bump_mtime(path, delta_ns = 1_000_000_000):
    st = os.stat(path)
    os.utime(path, ns = (st.st_atime_ns, st.st_mtime_ns + delta_ns))


def _counter():
    calls = []

    def compute():
        calls.append(1)
        return f"out{len(calls)}"

    return calls, compute


def test_probe_hits_cache_on_second_call(tmp_path):
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"\x7fELF" + b"\0" * 64)
    calls, compute = _counter()
    assert binary_scan.probe(exe, "help", compute) == "out1"
    assert binary_scan.probe(exe, "help", compute) == "out1"
    assert len(calls) == 1


def test_probe_reruns_after_touch_and_after_replace(tmp_path):
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"v1" * 100)
    calls, compute = _counter()
    binary_scan.probe(exe, "help", compute)
    _bump_mtime(exe)
    assert binary_scan.probe(exe, "help", compute) == "out2"
    # Same size and a restored mtime (cp -p / archive extract): the new inode still re-probes.
    st = os.stat(exe)
    new = tmp_path / "staged"
    new.write_bytes(b"v2" * 100)
    os.utime(new, ns = (st.st_atime_ns, st.st_mtime_ns))
    os.replace(new, exe)
    assert binary_scan.probe(exe, "help", compute) == "out3"
    assert binary_scan.probe(exe, "help", compute) == "out3"
    assert len(calls) == 3


def test_probe_keyed_on_env(tmp_path):
    exe = tmp_path / "sd-cli"
    exe.write_bytes(b"x")
    calls, compute = _counter()
    a = binary_scan.env_key({"LD_LIBRARY_PATH": "/a", "HOME": "/h"})
    b = binary_scan.env_key({"LD_LIBRARY_PATH": "/b", "HOME": "/h"})
    assert binary_scan.probe(exe, "v", compute, extra = a) == "out1"
    assert binary_scan.probe(exe, "v", compute, extra = b) == "out2"
    assert binary_scan.probe(exe, "v", compute, extra = b) == "out2"
    assert binary_scan.env_key({"X": "1", "Y": "2"}, ["Y"]) == (("Y", "2"),)


def test_probe_keeps_only_accepted_values_and_honours_ttl(tmp_path, monkeypatch):
    exe = tmp_path / "sd-server"
    exe.write_bytes(b"x")
    calls = []

    def failing():
        calls.append(1)
        return None

    binary_scan.probe(exe, "v", failing, keep = lambda v: v is not None)
    binary_scan.probe(exe, "v", failing, keep = lambda v: v is not None)
    assert len(calls) == 2
    now = [1000.0]
    monkeypatch.setattr(binary_scan.time, "monotonic", lambda: now[0])
    calls2, compute = _counter()
    binary_scan.probe(exe, "t", compute, ttl = 10)
    now[0] += 5
    binary_scan.probe(exe, "t", compute, ttl = 10)
    assert len(calls2) == 1
    now[0] += 20
    binary_scan.probe(exe, "t", compute, ttl = 10)
    assert len(calls2) == 2


def test_probe_never_caches_bare_names_or_missing_files(tmp_path):
    calls, compute = _counter()
    binary_scan.probe("llama-server", "help", compute)
    binary_scan.probe("llama-server", "help", compute)
    binary_scan.probe(tmp_path / "missing", "help", compute)
    binary_scan.probe(tmp_path / "missing", "help", compute)
    assert len(calls) == 4


def test_name_family_answers_later_markers_from_one_read(tmp_path):
    lib = tmp_path / "libggml-zzz.so.1"
    lib.write_bytes(b"\0" * 4096 + b"ENV_A\0" + b"\0" * 4096 + b"ENV_C\0")
    binary_scan.register(("libggml-zzz.so*",), b"ENV_A\0", b"ENV_B\0", b"ENV_C\0")
    # Asked without a family and one marker at a time, as unrelated callers do.
    assert binary_scan.contains(lib, b"ENV_A\0") is True
    assert binary_scan.contains(lib, b"ENV_B\0") is False
    assert binary_scan.contains(lib, b"ENV_C\0") is True
    assert binary_scan.map_counts == {os.path.realpath(lib): 1}


def test_updated_file_answers_every_past_marker_in_one_read(tmp_path):
    lib = tmp_path / "libunregistered.so"
    lib.write_bytes(b"M1\0")
    for marker in (b"M1\0", b"M2\0", re.compile(rb"M3\0")):
        binary_scan.contains(lib, marker)
    assert binary_scan.map_counts[os.path.realpath(lib)] == 3
    lib.write_bytes(b"M2\0M3\0xx")
    _bump_mtime(lib)
    binary_scan.map_counts.clear()
    assert binary_scan.contains(lib, b"M1\0") is False
    assert binary_scan.contains(lib, b"M2\0") is True
    assert binary_scan.contains(lib, re.compile(rb"M3\0")) is True
    assert binary_scan.map_counts == {os.path.realpath(lib): 1}


def test_contains_each_or_none_tells_unreadable_apart(tmp_path):
    assert binary_scan.contains_each_or_none(tmp_path / "missing", [b"x"]) is None
    f = tmp_path / "sd"
    f.write_bytes(b"abc")
    assert binary_scan.contains_each_or_none(f, [b"b", b"z"]) == [True, False]


def test_sd_cpp_markers_and_cudnn_scan_share_one_read(tmp_path):
    from core.inference import sd_cpp_backend as bk
    from core.inference import sd_cpp_cudnn as cd

    exe = tmp_path / "sd-server"
    exe.write_bytes(
        b"\0" * 8192 + b"qwen_image_2_1\0GGML_CUDA_CUDNN_LIB\0libcudart.so.12\0" + b"\0" * 64
    )
    assert bk.binary_carries_marker(str(exe), "qwen_image_2_1") is True
    assert bk.binary_carries_marker(str(exe), "MOSS-Image", unreadable = False) is False
    assert cd._scan_file(exe) == (True, 12)
    assert binary_scan.map_counts[os.path.realpath(exe)] == 1
    # A rebuilt binary is read again.
    exe.write_bytes(b"\0" * 8192 + b"MOSS-Image\0libcudart.so.13\0" + b"\0" * 64)
    _bump_mtime(exe)
    assert bk.binary_carries_marker(str(exe), "MOSS-Image", unreadable = False) is True
    assert cd._scan_file(exe) == (False, 13)
    assert binary_scan.map_counts[os.path.realpath(exe)] == 2


def test_elf_needed_parsed_once_per_file_version(tmp_path, monkeypatch):
    from core.inference import sd_cpp_cudnn as cd

    f = tmp_path / "libggml-cuda.so"
    f.write_bytes(b"not an elf")
    calls = []
    real = cd._parse_elf_needed
    monkeypatch.setattr(cd, "_parse_elf_needed", lambda p: calls.append(p) or real(p))
    assert cd._elf_needed(f) is None
    assert cd._elf_needed(f) is None
    assert len(calls) == 1
    _bump_mtime(f)
    cd._elf_needed(f)
    assert len(calls) == 2


def test_server_runnable_probe_cached_only_when_decisively_runnable(tmp_path, monkeypatch):
    from core.inference import sd_cpp_backend as bk

    exe = tmp_path / "sd-server"
    exe.write_bytes(b"x")
    runs = []
    rc = [0]

    def fake_run(cmd, **kw):
        runs.append(cmd)
        return types.SimpleNamespace(returncode = rc[0], stdout = b"", stderr = b"")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(bk, "note_native_start_failure", lambda *a, **k: None)
    rc[0] = 127
    assert bk._server_binary_runnable(str(exe)) is False
    assert bk._server_binary_runnable(str(exe)) is False
    assert len(runs) == 2, "an unrunnable verdict is never cached"
    rc[0] = 0
    assert bk._server_binary_runnable(str(exe)) is True
    assert bk._server_binary_runnable(str(exe)) is True
    assert len(runs) == 3
    # A library added beside the binary changes the bin dir: re-probe.
    (tmp_path / "libstable-diffusion.so").write_bytes(b"x")
    assert bk._server_binary_runnable(str(exe)) is True
    assert len(runs) == 4
    _bump_mtime(exe)
    assert bk._server_binary_runnable(str(exe)) is True
    assert len(runs) == 5


def test_sd_cli_version_shared_across_engines(tmp_path, monkeypatch):
    from core.inference import sd_cpp_engine as eng

    exe = tmp_path / "sd-cli"
    exe.write_bytes(b"x")
    runs = []

    def fake_run(cmd, **kw):
        runs.append(kw.get("env", {}).get("UNSLOTH_TEST_MARK"))
        return types.SimpleNamespace(returncode = 0, stdout = "stable-diffusion.cpp v1\n", stderr = "")

    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    monkeypatch.delenv("UNSLOTH_TEST_MARK", raising = False)
    assert eng.SdCppEngine(binary = str(exe)).version() == "stable-diffusion.cpp v1"
    assert eng.SdCppEngine(binary = str(exe)).version() == "stable-diffusion.cpp v1"
    assert len(runs) == 1
    monkeypatch.setenv("UNSLOTH_TEST_MARK", "1")
    eng.SdCppEngine(binary = str(exe)).version()
    assert len(runs) == 2, "a different child env re-probes"


def test_embed_help_text_invalidated_by_binary_update(tmp_path, monkeypatch):
    from core.rag import embed_llama_server as mod

    exe = tmp_path / "llama-server"
    exe.write_bytes(b"x")
    outs = ["--embedding", "--embedding --pooling"]
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        return types.SimpleNamespace(stdout = outs[len(runs) - 1], stderr = "", returncode = 0)

    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod.LlamaServerBackend._help_text(str(exe)) == "--embedding"
    assert mod.LlamaServerBackend._help_text(str(exe)) == "--embedding"
    _bump_mtime(exe)
    assert mod.LlamaServerBackend._help_text(str(exe)) == "--embedding --pooling"
    assert len(runs) == 2


@pytest.mark.parametrize(
    "module, fn",
    [
        ("utils.llama_cpp_update", "_installed_build_number"),
        ("utils.whisper_cpp_update", "_installed_whisper_version"),
    ],
)
def test_version_probes_cached_per_binary_version(tmp_path, monkeypatch, module, fn):
    import importlib

    mod = importlib.import_module(module)
    exe = tmp_path / "server"
    exe.write_bytes(b"x")
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        return types.SimpleNamespace(
            stdout = "version: 9000 (abc1234)\nv1.2.3\n", stderr = "", returncode = 0
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    first = getattr(mod, fn)(str(exe))
    assert first is not None
    assert getattr(mod, fn)(str(exe)) == first
    assert len(runs) == 1
    _bump_mtime(exe)
    getattr(mod, fn)(str(exe))
    assert len(runs) == 2


def test_ptxas_release_cached_per_file_version(tmp_path, monkeypatch):
    from core.inference import flashinfer_import as fi

    exe = tmp_path / "ptxas"
    exe.write_bytes(b"x")
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        return types.SimpleNamespace(stdout = b"Cuda compilation tools, release 13.0, V13.0.88")

    monkeypatch.setattr(fi.subprocess, "run", fake_run)
    assert fi.ptxas_release(str(exe)) == (13, 0)
    assert fi.ptxas_release(str(exe)) == (13, 0)
    assert len(runs) == 1
    _bump_mtime(exe)
    fi.ptxas_release(str(exe))
    assert len(runs) == 2


def test_audio_cpp_probe_key_catches_same_mtime_replace(tmp_path, monkeypatch):
    from core.inference import audio_cpp_server as srv

    exe = tmp_path / "audio-server"
    exe.write_bytes(b"a" * 10)
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        return types.SimpleNamespace(
            stdout = "backends: cpu,cuda\n", stderr = b"--request-path", returncode = 0
        )

    monkeypatch.setattr(srv.subprocess, "run", fake_run)
    monkeypatch.setattr(srv, "child_env", lambda b: {})
    srv._compiled_cache.clear()
    assert srv.compiled_backends(str(exe)) == frozenset({"cpu", "cuda"})
    srv.compiled_backends(str(exe))
    assert len(runs) == 1
    st = os.stat(exe)
    new = tmp_path / "staged"
    new.write_bytes(b"b" * 10)
    os.utime(new, ns = (st.st_atime_ns, st.st_mtime_ns))
    os.replace(new, exe)
    srv.compiled_backends(str(exe))
    assert len(runs) == 2
    assert binary_scan.file_identity(exe) in srv._compiled_cache


def test_glob_dir_does_not_trust_a_listing_younger_than_the_timestamp_tick(tmp_path):
    (tmp_path / "libggml-cuda.so").write_bytes(b"a")
    assert binary_scan.glob_dir(tmp_path, "libggml*.so*") == [tmp_path / "libggml-cuda.so"]
    assert not binary_scan._globs, "a just-modified directory is listed again next time"
    old = os.stat(tmp_path).st_mtime_ns - 60_000_000_000
    os.utime(tmp_path, ns = (old, old))
    binary_scan.glob_dir(tmp_path, "libggml*.so*")
    assert binary_scan._globs


def _failing_then_ok(ok_stdout, fail_stdout = "error while loading shared libraries"):
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        if len(runs) == 1:
            return types.SimpleNamespace(stdout = fail_stdout, stderr = "", returncode = 127)
        return types.SimpleNamespace(stdout = ok_stdout, stderr = "", returncode = 0)

    return runs, fake_run


@pytest.mark.parametrize(
    "module, fn, ok",
    [
        ("utils.llama_cpp_update", "_installed_build_number", "version: 9000 (abc1234)\n"),
        ("utils.whisper_cpp_update", "_installed_whisper_version", "v1.2.3\n"),
    ],
)
def test_failed_version_probe_is_never_cached(tmp_path, monkeypatch, module, fn, ok):
    import importlib

    mod = importlib.import_module(module)
    exe = tmp_path / "server"
    exe.write_bytes(b"x")
    runs, fake_run = _failing_then_ok(ok)
    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert getattr(mod, fn)(str(exe)) is None
    # Repaired outside the binary (a library installed): the same file now answers.
    assert getattr(mod, fn)(str(exe)) is not None
    assert getattr(mod, fn)(str(exe)) is not None
    assert len(runs) == 2


def test_failed_embed_help_is_never_cached(tmp_path, monkeypatch):
    from core.rag import embed_llama_server as mod

    exe = tmp_path / "llama-server"
    exe.write_bytes(b"x")
    runs, fake_run = _failing_then_ok("--embedding")
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert "--embedding" not in mod.LlamaServerBackend._help_text(str(exe))
    assert mod.LlamaServerBackend._help_text(str(exe)) == "--embedding"
    assert mod.LlamaServerBackend._help_text(str(exe)) == "--embedding"
    assert len(runs) == 2


def test_failed_audio_and_whisper_probes_are_never_cached(tmp_path, monkeypatch):
    from core.inference import audio_cpp_server as srv
    from core.inference import stt_ggml_sidecar as stt

    exe = tmp_path / "whisper-server"
    exe.write_bytes(b"x")
    runs, fake_run = _failing_then_ok("backends: cpu\n")
    monkeypatch.setattr(srv.subprocess, "run", fake_run)
    monkeypatch.setattr(srv, "child_env", lambda b: {})
    srv._compiled_cache.clear()
    assert srv.compiled_backends(str(exe)) is None
    assert srv.compiled_backends(str(exe)) == frozenset({"cpu"})
    assert srv.compiled_backends(str(exe)) == frozenset({"cpu"})
    assert len(runs) == 2

    stt._REQUEST_PATH_SUPPORT.clear()
    help_runs = []

    def fake_help(cmd, **kw):
        help_runs.append(cmd)
        if len(help_runs) == 1:
            return types.SimpleNamespace(stdout = b"", stderr = b"loader error", returncode = 127)
        return types.SimpleNamespace(stdout = b"--request-path", stderr = b"", returncode = 0)

    monkeypatch.setattr(stt.subprocess, "run", fake_help)
    monkeypatch.setattr(stt, "_whisper_install_marker", lambda b: None)
    monkeypatch.setattr(stt, "_whisper_server_child_env", lambda b: {})
    assert stt._supports_request_path(str(exe)) is False
    assert stt._supports_request_path(str(exe)) is True
    assert stt._supports_request_path(str(exe)) is True
    assert len(help_runs) == 2


def test_audio_list_devices_cached_per_binary_but_failures_retried(tmp_path, monkeypatch):
    from core.inference import audio_cpp_server as srv

    exe = tmp_path / "audio-server"
    exe.write_bytes(b"x")
    row = 'Vulkan:0 "AMD Radeon" [DISCRETE]\n'
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        if len(runs) == 1:
            return types.SimpleNamespace(stdout = "", stderr = "loader error", returncode = 127)
        return types.SimpleNamespace(stdout = row, stderr = "", returncode = 0)

    monkeypatch.setattr(srv.subprocess, "run", fake_run)
    monkeypatch.setattr(srv, "child_env", lambda b: {})
    srv._vulkan_rows_cache.clear()
    assert srv._vulkan_device_rows(str(exe)) == []
    assert len(srv._vulkan_device_rows(str(exe))) == 1
    assert len(srv._vulkan_device_rows(str(exe))) == 1
    assert len(runs) == 2
    _bump_mtime(exe)
    srv._vulkan_device_rows(str(exe))
    assert len(runs) == 3


def test_unreadable_scan_and_derived_failures_are_never_cached(tmp_path, monkeypatch):
    lib = tmp_path / "libggml-cuda.so"
    lib.write_bytes(b"pad MARKER pad")
    import mmap as _mmap

    real = _mmap.mmap
    calls = []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(24, "Too many open files")
        return real(*a, **kw)

    monkeypatch.setattr(binary_scan.mmap, "mmap", flaky)
    assert binary_scan.contains_each_or_none(lib, [b"MARKER"]) is None
    assert binary_scan.contains_each_or_none(lib, [b"MARKER"]) == [True]

    seen = []

    def compute(p):
        seen.append(p)
        return None if len(seen) == 1 else ("libc.so.6",)

    assert binary_scan.derived(lib, "t", compute, keep = lambda v: v is not None) is None
    assert binary_scan.derived(lib, "t", compute, keep = lambda v: v is not None) == ("libc.so.6",)
    assert binary_scan.derived(lib, "t", compute, keep = lambda v: v is not None) == ("libc.so.6",)
    assert len(seen) == 2


def test_sd_cpp_help_and_identity_keys_catch_same_mtime_replace(tmp_path):
    from core.inference import sd_cpp_backend as be
    from core.inference import sd_cpp_engine as eng

    exe = tmp_path / "sd-cli"
    exe.write_bytes(b"a" * 10)
    before = (be._help_cache_key(str(exe)), eng._identity_key(str(exe)))
    st = os.stat(exe)
    new = tmp_path / "staged"
    new.write_bytes(b"b" * 10)
    os.utime(new, ns = (st.st_atime_ns, st.st_mtime_ns))
    os.replace(new, exe)
    after = (be._help_cache_key(str(exe)), eng._identity_key(str(exe)))
    assert None not in before and None not in after
    assert before[0] != after[0] and before[1] != after[1]
    assert be._help_cache_key("sd-cli") is None
