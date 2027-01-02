# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import http.server
import io
import json
import os
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

import core.inference.stt_ggml_sidecar as ggml_module
from core.inference.stt_ggml_sidecar import (
    DEFAULT_GGML_STT_MODEL,
    GGML_STT_MODELS,
    GGML_STT_REPOS,
    GgmlSttSidecar,
    SttEngineUnavailableError,
    find_whisper_server_binary,
    resolve_ggml_model_id,
)
from core.inference.stt_sidecar import (
    SttLanguageError,
    SttLoadCancelledError,
    SttModelIdError,
    SttModelNotDownloadedError,
    SttUnavailableError,
)


def _shared_setup_1(monkeypatch):
    monkeypatch.setattr(
        GgmlSttSidecar,
        "_wait_for_server",
        staticmethod(lambda process, port, cancel_event = None, route = "": None),
    )


@pytest.fixture(autouse = True)
def isolate_runtime_and_stub_audio_decoder(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.delenv("WHISPER_SERVER_PATH", raising = False)
    monkeypatch.delenv("UNSLOTH_WHISPER_CPP_PATH", raising = False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(
        ggml_module,
        "_decode_audio_bounded",
        lambda audio, cancel_event = None: np.full(16000, 0.1, dtype = np.float32),
    )
    monkeypatch.setattr(ggml_module, "_supports_request_path", lambda binary: True)


def test_curated_ids_resolve():
    for model_id in GGML_STT_MODELS:
        assert resolve_ggml_model_id(model_id) == model_id


def test_default_model_resolves_from_none_and_blank():
    assert resolve_ggml_model_id(None) == DEFAULT_GGML_STT_MODEL
    assert resolve_ggml_model_id("  ") == DEFAULT_GGML_STT_MODEL


def test_custom_repo_ids_are_rejected():
    with pytest.raises(SttModelIdError):
        resolve_ggml_model_id("owner/model")
    with pytest.raises(SttModelIdError):
        resolve_ggml_model_id("large-v2")


def test_curated_ids_mirror_transformers_sidecar():
    from core.inference.stt_sidecar import STT_MODELS
    assert list(GGML_STT_MODELS.keys()) == list(STT_MODELS.keys())


def test_curated_filenames_match_repo_naming():
    # Download filenames must stay in lockstep with unslothai/whisper-<id>-GGUF.
    for model_id, repo in GGML_STT_REPOS.items():
        expected = repo.split("/", 1)[1].removesuffix("-GGUF") + ".bin"
        assert GGML_STT_MODELS[model_id] == expected


# The launcher and slim guard only see the platform's binary name.
_SERVER_NAME = "whisper-server.exe" if sys.platform == "win32" else "whisper-server"


def _core_ggml_names() -> list[str]:
    if sys.platform == "win32":
        return ["ggml.dll", "ggml-base.dll"]
    return ["libggml.so.0", "libggml-base.so.0"]


def test_env_binary_override_wins(monkeypatch, tmp_path):
    binary = tmp_path / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    monkeypatch.setenv("WHISPER_SERVER_PATH", str(binary))
    assert find_whisper_server_binary() == str(binary)


def test_env_dir_override_scans_layouts(monkeypatch, tmp_path):
    monkeypatch.delenv("WHISPER_SERVER_PATH", raising = False)
    build_bin = tmp_path / "build" / "bin"
    build_bin.mkdir(parents = True)
    binary = build_bin / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    monkeypatch.setenv("UNSLOTH_WHISPER_CPP_PATH", str(tmp_path))
    assert find_whisper_server_binary() == str(binary)


def test_missing_binary_reports_unavailable(monkeypatch, tmp_path):
    monkeypatch.delenv("WHISPER_SERVER_PATH", raising = False)
    monkeypatch.setenv("UNSLOTH_WHISPER_CPP_PATH", str(tmp_path / "nope"))
    monkeypatch.setattr(ggml_module, "_managed_whisper_cpp_dir", lambda: tmp_path / "gone")
    monkeypatch.setattr(ggml_module.shutil, "which", lambda name: None)
    assert find_whisper_server_binary() is None
    assert not ggml_module.is_available()
    with pytest.raises(SttEngineUnavailableError):
        ggml_module.ensure_engine_available()


def test_non_executable_binary_is_not_runnable(monkeypatch, tmp_path):
    if sys.platform == "win32":
        pytest.skip("X_OK is an existence check on Windows")
    binary = tmp_path / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setenv("WHISPER_SERVER_PATH", str(binary))
    monkeypatch.setattr(ggml_module.shutil, "which", lambda name: None)
    assert find_whisper_server_binary() is None


def _slim_install(
    tmp_path,
    *,
    install_kind = "slim",
    with_ggml = True,
    linked_libraries = None,
    backend = "cpu",
    linked_runtime_directories = None,
    runtime_wiring_version = None,
) -> str:
    install_dir = tmp_path / "whisper.cpp"
    bin_dir = install_dir / "build" / "bin"
    bin_dir.mkdir(parents = True)
    binary = bin_dir / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    marker: dict = {
        "schema_version": 1,
        "component": "whisper.cpp",
        "release_tag": "v1.9.1-unsloth.1",
        "backend": backend,
        "paired_llama_tag": "b10069-mix-fb3d4ca",
    }
    if install_kind is not None:
        marker["install_kind"] = install_kind
    if linked_libraries is not None:
        marker["linked_libraries"] = linked_libraries
    if linked_runtime_directories is not None:
        marker["linked_runtime_directories"] = linked_runtime_directories
        for name in linked_runtime_directories:
            catalog = bin_dir / name
            catalog.mkdir()
            (catalog / "kernel.dat").write_bytes(b"kernel")
    if runtime_wiring_version is not None:
        marker["runtime_wiring_version"] = runtime_wiring_version
    (install_dir / "UNSLOTH_WHISPER_PREBUILT_INFO.json").write_text(json.dumps(marker))
    if with_ggml:
        names = (
            ("ggml.dll", "ggml-base.dll")
            if sys.platform == "win32"
            else ("libggml.so.0", "libggml-base.so.0")
        )
        for name in names:
            (bin_dir / name).write_bytes(b"ggml")
    return str(binary)


def test_slim_guard_flags_missing_ggml_links(monkeypatch, tmp_path):
    # Missing ggml links in a slim marker must mean reinstall, never a server launch.
    binary = _slim_install(tmp_path, with_ggml = False)
    assert ggml_module.slim_runtime_intact(binary) is False
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: binary)
    assert not ggml_module.is_available()
    with pytest.raises(SttEngineUnavailableError, match = "ggml"):
        ggml_module.ensure_engine_available()


def test_slim_guard_passes_with_links_in_place(monkeypatch, tmp_path):
    names = _core_ggml_names()
    binary = _slim_install(tmp_path, with_ggml = True, linked_libraries = names)
    assert ggml_module.slim_runtime_intact(binary) is True
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: binary)
    assert ggml_module.ensure_engine_available() == binary


def test_slim_guard_verifies_the_marker_linked_libraries(monkeypatch, tmp_path):
    # Every file the marker lists is required, even if legacy ggml names are present.
    names = ["libggml.dylib", "libggml-base.dylib", "libggml-metal.dylib"]
    binary = _slim_install(tmp_path, with_ggml = True, linked_libraries = names)
    bin_dir = Path(binary).parent
    for name in names[:-1]:
        (bin_dir / name).write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is False
    (bin_dir / names[-1]).write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is True
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: binary)
    assert ggml_module.ensure_engine_available() == binary


def test_slim_guard_malformed_authoritative_marker_fails_closed(tmp_path):
    for bad in ("not-a-list", [], [1, 2]):
        root = tmp_path / f"case_{type(bad).__name__}_{len(str(bad))}"
        root.mkdir()
        binary = _slim_install(root, with_ggml = True, linked_libraries = bad)
        assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_prefers_authoritative_root_marker(tmp_path):
    names = _core_ggml_names()
    binary = _slim_install(tmp_path, with_ggml = True, linked_libraries = names)
    packaging_marker = Path(binary).parent / "UNSLOTH_WHISPER_PREBUILT_INFO.json"
    packaging_marker.write_text(json.dumps({"backend": "slim", "release_tag": "packaging"}))
    assert ggml_module._whisper_install_marker(binary)["install_kind"] == "slim"
    assert ggml_module.slim_runtime_intact(binary) is True


def test_slim_guard_rejects_invalid_root_even_with_inner_marker(tmp_path):
    binary = _slim_install(tmp_path, with_ggml = True, linked_libraries = ["libggml.so.0"])
    root_marker = Path(binary).parents[2] / "UNSLOTH_WHISPER_PREBUILT_INFO.json"
    root_marker.write_text("not json")
    (Path(binary).parent / root_marker.name).write_text(json.dumps({"backend": "slim"}))
    assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_rejects_missing_rocm_catalog(tmp_path):
    names = [*_core_ggml_names(), "libggml-hip.so"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["hipblaslt", "rocblas"],
        runtime_wiring_version = 2,
    )
    bin_dir = Path(binary).parent
    (bin_dir / "libggml-hip.so").write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is True
    (bin_dir / "rocblas" / "kernel.dat").unlink()
    assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_accepts_rocm_wiring_without_a_hipblaslt_catalog(tmp_path):
    # #8364: hipBLASLt builds nothing for gfx1030, so rocblas alone is a complete install.
    names = ["libggml.so.0", "libggml-base.so.0", "libggml-hip.so"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["rocblas"],
        runtime_wiring_version = 3,
    )
    (Path(binary).parent / "libggml-hip.so").write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is True


def test_slim_guard_rejects_rocm_wiring_without_rocblas(tmp_path):
    # rocblas is required: libggml-hip.so links librocblas directly.
    names = ["libggml.so.0", "libggml-base.so.0", "libggml-hip.so"]
    for case in ([], ["hipblaslt"]):
        root = tmp_path / f"case_{len(case)}"
        root.mkdir()
        binary = _slim_install(
            root,
            linked_libraries = names,
            backend = "rocm",
            linked_runtime_directories = case,
            runtime_wiring_version = 3,
        )
        (Path(binary).parent / "libggml-hip.so").write_bytes(b"ggml")
        assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_rejects_an_empty_catalog_the_marker_names(tmp_path):
    names = ["libggml.so.0", "libggml-base.so.0", "libggml-hip.so"]
    for empty in ("hipblaslt", "rocblas"):
        root = tmp_path / f"empty_{empty}"
        root.mkdir()
        binary = _slim_install(
            root,
            linked_libraries = names,
            backend = "rocm",
            linked_runtime_directories = ["hipblaslt", "rocblas"],
            runtime_wiring_version = 3,
        )
        bin_dir = Path(binary).parent
        (bin_dir / "libggml-hip.so").write_bytes(b"ggml")
        assert ggml_module.slim_runtime_intact(binary) is True
        (bin_dir / empty / "kernel.dat").unlink()
        assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_rejects_rocm_wiring_with_no_version(tmp_path):
    # A marker with no runtime_wiring_version predates catalog wiring and must reinstall.
    names = ["libggml.so.0", "libggml-base.so.0", "libggml-hip.so"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["rocblas"],
        runtime_wiring_version = None,
    )
    (Path(binary).parent / "libggml-hip.so").write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_rejects_rocm_wiring_with_an_unknown_catalog(tmp_path):
    # Only the wired catalog pair is accepted; other names fail closed, even with rocblas.
    names = ["libggml.so.0", "libggml-base.so.0", "libggml-hip.so"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["rocblas", "unexpected"],
        runtime_wiring_version = 3,
    )
    (Path(binary).parent / "libggml-hip.so").write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_accepts_newer_rocm_wiring_version(tmp_path):
    # The wiring version is a floor, so newer ROCm wiring passes.
    names = [*_core_ggml_names(), "libggml-hip.so"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["hipblaslt", "rocblas"],
        runtime_wiring_version = 3,
    )
    (Path(binary).parent / "libggml-hip.so").write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is True


def test_slim_guard_rejects_pre_catalog_rocm_wiring_version(tmp_path):
    # Version 1 predates linked_runtime_directories, so it stays rejected.
    names = [*_core_ggml_names(), "libggml-hip.so"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["hipblaslt", "rocblas"],
        runtime_wiring_version = 1,
    )
    (Path(binary).parent / "libggml-hip.so").write_bytes(b"ggml")
    assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_accepts_windows_rocm_dll_overlay(monkeypatch, tmp_path):
    monkeypatch.setattr(ggml_module.sys, "platform", "win32")
    names = ["ggml.dll", "ggml-base.dll", "ggml-hip.dll", "amdhip64.dll"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = [],
        runtime_wiring_version = 2,
    )
    for name in names:
        (Path(binary).parent / name).write_bytes(b"dll")
    assert ggml_module.slim_runtime_intact(binary) is True


def test_slim_guard_windows_rocm_still_expects_no_catalogs(monkeypatch, tmp_path):
    # Windows ROCm wires DLLs and no catalogs (#8364), so any catalog is foreign.
    monkeypatch.setattr(ggml_module.sys, "platform", "win32")
    names = ["ggml.dll", "ggml-base.dll", "ggml-hip.dll", "amdhip64.dll"]
    binary = _slim_install(
        tmp_path,
        linked_libraries = names,
        backend = "rocm",
        linked_runtime_directories = ["rocblas"],
        runtime_wiring_version = 2,
    )
    for name in names:
        (Path(binary).parent / name).write_bytes(b"dll")
    assert ggml_module.slim_runtime_intact(binary) is False


def test_slim_guard_ignores_fat_and_markerless_installs(tmp_path):
    # Fat installs carry their own ggml; no marker means source/custom build.
    fat = _slim_install(tmp_path / "fat", install_kind = None, with_ggml = False)
    assert ggml_module.slim_runtime_intact(fat) is True
    bare = tmp_path / "bare" / _SERVER_NAME
    bare.parent.mkdir(parents = True)
    bare.write_text("#!/bin/sh\n")
    assert ggml_module.slim_runtime_intact(str(bare)) is True


def _loader_path_var() -> str:
    return {"win32": "PATH", "darwin": "DYLD_LIBRARY_PATH"}.get(sys.platform, "LD_LIBRARY_PATH")


def test_child_env_scrubs_secrets_and_adds_lib_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "secret-token")  # exact name
    monkeypatch.setenv("MY_API_KEY", "nope")  # marker substring
    monkeypatch.setenv("HTTPS_PROXY", "http://u:p@px:8080")  # url-name
    monkeypatch.setenv("SOME_REMOTE", "https://u:pw@host/repo")  # url-userinfo value
    monkeypatch.setenv("STT_KEEPME", "keep")  # benign
    binary = tmp_path / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    env = ggml_module._whisper_server_child_env(str(binary))
    for scrubbed in ("HF_TOKEN", "MY_API_KEY", "HTTPS_PROXY", "SOME_REMOTE"):
        assert scrubbed not in env
    assert env.get("STT_KEEPME") == "keep"
    assert str(tmp_path.resolve()) in env[_loader_path_var()].split(os.pathsep)


def test_child_env_isolates_home_and_cred_locations(monkeypatch, tmp_path):
    # The downloaded server must not see the real HOME (token caches), HF_HOME or NETRC.
    monkeypatch.setenv("HOME", "/real/home")
    monkeypatch.setenv("HF_HOME", "/real/hf")
    monkeypatch.setenv("NETRC", "/real/.netrc")
    monkeypatch.setattr(ggml_module, "_managed_whisper_cpp_dir", lambda: tmp_path / "managed")
    binary = tmp_path / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    env = ggml_module._whisper_server_child_env(str(binary))
    assert env["HOME"] == str(tmp_path / "managed" / ".child_home")
    assert "HF_HOME" not in env
    assert "NETRC" not in env
    assert (tmp_path / "managed" / ".child_home").is_dir()


def test_child_env_wsl_rocm_prepends_system_hip(monkeypatch, tmp_path):
    if sys.platform != "linux":
        pytest.skip("WSL ROCm library precedence is Linux-only")
    rocm = tmp_path / "rocm-lib"
    rocm.mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    binary = bindir / _SERVER_NAME
    binary.write_text("#!/bin/sh\n")
    monkeypatch.setattr(ggml_module, "_wsl_system_rocm_lib_dirs", lambda: [str(rocm)])
    env = ggml_module._whisper_server_child_env(str(binary))
    parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert parts[0] == str(rocm.resolve())
    assert str(bindir.resolve()) in parts
    assert env.get("HSA_ENABLE_DXG_DETECTION") == "1"


def test_child_env_adds_cuda_runtime_dirs_for_cuda_bundle(monkeypatch, tmp_path):
    # Versioned CUDA backends still need PyTorch's CUDA wheel dirs for libcudart/libcublas.
    if sys.platform == "darwin":
        pytest.skip("no CUDA on macOS")
    import utils.prebuilt.runtime_libs as rl

    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / _SERVER_NAME).write_text("#!/bin/sh\n")
    module_name = "ggml-cuda.dll" if sys.platform == "win32" else "libggml-cuda.so.0"
    (bindir / module_name).write_text("")
    cuda_dir = tmp_path / "nvidia" / "cuda_runtime" / "lib"
    cuda_dir.mkdir(parents = True)
    monkeypatch.setattr(rl, "python_runtime_dirs", lambda: [str(cuda_dir)])
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    parts = env[_loader_path_var()].split(os.pathsep)
    assert str(bindir.resolve()) in parts
    assert str(cuda_dir.resolve()) in parts
    assert parts.index(str(bindir.resolve())) < parts.index(str(cuda_dir.resolve()))


def test_child_env_omits_cuda_runtime_dirs_for_cpu_bundle(monkeypatch, tmp_path):
    # No libggml-cuda.so means a CPU/Metal bundle, which must not touch the loader path.
    if sys.platform == "darwin":
        pytest.skip("no CUDA on macOS")
    import utils.prebuilt.runtime_libs as rl

    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / _SERVER_NAME).write_text("#!/bin/sh\n")
    cuda_dir = tmp_path / "nvidia" / "cuda_runtime" / "lib"
    cuda_dir.mkdir(parents = True)
    called = {"n": 0}

    def _fake_dirs():
        called["n"] += 1
        return [str(cuda_dir)]

    monkeypatch.setattr(rl, "python_runtime_dirs", _fake_dirs)
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    parts = env[_loader_path_var()].split(os.pathsep)
    assert str(cuda_dir.resolve()) not in parts
    assert called["n"] == 0


def _make_cuda_bundle(
    tmp_path,
    *,
    runtime_line = "cuda13",
    linked_from = None,
):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / _SERVER_NAME).write_text("#!/bin/sh\n")
    (bindir / "libggml-cuda.so").write_text("")
    if runtime_line is not None or linked_from is not None:
        marker = {}
        if runtime_line is not None:
            marker["runtime_line"] = runtime_line
        if linked_from is not None:
            marker["linked_from"] = str(linked_from)
        (tmp_path / "UNSLOTH_WHISPER_PREBUILT_INFO.json").write_text(json.dumps(marker))
    return bindir


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux loader path only")
def test_child_env_appends_vendored_cuda_runtime(monkeypatch, tmp_path):
    import utils.prebuilt.runtime_libs as rl
    from utils.whisper_cpp_freshness import reset_caches

    bindir = _make_cuda_bundle(tmp_path)
    vendored = tmp_path / "ollama" / "cuda_v13"
    vendored.mkdir(parents = True)
    (vendored / "libcudart.so.13").write_text("")
    (vendored / "libcublas.so.13").write_text("")
    wheel_dir = tmp_path / "nvidia" / "cuda_runtime" / "lib"
    wheel_dir.mkdir(parents = True)

    reset_caches()
    monkeypatch.setattr(rl, "python_runtime_dirs", lambda: [str(wheel_dir)])
    monkeypatch.setattr(rl, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),))
    monkeypatch.setattr(rl, "_loader_already_provides_runtime", lambda _major: False)
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    reset_caches()

    parts = env[_loader_path_var()].split(os.pathsep)
    assert parts[-1] == str(vendored.resolve())
    assert parts.index(str(bindir.resolve())) < parts.index(str(vendored.resolve()))
    assert parts.index(str(wheel_dir.resolve())) < parts.index(str(vendored.resolve()))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux loader path only")
def test_child_env_keeps_vendored_runtime_off_a_resolvable_runtime(monkeypatch, tmp_path):
    import utils.prebuilt.runtime_libs as rl
    from utils.whisper_cpp_freshness import reset_caches

    bindir = _make_cuda_bundle(tmp_path)
    vendored = tmp_path / "ollama" / "cuda_v13"
    vendored.mkdir(parents = True)
    (vendored / "libcudart.so.13").write_text("")
    (vendored / "libcublas.so.13").write_text("")

    reset_caches()
    monkeypatch.setattr(rl, "python_runtime_dirs", lambda: [])
    monkeypatch.setattr(rl, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),))
    monkeypatch.setattr(rl, "_loader_already_provides_runtime", lambda _major: True)
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    reset_caches()

    assert str(vendored.resolve()) not in env[_loader_path_var()].split(os.pathsep)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux loader path only")
def test_slim_child_env_reads_vendored_cuda_runtime_from_paired_llama(monkeypatch, tmp_path):
    import utils.prebuilt.runtime_libs as rl
    from utils.llama_cpp_freshness import reset_caches as reset_llama_caches
    from utils.whisper_cpp_freshness import reset_caches as reset_whisper_caches

    llama_bin = tmp_path / "llama.cpp" / "build" / "bin"
    llama_bin.mkdir(parents = True)
    (tmp_path / "llama.cpp" / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps({"runtime_line": "cuda13"})
    )
    bindir = _make_cuda_bundle(tmp_path, runtime_line = None, linked_from = llama_bin)
    vendored = tmp_path / "ollama" / "cuda_v13"
    vendored.mkdir(parents = True)
    (vendored / "libcudart.so.13").write_text("")
    (vendored / "libcublas.so.13").write_text("")

    reset_llama_caches()
    reset_whisper_caches()
    monkeypatch.setattr(rl, "python_runtime_dirs", lambda: [])
    monkeypatch.setattr(rl, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),))
    monkeypatch.setattr(rl, "_loader_already_provides_runtime", lambda _major: False)
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    reset_llama_caches()
    reset_whisper_caches()

    assert str(vendored.resolve()) in env[_loader_path_var()].split(os.pathsep)


@pytest.mark.parametrize("system", ["win32", "linux"])
def test_slim_child_env_finds_the_cublas_of_the_paired_llama_on_windows(
    monkeypatch, tmp_path, system
):
    # Windows ARM64: cublas64_13.dll lies beside llama-server, and no wheel brings it without PyTorch.
    import utils.prebuilt.runtime_libs as rl

    monkeypatch.setattr(rl, "python_runtime_dirs", lambda: [])
    monkeypatch.setattr(ggml_module.sys, "platform", system)
    llama_bin = tmp_path / "llama.cpp" / "build" / "bin" / "Release"
    llama_bin.mkdir(parents = True)
    bindir = _make_cuda_bundle(tmp_path, runtime_line = None, linked_from = llama_bin)
    (bindir / "ggml-cuda.dll").write_text("")
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    parts = env["PATH" if system == "win32" else "LD_LIBRARY_PATH"].split(os.pathsep)
    if system == "linux":
        assert str(llama_bin.resolve()) not in parts
    else:
        assert parts.index(str(bindir.resolve())) < parts.index(str(llama_bin.resolve()))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux loader path only")
def test_child_env_omits_vendored_cuda_runtime_for_cpu_bundle(monkeypatch, tmp_path):
    import utils.prebuilt.runtime_libs as rl
    from utils.whisper_cpp_freshness import reset_caches

    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / _SERVER_NAME).write_text("#!/bin/sh\n")
    (tmp_path / "UNSLOTH_WHISPER_PREBUILT_INFO.json").write_text(
        json.dumps({"runtime_line": "cuda13"})
    )
    vendored = tmp_path / "ollama" / "cuda_v13"
    vendored.mkdir(parents = True)
    (vendored / "libcudart.so.13").write_text("")
    (vendored / "libcublas.so.13").write_text("")

    reset_caches()
    monkeypatch.setattr(rl, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),))
    env = ggml_module._whisper_server_child_env(str(bindir / _SERVER_NAME))
    reset_caches()

    assert str(vendored.resolve()) not in env[_loader_path_var()].split(os.pathsep)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux loader path only")
def test_child_env_resolves_external_symlink_before_cuda_bundle_probe(monkeypatch, tmp_path):
    import utils.prebuilt.runtime_libs as rl
    from utils.whisper_cpp_freshness import reset_caches

    managed_root = tmp_path / "managed"
    managed_root.mkdir()
    bindir = _make_cuda_bundle(managed_root)
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    alias = external_dir / _SERVER_NAME
    alias.symlink_to(bindir / _SERVER_NAME)
    vendored = tmp_path / "ollama" / "cuda_v13"
    vendored.mkdir(parents = True)
    (vendored / "libcudart.so.13").write_text("")
    (vendored / "libcublas.so.13").write_text("")

    monkeypatch.setattr(ggml_module, "_managed_whisper_cpp_dir", lambda: managed_root)
    monkeypatch.setattr(rl, "_VENDORED_CUDA_ROOTS", ((tmp_path / "ollama", "cuda_v{major}"),))
    monkeypatch.setattr(rl, "_loader_already_provides_runtime", lambda _major: False)
    reset_caches()
    env = ggml_module._whisper_server_child_env(str(alias))
    reset_caches()

    parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert str(bindir.resolve()) in parts
    assert parts[-1] == str(vendored.resolve())


def test_engine_unavailable_is_stt_unavailable():
    # Routes map SttUnavailableError to HTTP 501; the engine error must share it.
    assert issubclass(SttEngineUnavailableError, SttUnavailableError)


def test_pcm_to_wav_bytes_shape_and_rate():
    pcm = np.zeros(3200, dtype = np.float32)
    data = ggml_module._pcm_to_wav_bytes(pcm)
    with wave.open(io.BytesIO(data)) as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 16000
        assert w.getnframes() == 3200


def test_pcm_to_wav_bytes_clips_out_of_range():
    pcm = np.array([2.0, -2.0], dtype = np.float32)
    data = ggml_module._pcm_to_wav_bytes(pcm)
    with wave.open(io.BytesIO(data)) as w:
        frames = np.frombuffer(w.readframes(2), dtype = "<i2")
    assert frames[0] == 32767
    assert frames[1] == -32767


def _available(monkeypatch):
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: "/bin/echo")


def test_transcribe_requires_engine(monkeypatch):
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: None)
    sidecar = GgmlSttSidecar()
    with pytest.raises(SttEngineUnavailableError):
        sidecar.transcribe(b"RIFF")


def test_transcribe_rejects_unknown_language(monkeypatch):
    _available(monkeypatch)
    # Without the real list the language check is skipped and this passes vacuously.
    monkeypatch.setattr(ggml_module, "_known_whisper_languages", lambda: frozenset({"en", "fr"}))
    sidecar = GgmlSttSidecar()
    with pytest.raises(SttLanguageError):
        sidecar.transcribe(b"RIFF", model = "small", language = "xx-QQ")


def test_load_requires_downloaded_model(monkeypatch):
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: None)
    sidecar = GgmlSttSidecar()
    with pytest.raises(SttModelNotDownloadedError):
        sidecar.load("small")


def test_unloaded_sidecar_reports_nothing_resident():
    sidecar = GgmlSttSidecar()
    assert sidecar.loaded_model is None
    assert sidecar.device is None
    assert sidecar.is_loading() is False
    sidecar.unload()


def test_update_maintenance_unloads_and_blocks_new_loads(monkeypatch):
    class FakeProcess:
        pid = 4242

        def __init__(self):
            self.running = True

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.running = False

        def wait(self, timeout = None):
            return 0

    monkeypatch.setattr(ggml_module, "forget_pid", lambda _pid: None)
    sidecar = GgmlSttSidecar()
    sidecar._process = FakeProcess()
    sidecar._model_id = "small"

    with sidecar.update_maintenance() as model_was_active:
        assert model_was_active is True
        assert sidecar.loaded_model is None
        with pytest.raises(SttEngineUnavailableError, match = "being updated"):
            sidecar.load("small")

    assert sidecar._update_in_progress is False


def test_server_pid_is_tracked_for_parent_lifetime(monkeypatch):
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")

    class FakeProcess:
        pid = 4242

        def __init__(self, *args, **kwargs):
            self.terminated = False

        def poll(self):
            return 1 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout = None):
            return 0

    events = []
    monkeypatch.setattr(ggml_module.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(ggml_module, "adopt_pid", lambda pid: events.append(("adopt", pid)))
    monkeypatch.setattr(ggml_module, "forget_pid", lambda pid: events.append(("forget", pid)))
    _shared_setup_1(monkeypatch)

    sidecar = GgmlSttSidecar()
    sidecar.load("small")
    assert events == [("adopt", 4242)]
    sidecar.unload()
    assert events == [("adopt", 4242), ("forget", 4242)]


def test_training_forces_whisper_server_off_gpu(monkeypatch):
    # CPU during training, so dictation cannot take back VRAM just freed.
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")
    commands: list[list[str]] = []

    class FakeProcess:
        pid = 4242

        def __init__(self, command, *args, **kwargs):
            commands.append(command)

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout = None):
            return 0

    monkeypatch.setattr(ggml_module.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(ggml_module, "adopt_pid", lambda pid: None)
    monkeypatch.setattr(ggml_module, "forget_pid", lambda pid: None)
    _shared_setup_1(monkeypatch)

    monkeypatch.setattr(ggml_module, "_training_active", lambda: False)
    idle = GgmlSttSidecar()
    idle.load("small")
    assert "--no-gpu" not in commands[0]
    assert idle.is_loading() is False
    idle.unload()

    monkeypatch.setattr(ggml_module, "_training_active", lambda: True)
    training = GgmlSttSidecar()
    training.load("small")
    assert "--no-gpu" in commands[1]
    training.unload()


def test_cpu_root_marker_forces_no_gpu_despite_inner_packaging_marker(monkeypatch, tmp_path):
    names = _core_ggml_names()
    binary = _slim_install(tmp_path, with_ggml = True, linked_libraries = names)
    (Path(binary).parent / "UNSLOTH_WHISPER_PREBUILT_INFO.json").write_text(
        json.dumps({"backend": "slim"})
    )
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: binary)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")
    commands: list[list[str]] = []

    class FakeProcess:
        pid = 4244

        def __init__(self, command, *args, **kwargs):
            commands.append(command)

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout = None):
            return 0

    monkeypatch.setattr(ggml_module.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(ggml_module, "adopt_pid", lambda pid: None)
    monkeypatch.setattr(ggml_module, "forget_pid", lambda pid: None)
    monkeypatch.setattr(ggml_module, "_training_active", lambda: False)
    _shared_setup_1(monkeypatch)

    sidecar = GgmlSttSidecar()
    sidecar.load("small")
    assert "--no-gpu" in commands[0]
    sidecar.unload()


def test_startup_is_cancellable_before_training(monkeypatch):
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")

    class FakeProcess:
        pid = 4243

        def __init__(self, *args, **kwargs):
            self.terminated = False
            self.killed = False

        def poll(self):
            return -15 if (self.terminated or self.killed) else None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout = None):
            return 0

    monkeypatch.setattr(ggml_module.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(ggml_module, "adopt_pid", lambda pid: None)
    monkeypatch.setattr(ggml_module, "forget_pid", lambda pid: None)

    def never_ready(req, timeout = None):
        raise OSError("connection refused")

    monkeypatch.setattr(ggml_module.urllib.request, "urlopen", never_ready)

    sidecar = GgmlSttSidecar()
    result: dict = {}

    def _load():
        try:
            sidecar.load("small")
            result["ok"] = True
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion below
            result["error"] = exc

    thread = threading.Thread(target = _load)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not sidecar.is_loading():
            time.sleep(0.01)
        assert sidecar.is_loading() is True
        assert sidecar.cancel_pending_load() is True
        sidecar.wait_for_load_to_settle()
    finally:
        thread.join(timeout = 5)

    assert thread.is_alive() is False
    assert isinstance(result.get("error"), SttLoadCancelledError)
    assert sidecar.is_loading() is False
    assert sidecar.loaded_model is None


class _FakeWhisperHandler(http.server.BaseHTTPRequestHandler):
    response_text = "Hello world.\n Second line."

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        body = json.dumps({"text": self.response_text}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_whisper_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeWhisperHandler)
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


def test_transcribe_joins_segments_one_line(monkeypatch, fake_whisper_server):
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")
    sidecar = GgmlSttSidecar()

    def fake_load(model = None):
        sidecar._port = fake_whisper_server
        sidecar._model_id = ggml_module.resolve_ggml_model_id(model)

    monkeypatch.setattr(sidecar, "load", fake_load)
    result = sidecar.transcribe(b"RIFF", model = "small", language = "en", fast = True)
    assert result["text"] == "Hello world. Second line."
    assert result["language"] == "en"
    assert result["model"] == "small"
    assert result["duration"] == pytest.approx(1.0)


def test_transcribe_maps_bad_payload_to_decode_error(monkeypatch, fake_whisper_server):
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")
    monkeypatch.setattr(_FakeWhisperHandler, "response_text", None)
    sidecar = GgmlSttSidecar()

    def fake_load(model = None):
        sidecar._port = fake_whisper_server
        sidecar._model_id = ggml_module.resolve_ggml_model_id(model)

    monkeypatch.setattr(sidecar, "load", fake_load)
    from core.inference.stt_sidecar import SttAudioDecodeError

    with pytest.raises(SttAudioDecodeError):
        sidecar.transcribe(b"RIFF", model = "small")


def test_beam_size_matches_fast_flag(monkeypatch, fake_whisper_server):
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")
    seen: list[bytes] = []

    orig_post = _FakeWhisperHandler.do_POST

    def capture_post(handler):
        length = int(handler.headers.get("Content-Length", "0"))
        body = handler.rfile.read(length)
        seen.append(body)
        payload = json.dumps({"text": "ok"}).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    monkeypatch.setattr(_FakeWhisperHandler, "do_POST", capture_post)
    try:
        sidecar = GgmlSttSidecar()

        def fake_load(model = None):
            sidecar._port = fake_whisper_server
            sidecar._model_id = ggml_module.resolve_ggml_model_id(model)

        monkeypatch.setattr(sidecar, "load", fake_load)
        sidecar.transcribe(b"RIFF", model = "small", fast = True)
        sidecar.transcribe(b"RIFF", model = "small", fast = False)
    finally:
        _FakeWhisperHandler.do_POST = orig_post
    assert b'name="beam_size"\r\n\r\n1' in seen[0]
    assert b'name="beam_size"\r\n\r\n5' in seen[1]
    assert b'name="temperature"\r\n\r\n0.0' in seen[0]


def _capturing_server(monkeypatch, reply: dict) -> list[bytes]:
    seen: list[bytes] = []

    def capture_post(handler):
        length = int(handler.headers.get("Content-Length", "0"))
        seen.append(handler.rfile.read(length))
        payload = json.dumps(reply).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    monkeypatch.setattr(_FakeWhisperHandler, "do_POST", capture_post)
    return seen


def _served_sidecar(monkeypatch, port) -> GgmlSttSidecar:
    _available(monkeypatch)
    monkeypatch.setattr(ggml_module, "_cached_model_path", lambda model_id: "/tmp/ggml.bin")
    sidecar = GgmlSttSidecar()

    def fake_load(model = None):
        sidecar._port = port
        sidecar._model_id = ggml_module.resolve_ggml_model_id(model)

    monkeypatch.setattr(sidecar, "load", fake_load)
    return sidecar


def test_timestamps_request_verbose_json_segments(monkeypatch, fake_whisper_server):
    seen = _capturing_server(
        monkeypatch,
        {
            "text": " Hello there.\n General Kenobi.\n",
            "segments": [
                {"id": 0, "text": " Hello there.", "start": 0.0, "end": 1.5},
                {"id": 1, "text": " General Kenobi.", "start": 1.5, "end": 3.25},
                {"id": 2, "text": "  ", "start": 3.25, "end": 4.0},
                {"id": 3, "text": " no timing"},
            ],
        },
    )
    sidecar = _served_sidecar(monkeypatch, fake_whisper_server)
    result = sidecar.transcribe(b"RIFF", model = "small", language = "en", timestamps = True)
    assert b'name="response_format"\r\n\r\nverbose_json' in seen[0]
    assert b'name="no_language_probabilities"\r\n\r\ntrue' in seen[0]
    assert result["text"] == "Hello there. General Kenobi."
    assert result["segments"] == [
        {"start": 0.0, "end": 1.5, "text": "Hello there."},
        {"start": 1.5, "end": 3.25, "text": "General Kenobi."},
    ]


def test_default_request_and_result_have_no_segments(monkeypatch, fake_whisper_server):
    seen = _capturing_server(
        monkeypatch,
        {"text": "Hi.", "segments": [{"text": "Hi.", "start": 0.0, "end": 1.0}]},
    )
    sidecar = _served_sidecar(monkeypatch, fake_whisper_server)
    result = sidecar.transcribe(b"RIFF", model = "small", language = "en")
    assert b'name="response_format"\r\n\r\njson' in seen[0]
    assert b"no_language_probabilities" not in seen[0]
    assert set(result) == {"text", "language", "duration", "model"}


def test_timestamps_without_segments_returns_text_only(monkeypatch, fake_whisper_server):
    _capturing_server(monkeypatch, {"text": "Only text."})
    sidecar = _served_sidecar(monkeypatch, fake_whisper_server)
    result = sidecar.transcribe(b"RIFF", model = "small", language = "en", timestamps = True)
    assert result["text"] == "Only text."
    assert "segments" not in result


def test_download_rejects_custom_ids():
    with pytest.raises(SttModelIdError):
        ggml_module.start_model_download("owner/model")


def test_download_status_idle_shape():
    status = ggml_module.download_status()
    assert set(status) >= {"downloading", "model", "error"}


def test_curated_gguf_dictation_repos_are_hidden():
    from utils.hidden_models import (
        _HIDDEN_STT_REPO_IDS,
        is_curated_stt_repo_id,
        is_hidden_model,
    )

    for repo in (
        "unslothai/whisper-tiny-GGUF",
        "unslothai/whisper-base-GGUF",
        "unslothai/whisper-small-GGUF",
        "unslothai/whisper-large-v3-turbo-GGUF",
        "unslothai/whisper-large-v3-GGUF",
    ):
        assert repo in _HIDDEN_STT_REPO_IDS
        assert is_hidden_model(repo) is True
        assert is_curated_stt_repo_id(repo.lower()) is True
        assert is_hidden_model(repo.lower()) is True

    assert is_hidden_model("unslothai/whisper-large-v3-GGUF-finetune") is False
    assert is_curated_stt_repo_id("unslothai/whisper-large-v3-GGUF-finetune") is False


def test_stt_load_has_no_engine_wide_cancel_endpoint():
    import routes.inference as inference_route
    assert not hasattr(inference_route, "stt_load_cancel")
    assert all(route.path != "/audio/stt/load/cancel" for route in inference_route.router.routes)


def test_gguf_status_accessors_do_not_block_on_the_inference_lock():
    from core.inference.stt_ggml_sidecar import GgmlSttSidecar

    sidecar = GgmlSttSidecar()

    class _AliveProc:
        pid = 4321

        def poll(self):
            return None

    sidecar._process = _AliveProc()
    sidecar._model_id = "small"

    holder_has_lock = threading.Event()
    release = threading.Event()

    def _hold_inference_lock():
        with sidecar._lock:
            holder_has_lock.set()
            release.wait(timeout = 5)

    holder = threading.Thread(target = _hold_inference_lock)
    holder.start()
    assert holder_has_lock.wait(timeout = 5)

    result: dict = {}

    def _read_status():
        result["model"] = sidecar.loaded_model
        result["device"] = sidecar.device

    reader = threading.Thread(target = _read_status)
    reader.start()
    reader.join(timeout = 2)
    blocked = reader.is_alive()

    release.set()
    holder.join(timeout = 5)
    reader.join(timeout = 5)

    assert not blocked, "loaded_model/device blocked on self._lock (should be lock-free)"
    assert result == {"model": "small", "device": "whisper.cpp"}


def test_process_alive_snapshots_process_against_concurrent_unload():
    # _process_alive() must read self._process once; unload() can null it between two reads.
    from core.inference.stt_ggml_sidecar import GgmlSttSidecar

    class _AliveProc:
        def poll(self):
            return None

    live = _AliveProc()
    reads = {"n": 0}

    class _RacingSidecar(GgmlSttSidecar):
        @property
        def _process(self):
            reads["n"] += 1
            return live if reads["n"] == 1 else None

        @_process.setter
        def _process(self, value):
            pass

    sidecar = GgmlSttSidecar()
    sidecar.__class__ = _RacingSidecar  # data descriptor wins over the instance attr

    assert sidecar._process_alive() is True
    assert reads["n"] == 1


def test_gguf_unload_targets_transformers_fallback_without_whisper_server(monkeypatch):
    import core.inference.stt_ggml_sidecar as ggml_module
    import routes.inference as ri

    monkeypatch.setattr(ggml_module, "is_available", lambda: False)

    calls: list = []

    class _Sidecar:
        def __init__(self, name):
            self.name = name

        def unload(
            self,
            wait = True,
            expected_model = None,
        ):
            calls.append(self.name)

    from core.inference import stt_registry

    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: _Sidecar(name))

    resp = asyncio.run(ri.stt_unload(engine = "gguf", current_subject = "tester"))
    assert resp.status_code == 200
    assert calls == ["transformers"]


def test_unload_all_attempts_every_backend_even_when_one_fails(monkeypatch):
    import routes.inference as ri

    attempted: list = []

    class _Sidecar:
        def __init__(self, name):
            self.name = name

        def unload(
            self,
            wait = True,
            expected_model = None,
        ):
            attempted.append(self.name)
            if self.name == "transformers":
                raise RuntimeError("boom")

    from core.inference import stt_registry

    monkeypatch.setattr(stt_registry, "sidecar_for", lambda name: _Sidecar(name))

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(ri.stt_unload(engine = None, current_subject = "tester"))

    assert excinfo.value.status_code == 500
    # mtmd and audiocpp are included so an engine-less Unload frees their resident servers too.
    assert attempted == ["transformers", "gguf", "mtmd", "audiocpp"]


def test_free_stt_frees_gguf_even_when_transformers_unload_raises(monkeypatch):
    import routes.training_vram as tv

    class _TransformersSidecar:
        def is_loading(self):
            return False

        @property
        def loaded_model(self):
            return "whisper-small"

        def unload(
            self,
            wait = True,
            expected_model = None,
        ):
            raise RuntimeError("transformers unload failed")

    class _GgmlSidecar:
        def __init__(self):
            self.unloaded = False

        def is_loading(self):
            return False

        @property
        def loaded_model(self):
            return None if self.unloaded else "small"

        def unload(
            self,
            wait = True,
            expected_model = None,
        ):
            self.unloaded = True

    ggml = _GgmlSidecar()
    monkeypatch.setattr(
        "core.inference.stt_sidecar.get_stt_sidecar", lambda: _TransformersSidecar()
    )
    monkeypatch.setattr("core.inference.stt_ggml_sidecar.get_ggml_stt_sidecar", lambda: ggml)

    freed = tv.free_stt_model_for_training("test")

    assert ggml.unloaded is True
    assert any("small" in entry for entry in freed)


def test_unload_without_a_resident_backend_does_not_crash(monkeypatch):
    """The registry's unload takes expected_model keyword-only."""
    import routes.inference as ri
    from core.inference import orchestrator, stt_registry

    seen: dict = {}

    def _unload(
        engines = None,
        *,
        wait = True,
        expected_model = None,
    ):
        seen["engines"] = engines
        seen["expected_model"] = expected_model
        return []

    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: None)
    monkeypatch.setattr(stt_registry, "unload", _unload)

    asyncio.run(ri.stt_unload(engine = None, model = "whisper-small", current_subject = "tester"))

    assert seen["engines"] is None
    assert seen["expected_model"] == "whisper-small"


def test_both_unload_callables_accept_the_arguments_the_route_passes(monkeypatch):
    """The two unload callables in _stt_lifecycle differ in signature; one route call must fit both."""
    import inspect
    import routes.inference as ri
    from core.inference import orchestrator, stt_registry
    from core.inference.orchestrator import InferenceOrchestrator

    class _Resident:
        load_stt_model = InferenceOrchestrator.load_stt_model
        unload_stt_model = InferenceOrchestrator.unload_stt_model

    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: None)
    registry_unload = ri._stt_lifecycle()[1]
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: _Resident())
    orchestrator_unload = ri._stt_lifecycle()[1]

    assert registry_unload is stt_registry.unload
    assert (
        registry_unload is not orchestrator_unload
    ), "both branches resolved to the same callable, so this proves nothing"

    for unload in (registry_unload, orchestrator_unload):
        inspect.signature(unload).bind(["whisper"], expected_model = "whisper-small")


def test_keep_alive_rearms_the_timer_only_for_a_live_server():
    """Voice typing heartbeats this; it must never spawn a server of its own."""

    class _AliveProcess:
        def poll(self):
            return None

        def terminate(self):
            pass

    sidecar = GgmlSttSidecar(keep_alive_seconds = 300)
    try:
        assert sidecar.keep_alive() is False, "nothing was resident to hold"
        sidecar._process = _AliveProcess()
        assert sidecar.keep_alive() is True
        assert sidecar._idle_timer is not None, "the idle unload was not pushed back"
    finally:
        with sidecar._lock:
            sidecar._cancel_idle_unload_locked()
        sidecar._process = None


def test_whisper_cpp_hears_the_speech_and_not_the_long_silence(monkeypatch, fake_whisper_server):
    seen = _capturing_server(
        monkeypatch, {"text": " Hi.\n", "segments": [{"text": " Hi.", "start": 0.5, "end": 1.0}]}
    )
    audio = np.zeros(60 * 16000, dtype = np.float32)
    audio[32 * 16000 : 34 * 16000 : 100] = 0.1
    audio[48 * 16000 : 49 * 16000 : 100] = 0.1
    monkeypatch.setattr(ggml_module, "_decode_audio_bounded", lambda *_a: audio)
    sidecar = _served_sidecar(monkeypatch, fake_whisper_server)
    result = sidecar.transcribe(b"RIFF", model = "small", timestamps = True)
    assert [len(body) // 32000 for body in seen] == [2, 1]
    assert (result["text"], result["duration"]) == ("Hi. Hi.", 60.0)
    assert result["segments"] == [
        {"start": 32.5, "end": 33.0, "text": "Hi."},
        {"start": 48.5, "end": 49.0, "text": "Hi."},
    ]

    audio[:] = 0
    result = sidecar.transcribe(b"RIFF", model = "small", timestamps = True)
    assert (result["text"], result["duration"]) == ("", 60.0)
    assert "segments" not in result and len(seen) == 2
