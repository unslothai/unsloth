# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import utils.llama_cpp_path_settings as path_settings
import utils.prebuilt.runtime_libs as runtime_libs
from core.inference.llama_cpp import LlamaCppBackend

_CC = shutil.which("cc") or shutil.which("gcc")
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or _CC is None,
    reason = "needs the ELF loader and a C compiler",
)

_NEW_SYMBOL = "cudaLaunchHostFunc_v2"


def _build(path: Path, source: str, *link: str) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    src = path.parent / (path.name + ".c")
    src.write_text(source)
    subprocess.run([_CC, "-shared", "-fPIC", "-o", str(path), str(src), *link], check = True)
    src.unlink()
    return path


def _cudart(directory: Path, *, new: bool) -> Path:
    source = "int cudaMalloc(void) { return 0; }\n"
    if new:
        source += f"int {_NEW_SYMBOL}(void) {{ return 0; }}\n"
    return _build(directory / "libcudart.so.13", source, "-Wl,-soname,libcudart.so.13")


@pytest.fixture(params = ["settings", "environment"])
def host(request, tmp_path, monkeypatch):
    prefix = tmp_path / "venv"
    wheels = prefix / "lib" / "python3.13" / "site-packages" / "nvidia" / "cu13" / "lib"
    _cudart(wheels, new = False)
    system = tmp_path / "cuda-13.5"
    newer = _cudart(system, new = True)
    custom = tmp_path / "llama-b13560"
    _build(
        custom / "libggml-cuda.so",
        f"int {_NEW_SYMBOL}(void); int cudaMalloc(void);\n"
        f"int ggml_backend_init(void) {{ return {_NEW_SYMBOL}() + cudaMalloc(); }}\n",
        str(newer),
    )
    (custom / "libggml-base.so").write_bytes(b"")
    server = custom / "llama-server"
    server.write_text("#!/bin/sh\n")
    server.chmod(0o755)
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(runtime_libs, "_library_load_cache", {}, raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_native_cuda_crashes", {}, raising = False)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(system))
    if request.param == "settings":
        monkeypatch.setattr(path_settings, "custom_llama_cpp_path_source", lambda: "studio")
    else:
        monkeypatch.setenv("UNSLOTH_LLAMA_CPP_PATH", str(custom))
    return {"server": str(server), "wheels": str(wheels), "system": system, "custom": custom}


def _loads(library: Path, env: dict) -> bool:
    code = "import ctypes, os, sys; ctypes.CDLL(sys.argv[1], os.RTLD_NOW)"
    argv = [sys.executable, "-I", "-S", "-c", code, str(library)]
    return subprocess.run(argv, env = env, capture_output = True).returncode == 0


def test_custom_build_keeps_the_newer_system_cuda_runtime(host):
    library = host["custom"] / "libggml-cuda.so"
    assert _loads(library, dict(os.environ))

    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])

    assert _loads(library, env)


def test_wheel_dirs_run_py_put_on_the_inherited_path_do_not_hide_it(host, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{host['wheels']}:{host['system']}")
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    assert _loads(host["custom"] / "libggml-cuda.so", env)


def test_a_runtime_installed_after_a_failed_load_is_found(host, monkeypatch):
    library = host["custom"] / "libggml-cuda.so"
    (host["system"] / "libcudart.so.13").unlink()
    assert not _loads(library, LlamaCppBackend._llama_server_env_for_binary(host["server"]))
    _cudart(host["system"], new = True)
    now = runtime_libs.time.monotonic()
    monkeypatch.setattr(runtime_libs.time, "monotonic", lambda: now + 60)
    assert _loads(library, LlamaCppBackend._llama_server_env_for_binary(host["server"]))


def test_wheels_runtime_stays_first_when_the_backend_loads_with_it(host):
    _cudart(Path(host["wheels"]), new = True)
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    dirs = env["LD_LIBRARY_PATH"].split(":")
    assert dirs.index(host["wheels"]) < dirs.index(str(host["system"]))


def test_order_is_unchanged_when_no_runtime_works(host):
    (host["system"] / "libcudart.so.13").unlink()
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    assert host["wheels"] in env["LD_LIBRARY_PATH"].split(":")


def test_reason_names_the_loader_error_llama_server_does_not_log(host):
    (host["system"] / "libcudart.so.13").unlink()
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    reason = LlamaCppBackend._explain_gpu_backend_failure(host["server"], env, [])
    assert "libggml-cuda.so did not load" in reason
    assert _NEW_SYMBOL in reason
    assert "not Unsloth's build" in reason
    assert str(host["custom"]) not in reason


def test_reason_keeps_the_repair_hint_for_unsloths_own_build(host, monkeypatch):
    monkeypatch.setattr(
        "utils.llama_cpp_freshness.read_install_marker", lambda _binary: {"tag": "b1"}
    )
    (host["custom"] / "libggml-cuda.so").unlink()
    reason = LlamaCppBackend._explain_gpu_backend_failure(host["server"], dict(os.environ), [])
    assert "Repair installation" in reason
    assert "not Unsloth's build" not in reason


def test_reason_prefers_the_init_error_in_the_log(host):
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    line = "0.00.4 E ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected"
    reason = LlamaCppBackend._explain_gpu_backend_failure(host["server"], env, [line])
    assert reason.endswith("no CUDA-capable device is detected")


def test_reason_names_a_cpu_only_build(host):
    (host["custom"] / "libggml-cuda.so").unlink()
    reason = LlamaCppBackend._explain_gpu_backend_failure(host["server"], dict(os.environ), [])
    assert "no GPU backend" in reason


_PTX = "E CUDA error: the provided PTX was compiled with an unsupported toolchain."


def test_a_driver_too_old_for_the_build_falls_back_to_the_previous_order(host):
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    assert not LlamaCppBackend._leave_native_cuda_runtime(host["server"], env, "out of memory")
    assert LlamaCppBackend._leave_native_cuda_runtime(host["server"], env, _PTX)
    assert host["wheels"] in env["LD_LIBRARY_PATH"].split(":")
    assert (
        LlamaCppBackend._llama_server_env_for_binary(host["server"])["LD_LIBRARY_PATH"]
        == (env["LD_LIBRARY_PATH"])
    )
    assert not LlamaCppBackend._leave_native_cuda_runtime(host["server"], env, _PTX)
    reason = LlamaCppBackend._explain_gpu_backend_failure(host["server"], env, [])
    assert "newer NVIDIA driver" in reason


def test_a_build_replaced_in_the_same_folder_is_tried_again(host):
    library = host["custom"] / "libggml-cuda.so"
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    assert LlamaCppBackend._leave_native_cuda_runtime(host["server"], env, _PTX)
    replacement = library.with_name("new.so")
    shutil.copy(library, replacement)
    os.replace(replacement, library)
    assert _loads(library, LlamaCppBackend._llama_server_env_for_binary(host["server"]))


def test_the_driver_fallback_ignores_a_launch_it_did_not_change(host):
    _cudart(Path(host["wheels"]), new = True)
    env = LlamaCppBackend._llama_server_env_for_binary(host["server"])
    before = dict(env)
    assert not LlamaCppBackend._leave_native_cuda_runtime(host["server"], env, _PTX)
    assert env == before
    assert LlamaCppBackend._native_cuda_crashes == {}
