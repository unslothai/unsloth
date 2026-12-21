# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_MOE_CACHE_INGRAPH_MAPPED: set for an mmap-loaded MoE cache launch on CUDA (not ROCm) when libllama reads it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

ENV = "LLAMA_MOE_CACHE_INGRAPH_MAPPED"
SWITCH = "UNSLOTH_MOE_CACHE_INGRAPH_MAPPED"
CACHE = ["--moe-cache-mib", "auto"]


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for row in lc._PIN_OPT_INS:
        monkeypatch.delenv(row.env, raising = False)
        monkeypatch.delenv(row.switch, raising = False)
    _clear()
    yield
    _clear()


def _build(tmp_path: Path, marker: bool = True) -> str:
    keys = [ENV if marker else ENV + "X"]
    data = b"\x7fELF" + b"\0" * 32 + b"".join(k.encode() + b"\0" for k in keys) + b"\0" * 32
    (tmp_path / "libllama.so.1.1.1").write_bytes(data)
    (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(server)


def _run(
    binary,
    args,
    env = None,
    arch = "nemochonk",
    backend = "cuda",
    n_gpus = 1,
):
    env = {} if env is None else env
    cmd = [binary, "-m", "m.gguf", *args]
    done = lc._pin_opt_in_env(cmd, env, architecture = arch, backend = backend, n_gpus = n_gpus)
    return done, env


@pytest.mark.parametrize("arch", ["nemochonk", "qwen4exp"])
def test_mmap_cache_cuda_launch_gets_it(tmp_path, arch):
    done, env = _run(_build(tmp_path), CACHE, arch = arch)
    assert ENV in done and env[ENV] == "1"


@pytest.mark.parametrize("arch", ["gemma4", "qwen35moe", None])
def test_unmeasured_or_inert_archs_do_not_get_it(tmp_path, arch):
    # Gemma 4 never engages (per-expert scales keep its lookup on the host); other families are unmeasured.
    done, env = _run(_build(tmp_path), CACHE, arch = arch)
    assert ENV not in done and ENV not in env


@pytest.mark.parametrize(
    "args",
    [
        ["--moe-cache-mib", "8192"],
        ["--moe-cache-mib=auto"],
        [*CACHE, "--load-mode", "mmap"],
        [*CACHE, "--load-mode", "auto"],
        ["--load-mode", "none", *CACHE, "--load-mode", "mmap"],  # last wins
    ],
)
def test_cache_spellings_and_mapped_modes(tmp_path, args):
    done, _ = _run(_build(tmp_path), args)
    assert ENV in done


@pytest.mark.parametrize(
    "args, env",
    [
        ([*CACHE, "--load-mode", "none"], {}),
        ([*CACHE, "-lm", "none"], {}),
        ([*CACHE, "--load-mode=none"], {}),
        ([*CACHE, "--load-mode", "dio"], {}),
        ([*CACHE, "--load-mode", "mlock"], {}),
        ([*CACHE, "--load-mode", "mmap", "--load-mode", "none"], {}),
        (CACHE, {"LLAMA_ARG_LOAD_MODE": "none"}),
        (CACHE, {"LLAMA_ARG_NO_MMAP": "1"}),
    ],
)
def test_unmapped_load_is_left_alone(tmp_path, args, env):
    done, out = _run(_build(tmp_path), args, env = dict(env))
    assert ENV not in done and out == env


@pytest.mark.parametrize(
    "args, env",
    [
        ([], {}),
        (["--moe-cache-mib", "0"], {}),
        (["--moe-cache-mib", "off"], {}),
        ([*CACHE, "--moe-cache-mib", "0"], {}),
        (["-ot", "exps=CPU"], {}),
        ([], {"LLAMA_ARG_MOE_CACHE_MIB": "0"}),
    ],
)
def test_no_moe_cache_is_left_alone(tmp_path, args, env):
    done, out = _run(_build(tmp_path), args, env = dict(env))
    assert ENV not in done and out == env


def test_env_twin_of_the_cache_counts(tmp_path):
    done, env = _run(_build(tmp_path), [], env = {"LLAMA_ARG_MOE_CACHE_MIB": "auto"})
    assert ENV in done


def test_build_without_the_marker_is_left_alone(tmp_path):
    base = {"PATH": "/usr/bin"}
    done, env = _run(_build(tmp_path, marker = False), CACHE, env = dict(base))
    assert done == [] and env == base


@pytest.mark.parametrize("value", ["0", "", "1", "2"])
def test_user_value_wins(tmp_path, value):
    done, env = _run(_build(tmp_path), CACHE, env = {ENV: value})
    assert done == [] and env == {ENV: value}


def test_rocm_is_left_alone(tmp_path):
    # r14.2 builds the in-graph cache ops without HIP: the switch would never engage there.
    done, env = _run(_build(tmp_path), CACHE, backend = "rocm")
    assert done == [] and env == {}


@pytest.mark.parametrize("backend", ["metal", "vulkan", "cpu", "sycl", "unified", "unknown"])
def test_other_backends_are_left_alone(tmp_path, backend):
    done, env = _run(_build(tmp_path), CACHE, backend = backend)
    assert done == [] and env == {}


def test_multi_gpu_and_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    done, _ = _run(binary, CACHE, n_gpus = 2)
    assert done == []
    done, _ = _run(binary, CACHE, n_gpus = None)
    assert ENV in done
    monkeypatch.setenv(SWITCH, "off")
    assert _run(binary, CACHE)[0] == []
    # =on lifts the backend and GPU-count gates, never the build, cache or load-mode checks.
    monkeypatch.setenv(SWITCH, "on")
    assert _run(binary, CACHE, backend = "vulkan", n_gpus = 2)[0] == [ENV]
    assert _run(binary, [*CACHE, "--load-mode", "none"])[0] == []
    stock = tmp_path / "stock"
    stock.mkdir()
    assert _run(_build(stock, marker = False), CACHE)[0] == []


def _backend(arch = "nemochonk", gpu = "cuda"):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = arch
    b._mtp_draft_gpu_backend = lambda binary: gpu
    return b


def test_spawn_env_any_architecture_and_a_copy(tmp_path):
    base = {"PATH": "/usr/bin"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *CACHE]
    out = _backend()._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin"} and out == {**base, ENV: "1"}
    assert _backend(gpu = "rocm")._pin_opt_in_spawn_env(cmd, base, (0,)) is None
    assert _backend(gpu = "metal")._pin_opt_in_spawn_env(cmd, base, (0,)) is None
    # Each attempt is judged on its own argv: a CPU-only replay or a --load-mode none attempt gets nothing.
    assert _backend()._pin_opt_in_spawn_env(cmd, base, (0,), cpu_only = True) is None
    assert _backend()._pin_opt_in_spawn_env(cmd + ["--load-mode", "none"], base, (0,)) is None
    # The text-only retry passes no cpu_only: a CPU device selection or an empty GPU set reads as CPU.
    for argv, gpus in ((cmd + ["--device", "none"], (0,)), (cmd, ())):
        assert _backend()._pin_opt_in_spawn_env(argv, base, gpus) is None


def test_spawn_env_without_the_marker_is_none(tmp_path):
    cmd = [_build(tmp_path, marker = False), "-m", "m.gguf", *CACHE]
    for arch in ("nemochonk", "qwen35moe"):
        assert _backend(arch)._pin_opt_in_spawn_env(cmd, {"PATH": "/usr/bin"}, (0,)) is None
