# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""_pin_opt_in_env: measured opt-in pin switches of the r14.2 prebuilt, set only where they were measured."""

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

ALL = (
    "LLAMA_GRAMMAR_INDEX",
    "LLAMA_GRAMMAR_TILES",
    "GGML_CUDA_FA_SERIAL_KV",
    "GGML_CPU_MMID_LOCAL_WIDE",
    "LLAMA_MOE_CACHE_INGRAPH_MAPPED",
)
SWITCHES = tuple(row.switch for row in lc._PIN_OPT_INS)
LIBS = {
    "libllama.so.1.1.1": ("LLAMA_GRAMMAR_INDEX",),
    "libllama-common.so.1.1.1": ("LLAMA_GRAMMAR_TILES",),
    "libggml-cuda.so": ("GGML_CUDA_FA_SERIAL_KV",),
    "libggml-cpu-x64.so": ("GGML_CPU_MMID_LOCAL_WIDE",),
}
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
DSPARK = ["--spec-type", "draft-dspark"]
CACHE = ["--moe-cache-mib", "auto"]
CPU_EXPERTS = ["-ot", "blk\\..*_exps\\.=CPU"]
GRAMMAR = ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for name in SWITCHES + ALL:
        monkeypatch.delenv(name, raising = False)
    # Host gate of the CPU row: an AMD Linux x86 box unless a test says otherwise.
    monkeypatch.setattr(lc, "_linux_x86_cpu_vendor", lambda *a, **k: "AuthenticAMD")
    _clear()
    yield
    _clear()


def _build(tmp_path: Path, libs = None) -> str:
    for name, keys in (LIBS if libs is None else libs).items():
        data = b"\x7fELF" + b"\0" * 32 + b"".join(k.encode() + b"\0" for k in keys) + b"\0" * 32
        (tmp_path / name).write_bytes(data)
    if (tmp_path / "libllama.so.1.1.1").exists():
        (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(server)


def _run(
    binary,
    args,
    env = None,
    arch = "gemma4",
    backend = "cuda",
    n_gpus = 1,
):
    env = {} if env is None else env
    cmd = [binary, "-m", "m.gguf", *args]
    done = lc._pin_opt_in_env(cmd, env, architecture = arch, backend = backend, n_gpus = n_gpus)
    return done, env


def test_gemma_plain_gets_the_grammar_pair_only(tmp_path):
    done, env = _run(_build(tmp_path), [])
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]
    assert env == {"LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1"}


def test_gemma_mtp_cache_launch(tmp_path):
    done, env = _run(_build(tmp_path), [*MTP, *CACHE])
    assert set(done) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES", "GGML_CUDA_FA_SERIAL_KV"}
    assert all(v == "1" for v in env.values())
    # The env form of the cache size counts as well.
    done, env = _run(str(tmp_path / "llama-server"), [], env = {"LLAMA_ARG_MOE_CACHE_MIB": "9000"})
    assert "GGML_CUDA_FA_SERIAL_KV" in done


def test_qwen4_gets_the_grammar_rows_only(tmp_path):
    done, env = _run(_build(tmp_path), [*MTP, *CACHE], arch = "qwen4exp")
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]
    assert env == {"LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1"}


def test_inkling_gets_nothing_on_gpu_launches(tmp_path):
    # DSPARK_PAIR (#701) did not engage under Studio's Auto argv, so it is not wired.
    for arch in ("inkling2", "inkling2_loop"):
        done, env = _run(
            _build(tmp_path) if arch == "inkling2" else str(tmp_path / "llama-server"),
            DSPARK,
            arch = arch,
        )
        assert done == [] and env == {}


def test_cpu_experts_wide(tmp_path):
    done, env = _run(_build(tmp_path), CPU_EXPERTS, arch = "qwen4exp")
    assert done == [*GRAMMAR, "GGML_CPU_MMID_LOCAL_WIDE"]
    # A MoE cache launch is not the measured -ot exps=CPU plan.
    done, env = _run(str(tmp_path / "llama-server"), [*CPU_EXPERTS, *CACHE], arch = "qwen4exp")
    assert done == GRAMMAR
    # Tiled MM forced by the user: the switch would be ignored anyway, leave it.
    done, env = _run(
        str(tmp_path / "llama-server"),
        CPU_EXPERTS,
        env = {"GGML_CPU_TILED_MM_FORCE": "1"},
        arch = "qwen4exp",
    )
    assert done == GRAMMAR


def test_cpu_experts_wide_needs_amd(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_linux_x86_cpu_vendor", lambda *a, **k: "GenuineIntel")
    done, _ = _run(_build(tmp_path), CPU_EXPERTS, arch = "qwen4exp")
    assert done == GRAMMAR
    # =on lifts backend / GPU-count gates only, never the host gate.
    monkeypatch.setenv("UNSLOTH_CPU_MMID_LOCAL_WIDE", "on")
    done, _ = _run(str(tmp_path / "llama-server"), CPU_EXPERTS, arch = "qwen4exp")
    assert done == GRAMMAR


def test_build_without_the_pins_is_left_alone(tmp_path):
    libs = {name: tuple(k + "X" for k in keys) for name, keys in LIBS.items()}
    done, env = _run(_build(tmp_path, libs), [*MTP, *CACHE])
    assert done == [] and env == {}


def test_other_models_are_left_alone(tmp_path):
    binary = _build(tmp_path)
    for arch in ("qwen35", "nemochonk", None, ""):
        done, env = _run(binary, [*MTP, *CACHE, *DSPARK], arch = arch)
        assert done == [] and env == {}


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "unified", "unknown"])
def test_backend_gate(tmp_path, backend):
    done, _ = _run(_build(tmp_path), [*MTP, *CACHE], backend = backend)
    # The grammar rows are host-side and stay; the CUDA-measured rows do not.
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]


def test_multi_gpu_gate(tmp_path):
    done, _ = _run(_build(tmp_path), [*MTP, *CACHE], n_gpus = 2)
    assert done == ["LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"]
    # Unknown GPU count is not a refusal.
    done, _ = _run(str(tmp_path / "llama-server"), [*MTP, *CACHE], n_gpus = None)
    assert "GGML_CUDA_FA_SERIAL_KV" in done


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_user_value_wins(tmp_path, value):
    binary = _build(tmp_path)
    user = {"GGML_CUDA_FA_SERIAL_KV": value, "LLAMA_GRAMMAR_INDEX": value}
    done, env = _run(binary, [*CACHE], env = dict(user))
    assert "GGML_CUDA_FA_SERIAL_KV" not in done and "LLAMA_GRAMMAR_INDEX" not in done
    assert env["GGML_CUDA_FA_SERIAL_KV"] == value and env["LLAMA_GRAMMAR_INDEX"] == value
    # TILES was measured stacked on INDEX: it follows the user's INDEX choice.
    assert ("LLAMA_GRAMMAR_TILES" in done) == (value == "1")


def test_kill_switch_and_force(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv("UNSLOTH_GEMMA_FA_SERIAL_KV", "0")
    monkeypatch.setenv("UNSLOTH_GRAMMAR_INDEX", "off")
    done, env = _run(binary, CACHE)
    assert done == []  # TILES needs INDEX
    assert env == {}
    # =on lifts the backend and GPU-count gates, never the build check or the model.
    monkeypatch.setenv("UNSLOTH_GEMMA_FA_SERIAL_KV", "on")
    done, _ = _run(binary, CACHE, backend = "rocm", n_gpus = 2)
    assert done == ["GGML_CUDA_FA_SERIAL_KV"]
    done, _ = _run(binary, CACHE, arch = "qwen4exp", backend = "cuda")
    assert done == []


def test_rows_are_the_audited_switches():
    assert tuple(row.env for row in lc._PIN_OPT_INS) == ALL
    assert len(set(SWITCHES)) == len(SWITCHES) and all(s.startswith("UNSLOTH_") for s in SWITCHES)


def test_spawn_env_is_a_copy(tmp_path):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = "gemma4"
    backend._mtp_draft_gpu_backend = lambda binary: "cuda"
    base = {"PATH": "/usr/bin"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *CACHE]
    out = backend._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin"}
    assert out == {
        "PATH": "/usr/bin",
        "LLAMA_GRAMMAR_INDEX": "1",
        "LLAMA_GRAMMAR_TILES": "1",
        "GGML_CUDA_FA_SERIAL_KV": "1",
    }
    # A CPU-only spawn keeps only the host-side rows; another model gets None (the caller keeps its env).
    out = backend._pin_opt_in_spawn_env(cmd, base, (0,), cpu_only = True)
    assert set(out) - set(base) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}
    # The text-only retry passes no cpu_only: a CPU device selection or an empty GPU set reads as CPU.
    for argv, gpus in ((cmd + ["--device", "none"], (0,)), (cmd, ())):
        out = backend._pin_opt_in_spawn_env(argv, base, gpus)
        assert set(out) - set(base) == {"LLAMA_GRAMMAR_INDEX", "LLAMA_GRAMMAR_TILES"}
    backend._architecture = "qwen35"
    assert backend._pin_opt_in_spawn_env(cmd, base, (0,)) is None
