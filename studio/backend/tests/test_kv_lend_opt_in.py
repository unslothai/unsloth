# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_KV_LEND: KV-tail lending, set to the measured 20480 initial cells for spilled MoE cache launches of Gemma 4
and Inkling 2 on one 12 GB class CUDA card when libllama reads it."""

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

ENV = "LLAMA_KV_LEND"
SWITCH = "UNSLOTH_KV_LEND"
CACHE = ["--moe-cache-mib", "auto"]
# Studio's 12 GB Auto plans (g12 / i12, step 0 of the measurement).
G12 = ["-c", "133888", "-np", "2", "--fit", "on", *CACHE]
I12 = ["-c", "135680", "-np", "2", "--fit", "on", *CACHE]
FREE12 = (12015,)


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
    # r14.2 reads neither name; LLAMA_KV_LEND_COMPACT alone (no NUL right after the name) is not the switch.
    keys = (
        [ENV, "LLAMA_KV_LEND_COMPACT"] if marker else ["LLAMA_KV_LEND_COMPACT", "LLAMA_KV_UNIFIED"]
    )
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
    arch = "gemma4",
    backend = "cuda",
    n_gpus = 1,
    free = FREE12,
):
    env = {} if env is None else env
    cmd = [binary, "-m", "m.gguf", *args]
    done = lc._pin_opt_in_env(
        cmd, env, architecture = arch, backend = backend, n_gpus = n_gpus, gpu_free_mib = free
    )
    return [d for d in done if d == ENV], env


@pytest.mark.parametrize("arch, args", [("gemma4", G12), ("inkling2", I12), ("inkling2_loop", I12)])
def test_measured_12gb_plans_get_the_measured_cells(tmp_path, arch, args):
    done, env = _run(_build(tmp_path), args, arch = arch)
    assert done == [ENV] and env[ENV] == "20480"
    assert int(env[ENV]) < int(args[1])


@pytest.mark.parametrize("arch", ["qwen4exp", "nemochonk", "qwen35moe", "qwen3moe", None])
def test_unmeasured_archs_are_left_alone(tmp_path, arch):
    done, env = _run(_build(tmp_path), G12, arch = arch)
    assert done == [] and ENV not in env


@pytest.mark.parametrize(
    "free",
    [(10240,), (9800,), (13313,), (15800,), (23000,), (31000,), None, (), (11800, 11800)],
)
def test_outside_the_measured_card_class_is_left_alone(tmp_path, free):
    # 10 GB, 16 / 24 / 32 GB free, unknown, and two GPUs are unmeasured.
    done, env = _run(_build(tmp_path), G12, free = free)
    assert done == [] and ENV not in env


@pytest.mark.parametrize("free", [(10241,), (11264,), (12000,), (13312,)])
def test_12gb_class_edges(tmp_path, free):
    assert _run(_build(tmp_path), G12, free = free)[0] == [ENV]


@pytest.mark.parametrize(
    "args, env",
    [
        (["-c", "133888"], {}),  # no MoE cache: nothing to lend to
        (["-c", "133888", "--moe-cache-mib", "0"], {}),
        (["-c", "133888", *CACHE, "--moe-cache-mib", "0"], {}),
        (["-c", "133888", "-ot", "exps=CPU"], {}),
        (["-c", "40959", *CACHE], {}),  # the lent start would be over half the context
        (["-c", "20480", *CACHE], {}),
        (["-c", "0", *CACHE], {}),
        (CACHE, {}),  # no context named
        (["-c", "x", *CACHE], {}),
    ],
)
def test_small_context_or_no_cache_is_left_alone(tmp_path, args, env):
    done, out = _run(_build(tmp_path), args, env = dict(env))
    assert done == [] and out == env


@pytest.mark.parametrize(
    "args, env",
    [
        (["-c", "40960", *CACHE], {}),
        (["--ctx-size=133888", "--moe-cache-mib=auto"], {}),
        (["-c", "8192", *CACHE, "-c", "133888"], {}),  # last wins
        ([], {"LLAMA_ARG_CTX_SIZE": "133888", "LLAMA_ARG_MOE_CACHE_MIB": "auto"}),
        (["-c", "133888", "--moe-cache-mib", "4096"], {}),
    ],
)
def test_context_and_cache_spellings(tmp_path, args, env):
    done, out = _run(_build(tmp_path), args, env = dict(env))
    assert done == [ENV] and out[ENV] == "20480"


def test_build_without_the_marker_is_left_alone(tmp_path):
    base = {"PATH": "/usr/bin"}
    done, env = _run(_build(tmp_path, marker = False), G12, env = dict(base))
    assert done == [] and env == base


@pytest.mark.parametrize("value", ["0", "", "1", "8192", "65536"])
def test_user_value_wins(tmp_path, value):
    done, env = _run(_build(tmp_path), G12, env = {ENV: value})
    assert done == [] and env == {ENV: value}


@pytest.mark.parametrize(
    "backend", ["rocm", "metal", "vulkan", "cpu", "sycl", "unified", "unknown"]
)
def test_other_backends_are_left_alone(tmp_path, backend):
    done, env = _run(_build(tmp_path), G12, backend = backend)
    assert done == [] and ENV not in env


def test_multi_gpu_and_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    assert _run(binary, G12, n_gpus = 2)[0] == []
    monkeypatch.setenv(SWITCH, "off")
    assert _run(binary, G12)[0] == []
    monkeypatch.setenv(SWITCH, "0")
    assert _run(binary, G12)[0] == []
    # =on lifts the backend, GPU-count and card-class gates, never the build, arch, cache or context checks.
    monkeypatch.setenv(SWITCH, "on")
    assert _run(binary, G12, backend = "vulkan", n_gpus = 2, free = (23000,))[0] == [ENV]
    assert _run(binary, ["-c", "133888"])[0] == []
    assert _run(binary, ["-c", "16384", *CACHE])[0] == []
    assert _run(binary, G12, arch = "qwen4exp")[0] == []
    stock = tmp_path / "stock"
    stock.mkdir()
    assert _run(_build(stock, marker = False), G12)[0] == []


def _backend(
    arch = "gemma4",
    gpu = "cuda",
    free = FREE12,
):
    b = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    b._architecture = arch
    b._mtp_draft_gpu_backend = lambda binary: gpu
    b._detected_gpu_free_mib = free
    return b


def test_spawn_env_uses_the_planned_free_vram_and_copies(tmp_path):
    base = {"PATH": "/usr/bin"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *G12]
    out = _backend()._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin"} and out is not None and out[ENV] == "20480"
    assert (_backend(free = (15800,))._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None
    assert (_backend(free = None)._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None
    assert (_backend(gpu = "rocm")._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None
    assert (_backend()._pin_opt_in_spawn_env(cmd, base, (0, 1)) or {}).get(ENV) is None
    assert (_backend()._pin_opt_in_spawn_env(cmd, base, (0,), cpu_only = True) or {}).get(ENV) is None
    # A backend object from before this field (no load yet) stays closed.
    b = _backend()
    del b._detected_gpu_free_mib
    assert (b._pin_opt_in_spawn_env(cmd, base, (0,)) or {}).get(ENV) is None


def test_spawn_env_without_the_marker_is_none(tmp_path):
    cmd = [_build(tmp_path, marker = False), "-m", "m.gguf", *G12]
    for arch in ("gemma4", "inkling2"):
        assert _backend(arch)._pin_opt_in_spawn_env(cmd, {"PATH": "/usr/bin"}, (0,)) is None


def test_row_reads_the_switch_in_libllama():
    row = next(r for r in lc._PIN_OPT_INS if r.env == ENV)
    assert row.globs == lc._LLAMA_LIB_GLOBS and row.value == "20480" and row.switch == SWITCH
    assert int(row.value) == lc._KV_LEND_CELLS


SHARE = "LLAMA_SHARE_COMPUTE_BUFFERS"


def test_lending_launch_drops_studios_shared_compute_buffers(tmp_path, monkeypatch):
    # llama.cpp turns lending off under LLAMA_SHARE_COMPUTE_BUFFERS=1 ("shared compute buffers ... are not audited").
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G12, env = {SHARE: "1", "PATH": "/usr/bin"})
    assert done == [ENV] and env == {ENV: "20480", "PATH": "/usr/bin"}


def test_users_shared_compute_buffers_keep_lending_off(tmp_path, monkeypatch):
    monkeypatch.setenv(SHARE, "1")
    done, env = _run(_build(tmp_path), G12, env = {SHARE: "1"})
    assert done == [] and env == {SHARE: "1"}
    # =on lifts the card gates, never the user's own value.
    monkeypatch.setenv(SWITCH, "on")
    _clear()
    done, env = _run(
        _build(tmp_path / "on" if (tmp_path / "on").mkdir() is None else tmp_path),
        G12,
        env = {SHARE: "1"},
    )
    assert done == [] and env == {SHARE: "1"}


@pytest.mark.parametrize("value", ["0", "", "2"])
def test_other_shared_buffer_values_are_kept(tmp_path, monkeypatch, value):
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G12, env = {SHARE: value})
    assert done == [ENV] and env == {ENV: "20480", SHARE: value}


@pytest.mark.parametrize(
    "kw", [{"backend": "rocm"}, {"free": (15800,)}, {"arch": "qwen4exp"}, {"n_gpus": 2}]
)
def test_shared_buffers_stay_when_lending_is_not_set(tmp_path, monkeypatch, kw):
    # The Gemma ROCm 16 GB Auto launch shares the buffers; while that plan is not a lending one, it keeps them.
    monkeypatch.delenv(SHARE, raising = False)
    done, env = _run(_build(tmp_path), G12, env = {SHARE: "1"}, **kw)
    assert done == [] and env == {SHARE: "1"}


def test_spawn_env_drops_shared_buffers_on_a_copy(tmp_path, monkeypatch):
    monkeypatch.delenv(SHARE, raising = False)
    base = {"PATH": "/usr/bin", SHARE: "1"}
    cmd = [_build(tmp_path), "-m", "m.gguf", *G12]
    out = _backend()._pin_opt_in_spawn_env(cmd, base, (0,))
    assert base == {"PATH": "/usr/bin", SHARE: "1"}
    assert out is not None and out[ENV] == "20480" and SHARE not in out


def test_row_drops_only_the_shared_buffers_switch():
    row = next(r for r in lc._PIN_OPT_INS if r.env == ENV)
    assert row.drops == ((SHARE, "1"),) and lc._SHARE_COMPUTE_BUFFERS_ENV == SHARE
    assert all(r.drops == () for r in lc._PIN_OPT_INS if r.env != ENV)
