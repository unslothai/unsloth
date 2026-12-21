# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLAMA_KV_LEND_CARRY: a KV lend growth refills the new MoE cache with the old one's experts. Set only beside
LLAMA_KV_LEND on the measured launch (Gemma 4, one 16 GB class ROCm card), when libllama reads it and carries the
carry log text; not on Qwen4 (measured slower), CUDA (unmeasured) or the 12 GB class."""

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

LEND = "LLAMA_KV_LEND"
CARRY = "LLAMA_KV_LEND_CARRY"
SWITCH = "UNSLOTH_KV_LEND_CARRY"
SHARE = "LLAMA_SHARE_COMPUTE_BUFFERS"
CACHE = ["--moe-cache-mib", "auto"]
G16 = ["-c", "139776", "-np", "2", "--fit", "on", *CACHE]
Q16 = ["-c", "172032", "-np", "2", "--fit", "on", *CACHE]
G12 = ["-c", "133888", "-np", "2", "--fit", "on", *CACHE]
FREE16 = (16236,)
FREE12 = (12015,)
IDX_NEW = b"(llama_kv_cache / _iswa / llama_memory_hybrid / _iswa / _idx only)"
CARRY_LOG = b"KV lend: %zu cached experts (%.2f MiB) carried into the new MoE cache, %zu dropped"


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    for row in lc._PIN_OPT_INS:
        monkeypatch.delenv(row.env, raising = False)
        monkeypatch.delenv(row.switch, raising = False)
    monkeypatch.delenv(SHARE, raising = False)
    _clear()
    yield
    _clear()


def _build(
    tmp_path: Path,
    carry: bool = True,
    carry_log: bool = True,
) -> str:
    # The pin before the carry commit reads LLAMA_KV_LEND but neither LLAMA_KV_LEND_CARRY nor its log text.
    keys = [LEND, "LLAMA_KV_LEND_COMPACT"] + (
        [CARRY, "LLAMA_KV_LEND_CARRY_VERIFY"] if carry else []
    )
    data = b"\x7fELF" + b"\0" * 32 + b"".join(k.encode() + b"\0" for k in keys) + b"\0" * 32
    data += IDX_NEW + b"\0" * 32
    if carry_log:
        data += CARRY_LOG + b" (LLAMA_KV_LEND_CARRY)\n\0"
    (tmp_path / "libllama.so.1.1.1").write_bytes(data)
    (tmp_path / "libllama.so.1").symlink_to("libllama.so.1.1.1")
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF" + b"\0" * 64)
    return str(server)


def _carry_row():
    rows = [row for row in lc._PIN_OPT_INS if row.env == CARRY]
    assert len(rows) == 1, "no LLAMA_KV_LEND_CARRY row"
    return rows[0]


def _run(
    binary,
    args = G16,
    env = None,
    arch = "gemma4",
    backend = "rocm",
    n_gpus = 1,
    free = FREE16,
):
    _carry_row()
    env = {} if env is None else env
    cmd = [binary, "-m", "m.gguf", *args]
    done = lc._pin_opt_in_env(
        cmd, env, architecture = arch, backend = backend, n_gpus = n_gpus, gpu_free_mib = free
    )
    return [d for d in done if d in (LEND, CARRY)], env


@pytest.mark.parametrize("free", [(15361,), FREE16, (17408,)])
def test_rocm_16gb_gemma_lend_launch_gets_the_carry(tmp_path, free):
    done, env = _run(_build(tmp_path), free = free)
    assert done == [LEND, CARRY]
    assert env[LEND] == "20480" and env[CARRY] == "1"


def test_row_is_rocm_gemma_16gb_only():
    row = _carry_row()
    assert row.switch == SWITCH and row.value == "1"
    assert row.archs == lc._GEMMA4_ARCHS and "qwen4exp" not in row.archs
    assert row.backends == frozenset({"rocm"})
    assert row.free_mib == lc._KV_LEND_FREE_MIB_16
    assert row.globs == lc._LLAMA_LIB_GLOBS
    assert row.markers == (b"carried into the new MoE cache",)
    # After the 16 GB Gemma lend row, whose LLAMA_KV_LEND it needs.
    envs = [r.env for r in lc._PIN_OPT_INS]
    assert envs.index(CARRY) > max(i for i, e in enumerate(envs) if e == LEND)


def test_qwen4_lends_without_the_carry(tmp_path):
    done, env = _run(_build(tmp_path), Q16, arch = "qwen4exp")
    assert done == [LEND] and CARRY not in env


def test_cuda_16gb_gemma_lends_without_the_carry(tmp_path):
    done, env = _run(_build(tmp_path), backend = "cuda")
    assert done == [LEND] and CARRY not in env


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_12gb_class_gets_no_carry(tmp_path, backend):
    done, env = _run(_build(tmp_path), G12, backend = backend, free = FREE12)
    assert CARRY not in done and CARRY not in env


@pytest.mark.parametrize("arch", ["inkling2", "nemochonk", None])
def test_other_archs_get_no_carry(tmp_path, arch):
    done, env = _run(_build(tmp_path), arch = arch)
    assert CARRY not in done and CARRY not in env


@pytest.mark.parametrize("free", [(15360,), (17409,), (23000,), None, (16236, 16236)])
def test_outside_the_16gb_class_gets_no_carry(tmp_path, free):
    done, env = _run(_build(tmp_path), free = free)
    assert done == [] and CARRY not in env


@pytest.mark.parametrize("carry, carry_log", [(False, False), (True, False), (False, True)])
def test_build_without_the_carry_lends_only(tmp_path, carry, carry_log):
    # Today's prebuilts (pin before the carry commit) lend but would ignore the switch: do not set it.
    done, env = _run(_build(tmp_path, carry = carry, carry_log = carry_log))
    assert done == [LEND] and CARRY not in env


@pytest.mark.parametrize("value", ["0", "1", "off", ""])
def test_user_value_wins(tmp_path, value):
    done, env = _run(_build(tmp_path), env = {CARRY: value})
    assert done == [LEND] and env[CARRY] == value


def test_kill_switches(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv(SWITCH, "off")
    done, env = _run(binary)
    assert done == [LEND] and CARRY not in env
    monkeypatch.delenv(SWITCH)
    monkeypatch.setenv("UNSLOTH_KV_LEND", "off")
    _clear()
    done, env = _run(binary)
    assert done == [] and CARRY not in env and LEND not in env


def test_no_carry_without_lending(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    # A user's shared compute buffers keep lending off, so the carry has nothing to act on.
    monkeypatch.setenv(SHARE, "1")
    done, env = _run(binary, env = {SHARE: "1"})
    assert done == [] and CARRY not in env
    monkeypatch.delenv(SHARE)
    for value in ("0", "x", ""):
        done, env = _run(binary, env = {LEND: value})
        assert done == [] and CARRY not in env, value
    # No MoE cache or a context under twice the lent start: no lend launch.
    for args in (["-c", "139776"], ["-c", "40959", *CACHE]):
        done, env = _run(binary, args)
        assert done == [] and CARRY not in env, args


def test_users_own_lend_gets_the_carry(tmp_path):
    done, env = _run(_build(tmp_path), env = {LEND: "16384"})
    assert done == [CARRY] and env[LEND] == "16384" and env[CARRY] == "1"


def test_on_lifts_backend_and_card_class_not_lend(tmp_path, monkeypatch):
    binary = _build(tmp_path)
    monkeypatch.setenv(SWITCH, "on")
    done, env = _run(binary, backend = "cuda")
    assert done == [LEND, CARRY]
    # =on never sets it without a lending env or on a build without the carry.
    done, env = _run(binary, backend = "vulkan")
    assert done == [] and CARRY not in env
    other = tmp_path / "stock"
    other.mkdir()
    done, env = _run(_build(other, carry = False, carry_log = False))
    assert done == [LEND] and CARRY not in env
