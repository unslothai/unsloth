# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Default-on CUDA pins for the MoE expert cache: the #671 compact miss fetch on Qwen4
``--moe-cache-mib auto`` launches (the only model it was measured on), and the #658 down-bank
overlap extended to qwen35moe (Qwen3.5 / Qwen3.6-35B-A3B)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

COMPACT = {"GGML_CUDA_MOE_COMPACT_FETCH": "1"}
DOWN = {"GGML_CUDA_MOE_DOWN_OVERLAP": "1"}
KEYS = (*COMPACT, *DOWN)
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "launch_plan" / "golden.txt"


def _cmd(model):
    return [
        "llama-server",
        "-m",
        model,
        "--parallel",
        "1",
        "--fit",
        "on",
        "--moe-cache-mib",
        "auto",
    ]


QWEN4_CMD = _cmd("Qwen4-35B-A3B-UD-Q4_K_XL.gguf")
QWEN36_CMD = _cmd("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
GEMMA_CMD = _cmd("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
INKLING_CMD = _cmd("Inkling2-mini-UD-Q4_K_XL.gguf")


def _pin(
    cmd,
    env = None,
    *,
    backend = "cuda",
    single = True,
    gemma4 = False,
    qwen4 = False,
    qwen35moe = False,
    inkling2 = False,
    switch = None,
):
    env = {} if env is None else env
    return _ours(
        lc._cuda_pin_env(
            cmd,
            env,
            gpu_backend = backend,
            single_gpu = single,
            gemma4 = gemma4,
            qwen4 = qwen4,
            inkling2 = inkling2,
            switch_env = {} if switch is None else switch,
            qwen35moe = qwen35moe,
        ),
        env,
    )


def _ours(out, env):
    """The launch env restricted to these two pins (other model pins are covered elsewhere), or None when
    neither of them was added."""
    if out is None:
        return None
    added = {k: v for k, v in out.items() if k in KEYS and k not in env}
    return {**env, **added} if added else None


ENGAGED = [
    ("qwen4", QWEN4_CMD, {"qwen4": True}, {**COMPACT, **DOWN}),
    ("qwen36", QWEN36_CMD, {"qwen35moe": True}, DOWN),
]


@pytest.mark.parametrize("name, cmd, flags, expected", ENGAGED, ids = [e[0] for e in ENGAGED])
def test_moe_cache_auto_engages_by_default(name, cmd, flags, expected):
    env = {"A": "1"}
    assert _pin(cmd, env, **flags) == {"A": "1", **expected}
    assert env == {"A": "1"}
    assert _pin([*cmd[:-2], "--moe-cache-mib=auto"], **flags) == expected


def test_compact_fetch_is_qwen4_only():
    # Measured on Qwen4 only: Qwen3.6, Gemma-4 and Inkling keep the plain fetch until timed.
    assert _pin(QWEN36_CMD, qwen35moe = True) == DOWN
    assert _pin(GEMMA_CMD, gemma4 = True) is None
    assert _pin(INKLING_CMD, inkling2 = True) is None
    assert _pin(INKLING_CMD) is None
    assert _pin(QWEN36_CMD) is None


def test_qwen36_gets_down_overlap_without_qwen4_flag():
    assert _pin(QWEN36_CMD, qwen35moe = True) == DOWN


@pytest.mark.parametrize("name, cmd, flags, expected", ENGAGED, ids = [e[0] for e in ENGAGED])
def test_multi_gpu_not_engaged(name, cmd, flags, expected):
    assert _pin(cmd, single = False, **flags) is None


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
@pytest.mark.parametrize("name, cmd, flags, expected", ENGAGED, ids = [e[0] for e in ENGAGED])
def test_non_cuda_not_engaged(backend, name, cmd, flags, expected):
    assert _pin(cmd, backend = backend, **flags) is None


@pytest.mark.parametrize(
    "tail",
    [
        [],
        ["--moe-cache-mib", "4096"],
        ["--moe-cache-mib", "0"],
        ["--moe-cache-mib", "auto", "--moe-cache-mib", "0"],
    ],
)
@pytest.mark.parametrize("name, cmd, flags, expected", ENGAGED, ids = [e[0] for e in ENGAGED])
def test_needs_moe_cache_auto(tail, name, cmd, flags, expected):
    assert _pin([*cmd[:-2], *tail], **flags) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_compact_fetch_kill_switch(value):
    off = {"UNSLOTH_MOE_COMPACT_FETCH": value}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = off) == DOWN
    both = {**off, "UNSLOTH_MOE_DOWN_OVERLAP": value}
    assert _pin(QWEN4_CMD, qwen4 = True, switch = both) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_down_overlap_kill_switch_covers_qwen36(value):
    off = {"UNSLOTH_MOE_DOWN_OVERLAP": value}
    assert _pin(QWEN36_CMD, qwen35moe = True, switch = off) is None
    assert _pin(QWEN4_CMD, qwen4 = True, switch = off) == COMPACT


def test_kill_switches_read_from_process_env(monkeypatch):
    def run(**flags):
        kw = {"qwen4": False, "qwen35moe": False, **flags}
        out = lc._cuda_pin_env(
            QWEN4_CMD, {}, gpu_backend = "cuda", single_gpu = True, gemma4 = False, **kw
        )
        return _ours(out, {})

    monkeypatch.delenv("UNSLOTH_MOE_COMPACT_FETCH", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_DOWN_OVERLAP", raising = False)
    assert run(qwen4 = True) == {**COMPACT, **DOWN}
    assert run(qwen35moe = True) == DOWN
    monkeypatch.setenv("UNSLOTH_MOE_COMPACT_FETCH", "0")
    assert run(qwen4 = True) == DOWN
    monkeypatch.setenv("UNSLOTH_MOE_DOWN_OVERLAP", "0")
    assert run(qwen4 = True) is None
    assert run(qwen35moe = True) is None


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_compact_fetch_value_wins(value):
    env = {"GGML_CUDA_MOE_COMPACT_FETCH": value}
    assert _pin(QWEN4_CMD, dict(env), qwen4 = True) == {**env, **DOWN}


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_inherited_down_overlap_value_wins(value):
    env = {"GGML_CUDA_MOE_DOWN_OVERLAP": value}
    assert _pin(QWEN36_CMD, dict(env), qwen35moe = True) is None
    assert _pin(QWEN4_CMD, dict(env), qwen4 = True) == {**env, **COMPACT}


def test_existing_callers_default_to_no_qwen35moe():
    out = lc._cuda_pin_env(
        QWEN36_CMD, {}, gpu_backend = "cuda", single_gpu = True, gemma4 = False, qwen4 = False
    )
    assert _ours(out, {}) is None


def _bare_backend(arch, scan = None):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = arch
    if scan is not None:
        backend._gguf_tensor_scan = scan
    return backend


@pytest.mark.parametrize(
    "arch, expected",
    [
        ("qwen35moe", True),
        ("qwen4exp", False),
        ("qwen35", False),
        ("qwen3moe", False),
        ("gemma4", False),
    ],
)
def test_is_qwen35moe_model_reads_architecture(arch, expected):
    assert _bare_backend(arch)._is_qwen35moe_model("x.gguf") is expected


def test_is_qwen35moe_model_falls_back_to_gguf_scan():
    assert (
        _bare_backend(None, lambda _p: ("qwen35moe", {}, 0))._is_qwen35moe_model("x.gguf") is True
    )
    assert _bare_backend(None, lambda _p: None)._is_qwen35moe_model("x.gguf") is False

    def boom(_p):
        raise OSError("unreadable")

    assert _bare_backend(None, boom)._is_qwen35moe_model("x.gguf") is False


def test_spawn_site_passes_qwen35moe_and_logs_pins():
    src = Path(lc.__file__).read_text(encoding = "utf-8")
    i = src.index("else _cuda_pin_env(")
    assert "qwen35moe = self._is_qwen35moe_model(model_path)" in src[i : i + 1000]
    j = src.index('"CUDA pins: %s."')
    # The log line keeps GGML_CUDA_* keys, which covers both pins.
    assert '"GGML_CUDA_"' in src[j : j + 800]


def test_golden_cells_carry_pins():
    rows = [
        r
        for r in GOLDEN.read_text(encoding = "utf-8").splitlines()
        if r.startswith(("cuda-", "rocm-"))
    ]
    engaged = [r for r in rows if r.startswith("cuda-") and " moe=auto " in r]
    assert any("|qwen4_" in r for r in engaged) and any("|qwen36_" in r for r in engaged)
    for row in rows:
        on = row in engaged
        assert ("GGML_CUDA_MOE_COMPACT_FETCH=1" in row) == (on and "|qwen4_" in row), row
        if "|qwen36_" in row:
            assert ("GGML_CUDA_MOE_DOWN_OVERLAP=1" in row) == on, row
