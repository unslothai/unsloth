# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--kv-resident 16384 (unslothai/llama.cpp#628) for a spilled single-slot Qwen4 above 32K on one Linux CUDA GPU."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

_CMD = [
    "--parallel",
    "1",
    "--flash-attn",
    "on",
    "-c",
    "114688",
    "--cache-type-k",
    "q8_0",
    "--cache-type-v",
    "q8_0",
    "--load-mode",
    "none",
    "--moe-cache-mib",
    "auto",
]
_PAIR = ["--kv-resident", "16384"]


def _flags(
    cmd = None,
    env = None,
    **kw,
):
    args = dict(
        supported = True,
        qwen4 = True,
        gpu_backend = "cuda",
        single_gpu = True,
        resident_share = 0.25,
        pinned = True,
        switch_env = {},
    )
    args.update(kw)
    return lc._kv_resident_flags(_CMD if cmd is None else cmd, {} if env is None else env, **args)


@pytest.fixture(autouse = True)
def _linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")


def test_a_spilled_qwen4_above_32k_gets_the_window():
    assert _flags() == _PAIR
    assert _flags(switch_env = {"UNSLOTH_KV_RESIDENT": "1"}) == _PAIR
    # 3080 10 GB plans project down to 0.15-0.24; the 3060 Q4_K_XL plan measured is 0.25.
    assert _flags(resident_share = 0.0) == _PAIR
    assert _flags(resident_share = 0.29) == _PAIR
    assert _flags(cmd = [*_CMD, "-c", "32769"]) == _PAIR
    # f16 KV and q4_0 KV: the server gates the type itself.
    assert _flags(cmd = _CMD[:6] + _CMD[10:]) == _PAIR


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_the_kill_switch(value):
    assert _flags(switch_env = {"UNSLOTH_KV_RESIDENT": value}) == []


@pytest.mark.parametrize(
    "extra, env",
    [
        (["--kv-resident", "0"], {}),
        (["--kv-resident=4096"], {}),
        ([], {"LLAMA_ARG_KV_RESIDENT": "8192"}),
        ([], {"LLAMA_KV_RESIDENT": "0"}),
    ],
)
def test_a_users_window_wins(extra, env):
    assert _flags(cmd = [*_CMD, *extra], env = env) == []


def test_an_old_build_without_the_flag_gets_nothing():
    assert _flags(supported = False) == []


@pytest.mark.parametrize(
    "kw",
    [
        {"gpu_backend": "rocm"},
        {"gpu_backend": "vulkan"},
        {"gpu_backend": "cpu"},
        {"gpu_backend": "metal"},
        {"single_gpu": False},
        {"qwen4": False},
        {"pinned": False},
    ],
)
def test_not_on_other_backends_cards_or_models(kw):
    assert _flags(**kw) == []


def test_not_off_linux(monkeypatch):
    for platform in ("win32", "darwin"):
        monkeypatch.setattr(sys, "platform", platform)
        assert _flags() == []


# The RTX 4060 Ti 16 GB projected 0.37 (UD-Q4_K_XL) and 0.58 (UD-IQ3_XXS) at 112K and lost 4-9% at 64-100K.
@pytest.mark.parametrize("share", [None, 0.3, 0.37, 0.58, 1.0])
def test_not_where_the_expert_cache_is_not_short(share):
    assert _flags(resident_share = share) == []


@pytest.mark.parametrize(
    "cmd",
    [
        [*_CMD, "-c", "32768"],
        [*_CMD, "-c", "16384"],
        [*_CMD, "--parallel", "2"],
        [*_CMD, "--flash-attn", "off"],
        [*_CMD, "--flash-attn", "auto"],
        [*_CMD, "--moe-cache-mib", "4096"],
        _CMD[:-2],
    ],
)
def test_not_at_32k_with_slots_without_flash_attention_or_the_auto_cache(cmd):
    assert _flags(cmd = cmd) == []


def test_slots_from_the_environment():
    assert (
        _flags(
            env = {"LLAMA_ARG_N_PARALLEL": "2"}, cmd = [c for c in _CMD if c not in ("--parallel", "1")]
        )
        == []
    )


def test_the_probe_reads_the_flag(tmp_path, monkeypatch):
    for listed in (True, False):
        binary = tmp_path / f"llama-server-{listed}"
        binary.write_text("")
        text = "usage: llama-server\n\n-m,    --model FNAME   model path\n"
        if listed:
            text += "--kv-resident N   resident KV window (default: 0)\n"
        done = subprocess.CompletedProcess(args = [str(binary)], returncode = 0, stdout = text, stderr = "")
        monkeypatch.setattr(lc.subprocess, "run", lambda *a, **k: done)
        caps = lc.LlamaCppBackend.probe_server_capabilities(str(binary))
        assert caps["supports_kv_resident"] is listed


def test_a_missing_binary_fails_closed(tmp_path):
    caps = lc.LlamaCppBackend.probe_server_capabilities(str(tmp_path / "absent"))
    assert caps["supports_kv_resident"] is False


def test_the_emitted_pair_stays_recorded_for_the_whole_load():
    # The flash-attention recovery restores an argv snapshot taken from the first launch; a retry must still
    # strip its --kv-resident pair, so the record is set once and never cleared within a load.
    import ast

    tree = ast.parse(Path(lc.__file__).read_text(encoding = "utf-8"))
    assigned = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and target.id == "_kv_resident_pair"
    ]
    assert len(assigned) == 2
    init, emitted = assigned
    assert isinstance(init, ast.List) and not init.elts
    assert isinstance(emitted, ast.Name) and emitted.id == "_kv_resident_now"


def _window_plan(**overrides):
    opts = dict(
        model_path = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        caps = {"supports_kv_resident": True},
        detected = [(0, 11931)],
        total_mib = 12288,
        available_mib = 61440,
        slots = 1,
        backend = "cuda",
        rows = True,
        mtp = True,
        kv = None,
        env = {},
    )
    return lc._qwen4_window_ctx_ok(**{**opts, **overrides})


def test_window_budget_and_matching_argv():
    assert _window_plan()
    assert lc._QWEN4_WINDOW_HOST_BYTES == 960 * 1024**2
    assert lc._QWEN4_WINDOW_DEVICE_BYTES == 680 * 1024**2
    assert lc._QWEN4_WINDOW_PLAN_DEVICE_BYTES == 360 * 1024**2
    cmd = [a for a in _CMD if a not in ("--cache-type-k", "--cache-type-v", "q8_0")]
    cmd[cmd.index("-c") + 1] = "49152"
    assert _flags(cmd = cmd, resident_share = 0.31) == []
    assert _flags(cmd = cmd, resident_share = 0.31, cache_window = True) == ["--kv-resident", "30720"]
    for extra in (["-c", "32768"], ["-c", "65536"], ["--parallel", "2"], ["--kv-resident", "0"]):
        assert _flags(cmd = cmd + extra, resident_share = 0.31, cache_window = True) == []


@pytest.mark.parametrize(
    "kw",
    [
        {"model_path": "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"},
        {"caps": {}},
        {"slots": 2},
        {"available_mib": 49151},
        {"total_mib": 16384},
        {"detected": [(0, 11800), (1, 11800)]},
        {"detected": [(0, 8100)]},
        {"detected": [(0, 11775)]},
        {"rows": False},
        {"mtp": False},
        {"kv": "q8_0"},
        {"backend": "rocm"},
        {"env": {"LLAMA_ARG_CTX_SIZE": "32768"}},
        {"env": {"UNSLOTH_KV_RESIDENT": "off"}},
        {"env": {"LLAMA_KV_RESIDENT": "8192"}},
        {"env": {"GGML_CUDA_KV_RESIDENT": "0"}},
        {"env": {"LLAMA_ARG_KV_OFFLOAD": "0"}},
        {"env": {"LLAMA_ARG_NO_KV_OFFLOAD": ""}},
    ],
)
def test_window_plan_exclusions(kw, monkeypatch):
    assert not _window_plan(**kw)
    monkeypatch.setattr(sys, "platform", "win32")
    assert not _window_plan()


@pytest.mark.parametrize(
    "value, on",
    [
        (None, True),
        ("1", True),
        ("", True),
        ("0", False),
        ("off", False),
        ("false", False),
        ("no", False),
    ],
)
def test_window_default_on_with_kill_switch(value, on):
    env = {} if value is None else {lc._QWEN4_WINDOW_CTX_ENV: value}
    assert lc._qwen4_window_ctx_enabled(env) is on


_PLAIN = [
    "--parallel",
    "1",
    "--flash-attn",
    "on",
    "-c",
    "32768",
    "--load-mode",
    "none",
    "--moe-cache-mib",
    "auto",
    "--fit",
    "on",
    "--fit-target",
    "512",
    "--ubatch-size",
    "1024",
    "--spec-type",
    "none",
]


def _plain_ok(
    cmd = _PLAIN,
    env = None,
    **kw,
):
    args = dict(
        model_path = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        free_mib = 7800,
        total_mib = 8192,
        available_mib = 85 * 1024,
        peak_bytes = 41 * 1024**3,
    )
    args.update(kw)
    return lc._qwen4_plain_window_ok(cmd = cmd, env = env or {}, **args)


def test_plain_window_admission():
    assert _plain_ok()
    assert _plain_ok(free_mib = 9928, total_mib = 10240)
    # The measured FLEET4 RTX 3080 plan: ubatch 1536 and 60 GB of available host RAM.
    assert _plain_ok(
        cmd = [*_PLAIN, "--ubatch-size", "1536", "--cache-ram", "8192"],
        free_mib = 9928,
        total_mib = 10240,
        available_mib = 60 * 1024,
        peak_bytes = 27 * 1024**3,
    )
    assert lc._qwen4_window_device_bytes(lc._QWEN4_PLAIN_WINDOW_CELLS) == 640 * 1024**2
    assert lc._QWEN4_PLAIN_WINDOW_HOST == 1360 * 1024**2
    assert not _plain_ok(cmd = [*_PLAIN, "--cache-type-k", "q8_0"])
    assert not _plain_ok(cmd = [*_PLAIN, "--moe-cache-cpu-share", "0.25"])
    assert not _plain_ok(cmd = [*_PLAIN, "--fit-target", "256"])
    assert not _plain_ok(cmd = [*_PLAIN, "--ubatch-size", "512"])


@pytest.mark.parametrize(
    "kw",
    [
        {"free_mib": None},
        {"free_mib": 7679},
        {"total_mib": 10240},
        {"total_mib": 12288, "free_mib": 12288},
        {"available_mib": 47 * 1024, "peak_bytes": 20 * 1024**3},
        {"peak_bytes": None},
        {"peak_bytes": 42 * 1024**3},
        {"model_path": "Qwen4-35B-A3B-UD-Q5_K_XL.gguf"},
        {"model_path": "Qwen4-35B-A3B-UD-IQ3_XXS.gguf"},
        {"env": {"UNSLOTH_QWEN4_PLAIN_WINDOW": "0"}},
        {"env": {"UNSLOTH_QWEN4_PLAIN_WINDOW": "off"}},
        {"env": {"UNSLOTH_KV_RESIDENT": "0"}},
        {"env": {"UNSLOTH_QWEN4_WINDOW_CTX": "0"}},
        {"env": {"LLAMA_ARG_CTX_SIZE": "32768"}},
        {"env": {"LLAMA_KV_RESIDENT_SINK": "0"}},
        {"env": {"GGML_CUDA_KV_RESIDENT": "0"}},
    ],
)
def test_plain_window_rejects_unpriced_settings(kw):
    assert not _plain_ok(**kw)


def test_plain_window_rechecks_the_final_command():
    assert _flags(_PLAIN) == []
    assert _flags(_PLAIN, plain_window = True) == ["--kv-resident", "28672"]
    assert _flags(_PLAIN, plain_window = True, pinned = False) == []
    assert _flags(_PLAIN, plain_window = True, resident_share = 0.3) == []
    assert _flags(_PLAIN, plain_window = True, supported = False) == []
    assert _flags(_PLAIN, plain_window = True, single_gpu = False) == []
    for extra in (["--spec-type", "draft-mtp"], ["--parallel", "2"], ["--kv-resident", "0"]):
        assert _flags([*_PLAIN, *extra], plain_window = True) == []


@pytest.mark.parametrize(
    "value, on",
    [
        (None, True),
        ("", True),
        ("1", True),
        ("0", False),
        ("off", False),
        ("false", False),
        ("no", False),
    ],
)
def test_plain_window_default_on_with_kill_switch(value, on):
    env = {} if value is None else {lc._QWEN4_PLAIN_WINDOW_ENV: value}
    assert lc._qwen4_plain_window_enabled(env) is on
