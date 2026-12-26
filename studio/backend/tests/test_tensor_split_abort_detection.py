# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = str(_TESTS_DIR.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.llama_cpp import (  # noqa: E402
    GgufLoadIntent,
    LlamaCppBackend,
    _automatic_recovery_load,
)


def _load(module_name: str, file_name: str):
    spec = importlib.util.spec_from_file_location(module_name, _TESTS_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_placement = _load("_placement_harness_split_abort", "test_llama_cpp_placement.py")

_REAL_POPEN = subprocess.Popen
_TWO_GPUS = [(0, 20_000, 24_000), (1, 20_000, 24_000)]

# gdb output pushes the assert beyond the last 50 lines.
_GDB_ABORT = (
    [
        "common_speculative_impl_draft_dflash: - n_max=3, n_min=0, p_min=0.00\n",
        "ggml/src/ggml-backend-meta.cpp:543: "
        "GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed\n",
    ]
    + [f"[New LWP {400000 + i}]\n" for i in range(130)]
    + [
        "[Thread debugging using libthread_db enabled]\n",
        "#1  0x... in ggml_print_backtrace () from libggml-base.so.0\n",
        "#2  0x... in ggml_abort () from libggml-base.so.0\n",
    ]
)

_CRASH = (_GDB_ABORT, -6)


def _last(cmd: list[str], flag: str):
    names = {"--split-mode": ("--split-mode", "-sm"), "--flash-attn": ("--flash-attn", "-fa")}
    at = [i for i, tok in enumerate(cmd) if tok in names.get(flag, (flag,))]
    return cmd[at[-1] + 1] if at else None


@pytest.fixture
def crashing(tmp_path, monkeypatch):
    for name in ("CUDA_VISIBLE_DEVICES", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_SPEC_TYPE"):
        monkeypatch.delenv(name, raising = False)
    LlamaCppBackend._tensor_split_abort_keys.clear()
    backend, gguf = _placement._backend(tmp_path, vulkan = False, memory = list(_TWO_GPUS))

    def crashed(timeout, **_kw):
        if backend._stdout_thread is not None:
            backend._stdout_thread.join(timeout = 2)
        return False

    backend._wait_for_health = crashed
    spawns: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        spawns.append([str(c) for c in cmd])
        lines, code = _CRASH
        return type(
            "Process",
            (),
            {
                "pid": 123,
                "returncode": code,
                "stdout": iter(lines),
                "poll": lambda self: code,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: code,
                "kill": lambda self: None,
            },
        )()

    def load(
        extra_args = None,
        speculative_type = "off",
        dflash_draft_path = None,
        tensor_parallel = True,
        **intent,
    ):
        with (
            patch.object(subprocess, "Popen", side_effect = fake_popen),
            pytest.raises(RuntimeError) as err,
        ):
            backend.load_model(
                GgufLoadIntent(
                    gguf_path = str(gguf),
                    model_identifier = "test",
                    tensor_parallel = tensor_parallel,
                    speculative_type = speculative_type,
                    dflash_draft_path = dflash_draft_path,
                    extra_args = tuple(extra_args) if extra_args else None,
                    **intent,
                )
            )
        return str(err.value)

    yield backend, load, spawns, tmp_path
    LlamaCppBackend._tensor_split_abort_keys.clear()


def _latched(backend) -> bool:
    return LlamaCppBackend._tensor_split_aborts(
        backend._find_llama_server_binary(), "test", ("f16", "f16")
    )


def test_assert_behind_a_gdb_dump_raises_to_layer_split_on_the_first_spawn(crashing):
    backend, load, spawns, _tmp = crashing

    message = load()

    assert "split-axis geometry" in message
    assert len(spawns) == 1, "the --fit and flash-attn retries cannot fix a split-axis abort"
    assert "--split-mode" in spawns[0] and "tensor" in spawns[0]
    assert _latched(backend)


# DFlash under Auto needs UNSLOTH_AUTO_DFLASH=1, else Auto keeps MTP (#22586).
@pytest.mark.parametrize(
    "source", ["dflash_sidecar", "auto_sidecar_opt_in", "extra_args", "environment"]
)
def test_abort_with_a_separate_drafter_is_not_latched_for_the_model(crashing, monkeypatch, source):
    backend, load, spawns, tmp_path = crashing
    drafter = tmp_path / "dflash-test-Q4_K_M.gguf"
    drafter.write_bytes(b"GGUF")

    if source in ("dflash_sidecar", "auto_sidecar_opt_in"):
        probe = backend.probe_server_capabilities
        backend.probe_server_capabilities = lambda *a, **kw: {
            **probe(*a, **kw),
            "supports_dflash": True,
        }
        if source == "auto_sidecar_opt_in":
            monkeypatch.setenv("UNSLOTH_AUTO_DFLASH", "1")
        spec = "dflash" if source == "dflash_sidecar" else "auto"
        message = load(speculative_type = spec, dflash_draft_path = str(drafter))
    elif source == "extra_args":
        message = load(["--model-draft", str(drafter), "--spec-type", "draft-dflash"])
    else:
        monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_MODEL", str(drafter))
        message = load(["--spec-type", "draft-dflash"])

    assert "split-axis geometry" in message
    assert len(spawns) == 1
    if source == "environment":
        assert "--model-draft" not in spawns[0]
    else:
        assert spawns[0][spawns[0].index("--model-draft") + 1] == str(drafter)
    assert not _latched(backend), "a drafter's abort must not keep tensor off for other loads"


# llama.cpp refuses --fit on and --flash-attn off under --split-mode tensor, so neither retry can start.
_REG_ABORT = [
    "ggml_cuda_ar_pipeline_init: initialized AllReduce pipeline: 2 GPUs\n",
    "ggml/src/ggml-backend.cpp:1082: "  # split: the staging log scan reads a whole assert line as a crash
    "GGML_ASSERT(reg) failed\n",
]
_OOM_ABORT = [
    "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: "
    "cudaMalloc failed: out of memory\n",
    "llama_model_load: error loading model: unable to allocate CUDA0 buffer\n",
]
_MTP = ["--spec-type", "draft-mtp"]


@pytest.mark.parametrize(
    "source, extras",
    [
        ("toggle", []),
        ("toggle", _MTP),
        ("extras", ["--split-mode", "tensor"]),
        ("extras", ["-sm", "tensor", *_MTP]),
        ("env", []),
        ("env", _MTP),
    ],
)
@pytest.mark.parametrize(
    "lines, code",
    [(_REG_ABORT, -6), (_REG_ABORT, 0xC0000409), (_OOM_ABORT, -6)],
    ids = ["assert-linux", "assert-windows", "out-of-memory"],
)
def test_a_crashed_tensor_launch_goes_straight_to_the_layer_split(
    crashing, monkeypatch, source, extras, lines, code
):
    backend, load, spawns, _tmp = crashing
    monkeypatch.setattr(sys.modules[__name__], "_CRASH", (lines, code))
    if source == "env":
        monkeypatch.setenv("LLAMA_ARG_SPLIT_MODE", "tensor")

    message = load(extras, tensor_parallel = source == "toggle")

    assert [_last(c, "--fit") for c in spawns if _last(c, "--split-mode") == "tensor"] == ["off"]
    assert len(spawns) == 1 and _last(spawns[0], "--flash-attn") != "off"
    assert "--split-mode tensor" in message and "layer split" in message
    assert not _latched(backend), "an unknown crash must not keep tensor off for later loads"


def test_a_crash_on_the_first_mtp_decode_under_tensor_goes_straight_to_the_layer_split(
    crashing, monkeypatch
):
    backend, load, spawns, _tmp = crashing
    monkeypatch.setattr(sys.modules[__name__], "_CRASH", (_REG_ABORT, -6))
    backend._wait_for_health = lambda timeout, **_kw: True
    backend._probe_mtp_decode = lambda *a, **kw: False

    message = load(_MTP)

    assert len(spawns) == 1
    assert "--split-mode tensor" in message and "layer split" in message


@pytest.mark.parametrize("why", ["crash_reload", "fallback_off"])
@pytest.mark.parametrize("lines", [_REG_ABORT, _OOM_ABORT], ids = ["assert", "out-of-memory"])
@pytest.mark.parametrize("healthy_first", [False, True], ids = ["startup", "first-decode"])
def test_without_a_layer_fallback_a_crashed_tensor_launch_still_drops_mtp(
    crashing, monkeypatch, why, lines, healthy_first
):
    backend, load, spawns, _tmp = crashing
    monkeypatch.setattr(sys.modules[__name__], "_CRASH", (lines, -6))
    if healthy_first:
        crashed = backend._wait_for_health
        backend._wait_for_health = lambda timeout, **kw: len(spawns) == 1 or crashed(timeout, **kw)
        backend._probe_mtp_decode = lambda *a, **kw: False
    if why == "fallback_off":
        monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
        message = load(_MTP)
    else:
        with _automatic_recovery_load():
            message = load(_MTP)

    assert "layer split" not in message
    assert {_last(c, "--split-mode") for c in spawns} == {"tensor"}
    assert "off" not in [_last(c, "--flash-attn") for c in spawns]
    assert _last(spawns[0], "--spec-type") == "draft-mtp"
    assert _last(spawns[-1], "--spec-type") != "draft-mtp"


@pytest.mark.parametrize("reload", [False, True], ids = ["load", "crash_reload"])
def test_a_tensor_launch_out_of_memory_halves_its_context_only_without_a_layer_fallback(
    crashing, monkeypatch, reload
):
    _backend, load, spawns, _tmp = crashing
    lines = [*_OOM_ABORT, "failed to create context with model\n"]
    monkeypatch.setattr(sys.modules[__name__], "_CRASH", (lines, -6))

    with _automatic_recovery_load() if reload else contextlib.nullcontext():
        load(n_ctx = 65536, max_seq_length_auto_derived = True)

    contexts = [int(_last(c, "-c")) for c in spawns]
    assert contexts[:2] == ([65536, 32768] if reload else [65536])


def test_a_crashed_layer_launch_keeps_its_fit_and_flash_attention_retries(crashing, monkeypatch):
    _backend, load, spawns, _tmp = crashing
    monkeypatch.setattr(sys.modules[__name__], "_CRASH", (_REG_ABORT, -6))

    load(["--split-mode", "layer"], tensor_parallel = False)

    assert "off" in [_last(c, "--flash-attn") for c in spawns]
    assert len(spawns) > 1
