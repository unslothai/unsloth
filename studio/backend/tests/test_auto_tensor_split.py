# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_placement import (  # noqa: E402
    LlamaCppBackend,
    _backend_non_vulkan,
    _launch,
    llama_cpp_module,
)
from core.inference.auto_tensor_split import auto_tensor_split_reason  # noqa: E402
from utils.hardware import nvidia as _nvidia  # noqa: E402

_T4 = 15360
_PAIR = [(0, 15000, _T4), (1, 15000, _T4)]
_ROWS = [
    dict(index = 0, name = "Tesla T4", total_mib = _T4, util_pct = 0.0),
    dict(index = 1, name = "Tesla T4", total_mib = _T4, util_pct = 0.0),
]


def _reason(**overrides):
    kwargs = dict(
        platform = "linux",
        backends = {"cuda", "cpu"},
        help_lists_tensor = True,
        gpu_memory_mode = "auto",
        tensor_parallel = False,
        tensor_split = None,
        gpu_ids = None,
        extra_args = None,
        env = {},
        n_moe_layers = 0,
        gpus = [(i, f) for i, f, _ in _PAIR],
        total_by_idx = {i: t for i, _, t in _PAIR},
        shared_gpus = (),
        smi_rows = lambda: _ROWS,
    )
    kwargs.update(overrides)
    return auto_tensor_split_reason(**kwargs)


def test_a_dense_model_on_a_matching_idle_pair_is_split_by_tensor():
    assert _reason() is None


@pytest.mark.parametrize(
    "overrides, why",
    [
        (dict(env = {"UNSLOTH_AUTO_TENSOR_SPLIT": "0"}), "UNSLOTH_AUTO_TENSOR_SPLIT=0"),
        (dict(platform = "win32"), "not Linux"),
        (dict(backends = {"hip", "cpu"}), "not a CUDA build"),
        (dict(backends = {"vulkan", "cpu"}), "not a CUDA build"),
        (dict(help_lists_tensor = False), "no --split-mode tensor"),
        (dict(gpu_memory_mode = "manual"), "placement chosen by the user"),
        (dict(tensor_parallel = True), "placement chosen by the user"),
        (dict(tensor_split = [1, 1]), "placement chosen by the user"),
        (dict(gpu_ids = [0, 1]), "placement chosen by the user"),
        (dict(extra_args = ["-sm", "layer"]), "extra arguments or environment"),
        (dict(extra_args = ["--tensor-split=3,1"]), "extra arguments or environment"),
        (dict(extra_args = ["--main-gpu", "1"]), "extra arguments or environment"),
        (dict(extra_args = ["--device", "CUDA0"]), "extra arguments or environment"),
        (dict(extra_args = ["-ngl", "40"]), "extra arguments or environment"),
        (dict(env = {"LLAMA_ARG_SPLIT_MODE": "layer"}), "extra arguments or environment"),
        (dict(env = {"CUDA_VISIBLE_DEVICES": "0,1"}), "extra arguments or environment"),
        (dict(refused = True), "failed for this model"),
        (dict(n_moe_layers = 40), "MoE model"),
        (dict(gpus = [(0, 15000)], total_by_idx = {0: _T4}), "not a pair"),
        (
            dict(
                gpus = [(0, 15000), (1, 15000), (2, 15000)],
                total_by_idx = {0: _T4, 1: _T4, 2: _T4},
            ),
            "not a pair",
        ),
        (dict(shared_gpus = {1}), "another model"),
        (dict(total_by_idx = {0: _T4, 1: 24576}), "differ in memory"),
        (dict(gpus = [(0, 15000), (1, 9000)]), "busy"),
        (
            dict(smi_rows = lambda: [_ROWS[0], dict(_ROWS[1], name = "NVIDIA L4")]),
            "different GPU models",
        ),
        (dict(smi_rows = lambda: [_ROWS[0], dict(_ROWS[1], util_pct = 55.0)]), "busy"),
        (dict(smi_rows = lambda: None), "nvidia-smi did not answer"),
    ],
)
def test_everything_else_keeps_todays_launch(overrides, why):
    reason = _reason(**overrides)
    assert reason is not None and why in reason


def test_nvidia_smi_is_not_asked_unless_everything_else_holds():
    calls = []
    _reason(n_moe_layers = 40, smi_rows = lambda: calls.append(1) or _ROWS)
    assert calls == []


def _two_t4_launch(
    tmp_path,
    monkeypatch,
    *,
    moe = False,
    **load_kwargs,
):
    for name in ("UNSLOTH_AUTO_TENSOR_SPLIT", "CUDA_VISIBLE_DEVICES", "LLAMA_ARG_SPLIT_MODE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "platform", "linux")
    backend, gguf = _backend_non_vulkan(tmp_path, memory = _PAIR)
    # A CUDA build would ask torch for device properties; this test host has no GPU to answer.
    monkeypatch.setattr(LlamaCppBackend, "_cuda_device_info", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(_nvidia, "cuda_device_info_or_torch", lambda *a, **k: None)
    backend._installed_ggml_backends = lambda _binary = None: frozenset({"cuda", "cpu"})
    real_probe = LlamaCppBackend.probe_server_capabilities.__func__
    monkeypatch.setattr(
        LlamaCppBackend,
        "probe_server_capabilities",
        classmethod(
            lambda cls, binary = None: {
                **real_probe(cls, binary),
                "supports_split_mode_tensor": True,
            }
        ),
    )
    monkeypatch.setattr(llama_cpp_module, "nvidia_smi_rows", lambda: list(_ROWS), raising = False)
    if moe:
        backend._n_experts = 8
        backend._n_layers = 40
    load_kwargs.setdefault("n_ctx", 4096)
    captured = _launch(backend, gguf, **load_kwargs)
    backend._test_launch_env = captured["env"]
    return backend, captured["cmd"]


def _split_mode(cmd):
    for flag in ("--split-mode", "-sm"):
        if flag in cmd:
            return cmd[cmd.index(flag) + 1]
    return None


def test_a_dense_load_on_two_idle_t4s_launches_a_tensor_split(tmp_path, monkeypatch):
    backend, cmd = _two_t4_launch(tmp_path, monkeypatch)
    assert _split_mode(cmd) == "tensor"
    assert backend._auto_tensor_parallel is True
    assert backend._test_launch_env.get("CUDA_VISIBLE_DEVICES") in (None, "0,1")


def test_the_kill_switch_keeps_the_layer_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_AUTO_TENSOR_SPLIT", "0")
    for name in ("CUDA_VISIBLE_DEVICES", "LLAMA_ARG_SPLIT_MODE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "platform", "linux")
    backend, gguf = _backend_non_vulkan(tmp_path, memory = _PAIR)
    monkeypatch.setattr(LlamaCppBackend, "_cuda_device_info", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(_nvidia, "cuda_device_info_or_torch", lambda *a, **k: None)
    backend._installed_ggml_backends = lambda _binary = None: frozenset({"cuda", "cpu"})
    monkeypatch.setattr(llama_cpp_module, "nvidia_smi_rows", lambda: list(_ROWS), raising = False)
    cmd = _launch(backend, gguf, n_ctx = 4096)["cmd"]
    assert _split_mode(cmd) != "tensor"
    assert backend._auto_tensor_parallel is False


def test_a_rocm_build_on_the_same_pair_keeps_the_layer_launch(tmp_path, monkeypatch):
    backend, gguf = _backend_non_vulkan(tmp_path, memory = _PAIR)
    monkeypatch.setattr(LlamaCppBackend, "_cuda_device_info", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(_nvidia, "cuda_device_info_or_torch", lambda *a, **k: None)
    for name in ("UNSLOTH_AUTO_TENSOR_SPLIT", "CUDA_VISIBLE_DEVICES", "LLAMA_ARG_SPLIT_MODE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(sys, "platform", "linux")
    backend._installed_ggml_backends = lambda _binary = None: frozenset({"hip", "cpu"})
    monkeypatch.setattr(llama_cpp_module, "nvidia_smi_rows", lambda: list(_ROWS), raising = False)
    cmd = _launch(backend, gguf, n_ctx = 4096)["cmd"]
    assert _split_mode(cmd) != "tensor"


def test_a_dflash_drafter_keeps_the_layer_launch(tmp_path, monkeypatch):
    drafter = tmp_path / "dflash.gguf"
    drafter.write_bytes(b"GGUF")
    backend, cmd = _two_t4_launch(
        tmp_path, monkeypatch, speculative_type = "dflash", dflash_draft_path = str(drafter)
    )
    assert _split_mode(cmd) != "tensor"
    assert backend._auto_tensor_parallel is False


def test_a_moe_on_the_same_pair_keeps_the_layer_launch(tmp_path, monkeypatch):
    backend, cmd = _two_t4_launch(tmp_path, monkeypatch, moe = True)
    assert backend.n_moe_layers > 0
    assert _split_mode(cmd) != "tensor"


def _failing_tensor_load(backend, gguf, *, marker):
    import subprocess
    from unittest.mock import patch

    from test_llama_cpp_placement import _REAL_POPEN, GgufLoadIntent

    modes, state = [], {}

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        dead = _split_mode(cmd) == "tensor"
        modes.append(_split_mode(cmd))
        state["dead"] = dead
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": iter([marker + "\n"] if dead and marker else []),
                "returncode": 1 if dead else None,
                "poll": (lambda self: 1) if dead else (lambda self: None),
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    backend._wait_for_health = lambda timeout, **_kw: not state.get("dead")
    # A relaunch would wait on a VRAM probe this host cannot answer.
    backend._wait_for_vram_settle = lambda *_a, **_kw: None
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        loaded = backend.load_model(
            GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 4096)
        )
    return loaded, modes


@pytest.mark.parametrize(
    "marker",
    [
        "llama_model_load: error: split_mode_tensor not implemented for architecture 'llama'",
        "ggml-backend.cpp:1100: GGML_ASSERT(*cur_backend_id != -1) failed",
        "",
    ],
)
def test_a_failed_auto_tensor_launch_loads_with_a_layer_split(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(LlamaCppBackend, "_auto_tensor_split_failed", set())
    monkeypatch.setattr(LlamaCppBackend, "_tensor_split_unsupported_archs", set())
    backend, cmd = _two_t4_launch(tmp_path, monkeypatch)
    assert _split_mode(cmd) == "tensor"
    backend._kill_process()
    gguf = tmp_path / "model.gguf"
    loaded, modes = _failing_tensor_load(backend, gguf, marker = marker)
    assert loaded is True and modes[0] == "tensor" and modes[-1] != "tensor"
    assert backend._auto_tensor_parallel is False
    loaded, modes = _failing_tensor_load(backend, gguf, marker = marker)
    assert loaded is True and "tensor" not in modes


sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tensor_parallel import _loaded_backend, _target_state  # noqa: E402


@pytest.mark.parametrize("reload_kwargs", [{}, {"n_ctx": 8192}])
def test_a_tensor_request_clears_the_auto_mark(tmp_path, monkeypatch, reload_kwargs):
    backend, _cmd = _two_t4_launch(tmp_path, monkeypatch)
    assert backend._auto_tensor_parallel is True
    backend._wait_for_vram_settle = lambda *_a, **_kw: None
    # Adopted ({}) or reloaded (new context) by the toggle, the server is no longer Auto's,
    # so turning the toggle off later must reload instead of reusing it.
    kwargs = {"n_ctx": 4096, "tensor_parallel": True, **reload_kwargs}
    _launch(backend, tmp_path / "model.gguf", **kwargs)
    assert backend._tensor_parallel is True
    assert backend._auto_tensor_parallel is False


@pytest.mark.parametrize("auto", [True, False])
def test_an_identical_repeat_reuses_an_auto_tensor_server(auto):
    backend = _loaded_backend(True)
    backend._auto_tensor_parallel = auto
    assert _target_state(backend, False) is auto
    assert _target_state(backend, True) is True


from core.inference.tensor_fallback import (  # noqa: E402
    TensorSplitRefused,
    load_with_tensor_fallback,
)


def test_strict_mode_refuses_the_layer_retry_of_a_failed_auto_tensor_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_auto_tensor_split_failed", set())
    monkeypatch.setattr(LlamaCppBackend, "_tensor_split_unsupported_archs", set())
    backend, _cmd = _two_t4_launch(tmp_path, monkeypatch)
    backend._kill_process()
    monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
    marker = "ggml-backend.cpp:1100: GGML_ASSERT(*cur_backend_id != -1) failed"
    with pytest.raises(TensorSplitRefused, match = "UNSLOTH_AUTO_TENSOR_SPLIT=0") as info:
        _failing_tensor_load(backend, tmp_path / "model.gguf", marker = marker)
    assert "UNSLOTH_TENSOR_SPLIT_FALLBACK=0" in str(info.value)


def _requested_tensor_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend, "_tensor_split_aborts", classmethod(lambda cls, *a, **k: True)
    )
    return _two_t4_launch(tmp_path, monkeypatch, tensor_parallel = True)


def test_a_dropped_tensor_request_is_reported_to_the_user(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", raising = False)
    backend, cmd = _requested_tensor_dropped(tmp_path, monkeypatch)
    assert _split_mode(cmd) != "tensor"
    assert "Tensor parallelism was requested but not used" in backend.last_load_warning
    assert "aborted on a tensor split" in backend.last_load_warning


def test_strict_mode_fails_a_dropped_tensor_request_before_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
    with pytest.raises(TensorSplitRefused, match = "aborted on a tensor split"):
        _requested_tensor_dropped(tmp_path, monkeypatch)


def test_strict_mode_leaves_a_layer_load_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
    monkeypatch.setenv("UNSLOTH_AUTO_TENSOR_SPLIT", "0")
    for name in ("CUDA_VISIBLE_DEVICES", "LLAMA_ARG_SPLIT_MODE"):
        monkeypatch.delenv(name, raising = False)
    backend, gguf = _backend_non_vulkan(tmp_path, memory = _PAIR)
    monkeypatch.setattr(LlamaCppBackend, "_cuda_device_info", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(_nvidia, "cuda_device_info_or_torch", lambda *a, **k: None)
    cmd = _launch(backend, gguf, n_ctx = 4096)["cmd"]
    assert _split_mode(cmd) != "tensor"
    assert not (backend.last_load_warning or "").startswith("Tensor parallelism")


def _route_fallback(monkeypatch, strict, first):
    import asyncio

    if strict:
        monkeypatch.setenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", "0")
    else:
        monkeypatch.delenv("UNSLOTH_TENSOR_SPLIT_FALLBACK", raising = False)
    calls, noted = [], []

    async def attempt(tensor_parallel, extra_args):
        calls.append(tensor_parallel)
        if tensor_parallel and isinstance(first, Exception):
            raise first
        return first if tensor_parallel else True

    coro = load_with_tensor_fallback(
        attempt,
        requested_tensor = True,
        extra_args = None,
        label = "m",
        on_fallback = lambda: noted.append(1),
    )
    return asyncio.run(coro), calls, noted


def test_route_layer_retry_is_reported():
    with pytest.MonkeyPatch.context() as mp:
        ok, calls, noted = _route_fallback(mp, strict = False, first = False)
    assert ok is True and calls == [True, False] and noted == [1]


@pytest.mark.parametrize("first", [False, RuntimeError("GGML_ASSERT")])
def test_strict_mode_skips_the_route_layer_retry(first):
    with pytest.MonkeyPatch.context() as mp:
        with pytest.raises((TensorSplitRefused, RuntimeError)) as info:
            _route_fallback(mp, strict = True, first = first)
    if first is False:
        assert isinstance(info.value, TensorSplitRefused)
    else:
        assert info.value is first


def test_a_planner_refusal_is_never_retried_as_a_layer_split():
    with pytest.MonkeyPatch.context() as mp:
        with pytest.raises(TensorSplitRefused):
            _route_fallback(mp, strict = False, first = TensorSplitRefused("x"))


def test_every_tensor_request_drop_names_its_reason():
    import ast
    import inspect
    import textwrap

    fn = ast.parse(textwrap.dedent(inspect.getsource(LlamaCppBackend.load_model))).body[0]

    def assigns(
        body,
        name,
        value = None,
    ):
        return any(
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
            and (value is None or (isinstance(n.value, ast.Constant) and n.value.value is value))
            for n in body
        )

    drops = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.If) and assigns(node.body, "tensor_parallel", False)
    ]
    unnamed = [
        ast.unparse(node.test)
        for node in drops
        # Virtualised Metal rewrites the load before _tp_requested is read.
        if ast.unparse(node.test) != "_paravirtual_cpu_forced"
        and not assigns(node.body, "_tp_drop_reason")
    ]
    assert len(drops) >= 9 and unnamed == []
