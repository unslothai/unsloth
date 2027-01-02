# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A served llama-server that dies of a GPU OOM gets more --fit-target (#16177)."""

from __future__ import annotations

import subprocess
import sys
import threading
from dataclasses import replace
from unittest.mock import patch

import pytest

import core.inference.llama_cpp as llama_cpp
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

from . import _sidecar_fit_helpers as h

READY = "3.49.882.278 I srv  server_run_i: model loaded"
CUDA_OOM = [
    "118.04.263.283 E CUDA error: out of memory",
    "118.04.263.313 E D:\\a\\llama.cpp\\llama.cpp\\src\\ggml\\src\\ggml-cuda\\ggml-cuda.cu:113: CUDA error",
    "  current device: 0, in function ggml_cuda_graph_launch_chunk",
]
OTHER_CRASH = ["5.00.000.000 E GGML_ASSERT(n_tokens > 0) failed"]


@pytest.fixture(autouse = True)
def _studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio_home"))


def _dead_child(lines):
    code = "".join(f"print({line!r}, flush = True)\n" for line in lines)
    proc = subprocess.Popen(
        [sys.executable, "-c", code or "pass"], stdout = subprocess.PIPE, text = True
    )
    proc.wait(timeout = 30)
    return proc


def _crashed_backend(lines, intent):
    backend = LlamaCppBackend()
    backend._process = _dead_child(lines)
    backend._stdout_thread = threading.Thread(target = backend._drain_stdout, daemon = True)
    backend._stdout_thread.start()
    backend._healthy = True
    backend._model_identifier = "unsloth/Qwen3.8-Flash-Next-GGUF"
    backend._last_load_intent = intent
    backend._server_socket_is_open = lambda: False
    loads = []

    def fake_load_model(new_intent):
        loads.append(new_intent)
        backend._process = _dead_child([READY])
        backend._stdout_thread = None
        return True

    backend.load_model = fake_load_model
    return backend, loads


INTENT = GgufLoadIntent(gguf_path = "/m.gguf", model_identifier = "m", n_ctx = 191360)


def test_served_cuda_oom_records_a_strike_for_the_respawn():
    backend, loads = _crashed_backend([READY, *CUDA_OOM], INTENT)
    assert backend._respawn_if_dead()
    assert loads == [INTENT]
    assert backend._gpu_oom_strikes == (backend._metal_oom_key(INTENT), 1)


@pytest.mark.parametrize(
    "lines",
    [[READY, *OTHER_CRASH], CUDA_OOM, [READY, "5.00.000.000 I prompt: CUDA error: out of memory"]],
    ids = ["other-crash", "startup-oom", "info-line-echo"],
)
def test_no_strike_without_a_served_gpu_oom(lines):
    backend, loads = _crashed_backend(lines, INTENT)
    assert backend._respawn_if_dead()
    assert len(loads) == 1
    assert backend._gpu_oom_strikes is None


def test_strikes_grow_per_crash_of_the_same_load_and_cap():
    backend = LlamaCppBackend()
    backend._model_identifier = "m"
    for _ in range(5):
        backend._note_gpu_oom_strike(INTENT)
    assert backend._gpu_oom_strikes[1] == llama_cpp._GPU_OOM_HEADROOM_MAX_STRIKES
    other = GgufLoadIntent(gguf_path = "/m.gguf", model_identifier = "m", n_ctx = 65536)
    backend._note_gpu_oom_strike(other)
    assert backend._gpu_oom_strikes == (backend._metal_oom_key(other), 1)
    # A speculative-mode change keeps the strike: it is the same placement.
    off = GgufLoadIntent(
        gguf_path = "/m.gguf", model_identifier = "m", n_ctx = 65536, speculative_type = "off"
    )
    assert backend._gpu_oom_headroom_mib(off) == llama_cpp._GPU_OOM_HEADROOM_STEP_MIB
    assert backend._gpu_oom_headroom_mib(INTENT) == 0.0


def _spawn_cmd(backend, intent):
    captured = {}

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return h.placement._REAL_POPEN(cmd, **kwargs)
        captured["cmd"] = list(cmd)
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "poll": lambda self: None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(intent)
    return captured["cmd"]


@pytest.mark.parametrize(
    "vram_fraction, before, after",
    [(0.97, None, "2048"), (0.98, "563", "1587")],
    ids = ["default-budget", "reporter-98pct"],
)
def test_respawn_after_gpu_oom_keeps_more_free_vram(
    tmp_path, monkeypatch, vram_fraction, before, after
):
    monkeypatch.setattr(llama_cpp, "_active_vram_fraction", lambda: vram_fraction)
    backend, gguf = h.cuda_backend(tmp_path, memory = ((0, 46_000, 46_000),))
    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192)
    assert h.last(_spawn_cmd(backend, intent), "--fit-target") == before

    backend, gguf = h.cuda_backend(tmp_path, memory = ((0, 46_000, 46_000),))
    backend._model_identifier = "test"
    backend._note_gpu_oom_strike(intent)
    with llama_cpp._automatic_recovery_load():
        assert h.last(_spawn_cmd(backend, intent), "--fit-target") == after
    # The recovery load keeps the strike; an unload starts over.
    assert backend._gpu_oom_strikes is not None
    backend.unload_model()
    assert backend._gpu_oom_strikes is None


def test_mixed_cards_keep_their_own_margins_plus_the_headroom(tmp_path, monkeypatch):
    B = LlamaCppBackend
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for k in ("CUDA_VISIBLE_DEVICES", "LLAMA_ARG_DEVICE", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_RPC"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(llama_cpp, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(B, "_smi_uuid_mask_order", staticmethod(lambda: None))
    monkeypatch.setattr(B, "_visibility_mask_is_unmappable", staticmethod(lambda: False))
    monkeypatch.setattr(B, "_SMI_MIG_INDICES", frozenset())
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: False))
    monkeypatch.setattr(llama_cpp, "_active_vram_fraction", lambda: 0.8)
    # Discrete cards, answered without a CUDA device query.
    monkeypatch.setattr(B, "_cuda_device_info", staticmethod(lambda: []))
    # Run alone, hardware detection would name the cards through torch.cuda too.
    from utils.hardware import nvidia

    monkeypatch.setattr(nvidia, "cuda_device_info_or_torch", lambda *_a, **_k: [], raising = False)
    memory = ((0, 80_000, 80_000), (1, 8_000, 8_000))
    backend, gguf = h.cards(tmp_path, memory = memory)
    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 8192)
    before = h.margins(_spawn_cmd(backend, intent))

    backend, gguf = h.cards(tmp_path, memory = memory)
    backend._model_identifier = "test"
    backend._note_gpu_oom_strike(intent)
    with llama_cpp._automatic_recovery_load():
        after = h.margins(_spawn_cmd(backend, intent))
    assert len(before) == 2
    assert after == [m + 1024 for m in before]


def _planned_ctx_backend(tmp_path):
    backend, gguf = h.cuda_backend(tmp_path, memory = ((0, 23_857, 24_122),))
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 32 * 1024
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, **kw: 0
    backend._context_length = 1048576
    return backend, gguf


def _ctx(cmd):
    return int(h.last(cmd, "-c"))


def test_respawn_of_a_studio_planned_context_shrinks_it_by_the_headroom(tmp_path):
    # #18757: --fit off respawn must shrink Studio's own context plan.
    backend, gguf = _planned_ctx_backend(tmp_path)
    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 0)
    first = _spawn_cmd(backend, intent)
    assert h.last(first, "--fit") == "off"

    backend, gguf = _planned_ctx_backend(tmp_path)
    backend._model_identifier = "test"
    backend._note_gpu_oom_strike(intent)
    with llama_cpp._automatic_recovery_load():
        respawn = _spawn_cmd(backend, intent)
    assert h.last(respawn, "--fit") == "off"
    freed_mib = (_ctx(first) - _ctx(respawn)) * 32 / 1024
    assert freed_mib >= llama_cpp._GPU_OOM_HEADROOM_STEP_MIB * 0.9


def _two_card_backend(tmp_path, monkeypatch, weights_mib):
    # A model that just fits one 24 GiB card at a small Auto context.
    B = LlamaCppBackend
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for k in ("CUDA_VISIBLE_DEVICES", "LLAMA_ARG_DEVICE", "LLAMA_ARG_SPLIT_MODE", "LLAMA_ARG_RPC"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(llama_cpp, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", True)
    monkeypatch.setattr(B, "_smi_uuid_mask_order", staticmethod(lambda: None))
    monkeypatch.setattr(B, "_visibility_mask_is_unmappable", staticmethod(lambda: False))
    monkeypatch.setattr(B, "_SMI_MIG_INDICES", frozenset())
    monkeypatch.setattr(B, "_host_torch_is_rocm", staticmethod(lambda: False))
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    memory = [(0, 23_857, 24_122), (1, 23_857, 24_122)]
    backend, gguf = h.placement._backend(tmp_path, vulkan = False, memory = memory)
    backend._arch_gate_survivors = lambda binary = None: []
    backend.probe_server_capabilities = lambda _binary = None: {
        **h.CAPS,
        "supports_ngram_mod": True,
    }
    backend._apple_metal_memory_budget_bytes = lambda: 0
    backend._get_gguf_size_bytes = lambda path: (
        h.GIB if "dspark" in str(path) else weights_mib * h.MIB
    )
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n_ctx, *a, **kw: n_ctx * 32 * 1024
    backend._estimate_mtp_overhead_bytes = lambda n_ctx, **kw: 0
    backend._context_length = 1048576
    return backend, gguf


def _spawn(backend, intent):
    captured = {}

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return h.placement._REAL_POPEN(cmd, **kwargs)
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env") or {}
        return type(
            "Process",
            (),
            {
                "pid": 2**31 - 1,
                "stdout": (),
                "poll": lambda self: None,
                "terminate": lambda self: None,
                "wait": lambda self, timeout = None: 0,
                "kill": lambda self: None,
            },
        )()

    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(intent)
    return captured["cmd"], captured["env"].get("CUDA_VISIBLE_DEVICES")


def test_oom_respawn_never_grows_the_auto_context_onto_more_cards(tmp_path, monkeypatch):
    # Headroom pushes the plan onto both cards; it must not grow the context there.
    backend, gguf = _two_card_backend(tmp_path, monkeypatch, weights_mib = 17_000)
    intent = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 0)
    first, first_mask = _spawn(backend, intent)
    assert first_mask == "0"
    backend._process.poll = lambda: 1
    backend._healthy = False
    backend._note_gpu_oom_strike(intent)
    with llama_cpp._automatic_recovery_load():
        respawn, mask = _spawn(backend, intent)
    assert mask == "0,1"
    assert _ctx(respawn) <= _ctx(first)

    backend, gguf = _two_card_backend(tmp_path, monkeypatch, weights_mib = 17_000)
    fixed = GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", n_ctx = 65536)
    first, _ = _spawn(backend, fixed)
    backend._process.poll = lambda: 1
    backend._healthy = False
    backend._note_gpu_oom_strike(fixed)
    with llama_cpp._automatic_recovery_load():
        respawn, _ = _spawn(backend, fixed)
    assert _ctx(respawn) == _ctx(first) == 65536


def _strike_and_respawn(backend, intent):
    first, first_mask = _spawn(backend, intent)
    backend._process.poll = lambda: 1
    backend._healthy = False
    backend._note_gpu_oom_strike(intent)
    with llama_cpp._automatic_recovery_load():
        respawn, mask = _spawn(backend, intent)
    return first, first_mask, respawn, mask


def test_auto_spreads_onto_both_cards_to_keep_a_dspark_sidecar(tmp_path, monkeypatch):
    backend, gguf = _two_card_backend(tmp_path, monkeypatch, weights_mib = 17_000)
    intent = GgufLoadIntent(
        gguf_path = str(gguf),
        model_identifier = "test",
        n_ctx = 0,
        dspark_draft_path = h.sidecar(tmp_path),
    )
    first, first_mask = _spawn(backend, intent)
    assert first_mask == "0,1"
    assert h.last(first, "--spec-type") == "draft-dspark"
    assert _ctx(first) >= llama_cpp._FAST_MTP_MIN_CTX


@pytest.mark.parametrize("speculative_type", [None, "dspark"], ids = ["auto", "forced-dspark"])
def test_oom_respawn_adds_no_drafter_the_crashed_load_lacked(
    tmp_path, monkeypatch, speculative_type
):
    # A floor above what two cards keep makes Auto drop the sidecar.
    monkeypatch.setattr(llama_cpp, "_FAST_MTP_MIN_CTX", 1 << 21)
    monkeypatch.setattr(llama_cpp, "_DRAFTER_TRIM_CTX_FLOOR", 1 << 21)
    backend, gguf = _two_card_backend(tmp_path, monkeypatch, weights_mib = 17_000)
    intent = GgufLoadIntent(
        gguf_path = str(gguf),
        model_identifier = "test",
        n_ctx = 0,
        dspark_draft_path = h.sidecar(tmp_path),
        speculative_type = speculative_type,
    )
    first, first_mask, respawn, mask = _strike_and_respawn(backend, intent)
    if speculative_type is None:
        assert first_mask == "0"
        assert h.last(first, "--spec-type") == "ngram-mod"
        assert mask == "0,1"
        assert "--model-draft" not in respawn
        assert h.last(respawn, "--spec-type") == "ngram-mod"
    else:
        assert h.last(first, "--spec-type") == "draft-dspark"
        assert h.last(respawn, "--spec-type") == "draft-dspark"
        assert "--model-draft" in respawn


_DRAFT_KINDS = ["mtp", "dflash", "dspark"]


def _die_of_gpu_oom(backend):
    backend._process.poll = lambda: -6
    backend._process.returncode = -6
    backend._gpu_oom_process = backend._process


def _after_four_memory_crashes(tmp_path, monkeypatch, kind, auto):
    """A real load_model of a model with a drafter, which then ran out of GPU memory four times."""
    for name in ("UNSLOTH_GPU_OOM_FALLBACK", "UNSLOTH_GPU_OOM_MAX_RESPAWNS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(llama_cpp, "_auto_dflash_mode", lambda: "on")
    backend, gguf = h.cuda_backend(tmp_path, memory = ((0, 46_000, 46_000),), draft_key = kind)
    backend.probe_server_capabilities = lambda _binary = None: {
        **h.CAPS,
        "supports_mtp": True,
        "mtp_token": "draft-mtp",
    }
    backend._server_socket_is_open = lambda: False
    intent = GgufLoadIntent(
        gguf_path = str(gguf),
        model_identifier = "test",
        n_ctx = 8192,
        speculative_type = "auto" if auto else kind,
        **{f"{kind}_draft_path": h.sidecar(tmp_path, kind)},
    )
    spawned = []

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return h.placement._REAL_POPEN(cmd, **kwargs)
        spawned.append(list(cmd))
        members = {
            "pid": 2**31 - 1,
            "stdout": (),
            "returncode": None,
            "poll": lambda self: None,
            "terminate": lambda self: None,
            "wait": lambda self, timeout = None: 0,
            "kill": lambda self: None,
        }
        return type("Process", (), members)()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert backend.load_model(intent)
    for _ in range(4):
        assert h.last(spawned[-1], "--spec-type") == f"draft-{kind}"
        _die_of_gpu_oom(backend)
        assert backend._respawn_if_dead()
    assert "--model-draft" not in spawned[-1] and len(spawned) == 5
    return backend, intent, spawned


@pytest.mark.parametrize("auto", [True, False], ids = ["auto", "picked"])
@pytest.mark.parametrize("kind", _DRAFT_KINDS)
def test_the_same_apply_keeps_the_model_that_lost_its_drafter_to_memory_crashes(
    tmp_path, monkeypatch, kind, auto
):
    backend, intent, spawned = _after_four_memory_crashes(tmp_path, monkeypatch, kind, auto)
    child = backend._process
    assert backend.load_model(intent)
    assert backend._process is child and len(spawned) == 5
    assert backend._gpu_oom_respawns == 4
    # The page names the drafter that is missing and why.
    assert backend.requested_spec_mode == intent.speculative_type
    assert backend.spec_fallback_reason == "runtime_error"
    assert backend.spec_drafter_kind == kind


@pytest.mark.parametrize("kind", _DRAFT_KINDS)
@pytest.mark.parametrize(
    "changed",
    [
        {"n_ctx": 4096},
        {"spec_draft_n_max": 2},
        {"cache_type_kv": "q8_0"},
        {"speculative_type": "off"},
    ],
    ids = ["context", "draft-depth", "kv-type", "drafter-off"],
)
def test_a_changed_setting_still_reloads_after_memory_crashes(tmp_path, monkeypatch, kind, changed):
    backend, intent, spawned = _after_four_memory_crashes(tmp_path, monkeypatch, kind, False)
    assert backend.load_model(replace(intent, **changed))
    assert len(spawned) == 6
    assert ("--model-draft" in spawned[-1]) is ("speculative_type" not in changed)
    assert backend._gpu_oom_respawns is None


@pytest.mark.parametrize("kind", _DRAFT_KINDS)
def test_another_drafter_file_still_reloads_after_memory_crashes(tmp_path, monkeypatch, kind):
    backend, intent, spawned = _after_four_memory_crashes(tmp_path, monkeypatch, kind, False)
    other = tmp_path / f"{kind}-other-Q8_0.gguf"
    other.write_bytes(b"draft")
    assert backend.load_model(replace(intent, **{f"{kind}_draft_path": str(other)}))
    assert len(spawned) == 6 and h.last(spawned[-1], "--model-draft") == str(other)
