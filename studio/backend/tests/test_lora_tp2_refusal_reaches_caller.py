# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A TP-2 adapter refusal leaves _apply_loras as LoraSelectionError (a 400 on loras); other load failures stay wrapped."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from core.inference import diffusion, diffusion_lora, diffusion_tp2
from core.inference.diffusion_lora import LoraSelectionError


def _backend(
    monkeypatch,
    *,
    file_refusal = None,
    check_exc = None,
    load_exc = None,
):
    desired = (("a", "/fake/a.safetensors", 1.0),)
    monkeypatch.setattr(diffusion_tp2, "carries_loras", lambda t: True)
    monkeypatch.setattr(
        diffusion_tp2, "adapter_file_refusal", lambda p, unreadable_ok = False: file_refusal
    )

    def check(t):
        if check_exc is not None:
            raise check_exc

    monkeypatch.setattr(diffusion_tp2, "check_loras", check)
    monkeypatch.setattr(diffusion, "_refuse_lora_without_loader", lambda *a, **k: None)
    monkeypatch.setattr(diffusion, "_lora_load_block_reason", lambda pipe: None)
    monkeypatch.setattr(diffusion_lora, "lora_unavailable_reason", lambda **k: None)
    monkeypatch.setattr(diffusion, "_adaln_before_loras", lambda *a, **k: None)
    monkeypatch.setattr(diffusion, "_set_lora_fuse_status", lambda *a, **k: None)
    monkeypatch.setattr(diffusion, "_lora_weights_only_change", lambda *a, **k: False)
    monkeypatch.setattr(diffusion, "_lora_file_sigs", lambda d: ())
    monkeypatch.setattr(diffusion, "restore_unfused_projections", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(
        diffusion, "invalidate_cfg_replica", lambda *a, **k: calls.append("replica")
    )
    monkeypatch.setattr(diffusion.cuda_graph, "reset_all", lambda *a, **k: calls.append("graphs"))

    def load(*a, **k):
        if load_exc is not None:
            raise load_exc

    monkeypatch.setattr(diffusion.lora_files, "load_adapter", load)
    monkeypatch.setattr(
        diffusion.lora_files, "unload_adapters", lambda pipe: calls.append("unload")
    )
    monkeypatch.setattr(diffusion.lora_files, "set_adapter_weights", lambda *a, **k: None)

    backend = diffusion.DiffusionBackend.__new__(diffusion.DiffusionBackend)
    backend._resolve_lora_set = lambda specs, **k: desired
    backend._unfuse_loras = lambda state, pipe: None
    pipe = SimpleNamespace(
        transformer = object(), _unsloth_loras = (("old", "/fake/old.safetensors", 1.0),)
    )
    state = SimpleNamespace(
        pipe = pipe,
        family = SimpleNamespace(name = "flux"),
        transformer_quant = None,
        kind = "image",
        speed_optims = (),
        base_repo = None,
        hf_token = None,
        cuda_graphs = (),
    )
    state.calls = calls
    return backend, state


def _apply(backend, state):
    backend._apply_loras(state, [("a", 1.0)], threading.Event())


def _cleaned_up(state):
    # the handler unloads, clears the set, resets graphs and the CFG replica before anything leaves it
    return state.pipe._unsloth_loras == () and {"unload", "graphs", "replica"} <= set(state.calls)


def test_file_refusal_reaches_the_caller_typed(monkeypatch):
    backend, state = _backend(monkeypatch, file_refusal = "it is a DoRA adapter")
    with pytest.raises(
        LoraSelectionError, match = "tensor parallelism cannot run adapter a: it is a DoRA"
    ):
        _apply(backend, state)
    assert _cleaned_up(state)


def test_layer_check_refusal_reaches_the_caller_typed(monkeypatch):
    exc = LoraSelectionError("tensor parallelism cannot run this adapter: x is a LoKR adapter")
    backend, state = _backend(monkeypatch, check_exc = exc)
    with pytest.raises(LoraSelectionError) as info:
        _apply(backend, state)
    assert info.value is exc
    assert _cleaned_up(state)


def test_an_internal_load_failure_stays_wrapped(monkeypatch):
    backend, state = _backend(monkeypatch, load_exc = RuntimeError("boom"))
    with pytest.raises(ValueError, match = "Failed to apply LoRA: boom") as info:
        _apply(backend, state)
    assert not isinstance(info.value, LoraSelectionError)
    assert _cleaned_up(state)
