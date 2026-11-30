# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import threading
import types

import pytest
import torch

import core.inference.cached_weight_sha as cws
import core.inference.diffusion_fast_load as fast_load
import core.inference.diffusion_mps_glue as glue
import core.inference.diffusion_qwenimage21_qkrope as qkrope


def _no_thread_start(monkeypatch):
    def boom(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", boom)


def test_mps_glue_recasts_an_inference_tensor_weight_changed_in_place():
    with torch.inference_mode():
        weight = torch.ones(8, dtype = torch.bfloat16)
    norm = types.SimpleNamespace(weight = weight, bias = None)
    x = torch.zeros(1, 2, 8)
    assert glue._rmsnorm_weight(norm, x)[1][0].item() == 1.0
    with torch.inference_mode():
        weight.fill_(2.0)
    assert glue._rmsnorm_weight(norm, x)[1][0].item() == 2.0


def test_mps_glue_oom_does_not_disable_later_launches(monkeypatch):
    monkeypatch.setattr(glue, "_FAILED", [False])
    glue._launch_failed("ln_mod", torch.OutOfMemoryError("MPS backend out of memory"))
    assert glue._FAILED[0] is False
    glue._launch_failed("ln_mod", RuntimeError("bad kernel"))
    assert glue._FAILED[0] is True


def test_qkrope_declines_a_rotary_table_that_needs_grad():
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        q = torch.empty(1, 16, 2, 128, dtype = torch.bfloat16, device = "cuda")
        w = torch.empty(128, dtype = torch.bfloat16, device = "cuda")
        freqs = torch.empty(16, 64, dtype = torch.complex64, device = "cuda")
        assert qkrope.eligible(q, q, q, w, w, freqs)
        assert not qkrope.eligible(q, q, q, w, w, freqs.clone().requires_grad_(True))


def test_qkrope_uninstall_cancels_a_pending_first_forward_install(monkeypatch):
    from core.inference.diffusion_int8_fused import run_on_first_call

    calls = []
    module = torch.nn.Linear(2, 2)
    run_on_first_call(module, "q21_qkrope", lambda m: calls.append(m))
    monkeypatch.setattr(qkrope, "_PENDING", [__import__("weakref").ref(module)])
    qkrope.uninstall()
    module(torch.zeros(1, 2))
    assert calls == []


def test_te_prefetch_thread_start_failure_skips_the_read(monkeypatch, tmp_path):
    path = tmp_path / "te.safetensors"
    path.write_bytes(b"\0" * 4096)
    after = fast_load.LoadPrefetch([], 0, [], threading.Event())
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PREFETCH", raising = False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PREFETCH_TE", raising = False)
    monkeypatch.setattr(fast_load, "_uncached_bytes", lambda p: 4096)
    monkeypatch.setattr(fast_load, "_on_rotational_disk", lambda p: False)
    monkeypatch.setattr(fast_load, "_available_host_mib", lambda: 1 << 20)
    _no_thread_start(monkeypatch)
    assert fast_load.start_te_prefetch([str(path)], after = after, min_bytes = 0) is None


@pytest.fixture
def sha_store(monkeypatch, tmp_path):
    monkeypatch.setattr(cws, "_store_path", lambda: tmp_path / "weight_sha256.json")
    monkeypatch.setattr(cws, "_local", {})
    monkeypatch.setattr(cws, "_persisted", None)
    monkeypatch.setattr(cws, "_CHUNK", 4096)
    monkeypatch.delenv("UNSLOTH_WEIGHT_SHA256_READ_AHEAD", raising = False)
    return tmp_path


def test_sha256_falls_back_to_serial_when_the_reader_cannot_start(monkeypatch, sha_store):
    monkeypatch.setattr(cws, "_READ_AHEAD_MIN_BYTES", 0)
    data = bytes(range(256)) * 100
    path = sha_store / "w.pt"
    path.write_bytes(data)
    _no_thread_start(monkeypatch)
    assert cws.file_sha256(str(path)) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("min_bytes, readers", [(1 << 20, 0), (0, 1)])
def test_sha256_reader_thread_only_for_large_files(monkeypatch, sha_store, min_bytes, readers):
    monkeypatch.setattr(cws, "_READ_AHEAD_MIN_BYTES", min_bytes)
    started = []
    real_start = threading.Thread.start

    def start(self):
        started.append(self.name)
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    data = b"x" * 10000
    path = sha_store / "small.pt"
    path.write_bytes(data)
    assert cws.file_sha256(str(path)) == hashlib.sha256(data).hexdigest()
    assert started.count("weight-sha256-read") == readers


def test_qkrope_uninstall_during_install_cancels_the_hook(monkeypatch):
    import core.inference.diffusion_int8_fused as fused

    calls = []
    module = type("QwenImage21Transformer2DModel", (torch.nn.Linear,), {})(2, 2)
    monkeypatch.setattr(qkrope, "_PENDING", [])
    monkeypatch.setattr(qkrope, "enabled", lambda: True)
    monkeypatch.setattr(qkrope, "_triton_available", lambda: True)
    monkeypatch.setattr(qkrope, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fused, "resident_cuda_cards", lambda t: 0)
    real = fused.run_on_first_call
    racer = []

    def register_then_race(mod, key, fn):
        real(mod, key, lambda m: calls.append(m))
        t = threading.Thread(target = qkrope.uninstall)
        t.start()
        t.join(
            0.2
        )  # blocks on the install lock with the fix; without it, uninstall runs in the gap
        racer.append(t)

    monkeypatch.setattr(fused, "run_on_first_call", register_then_race)
    qkrope.install(module)
    racer[0].join(5)
    module(torch.zeros(1, 2))
    assert calls == []


def test_qkrope_prepare_skips_a_hooked_norm(monkeypatch):
    def reached(*a, **k):
        raise AssertionError("eligible reached")

    monkeypatch.setattr(qkrope, "_ARMED", [(torch.bfloat16,)])
    monkeypatch.setattr(qkrope, "eligible", reached)
    attn = torch.nn.Module()
    attn.norm_q = torch.nn.RMSNorm(128, eps = 1e-6)
    attn.norm_k = torch.nn.RMSNorm(128, eps = 1e-6)
    attn.__dict__[qkrope._MARK] = True
    q = torch.zeros(1, 4, 2, 128, dtype = torch.bfloat16)
    freqs = torch.ones(4, 64, dtype = torch.complex64)
    attn.norm_k.register_forward_hook(lambda m, a, out: out)
    assert qkrope.prepare(attn, q, q, q, freqs, None, None, None) is None
    attn.norm_k._forward_hooks.clear()
    with pytest.raises(AssertionError, match = "eligible reached"):
        qkrope.prepare(attn, q, q, q, freqs, None, None, None)
