# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Qwen-Image-2.1 edit at 16 GiB that the activation guard finds short parks the idle VAE through the denoise
instead of hooking the resident transformer.

Repro: on a 16 GiB card the guard refused the edit by about 480 MiB, so the transformer took offload hooks and streamed
that much. The hooks made the next text-to-image recompile diffusers' hook wrapper, and on a cold home the guard also
freed that render's CUDA graph memory, whose re-record then ran out of memory: 2.1-2.4x slower text-to-image after
the first edit. The 645 MiB VAE does nothing between the reference encode and the decode."""

from __future__ import annotations

import ast
import pathlib
import types

import pytest
import torch

import core.inference.diffusion as diffusion
import core.inference.diffusion_memory as dm
import core.inference.diffusion_vae_park as vp

FAMILY = "qwen-image-2.1 Qwen/Qwen-Image-2.1-Turbo"
COND = int(1024 * 1024 * 0.32)
TOTAL = 16376


class _Vae(torch.nn.Module):
    """Encode and decode that fail if their weights are not on the device they compute on."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding = 1)
        self.conv.weight.data = self.conv.weight.data.contiguous(memory_format = torch.channels_last)
        self.register_buffer("shift", torch.arange(4.0))
        self.home = torch.device("cpu")
        self.events: list = []

    def _check(self, what):
        dev = self.conv.weight.device
        self.events.append((what, dev.type, self.conv.weight.data_ptr()))

    def encode(self, x):
        self._check("encode")
        return self.conv(x)

    def decode(self, z):
        self._check("decode")
        return z * self.conv.weight.sum() + self.shift.sum()


class _Pipe:
    def __init__(self, vae):
        self.vae = vae
        self.calls = 0

    def prepare_latents(self, x):
        self.calls += 1
        return self.vae.encode(x)


def _guard_kwargs(free_mib):
    return dict(
        device_memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", free_mib, TOTAL),
        width = 1024,
        height = 1024,
        batch_size = 1,
        family = FAMILY,
        condition_pixels = COND,
        vae_tile_side = 512,
        vae_sliced = True,
        calibrated_placement = True,
    )


def _admits(free_mib):
    return dm.image_activation_verdict(**_guard_kwargs(free_mib)).action != dm.ACTIVATION_REFUSE


def _threshold():
    lo, hi = 0, TOTAL
    assert _admits(hi) and not _admits(lo)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if _admits(mid) else (mid, hi)
    return hi


def _parked(vae):
    hosts = vae.__dict__.get(vp._STATE_ATTR, {}).get("host", {})
    return any(vae.conv.weight.data_ptr() == host.data_ptr() for host, _ in hosts.values())


def test_prepare_latents_parks_and_decode_returns_first():
    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    ref = vae.decode(vae.encode(x))
    vae.events.clear()
    restore = vp.arm(pipe, vae, "cpu")
    assert restore is not None
    z = pipe.prepare_latents(x)
    assert _parked(vae)
    out = vae.decode(z)
    assert not _parked(vae)
    assert torch.equal(out, ref)
    # the storage layout survives the round trip (channels_last conv weight)
    assert vae.conv.weight.stride() == (27, 1, 9, 3)
    restore()
    for owner, attr in ((pipe, "prepare_latents"), (vae, "encode"), (vae, "decode")):
        assert attr not in owner.__dict__


def test_a_later_chunk_encodes_on_the_card_and_restore_returns_the_vae():
    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    restore = vp.arm(pipe, vae, "cpu")
    pipe.prepare_latents(x)
    assert _parked(vae)
    # a second chunk's prepare_latents brings the VAE back before its encode, then parks again
    pipe.prepare_latents(x)
    assert [e[0] for e in vae.events] == ["encode", "encode"]
    assert _parked(vae)
    # a cancelled render never decodes: the restore still brings the VAE back
    restore()
    assert not _parked(vae)
    assert "decode" not in vae.__dict__ and "prepare_latents" not in pipe.__dict__


def test_a_failed_return_stays_pending_and_the_next_request_finishes_it(monkeypatch):
    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    ref = vae.decode(vae.encode(x))
    restore = vp.arm(pipe, vae, "cpu")
    pipe.prepare_latents(x)
    assert _parked(vae)
    real = torch.empty_strided
    fail = {"left": 1}

    def oom_once(*a, **k):
        if fail["left"]:
            fail["left"] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a, **k)

    monkeypatch.setattr(torch, "empty_strided", oom_once)
    # a cancelled render's cleanup hits an OOM while returning the VAE
    with pytest.raises(torch.OutOfMemoryError):
        restore()
    assert _parked(vae), "the tensor that failed is still pending, not dropped"
    # generate calls finish_pending first on every request
    vp.finish_pending(vae)
    assert not _parked(vae)
    assert torch.equal(vae.decode(vae.encode(x)), ref)
    vp.finish_pending(vae)


def test_park_leaves_the_reference_latent_cache_key_alone():
    """The reference cache keys on encode overrides and scalar ``_unsloth_*`` attributes: a key that moved per edit
    made every edit re-encode its reference (0.17 vs 0.02 s on L4)."""
    from core.inference import diffusion_reference_cache as rc

    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    before = rc._vae_key(vae, x, 4)
    for _ in range(2):
        restore = vp.arm(pipe, vae, "cpu")
        assert rc._vae_key(vae, x, 4) == before
        pipe.prepare_latents(x)
        vae.decode(x)
        assert rc._vae_key(vae, x, 4) == before
        restore()
    assert rc._vae_key(vae, x, 4) == before


def test_host_copy_is_made_once_and_refreshed_after_a_weight_change():
    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    before = vp.STATS["host_copies"]
    for _ in range(3):
        restore = vp.arm(pipe, vae, "cpu")
        pipe.prepare_latents(x)
        vae.decode(x)
        restore()
    assert vp.STATS["host_copies"] - before == 3  # weight, bias, buffer: copied once
    with torch.no_grad():
        vae.conv.weight.add_(1.0)
    want = vae.decode(x)
    restore = vp.arm(pipe, vae, "cpu")
    pipe.prepare_latents(x)
    assert torch.equal(vae.decode(x), want)
    restore()


def test_credit_admits_an_edit_the_guard_refuses_by_less_than_the_vae():
    need = _threshold()
    kwargs = _guard_kwargs(need - 480)
    assert dm.image_activation_verdict(**kwargs).action == dm.ACTIVATION_REFUSE
    assert vp.credit_fits(kwargs, 645)
    assert not vp.credit_fits(kwargs, 300)
    assert not vp.credit_fits(_guard_kwargs(need - 900), 645)
    # the credited reading is capped at the card's total
    assert vp.credited_memory(kwargs["device_memory"], 10**6).free_mib == TOTAL


def test_channels_last_weights_are_parkable_and_shared_storage_is_not():
    """The Qwen-Image-2.1 VAE's conv weights are not contiguous; a dense tensor in any memory format parks."""
    vae = _Vae()
    assert not vae.conv.weight.is_contiguous()
    want = sum(t.numel() * t.element_size() for t in [*vae.parameters(), *vae.buffers()])
    assert vp._parkable_bytes(vae, "cpu") == want
    assert vp._parkable_bytes(vae, "meta") == 0
    vae.register_buffer("alias", vae.shift.view(2, 2))  # a second tensor over the buffer's storage
    assert vp._parkable_bytes(vae, "cpu") == 0


def test_parkable_mib_refuses_cpu_and_the_kill_switch(monkeypatch):
    vae = _Vae()
    assert vp.parkable_mib(vae, "cpu") == 0
    assert vp.parkable_mib(None, "cuda") == 0
    monkeypatch.setenv(vp.PARK_ENV, "0")
    assert vp.parkable_mib(vae, "cuda") == 0


def _state(groups):
    transformer = types.SimpleNamespace(groups = groups)
    return types.SimpleNamespace(transformer = transformer)


@pytest.mark.parametrize("hooked", [False, True])
def test_credit_only_spares_a_hookless_resident_transformer(monkeypatch, hooked):
    monkeypatch.setattr(diffusion, "_offload_groups", lambda m: list(getattr(m, "groups", [])))
    monkeypatch.setattr(diffusion, "_vae_on_other_card", lambda pipe, target: None)
    monkeypatch.setattr(vp, "parkable_mib", lambda vae, device: 645)
    monkeypatch.setattr(vp, "credit_fits", lambda kwargs, mib: True)
    pipe = types.SimpleNamespace(vae = object())
    target = types.SimpleNamespace(torch_device = "cuda:0")
    got = diffusion._edit_vae_park_credit(pipe, _state(["g"] if hooked else []), target, {}, 0)
    assert got == (0 if hooked else 645)


def test_credit_is_zero_when_the_vae_does_not_cover_the_live_shortfall(monkeypatch):
    monkeypatch.setattr(diffusion, "_offload_groups", lambda m: [])
    monkeypatch.setattr(diffusion, "_vae_on_other_card", lambda pipe, target: None)
    monkeypatch.setattr(vp, "parkable_mib", lambda vae, device: 645)
    monkeypatch.setattr(vp, "credit_fits", lambda kwargs, mib: True)
    pipe = types.SimpleNamespace(vae = object())
    target = types.SimpleNamespace(torch_device = "cuda:0")
    assert diffusion._edit_vae_park_credit(pipe, _state([]), target, {}, 600) == 645
    assert diffusion._edit_vae_park_credit(pipe, _state([]), target, {}, 700) == 0


def test_credit_is_zero_when_the_guard_still_refuses(monkeypatch):
    monkeypatch.setattr(diffusion, "_offload_groups", lambda m: [])
    monkeypatch.setattr(diffusion, "_vae_on_other_card", lambda pipe, target: None)
    monkeypatch.setattr(vp, "parkable_mib", lambda vae, device: 645)
    monkeypatch.setattr(vp, "credit_fits", lambda kwargs, mib: False)
    pipe = types.SimpleNamespace(vae = object())
    target = types.SimpleNamespace(torch_device = "cuda:0")
    assert diffusion._edit_vae_park_credit(pipe, _state([]), target, {}, 0) == 0


def test_generate_guard_parks_before_hooking_and_restores_in_finally():
    """The reference branch tries the park before the hook, the guard reading carries the credit, and the
    finally brings the VAE back."""
    src = pathlib.Path(diffusion.__file__).read_text(encoding = "utf-8")
    tree = ast.parse(src)
    gen = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == "generate"
        and "guard_vae_park_mib" in ast.unparse(n)
    )
    body = ast.unparse(gen)
    assert body.index("_edit_vae_park_credit(") < body.index("hook_resident_denoiser(")
    assert (
        "vae_park.credited_memory(reclaimable_snapshot_device_memory(guard_target), guard_vae_park_mib)"
        in body
    )
    finals = [n for n in ast.walk(gen) if isinstance(n, ast.Try) and n.finalbody]
    assert any("restore_vae_park()" in ast.unparse(f.finalbody) for f in finals)
    # every request (text-to-image included) finishes a failed return before anything prices or runs
    pending = body.index("vae_park.finish_pending(")
    assert pending < body.index("_edit_vae_park_credit(") and pending < body.index(
        "_compile_shape_dims("
    )


def test_a_refused_pinned_allocation_parks_in_pageable_memory(monkeypatch):
    # recheck #20221: the guard credits the VAE before the first pinned allocation; a refused pin must not abort
    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    ref = vae.decode(vae.encode(x))
    real = torch.empty_strided
    pinned = {"tries": 0}

    def no_pin(*a, **k):
        if k.get("pin_memory"):
            pinned["tries"] += 1
            raise RuntimeError("CUDA error: out of memory (cudaHostAlloc)")
        return real(*a, **k)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty_strided", no_pin)
    restore = vp.arm(pipe, vae, "cpu")
    z = pipe.prepare_latents(x)
    assert pinned["tries"] > 0, "the pinned path was tried first"
    assert _parked(vae), "the VAE still parks, in pageable memory"
    assert torch.equal(vae.decode(z), ref)
    restore()
    assert not _parked(vae)


def test_a_failed_host_copy_leaves_the_vae_on_the_card_and_the_edit_runs(monkeypatch):
    vae = _Vae()
    pipe = _Pipe(vae)
    x = torch.randn(1, 3, 8, 8)
    ref = vae.decode(vae.encode(x))
    real = torch.empty_strided

    def no_host(*a, **k):
        if k.get("device") == "cpu":
            raise RuntimeError("host out of memory")
        return real(*a, **k)

    monkeypatch.setattr(torch, "empty_strided", no_host)
    # no host room is found at arm, before the guard keeps the credit: nothing is armed, the edit is priced unparked
    assert vp.arm(pipe, vae, "cpu") is None
    z = pipe.prepare_latents(x)
    assert not _parked(vae)
    assert torch.equal(vae.decode(z), ref)
    # no credit for this VAE again on this load
    assert vae.__dict__[vp._STATE_ATTR].get("off") is True
