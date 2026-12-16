# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A host-resident (offloaded / streamed) H3 video VAE decoder is quantized on the CUDA card at load, not on the
host; the codes come back to the host. CPU-only: the "card" is faked by a Tensor.to that records moves to cuda and
keeps the tensor on the host, so the card's codes here are the host's codes."""

from __future__ import annotations

import pytest
import torch

from core.inference import video_minimax_h3_vae as H

GiB = 1 << 30


def _decoder():
    torch.manual_seed(0)
    holder = torch.nn.Module()
    blocks = []
    for _ in range(2):
        block = torch.nn.ModuleDict(
            {
                "up": torch.nn.Linear(512, 128),
                "down": torch.nn.Linear(128, 64),
                "odd": torch.nn.Linear(60, 8),
            }
        )
        blocks.append(block.half())
    holder.transformer_blocks = torch.nn.ModuleList(blocks)
    vae = torch.nn.Module()
    vae.decoder = holder
    return vae


def _codes(vae):
    return {
        name: (m._unsloth_wq.clone(), m._unsloth_ws.clone(), m._unsloth_wq.device.type)
        for name, m in vae.decoder.named_modules()
        if hasattr(m, "_unsloth_wq")
    }


@pytest.fixture
def card(monkeypatch):
    """A fake CUDA card with ``state["free"]`` bytes free; ``moves`` records every tensor sent to it."""
    from core.inference import diffusion_memory

    state = {"free": 20 * GiB, "moves": [], "emptied": 0, "oom": False}
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        dev = args[0] if args else kwargs.get("device")
        if isinstance(dev, (str, torch.device)) and torch.device(dev).type == "cuda":
            if state["oom"] and self.dim() == 2 and self.dtype == torch.float16:
                raise torch.OutOfMemoryError("CUDA out of memory (fake)")
            state["moves"].append((tuple(self.shape), self.dtype))
            return real_to(self, "cpu")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index = None: (state["free"], 24 * GiB))
    monkeypatch.setattr(
        torch.cuda, "empty_cache", lambda: state.__setitem__("emptied", state["emptied"] + 1)
    )
    monkeypatch.setattr(diffusion_memory, "user_budget_reserve_bytes", lambda device, total: 0)
    monkeypatch.setattr(H, "_on_rocm", lambda: False)
    monkeypatch.setattr(H, "_fused_int8_ready", lambda *a, **k: False)
    monkeypatch.delenv("UNSLOTH_H3_VAE_INT8_QUANT_ON_CARD", raising = False)
    return state


def _host_codes(monkeypatch):
    """The codes main computes: every weight quantized where it lives (the host)."""
    vae = _decoder()
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "is_available", lambda: False)
        H._install_int8_decoder(vae, keep_blocks = ())
    return _codes(vae)


def test_host_resident_decoder_is_quantized_on_the_card(card, monkeypatch):
    want = _host_codes(monkeypatch)
    vae = _decoder()
    freed = H._install_int8_decoder(vae, keep_blocks = ())
    assert freed > 0
    weights = [(s, d) for s, d in card["moves"] if d == torch.float16 and len(s) == 2]
    # every quantized weight (4 per decoder: up + down in 2 blocks; the 60-wide one is skipped) went to the card
    assert sorted(weights) == sorted(
        [((128, 512), torch.float16), ((64, 128), torch.float16)] * 2
    ), "the host quantized a host-resident decoder although a CUDA card had room"
    got = _codes(vae)
    assert set(got) == set(want)
    for name, (wq, ws, device) in got.items():
        assert (
            device == "cpu"
        ), f"{name}: codes must stay with the host weights the offload hooks move"
        assert torch.equal(wq, want[name][0]) and torch.equal(ws, want[name][1])
    assert card["emptied"] >= 1  # the card's scratch is handed back before later free-memory reads
    lin = vae.decoder.transformer_blocks[0]["up"]
    assert lin.weight is None and lin._unsloth_rot.device.type == "cpu"


def test_a_card_without_room_keeps_the_host(card, monkeypatch):
    card["free"] = 512 << 20
    want = _host_codes(monkeypatch)
    vae = _decoder()
    H._install_int8_decoder(vae, keep_blocks = ())
    assert not [m for m in card["moves"] if m[1] == torch.float16]
    got = _codes(vae)
    assert all(torch.equal(got[n][0], want[n][0]) for n in want)


def test_out_of_memory_on_the_card_falls_back_to_the_host(card, monkeypatch):
    want = _host_codes(monkeypatch)
    card["oom"] = True
    vae = _decoder()
    assert H._install_int8_decoder(vae, keep_blocks = ()) > 0
    got = _codes(vae)
    assert set(got) == set(want)
    assert all(
        torch.equal(got[n][0], want[n][0]) and torch.equal(got[n][1], want[n][1]) for n in want
    )
    assert card["emptied"] >= 1


def test_kill_switch_keeps_the_host(card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_VAE_INT8_QUANT_ON_CARD", "0")
    vae = _decoder()
    H._install_int8_decoder(vae, keep_blocks = ())
    assert not [m for m in card["moves"] if m[1] == torch.float16]


def test_rocm_keeps_the_host(card, monkeypatch):
    monkeypatch.setattr(H, "_on_rocm", lambda: True)
    vae = _decoder()
    H._install_int8_decoder(vae, keep_blocks = ())
    assert not [m for m in card["moves"] if m[1] == torch.float16]


def test_no_cuda_keeps_the_host_bit_for_bit(monkeypatch):
    from core.inference.diffusion_convrot import build_convrot_hadamard

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    vae = _decoder()
    weight = vae.decoder.transformer_blocks[0]["up"].weight.data.float()
    wq, ws = H._quantize_int8_weight(weight, build_convrot_hadamard(256, dtype = torch.float32))
    H._install_int8_decoder(vae, keep_blocks = ())
    got = vae.decoder.transformer_blocks[0]["up"]
    assert torch.equal(got._unsloth_wq, wq) and torch.equal(got._unsloth_ws, ws)


def test_float32_weights_keep_the_host(card, monkeypatch):
    """Only fp16 / bf16 products with the Hadamard are exact under TF32; an fp32 decoder (no pre-cast) stays put."""
    vae = _decoder().float()
    H._install_int8_decoder(vae, keep_blocks = ())
    assert not [
        m for m in card["moves"] if m[1] in (torch.float16, torch.float32) and len(m[0]) == 2
    ]
