# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA bake must not write into the denoiser's mmapped checkpoint pages.

Diffusers keeps a safetensors load as views into one private mapping per shard. Writing a merged weight back in place
turns those pages into copy-on-write anonymous memory that stays held as long as any weight of the shard is still
mapped, so on LTX-2.5 the whole 38 GB bf16 denoiser became unreclaimable anonymous memory beside the int8 copy the
quantizer builds next, and a 53 GB host was OOM-killed."""

from __future__ import annotations

import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from core.inference import video_lora

DIM = 512
RANK = 8
FRESH_ENV = "UNSLOTH_VIDEO_LORA_BAKE_FRESH_HOST"
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "reads /proc/self/smaps"
)


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = torch.nn.Linear(DIM, DIM)
        self.to_k = torch.nn.Linear(DIM, DIM)
        self.norm = torch.nn.LayerNorm(DIM)


def _mapped_module(tmp_path, seed: int = 0):
    """A bf16 module whose tensors are views into a safetensors mmap, as a diffusers load leaves them."""
    torch.manual_seed(seed)
    ref = _Block().to(torch.bfloat16)
    ckpt = tmp_path / "ckpt.safetensors"
    if not ckpt.exists():
        save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, str(ckpt))
    module = _Block().to(torch.bfloat16)
    module.load_state_dict(load_file(str(ckpt)), assign = True)
    return module, ckpt


def _lora(tmp_path):
    path = tmp_path / "lora.safetensors"
    if not path.exists():
        g = torch.Generator().manual_seed(1)
        state = {}
        for leaf in ("to_q", "to_k"):
            state[f"{leaf}.lora_A.weight"] = torch.randn(RANK, DIM, generator = g).to(torch.bfloat16)
            state[f"{leaf}.lora_B.weight"] = torch.randn(DIM, RANK, generator = g).to(torch.bfloat16)
        save_file(state, str(path))
    return path


def _mapping_kb(path) -> dict:
    """``{"Rss": kB, "Anonymous": kB}`` summed over this process's mappings of ``path``; None when it is unmapped."""
    out, cur = {"Rss": 0, "Anonymous": 0}, False
    seen = False
    with open("/proc/self/smaps", encoding = "utf-8", errors = "surrogateescape") as fh:
        for line in fh:
            head = line.split()
            if head and "-" in head[0] and not head[0].endswith(":"):
                cur = len(head) >= 6 and head[-1] == str(path)
                seen = seen or cur
            elif cur and head and head[0] in ("Rss:", "Anonymous:"):
                out[head[0][:-1]] += int(head[1])
    return out if seen else None


def test_a_bake_leaves_the_mapped_checkpoint_clean(tmp_path, monkeypatch):
    monkeypatch.delenv(FRESH_ENV, raising = False)
    module, ckpt = _mapped_module(tmp_path)
    before = _mapping_kb(ckpt)
    if before is None:
        pytest.skip(
            reason = "this safetensors build copies on load, so there is no checkpoint mapping to check"
        )
    params = {n: p for n, p in module.named_parameters()}
    assert video_lora.bake_into_module_(module, [(str(_lora(tmp_path)), 1.0)]) == 2
    after = _mapping_kb(ckpt)
    # Main wrote the merged bytes through the mapping: every page of to_q / to_k went anonymous (copy-on-write).
    assert after is None or after["Anonymous"] == 0, after
    # Same Parameter objects (hooks and optimizers that hold them still see the merged weights).
    assert all(p is params[n] for n, p in module.named_parameters())


def test_the_fresh_bake_is_byte_identical_to_the_in_place_bake(tmp_path, monkeypatch):
    lora = _lora(tmp_path)
    monkeypatch.setenv(FRESH_ENV, "0")
    old, _ = _mapped_module(tmp_path)
    video_lora.bake_into_module_(old, [(str(lora), 0.7)])
    monkeypatch.delenv(FRESH_ENV)
    new, _ = _mapped_module(tmp_path)
    video_lora.bake_into_module_(new, [(str(lora), 0.7)])
    base, _ = _mapped_module(tmp_path)
    for (name, a), (_n, b), (_m, c) in zip(
        old.state_dict().items(), new.state_dict().items(), base.state_dict().items()
    ):
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), name
        if name in ("to_q.weight", "to_k.weight"):
            assert not torch.equal(a, c), name


def test_the_kill_switch_writes_in_place(tmp_path, monkeypatch):
    monkeypatch.setenv(FRESH_ENV, "0")
    module, ckpt = _mapped_module(tmp_path)
    if _mapping_kb(ckpt) is None:
        pytest.skip(
            reason = "this safetensors build copies on load, so there is no checkpoint mapping to write through"
        )
    storage = module.to_q.weight.data.untyped_storage().data_ptr()
    video_lora.bake_into_module_(module, [(str(_lora(tmp_path)), 1.0)])
    assert module.to_q.weight.data.untyped_storage().data_ptr() == storage
    assert _mapping_kb(ckpt)["Anonymous"] > 0
