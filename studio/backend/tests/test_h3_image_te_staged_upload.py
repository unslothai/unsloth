# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image encoder uploads on a ROCm host too short to cache the encoder: every layer goes through one reused
pinned buffer, because a direct copy from file pages that leave the cache never completes there. CPU only."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_offload_prefetch as prefetch  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402


def _layers(n = 3):
    torch.manual_seed(0)
    layers = torch.nn.ModuleList(torch.nn.Linear(256, 256, bias = True) for _ in range(n))
    for layer in layers:
        layer.register_buffer("codes", torch.randint(-128, 128, (256, 512), dtype = torch.int8))
    return layers


def _watch(monkeypatch):
    direct, buffers = [], []
    real = prefetch._to_device
    monkeypatch.setattr(
        prefetch, "_to_device", lambda src, dev: direct.append(src.numel()) or real(src, dev)
    )
    monkeypatch.setattr(
        h3i,
        "_pinned_bytes",
        lambda size: buffers.append(size) or torch.empty(size, dtype = torch.uint8),
    )
    return direct, buffers


def test_large_tensors_go_through_one_buffer_and_keep_their_values(monkeypatch):
    layers = _layers()
    want = [(m.weight.clone(), m.bias.clone(), m.codes.clone()) for m in layers]
    host = [m.weight.data_ptr() for m in layers]
    x = torch.randn(2, 256)
    ref = x
    for m in layers:
        ref = m(ref)
    streamer = h3i.ModuleListStreamer(layers, "cpu", 0)
    streamer.staged_uploads = True
    direct, buffers = _watch(monkeypatch)
    seen = []
    for m, (w, b, c) in zip(layers, want):
        m.register_forward_hook(
            lambda mod, a, o, w = w, b = b, c = c: seen.append(
                torch.equal(mod.weight, w)
                and torch.equal(mod.bias, b)
                and torch.equal(mod.codes, c)
            ),
            prepend = True,
        )
    out = x
    for m in layers:
        out = m(out)
    assert torch.equal(out, ref) and seen == [True] * 3
    assert buffers == [256 * 512, 256 * 256 * 4] or buffers == [
        256 * 256 * 4
    ]  # grown at most once, then reused
    assert set(direct) == {256}  # the small bias alone is copied directly
    assert [m.weight.data_ptr() for m in layers] == host  # back on the host views


def test_a_refused_pinned_buffer_falls_back_to_direct_copies(monkeypatch):
    layers = _layers(2)
    streamer = h3i.ModuleListStreamer(layers, "cpu", 0)
    streamer.staged_uploads = True
    direct, _ = _watch(monkeypatch)

    def refuse(size):
        raise RuntimeError("pin limit")

    monkeypatch.setattr(h3i, "_pinned_bytes", refuse)
    x = torch.randn(1, 256)
    ref = x
    for m in layers:
        ref = torch.nn.functional.linear(ref, m.weight.clone(), m.bias.clone())
    out = x
    for m in layers:
        out = m(out)
    assert torch.equal(out, ref) and not streamer.staged_uploads and len(direct) == 6


@pytest.mark.parametrize(
    "rocm, env, want", [(True, None, True), (True, "0", False), (False, None, False)]
)
def test_rocm_alone_stages_and_the_switch_turns_it_off(monkeypatch, rocm, env, want):
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: rocm)
    monkeypatch.delenv(h3i.TE_STAGED_UPLOAD_ENV, raising = False)
    if env is not None:
        monkeypatch.setenv(h3i.TE_STAGED_UPLOAD_ENV, env)
    streamer = h3i.ModuleListStreamer(_layers(1), "cpu", 0)
    assert streamer.staged_uploads is False
    assert h3i._stage_encoder_uploads(streamer) is want and streamer.staged_uploads is want
    assert h3i._stage_encoder_uploads(None) is False


def _place(
    monkeypatch,
    *,
    te_mapped,
    room_gb = 0.0,
):
    """Place a two-layer encoder as the loader does: ``te_mapped`` is the plan of a host too short to keep it."""
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    monkeypatch.delenv(h3i.TE_STAGED_UPLOAD_ENV, raising = False)
    encoder = torch.nn.Module()
    encoder.model = torch.nn.Module()
    encoder.model.language_model = torch.nn.Module()
    encoder.model.language_model.layers = _layers(2)
    plan = types.SimpleNamespace(
        placement = h3i.PLACE_STREAM,
        parked = False,
        vae_parked = False,
        te_resident_layers = 0,
        te_mapped = te_mapped,
        te_kept_on_host = not te_mapped,
        host_gb = 45.0 + room_gb,
        host_need_gb = 45.0,
    )
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    monkeypatch.setattr(
        h3i,
        "make_list_streamer",
        lambda owner, members, *a, **k: h3i.ModuleListStreamer(members, "cpu", 0),
    )
    h3i._place_text_encoder(pipe, encoder, plan, "cpu", per_prompt = te_mapped)
    return pipe._unsloth_h3_streamers[0]


@pytest.mark.parametrize("drop", ["1", "0"])
def test_an_encoder_read_from_its_file_stages_with_or_without_the_page_drop(monkeypatch, drop):
    monkeypatch.setenv(h3i.TE_TAIL_DROP_ENV, drop)
    assert _place(monkeypatch, te_mapped = True).staged_uploads is True


def test_a_host_that_keeps_the_encoder_in_ram_copies_as_before(monkeypatch):
    streamer = _place(monkeypatch, te_mapped = False)
    direct, buffers = _watch(monkeypatch)
    x = torch.randn(1, 256)
    for layer in streamer._blocks.values():
        x = layer(x)
    assert streamer.staged_uploads is False and buffers == [] and len(direct) == 6
