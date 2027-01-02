# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On a short ROCm host, direct copies from file pages that leave the cache never complete."""

from __future__ import annotations

import gc
import re
import sys
import threading
import types
import weakref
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
    streamer.stager = h3i.StagedUploads("cpu")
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
    assert [m.weight.data_ptr() for m in layers] == host


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int8])
def test_a_large_tensor_goes_through_a_small_buffer_in_parts(monkeypatch, dtype):
    _direct, buffers = _watch(monkeypatch)
    monkeypatch.setattr(h3i, "_STAGED_UPLOAD_BYTES", 100_000)
    host = (torch.randn(301, 257) * 50).to(dtype)
    moved = h3i.StagedUploads("cpu").copy(host)
    assert torch.equal(moved, host) and moved.dtype == dtype and moved.shape == host.shape
    assert moved.data_ptr() != host.data_ptr()
    assert buffers == [min(100_000, host.numel() * host.element_size())]


def test_a_refused_pinned_buffer_falls_back_to_direct_copies(monkeypatch):
    layers = _layers(2)
    streamer = h3i.ModuleListStreamer(layers, "cpu", 0)
    streamer.stager = h3i.StagedUploads("cpu")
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
    assert torch.equal(out, ref) and streamer.stager.refused and len(direct) == 6


@pytest.mark.parametrize(
    "rocm, env, want", [(True, None, True), (True, "0", False), (False, None, False)]
)
def test_rocm_alone_stages_and_the_switch_turns_it_off(monkeypatch, rocm, env, want):
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: rocm)
    monkeypatch.delenv(h3i.TE_STAGED_UPLOAD_ENV, raising = False)
    if env is not None:
        monkeypatch.setenv(h3i.TE_STAGED_UPLOAD_ENV, env)
    assert (h3i._encoder_stager("cpu") is not None) is want


def _place(
    monkeypatch,
    *,
    te_mapped,
    room_gb = 0.0,
):
    """te_mapped is the plan of a host too short to keep the encoder."""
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
    assert _place(monkeypatch, te_mapped = True).stager is not None


def test_a_host_that_keeps_the_encoder_in_ram_copies_as_before(monkeypatch):
    streamer = _place(monkeypatch, te_mapped = False)
    direct, buffers = _watch(monkeypatch)
    x = torch.randn(1, 256)
    for layer in streamer._blocks.values():
        x = layer(x)
    assert streamer.stager is None and buffers == [] and len(direct) == 6


def _mapped_pipe(monkeypatch, tmp_path):
    path = tmp_path / "te.bin"
    n, rows, cols = 3, 256, 512
    path.write_bytes(bytes(range(256)) * (n * rows * cols // 256))
    placed = []

    def load():
        storage = torch.UntypedStorage.from_file(str(path), shared = False, nbytes = n * rows * cols)
        flat = torch.empty(0, dtype = torch.int8).set_(storage, 0, (n * rows * cols,))
        encoder = torch.nn.Module()
        encoder.model = torch.nn.Module()
        encoder.model.language_model = torch.nn.Module()
        layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(n))
        for i, layer in enumerate(layers):
            layer.codes = torch.nn.Parameter(
                flat[i * rows * cols : (i + 1) * rows * cols].view(rows, cols),
                requires_grad = False,
            )
        encoder.model.language_model.layers = layers
        plan = types.SimpleNamespace(
            placement = h3i.PLACE_STREAM,
            parked = False,
            vae_parked = False,
            te_resident_layers = 0,
            te_mapped = True,
            te_kept_on_host = False,
            host_gb = 10.0,
            host_need_gb = 7.0,
        )
        h3i._place_text_encoder(pipe, encoder, plan, "cpu", per_prompt = True)
        placed.append(pipe._unsloth_h3_streamers[-1])
        return encoder

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    monkeypatch.delenv(h3i.TE_STAGED_UPLOAD_ENV, raising = False)
    pipe = h3i.MiniMaxH3ImagePipeline(None, None, None, None, None)
    pipe._unsloth_h3_te_loader = load
    return pipe, placed


@pytest.mark.parametrize("how", ["finish", "stop", "unload"])
def test_nothing_of_the_buffer_or_the_encoder_outlives_the_encode(monkeypatch, tmp_path, how):
    pipe, placed = _mapped_pipe(monkeypatch, tmp_path)
    buffers = []
    monkeypatch.setattr(
        h3i,
        "_pinned_bytes",
        lambda size: buffers.append(torch.empty(size, dtype = torch.uint8)) or buffers[-1],
    )
    cancel = threading.Event()
    encoder = pipe._enter("text_encoder")
    layers = encoder.model.language_model.layers
    if how == "stop":
        layers[0].register_forward_hook(lambda *_: cancel.set())
    try:
        with h3i.deferred_te_stop_scope(cancel):
            if how == "stop":
                with pytest.raises(RuntimeError, match = h3i_cancelled()):
                    for layer in layers:
                        layer(torch.zeros(1))
            else:
                for layer in layers:
                    layer(torch.zeros(1))
    finally:
        pipe.release() if how == "unload" else pipe._leave("text_encoder")
    streamer = placed[0]
    assert len(buffers) == 1 and streamer.stager is None
    assert not streamer.handles and not streamer._host and not pipe._unsloth_h3_streamers
    assert pipe.text_encoder is None
    buffer = weakref.ref(buffers.pop())
    del encoder, layers
    gc.collect()
    assert buffer() is None


def h3i_cancelled():
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    return re.escape(DIFFUSION_CANCELLED_MSG)


@pytest.mark.parametrize("te_mapped", [True, False])
@pytest.mark.parametrize(
    "placement, resident, staged",
    [(h3i.PLACE_RESIDENT, 0, 3), (h3i.PLACE_SEQUENTIAL, 0, 3), (h3i.PLACE_DIT_RESIDENT, 2, 2)],
)
def test_layers_that_stay_on_the_card_are_staged_too(
    monkeypatch, placement, resident, staged, te_mapped
):
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    monkeypatch.delenv(h3i.TE_STAGED_UPLOAD_ENV, raising = False)
    encoder = torch.nn.Module()
    encoder.model = torch.nn.Module()
    encoder.model.language_model = torch.nn.Module()
    layers = encoder.model.language_model.layers = _layers(3)
    want = [(m.weight.clone(), m.bias.clone(), m.codes.clone()) for m in layers]
    host = [m.weight.data_ptr() for m in layers]
    plan = types.SimpleNamespace(
        placement = placement,
        parked = False,
        vae_parked = False,
        te_resident_layers = resident,
        te_mapped = te_mapped,
        te_kept_on_host = not te_mapped,
        host_gb = 10.0,
        host_need_gb = 7.0,
    )
    _, buffers = _watch(monkeypatch)
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    h3i._place_text_encoder(pipe, encoder, plan, "cpu", per_prompt = True)
    moved = [m.weight.data_ptr() != p for m, p in zip(layers, host)]
    assert moved == [te_mapped and i < staged for i in range(3)] and bool(buffers) is te_mapped
    for m, (w, b, c) in zip(layers, want):
        assert torch.equal(m.weight, w) and torch.equal(m.bias, b) and torch.equal(m.codes, c)
