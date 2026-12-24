# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image on a PC that reads the text encoder from disk for every prompt: the layers are read
ahead of the card. Every test places the encoder through the pipeline's own per-prompt path. CPU only: the card is "cpu"."""

from __future__ import annotations

import gc
import os
import sys
import threading
import types
import weakref
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for _path in (str(_BACKEND), str(_BACKEND / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from core.inference import diffusion_memory as mem  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_offload_prefetch as prefetch  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux only")

LAYERS, ROWS, COLS = 6, 1024, 3000  # 2.9 MiB a layer, never on a 4 KiB boundary
LAYER = ROWS * COLS
SHIFT = 1234
SWITCH = "UNSLOTH_DIFFUSION_PIN_FILE_READ"


class _Layer(torch.nn.Module):
    def forward(self, x):
        return x


def _record(monkeypatch, owner, name, state):
    real = getattr(owner, name)

    def call(self, room, src):
        done = real(self, room, src)
        state.reads.append((name, int(src.data_ptr()), done is not None and done is not False))
        return done

    monkeypatch.setattr(owner, name, call)


@pytest.fixture
def pc(monkeypatch, tmp_path):
    """A pipeline whose encoder is mapped from a file and placed per prompt; two layers stay in the page cache."""
    path = tmp_path / "te.bin"
    data = torch.randint(-128, 128, (SHIFT + LAYERS * LAYER + 77,), dtype = torch.int8)
    path.write_bytes(data.numpy().tobytes())
    want = [
        data[SHIFT + i * LAYER : SHIFT + (i + 1) * LAYER].view(ROWS, COLS) for i in range(LAYERS)
    ]
    state = types.SimpleNamespace(
        path = path, want = want, streamers = [], reads = [], direct = [], buffers = [], keep = 2
    )

    def load():
        size = path.stat().st_size
        storage = torch.UntypedStorage.from_file(str(path), shared = False, nbytes = size)
        flat = torch.empty(0, dtype = torch.int8).set_(storage, 0, (size,))
        layers = torch.nn.ModuleList(_Layer() for _ in range(LAYERS))
        for i, layer in enumerate(layers):
            part = flat[SHIFT + i * LAYER : SHIFT + (i + 1) * LAYER].view(ROWS, COLS)
            layer.codes = torch.nn.Parameter(part, requires_grad = False)
            layer.register_buffer("scale", torch.full((4,), float(i)))
        encoder = torch.nn.Module()
        encoder.model = torch.nn.Module()
        encoder.model.language_model = torch.nn.Module()
        encoder.model.language_model.layers = layers
        room = (state.keep * (LAYER + 16) + 100) / 1e9 + h3i.TE_PAGE_KEEP_MARGIN_GB
        plan = types.SimpleNamespace(
            placement = h3i.PLACE_STREAM,
            parked = False,
            vae_parked = False,
            te_resident_layers = 0,
            te_mapped = True,
            te_kept_on_host = False,
            host_gb = 7.0 + room,
            host_need_gb = 7.0,
        )
        h3i._place_text_encoder(pipe, encoder, plan, "cpu", per_prompt = True)
        state.streamers.append(pipe._unsloth_h3_streamers[-1])
        return encoder

    def ring(size, fill = None):
        state.buffers.append(torch.empty(size, dtype = torch.uint8))
        return state.buffers[-1]

    try:
        from core.inference import diffusion_minimax_h3_image_te_read as te_read
        from core.inference import pinned_file_read

        monkeypatch.setattr(te_read, "wanted", lambda _device: True)
        monkeypatch.setattr(te_read, "CHUNK_BYTES", 1 << 20)
        monkeypatch.setattr(te_read, "CHUNKS", 4)
        # just written, so cached: count it as cold
        monkeypatch.setattr(
            pinned_file_read.PinnedFileReader, "_missing", lambda _s, _at, size: size
        )
        # tmpfs has no direct reads on older kernels; the plain read behind them takes over
        monkeypatch.setattr(pinned_file_read.PinnedFileReader, "reads_direct", lambda *_a: True)
        for name in ("fill", "fill_direct"):
            _record(monkeypatch, pinned_file_read.PinnedFileReader, name, state)
    except ImportError:
        pass
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    monkeypatch.setattr(mem, "registered_pinned_empty", ring)
    monkeypatch.setattr(mem, "_pin_budget_mib", lambda: 1024)
    monkeypatch.setattr(h3i, "_pinned_bytes", ring)
    real_to = prefetch._to_device
    monkeypatch.setattr(
        prefetch,
        "_to_device",
        lambda src, dev: state.direct.append(src.nbytes) or real_to(src, dev),
    )

    pipe = h3i.MiniMaxH3ImagePipeline(None, None, None, None, None)
    pipe._unsloth_h3_te_loader = load
    state.pipe = pipe
    return state


def _encode(
    state,
    encoder,
    passes = 1,
):
    seen = []
    for layer in encoder.model.language_model.layers:
        layer.register_forward_hook(
            lambda mod, _a, _o: seen.append((mod.codes.clone(), float(mod.scale[0]))), prepend = True
        )
    for _ in range(passes):
        for layer in encoder.model.language_model.layers:
            layer(torch.zeros(1))
    assert len(seen) == passes * LAYERS
    for i, (codes, scale) in enumerate(seen):
        assert torch.equal(codes, state.want[i % LAYERS]) and scale == i % LAYERS
    return seen


def test_no_layer_is_faulted_in_and_the_values_are_the_files(pc):
    encoder = pc.pipe._enter("text_encoder")
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")
    assert max(pc.direct) < LAYER  # only the small scales are copied out of the mapping
    assert len(pc.buffers) == 1 and pc.buffers[0].numel() < 5 << 20


def test_the_next_layer_is_read_while_the_current_one_runs(pc):
    encoder = pc.pipe._enter("text_encoder")
    layers = encoder.model.language_model.layers
    second = int(layers[1].codes.data_ptr())
    ahead = threading.Event()

    def second_layer_read(*_a):
        for _ in range(200):
            if any(second <= at < second + LAYER for _name, at, _done in list(pc.reads)):
                ahead.set()
                return
            threading.Event().wait(0.01)

    layers[0].register_forward_hook(second_layer_read)
    for layer in layers:
        layer(torch.zeros(1))
    pc.pipe._leave("text_encoder")
    assert ahead.is_set()


def test_only_layers_that_leave_the_page_cache_are_read_past_it(pc):
    encoder = pc.pipe._enter("text_encoder")
    first = int(encoder.model.language_model.layers[0].codes.data_ptr())
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")
    assert pc.reads and all(done for _name, _at, done in pc.reads)
    assert all((name == "fill_direct") is (at >= first + 2 * LAYER) for name, at, _done in pc.reads)


def test_an_encode_in_inference_mode(pc):
    # the reader threads are outside it and may not write an inference tensor
    with torch.inference_mode():
        encoder = pc.pipe._enter("text_encoder")
        _encode(pc, encoder)
        pc.pipe._leave("text_encoder")
    assert max(pc.direct) < LAYER


def test_the_disk_is_measured_once_per_load(pc):
    paces = []
    for _ in range(2):
        encoder = pc.pipe._enter("text_encoder")
        paces.append(pc.streamers[-1].stager._readers[1].pace)
        _encode(pc, encoder)
        pc.pipe._leave("text_encoder")
    assert paces[0] is paces[1] and paces[0]._ways == (4, 1, 0) and paces[0]._bytes == 8 * LAYER


def test_the_page_locked_ring_stays_under_128_mib():
    from core.inference import diffusion_minimax_h3_image_te_read as te_read
    assert te_read._ring_bytes() <= 128 << 20


def test_a_second_forward_starts_over(pc):
    encoder = pc.pipe._enter("text_encoder")
    _encode(pc, encoder, passes = 3)
    pc.pipe._leave("text_encoder")
    assert max(pc.direct) < LAYER and len(pc.buffers) == 1


@pytest.mark.parametrize("how", ["replaced", "disk error", "no pinned memory", "written"])
def test_the_mapping_serves_what_the_file_cannot(pc, monkeypatch, how):
    if how == "no pinned memory":
        monkeypatch.setattr(mem, "registered_pinned_empty", lambda _size: None)
    if how == "disk error":
        from core.inference import pinned_file_read
        def broken(*_a):
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(pinned_file_read.PinnedFileReader, "_file", broken)
    if how == "written":
        place = h3i._place_text_encoder

        def write_first(pipe, encoder, *a, **k):
            codes = encoder.model.language_model.layers[3].codes
            codes.data[0, 0] ^= 1  # copy-on-write: this mapping is not the file's bytes any more
            pc.want[3] = codes.detach().clone()
            return place(pipe, encoder, *a, **k)

        monkeypatch.setattr(h3i, "_place_text_encoder", write_first)
    encoder = pc.pipe._enter("text_encoder")
    per_page = pc.streamers[-1].stager._readers[1]._pagemap is not None
    if how == "replaced":
        other = pc.path.with_suffix(".new")
        other.write_bytes(b"\0" * pc.path.stat().st_size)
        os.replace(other, pc.path)
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")
    if how == "no pinned memory":
        assert max(pc.direct) == LAYER and not pc.reads
    else:
        done = [done for _name, _at, done in pc.reads]
        assert max(pc.direct) < LAYER and (
            any(done) and not all(done) if how == "written" and per_page else not any(done)
        )


@pytest.mark.parametrize(
    "why",
    [
        "switch",
        "all cached",
        "rocm",
        "no direct reads",
        "slow with them",
        "little RAM",
        "RAM unknown",
    ],
)
def test_who_keeps_the_old_way(pc, monkeypatch, why):
    if why == "switch":
        monkeypatch.setenv(SWITCH, "0")
    elif why == "all cached":
        pc.keep = LAYERS
    elif why == "no direct reads":
        from core.inference.pinned_file_read import PinnedFileReader
        monkeypatch.setattr(PinnedFileReader, "reads_direct", lambda *_a: False)
    elif why in ("little RAM", "RAM unknown"):
        left = 1 if why == "little RAM" else None
        monkeypatch.setattr(mem, "_pin_budget_mib", lambda: left)
        monkeypatch.setattr(mem, "registered_pinned_empty", lambda _n: pytest.fail("pinned"))
    elif why == "slow with them":
        from core.inference import pinned_file_read
        monkeypatch.setattr(pinned_file_read._Pace, "keeps_mapping", True)
    else:
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
        monkeypatch.delenv(h3i.TE_STAGED_UPLOAD_ENV, raising = False)
    encoder = pc.pipe._enter("text_encoder")
    _encode(pc, encoder)
    assert isinstance(pc.streamers[0].stager, h3i.StagedUploads if why == "rocm" else type(None))
    pc.pipe._leave("text_encoder")
    assert pc.reads == []


def test_only_nvidia_cards_that_may_pin(monkeypatch):
    from core.inference import diffusion_minimax_h3_image_te_read as te_read
    from core.inference import host_pinning

    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *_a, **_k: True)
    monkeypatch.setattr(mem, "_is_wsl2", lambda: False)
    assert te_read.wanted("cuda") and not te_read.wanted("cpu") and not te_read.wanted("mps")
    monkeypatch.setattr(mem, "_is_wsl2", lambda: True)
    assert not te_read.wanted("cuda")
    monkeypatch.setattr(mem, "_is_wsl2", lambda: False)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *_a, **_k: False)
    assert not te_read.wanted("cuda")


def test_waiting_prompts_run_on_the_same_upload(pc):
    from core.inference import diffusion_minimax_h3_image_shared_encode as shared

    encoder = pc.pipe._enter("text_encoder")
    layers, seen = encoder.model.language_model.layers, []
    for i, layer in enumerate(layers):

        def forward(
            x,
            i = i,
            layer = layer,
        ):
            seen.append((i, torch.equal(layer.codes, pc.want[i])))
            return x

        layer.forward = forward
    together = types.SimpleNamespace(
        peers = [types.SimpleNamespace(hidden = torch.zeros(1), args = (), kwargs = {})]
    )
    for layer in layers:
        layer.register_forward_hook(
            lambda *a: shared.SharedEncode._run_layer(together, *a), prepend = True
        )
    for layer in layers:
        layer(torch.zeros(1))
    streamer = pc.streamers[-1].stager
    assert streamer.read_bytes == LAYERS * LAYER  # one pass over the file for both prompts
    pc.pipe._leave("text_encoder")
    assert seen == [(i, True) for i in range(LAYERS) for _ in range(2)]


def test_a_weight_written_after_placement_is_kept_without_pagemap(pc):
    encoder = pc.pipe._enter("text_encoder")
    layers = encoder.model.language_model.layers
    for reader in pc.streamers[-1].stager._readers:
        if reader._pagemap is not None:
            os.close(reader._pagemap)
            reader._pagemap = None
        reader.look_again()
    layers[3].codes.data[0, 0] ^= 1
    pc.want[3] = layers[3].codes.detach().clone()
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")


def test_a_forward_that_starts_over_in_the_middle(pc):
    encoder = pc.pipe._enter("text_encoder")
    layers = encoder.model.language_model.layers
    for stop in (1, 3, 2):
        for layer in layers[:stop]:
            layer(torch.zeros(1))
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")
    assert max(pc.direct) < LAYER


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_a_copy_that_broke_off_inside_a_tensor_starts_over(pc, monkeypatch, error):
    encoder = pc.pipe._enter("text_encoder")
    stager, calls = pc.streamers[-1].stager, []
    layers, take = encoder.model.language_model.layers, type(stager)._take
    layers[0](torch.zeros(1))

    def broken(self, index):
        calls.append(index)
        if len(calls) == 2:
            raise error
        return take(self, index)

    monkeypatch.setattr(type(stager), "_take", broken)
    with pytest.raises(error):
        layers[1](torch.zeros(1))
    done = []
    again = threading.Thread(target = lambda: done.append(layers[1](torch.zeros(1))), daemon = True)
    again.start()
    again.join(20)
    assert done
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")


def test_a_full_card_fails_as_any_upload_does(pc, monkeypatch):
    encoder = pc.pipe._enter("text_encoder")
    real = torch.empty

    def full(*args, **kw):
        if kw.get("device") is not None and tuple(args[0]) == (ROWS, COLS):
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kw)

    monkeypatch.setattr(torch, "empty", full)
    with pytest.raises(torch.OutOfMemoryError):
        encoder.model.language_model.layers[0](torch.zeros(1))
    monkeypatch.setattr(torch, "empty", real)
    _encode(pc, encoder)
    pc.pipe._leave("text_encoder")


@pytest.mark.parametrize("how", ["stop", "unload"])
def test_nothing_reads_or_stays_after_a_stop(pc, how):
    cancel = threading.Event()
    encoder = pc.pipe._enter("text_encoder")
    layers = encoder.model.language_model.layers
    layers[0].register_forward_hook(lambda *_: cancel.set())
    try:
        with h3i.deferred_te_stop_scope(cancel):
            layers[0](torch.zeros(1))
            if how == "stop":
                with pytest.raises(RuntimeError):
                    layers[1](torch.zeros(1))
    finally:
        pc.pipe.release() if how == "unload" else pc.pipe._leave("text_encoder")
    assert not [t for t in threading.enumerate() if t.name.startswith("h3-encoder-read")]
    buffer = weakref.ref(pc.buffers.pop())
    del encoder, layers
    gc.collect()
    assert buffer() is None


def test_a_loaded_model_encodes_and_renders_the_same(monkeypatch, tmp_path):
    """The real load and render of a tiny release: two prompts and an edit, with and without the reader."""
    import _minimax_h3_image_tiny as tiny
    from safetensors.torch import load_file, save_file

    te_read = pytest.importorskip("core.inference.diffusion_minimax_h3_image_te_read")
    from core.inference import pinned_file_read

    ref = tiny.make_tiny_release(tmp_path / "rel")
    te = tiny.make_text_encoder(ref["tokenizer"])
    path = tmp_path / "te.safetensors"
    save_file({k: v.clone().contiguous() for k, v in te.state_dict().items()}, str(path))
    real_plan, read = h3i.plan_placement, []

    def low_ram(**kw):
        plan = real_plan(**kw)
        plan.placement, plan.dit_resident_blocks, plan.te_resident_layers = h3i.PLACE_STREAM, 0, 0
        plan.te_mapped, plan.te_kept_on_host = True, False
        plan.host_need_gb = 7.0
        plan.host_gb = 7.0 + h3i.TE_PAGE_KEEP_MARGIN_GB + 1e-4
        return plan

    def mapped_encoder(scheme, **_kw):
        encoder = tiny.make_text_encoder(ref["tokenizer"])
        encoder.load_state_dict(load_file(str(path)), assign = True)
        return encoder, scheme

    class Spy(te_read.EncoderReadAhead):
        def close(self):
            read.append(self.read_bytes)
            super().close()

    monkeypatch.setattr(h3i, "plan_placement", low_ram)
    monkeypatch.setattr(h3i, "load_h3_image_text_encoder", mapped_encoder)
    monkeypatch.setattr(mem, "registered_pinned_empty", lambda n: torch.empty(n, dtype = torch.uint8))
    monkeypatch.setattr(mem, "_pin_budget_mib", lambda: 1024)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: False)
    monkeypatch.setattr(te_read, "wanted", lambda _device: True)
    monkeypatch.setattr(pinned_file_read, "_MIN_BYTES", 1)
    monkeypatch.setattr(pinned_file_read.PinnedFileReader, "reads_direct", lambda *_a: True)
    monkeypatch.setattr(pinned_file_read.PinnedFileReader, "_missing", lambda _s, _at, size: size)
    monkeypatch.setattr(te_read, "EncoderReadAhead", Spy)
    pipe = h3i.load_minimax_h3_image_pipeline(
        str(tmp_path / "rel"), device = "cpu", text_encoder_quant = "int8"
    )
    from PIL import Image

    # the tiny denoiser's zeroed head hides the prompt from the latents, so the encodings are compared too
    states, real_state = [], h3i.qwen3vl_hidden_state

    def hidden_state(*a, **k):
        out = real_state(*a, **k)
        states.append((out[0] if isinstance(out, tuple) else out).clone())
        return out

    monkeypatch.setattr(h3i, "qwen3vl_hidden_state", hidden_state)
    picture = Image.new("RGB", (64, 64), (200, 40, 40))
    got = {}
    for switch in ("0", "1"):
        monkeypatch.setenv(SWITCH, switch)
        read.clear()
        states.clear()
        latents = [
            pipe(
                prompt = prompt,
                image = image,
                height = 256,
                width = 256,
                generator = torch.Generator("cpu").manual_seed(5),
                output_type = "latent",
            ).images[0]
            for prompt, image in (
                ("a red bicycle", None),
                ("a blue boat on the sea", None),
                ("make it green", picture),
            )
        ]
        got[switch] = [*latents, *states]
        assert (len(read) >= 3 and all(read)) if switch == "1" else not read
    pipe.release()
    assert len(got["0"]) == len(got["1"]) == 6
    assert all(torch.equal(a, b) for a, b in zip(got["0"], got["1"]))
    assert (
        len({tuple(state.shape) for state in got["1"][3:]}) == 3
    )  # three different encodings were compared
