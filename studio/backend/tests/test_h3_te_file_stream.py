# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU tests: MiniMax-H3's INT8 conditioner read from its file one layer at a time, for unified-memory machines that
cannot hold it beside the denoiser. Same bits as the resident one, nothing held between prompts."""

from __future__ import annotations

import gc
import json
import os
import re
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

import core.inference.video_minimax_h3_te as te  # noqa: E402
import core.inference.video_minimax_h3_te_file as te_file  # noqa: E402

LAYERS = 50
DIM = 256
IMAGE, START = 7, 8


def _config():
    from transformers import Qwen3VLConfig
    return Qwen3VLConfig(
        text_config = {
            "hidden_size": DIM,
            "intermediate_size": DIM,
            "num_hidden_layers": LAYERS + 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": DIM // 2,
            "vocab_size": 64,
            "max_position_embeddings": 512,
            "rope_scaling": {
                "rope_type": "default",
                "mrope_section": [24, 20, 20],
                "mrope_interleaved": True,
            },
        },
        vision_config = {
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": DIM,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0],
        },
        image_token_id = IMAGE,
        video_token_id = 9,
        vision_start_token_id = START,
        vision_end_token_id = 10,
    )


@pytest.fixture(scope = "module")
def release(tmp_path_factory):
    """The hosted layout: 50 INT8 ConvRot decoder layers, bf16 rest, plus the released config."""
    import transformers
    from safetensors.torch import save_file

    from core.inference.diffusion_convrot import quantize_convrot_int8_weight

    root = tmp_path_factory.mktemp("h3te")
    config = _config()
    config.save_pretrained(str(root / "text_encoder"))
    torch.manual_seed(0)
    model = transformers.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16)
    meta = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
    blob = torch.tensor(list(meta.encode()), dtype = torch.uint8)
    out = {}
    for name, value in model.state_dict().items():
        if name.startswith("lm_head") or name.startswith("model.language_model.norm"):
            continue
        layer = re.match(r"model\.language_model\.layers\.(\d+)\.", name)
        if layer and int(layer.group(1)) >= LAYERS:
            continue
        hosted = name.replace("model.language_model.", "model.").replace("model.visual.", "visual.")
        if layer and value.ndim == 2:
            codes, scale = quantize_convrot_int8_weight(value, 256)
            prefix = hosted[: -len(".weight")]
            out[prefix + ".weight"] = codes
            out[prefix + ".weight_scale"] = scale
            out[prefix + ".comfy_quant"] = blob.clone()
        else:
            out[hosted] = value.clone().contiguous()
    path = root / "te_int8.safetensors"
    save_file(out, str(path))
    return types.SimpleNamespace(root = root, path = path)


@pytest.fixture
def load(release, monkeypatch):
    import utils.hf_xet_fallback as xet

    monkeypatch.setattr(xet, "hf_hub_download_with_xet_fallback", lambda *a, **k: str(release.path))

    def _load(**kwargs):
        encoder = te.load_h3_quantized_text_encoder(
            "x/y",
            "int8",
            dtype = torch.bfloat16,
            local_base = str(release.root),
            local_files_only = True,
            **kwargs,
        )
        assert encoder is not None
        te.install_h3_te_read_capture(encoder)
        return encoder

    return _load


def _text(encoder, ids):
    with torch.inference_mode():
        return encoder.model(
            input_ids = torch.tensor([ids]),
            attention_mask = torch.ones(1, len(ids), dtype = torch.long),
            output_hidden_states = True,
            use_cache = False,
        ).hidden_states[LAYERS]


def _image(encoder):
    ids = torch.tensor([[1, START, IMAGE, IMAGE, IMAGE, IMAGE, 10, 5]])
    generator = torch.Generator().manual_seed(1)
    kwargs = {}
    import inspect

    if "mm_token_type_ids" in inspect.signature(type(encoder.model).forward).parameters:
        kwargs["mm_token_type_ids"] = (ids == IMAGE).long()
    with torch.inference_mode():
        return encoder.model(
            input_ids = ids,
            attention_mask = torch.ones_like(ids),
            pixel_values = torch.randn(16, 3 * 2 * 16 * 16, generator = generator).to(torch.bfloat16),
            image_grid_thw = torch.tensor([[1, 4, 4]]),
            output_hidden_states = True,
            use_cache = False,
            **kwargs,
        ).hidden_states[LAYERS]


def _weight_bytes(encoder):
    names = [n for n, _ in (*encoder.named_parameters(), *encoder.named_buffers())]
    tensors = [t for t in (*encoder.parameters(), *encoder.buffers())]
    return {
        n: t.numel() * t.element_size()
        for n, t in zip(names, tensors)
        if t.numel() and "inv_freq" not in n
    }


def _reader_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("h3-te-")]


def test_the_streamed_conditioner_gives_the_resident_one_bit_for_bit(load):
    resident, streamed = load(), load(from_file = True)
    for ids in ([1, 2, 3, 4, 3], [20, 21, 63]):
        want = _text(resident, ids)
        assert want.abs().sum() > 0 and torch.equal(_text(streamed, ids), want)
    want = _image(resident)
    assert torch.equal(_image(streamed), want)
    # The vision tower must matter in this comparison.
    assert not torch.equal(want[:, 2], want[:, 0])
    assert te_file.h3_te_file_stream(streamed).encodes == 3
    assert te_file.h3_te_file_stream(resident) is None


def test_float32_vision_reads_the_same_position_table(load):
    from core.inference.h3_vision_fp32 import h3_vision_float32

    out = []
    for encoder in (load(), load(from_file = True)):
        with h3_vision_float32(encoder):
            out.append(_image(encoder))
    assert torch.equal(*out)


def test_only_the_running_layer_is_in_memory_and_nothing_between_prompts(load):
    encoder = load(from_file = True)
    assert _weight_bytes(encoder) == {}
    # What the placement does; on meta tensors it raises, on real ones it would copy 27 GB.
    encoder.to("cpu")
    assert encoder.dtype == torch.bfloat16
    seen = []

    def held(_module, _args):
        layers = {
            n.split(".layers.")[1].split(".")[0] for n in _weight_bytes(encoder) if ".layers." in n
        }
        seen.append((layers, any(".visual." in n for n in _weight_bytes(encoder))))

    for layer in encoder.model.language_model.layers[:LAYERS]:
        layer.register_forward_pre_hook(held)
    _image(encoder)
    assert seen == [({str(i)}, False) for i in range(LAYERS)]
    assert _weight_bytes(encoder) == {}
    stream = te_file.h3_te_file_stream(encoder)
    assert stream._run is None and stream._bound == {}
    assert _reader_threads() == []


def test_the_buffers_are_freed_when_the_encode_ends(load, monkeypatch):
    encoder = load(from_file = True)
    made = []
    real = torch.empty

    def empty(*args, **kwargs):
        out = real(*args, **kwargs)
        if kwargs.get("dtype") is torch.uint8 and out.numel() > 10_000:
            made.append((out.numel(), weakref.ref(out)))
        return out

    monkeypatch.setattr(torch, "empty", empty)
    _text(encoder, [1, 2, 3])
    layer = max(c.size for c in te_file.h3_te_file_stream(encoder)._layers)
    # Two host buffers and one device buffer of one layer, whatever the number of layers.
    assert [n for n, _ in made if n == layer] == [layer] * 3
    gc.collect()
    assert [ref() for _, ref in made] == [None] * len(made)


@pytest.mark.parametrize("at", [0, 20, LAYERS - 1])
def test_a_stop_in_the_middle_ends_the_read_and_the_next_prompt_is_whole(load, at):
    class Stopped(Exception):
        pass

    encoder = load(from_file = True)
    want = _text(load(), [1, 2, 3])

    def stop(_module, _args):
        raise Stopped

    handle = encoder.model.language_model.layers[at].register_forward_pre_hook(stop)
    with pytest.raises(Stopped):
        _text(encoder, [1, 2, 3])
    handle.remove()
    assert _reader_threads() == []
    assert _weight_bytes(encoder) == {}
    assert torch.equal(_text(encoder, [1, 2, 3]), want)


@pytest.mark.parametrize("vision", [False, True])
def test_stop_scope_frees_the_reader_and_every_buffer(load, monkeypatch, vision):
    """The render's own Stop, with the exception still alive as it is while the request unwinds."""

    class Stopped(Exception):
        pass

    encoder = load(from_file = True)
    pipe = types.SimpleNamespace(text_encoder = encoder)
    run = _image if vision else (lambda e: _text(e, [1, 2, 3]))
    want = run(load())
    made, warnings, checks = [], [], []
    real = torch.empty

    def empty(*args, **kwargs):
        out = real(*args, **kwargs)
        if kwargs.get("dtype") is torch.uint8:
            made.append(weakref.ref(out))
        return out

    def check():
        checks.append(1)
        if len(checks) == (1 if vision else 20):
            raise Stopped

    logger = types.SimpleNamespace(
        warning = lambda message, *args: warnings.append(message % args),
        info = lambda *_a: None,
    )
    monkeypatch.setattr(torch, "empty", empty)
    with pytest.raises(Stopped) as stopped:
        with te.h3_te_stop_scope(pipe, check, logger = logger):
            run(encoder)
    monkeypatch.setattr(torch, "empty", real)
    gc.collect()
    assert stopped.value is not None and made
    assert [ref() for ref in made] == [None] * len(made)
    assert _reader_threads() == [] and _weight_bytes(encoder) == {}
    assert te_file.h3_te_file_stream(encoder)._run is None
    assert warnings == []
    with te.h3_te_stop_scope(pipe, lambda: None):
        assert torch.equal(run(encoder), want)


def test_a_failed_read_names_the_problem_and_the_next_prompt_reads_again(load, monkeypatch):
    encoder = load(from_file = True)
    want = _text(encoder, [1, 2, 3])
    real, calls = te_file._Files.read, []

    def broken(self, offset, view):
        calls.append(offset)
        if len(calls) > 100:
            raise OSError("device not ready")
        return real(self, offset, view)

    monkeypatch.setattr(te_file._Files, "read", broken)
    with pytest.raises(te_file.H3TeFileError, match = "device not ready"):
        _text(encoder, [1, 2, 3])
    assert _reader_threads() == [] and _weight_bytes(encoder) == {}
    monkeypatch.setattr(te_file._Files, "read", real)
    assert torch.equal(_text(encoder, [1, 2, 3]), want)


def test_a_replaced_or_deleted_file_is_refused_not_decoded(load, release):
    encoder = load(from_file = True)
    stat = os.stat(release.path)
    os.utime(release.path, ns = (stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    try:
        with pytest.raises(te_file.H3TeFileError, match = "changed since the model was loaded"):
            _text(encoder, [1, 2])
    finally:
        os.utime(release.path, ns = (stat.st_atime_ns, stat.st_mtime_ns))
    _text(encoder, [1, 2])
    moved = release.path.with_suffix(".away")
    os.rename(release.path, moved)
    try:
        with pytest.raises(te_file.H3TeFileError, match = "is gone"):
            _text(encoder, [1, 2])
    finally:
        os.rename(moved, release.path)


def test_the_file_is_never_mapped(load, monkeypatch):
    """Windows charges a mapping's whole length to commit: 27 GB beside the loading denoiser."""
    import safetensors

    def mapped(*_a, **_k):
        raise AssertionError("the conditioner's file was mapped")

    monkeypatch.setattr(safetensors, "safe_open", mapped)
    _text(load(from_file = True), [1, 2])


@pytest.mark.parametrize("damage", ["length", "offsets"])
def test_a_damaged_header_is_refused(release, tmp_path, damage):
    import struct

    raw = release.path.read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    if damage == "length":
        bad = struct.pack("<Q", 1 << 40) + raw[8:64]
    else:
        bad = raw[: 8 + size + 100]
    path = tmp_path / "bad.safetensors"
    path.write_bytes(bad)
    with pytest.raises(ValueError, match = "out of range|outside the file"):
        te_file.UnmappedSafetensors(str(path))


def test_unloading_drops_the_encoder(load):
    encoder = load(from_file = True)
    _text(encoder, [1, 2])
    gone = weakref.ref(encoder)
    del encoder
    gc.collect()
    assert gone() is None


def test_a_gguf_conditioner_is_not_streamed():
    assert te.h3_te_file_stream_supported("int8")
    assert not te.h3_te_file_stream_supported("q4_k_m")
    assert not te.h3_te_file_stream_supported(None)
