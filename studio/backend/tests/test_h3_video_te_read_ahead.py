# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import contextlib
import gc
import json
import mmap
import os
import re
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
pytest.importorskip("safetensors")

from core.inference import diffusion_memory as mem  # noqa: E402
from core.inference import diffusion_minimax_h3_image_te_read as te_read  # noqa: E402
from core.inference import diffusion_small_host as sh  # noqa: E402
from core.inference import host_pinning  # noqa: E402
from core.inference import pinned_file_read  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402
from core.inference import video_minimax_h3_residency  # noqa: E402
from core.inference import video_minimax_h3_te as te  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux only")

LAYERS = 50
DIM = 256
IMAGE, START = 7, 8


class _CPUStream:
    def synchronize(self) -> None:
        return None


class _CPUBackend:
    def __init__(self, device) -> None:
        self.device = device

    def Stream(self) -> _CPUStream:
        return _CPUStream()

    def stream(self, _s):
        return contextlib.nullcontext()

    def current_stream(self) -> _CPUStream:
        return _CPUStream()


def _enable_cpu_stream_offload(monkeypatch) -> None:
    """Allow diffusers leaf group offloading with ``use_stream=True`` to run on CPU without a GPU."""
    from diffusers.hooks import group_offloading as go

    monkeypatch.setattr(go, "TorchDeviceBackend", _CPUBackend)

    def apply_on_cpu(
        module,
        onload_device,
        offload_device = torch.device("cpu"),
        offload_type = "leaf_level",
        num_blocks_per_group = None,
        non_blocking = False,
        use_stream = False,
        record_stream = False,
        low_cpu_mem_usage = False,
        offload_to_disk_path = None,
        block_modules = None,
        exclude_kwargs = None,
    ):
        cfg = go.GroupOffloadingConfig(
            onload_device = torch.device("cpu"),
            offload_device = torch.device("cpu"),
            offload_type = go.GroupOffloadingType(offload_type),
            num_blocks_per_group = num_blocks_per_group,
            non_blocking = non_blocking,
            stream = _CPUStream() if use_stream else None,
            record_stream = False,
            low_cpu_mem_usage = low_cpu_mem_usage,
            offload_to_disk_path = offload_to_disk_path,
            block_modules = block_modules,
            exclude_kwargs = exclude_kwargs,
        )
        go._apply_group_offloading(module, cfg)

    monkeypatch.setattr(go, "apply_group_offloading", apply_on_cpu)
    import diffusers.hooks as dh

    monkeypatch.setattr(dh, "apply_group_offloading", apply_on_cpu)


def _qwen_config(dim: int = DIM):
    from transformers import Qwen3VLConfig
    return Qwen3VLConfig(
        text_config = {
            "hidden_size": dim,
            "intermediate_size": dim,
            "num_hidden_layers": LAYERS + 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": dim // 2,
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
            "out_hidden_size": dim,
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


def _write_hosted_int8_te(root: Path, config) -> Path:
    import transformers
    from safetensors.torch import save_file

    from core.inference.diffusion_convrot import quantize_convrot_int8_weight

    config.save_pretrained(str(root / "text_encoder"))
    torch.manual_seed(0)
    model = transformers.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).eval()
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
    return path


@pytest.fixture(scope = "module")
def te_release(tmp_path_factory):
    root = tmp_path_factory.mktemp("h3v_te_read")
    path = _write_hosted_int8_te(root, _qwen_config())
    return types.SimpleNamespace(root = root, path = path)


def _text_hidden(encoder, ids):
    with torch.inference_mode():
        return (
            encoder.model(
                input_ids = torch.tensor([ids]),
                attention_mask = torch.ones(1, len(ids), dtype = torch.long),
                output_hidden_states = True,
                use_cache = False,
            )
            .hidden_states[LAYERS]
            .clone()
        )


def _image_hidden(encoder):
    import inspect

    ids = torch.tensor([[1, START, IMAGE, IMAGE, IMAGE, IMAGE, 10, 5]])
    gen = torch.Generator().manual_seed(1)
    kwargs = {}
    if "mm_token_type_ids" in inspect.signature(type(encoder.model).forward).parameters:
        kwargs["mm_token_type_ids"] = (ids == IMAGE).long()
    with torch.inference_mode():
        return (
            encoder.model(
                input_ids = ids,
                attention_mask = torch.ones_like(ids),
                pixel_values = torch.randn(16, 3 * 2 * 16 * 16, generator = gen).to(torch.bfloat16),
                image_grid_thw = torch.tensor([[1, 4, 4]]),
                output_hidden_states = True,
                use_cache = False,
                **kwargs,
            )
            .hidden_states[LAYERS]
            .clone()
        )


@pytest.fixture
def env(te_release, monkeypatch):
    import diffusers
    import utils.hf_xet_fallback as xet

    _enable_cpu_stream_offload(monkeypatch)
    monkeypatch.setattr(
        xet, "hf_hub_download_with_xet_fallback", lambda *a, **k: str(te_release.path)
    )
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _t: False)
    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *_a, **_k: True)
    monkeypatch.setattr(mem, "_is_wsl2", lambda: False)
    monkeypatch.setattr(mem, "_pin_budget_mib", lambda: 1024)
    monkeypatch.setattr(te_read, "wanted", lambda _dev: True)
    monkeypatch.setattr(te_read, "CHUNK_BYTES", 64 << 10)
    monkeypatch.setattr(te_read, "CHUNKS", 4)
    monkeypatch.setattr(pinned_file_read, "_MIN_BYTES", 16 << 10)
    monkeypatch.setattr(pinned_file_read.PinnedFileReader, "reads_direct", lambda *_a: True)
    real_missing = pinned_file_read.PinnedFileReader._missing
    monkeypatch.setattr(pinned_file_read.PinnedFileReader, "_missing", lambda _s, _at, size: size)

    state = types.SimpleNamespace(
        real_missing = real_missing,
        reads = [],
        pinned_fallback = [],
        buffers = [],
        path = te_release.path,
    )

    def alloc_ring(size, fill = None):
        buf = torch.empty(size, dtype = torch.uint8)
        state.buffers.append(buf)
        return buf

    monkeypatch.setattr(mem, "registered_pinned_empty", alloc_ring)
    # on the tensor: the group hook holds ``_pin_or_pageable`` from its first install in this process
    monkeypatch.setattr(
        torch.Tensor,
        "pin_memory",
        lambda src: (state.pinned_fallback.append((int(src.data_ptr()), src.nbytes)) or src),
    )
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _src: False)

    for method in ("fill", "fill_direct"):
        real = getattr(pinned_file_read.PinnedFileReader, method)

        def _spy(
            self,
            room,
            src,
            _real = real,
            _m = method,
        ):
            done = _real(self, room, src)
            state.reads.append(
                (_m, int(src.data_ptr()), src.nbytes, done is not None and done is not False)
            )
            return done

        monkeypatch.setattr(pinned_file_read.PinnedFileReader, method, _spy)

    for var in (
        "UNSLOTH_DIFFUSION_PIN_FILE_READ",
        "UNSLOTH_H3_TE_READ_AHEAD",
        "UNSLOTH_H3_IMAGE_TE_TAIL_DROP",
        te.H3_TE_RESIDENT_ENV,
    ):
        monkeypatch.delenv(var, raising = False)

    def build_streamed(*, resident_mib: int = 2, cached_mib: int = 2):
        encoder = te.load_h3_quantized_text_encoder(
            "MiniMaxAI/MiniMax-H3",
            "int8",
            dtype = torch.bfloat16,
            local_base = str(te_release.root),
            local_files_only = True,
        )
        assert encoder is not None
        te.install_h3_te_read_capture(encoder)
        manager = diffusers.ComponentsManager()
        manager.add("text_encoder", encoder)
        manager.model_hooks = [
            types.SimpleNamespace(
                model = encoder,
                remove = lambda: None,
                hook = types.SimpleNamespace(other_hooks = []),
            )
        ]
        mode = te.stream_h3_text_encoder(manager, encoder, "cuda:0", pin = False)
        assert mode == "stream_lazy"
        monkeypatch.setattr(te, "_H3_TE_RESIDENT_MIN_MIB", 1)
        total_mib = 32 * 1024
        keep_mib = sh.encoder_resident_keep_mib(total_mib)
        if resident_mib > 0:
            copied = te.keep_h3_te_resident(
                encoder, host_ram = (total_mib, keep_mib + resident_mib, None)
            )
            assert copied > 0
        margin_mib = int(2.0e9) // (1 << 20) + 1
        avail_after_mib = margin_mib + cached_mib
        monkeypatch.setattr(sh, "host_ram_mib", lambda: (total_mib, avail_after_mib))
        getattr(te, "install_h3_te_read_ahead", lambda _encoder: None)(encoder)
        ahead = getattr(encoder.model, "_unsloth_te_read_ahead", None)
        if ahead is not None:
            ahead(encoder.model, ())
        return encoder, ahead and ahead.reader

    def build_reference():
        ref = te.load_h3_quantized_text_encoder(
            "MiniMaxAI/MiniMax-H3",
            "int8",
            dtype = torch.bfloat16,
            local_base = str(te_release.root),
            local_files_only = True,
        )
        assert ref is not None
        te.install_h3_te_read_capture(ref)
        return ref

    state.build_streamed = build_streamed
    state.build_reference = build_reference
    return state


def _mapped_ptrs_for_layer(layer, path: Path) -> set[int]:
    maps = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[-1] == str(path):
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            maps.append((lo, hi))
    ptrs = set()
    for t in (*layer.parameters(), *layer.buffers()):
        if t.nbytes >= (16 << 10):
            p = int(t.data_ptr())
            if any(lo <= p < hi for lo, hi in maps):
                ptrs.add(p)
    return ptrs


def _close(encoder):
    getattr(te, "close_h3_te_read_ahead", lambda _pipe: None)(
        types.SimpleNamespace(text_encoder = encoder)
    )


def _cached_pages(ptrs: set[int], path: Path) -> int:
    """How many whole pages of the mapped weights at ``ptrs`` (each DIM * DIM codes) the page cache holds."""
    import ctypes

    page, libc = mmap.PAGESIZE, ctypes.CDLL(None, use_errno = True)
    spans = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[-1] == str(path):
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            spans.extend((lo, p) for p in ptrs if lo <= p < hi)
    assert len(spans) >= len(ptrs)
    held = 0
    for _lo, ptr in spans:
        first, last = -(-ptr // page) * page, (ptr + DIM * DIM // 2) // page * page
        seen = (ctypes.c_ubyte * ((last - first) // page))()
        assert libc.mincore(ctypes.c_void_p(first), ctypes.c_size_t(last - first), seen) == 0
        held += sum(b & 1 for b in seen)
    return held


def _evict(encoder, path: Path) -> None:
    from core.inference.diffusion_minimax_h3_image import _file_page_dropper

    gc.collect()  # an earlier test's encoder still maps the file
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    drop = _file_page_dropper()
    for layer in encoder.model.language_model.layers[:LAYERS]:
        drop(layer)
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # the parts no layer maps
    os.close(fd)


def _reader_threads():
    return [t for t in threading.enumerate() if t.name.startswith("h3-encoder-read")]


def test_mapped_layers_are_read_from_the_file_and_the_states_stay_equal(env):
    ref = env.build_reference()
    encoder, reader = env.build_streamed()
    assert reader is not None
    per_layer = [
        _mapped_ptrs_for_layer(layer, env.path)
        for layer in encoder.model.language_model.layers[:LAYERS]
    ]
    mapped = set().union(*per_layer)
    assert len(mapped) > 100 and not per_layer[0]  # the first layers are in RAM
    for ids in ([1, 2, 3, 4, 3], [20, 21, 63]):
        assert torch.equal(_text_hidden(encoder, ids), _text_hidden(ref, ids))
    assert torch.equal(_image_hidden(encoder), _image_hidden(ref))
    assert mapped.isdisjoint(ptr for ptr, _size in env.pinned_fallback)
    assert len(env.buffers) == 1
    assert {way for way, _ptr, _size, _done in env.reads} == {"fill_direct"}
    _close(encoder)


def test_a_radeon_card_reads_ahead_too(env, monkeypatch):
    """An RX 9060 XT in a 32 GB PC wrote 7 to 9 GB to swap per new prompt while the page cache took the encoder."""
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(mem, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(video_minimax_h3_residency, "_small_radeon_pc", lambda: True)
    empty, pinned = torch.empty, []

    def on_a_card(
        *size,
        pin_memory = False,
        **kwargs,
    ):
        pinned.extend(size if pin_memory else ())
        return empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", on_a_card)
    ref = env.build_reference()
    encoder, reader = env.build_streamed()
    assert reader is not None
    assert torch.equal(_text_hidden(encoder, [1, 3, 5]), _text_hidden(ref, [1, 3, 5]))
    assert env.reads and all(done for _way, _ptr, _size, done in env.reads)
    # its own page-locked memory, not the NVIDIA way of registering it
    assert pinned == [te_read._ring_bytes()] and not env.buffers
    _close(encoder)


def test_a_prompt_leaves_the_page_cache_to_the_denoiser(env, monkeypatch):
    """With 32 GB of RAM some denoiser blocks are not pinned: each step reads those the page cache lost."""
    encoder, _reader = env.build_streamed()
    monkeypatch.setattr(pinned_file_read.PinnedFileReader, "_missing", env.real_missing)
    mapped = set().union(
        *(
            _mapped_ptrs_for_layer(layer, env.path)
            for layer in encoder.model.language_model.layers[:LAYERS]
        )
    )
    whole = _cached_pages(mapped, env.path)  # just written
    _evict(encoder, env.path)
    # a large folio stays while a neighbour outside the layers is mapped; tmpfs keeps them all
    few = whole // 4
    if _cached_pages(mapped, env.path) > few:
        pytest.skip("this file system keeps its pages")
    _text_hidden(encoder, [1, 2, 3, 4])
    left = _cached_pages(mapped, env.path)
    _close(encoder)
    assert left <= few, f"{left} of {whole} pages"


def test_without_direct_reads_nothing_changes(env, monkeypatch):
    """A network disk or an encrypted folder: the layers stay in the page cache as far as it holds them."""
    monkeypatch.setattr(pinned_file_read.PinnedFileReader, "reads_direct", lambda *_a: False)
    ref = env.build_reference()
    encoder, reader = env.build_streamed()
    assert reader is None
    layers = encoder.model.language_model.layers[:LAYERS]
    mapped = set().union(*(_mapped_ptrs_for_layer(layer, env.path) for layer in layers))
    whole = _cached_pages(mapped, env.path)
    assert torch.equal(_text_hidden(encoder, [2, 3, 5]), _text_hidden(ref, [2, 3, 5]))
    assert env.reads == [] and not _reader_threads()
    assert _cached_pages(mapped, env.path) >= whole * 0.9


def test_many_prompts_keep_the_same_number_of_files_open(env):
    """Each prompt reads with new threads, each thread opens the file for itself: 1024 are allowed on most PCs."""
    encoder, _reader = env.build_streamed()

    def handles():
        found = 0
        for fd in os.listdir("/proc/self/fd"):
            with contextlib.suppress(OSError):
                found += os.readlink(f"/proc/self/fd/{fd}") == str(env.path)
        return found

    _text_hidden(encoder, [1, 2, 3])
    after_one = handles()
    for prompt in range(6):
        _text_hidden(encoder, [prompt + 1, 2, 3])
    assert handles() <= after_one + te_read.READERS
    _close(encoder)
    assert handles() == 0


def test_a_pc_whose_pins_took_the_ram_reads_ahead_too(env, monkeypatch):
    """The denoiser's pins stop where the budget is used up, so on a 32 GB PC little or nothing is left of it."""
    monkeypatch.setattr(mem, "_pin_budget_mib", lambda: 0)
    encoder, reader = env.build_streamed()
    assert reader is not None
    _text_hidden(encoder, [1, 2, 3])
    assert env.reads
    _close(encoder)


def test_the_next_layer_is_read_while_one_runs(env):
    encoder, _reader = env.build_streamed()
    layers = encoder.model.language_model.layers[:LAYERS]
    per_layer = [_mapped_ptrs_for_layer(layer, env.path) for layer in layers]
    first = next(i for i, ptrs in enumerate(per_layer) if ptrs)
    seen = []

    def wait(*_args):
        for _ in range(500):
            if any(ptr in per_layer[first + 1] for _way, ptr, _size, _done in list(env.reads)):
                seen.append(True)
                return
            threading.Event().wait(0.01)

    layers[first].register_forward_hook(wait)
    _text_hidden(encoder, [1, 2, 3, 4])
    assert seen
    _close(encoder)


def test_layers_that_move_between_two_prompts_are_followed(env, monkeypatch):
    ref = env.build_reference()
    encoder, before = env.build_streamed(resident_mib = 3)
    ahead = getattr(encoder.model, te._TE_READ_AHEAD_ATTR)
    pace = before._readers[1].pace
    layers = encoder.model.language_model.layers[:LAYERS]

    def mapped():
        return set().union(*(_mapped_ptrs_for_layer(layer, env.path) for layer in layers))

    held = mapped()
    assert te.yield_h3_te_resident(encoder, 2 << 20) > 0
    assert mapped() > held
    env.pinned_fallback.clear()
    assert torch.equal(_text_hidden(encoder, [7, 8, 11]), _text_hidden(ref, [7, 8, 11]))
    assert mapped().isdisjoint(ptr for ptr, _size in env.pinned_fallback)
    assert ahead.reader is not before and ahead.reader._readers[1].pace is pace

    # as many weights in RAM as before, but other ones
    undo = getattr(encoder.model, te._TE_RESIDENT_UNDO_ATTR)
    entries = [e for e in te._streamed_host_tensors(encoder.model) if e[2].nbytes >= DIM * DIM]
    in_ram = {id(e[3]) for e in undo}
    count, reader = len(undo), ahead.reader
    last = [e for e in entries if id(e[2]) not in in_ram][-1]
    te.yield_h3_te_resident(encoder, 1)
    te._copy_host_tensors_([last], undo = undo)
    assert len(undo) == count
    assert torch.equal(_text_hidden(encoder, [9, 8, 11]), _text_hidden(ref, [9, 8, 11]))
    assert ahead.reader is not reader

    total = 32 * 1024
    monkeypatch.setattr(
        sh, "host_ram_mib", lambda keep_mib = 0: (total, sh.encoder_resident_keep_mib(total) + 4)
    )
    assert te.top_up_h3_te_resident(encoder) > 0
    assert torch.equal(_text_hidden(encoder, [3, 12, 15]), _text_hidden(ref, [3, 12, 15]))
    _close(encoder)


def test_stop_then_another_prompt_then_unload(env):
    ref = env.build_reference()
    encoder, reader = env.build_streamed(resident_mib = 1)
    assert reader is not None
    del reader
    calls = []

    def cancel():
        calls.append(1)
        if len(calls) == 12:
            raise RuntimeError("Stopped by user")

    pipe = types.SimpleNamespace(text_encoder = encoder)
    with pytest.raises(RuntimeError, match = "Stopped"):
        with te.h3_te_stop_scope(pipe, cancel):
            _text_hidden(encoder, [1, 2, 3, 4])
    assert torch.equal(_text_hidden(encoder, [4, 5, 6]), _text_hidden(ref, [4, 5, 6]))

    ring = weakref.ref(env.buffers.pop())
    _close(encoder)
    gc.collect()
    assert not _reader_threads() and ring() is None


@pytest.mark.parametrize("why", ["switch", "all_cached", "all_resident", "other_radeon", "wsl2"])
def test_everywhere_else_the_layers_are_copied_as_before(env, monkeypatch, why):
    room = {}
    if why == "switch":
        monkeypatch.setenv(te.H3_TE_READ_AHEAD_ENV, "0")
    elif why == "all_cached":
        room["cached_mib"] = 512
    elif why == "all_resident":
        room["resident_mib"] = 512
    elif why == "other_radeon":  # RX 7000, a 32 GB card or a PC with more RAM
        monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda _torch: True)
    elif why == "wsl2":
        monkeypatch.setattr(te_read, "wanted", lambda _device: False)
    ref = env.build_reference()
    encoder, reader = env.build_streamed(**room)
    assert reader is None
    assert torch.equal(_text_hidden(encoder, [1, 3, 5]), _text_hidden(ref, [1, 3, 5]))
    assert env.reads == [] and not _reader_threads()


def test_the_load_installs_it_last_and_the_unload_closes_it():
    source = (_BACKEND / "core" / "inference" / "video.py").read_text(encoding = "utf-8")
    lazy = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and ast.unparse(node.test) == "te_streamed == 'stream_lazy'"
    ]
    assert any(
        0 < body.find("keep_h3_te_resident(") < body.find("install_h3_te_read_ahead(")
        for body in lazy
    )
    assert source.index("close_h3_te_read_ahead(getattr(state") < source.index(
        "stop_background_pins(getattr(state"
    )


def test_waiting_prompts_share_the_pass_that_reads_from_the_file(env, monkeypatch):
    """The queue's prompts beside the read-ahead: every mapped weight is read once, and all states stay those of the RAM copy."""
    from core.inference import diffusion_minimax_h3_image as image
    from core.inference import video_minimax_h3_shared_encode as shared

    prompts = {"one": [1, 2, 3, 4, 3], "two": [20, 21, 63], "three": [5, 6, 5, 30]}
    monkeypatch.setattr(shared, "_queued", lambda: ["two", "three"])
    monkeypatch.setattr(
        image,
        "qwen3vl_hidden_state",
        lambda encoder, _processor, ids, _vision, **_kw: _text_hidden(encoder, ids),
    )
    ref = env.build_reference()
    encoder, reader = env.build_streamed()
    assert reader is not None
    mapped = set()
    for layer in encoder.model.language_model.layers[:LAYERS]:
        mapped |= _mapped_ptrs_for_layer(layer, env.path)
    first = _text_hidden(encoder, [9])  # records the prefetch order
    assert torch.equal(first, _text_hidden(ref, [9]))

    env.reads.clear()
    together = shared._QueuedPrompts(
        lambda text, **_kw: {"input_ids": prompts[text]}, lambda _ids: False
    )
    kept = {}
    with torch.inference_mode(), together.beside(encoder, None, LAYERS, torch.device("cpu")):
        assert [peer.prompt for peer in together.peers] == ["two", "three"]
        own = _text_hidden(encoder, prompts["one"])
    peers = {tuple(peer.ids): peer.prompt for peer in together.peers}
    together.keep(
        torch.device("cpu"),
        torch.bfloat16,
        lambda ids, embeds: kept.setdefault(peers[tuple(ids)], embeds.clone()) is not None,
    )
    assert torch.equal(own, _text_hidden(ref, prompts["one"]))
    for name in ("two", "three"):
        assert torch.equal(kept[name], _text_hidden(ref, prompts[name]))
    starts = [ptr for _m, ptr, _size, ok in env.reads if ok and ptr in mapped]
    assert len(starts) > 100 and len(starts) == len(set(starts)), "one read per weight"
    assert torch.equal(_text_hidden(encoder, prompts["two"]), kept["two"])
    _close(encoder)
