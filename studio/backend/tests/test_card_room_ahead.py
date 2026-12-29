# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Radeon that shares the PC's memory (Windows): the card's memory for a model is taken while its pipeline is built."""

import json
import os
import struct
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

import core.inference.card_room_ahead as cr  # noqa: E402
import core.inference.diffusion_fast_load as fl  # noqa: E402
import core.inference.diffusion_memory as dm  # noqa: E402
import core.inference.safetensors_pread as sp  # noqa: E402

BLOCK = 4 << 20


def _file(path, tensors):
    header, at = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, size) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [size], "data_offsets": [at, at + size]}
        at += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return str(path)


@pytest.fixture
def radeon(monkeypatch):
    """The Windows shared-memory Radeon route on the CPU; returns every block size that was taken."""
    taken, real = [], torch.empty

    def empty(*size, **kw):
        if kw.get("dtype") is torch.uint8 and size == (cr._BLOCK_BYTES,):
            taken.append(kw.get("device"))
            kw["device"] = "cpu"
        return real(*size, **kw)

    monkeypatch.setattr(cr, "_BLOCK_BYTES", BLOCK)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(fl, "_windows_rocm_igpu_ring", lambda device: True)
    monkeypatch.setattr(fl, "_host_room_for", lambda n, *_device: (True, ""))
    monkeypatch.delenv(cr.ENV, raising = False)
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    yield types.SimpleNamespace(taken = taken, emptied = emptied)
    cr.hand_over()


def _wait():
    cr._room.thread.join(20)


def test_weight_bytes_counts_what_a_16_bit_load_puts_on_the_card(tmp_path):
    path = _file(
        tmp_path / "a.safetensors",
        {
            "int8": ("I8", 3 << 20),
            "bf16": ("BF16", 2 << 20),
            "fp32": ("F32", 8 << 20),
            "s": ("F32", 64),
        },
    )
    assert cr.weight_bytes([path, str(tmp_path / "old.pt")]) == (3 + 2 + 4) << 20


def test_the_room_is_taken_in_blocks_and_never_more_than_the_weights(tmp_path, radeon):
    path = _file(tmp_path / "a.safetensors", {"w": ("I8", 3 * BLOCK + (1 << 20))})
    assert cr.start([path], "cuda:0") is True
    _wait()
    assert radeon.taken == ["cuda:0"] * 3
    assert cr.held_bytes() == 3 * BLOCK
    assert cr.hand_over() == 3 * BLOCK
    assert cr.held_bytes() == 0 and cr.hand_over() == 0
    assert not radeon.emptied  # the upload that follows uses it


def test_a_small_model_a_full_pc_and_the_switch_take_nothing(tmp_path, radeon, monkeypatch):
    small = _file(tmp_path / "s.safetensors", {"w": ("I8", BLOCK)})
    assert cr.start([small], "cuda:0") is False
    path = _file(tmp_path / "a.safetensors", {"w": ("I8", 4 * BLOCK)})
    asked = []
    monkeypatch.setattr(
        fl, "_host_room_for", lambda n, *_device: (asked.append(n), (False, "full"))[1]
    )
    assert cr.start([path], "cuda:0") is False
    assert asked == [8 * BLOCK]
    monkeypatch.setattr(fl, "_host_room_for", lambda n, *_device: (True, ""))
    monkeypatch.setenv(cr.ENV, "0")
    assert cr.start([path], "cuda:0") is False
    monkeypatch.delenv(cr.ENV)
    monkeypatch.setattr(fl, "_windows_rocm_igpu_ring", lambda device: False)
    assert cr.start([path], "cuda:0") is False
    assert cr.start([str(tmp_path / "gone.safetensors")], "cuda:0") is False
    assert not radeon.taken


def test_a_stopped_load_gives_the_room_back(tmp_path, radeon):
    path = _file(tmp_path / "a.safetensors", {"w": ("I8", 3 * BLOCK)})
    cr.start([path], "cuda:0")
    _wait()
    cr.drop()
    assert cr.held_bytes() == 0 and radeon.emptied == [1]
    cr.drop()
    assert radeon.emptied == [1]


def test_a_card_that_runs_out_keeps_what_it_got(tmp_path, radeon, monkeypatch):
    real = torch.empty

    def full(*size, **kw):
        if size == (BLOCK,) and len(radeon.taken) >= 2:
            raise RuntimeError("out of memory")
        return real(*size, **kw)

    monkeypatch.setattr(torch, "empty", full)
    path = _file(tmp_path / "a.safetensors", {"w": ("I8", 4 * BLOCK)})
    assert cr.start([path], "cuda:0") is True
    _wait()
    assert cr.hand_over() == 2 * BLOCK


def test_memory_readings_of_the_same_load_do_not_change(monkeypatch):
    import utils.hardware as hw

    free, total = 20 << 30, 64 << 30
    monkeypatch.setattr(hw, "trusted_mem_get_info", lambda *a: (free, total))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *_: types.SimpleNamespace(is_integrated = False)
    )
    before = dm._cuda_memory_reading("rocm")[0]
    pressure = sp.pressure_decision(10 << 30, (40 << 30, 64 << 30))
    monkeypatch.setattr(cr, "held_bytes", lambda: 13 << 30)
    free -= 13 << 30
    assert dm._cuda_memory_reading("rocm")[0] == before
    assert sp.pressure_decision(10 << 30, (27 << 30, 64 << 30)) == pressure


def test_the_prefetch_takes_the_room_for_a_resident_hosted_denoiser_only(tmp_path, monkeypatch):
    import core.inference.diffusion_denoiser_prequant as dp
    import core.inference.diffusion_prequant as pq

    ckpt, te = tmp_path / "Z-INT8-ConvRot.safetensors", str(tmp_path / "te.safetensors")
    ckpt.write_bytes(b"q")
    source = types.SimpleNamespace(kind = "repo")
    monkeypatch.setattr(dp, "denoiser_prequant_source", lambda *a, **k: source)
    monkeypatch.setattr(pq, "cached_checkpoint_path", lambda *a, **k: str(ckpt))
    monkeypatch.setattr(fl, "start_prefetch", lambda paths, logger = None: None)
    calls = []
    monkeypatch.setattr(
        cr, "start", lambda paths, device, logger = None: calls.append((paths, device))
    )
    target = types.SimpleNamespace(device = "cpu", torch_device = "cuda:0")
    fl.start_load_prefetch(object(), None, prequant_scheme = "int8", target = target)
    fl.start_load_prefetch(object(), None, target = target, resident_with = (te,))
    assert not calls
    fl.start_load_prefetch(
        object(), None, prequant_scheme = "int8", target = target, resident_with = (te,)
    )
    assert calls == [([str(ckpt), te], "cuda:0")]


def test_a_radeon_prefetch_names_the_hosted_file_and_not_the_dense_shards(tmp_path, monkeypatch):
    """Z-Image-Turbo on gfx1151: the load read the INT8 file, the page's list held 24.6 GB of 16-bit shards."""
    import core.inference.diffusion_denoiser_prequant as dp
    import core.inference.diffusion_prequant as pq
    import core.inference.diffusion_transformer_quant as tq

    snap = tmp_path / "snap"
    (snap / "transformer").mkdir(parents = True)
    (snap / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"d")
    (snap / "model_index.json").write_text(json.dumps({"transformer": ["diffusers", "T"]}))
    ckpt = tmp_path / "Z-INT8-ConvRot.safetensors"
    ckpt.write_bytes(b"q")

    def source(fam, scheme, **kw):
        return (
            pq.PrequantSource(kind = "repo", location = "o/r", filename = ckpt.name)
            if (pq._NATIVE_CONVROT_READ.get())
            else None
        )

    monkeypatch.setattr(dp, "denoiser_prequant_source", source)
    monkeypatch.setattr(pq, "cached_checkpoint_path", lambda source, cache_dir = None: str(ckpt))
    monkeypatch.setattr(tq, "dense_transformer_supported", lambda target: False)
    seen = []
    monkeypatch.setattr(fl, "start_prefetch", lambda paths, logger = None: seen.extend(paths))
    fl.start_load_prefetch(
        object(),
        str(snap),
        base_local_dir = str(snap),
        prequant_scheme = "int8",
        target = types.SimpleNamespace(device = "cuda", torch_device = "cuda:0"),
    )
    assert [os.path.basename(p) for p in seen] == [ckpt.name]


def test_the_upload_takes_over_the_room_and_drops_the_rest(radeon, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    import core.inference.host_pinning as hp
    import core.inference.mapped_file_read as mf

    monkeypatch.setattr(hp, "host_pinning_allowed", lambda device = None: False)
    monkeypatch.setattr(mf, "mapped_file_reader", lambda sources: None)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 1)
    order = []
    monkeypatch.setattr(cr, "hand_over", lambda: (order.append("room"), 5)[1])
    monkeypatch.setattr(fl, "_host_room_for", lambda n, *_device: (order.append(n), (True, ""))[1])
    monkeypatch.setattr(
        fl,
        "_ring_copy",
        lambda sources, *a: (order.append("copy"), [s.clone() for s in sources])[1],
    )
    module = torch.nn.Linear(1024, 1024, bias = False)
    size = module.weight.numel() * 4
    with fl.fast_upload([module], "cuda") as staged:
        assert staged == 1
    assert order == ["room", size - 5, "copy"]
    assert radeon.emptied == [1]


def test_a_stock_copy_gives_back_what_it_did_not_use(radeon, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    import core.inference.host_pinning as hp

    monkeypatch.setattr(hp, "host_pinning_allowed", lambda device = None: False)
    monkeypatch.setattr(fl, "_host_room_for", lambda n, *_device: (False, "full"))
    monkeypatch.setattr(cr, "hand_over", lambda: 5)
    with fl.fast_upload([torch.nn.Linear(1024, 1024, bias = False)], "cuda") as staged:
        assert staged == 0 and not radeon.emptied
    assert radeon.emptied == [1]
