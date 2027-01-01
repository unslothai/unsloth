# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
pytest.importorskip("peft")
pytest.importorskip("diffusers")

from safetensors.torch import load_file, save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.inference.diffusion as diff  # noqa: E402
import core.inference.diffusion_lora as dl  # noqa: E402
from core.inference import diffusion_lora_files as lf  # noqa: E402
from core.inference import diffusion_lora_memory as lora_memory  # noqa: E402
from core.inference import diffusion_lora_quant_merge as qm  # noqa: E402
from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402
from core.inference import page_read_ahead  # noqa: E402
from test_diffusion_lora_slot import LAYERS, _apply, _flux, _load, _picture, files  # noqa: E402, F401


def _replace(
    folder,
    name,
    by,
    how = "rename",
):
    path = folder / f"{name}.safetensors"
    then = path.stat().st_mtime_ns
    data = (folder / f"{by}.safetensors").read_bytes()
    if how == "rename":
        new = folder / "new.tmp"
        new.write_bytes(data)
        os.replace(new, path)
    else:
        path.write_bytes(data)
    os.utime(path, ns = (then + 10**9, then + 10**9))
    return path


@pytest.fixture
def reads(monkeypatch):
    seen, real = [], lf.load_adapter

    def load_adapter(pipe, path, name, family):
        seen.append(Path(path).stem)
        return real(pipe, path, name, family)

    monkeypatch.setattr(lf, "load_adapter", load_adapter)
    return seen


def _plain():
    return types.SimpleNamespace(
        pipe = _flux(),
        kind = "pipeline",
        transformer_quant = None,
        family = types.SimpleNamespace(name = "flux.1"),
        hf_token = None,
        cuda_graphs = (),
        offload_policy = diff.OFFLOAD_NONE,
    )


def _baked(loras):
    state = _load(loras)
    diff._record_lora_files(state.pipe, state.pipe._unsloth_loras)
    return state


def _merged(loras):
    state = _plain()
    pipe = state.pipe
    baked = diff.DiffusionBackend._resolve_lora_set(loras, family = "flux.1", hf_token = None)
    diff._record_lora_files(pipe, baked)
    for name, path, _w in baked:
        lf.load_adapter(pipe, path, name, "flux.1")
    lf.set_adapter_weights(pipe, [b[0] for b in baked], [b[2] for b in baked])
    pipe._unsloth_loras = baked
    pipe._unsloth_loras_baked = pipe._unsloth_quant_file_loras_baked = True
    diff._record_baked_lora_specs(pipe, loras)
    assert qm.merge(pipe, [pipe.transformer], {b[0]: b[2] for b in baked}, "cpu")
    return state


@pytest.fixture
def room(monkeypatch):
    from core.inference import diffusion_memory
    monkeypatch.setattr(diffusion_memory, "_available_system_memory_mib", lambda: 1 << 20)
    monkeypatch.setattr(diffusion_memory, "_cgroup_memory_limit_mib", lambda: None)


def _start(kind, loras):
    if kind == "attached":
        state = _plain()
        _apply(state, loras)
        return state
    return {"baked": _baked, "merged": _merged}[kind](loras)


KINDS = ("attached", "baked", "merged")


@pytest.mark.parametrize("how", ["rename", "written over"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_new_file_draws_as_if_it_was_loaded_first(files, room, reads, kind, how):
    loras = [("one", 0.8), ("three", 0.5)]
    state = _start(kind, loras)
    first = _picture(state)
    held = len(reads)
    _apply(state, loras)
    assert torch.equal(_picture(state), first)
    assert len(reads) == held, "an unchanged file is not read again"

    _replace(files, "one", "two", how)
    _apply(state, loras)
    new = _picture(state)
    assert not torch.equal(new, first)
    assert torch.equal(new, _picture(_start(kind, loras)))
    assert diff._active_lora_pairs(state.pipe) == loras

    held = len(reads)
    _apply(state, loras)
    assert torch.equal(_picture(state), new)
    assert len(reads) == held


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_replaced_while_the_lora_is_off_or_moves(files, room, kind):
    state = _start(kind, [("one", 1.0)])
    _apply(state, [])
    _replace(files, "one", "two")
    _apply(state, [("one", 1.0)])
    assert torch.equal(_picture(state), _picture(_start(kind, [("one", 1.0)])))
    _replace(files, "one", "three")
    _apply(state, [("one", 0.4)])
    assert torch.equal(_picture(state), _picture(_start(kind, [("one", 0.4)])))


@pytest.mark.parametrize("kind", KINDS)
def test_a_half_written_file_keeps_the_old_weights_and_says_so(files, room, kind):
    loras = [("one", 1.0)]
    state = _start(kind, loras)
    first = _picture(state)
    path = _replace(files, "one", "two")
    whole = path.read_bytes()
    for part in (0, 5, 300, len(whole) - 1):
        path.write_bytes(whole[:part])
        with pytest.raises(dl.LoraSelectionError, match = "one changed and is incomplete"):
            _apply(state, loras)
        assert torch.equal(_picture(state), first)
    path.write_bytes(whole)
    _apply(state, loras)
    assert torch.equal(_picture(state), _picture(_start(kind, loras)))


@pytest.mark.parametrize("kind", KINDS)
def test_a_file_written_while_it_is_read_gives_no_picture(files, room, monkeypatch, kind):
    loras = [("one", 1.0)]
    state = _start(kind, loras)
    _replace(files, "one", "two")
    real, times = lf.load_adapter, []

    def load_adapter(pipe, path, name, family):
        real(pipe, path, name, family)
        if not times:
            _replace(files, "one", "three")
        times.append(name)

    monkeypatch.setattr(lf, "load_adapter", load_adapter)
    with pytest.raises(dl.LoraSelectionError, match = "Generate again"):
        _apply(state, loras)
    _apply(state, loras)
    assert torch.equal(_picture(state), _picture(_start(kind, loras)))


def test_a_file_that_was_only_touched_or_is_gone(files):
    state = _start("attached", [("one", 1.0)])
    first = _picture(state)
    path = files / "one.safetensors"
    os.utime(path, ns = (1, 1))
    _apply(state, [("one", 1.0)])
    assert torch.equal(_picture(state), first)
    path.unlink()
    _apply(state, [("one", 1.0)])
    assert torch.equal(_picture(state), first)


def test_a_new_file_that_does_not_fit_a_quantized_build_asks_for_the_reload(files):
    state = _baked([("one", 1.0)])
    first = _picture(state)
    _replace(files, "one", "high")
    for _ in range(2):
        with pytest.raises(dl.LoraReloadRequiredError, match = "file of the LoRA one changed"):
            _apply(state, [("one", 1.0)])
        assert torch.equal(_picture(state), first)


def test_minimax_h3_image_asks_for_the_reload(files):
    path = str(files / "one.safetensors")
    pipe = types.SimpleNamespace(_unsloth_loras = (("one", path, 1.0),))
    diff._record_lora_files(pipe, pipe._unsloth_loras)
    state = types.SimpleNamespace(
        pipe = pipe, family = types.SimpleNamespace(name = "minimax-h3-image"), hf_token = None
    )
    _apply(state, [("one", 1.0)])
    _replace(files, "one", "two")
    with pytest.raises(dl.LoraReloadRequiredError, match = "file of the LoRA one changed"):
        _apply(state, [("one", 1.0)])


def test_every_load_that_bakes_loras_notes_their_files():
    source = Path(diff.__file__).read_text(encoding = "utf-8")
    parts = source.split("pipe._unsloth_loras_baked = True")
    assert len(parts) == 5
    for part in parts[:-1]:
        assert "_record_lora_files(pipe, baked)" in part[-1800:] or "lora_sigs)" in part[-1800:]


def test_saved_text_encodings_and_the_measured_room_belong_to_one_file(files):
    pipe = types.SimpleNamespace(_unsloth_loras = (("one", str(files / "one.safetensors"), 1.0),))
    diff._record_lora_files(pipe, pipe._unsloth_loras)
    old = prompt_cache._lora_state(pipe), lora_memory.lora_signature(pipe)
    assert old == (prompt_cache._lora_state(pipe), lora_memory.lora_signature(pipe))
    _replace(files, "one", "two")
    diff._record_lora_files(pipe, pipe._unsloth_loras)
    new = prompt_cache._lora_state(pipe), lora_memory.lora_signature(pipe)
    assert None not in old and old[0] != new[0] and old[1] != new[1]


def test_an_adapter_in_ram_does_not_follow_its_file(files):
    path = files / "one.safetensors"
    for name in ("one", "two"):
        file = files / f"{name}.safetensors"
        half = {k: v.to(torch.bfloat16) for k, v in load_file(str(file)).items()}
        save_file({k: v.clone() for k, v in half.items()}, str(file))
    net = _flux()
    net.transformer.to(torch.bfloat16)
    lf.load_adapter(net, str(path), "one", "flux.1")
    raw = lf.read_lora_file(str(path))
    held = {n: p for n, p in net.transformer.named_parameters() if "lora_" in n}
    alphas = {
        n: m.lora_alpha["one"]
        for n, m in net.transformer.named_modules()
        if hasattr(m, "lora_alpha")
    }
    strengths = {n: float(alpha) for n, alpha in alphas.items()}
    before = (
        {n: p.detach().clone() for n, p in held.items()},
        {k: v.clone() for k, v in raw.items()},
    )
    assert len(held) == 2 * len(LAYERS)
    _replace(files, "one", "two", "written over")
    assert all(torch.equal(held[n], before[0][n]) for n in held)
    assert {n: float(alpha) for n, alpha in alphas.items()} == strengths
    assert all(torch.equal(raw[k], before[1][k]) for k in raw)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc")
@pytest.mark.parametrize("kind", ["released", "own file", "own link", "network drive"])
def test_a_released_lora_takes_no_ram_of_its_own(tmp_path, monkeypatch, kind):
    from safetensors.torch import save_file

    def own_mib():
        status = Path("/proc/self/status").read_text(encoding = "utf-8")
        return int(status.split("RssAnon:")[1].split()[0]) / 1024

    repo = tmp_path / "models--Lightricks--LTX-2.5"
    blob = repo / "blobs" / "deadbeef"
    path = repo / "snapshots" / ("a" * 40) / "loras" / "style.safetensors"
    for folder in (blob.parent, path.parent):
        folder.mkdir(parents = True)
    own = kind == "own file"
    save_file({"w": torch.ones(64, 1 << 20, dtype = torch.bfloat16)}, path if own else blob)
    if not own:
        path.symlink_to(blob)
    if kind == "own link":
        path = tmp_path / "mine.safetensors"
        path.symlink_to(blob)
    drive = ("server:/hub", "nfs4") if kind == "network drive" else ("/dev/sda1", "ext4")
    monkeypatch.setattr(page_read_ahead, "_linux_mount", lambda _path: drive)
    before = own_mib()
    state = lf.read_lora_file(str(path))
    assert int(state["w"][:, ::1024].sum()) == 64 * 1024
    assert (own_mib() - before < 32) is (kind == "released")


@pytest.mark.parametrize(
    "fstype, network",
    [("apfs", False), ("exfat", False), ("smbfs", True), ("nfs", True), ("macfuse", True)],
)
def test_a_mac_tells_a_network_drive_from_its_own(monkeypatch, fstype, network):
    psutil = pytest.importorskip("psutil")
    mount = types.SimpleNamespace
    mounts = [
        mount(mountpoint = "/", fstype = "apfs"),
        mount(mountpoint = "/Volumes/hub", fstype = fstype),
        mount(mountpoint = "/Volumes/hub2", fstype = "smbfs"),
    ]
    monkeypatch.setattr(page_read_ahead.sys, "platform", "darwin")
    monkeypatch.setattr(psutil, "disk_partitions", lambda all: mounts)
    assert page_read_ahead.on_network_drive("/Volumes/hub/blobs/deadbeef") is network
    assert page_read_ahead.on_network_drive("/Users/me/blobs/deadbeef") is False


@pytest.mark.skipif(sys.platform != "darwin", reason = "asks macOS for its mounts")
def test_a_mac_reads_a_released_lora_in_place(tmp_path):
    repo = tmp_path / "models--Lightricks--LTX-2.5"
    blob, path = repo / "blobs" / "deadbeef", repo / "snapshots" / "abc" / "style.safetensors"
    for folder in (blob.parent, path.parent):
        folder.mkdir(parents = True)
    save_file({"w": torch.ones(4)}, blob)
    path.symlink_to(blob)
    assert lf._stays_as_it_is(str(path)) and not lf._stays_as_it_is(str(tmp_path / "own"))
    assert torch.equal(lf.read_lora_file(str(path))["w"], torch.ones(4))
