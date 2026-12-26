# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cancel during a load stops the pin loops between two layers. Real diffusers offload groups on the CPU: only the
CUDA stream, the page locking and the memory readings are stand-ins."""

from __future__ import annotations

import contextvars
import gc
import inspect
import threading
import types
import weakref

import pytest
import torch

from core.inference import diffusion_load_stop as stop
from core.inference import diffusion_memory as dm
from core.inference import diffusion_offload_prefetch as op
from core.inference import diffusion_pinned_arena as arena

go = pytest.importorskip("diffusers.hooks.group_offloading")

LAYERS = 6


class _Cancelled(RuntimeError):
    pass


class _Net(torch.nn.Module):
    def __init__(self, layers: int = LAYERS) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(layers))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class _Load:
    """A running load: ``cancel_at`` copies in, somebody cancels it."""

    def __init__(self) -> None:
        self.copied: list = []
        self.slabs: list = []
        self.cancel_at = None
        self.cancelled = False

    def check(self) -> None:
        if self.cancelled:
            raise _Cancelled("cancelled")

    def cancel_after(self, copies) -> None:
        self.copied.clear()
        self.cancel_at, self.cancelled = copies, copies == 0


@pytest.fixture
def load(monkeypatch):
    monkeypatch.delenv(stop.LOAD_STOP_ENV, raising = False)
    running = _Load()
    dm.install_group_offload_buffer_restore()  # permanent, so the arena's own hook is compared with what stays
    copy_group = go.ModuleGroup._init_cpu_param_dict

    def counted(group):
        host = copy_group(group)
        if group.stream is not None and not group.low_cpu_mem_usage and host:
            running.copied.append(len(host))
            if len(running.copied) == running.cancel_at:
                running.cancelled = True
        return host

    def slab(nbytes):
        block = torch.empty(nbytes, dtype = torch.uint8)
        running.slabs.append(weakref.ref(block))
        return block

    monkeypatch.setattr(go.ModuleGroup, "_init_cpu_param_dict", counted)
    monkeypatch.setattr(arena, "_alloc_slab", slab)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor.clone())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: object())
    monkeypatch.setattr(op, "_list_stream_refusal", lambda device: None)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *a, **k: 1 << 20)
    return running


def _freed(running) -> bool:
    gc.collect()
    return bool(running.slabs) and all(ref() is None for ref in running.slabs)


def _hooked(net) -> bool:
    return any(m._forward_pre_hooks or m._forward_hooks for m in net.modules())


@pytest.mark.parametrize("copies", [0, 1, LAYERS - 1, LAYERS])
def test_a_layer_list_stops_at_the_next_layer(load, copies):
    net = _Net()
    hook = go.ModuleGroup.__dict__["_to_cpu"]
    load.cancel_after(copies)
    with stop.load_stop_scope(load.check), pytest.raises(_Cancelled):
        op.stream_module_list(net, net.blocks, "cuda", 0)
    assert len(load.copied) == copies
    assert go.ModuleGroup.__dict__["_to_cpu"] is hook
    assert not _hooked(net)
    want = [p.detach().clone() for p in net.parameters()]
    # the next load at once, over the same modules
    load.cancel_after(None)
    with stop.load_stop_scope(load.check):
        streamer = op.stream_module_list(net, net.blocks, "cuda", 0)
    assert streamer.streamed == LAYERS and len(load.copied) == LAYERS
    assert all(torch.equal(a, b) for a, b in zip(want, net.parameters()))
    streamer.remove()
    del streamer, net
    assert _freed(load)


def test_a_failure_that_is_no_cancel_still_falls_back(load, monkeypatch):
    net = _Net()

    def no_room(tensor):
        raise MemoryError("no room")

    monkeypatch.setattr(op, "GroupPrefetcher", lambda *a, **k: no_room(None))
    with stop.load_stop_scope(load.check):
        assert op.stream_module_list(net, net.blocks, "cuda", 0) is None
    assert len(load.copied) == LAYERS and not _hooked(net)


def _pipe():
    net, encoder = _Net(), _Net()
    return types.SimpleNamespace(
        transformer = net,
        text_encoder = encoder,
        components = {"transformer": net, "text_encoder": encoder},
    )


@pytest.mark.parametrize(
    "off, copies, total",
    [
        (False, 1, 1),
        (False, LAYERS, LAYERS),  # the last denoiser block: the encoder never starts
        (False, LAYERS + 1, LAYERS + 1),  # its first layer
        (True, 1, 2 * LAYERS),  # as before: every layer of both
    ],
)
def test_the_streamed_tier_of_every_family_stops(load, monkeypatch, off, copies, total):
    if off:
        monkeypatch.setenv(stop.LOAD_STOP_ENV, "0")
    pipe = _pipe()
    moved = []
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: moved.append(a) or self)
    hook = go.ModuleGroup.__dict__["_to_cpu"]
    load.cancel_after(copies)

    def place():
        return dm._apply_group_offload(pipe, "cuda", None, stream_text_encoders = True)

    with stop.load_stop_scope(load.check):
        if off:
            assert place() is True
        else:
            with pytest.raises(_Cancelled):
                place()
            assert not moved  # no fallback puts the encoder on the card
    assert len(load.copied) == total
    assert go.ModuleGroup.__dict__["_to_cpu"] is hook
    del pipe, place
    assert _freed(load)


def test_an_encoder_that_refuses_still_stays_resident(load, monkeypatch):
    pipe = _pipe()
    real, moved = dm._apply_group_offloading_packed, []

    def refuse(
        apply,
        module,
        kwargs,
        logger = None,
    ):
        if module is pipe.text_encoder:
            raise RuntimeError("refused")
        return real(apply, module, kwargs, logger)

    monkeypatch.setattr(dm, "_apply_group_offloading_packed", refuse)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: moved.append(self) or self)
    with stop.load_stop_scope(load.check):
        assert dm._apply_group_offload(pipe, "cuda", None, stream_text_encoders = True) is True
    assert moved == [pipe.text_encoder] and len(load.copied) == LAYERS


@pytest.mark.parametrize("cancelled", [True, False])
def test_h3_video_block_pins_stop_and_keep_their_fallback(load, monkeypatch, cancelled):
    from core.inference import video_minimax_h3_residency as residency
    from core.inference import video_minimax_h3_te as te

    net = _Net()
    groups = [
        go.ModuleGroup(
            modules = [block],
            offload_device = torch.device("cpu"),
            onload_device = torch.device("cuda"),
            offload_leader = block,
            onload_leader = block,
            stream = object(),
            low_cpu_mem_usage = True,
        )
        for block in net.blocks
    ]
    monkeypatch.setattr(residency, "h3_offload_groups", lambda _t: (None, groups))
    monkeypatch.setattr(dm, "_pinned_memory_capped", lambda: False)
    monkeypatch.setattr(te, "h3_te_pin_allowed", lambda *a, **k: True)
    if cancelled:
        load.cancel_after(2)
        with stop.load_stop_scope(load.check), pytest.raises(_Cancelled):
            residency.pin_streamed_block_groups(net)
        assert len(load.copied) == 2
        assert [g.low_cpu_mem_usage for g in groups] == [False] * 2 + [True] * (LAYERS - 2)
        return
    counted = go.ModuleGroup._init_cpu_param_dict

    def third_fails(group):
        if len(load.copied) == 2:
            raise RuntimeError("refused")
        return counted(group)

    monkeypatch.setattr(go.ModuleGroup, "_init_cpu_param_dict", third_fails)
    with stop.load_stop_scope(load.check):
        assert residency.pin_streamed_block_groups(net) == (2, LAYERS)


def test_only_the_running_load_is_asked(load):
    seen = []

    def check():
        seen.append(threading.current_thread().name)
        raise _Cancelled("cancelled")

    stop.raise_if_load_stopped()
    with stop.load_stop_scope(check):
        with pytest.raises(_Cancelled):
            stop.raise_if_load_stopped()
        kept = contextvars.copy_context()  # a background worker the load started
        worker = threading.Thread(target = stop.raise_if_load_stopped, name = "stranger")
        worker.start()
        worker.join()
    kept.run(stop.raise_if_load_stopped)
    stop.raise_if_load_stopped()
    assert seen == [threading.current_thread().name]


@pytest.mark.parametrize(
    "module, name", [("diffusion", "DiffusionBackend"), ("video", "VideoBackend")]
)
def test_both_backends_ask_with_the_token_of_their_load(monkeypatch, module, name):
    import importlib

    backend = getattr(importlib.import_module(f"core.inference.{module}"), name)()
    load = inspect.unwrap(
        type(backend).load_pipeline, stop = lambda f: "check" in f.__code__.co_freevars
    )
    assert "check" in load.__code__.co_freevars, "load_pipeline does not carry stops_between_layers"
    cell = dict(zip(load.__code__.co_freevars, (c.cell_contents for c in load.__closure__)))
    token = backend._load_token
    cell["check"](backend, token)
    backend.unload()
    with pytest.raises(RuntimeError, match = "(?i)cancelled"):
        cell["check"](backend, token)
    cell["check"](backend, backend._load_token)
