# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cancel, or another model, while the weights go onto the card: no further layer is copied."""

from __future__ import annotations

import contextlib
import gc
import threading
import types
import weakref

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_fast_load as fl  # noqa: E402
from core.inference import diffusion_load_stop as stop  # noqa: E402
from core.inference.diffusion import DiffusionBackend  # noqa: E402

CHUNK = 1 << 12
TENSORS = 40


class _Load:
    """``copies`` counts what went onto the card; after ``cancel_at`` of them the user picks another model."""

    def __init__(self):
        self.backend = types.SimpleNamespace(_load_token = 5)
        self.copies, self.cancel_at = 0, None

    def copied(self):
        self.copies += 1
        if self.copies == self.cancel_at:
            self.backend._load_token += 1

    def scope(self):
        return stop.load_stop_scope(
            lambda: DiffusionBackend._raise_if_load_cancelled(self.backend, 5)
        )


@pytest.fixture
def load(monkeypatch):
    monkeypatch.delenv(stop.LOAD_STOP_ENV, raising = False)
    return _Load()


@pytest.fixture
def card(monkeypatch, load):
    """The ring's streams, events and pinned memory without a card; its copies and threads are real."""
    held = []
    empty, empty_like = torch.empty, torch.empty_like

    def kept(tensor):
        held.append(weakref.ref(tensor))
        return tensor

    def plain_empty(
        *args,
        pin_memory = False,
        **kwargs,
    ):
        return kept(empty(*args, **kwargs))

    class Event:
        def record(self, _stream):
            load.copied()

        def synchronize(self):
            pass

    stream = types.SimpleNamespace(wait_stream = lambda _s: None, synchronize = lambda: None)
    monkeypatch.setattr(torch, "empty", plain_empty)
    monkeypatch.setattr(torch, "empty_like", lambda t, device = None: kept(empty_like(t)))
    monkeypatch.setattr(torch.cuda, "Stream", lambda device = None: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d = None: stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(fl, "_UPLOAD_CHUNK_BYTES", CHUNK)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TENSOR_BYTES", 1)
    monkeypatch.setattr(fl, "_UPLOAD_MIN_TOTAL_BYTES", 1)
    monkeypatch.setattr("core.inference.host_pinning.host_pinning_allowed", lambda *_a: True)
    return held


def _model():
    return torch.nn.Sequential(
        *(torch.nn.Linear(CHUNK // 4, 1, bias = False) for _ in range(TENSORS))
    )


def _uploads():
    return [t for t in threading.enumerate() if t.name.startswith("unsloth-upload")]


@pytest.mark.parametrize("at", [1, 7, TENSORS - 1])
def test_the_ring_stops_at_the_next_chunk(load, card, at):
    model, inside = _model(), []
    load.cancel_at = at
    with load.scope(), pytest.raises(RuntimeError, match = "load was cancelled") as error:
        with fl.fast_upload([model], "cuda"):
            inside.append(1)
    assert load.copies == at
    assert not inside, "no stock copy after the stop"
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert not _uploads()
    assert error.value.__context__ is None
    del error
    gc.collect()
    assert len(card) > TENSORS and not any(ref() is not None for ref in card)


def test_a_load_that_goes_on_copies_everything(load, card):
    sources = [p.detach() for p in _model().parameters()]
    with load.scope():
        copies = fl._ring_copy(sources, "cuda")
    assert load.copies == TENSORS
    assert all(torch.equal(a, b) for a, b in zip(sources, copies))


def test_a_stop_at_the_last_chunk_before_the_model_is_ready_ends_the_load(load, card):
    load.cancel_at = TENSORS
    model = _model()
    with load.scope():
        with fl.fast_upload([model], "cuda") as staged:
            assert staged == TENSORS
        with pytest.raises(RuntimeError, match = "load was cancelled"):
            model.to("cuda")


def test_a_failure_that_is_no_stop_still_takes_the_stock_copy(load, card, monkeypatch):
    def fails(*_args):
        raise RuntimeError("no pinned memory")

    monkeypatch.setattr(fl, "_ring_copy", fails)
    inside = []
    with load.scope(), fl.fast_upload([_model()], "cuda") as staged:
        inside.append(staged)
    assert inside == [0]


@pytest.mark.parametrize("which", ["upload_mapped", "mapped_tensors_to_device"])
def test_the_other_users_of_the_ring_stop_too(load, card, monkeypatch, which):
    sources = [p.detach() for p in _model().parameters()]
    load.cancel_at = 3
    if which == "upload_mapped":
        closed = []
        reader = types.SimpleNamespace(
            holds = lambda _t: True,
            fill = lambda *_a: False,
            read_bytes = 0,
            close = lambda: closed.append(1),
        )
        monkeypatch.setattr(
            "core.inference.mapped_file_read.mapped_file_read_enabled", lambda: True
        )
        monkeypatch.setattr("core.inference.mapped_file_read.mapped_file_reader", lambda _s: reader)
    else:
        monkeypatch.setattr(fl, "_mapped_only_ring", lambda _d: True)
        monkeypatch.setattr(fl, "_all_in_page_table", lambda tensors: [False] * len(tensors))
    with load.scope(), pytest.raises(RuntimeError, match = "load was cancelled"):
        getattr(fl, which)(sources, "cuda")
    assert load.copies == 3
    assert which != "upload_mapped" or closed == [1]


class _Layer(torch.nn.Module):
    """No weights, so a move onto a card runs on a computer without one."""

    def __init__(self, load):
        super().__init__()
        self.load = load

    def _apply(
        self,
        fn,
        recurse = True,
    ):
        out = super()._apply(fn, recurse)
        self.load.copied()
        return out


def _layers(load):
    return torch.nn.Sequential(*(_Layer(load) for _ in range(TENSORS)))


@pytest.mark.parametrize("device", ["cuda", "cuda:1", "mps", torch.device("xpu")])
def test_a_plain_move_onto_a_card_stops_at_the_next_layer(load, device):
    load.cancel_at = 4
    with load.scope(), pytest.raises(RuntimeError, match = "load was cancelled"):
        _layers(load).to(device)
    assert load.copies == 4
    with load.scope(), pytest.raises(RuntimeError, match = "load was cancelled"):
        _layers(load).to(device = device, dtype = torch.bfloat16)
    assert load.copies == 4


def test_moves_to_the_host_and_moves_outside_a_load_run_to_their_end(load):
    load.cancel_at = 4
    with load.scope():
        _layers(load).to("cpu")
        _layers(load).to(torch.bfloat16)
    assert load.copies == 2 * TENSORS
    _layers(load).to("cuda")
    assert load.copies == 3 * TENSORS
    with load.scope():
        pass
    _layers(load).to("cuda")
    assert load.copies == 4 * TENSORS


def test_another_thread_is_not_stopped(load):
    load.cancel_at = 1
    model, errors = _layers(load), []

    def render():
        try:
            model.to("cuda")
        except RuntimeError as exc:
            errors.append(exc)

    with load.scope():
        worker = threading.Thread(target = render)
        worker.start()
        worker.join()
    assert not errors and load.copies == TENSORS


def test_the_switch_restores_the_old_way(load, monkeypatch):
    monkeypatch.setenv(stop.LOAD_STOP_ENV, "0")
    load.cancel_at = 1
    with load.scope():
        _layers(load).to("cuda")
    assert load.copies == TENSORS
