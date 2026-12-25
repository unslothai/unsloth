# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 with whole-module offload (24 GB cards) page-locks its weights beside the load, not in the first clip."""

import gc
import sys
import threading
import types
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
hooks = pytest.importorskip("accelerate.hooks")

import core.inference.video as video_mod  # noqa: E402
from core.inference import diffusion_memory as dm  # noqa: E402
from core.inference.video import VideoBackend  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_diffusion_offload_keep_cpu import _pipe  # noqa: E402
from test_video_backend import (  # noqa: E402, F401 - fixtures by name
    _assume_the_restricted_load_is_available,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    fake_runtime,
)
from test_video_exact_pin import _FakeRegistered, fake  # noqa: E402, F401

SPARE_MIB = 14541  # 2 GiB for the starting worker, 13.1 GB for its own copy of the int8 weights


def _plan():
    return types.SimpleNamespace(
        offload_policy = dm.OFFLOAD_MODEL, vae_tiling = False, vae_slicing = False
    )


@pytest.fixture
def placed(fake, monkeypatch):  # noqa: F811
    """A pipe placed by the real ``apply_memory_plan``; one 32 KiB chunk per module, "page-locked" on the CPU."""
    monkeypatch.delenv("UNSLOTH_DIFFUSION_MODULE_BACKGROUND_PIN", raising = False)
    monkeypatch.delenv(dm.BACKGROUND_PIN_ENV, raising = False)
    monkeypatch.setattr(dm, "_MODULE_PIN_MIN_BYTES", 1, raising = False)
    monkeypatch.setattr(dm, "_module_pins_in_background", lambda: True, raising = False)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *_a, **_k: 64 << 10)
    monkeypatch.setattr(dm, "trim_host_heap_after_pin", lambda *_a, **_k: None)

    pipes = []

    def make(spare = 0, device = "meta"):
        pipe = _pipe(device, "transformer", "connectors", "vae")
        pipes.append(pipe)
        pipe.model_cpu_offload_seq = "text_encoder->connectors->transformer->vae"
        dm.request_fast_pins(pipe)
        dm.request_background_pins(pipe)
        if hasattr(
            dm, "request_background_module_pins"
        ):  # absent on main: the behaviour tests fail there
            dm.request_background_module_pins(pipe, spare)
        dm.apply_memory_plan(pipe, _plan(), device = device)
        return pipe

    yield make
    # A thread that outlives its test pins through the next test's patches.
    for pipe in pipes:
        dm.stop_background_pins(pipe)
        assert all(pinner.join(0) for pinner in getattr(pipe, dm._PENDING_PINS_ATTR, None) or ())


def _locked(module):
    """Whether the module's kept host weights lie in page-locked buffers (its parameters may be on the card)."""
    spans = [(h._arr.ctypes.data, h.size) for h in _FakeRegistered.made if h.registered]
    kept = module.__dict__[dm._KEEP_ATTR]["host"].values()
    return bool(kept) and all(any(a <= t.data_ptr() < a + n for a, n in spans) for t in kept)


def test_the_weights_are_locked_before_the_first_request(placed):
    pipe = placed()
    before = {n: [p.detach().clone() for p in m.parameters()] for n, m in pipe.components.items()}
    assert not any(_locked(m) for m in pipe.components.values())
    dm.start_background_pins(pipe)
    dm.finish_background_pins(pipe)
    for name, module in pipe.components.items():
        assert _locked(module), name
        assert all(torch.equal(a, b) for a, b in zip(before[name], module.parameters())), name
    made = len(_FakeRegistered.made)
    pipe.transformer._hf_hook.pre_forward(pipe.transformer, torch.zeros(1, 8))
    assert len(_FakeRegistered.made) == made  # the first onload uploads what is locked already
    assert next(pipe.transformer.parameters()).device.type == "meta"
    assert _locked(pipe.transformer)


def test_modules_are_locked_in_the_order_the_request_runs_them(placed, monkeypatch):
    pipe, order = placed(), []
    monkeypatch.setattr(
        dm, "_pin_host_weights", lambda module, *_a, **_k: order.append(module) or 0
    )
    dm.start_background_pins(pipe)
    dm.finish_background_pins(pipe)
    assert order == [pipe.connectors, pipe.transformer, pipe.vae]


def test_an_onload_waits_for_the_pin_that_replaces_its_weights(placed, monkeypatch):
    pipe = placed()
    inside, release = threading.Event(), threading.Event()
    real = dm._pin_host_weights

    def slow(module, *args, **kwargs):
        if module is pipe.transformer:
            inside.set()
            assert release.wait(30)
        return real(module, *args, **kwargs)

    monkeypatch.setattr(dm, "_pin_host_weights", slow)
    dm.start_background_pins(pipe)
    assert inside.wait(30)
    onload = threading.Thread(
        target = pipe.transformer._hf_hook.pre_forward, args = (pipe.transformer, torch.zeros(1, 8))
    )
    onload.start()
    onload.join(0.3)
    assert onload.is_alive()
    release.set()
    onload.join(30)
    assert not onload.is_alive()
    assert _locked(pipe.transformer)


def test_a_clip_starts_beside_the_pin_and_each_module_waits_for_its_own(placed, monkeypatch):
    """The prompt encodes while the denoiser is still being locked, and the connectors run without waiting for it."""
    pipe = placed()
    inside, release = threading.Event(), threading.Event()
    real = dm._pin_host_weights

    def slow(module, *args, **kwargs):
        if module is pipe.transformer:
            inside.set()
            assert release.wait(30)
        return real(module, *args, **kwargs)

    monkeypatch.setattr(dm, "_pin_host_weights", slow)
    dm.start_background_pins(pipe)
    assert inside.wait(30)

    def clip():
        dm.finish_background_pins(pipe, include_late = False)  # as generate() does before it encodes
        pipe.connectors._hf_hook.pre_forward(pipe.connectors, torch.zeros(1, 8))

    started = threading.Thread(target = clip)
    started.start()
    started.join(10)
    waited = started.is_alive()
    release.set()
    started.join(30)
    assert not waited
    dm.finish_background_pins(pipe)
    assert all(_locked(m) for m in pipe.components.values())


def test_unload_stops_the_pin_between_chunks(placed, monkeypatch):
    pipe = placed()
    inside, release = threading.Event(), threading.Event()
    register = _FakeRegistered.register

    def slow(self):
        inside.set()
        assert release.wait(30)
        register(self)

    monkeypatch.setattr(_FakeRegistered, "register", slow)
    dm.start_background_pins(pipe)
    assert inside.wait(30)
    stopper = threading.Thread(target = dm.stop_background_pins, args = (pipe,))
    stopper.start()
    stopper.join(0.2)
    release.set()
    stopper.join(30)
    assert not stopper.is_alive()
    assert _locked(pipe.connectors)
    assert not _locked(pipe.transformer) and not _locked(pipe.vae)


def test_the_modules_do_not_keep_their_pinner_alive(placed):
    pipe = placed()
    pinner = weakref.ref(getattr(pipe, dm._PENDING_PINS_ATTR)[0])
    dm.start_background_pins(pipe)
    dm.finish_background_pins(pipe)
    gc.disable()
    try:
        getattr(pipe, dm._PENDING_PINS_ATTR).clear()
        assert pinner() is None
    finally:
        gc.enable()


def test_without_room_beside_the_encoders_copy_each_module_pins_on_its_first_use(
    placed, monkeypatch
):
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *_a, **_k: SPARE_MIB)
    pipe = placed(spare = SPARE_MIB)
    dm.start_background_pins(pipe)
    dm.finish_background_pins(pipe)
    assert not any(_locked(m) for m in pipe.components.values())
    pipe.transformer._hf_hook.pre_forward(pipe.transformer, torch.zeros(1, 8))
    assert _locked(pipe.transformer)


def test_without_that_room_the_load_only_waits_for_the_encoder(placed, monkeypatch):
    """The room must also hold for the check in front of the encoder's start, which asks for less by itself."""
    from core.inference import video_ltx25 as ltx25

    monkeypatch.delenv(ltx25.PIN_BESIDE_WORKER_ENV, raising = False)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda *_a, **_k: SPARE_MIB)
    pipe = placed(spare = SPARE_MIB)
    client = types.SimpleNamespace(config = {"resident": False}, wait_ready = lambda _c = None: {})
    ltx25.wait_encoder_while_pinning(client, pipe)
    assert getattr(client, "early_pins", None) is None


def test_the_bytes_still_to_lock_count_while_the_pin_runs(placed, monkeypatch):
    pipe = placed()
    inside, release = threading.Event(), threading.Event()
    real = dm._pin_host_weights

    def slow(module, *args, **kwargs):
        if module is pipe.transformer:
            inside.set()
            assert release.wait(30)
        return real(module, *args, **kwargs)

    monkeypatch.setattr(dm, "_pin_host_weights", slow)
    pinner = getattr(pipe, dm._PENDING_PINS_ATTR)[0]
    everything = pinner.outstanding_bytes()
    dm.start_background_pins(pipe)
    assert inside.wait(30)
    assert pinner.outstanding_bytes() == everything - dm._kept_bytes(pipe.connectors) > 0
    release.set()
    dm.finish_background_pins(pipe)
    assert pinner.outstanding_bytes() == 0


@pytest.mark.parametrize(
    "switch", ["UNSLOTH_DIFFUSION_MODULE_BACKGROUND_PIN", dm.BACKGROUND_PIN_ENV]
)
def test_the_switches_keep_the_old_order(placed, monkeypatch, switch):
    monkeypatch.setenv(switch, "0")
    pipe = placed()
    assert dm.start_background_pins(pipe) == 0
    pipe.connectors._hf_hook.pre_forward(pipe.connectors, torch.zeros(1, 8))
    assert _locked(pipe.connectors) and not _locked(pipe.transformer)


@pytest.mark.parametrize("platform, expected", [("win32", False), ("linux", True)])
def test_only_native_windows_leaves_it_off(monkeypatch, platform, expected):
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", platform)
        found = dm._module_pins_in_background()
    assert found is expected


def test_where_it_is_off_the_old_order_stays(placed, monkeypatch):
    monkeypatch.setattr(dm, "_module_pins_in_background", lambda: False)
    pipe = placed()
    assert dm.start_background_pins(pipe) == 0
    pipe.connectors._hf_hook.pre_forward(pipe.connectors, torch.zeros(1, 8))
    assert _locked(pipe.connectors) and not _locked(pipe.transformer)


@pytest.fixture
def pipe_24gb(placed):
    return placed(spare = SPARE_MIB)


def test_a_load_locks_the_weights_while_the_encoder_starts(pipe_24gb, fake_runtime, monkeypatch):  # noqa: F811
    """The real ``load_pipeline``. Its stand-in torch cannot place modules, so it gets the pipe placed above."""
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    asked, events = [], []

    def apply(pipe, _plan, **_kwargs):
        asked.append(getattr(pipe, "_unsloth_background_module_pins_requested", None))
        setattr(pipe, dm._PENDING_PINS_ATTR, getattr(pipe_24gb, dm._PENDING_PINS_ATTR, []))
        return "model", False

    class Encoder:
        config = {
            "resident": False,
            "device": "cpu",
            "te_quant": "int8",
            "te_prequant": {"repo": "r"},
        }

        def wait_ready(self, cancel = None):
            dm.finish_background_pins(pipe_24gb)
            events.append("encoder ready")
            return {}

        def close(self):
            pass

    names = {id(m): n for n, m in pipe_24gb.components.items()}
    monkeypatch.setattr(
        dm, "_pin_host_weights", lambda module, *_a, **_k: events.append(names[id(module)]) or 0
    )
    monkeypatch.setattr(video_mod, "apply_memory_plan", apply)
    monkeypatch.setattr("core.inference.video_ltx25.start_text_encoder", lambda **_kw: Encoder())
    try:
        VideoBackend().load_pipeline("Lightricks/LTX-2.5-Diffusers", model_kind = "pipeline")
    finally:
        from core.inference.video_ltx25_stg_gates import processor_class
        processor_class.cache_clear()
    assert asked == [SPARE_MIB]
    assert events == ["connectors", "transformer", "vae", "encoder ready"]
