# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn

import core.inference.diffusion_batch_idle_race as idle
import core.inference.diffusion_bg_compile as bg


class Block(nn.Module):
    def __init__(self, dim = 16):
        super().__init__()
        self.a = nn.Linear(dim, dim)
        self.b = nn.Linear(dim, dim)

    def forward(self, x, t):
        return x + self.b(torch.relu(self.a(x))) * t


class Dit(nn.Module):
    _repeated_blocks = ["Block"]

    def __init__(self, n = 4):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(n))
        self.ran = 0

    def forward(self, x, t):
        for b in self.blocks:
            x = b(x, t)
            self.ran += 1
        return x


@pytest.fixture
def compiles(monkeypatch):
    torch._dynamo.reset()
    count = []

    def backend(gm, _example):
        count.append(1)
        return gm.forward

    count_backend = backend
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0")
    monkeypatch.setattr(bg, "_seed_floats", lambda *a: (None, 0))
    monkeypatch.setattr(bg, "_keep_floats", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield count, count_backend
    torch._dynamo.reset()


def _x():
    return torch.randn(2, 8, 16), torch.tensor([0.5])


class _Backend:
    def __init__(self, ready = True):
        self.ready, self.passes, self.answers = ready, [], [True]

    def after_load_ready(self, state):
        return self.ready

    def after_load_pass(self, state):
        self.passes.append(time.monotonic())
        return self.answers.pop(0)


class _State:
    pass


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.delenv(bg.AFTER_LOAD_ENV, raising = False)
    monkeypatch.setattr(bg, "_AFTER_LOAD_IDLE_S", 0.15)
    monkeypatch.setattr(bg, "_AFTER_LOAD_POLL_S", 0.02)


def test_the_pass_waits_for_an_idle_second(quick):
    b, state, t0 = _Backend(), _State(), time.monotonic()
    bg.after_load(b, state).join(5)
    assert len(b.passes) == 1 and b.passes[0] - t0 >= 0.15


def test_a_request_sent_at_once_never_meets_it(quick):
    b, state = _Backend(ready = False), _State()
    thread = bg.after_load(b, state)
    time.sleep(0.3)
    assert b.passes == []
    b.ready = None
    thread.join(5)
    assert not thread.is_alive() and b.passes == []


def test_a_stopped_pass_runs_again_later_but_not_for_ever(quick):
    b, state = _Backend(), _State()
    b.answers = [False] * 10
    bg.after_load(b, state).join(5)
    assert len(b.passes) == bg._AFTER_LOAD_TRIES


def test_it_does_not_keep_an_unloaded_model_alive(quick):
    b, state = _Backend(ready = False), _State()
    thread = bg.after_load(b, state)
    del state
    thread.join(5)
    assert not thread.is_alive()


def test_switched_off(quick, monkeypatch):
    monkeypatch.setenv(bg.AFTER_LOAD_ENV, "0")
    assert bg.after_load(_Backend(), _State()) is None


def test_an_idle_render_stops_for_a_request_and_leaves_no_trace():
    idle._reset_for_tests()
    with idle.idle_render() as stopped:
        assert idle.racing() and idle.may_compile() and not stopped()
        cancel = threading.Event()
        idle.track(cancel)
        thread = threading.Thread(target = idle.activity)
        thread.start()
        thread.join()
        assert stopped() and cancel.is_set()
        with idle.idle_render() as second:
            assert second is None
    assert not idle.racing() and not idle.may_compile() and not idle.preempted()
    idle.render_begin()
    with idle.idle_render() as stopped:
        assert stopped is None
    idle.render_end()
    idle._reset_for_tests()


def test_a_teardown_waits_until_a_failed_pass_let_go_of_the_model(quick):
    import weakref

    from utils.hardware.hardware import _collect_garbage

    started, go = threading.Event(), threading.Event()

    class Backend(_Backend):
        def after_load_pass(self, state):
            started.set()
            go.wait(10)
            try:
                raise RuntimeError("stopped")
            except RuntimeError as exc:
                self_ref = [exc, state]  # a cycle through the frame, as a real render's error has
                self_ref.append(self_ref)
                raise

    state = _State()
    gone = weakref.ref(state)
    b = Backend()
    thread = bg.after_load(b, state)
    assert started.wait(10)
    del state
    threading.Timer(0.1, go.set).start()
    bg.wait_after_load_pass()
    _collect_garbage()  # as an unload does: a plain gc.collect() does nothing while another thread collects
    assert gone() is None
    thread.join(10)


def _slot_user(b, cancel, log, name):
    def run():
        try:
            with b._generation_slot(cancel):
                log.append(name)
        except RuntimeError as exc:
            log.append(f"{name}: {exc}")

    thread = threading.Thread(target = run)
    thread.start()
    while cancel not in b._queued_generate_cancels:
        time.sleep(0.005)
    return thread


def test_stop_reaches_the_request_that_waits_for_the_pass():
    from core.inference.diffusion import DIFFUSION_CANCELLED_MSG, DiffusionBackend
    from hub.services.models import account_access

    idle._reset_for_tests()
    b, log, threads = DiffusionBackend(), [], []
    first, second = threading.Event(), threading.Event()
    with idle.idle_render() as stopped:
        with b._generation_slot(threading.Event()):
            assert not account_access.foreign_slot_holders("diffusion", "someone")
            assert b.cancel_generate() is False
            threads = [_slot_user(b, first, log, "first"), _slot_user(b, second, log, "second")]
            assert stopped()
            assert b.cancel_generate() is True
            assert first.is_set() and not second.is_set()
    for thread in threads:
        thread.join(10)
    assert log == [f"first: {DIFFUSION_CANCELLED_MSG}", "second"]
    idle._reset_for_tests()


def test_the_pass_runs_as_the_account_that_loaded(quick):
    from utils.account_context import AccountContext, current_account_id, run_as

    seen = []

    class Backend(_Backend):
        def after_load_pass(self, state):
            seen.append(current_account_id())
            return True

    state = _State()
    run_as(AccountContext("a2", "bob"), bg.after_load, Backend(), state).join(10)
    assert seen == ["a2"]


@pytest.fixture
def engine(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    import core.inference.diffusion as d

    idle._reset_for_tests()
    dit = Dit()
    encoder = nn.Module()
    encoder.layers = nn.ModuleList(nn.Identity() for _ in range(3))

    class State(SimpleNamespace):  # a plain SimpleNamespace takes no weak reference
        pass

    state = State(
        pipe = SimpleNamespace(transformer = dit, components = {"text_encoder": encoder}),
        after_load = "warm",
        generation_count = 0,
    )
    b = object.__new__(d.DiffusionBackend)
    b._state = state
    b._gen = None
    b._generate_lock = threading.Lock()
    b._loading = None
    b._teardown_waiters = 0
    b.log = []
    x, t = _x()

    @contextmanager
    def slot(cancel, stance = None):
        with b._generate_lock:
            yield

    def generate(**kw):
        b.log.append(kw)
        for layer in b._state.pipe.components["text_encoder"].layers:
            b.log.append("layer")
            layer(x)
        assert idle.racing() and idle.may_compile()
        b._gen = d._GenState(total_steps = kw["steps"], quiet = idle.may_compile())
        assert b.generate_progress()["active"] is False
        with torch.no_grad():
            for step in range(kw["steps"]):
                b.log.append(step)
                dit(
                    x, t if step else t[0]
                )  # the first step has another layout, as a prefix cache's write has
                idle.step_ended()
        b.log.append("decode")
        idle.picture_decoded()
        raise AssertionError("an idle render kept its picture")

    monkeypatch.setattr(b, "_generation_slot", slot, raising = False)
    monkeypatch.setattr(b, "generate", generate, raising = False)
    monkeypatch.setattr(b, "_idle_race_defaults", lambda st: (25, 1.0), raising = False)
    yield SimpleNamespace(b = b, state = state, dit = dit, x = x, t = t)
    idle._reset_for_tests()


@pytest.fixture(params = ["compile", "warm"])
def passing(request, monkeypatch):
    from types import SimpleNamespace

    import core.inference.diffusion as d

    idle._reset_for_tests()
    monkeypatch.setattr(bg, "_AFTER_LOAD_IDLE_S", 0.05)
    monkeypatch.setattr(bg, "_AFTER_LOAD_POLL_S", 0.02)
    monkeypatch.setattr(d.int8_defer, "pending", lambda: False)
    monkeypatch.setattr(d.diffusion_gc_settle, "work_in_flight", lambda: 0)

    class State(SimpleNamespace):  # a plain SimpleNamespace takes no weak reference
        pass

    b, inside, go = d.DiffusionBackend(), threading.Event(), threading.Event()
    dit = Dit()
    if request.param == "compile":
        for block in dit.blocks:
            block.compile(backend = "eager", dynamic = False)
    b._state = State(
        pipe = SimpleNamespace(transformer = dit, components = {}),
        after_load = request.param,
        generation_count = 0,
    )

    def generate(**kw):
        cancel = threading.Event()
        with b._generation_slot(cancel), torch.no_grad():
            model = b._state.pipe.transformer
            x, t = _x()
            for step in range(kw["steps"]):
                model(x, t if step else t[0])
                inside.set()
                go.wait(10)
                if cancel.is_set():
                    raise RuntimeError(d.DIFFUSION_CANCELLED_MSG)
                idle.step_ended()

    monkeypatch.setattr(b, "generate", generate)
    monkeypatch.setattr(b, "_idle_race_defaults", lambda st: (25, 1.0))
    dit = block = None
    thread = bg.after_load(b, b._state)
    assert inside.wait(10)
    yield SimpleNamespace(b = b, go = go, thread = thread)
    go.set()
    b._state = None
    thread.join(10)
    idle._reset_for_tests()


def test_stop_ends_the_users_image_that_waits_for_the_real_pass(passing):
    from core.inference.diffusion import DIFFUSION_CANCELLED_MSG

    b, log, mine = passing.b, [], threading.Event()
    user = _slot_user(b, mine, log, "mine")
    assert b._active_generate_cancel is not mine and not log
    assert b.cancel_generate() is True
    passing.go.set()
    user.join(10)
    assert log == [f"mine: {DIFFUSION_CANCELLED_MSG}"]


def test_a_teardown_during_the_pass_frees_the_model(passing):
    import weakref

    from utils.hardware.hardware import _collect_garbage

    b = passing.b
    gone = [weakref.ref(b._state), weakref.ref(b._state.pipe.transformer.blocks[0])]
    threading.Timer(0.2, passing.go.set).start()
    with b._model_transition_slot():
        b._state = None
        _collect_garbage()
        assert [ref() is None for ref in gone] == [True, True]


def test_a_teardown_stops_a_render_that_the_pass_starts_after_it_took_the_slot(monkeypatch):
    from core.inference.diffusion import DiffusionBackend

    idle._reset_for_tests()
    monkeypatch.setattr(bg, "_AFTER_LOAD_IDLE_S", 0.0)
    monkeypatch.setattr(bg, "_AFTER_LOAD_POLL_S", 0.01)
    b, between, ended = DiffusionBackend(), threading.Event(), []

    class Pass(_Backend):
        def after_load_pass(self, state):
            between.set()
            while not b._transition_owns_slot:
                time.sleep(0.01)
            time.sleep(0.05)  # the teardown has made its first stop
            with idle.idle_render() as stopped:
                try:
                    if stopped is not None:
                        with b._generation_slot(threading.Event()):
                            pass
                finally:
                    ended.append(stopped is not None)
            return True

    state = _State()
    thread = bg.after_load(Pass(), state)
    assert between.wait(10)
    t0 = time.monotonic()
    with b._model_transition_slot():
        took = time.monotonic() - t0
        assert ended == [True]
    thread.join(10)
    idle._reset_for_tests()
    assert took < 5


def test_one_step_warms_a_model_that_does_not_compile(engine):
    b, state = engine.b, engine.state
    assert b.after_load_ready(state) is True
    assert b.after_load_pass(state) is True
    assert [e for e in b.log if e != "layer" and not isinstance(e, dict)] == [0]
    assert engine.dit.ran == 4 and state.generation_count == 0
    assert all(not m._forward_pre_hooks for m in engine.dit.blocks)


@pytest.fixture
def install(engine, compiles, monkeypatch):
    import core.inference.diffusion as d
    from core.inference import rocm_bf16

    monkeypatch.delenv(d.DECODE_AFTER_LOAD_ENV, raising = False)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(d.page_read_ahead, "_busy", lambda: "")
    for block in engine.dit.blocks:
        block.compile(backend = compiles[1], dynamic = False)
    vae = torch.nn.Module()
    vae.decoder = type("ResnetBlock2D", (torch.nn.Module,), {})()
    card = types.SimpleNamespace(device = types.SimpleNamespace(type = "cuda"))
    vae.parameters = lambda recurse = True: iter([card])
    state = engine.state
    state.pipe.vae = vae
    state.after_load = "compile"
    state.compile_cache_ctx = types.SimpleNamespace(hit = False)
    released = []
    monkeypatch.setattr(
        engine.b, "idle_batch_race_release", lambda: released.append(1) or True, raising = False
    )
    engine.released = released
    engine.drawn = lambda: [e for e in engine.b.log if e != "layer" and not isinstance(e, dict)]
    return engine


def test_an_install_decodes_once_after_the_load(install):
    b, state = install.b, install.state
    assert b.after_load_pass(state) is True
    assert install.drawn() == [0, 1, "decode"] and install.released == [1]
    assert state.generation_count == 0
    assert not idle.racing() and not idle.decoding() and not b._generate_lock.locked()


def _offloaded(engine, _patch, _d):
    from core.inference import diffusion_vae_fused
    _patch.setattr(diffusion_vae_fused, "_has_offload_hook", lambda m: True)


def _in_ram(engine, _patch, _d):
    ram = types.SimpleNamespace(device = types.SimpleNamespace(type = "cpu"))
    engine.state.pipe.vae.parameters = lambda recurse = True: iter([ram])


def _no_blocks(engine, _patch, _d):
    engine.state.pipe.vae.decoder = torch.nn.Identity()


@pytest.mark.parametrize(
    "without",
    [
        lambda e, m, d: setattr(e.state, "compile_cache_ctx", types.SimpleNamespace(hit = True)),
        lambda e, m, d: setattr(e.state, "compile_cache_ctx", None),
        lambda e, m, d: m.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda t: True),
        lambda e, m, d: m.setattr(d.page_read_ahead, "_busy", lambda: "chat needs the PC"),
        lambda e, m, d: m.setenv(d.DECODE_AFTER_LOAD_ENV, "0"),
        _offloaded,
        _in_ram,
        _no_blocks,
        lambda e, m, d: setattr(e.state.pipe.vae, "_unsloth_compiled_decode", True),
        lambda e, m, d: setattr(e.state.pipe.vae, "_unsloth_decode_blocks_bypassed", True),
        lambda e, m, d: setattr(e.state, "transformer_cache", "fbcache"),
    ],
    ids = [
        "stored compile",
        "no cache",
        "radeon",
        "chat",
        "switch",
        "offloaded",
        "in RAM",
        "no blocks",
        "compiled decoder",
        "bypassed blocks",
        "step cache",
    ],
)
def test_the_pass_ends_before_the_decode_elsewhere(install, monkeypatch, without):
    import core.inference.diffusion as d

    without(install, monkeypatch, d)
    assert install.b.after_load_pass(install.state) is True
    assert install.drawn() == [0, 1] and install.released == []


def test_a_model_on_two_cards_does_not_decode_in_the_pass(install, monkeypatch):
    import core.inference.diffusion as d

    assert d._first_decode_builds(install.state) is True
    monkeypatch.setattr(d, "_on_two_cards", lambda pipe: True)
    assert d._first_decode_builds(install.state) is False


def test_the_decode_has_the_size_the_page_starts_with(install):
    state = install.state
    state.base_repo, state.transformer_quant = "Qwen/Qwen-Image-2.1", "int8"
    install.b.after_load_pass(state)
    asked = next(e for e in install.b.log if isinstance(e, dict))
    assert (asked["width"], asked["height"], asked["steps"]) == (512, 512, 2)


QWEN_21 = "Qwen/Qwen-Image-2.1"


@pytest.mark.parametrize(
    "side, repo, scheme, kind, picked, source",
    [
        (512, QWEN_21, "int8", "pipeline", None, "explicit"),
        (512, QWEN_21, "FP8-dynamic", "single_file", None, None),
        (512, "/home/u/models/Qwen-Image-2.1/transformer", "fp8", "pipeline", None, "explicit"),
        (512, QWEN_21, "int8", "gguf", "single_file", "explicit"),
        (1024, QWEN_21, "int8", "pipeline", None, "auto"),
        (1024, QWEN_21, "int8", "gguf", None, "explicit"),
        (1024, QWEN_21, "mxfp8", "pipeline", None, "explicit"),
        (1024, QWEN_21, None, "pipeline", None, "explicit"),
        (1024, "/models/my-own-copy", "int8", "pipeline", None, "explicit"),
        (1024, "black-forest-labs/flux-3-image-klein", "int8", "pipeline", None, "explicit"),
    ],
)
def test_the_first_size_follows_the_page(side, repo, scheme, kind, picked, source):
    import core.inference.diffusion as d
    state = types.SimpleNamespace(
        base_repo = None if kind == "single_file" else repo,
        repo_id = repo,
        transformer_quant = scheme,
        kind = kind,
        picked_kind = picked,
        resolved = {"transformer_quant": {"source": source}},
    )
    assert d._first_picture_size(state) == side


def test_the_page_has_no_other_small_model():
    """A new row in the page's table needs one in _first_picture_size."""
    page = Path(__file__).parents[2] / "frontend/src/features/images/image-generation-defaults.ts"
    table = page.read_text(encoding = "utf-8").split("QUANTISED_CANVAS: Array")[1].split("\n];")[0]
    assert re.findall(r'match: "(.+?)"', table) == ["qwen-image-2.1"]
    assert re.findall(r'"(\w+)"', table.split("schemes: [")[1].split("]")[0]) == [
        "fp8",
        "fp8_dynamic",
        "int8",
        "nvfp4",
    ]
    assert re.findall(r"(?:width|height): (\d+)", table) == ["512", "512"]


def test_a_request_stops_the_decode_between_two_blocks():
    import core.inference.diffusion as d
    from core.inference.stop_pacing import StopRequested

    class ResnetBlock2D(torch.nn.Module):
        def forward(self, x):
            ran.append(1)
            if len(ran) == 2:
                cancel.set()
            return x

    ran, cancel = [], threading.Event()
    vae = torch.nn.Module()
    vae.decoder = torch.nn.Sequential(*(ResnetBlock2D() for _ in range(4)))
    with pytest.raises(StopRequested), d._decode_stops(vae, cancel):
        vae.decoder(torch.zeros(1))
    assert len(ran) == 2
    assert all(not m._forward_pre_hooks for m in vae.decoder)


@pytest.mark.parametrize("name", ["AutoencoderKLQwenImage", "AutoencoderKLWan"])
def test_a_request_stops_the_decoders_with_other_block_names(name):
    import core.inference.diffusion as d
    from core.inference.stop_pacing import StopRequested

    diffusers = pytest.importorskip("diffusers")
    vae = getattr(diffusers, name)(
        base_dim = 8, z_dim = 4, dim_mult = [1, 2], num_res_blocks = 1, temperal_downsample = [False]
    ).eval()
    ran, cancel = [], threading.Event()

    def seen(*_args):
        ran.append(1)
        cancel.set()

    residual = [m for m in vae.decoder.modules() if type(m).__name__.endswith("ResidualBlock")]
    for m in residual:
        m.register_forward_hook(seen)
    with torch.no_grad(), pytest.raises(StopRequested), d._decode_stops(vae, cancel):
        vae.decode(torch.randn(1, 4, 1, 8, 8))
    assert len(ran) == 1 < len(residual)


def test_the_picture_after_a_stopped_decode_is_the_same_and_its_memory_is_free(
    install, monkeypatch
):
    import gc
    import weakref

    import core.inference.diffusion as d

    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(
        down_block_types = ("DownEncoderBlock2D",) * 2,
        up_block_types = ("UpDecoderBlock2D",) * 2,
        block_out_channels = (8, 16),
        norm_num_groups = 4,
        latent_channels = 4,
        layers_per_block = 1,
    ).eval()
    latents = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        expected = vae.decode(latents).sample
    monkeypatch.setattr(d, "_first_decode_builds", lambda state: True)
    b, state = install.b, install.state
    state.pipe.vae = vae
    draw, made, stop_after = b.generate, [], 3

    def generate(**kw):
        cancel = threading.Event()
        idle.track(cancel)
        monkeypatch.setattr(idle, "picture_decoded", decode)
        try:
            with d._decode_stops(vae, cancel):
                draw(**kw)
        finally:
            idle.untrack(cancel)

    def decode():
        with torch.no_grad():
            vae.decode(latents)
        raise AssertionError("the request did not stop the decode")

    def seen(_module, _args, out):
        made.append(weakref.ref(out))
        if len(made) == stop_after:
            request = threading.Thread(target = idle.activity)
            request.start()
            request.join()

    blocks = [m for m in vae.decoder.modules() if type(m).__name__ == "ResnetBlock2D"]
    assert len(blocks) > stop_after
    handles = [m.register_forward_hook(seen) for m in blocks]
    monkeypatch.setattr(b, "generate", generate)
    gc.collect()
    gc.disable()
    try:
        assert b.after_load_pass(state) is False
        assert len(made) == stop_after and all(ref() is None for ref in made)
    finally:
        gc.enable()
        for handle in handles:
            handle.remove()
    assert install.released == [1]
    assert all(not m._forward_pre_hooks for m in vae.modules())
    with torch.no_grad():
        assert torch.equal(vae.decode(latents).sample, expected)


def test_a_request_stops_the_pass_between_two_blocks(engine):
    b, state = engine.b, engine.state

    def request(*_a):
        thread = threading.Thread(target = idle.activity)
        thread.start()
        thread.join()

    handle = engine.dit.blocks[1].register_forward_hook(request)
    assert b.after_load_pass(state) is False
    handle.remove()
    assert engine.dit.ran == 2
    assert b.after_load_pass(state) is True


def test_the_request_that_stops_the_pass_renders_undisturbed(engine, monkeypatch):
    import core.inference.diffusion as d

    b, state = engine.b, engine.state
    released, done, seen = [], [], []
    monkeypatch.setattr(d, "_release_prefix_kv", lambda pipe: released.append(pipe))

    def user():
        idle.activity()
        b._gen = d._GenState(total_steps = 8)
        seen.append(b.generate_progress()["active"])
        with torch.no_grad():
            done.append(engine.dit(engine.x, engine.t))

    def request(*_a):
        handle.remove()
        thread = threading.Thread(target = user)
        thread.start()
        thread.join()

    handle = engine.dit.blocks[2].register_forward_pre_hook(request, prepend = True)
    assert b.after_load_pass(state) is False
    assert len(done) == 1 and seen == [True]
    assert not released


def test_a_request_stops_the_pass_inside_the_prompt_encode(engine):
    b, state = engine.b, engine.state
    layers = state.pipe.components["text_encoder"].layers

    def request(*_a):
        thread = threading.Thread(target = idle.activity)
        thread.start()
        thread.join()

    handle = layers[0].register_forward_hook(request)
    assert b.after_load_pass(state) is False
    handle.remove()
    assert b.log.count("layer") == 2 and engine.dit.ran == 0
    assert all(not m._forward_pre_hooks for m in layers)


def test_a_compile_in_the_pass_itself_sees_no_hook(engine, compiles):
    b, state = engine.b, engine.state
    state.after_load = "compile"
    count, backend = compiles
    for block in engine.dit.blocks:
        block.compile(backend = backend, dynamic = False)
    assert b.after_load_pass(state) is True
    assert [e for e in b.log if e != "layer" and not isinstance(e, dict)] == [0, 1]
    done = len(count)
    assert done
    with torch.no_grad():
        engine.dit(engine.x, engine.t[0])
        engine.dit(engine.x, engine.t)
    assert len(count) == done


def test_a_request_stops_a_compiling_pass_between_two_blocks_and_keeps_what_it_compiled(
    engine, compiles
):
    b, state = engine.b, engine.state
    state.after_load = "compile"
    count, backend = compiles

    def request_while_compiling(gm, example):
        if not count:
            thread = threading.Thread(target = idle.activity)
            thread.start()
            thread.join()
        return backend(gm, example)

    blocks = engine.dit.blocks
    for block in blocks:
        block.compile(backend = request_while_compiling, dynamic = False)
    calls = [m._compiled_call_impl for m in blocks]
    assert b.after_load_pass(state) is False
    assert len(count) == 1 and b.log[-1] == 0
    assert [m._compiled_call_impl for m in blocks] == calls
    assert all(not m._forward_pre_hooks for m in blocks)
    with torch.no_grad():
        blocks[0](engine.x, engine.t[0])
    assert len(count) == 1
    assert b.after_load_pass(state) is True


def test_a_request_stops_the_pass_between_two_streamed_blocks(engine, compiles):
    """Streamed blocks have no compiled call of their own."""
    b, state = engine.b, engine.state
    state.after_load = "compile"
    count, backend = compiles

    def request_while_compiling(gm, example):
        if not count:
            thread = threading.Thread(target = idle.activity)
            thread.start()
            thread.join()
        return backend(gm, example)

    blocks = engine.dit.blocks
    for block in blocks:
        compiled = torch.compile(block.forward, backend = request_while_compiling, dynamic = False)
        block.forward = compiled
        block._compiled_call_impl = None
        block._unsloth_below_hook_ref = object()
    assert b.after_load_pass(state) is False
    assert len(count) == 1 and b.log[-1] == 0  # the second block of the first step never ran
    assert all(not m._forward_pre_hooks for m in blocks)
    assert b.after_load_pass(state) is True  # a later idle spell does the rest
    done = len(count)
    with torch.no_grad():
        engine.dit(engine.x, engine.t[0])
        engine.dit(engine.x, engine.t)
    assert len(count) == done, "the hooks were no part of a graph"


@pytest.mark.parametrize("after_load", ["compile", "warm"])
def test_the_pass_renders_with_the_adapters_baked_in_at_load(engine, after_load):
    import core.inference.diffusion as d

    b, state = engine.b, engine.state
    state.after_load = after_load
    state.pipe._unsloth_loras_baked = True
    d._record_baked_lora_specs(state.pipe, [("someone/style", 0.8)])
    assert b.after_load_pass(state) is True
    assert [e["loras"] for e in b.log if isinstance(e, dict)] == [[("someone/style", 0.8)]]


@pytest.mark.parametrize("after_load", ["compile", "warm"])
def test_a_baked_adapter_whose_file_is_gone_only_ends_the_pass(
    engine, after_load, monkeypatch, caplog
):
    b, state = engine.b, engine.state
    state.after_load = after_load

    def gone(**_kwargs):
        raise FileNotFoundError("someone/style is not on disk")

    monkeypatch.setattr(b, "generate", gone)
    monkeypatch.setattr(bg, "_AFTER_LOAD_POLL_S", 0.01)
    monkeypatch.setattr(bg, "_AFTER_LOAD_IDLE_S", 0.0)
    thread = bg.after_load(b, state, logging.getLogger(__name__))
    thread.join(30)
    assert not thread.is_alive()
    warned = [r for r in caplog.records if "the pass after the load stopped" in r.getMessage()]
    assert len(warned) == 1 and "someone/style is not on disk" in warned[0].getMessage()
    assert not b._generate_lock.locked() and not idle.racing()
    assert b.generate_progress()["active"] is False
    assert all(not m._forward_pre_hooks for m in engine.dit.blocks)
    assert not engine.dit._forward_pre_hooks


def test_a_wrapped_compiled_call_never_stops_a_later_image():
    from core.inference import diffusion_bg_compile as bg

    module, calls, halts = torch.nn.Identity(), [], []
    module._compiled_call_impl = lambda x: calls.append(x)
    restore = bg.stop_between([module], lambda *a: halts.append(1))
    during = module._compiled_call_impl
    module._compiled_call_impl = lambda x: during(x)
    module(1)
    restore()
    module(2)
    assert calls == [1, 2] and halts == [1]


def test_a_stopped_block_has_not_copied_its_weights_to_the_card():
    module, ran = torch.nn.Identity(), []
    module.register_forward_pre_hook(lambda *_a: ran.append("onload"))

    def halt(*_a):
        raise idle.Preempted()

    restore = bg.stop_between([module], halt)
    with pytest.raises(idle.Preempted):
        module(1)
    assert not ran
    restore()
    module(1)
    assert ran == ["onload"]


def test_it_waits_for_renders_loads_and_kernel_checks(engine, monkeypatch):
    import core.inference.diffusion as d

    b, state = engine.b, engine.state
    with b._generate_lock:
        assert b.after_load_ready(state) is False
    monkeypatch.setattr(d.int8_defer, "held", lambda *a: True)
    assert b.after_load_ready(state) is False
    b._state = None
    assert b.after_load_ready(state) is None


@pytest.mark.parametrize("after_load", ["compile", "warm"])
def test_the_pass_never_queues_more_than_one_block_ahead_of_the_card(
    engine, compiles, monkeypatch, after_load
):
    from core.inference import stop_pacing

    b, state = engine.b, engine.state
    state.after_load = after_load
    if after_load == "compile":
        for block in engine.dit.blocks:
            block.compile(backend = compiles[1], dynamic = False)
    finished, behind = [0], []

    class Event:
        def __init__(self):
            self.at = engine.dit.ran

        def query(self):
            behind.append(engine.dit.ran - finished[0])
            finished[0] = max(finished[0], self.at)
            return True

    monkeypatch.setattr(stop_pacing, "record_device_event", Event)
    assert b.after_load_pass(state) is True
    assert engine.dit.ran == (8 if after_load == "compile" else 4)
    assert max(behind) <= 2 and engine.dit.ran - finished[0] <= 2


def test_a_request_ends_the_wait_for_the_card(engine, monkeypatch):
    from core.inference import stop_pacing

    class Stuck:
        def query(self):
            return False

    monkeypatch.setattr(stop_pacing, "record_device_event", Stuck)
    timer = threading.Timer(0.2, idle.activity)
    timer.start()
    t0 = time.monotonic()
    assert engine.b.after_load_pass(engine.state) is False
    assert time.monotonic() - t0 < 5 and engine.dit.ran == 0


def test_a_chat_that_outlived_its_request_keeps_the_card(engine):
    from core.rag import conversation_archive as archive

    b, state = engine.b, engine.state
    release = archive.hold_inference()
    assert b.after_load_ready(state) is False
    release()
    assert b.after_load_ready(state) is True

    render, held = b.generate, []

    def generate(**kw):
        with archive.inference_running():
            return render(**kw)

    b.generate = generate
    handle = engine.dit.blocks[1].register_forward_hook(
        lambda *_a: held or held.append(archive.hold_inference())
    )
    try:
        assert b.after_load_pass(state) is False
        assert engine.dit.ran == 2
    finally:
        handle.remove()
        held.pop()()
    assert b.after_load_pass(state) is True


def test_the_pass_and_the_kernel_timing_never_run_together(engine, monkeypatch):
    import core.inference.diffusion_int8_cutlass_defer as defer

    defer._reset_for_tests()
    monkeypatch.setenv(defer.IDLE_ENV, "0.05")
    b, state, ran = engine.b, engine.state, []
    render = b.generate

    def unit() -> int:
        ran.append((engine.dit.ran, b.after_load_ready(state)))
        return 1

    def generate(**kw):
        with b._int8_defer_render():
            defer.schedule(0, [unit], None, lambda: 0, lambda: None)
            with defer._COND:
                defer._ensure_worker()  # as if an earlier job had left its worker running
            time.sleep(0.3)  # well past the idle delay
            assert not ran and not defer.status()["running"]
            render(**kw)

    with b._int8_defer_render():
        pass  # nothing is timed before the first render has ended
    monkeypatch.setattr(b, "generate", generate)
    try:
        assert b.after_load_pass(state) is True
        end = time.monotonic() + 10
        while (defer.pending() or defer.status()["running"]) and time.monotonic() < end:
            time.sleep(0.02)
        # it began after the last step of the pass, and no pass may begin beside it
        assert ran == [(engine.dit.ran, False)]
        assert b.after_load_ready(state) is True
    finally:
        defer._reset_for_tests()


def test_a_full_card_leaves_the_work_to_the_first_picture(engine, monkeypatch):
    import core.inference.diffusion as d

    monkeypatch.setattr(d.rocm_card_room, "kernels_fit", lambda state: False)
    assert engine.b.after_load_pass(engine.state) is False
    assert engine.b.log == [] and not idle.running()
    monkeypatch.undo()
    assert engine.b.after_load_ready(engine.state) is True


def test_a_users_image_makes_the_pass_needless(engine):
    engine.state.generation_count = 1
    assert engine.b.after_load_ready(engine.state) is None


@pytest.mark.parametrize(
    "arch, engaged, facts, mode",
    [
        ("gfx1151", "int8", {}, "compile"),
        ("gfx1100", "int8", {}, None),
        ("gfx1201", "int8", {}, None),
        ("gfx1151", None, {}, None),  # bf16 compiles from its third image
        ("gfx1151", "int8", {"compiled": False}, None),
        ("gfx1151", "int8", {"resident": False}, None),
        ("gfx1151", "int8", {"background": True}, None),
    ],
)
def test_strix_halo_int8_compiles_after_the_load(monkeypatch, arch, engaged, facts, mode):
    from types import SimpleNamespace

    from core.inference import diffusion as d
    from core.inference import diffusion_transformer_quant as tq
    from core.inference import rocm_bf16

    monkeypatch.setattr(tq, "_rocm_cuda", lambda target: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda t, i = None: arch)
    target = SimpleNamespace(device = "cuda", ordinal = 0)
    facts = {"compiled": True, "resident": True, "background": False, **facts}
    asked = (target, engaged)
    assert d._after_load_mode(*asked, **facts) == mode
    monkeypatch.setenv("UNSLOTH_DIFFUSION_BG_COMPILE", "0")
    assert d._after_load_mode(*asked, **facts) is None
    monkeypatch.delenv("UNSLOTH_DIFFUSION_BG_COMPILE")
    monkeypatch.setattr(tq, "_rocm_cuda", lambda target: False)
    assert tq.rdna_compiles_after_load(target, engaged) is False


@pytest.mark.parametrize("arch", ["gfx1200"])
@pytest.mark.parametrize(
    "engaged, facts, mode",
    [
        ("int8", {}, "compile"),
        ("int8", {"resident": False, "denoiser_resident": True}, "compile"),  # 16 GB cards
        ("int8", {"resident": False}, None),  # a streamed denoiser was not measured
        ("fp8", {}, None),
        (None, {}, None),
        ("int8", {"compiled": False}, None),
        ("int8", {"background": True}, None),
    ],
)
def test_rx_9060_int8_traces_after_the_load(monkeypatch, arch, engaged, facts, mode):
    from types import SimpleNamespace

    from core.inference import diffusion as d
    from core.inference import diffusion_transformer_quant as tq
    from core.inference import rocm_bf16

    monkeypatch.setattr(tq, "_rocm_cuda", lambda target: True)
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda t, i = None: arch)
    facts = {"compiled": True, "resident": True, "background": False, **facts}
    assert d._after_load_mode(SimpleNamespace(device = "cuda"), engaged, **facts) == mode
    if facts.get("denoiser_resident"):
        for other in ("gfx1151", "gfx1201"):
            monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda t, i = None, a = other: a)
            assert d._after_load_mode(SimpleNamespace(device = "cuda"), engaged, **facts) is None


@pytest.mark.parametrize(
    "device, engaged, facts, mode",
    [
        ("cuda", "int8", {}, "compile"),
        (
            "cuda",
            "fp8",
            {"resident": False},
            "compile",
        ),  # 8 and 12 GB cards stream part of the model
        ("cuda", None, {}, None),  # a dense model compiles in the background already
        ("cuda", "int8", {"compiled": False}, None),
        ("cuda", "int8", {"background": True}, None),
        ("mps", "int8", {}, None),
    ],
)
def test_a_quantised_nvidia_load_traces_after_the_load(monkeypatch, device, engaged, facts, mode):
    from types import SimpleNamespace

    from core.inference import diffusion as d
    from core.inference import diffusion_transformer_quant as tq

    monkeypatch.setattr(tq, "_rocm_cuda", lambda target: False)
    facts = {"compiled": True, "resident": True, "background": False, **facts}
    asked = (SimpleNamespace(device = device), engaged)
    assert d._after_load_mode(*asked, **facts) == mode
    monkeypatch.setenv("UNSLOTH_DIFFUSION_BG_COMPILE", "0")
    assert d._after_load_mode(*asked, **facts) is None


@pytest.mark.parametrize("split", ["", "tensor", "layer", "cfg", "replicas"])
def test_a_load_split_over_two_cards_is_left_alone(engine, monkeypatch, split):
    from core.inference import diffusion_multigpu as mg, diffusion_tp2

    class Pipe:
        transformer = engine.dit

    started, pipe = [], Pipe()
    state = types.SimpleNamespace(pipe = pipe, after_load = "compile")
    monkeypatch.setattr(bg, "after_load", lambda *a: started.append(a))
    monkeypatch.setattr(diffusion_tp2, "is_installed", lambda module: split == "tensor")
    monkeypatch.setattr(mg, "is_split", lambda p: split == "layer")
    monkeypatch.setattr(engine.b, "card_replicas_serving", lambda: split == "replicas")
    monkeypatch.setattr(mg, "_CFG_ROUTERS", {pipe: object()} if split == "cfg" else {})
    engine.b._arm_after_load(state)
    runs = split in ("", "cfg")
    assert len(started) == (1 if runs else 0)
    assert state.after_load == ("compile" if runs else None)


@pytest.mark.parametrize("pictures", [1, 2, None])
def test_the_pass_prepares_the_copy_on_the_second_card(engine, monkeypatch, pictures):
    from core.inference import diffusion as d
    from core.inference import diffusion_multigpu as mg

    asked = []
    monkeypatch.setattr(d, "_on_two_cards", lambda pipe: True)

    def prepare(pipe):
        assert engine.b._generate_lock.locked()
        asked.append(pipe)
        return pictures

    monkeypatch.setattr(mg, "prepare_copy_while_idle", prepare)
    engine.state.after_load = "compile"
    assert engine.b.after_load_pass(engine.state) is True
    assert asked == [engine.state.pipe] and not engine.b._generate_lock.locked()
    drawn = [kw["batch_size"] for kw in engine.b.log if isinstance(kw, dict)]
    assert drawn == ([] if pictures is None else [pictures])


def test_a_render_that_holds_the_engine_goes_before_the_copy(engine, monkeypatch):
    from core.inference import diffusion as d
    from core.inference import diffusion_multigpu as mg

    monkeypatch.setattr(d, "_on_two_cards", lambda pipe: True)
    monkeypatch.setattr(mg, "prepare_copy_while_idle", lambda pipe: pytest.fail("built"))
    with engine.b._generate_lock:
        assert engine.b.after_load_pass(engine.state) is False


def test_a_pass_that_starts_after_an_unload_builds_no_copy(engine, monkeypatch):
    from core.inference import diffusion as d
    from core.inference import diffusion_multigpu as mg

    monkeypatch.setattr(d, "_on_two_cards", lambda pipe: True)
    monkeypatch.setattr(mg, "prepare_copy_while_idle", lambda pipe: pytest.fail("built"))
    state, engine.b._state = engine.state, None
    assert engine.b.after_load_pass(state) is True
    assert not engine.b._generate_lock.locked()


def test_waiting_for_the_tokenizer_copy_costs_a_running_picture_nothing(engine, monkeypatch):
    from core.inference import diffusion as d

    asked = []
    monkeypatch.setattr(d, "_copy_armed", lambda pipe: True)
    monkeypatch.setattr(d, "flux3_pair_tokenizer_missing", lambda state: asked.append(1) or True)
    engine.state.generation_count = 1
    with engine.b._generate_lock:
        assert engine.b.after_load_ready(engine.state) is False
    assert not asked
    assert engine.b.after_load_ready(engine.state) is not None and asked


def test_a_stopped_pass_leaves_no_traceback_in_the_log(caplog):
    from core.inference import diffusion_batch_idle_race as race, diffusion_bg_compile as bg

    log = logging.getLogger("diffusers.modular_pipelines.modular_pipeline")
    log.propagate, before = True, log.propagate
    try:
        with caplog.at_level(logging.ERROR, logger = log.name):
            with bg.quiet_block_errors():
                with race.idle_render([2]) as stopped:
                    assert stopped is not None
                    log.error("the pass")
                other = threading.Thread(target = log.error, args = ("an image",))
                other.start()
                other.join()
            log.error("later")
    finally:
        log.propagate = before
    assert [r.getMessage() for r in caplog.records] == ["an image", "later"]


@pytest.mark.parametrize("in_the_pass", [False, True])
def test_an_unload_does_not_wait_for_a_second_collection(monkeypatch, in_the_pass):
    import types

    from core.inference import diffusion as d, diffusion_batch_idle_race as race

    cleared = []
    monkeypatch.setattr(d, "clear_gpu_cache", lambda: cleared.append(1))
    backend = types.SimpleNamespace(_load_token = 1, _teardown_epoch = 0)

    @d._release_render_on_unload
    def render(self):
        self._load_token += 1  # an unload meanwhile
        raise race.Preempted()

    with race.idle_render([2]) if in_the_pass else contextlib.nullcontext():
        with pytest.raises(race.Preempted):
            render(backend)
    assert len(cleared) == (0 if in_the_pass else 1)


def _as_compiled(engine):
    """As compiled, without a compiler."""
    engine.state.after_load = "compile"
    for block in engine.dit.blocks:
        block._compiled_call_impl = block._call_impl


def _stopped_image(
    engine,
    stop_at,
    steps = 2,
):
    """An image of a fresh load whose Stop comes while block ``stop_at`` (counted over the image) runs."""
    import core.inference.diffusion as d

    cancel, stepped, ran = threading.Event(), [], []

    def note(_module, _args, _out):
        ran.append(1)
        if len(ran) == stop_at:
            cancel.set()

    handles = [block.register_forward_hook(note) for block in engine.dit.blocks]
    try:
        with d._stops_in_the_first_step(engine.state, cancel, stepped), torch.no_grad():
            for _ in range(steps):
                engine.dit(engine.x, engine.t)
                stepped.append(True)
    except d.StopRequested as exc:
        return len(ran), str(exc)
    finally:
        for handle in handles:
            handle.remove()
    return len(ran), None


def test_stop_ends_the_first_step_of_a_load_between_two_blocks(engine):
    import core.inference.diffusion as d

    _as_compiled(engine)
    n = len(engine.dit.blocks)
    before = [b._compiled_call_impl for b in engine.dit.blocks]
    assert n > 1
    assert _stopped_image(engine, 1) == (1, d.DIFFUSION_CANCELLED_MSG)
    # from the second step on it waits for the step's end, as before
    assert _stopped_image(engine, n + 1) == (2 * n, None)
    assert [b._compiled_call_impl for b in engine.dit.blocks] == before


@pytest.mark.parametrize("case", ["a later image", "another load", "switched off", "the pass"])
def test_nothing_else_stops_inside_a_step(engine, monkeypatch, case):
    _as_compiled(engine)
    n = len(engine.dit.blocks)
    if case == "a later image":
        engine.state.generation_count = 1
    elif case == "another load":
        engine.state.after_load = None
    elif case == "switched off":
        monkeypatch.setenv(bg.AFTER_LOAD_ENV, "0")
    with idle.idle_render([2]) if case == "the pass" else contextlib.nullcontext():
        assert _stopped_image(engine, 1) == (2 * n, None)


def test_stop_waits_while_a_step_is_recorded(engine):
    """Raised inside a recording, it would count as a failed one and turn the load's CUDA graphs off."""
    from core.inference import diffusion_cuda_graph as cg

    _as_compiled(engine)
    with cg._recording_step():
        assert _stopped_image(engine, 1) == (2 * len(engine.dit.blocks), None)


class _Tokenizer:
    is_fast = True
    copies = 0

    def __deepcopy__(self, memo):
        type(self).copies += 1
        return type(self)()


@pytest.mark.parametrize(
    "family, refusal, copies",
    [("flux.3-klein", None, 1), ("flux.3-klein", "no room", 0), ("z-image", None, 0)],
)
@pytest.mark.parametrize("after_load", ["compile", None])
@pytest.mark.parametrize("pictures", [0, 1])
def test_the_pass_copies_the_tokenizer_that_two_waiting_requests_need(
    engine, monkeypatch, family, refusal, copies, after_load, pictures
):
    from types import SimpleNamespace

    from core.inference import diffusion as d
    from core.inference import diffusion_multigpu as mg

    state, tok = engine.state, _Tokenizer()
    _Tokenizer.copies = 0
    state.family = SimpleNamespace(name = family)
    state.pipe.is_distilled = True
    state.pipe.tokenizer = SimpleNamespace(tokenizer = tok, is_fast = False)
    monkeypatch.setattr(d, "is_flux3_family", lambda fam: fam.name.startswith("flux.3"))
    monkeypatch.setattr(d, "_key_tokenizes", lambda fam, pipe: False)
    monkeypatch.setattr(d, "_denoiser_streams_from_host", lambda st: False)
    monkeypatch.setattr(d, "_on_two_cards", lambda pipe: True)
    monkeypatch.setattr(mg, "prepare_copy_while_idle", lambda pipe: 2)
    monkeypatch.setattr(mg, "flux3_rows_pair_refusal", lambda pipe: refusal)
    state.after_load = after_load
    state.generation_count = pictures
    monkeypatch.setattr(d, "_copy_armed", lambda pipe: True)
    monkeypatch.setattr(engine.b, "card_replicas_serving", lambda: False, raising = False)
    started = []
    monkeypatch.setattr(bg, "after_load", lambda *a: started.append(a))
    engine.b._arm_after_load(state)
    assert bool(started) is bool(copies or after_load)
    if not pictures or copies:
        assert engine.b.after_load_ready(state) is True
    else:
        assert engine.b.after_load_ready(state) is None
    assert engine.b.after_load_pass(state) is True
    assert len([x for x in engine.b.log if isinstance(x, dict)]) == (
        after_load == "compile" and not pictures
    )
    assert not engine.b._generate_lock.locked()
    if copies and pictures:
        assert engine.b.after_load_ready(state) is None
    assert _Tokenizer.copies == copies and (tok in d._KEY_TOKENIZERS) is bool(copies)
    d._KEY_TOKENIZERS_WANTED.add(tok)
    try:
        if copies:
            d.prime_coalesce_tokenizers_for(state)
            assert _Tokenizer.copies == 1
    finally:
        d._KEY_TOKENIZERS_WANTED.discard(tok)
