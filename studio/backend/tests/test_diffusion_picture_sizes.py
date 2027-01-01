# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.utils.module_tracker  # noqa: E402

from core.inference import diffusion as dmod  # noqa: E402
from core.inference import diffusion_bg_compile as bg  # noqa: E402
from core.inference import diffusion_compile_cache as compile_cache  # noqa: E402
from core.inference import diffusion_multigpu as multigpu  # noqa: E402
from core.inference import diffusion_autoopt as autoopt  # noqa: E402
from core.inference import diffusion_speed as ds  # noqa: E402
from core.inference.diffusion_families import detect_family  # noqa: E402
from core.inference.diffusion_hires import HiresPass, _kick_deferred_bg_compile  # noqa: E402

from .test_diffusion_backend import _loaded_backend, fake_runtime  # noqa: E402, F401
from .test_diffusion_rocm_third_image import _engine, _wait  # noqa: E402
from .test_diffusion_unet_block_compile import _restore_dynamo_limits, _tiny_unet  # noqa: E402, F401

LOG = logging.getLogger("test_picture_sizes")
A, B, C = (8, 8), (12, 8), (8, 12)


@pytest.fixture
def unet(monkeypatch, _restore_dynamo_limits):  # noqa: F811
    monkeypatch.delenv(bg.NEW_SIZES_ENV, raising = False)
    torch._dynamo.reset()
    monkeypatch.setattr(
        torch._TorchCompileInductorWrapper, "__call__", lambda self, graph, inputs: graph
    )
    net = _tiny_unet()
    assert ds._compile_repeated_blocks(SimpleNamespace(unet = net), LOG) is True
    yield net
    torch._dynamo.reset()


def _versions() -> int:
    return sum(len(v) for _code, v in (compile_cache._dynamo_entries() or {}).values())


def _call(
    net,
    size,
    batch = 2,
    tokens = 5,
):
    torch.manual_seed(0)
    with torch.no_grad():
        return net(
            torch.randn(batch, 4, *size),
            torch.tensor(3),
            encoder_hidden_states = torch.randn(batch, tokens, 8),
        ).sample


def _draw(
    rule,
    net,
    size,
    learns = False,
    **kwargs,
):
    render = rule.render(learns)
    try:
        picture = _call(net, size, **kwargs)
        return picture, render.eager, render.finished()
    finally:
        render.close()


def _finish(job):
    job.idle = False
    assert job.kick() is True
    job.wait()
    return job


def _compiled_beside_a_picture(net, *sizes):
    job = bg.arm(net, logger = LOG)
    job.idle = False
    with bg.force_eager():
        for size in sizes:
            _call(net, size)
    assert job.kick() is True
    job.wait()
    assert job.state == "done", job.error
    return job


def test_a_new_size_compiles_after_its_third_picture_and_never_inside_one(unet):
    plain = {size: _uncompiled(unet, size) for size in (A, B)}
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    held = _versions()
    assert held > 0
    for number in (1, 2, 3):
        assert _draw(rule, unet, A)[1:] == (False, None)
        picture, eager, job = _draw(rule, unet, B)
        assert eager is True and torch.equal(picture, plain[B])
        assert (job is not None) is (number == 3)
    assert _versions() == held
    assert job.later and not job._handle
    assert _finish(job).state == "done", job.error
    both = _versions()
    assert both > held
    for size in (B, A, B):
        picture, eager, job = _draw(rule, unet, size)
        assert eager is False and job is None
        assert torch.allclose(picture, plain[size], atol = 1e-4)
    assert _versions() == both
    assert not bg.eager_forced() and not unet._forward_pre_hooks


def test_a_size_drawn_twice_is_never_compiled(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    held = _versions()
    assert [_draw(rule, unet, s)[1:] for s in (B, C, B, C)] == [(True, None)] * 4
    assert _versions() == held
    _call(unet, B)
    assert _versions() > held


def test_while_one_size_compiles_no_picture_waits_and_the_first_size_stays_compiled(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    for _ in range(3):
        job = _draw(rule, unet, B)[2]
    job._idle_grace_s = 3600.0  # held for the whole test: a render that needed it would hang
    assert job.kick() is True and job.compiling()
    job.held_s = 1e9
    assert not job.starved()
    held = _versions()
    waited, paused = job.pause(freeze = True)
    assert paused and waited < 5
    assert [_draw(rule, unet, s)[1:] for s in (A, B, C, C, C, C)] == [(False, None)] + [
        (True, None)
    ] * 5
    assert _versions() == held
    job.resume()
    job._release_at = 0.0
    with job._cv:
        job._cv.notify_all()
    job.wait()
    assert job.state == "done", job.error
    assert [_draw(rule, unet, s)[1] for s in (A, B)] == [False, False]
    assert _finish(_draw(rule, unet, C)[2]).state == "done"
    assert _draw(rule, unet, C)[1] is False


def test_a_compile_never_stops_inside_a_guard_check():
    def frame_in(module, source, **names):
        space = {"__name__": module, "sys": __import__("sys"), **names}
        exec(source, space)
        return space["run"]()

    nested = "def run():\n    def fn(x):\n        return sys._getframe()\n    return fn(1)"
    checks = "def check(x):\n    return sys._getframe()\nrun = lambda: check(1)"
    plain = "def run():\n    return sys._getframe()"
    assert bg._blocks_compiled_calls(frame_in("torch._dynamo.guards", nested))
    assert bg._blocks_compiled_calls(frame_in("torch._dynamo.guards", checks))
    assert not bg._blocks_compiled_calls(frame_in("torch._dynamo.guards", plain))

    fx = "torch.fx._symbolic_trace"
    assert bg._blocks_compiled_calls(frame_in(fx, plain, _is_fx_tracing_flag = False))
    assert not bg._blocks_compiled_calls(frame_in(fx, plain))

    def stack(*names):
        frame = SimpleNamespace(
            f_globals = {"__name__": bg.__name__}, f_code = bg.BackgroundCompile._run.__code__
        )
        for name, code in names:
            frame = SimpleNamespace(f_globals = {"__name__": name}, f_code = code, f_back = frame)
        return frame

    check = frame_in("torch._dynamo.guards", nested).f_code
    run, other = stack.__code__, ("torch._dynamo.eval_frame", stack.__code__)
    trace = stack(other, ("torch._dynamo.convert_frame", run))
    lookup = stack(other, ("torch.nn.modules.module", run))
    assert bg._freeze_refusal(trace, None, True) is None
    assert bg._freeze_refusal(lookup, None, True) == "outside the compile"
    inside = stack(other, ("torch._dynamo.convert_frame", run), ("torch._dynamo.guards", check))
    assert bg._freeze_refusal(inside, None, True) == "a guard check"
    assert bg._freeze_refusal(lookup) is None and bg._freeze_refusal(inside) is None


def test_a_compile_never_stops_while_it_hooks_every_module(monkeypatch):
    """torch counts flops that way: a picture of a compiled size would compile the hook and wait for this compile."""
    monkeypatch.setattr(bg, "_freeze_refusal", lambda *a: None)
    job = bg.BackgroundCompile(torch.nn.Linear(2, 2))
    parked = []
    job._park = lambda frozen: parked.append(frozen)
    job._pause_depth, job._freeze_ok, job.later = 1, True, True
    job._module_hooks = bg._global_module_hooks()
    here = threading.get_ident()
    with torch.utils.module_tracker.ModuleTracker():
        job._maybe_freeze()
        assert not parked and job._blocks_pictures(here)
        job.later = False  # a first compile stops where it did
        job._maybe_freeze()
        assert parked == [True] and not job._blocks_pictures(here)
    job.later = True
    job._maybe_freeze()
    assert parked == [True, True] and not job._blocks_pictures(here)


def test_a_size_whose_compile_failed_stays_uncompiled_and_the_others_compiled(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    for _ in range(3):
        job = _draw(rule, unet, B)[2]
    job.samples = [(("v", None), [], False, False, None)]
    job.sizes = frozenset({bg.size_key((torch.zeros(2, 4, *B), 1, torch.zeros(2, 5, 8)), {})})
    job._finish("failed", "no memory")
    assert [_draw(rule, unet, B)[1:] for _ in range(4)] == [(True, None)] * 4
    assert _draw(rule, unet, A)[1] is False


def test_the_number_of_compiled_sizes_stays_below_the_version_limit(unet, monkeypatch):
    assert bg._MAX_SIZES * 13 < ds._UNET_RECOMPILE_LIMIT
    monkeypatch.setattr(bg, "_MAX_SIZES", 2)
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    for _ in range(3):
        job = _draw(rule, unet, B)[2]
    _finish(job)
    assert [_draw(rule, unet, C)[1:] for _ in range(4)] == [(True, None)] * 4
    assert _draw(rule, unet, C, learns = True)[1] is True


def test_a_failed_size_counts_towards_the_limit(unet, monkeypatch):
    monkeypatch.setattr(bg, "_MAX_SIZES", 2)
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    rule._given_up.add("a size whose compile failed")
    assert [_draw(rule, unet, B)[1:] for _ in range(4)] == [(True, None)] * 4


def test_an_offloaded_model_compiles_no_further_size(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG, resident = False)
    assert [_draw(rule, unet, B)[1:] for _ in range(4)] == [(True, None)] * 4
    assert _draw(rule, unet, A)[1] is False


def _uncompiled(net, size):
    with bg.force_eager():
        return _call(net, size)


def test_both_passes_of_a_new_hires_picture_go_into_one_compile(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    for _ in range(3):
        base = _draw(rule, unet, B)[2]
        with bg.no_record():
            refine = _draw(rule, unet, C)[2]
    assert base is refine and len(refine.samples) == 2
    _finish(refine)
    assert [_draw(rule, unet, s)[1] for s in (A, B, C)] == [False] * 3


def test_both_passes_of_a_hires_picture_are_the_first_size(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A, (16, 16)), "cuda", LOG)
    assert [_draw(rule, unet, s)[1] for s in (A, (16, 16), B)] == [False, False, True]


def test_another_batch_or_a_longer_prompt_does_not_compile_either(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    held = _versions()
    assert _draw(rule, unet, A, batch = 4)[1] is True
    assert _draw(rule, unet, A, tokens = 10)[1] is True
    assert _versions() == held


def test_controlnet_residuals_keep_the_compiled_size():
    sample, text = torch.zeros(2, 4, 8, 8), torch.zeros(2, 5, 8)
    plain = bg.size_key((sample, 1), {"encoder_hidden_states": text})
    assert plain == bg.size_key(
        (sample, 7, text), {"mid_block_additional_residual": torch.zeros(2, 16, 4, 4)}
    )
    assert plain != bg.size_key((sample[:1], 1, text[:1]), {})


def test_after_a_failed_background_compile_the_first_size_compiles_in_its_picture(unet):
    job = SimpleNamespace(state = "failed", sizes = frozenset(), pending = lambda: False)
    rule = bg.picture_sizes(unet, job, "cuda", LOG)
    assert [_draw(rule, unet, s)[1] for s in (B, A, B)] == [False, True, False]


def test_an_idle_render_may_compile_a_size_and_users_then_get_it(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    assert _draw(rule, unet, B, learns = True)[1] is False
    assert _draw(rule, unet, B)[1] is False


def test_which_loads_follow_the_rule(unet, monkeypatch):
    first = object()
    assert bg.picture_sizes(unet, first, "cuda") is not None
    assert bg.picture_sizes(unet, None, "cuda") is None
    assert bg.picture_sizes(unet, first, "rocm") is None
    assert bg.picture_sizes(torch.nn.Linear(2, 2), first, "cuda") is None  # a DiT, or no U-Net
    assert bg.picture_sizes(None, first, "cuda") is None
    monkeypatch.setenv(bg.NEW_SIZES_ENV, "1")
    assert bg.picture_sizes(unet, first, "cuda") is None


class _Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eager = []

    def forward(self, sample, encoder_hidden_states):
        self.eager.append(bg.eager_forced())


@pytest.mark.parametrize("second_card", [None, "in use", "lost"])
def test_whole_pictures_follow_the_rule_and_the_cache_lists_no_uncompiled_size(
    fake_runtime,  # noqa: F811
    tmp_path,
    monkeypatch,
    second_card,
):
    backend = _loaded_backend(
        tmp_path, gguf_filename = "model.safetensors", family_override = "qwen-image"
    )
    net = _Denoiser()
    listed: list = []
    monkeypatch.setattr(
        dmod.compile_cache, "register_shape", lambda ctx, shape, **k: listed.append(shape)
    )
    pipe = type(backend._state.pipe)
    call = pipe.__call__

    def denoise(self, *args, **kwargs):
        net(
            torch.zeros(1, 4, kwargs["height"] // 8, kwargs["width"] // 8),
            encoder_hidden_states = torch.zeros(1, 5, 8),
        )
        return call(self, *args, **kwargs)

    monkeypatch.setattr(pipe, "__call__", denoise)
    job = SimpleNamespace(
        state = "done", sizes = frozenset({((1, 4, 64, 64), (1, 5, 8))}), pending = lambda: False
    )
    object.__setattr__(backend._state, "picture_sizes", bg.PictureSizes(net, job, LOG))
    if second_card:
        with monkeypatch.context() as real:
            real.setattr(multigpu, "_torch", lambda: torch)
            router = multigpu.CfgParallelRouter(net, primary = "cpu", secondary = "cpu")
        router.disabled_reason = None if second_card == "in use" else "no room"
        monkeypatch.setattr(multigpu, "_CFG_ROUTERS", {backend._state.pipe: router})
    for width in (512, 256, 512, 256):
        backend.generate(prompt = "x", width = width, height = 512)
        assert not bg.eager_forced() and not net._forward_pre_hooks
    if second_card == "in use":
        # An uncompiled call would leave the second card idle in every picture of that size.
        assert net.eager == [False] * 4 and {shape[0] for shape in listed} == {512, 256}
        return
    assert net.eager == [False, True, False, True]
    assert {shape[0] for shape in listed} == {512}


def test_a_failed_picture_leaves_no_hook_behind(
    fake_runtime,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    backend = _loaded_backend(
        tmp_path, gguf_filename = "model.safetensors", family_override = "qwen-image"
    )
    net = _Denoiser()
    object.__setattr__(backend._state, "picture_sizes", bg.PictureSizes(net, None, LOG))

    def broken(self, *args, **kwargs):
        raise RuntimeError("no picture")

    monkeypatch.setattr(type(backend._state.pipe), "__call__", broken)
    with pytest.raises(RuntimeError):
        backend.generate(prompt = "x")
    assert not bg.eager_forced() and not net._forward_pre_hooks


class _SdxlPipe:
    def __init__(self, net):
        self.unet = net
        self.vae = torch.nn.Module()
        self.outputs: list = []

    def __call__(
        self,
        *,
        prompt = None,
        height = None,
        width = None,
        num_inference_steps = 2,
        **_,
    ):
        self.outputs.append(_call(self.unet, (height // 64, width // 64)))
        return SimpleNamespace(images = [object()])


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_a_lora_picture_does_not_wait_for_the_whole_compile(unet, monkeypatch, backend, cancelled):
    unet = _tiny_unet()
    engine, _log = _engine(monkeypatch, backend)
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0.05")
    compiled: list = []
    hold = threading.Event()

    def slow(self, graph, inputs):
        compiled.append(1)
        assert hold.wait(20)
        return graph

    monkeypatch.setattr(torch._TorchCompileInductorWrapper, "__call__", slow)
    monkeypatch.setattr(
        autoopt,
        "run_speed_layer",
        lambda *a, **k: {"compiled": ds._compile_repeated_blocks(SimpleNamespace(unet = unet), LOG)},
    )
    monkeypatch.setattr(engine, "_loras_run_beside_the_model", lambda state: True)
    pipe = _SdxlPipe(unet)

    def attach(state, loras, cancel):
        pipe._unsloth_loras = tuple((name, name, weight) for name, weight in loras or ())

    monkeypatch.setattr(engine, "_apply_loras_with_tp_view", attach)
    engine._state = dmod._LoadState(
        pipe,
        detect_family("stabilityai/stable-diffusion-xl-base-1.0"),
        "r",
        "b",
        "cpu",
        "bfloat16",
        False,
        kind = "pipeline",
        speed_deferred = True,
        resolved = {"speed_mode": {"value": "off", "source": "auto"}},
    )
    lora = [("style", 1.0)]

    def draw(loras = None):
        engine.generate(prompt = "x", width = 512, height = 512, steps = 1, seed = 1, loras = loras)
        return pipe.outputs[-1]

    plain = _uncompiled(unet, A)
    for _ in range(3):
        draw()
    job = engine._state.bg_compile
    assert _wait(lambda: compiled) and job.compiling()
    drawn: list = []

    def ask():
        try:
            drawn.append(draw(lora))
        except RuntimeError as exc:
            drawn.append(str(exc))

    ends = threading.Thread(target = ask, daemon = True)
    ends.start()
    if cancelled:
        assert _wait(lambda: job.stopped)
        engine.cancel_generate()
        ends.join(30)
        assert drawn == [dmod.DIFFUSION_CANCELLED_MSG] and job.compiling()
        assert engine._state.bg_compile is job
    else:
        assert _wait(lambda: getattr(job, "stopped", False)), "the picture waits for every block"
    hold.set()
    ends.join(30)
    assert _wait(lambda: not job.compiling()) and job.state == "failed"
    assert len(compiled) == 1
    if not cancelled:
        assert torch.equal(drawn[0], plain) and engine._state.bg_compile is None
        assert torch.equal(draw(lora), plain) and len(compiled) == 1
    assert torch.equal(draw(), plain)
    again = engine._state.bg_compile
    assert again is not None and again is not job
    assert _wait(lambda: again.state == "done"), again.error
    assert len(compiled) > 1
    assert torch.allclose(draw(), plain, atol = 1e-4)
    engine.unload()


@pytest.mark.parametrize("held", [(), (("old", "old", 1.0),)])
def test_a_refused_lora_leaves_the_model_compiled(monkeypatch, held):
    torch._dynamo.reset()  # or the other case's graphs are reused
    unet = _tiny_unet()
    engine, _log = _engine(monkeypatch, "cuda")
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0.05")
    built: list = []
    monkeypatch.setattr(
        torch._TorchCompileInductorWrapper,
        "__call__",
        lambda self, graph, _i: built.append(1) or graph,
    )
    monkeypatch.setattr(
        autoopt,
        "run_speed_layer",
        lambda *a, **k: {"compiled": ds._compile_repeated_blocks(SimpleNamespace(unet = unet), LOG)},
    )
    monkeypatch.setattr(engine, "_loras_run_beside_the_model", lambda state: True)
    pipe = _SdxlPipe(unet)

    def attach(state, loras, cancel):
        if loras and loras[0][0] == "bad":
            pipe._unsloth_loras = ()
            raise dmod.LoraSelectionError("made for another model")
        pipe._unsloth_loras = tuple((name, name, weight) for name, weight in loras or ())

    monkeypatch.setattr(engine, "_apply_loras_with_tp_view", attach)
    engine._state = dmod._LoadState(
        pipe,
        detect_family("stabilityai/stable-diffusion-xl-base-1.0"),
        "r",
        "b",
        "cpu",
        "bfloat16",
        False,
        kind = "pipeline",
        speed_deferred = True,
        resolved = {"speed_mode": {"value": "off", "source": "auto"}},
    )

    def draw(loras = None):
        engine.generate(prompt = "x", width = 512, height = 512, steps = 1, seed = 1, loras = loras)
        return pipe.outputs[-1]

    for _ in range(3):
        draw()
    state = engine._state
    assert _wait(lambda: state.bg_compile.state == "done"), state.bg_compile.error
    plain, optims, entry = draw(), state.speed_optims, dict(state.resolved["speed_mode"])
    assert "compiled" in optims and built
    graphs = len(built)
    if held:
        draw([("old", 1.0)])
        assert "compiled" not in state.speed_optims
    with pytest.raises(dmod.LoraSelectionError):
        draw([("bad", 1.0)])
    assert set(state.speed_optims) == set(optims) and state.resolved["speed_mode"] == entry
    assert not dmod.lora_uncompiled.paused(state)
    assert torch.allclose(draw(), plain, atol = 1e-4)
    assert _wait(lambda: not state.bg_compile.pending()), state.bg_compile.error
    assert torch.allclose(draw(), plain, atol = 1e-4) and len(built) == graphs
    engine.unload()


def test_a_session_compiles_every_size_in_use_and_no_picture_waits(unet, monkeypatch):
    engine, _log = _engine(monkeypatch, "cuda")
    monkeypatch.setenv(bg.IDLE_GRACE_ENV, "0.05")
    pipe = _SdxlPipe(unet)
    monkeypatch.setattr(
        autoopt,
        "run_speed_layer",
        lambda *a, **k: {"compiled": True},
    )
    engine._state = dmod._LoadState(
        pipe,
        detect_family("stabilityai/stable-diffusion-xl-base-1.0"),
        "r",
        "b",
        "cpu",
        "bfloat16",
        False,
        kind = "pipeline",
        speed_deferred = True,
        resolved = {"speed_mode": {"value": "off", "source": "auto"}},
    )

    def draw(width, height, **kwargs):
        engine.generate(prompt = "x", width = width, height = height, steps = 1, seed = 1, **kwargs)
        return pipe.outputs[-1]

    plain = _uncompiled(unet, A), _uncompiled(unet, C)
    draw(512, 512)
    draw(512, 512)
    assert engine._state.picture_sizes is None
    draw(512, 512)
    job = engine._state.bg_compile
    assert _wait(lambda: job.state == "done"), job.error
    held = _versions()
    assert held > 0 and engine._state.picture_sizes._job is job
    assert "a new picture size runs uncompiled" in engine._state.resolved["speed_mode"]["reason"]
    for _ in range(3):
        assert torch.allclose(draw(512, 512), plain[0], atol = 1e-4)
        assert engine._state.bg_compile is job and _versions() == held
        assert torch.equal(draw(768, 512), plain[1])
    later = engine._state.bg_compile
    assert later is not job and later.later
    draw(512, 512)
    assert _wait(lambda: later.state == "done"), later.error
    both = _versions()
    assert both > held
    assert torch.allclose(draw(768, 512), plain[1], atol = 1e-4)
    assert _versions() == both
    ctx = HiresPass(cancel = threading.Event(), defer_bg_kick = True)
    for _ in range(3):
        draw(512, 768, _hires_pass = ctx)
    hires = engine._state.bg_compile
    assert hires is not later and hires.state == "recording"
    _kick_deferred_bg_compile(engine)
    assert _wait(lambda: hires.state == "done"), hires.error
    assert _versions() > both
    engine.unload()
