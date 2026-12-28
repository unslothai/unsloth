# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto speed on a U-Net: a new picture size runs uncompiled at once and compiles later, while no picture is made."""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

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
    """Per-block compiled as Studio does it; tracing only, no code generation."""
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
    """One finished picture, as the engine draws it: (output, ran uncompiled, the compile to start after it)."""
    render = rule.render(learns)
    try:
        picture = _call(net, size, **kwargs)
        return picture, render.eager, render.finished()
    finally:
        render.close()


def _finish(job):
    """Starts the compile that a picture left behind, as the engine does once no render runs."""
    job.idle = False
    assert job.kick() is True
    job.wait()
    return job


def _compiled_beside_a_picture(net, *sizes):
    """The real background compile of what an uncompiled picture called."""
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
    assert job.later and not job._handle  # nothing hooks the model while it waits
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
    assert _versions() > held  # without the rule the same call compiles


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
    # C came three times beside the compile: its next picture asks again.
    assert [_draw(rule, unet, s)[1] for s in (A, B)] == [False, False]
    assert _finish(_draw(rule, unet, C)[2]).state == "done"
    assert _draw(rule, unet, C)[1] is False


def test_a_compile_never_stops_inside_a_guard_check():
    """Dynamo holds a lock of the compiled code there: a picture of a compiled size would wait for it forever."""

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
    assert not bg._blocks_compiled_calls(frame_in(fx, plain))  # torch 2.14 and later: per thread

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
    lookup = stack(other, ("torch.nn.modules.module", run))  # what a guard calls: no convert_frame
    assert bg._freeze_refusal(trace, None, True) is None
    assert bg._freeze_refusal(lookup, None, True) == "outside the compile"
    inside = stack(other, ("torch._dynamo.convert_frame", run), ("torch._dynamo.guards", check))
    assert bg._freeze_refusal(inside, None, True) == "a guard check"
    # A first compile has only uncompiled pictures beside it: it stops where it did.
    assert bg._freeze_refusal(lookup) is None and bg._freeze_refusal(inside) is None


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
        with bg.no_record():  # as diffusion_hires runs the refine pass
            refine = _draw(rule, unet, C)[2]
    # The engine starts nothing between the two passes (defer_bg_kick).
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


@pytest.mark.parametrize(
    "job", [None, SimpleNamespace(state = "failed", sizes = frozenset(), pending = lambda: False)]
)
def test_without_a_background_compile_the_first_size_compiles_in_its_picture(unet, job):
    rule = bg.picture_sizes(unet, job, "cuda", LOG)
    assert [_draw(rule, unet, s)[1] for s in (B, A, B)] == [False, True, False]


def test_an_idle_render_may_compile_a_size_and_users_then_get_it(unet):
    rule = bg.picture_sizes(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    assert _draw(rule, unet, B, learns = True)[1] is False
    assert _draw(rule, unet, B)[1] is False


def test_which_loads_follow_the_rule(unet, monkeypatch):
    assert bg.picture_sizes(unet, None, "cuda") is not None
    assert bg.picture_sizes(unet, None, "rocm") is None
    assert bg.picture_sizes(torch.nn.Linear(2, 2), None, "cuda") is None  # a DiT, or no U-Net
    assert bg.picture_sizes(None, None, "cuda") is None
    monkeypatch.setenv(bg.NEW_SIZES_ENV, "1")
    assert bg.picture_sizes(unet, None, "cuda") is None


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
        router = SimpleNamespace(
            disabled_reason = None if second_card == "in use" else "no room",
            end_render = lambda: None,
        )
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
    draw(512, 512)  # beside or before the compile: still the compiled size
    assert _wait(lambda: later.state == "done"), later.error
    both = _versions()
    assert both > held
    assert torch.allclose(draw(768, 512), plain[1], atol = 1e-4)
    assert _versions() == both
    # Hires fix without a refine pass: the compile starts once the upscaler is done.
    ctx = HiresPass(cancel = threading.Event(), defer_bg_kick = True)
    for _ in range(3):
        draw(512, 768, _hires_pass = ctx)
    hires = engine._state.bg_compile
    assert hires is not later and hires.state == "recording"
    _kick_deferred_bg_compile(engine)
    assert _wait(lambda: hires.state == "done"), hires.error
    assert _versions() > both
    engine.unload()
