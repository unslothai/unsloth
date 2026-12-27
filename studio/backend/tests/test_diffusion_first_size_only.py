# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto speed compiles a U-Net for the first picture size of a load; another size must not wait for a compile."""

from __future__ import annotations

import logging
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

from .test_diffusion_backend import _loaded_backend, fake_runtime  # noqa: E402, F401
from .test_diffusion_rocm_third_image import _engine, _wait  # noqa: E402
from .test_diffusion_unet_block_compile import _restore_dynamo_limits, _tiny_unet  # noqa: E402, F401

LOG = logging.getLogger("test_first_size_only")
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
    render = rule.render(learns)
    try:
        return _call(net, size, **kwargs), render.eager
    finally:
        render.close()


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


def test_only_the_size_compiled_beside_the_picture_stays_compiled(unet):
    plain = {size: _uncompiled(unet, size) for size in (A, B, C)}
    rule = bg.first_size_only(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    held = _versions()
    assert held > 0
    for size, eager in ((A, False), (B, True), (A, False), (B, True), (C, True), (B, True)):
        picture, was_eager = _draw(rule, unet, size)
        assert was_eager is eager, size
        if eager:
            assert torch.equal(picture, plain[size])  # whether it came second or sixth
    assert _versions() == held
    assert not bg.eager_forced() and not unet._forward_pre_hooks
    _call(unet, B)
    assert _versions() > held  # without the rule the same call compiles


def _uncompiled(net, size):
    with bg.force_eager():
        return _call(net, size)


def test_both_passes_of_a_hires_picture_are_the_first_size(unet):
    rule = bg.first_size_only(unet, _compiled_beside_a_picture(unet, A, (16, 16)), "cuda", LOG)
    assert [_draw(rule, unet, s)[1] for s in (A, (16, 16), B)] == [False, False, True]


def test_another_batch_or_a_longer_prompt_does_not_compile_either(unet):
    rule = bg.first_size_only(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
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


@pytest.mark.parametrize("job", [None, SimpleNamespace(state = "failed", sizes = frozenset())])
def test_without_a_background_compile_the_first_size_compiles_in_its_picture(unet, job):
    rule = bg.first_size_only(unet, job, "cuda", LOG)
    assert [_draw(rule, unet, s)[1] for s in (B, A, B)] == [False, True, False]


def test_an_idle_render_may_compile_a_size_and_users_then_get_it(unet):
    rule = bg.first_size_only(unet, _compiled_beside_a_picture(unet, A), "cuda", LOG)
    assert _draw(rule, unet, B, learns = True)[1] is False
    assert _draw(rule, unet, B)[1] is False


def test_which_loads_follow_the_rule(unet, monkeypatch):
    assert bg.first_size_only(unet, None, "cuda") is not None
    assert bg.first_size_only(unet, None, "rocm") is None
    assert bg.first_size_only(torch.nn.Linear(2, 2), None, "cuda") is None  # a DiT, or no U-Net
    assert bg.first_size_only(None, None, "cuda") is None
    monkeypatch.setenv(bg.NEW_SIZES_ENV, "1")
    assert bg.first_size_only(unet, None, "cuda") is None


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
    object.__setattr__(backend._state, "first_size", bg.FirstSizeOnly(net, job, LOG))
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
    object.__setattr__(backend._state, "first_size", bg.FirstSizeOnly(net, None, LOG))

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


def test_a_session_compiles_the_third_pictures_size_beside_it_and_no_other(unet, monkeypatch):
    engine, _log = _engine(monkeypatch, "cuda")
    monkeypatch.setenv(bg.IDLE_ENV, "0.05")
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

    def draw(width, height):
        engine.generate(prompt = "x", width = width, height = height, steps = 1, seed = 1)
        return pipe.outputs[-1]

    plain = _uncompiled(unet, A), _uncompiled(unet, C)
    draw(512, 512)
    draw(512, 512)
    assert engine._state.first_size is None
    draw(512, 512)
    job = engine._state.bg_compile
    assert _wait(lambda: job.state == "done"), job.error
    held = _versions()
    assert held > 0 and engine._state.first_size.bg is job
    assert "other picture sizes run uncompiled" in engine._state.resolved["speed_mode"]["reason"]
    for _ in range(2):
        assert torch.allclose(draw(512, 512), plain[0], atol = 1e-4)
        assert torch.equal(draw(768, 512), plain[1])
    assert _versions() == held
    assert engine._state.first_size.compiles(next(iter(job.sizes)))
