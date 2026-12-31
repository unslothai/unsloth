# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import sys
import threading
import types

import pytest
import torch

diffusers = pytest.importorskip("diffusers")
from ._whole_model_files import write_whole
from .test_vae_fused_storage_cast import _tiny_ltx2
from .test_video_backend import VideoBackend, _FakeTransformer, fake_runtime  # noqa: F401

from core.inference import diffusion_flux3_half_attn as cards
from core.inference import (
    diffusion_memory,
    diffusion_speed,
    diffusion_vae_oom,
    video_ltx2_vae_tiles,
    video_vae_untiled,
)
from core.inference import video_ltx25_lowram as lowram
from core.inference.video_families import _FAMILIES

LTX25 = next(f for f in _FAMILIES if f.name == "ltx-2.5")
LTX2 = next(f for f in _FAMILIES if f.name == "ltx-2")
F16, F32, BF16 = torch.float16, torch.float32, torch.bfloat16


@pytest.fixture(autouse = True)
def turing(monkeypatch):
    monkeypatch.setattr(diffusion_memory, "_WSL2_VIDEO_LOAD", threading.Event())
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    monkeypatch.setattr(diffusion_speed, "_fp16_compile_capable", lambda target: True)
    monkeypatch.setattr(diffusion_speed, "_enable_cudnn_benchmark", lambda *a, **k: False)
    monkeypatch.setattr(diffusion_speed, "_enable_fp16_accumulation", lambda *a, **k: False)


def _target():
    return types.SimpleNamespace(
        device = "cuda", backend = "cuda", torch_device = "cuda:0", dtype = F32, ordinal = None,
        supports_default_torch_compile = False,
    )  # fmt: skip


def _pipe(route = "dense"):
    vae = _tiny_ltx2().to(BF16)
    pipe = types.SimpleNamespace(vae = vae, transformer = types.SimpleNamespace())
    if route == "dense":
        vae.to(F32)
    elif route == "lowram":
        lowram.upcast_compute_(pipe, F32)
    return pipe


def _speed(
    pipe,
    family = LTX25,
    mode = "default",
):
    return diffusion_speed.apply_speed_optims(
        pipe, _target(), is_gguf = True, family = family, speed_mode = mode
    )["vae_fp16_decode"]


def _decode(pipe):
    # not module-level: test_video_ltx2_lean_connectors counts live tensors of this size
    latent = torch.randn(1, 16, 3, 4, 6, generator = torch.Generator().manual_seed(1))
    vae = pipe.vae
    vae.enable_tiling()
    video_ltx2_vae_tiles.install(vae)
    video_vae_untiled.install_untiled_decode(pipe, "ltx-2.5")
    with torch.inference_mode():
        return vae.decode(latent.to(vae.dtype), None, return_dict = False)[0]


@pytest.mark.parametrize("family", [LTX25, LTX2], ids = lambda f: f.name)
@pytest.mark.parametrize("route", ["dense", "lowram"])
def test_the_decoder_runs_in_fp16(route, family):
    want = _decode(_pipe())
    pipe = _pipe(route)
    assert _speed(pipe, family) is True
    vae = pipe.vae
    assert {p.dtype for p in vae.decoder.parameters()} == {F16}
    assert vae.dtype is F32  # the encoder, which start frames go through
    assert video_vae_untiled._decoder_itemsize(vae) == 2
    got = _decode(pipe)
    assert want.dtype is F32 and got.dtype is F16

    def error(video):
        return float((video.float() - want).pow(2).mean().sqrt() / want.std())

    assert error(got) < 2e-3 < error(_decode(_pipe("bf16")))
    with torch.inference_mode():
        assert vae.encode(torch.zeros(1, 3, 1, 64, 64))[0].mode().dtype is F32


def test_the_norm_squares_large_values_in_fp32():
    pipe = _pipe()
    _speed(pipe)
    norm = pipe.vae.decoder.norm_out
    x = (
        torch.randn(1, 8, 2, 3, 3) * 600
    )  # past 255, where stock squares overflow fp16 (clips reach 1,700)
    got = type(norm).forward(norm, x.to(F16))
    assert got.dtype is F16
    torch.testing.assert_close(got.float(), norm(x), rtol = 2e-3, atol = 1e-3)
    assert norm(x.to(BF16)).dtype is BF16


def test_only_this_decoder_gets_the_norm():
    from diffusers.models.autoencoders import autoencoder_kl_ltx2 as stock

    other, before = _pipe(), stock.PerChannelRMSNorm.forward
    pipe = _pipe()
    _speed(pipe)
    assert _speed(pipe) is True  # a second apply must not stack another norm class
    assert stock.PerChannelRMSNorm.forward is before
    kinds = {type(m) for m in pipe.vae.decoder.modules() if type(m).__name__ == "PerChannelRMSNorm"}
    assert len(kinds) == 1 and kinds != {stock.PerChannelRMSNorm}
    assert next(iter(kinds)).__mro__[1] is stock.PerChannelRMSNorm
    for part in (pipe.vae.encoder, other.vae):
        assert {type(m) for m in part.modules() if type(m).__name__ == "PerChannelRMSNorm"} == {
            stock.PerChannelRMSNorm
        }


@pytest.mark.parametrize("why", ["bf16 card", "no tensor cores", "switch", "speed off", "bf16 vae"])
def test_everything_else_keeps_its_decoder(monkeypatch, why):
    if why == "bf16 card":
        monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": False)
    elif why == "no tensor cores":
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce GTX 1660 Ti")
    elif why == "switch":
        monkeypatch.setenv("UNSLOTH_VIDEO_VAE_HALF", "0")
    pipe = _pipe("bf16" if why == "bf16 vae" else "lowram")
    assert _speed(pipe, mode = "off" if why == "speed off" else "default") is False
    assert {p.dtype for p in pipe.vae.decoder.parameters()} == {BF16}
    assert _decode(pipe).dtype is (BF16 if why == "bf16 vae" else F32)


@pytest.mark.parametrize("route", ["dense", "lowram"])
def test_a_non_finite_decode_is_done_again_in_fp32(route):
    want = _decode(_pipe())
    pipe = _pipe(route)
    _speed(pipe)
    conv = pipe.vae.decoder.conv_in
    conv.register_forward_hook(lambda m, a, out: out * float("inf") if out.dtype is F16 else out)
    for _ in range(2):
        got = _decode(pipe)
        assert got.dtype is F32
        torch.testing.assert_close(got, want, rtol = 0, atol = 1e-4)


def test_the_fp32_repeat_survives_running_out_of_memory_while_widening(monkeypatch):
    want = _decode(_pipe())
    pipe = _pipe()
    _speed(pipe)
    decoder = pipe.vae.decoder
    decoder.conv_in.register_forward_hook(
        lambda m, a, out: out * float("inf") if out.dtype is F16 else out
    )
    diffusion_vae_oom.install(pipe.vae, None, pipe = pipe)
    apply, refused = torch.nn.Module._apply, []

    def full_once(self, *args, **kwargs):
        if self is decoder.conv_out.conv and not refused:
            refused.append(True)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return apply(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "_apply", full_once)
    got = _decode(pipe)
    assert refused and got.dtype is F32
    torch.testing.assert_close(got, want, rtol = 0, atol = 1e-4)


@pytest.fixture
def real():
    return _pipe("lowram")  # built before ``fake_runtime`` swaps torch and diffusers


@pytest.mark.parametrize("speed_mode, on", [(None, True), ("off", False)])
def test_a_gguf_load_reaches_it(real, fake_runtime, monkeypatch, tmp_path, speed_mode, on):  # noqa: F811
    from core.inference import video, video_ltx25, video_ltx25_qk_rope, video_ltx25_stg_gates

    # Both cache processor classes bound to the torch they first see, here the fake one.
    monkeypatch.setattr(video_ltx25_qk_rope, "install_ltx2_fused_qk_rope", lambda *a, **k: 0)
    monkeypatch.setattr(video_ltx25_stg_gates, "install_ltx2_stg_gates", lambda *a, **k: 0)
    monkeypatch.setattr(video, "apply_memory_plan", lambda *a, **k: ("none", False))
    monkeypatch.setattr(video_ltx25, "load_ltx25_transformer", lambda *a, **k: _FakeTransformer())
    monkeypatch.setattr(video_ltx25, "load_latent_upsampler", lambda *a, **k: None)
    seen = []

    def on_a_t4(_fake_pipe, _cpu_target, **kwargs):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "torch", torch)
            patch.setitem(sys.modules, "diffusers", diffusers)
            applied = diffusion_speed.apply_speed_optims(real, _target(), **kwargs)
        seen.append({p.dtype for p in real.vae.decoder.parameters()})
        return applied

    monkeypatch.setattr(video, "apply_speed_optims", on_a_t4)
    write_whole(tmp_path / "ltx-2.5-22b-distilled-Q4_K_M.gguf")
    status = VideoBackend().load_pipeline(
        str(tmp_path),
        gguf_filename = "ltx-2.5-22b-distilled-Q4_K_M.gguf",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        speed_mode = speed_mode,
    )
    assert status["loaded"] is True
    assert ("vae_fp16_decode" in status["speed_optims"]) is on
    assert seen == [{F16 if on else BF16}]


@pytest.fixture
def wino(monkeypatch):
    """The Winograd route with its card kernels replaced by the plain convolution."""
    from core.inference import diffusion_vae_winograd as wino

    calls = []

    def conv3d(
        x,
        weight,
        scale,
        bias = None,
    ):
        calls.append(float(scale))
        return torch.nn.functional.conv3d(
            x.float(), weight.float(), None if bias is None else bias.float(), 1, (0, 1, 1)
        ).to(x.dtype)

    monkeypatch.delenv("UNSLOTH_VAE_WINOGRAD_CUDA", raising = False)
    monkeypatch.setattr(wino, "conv3d", conv3d)
    monkeypatch.setattr(wino, "weight_scale", lambda weight, bound: torch.tensor(bound))
    monkeypatch.setattr(wino, "eligible", lambda x, weight: x.dtype is weight.dtype)
    monkeypatch.setattr(wino, "_index", lambda device: 0)
    monkeypatch.setattr(wino, "_compiling_or_capturing", lambda torch: False)
    monkeypatch.setattr(wino, "_WARM", {(0, "float16")})
    monkeypatch.setitem(wino._STATE, "failed", None)
    monkeypatch.setattr(wino, "calls", calls, raising = False)
    return wino


def _marked_conv(wino):
    torch.manual_seed(0)
    conv = torch.nn.Conv3d(16, 8, 3)
    assert wino.mark_ltx2(torch.nn.ModuleList([conv, torch.nn.Conv3d(16, 8, 1)])) == 1
    wino._new_load([conv])
    return conv.to(F16), torch.randn(1, 16, 5, 6, 7).to(F16)


def test_the_fp16_decoder_takes_the_winograd_convolutions():
    from core.inference.diffusion_vae_winograd import _LTX2_ATTR

    pipe = _pipe("lowram")
    _speed(pipe)

    def marked(part):
        return {hasattr(m, _LTX2_ATTR) for m in part.modules() if isinstance(m, torch.nn.Conv3d)}

    assert marked(pipe.vae.decoder) == {True}
    assert marked(pipe.vae.encoder) == {False}
    kept = _pipe("bf16")
    _speed(kept)
    assert marked(kept.vae.decoder) == {False}


@pytest.mark.parametrize("bounded", [True, False], ids = ["after the norm", "measured"])
@pytest.mark.parametrize("pad", [(0, 1, 1), (0, 0, 0)], ids = ["zeros", "halo in x"])
def test_the_winograd_convolution_is_the_same_convolution(wino, pad, bounded):
    conv, x = _marked_conv(wino)
    with torch.inference_mode():
        got = wino.ltx2_conv(conv, x, conv.bias, pad, bounded)
        want = torch.nn.functional.conv3d(x.float(), conv.weight.float(), conv.bias.float(), 1, pad)
    assert got.dtype is F16 and got.shape == want.shape
    torch.testing.assert_close(got.float(), want, rtol = 1e-2, atol = 1e-2)
    assert wino.calls == [4.0 if bounded else float(x.abs().max())]


@pytest.mark.parametrize(
    "case", ["not marked", "no load", "switch", "fp32", "not finite", "too large", "grad"]
)
def test_the_winograd_convolution_leaves_the_rest_to_cudnn(wino, monkeypatch, case):
    conv, x = _marked_conv(wino)
    if case == "not marked":
        conv = torch.nn.Conv3d(16, 8, 3).to(F16)
    elif case == "no load":
        del conv._unsloth_wino_load
    elif case == "switch":
        monkeypatch.setenv("UNSLOTH_VAE_WINOGRAD_CUDA", "0")
    elif case == "fp32":  # the decoder after it fell back
        conv, x = conv.to(F32), x.to(F32)
    elif case == "not finite":
        x[0, 0, 0, 0, 0] = float("nan")
    elif case == "too large":
        x[0, 0, 0, 0, 0] = 2000.0
    with torch.set_grad_enabled(case == "grad"):
        assert wino.ltx2_conv(conv, x, conv.bias, (0, 1, 1), False) is None
    assert not wino.calls and wino._STATE["failed"] is None


def test_a_failing_kernel_ends_the_winograd_route_but_not_the_decode(wino, monkeypatch):
    conv, x = _marked_conv(wino)

    def fail(error):
        def conv3d(*args, **kwargs):
            wino.calls.append(1)
            raise error

        monkeypatch.setattr(wino, "conv3d", conv3d)
        with torch.inference_mode():
            assert wino.ltx2_conv(conv, x, conv.bias, (0, 1, 1), True) is None

    fail(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    assert wino._STATE["failed"] is None  # this call only
    fail(RuntimeError("no kernel"))
    assert "no kernel" in wino._STATE["failed"]
    fail(RuntimeError("no kernel"))
    assert len(wino.calls) == 2


def test_kernels_that_are_not_ready_stay_out_of_the_whole_load(wino, monkeypatch):
    monkeypatch.setattr(wino, "_WARM", set())
    monkeypatch.setattr(wino, "warm", lambda *a: pytest.fail("built inside a decode"))
    conv, x = _marked_conv(wino)

    def route():
        with torch.inference_mode():
            return wino.ltx2_conv(conv, x, conv.bias, (0, 1, 1), True) is not None

    assert route() is False
    wino._WARM.add((0, "float16"))
    assert route() is False  # the same seed keeps its pixels
    wino._new_load([conv])
    assert route() is True


@pytest.mark.parametrize("case", ["cold", "warm", "switch", "no triton", "not fp16"])
def test_the_load_builds_the_kernels_beside_the_first_request(wino, monkeypatch, case):
    monkeypatch.setattr(wino, "_WARM", {(0, "float16")} if case == "warm" else set())
    monkeypatch.setattr(wino, "kernels", lambda: None if case == "no triton" else object())
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_VAE_WINOGRAD_CUDA", "0")
    built = threading.Event()
    where = []

    def warm(device, dtype):
        where.append((threading.current_thread(), str(device), dtype))
        wino._WARM.add((0, "float16"))
        built.set()

    monkeypatch.setattr(wino, "warm", warm)
    monkeypatch.setattr(wino, "_note_cached", lambda *a: None)
    monkeypatch.setattr(wino, "_prepare_triton", lambda: None)
    monkeypatch.setattr(wino, "_device_scope", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(wino, "_wait_idle", lambda job: pytest.fail("waited for an idle card"))
    monkeypatch.setattr(wino, "_plan_race", lambda *a: pytest.fail("raced"))
    conv, _ = _marked_conv(wino)
    if case == "not fp16":
        conv.to(BF16)
    vae = types.SimpleNamespace(decoder = torch.nn.ModuleList([conv]))
    pipe = types.SimpleNamespace(vae = vae, _execution_device = "cuda:0")

    out = wino.bind_at_load(pipe)

    assert "error" not in out
    if case != "cold":
        assert "queued" not in out and not where
        return
    assert built.wait(10)
    ((thread, device, dtype),) = where
    assert thread is not threading.current_thread() and device == "cuda:0" and dtype is F16
