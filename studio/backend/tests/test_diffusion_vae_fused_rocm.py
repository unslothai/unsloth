# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_vae_fused as F  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]
_REAL_ROCM_TRITON_OK = F._rocm_triton_ok


@pytest.fixture
def rocm(monkeypatch):
    state = {"arch": "gfx1151"}
    try:
        import diffusers
        for name in (
            "AutoencoderKL",
            "AutoencoderKLWan",
            "AutoencoderKLQwenImage",
            "AutoencoderKLQwenImage21",
        ):
            getattr(diffusers, name, None)  # import before CUDA is faked available
    except ImportError:
        pass
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(F, "is_rocm_torch", lambda *_a, **_k: True)
    monkeypatch.setattr(F, "_gfx_arch", lambda *_a: state["arch"])
    monkeypatch.setattr(F, "_rocm_triton_ok", lambda: True)
    monkeypatch.setattr(F, "_toolchain_ok", lambda: True)
    monkeypatch.setattr(F, "_kernels", lambda: object())
    monkeypatch.delenv(F.VAE_FUSED_ENV, raising = False)
    monkeypatch.delenv(F.ROCM_ENV, raising = False)
    return state


def test_rocm_gate_measured_arch_only(rocm, monkeypatch):
    assert F.rocm_runtime_ok()
    assert not F.runtime_ok()
    for arch in ("gfx1201", "gfx1100", "gfx942", ""):
        rocm["arch"] = arch
        assert not F.rocm_runtime_ok(), arch
    rocm["arch"] = "gfx1151"
    monkeypatch.setenv(F.ROCM_ENV, "0")
    assert not F.rocm_runtime_ok()
    monkeypatch.delenv(F.ROCM_ENV)
    monkeypatch.setenv(F.VAE_FUSED_ENV, "0")
    assert not F.rocm_runtime_ok()


def test_rocm_gate_off_on_nvidia(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(F, "is_rocm_torch", lambda *_a, **_k: False)
    monkeypatch.setattr(F, "_gfx_arch", lambda *_a: "gfx1151")
    assert not F.rocm_runtime_ok()


def test_rocm_gate_needs_the_measured_triton(rocm, monkeypatch):
    monkeypatch.setattr(F, "_rocm_triton_ok", lambda: False)
    assert not F.rocm_runtime_ok()

    class Triton:
        __version__ = "3.7.1"

    monkeypatch.setitem(sys.modules, "triton", Triton)
    assert (
        not _REAL_ROCM_TRITON_OK.__wrapped__()
    )  # 3.7.x: runtime-bounded loops miscompile on gfx1151
    for ok, version in (
        (True, "3.8.0"),
        (True, "3.10.1"),
        (True, "3.6.0+rocm7.13.0"),
        (False, "3.5.1"),
        (False, "3.7.0"),
    ):
        Triton.__version__ = version
        assert _REAL_ROCM_TRITON_OK.__wrapped__() is ok, version


def test_rocm_device_check_reads_the_operand_card(monkeypatch):
    archs = {0: "gfx1151", 1: "gfx942"}
    monkeypatch.setattr(F, "_gfx_arch", lambda _t, index = None: archs[0 if index is None else index])
    F._rocm_device_ok.cache_clear()
    try:
        assert F._rocm_device_ok(0) and not F._rocm_device_ok(1)
    finally:
        F._rocm_device_ok.cache_clear()


def _qwen21():
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "AutoencoderKLQwenImage21"):
        pytest.skip("diffusers without AutoencoderKLQwenImage21")
    torch.manual_seed(0)
    return diffusers.AutoencoderKLQwenImage21(
        base_dim = 16, decoder_base_dim = 16, z_dim = 8, dim_mult = [1, 2, 2], num_res_blocks = 1, in_channels = 4,
        out_channels = 4, is_residual = True, temperal_downsample = [False, True], scale_factor_spatial = 8,
    ).eval()  # fmt: skip


def _qwen():
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    return diffusers.AutoencoderKLQwenImage(
        base_dim = 16, z_dim = 4, dim_mult = [1, 2, 2], num_res_blocks = 1, temperal_downsample = [False, True]
    ).eval()  # fmt: skip


def test_install_rocm_skips_offload_hooked_decoder(rocm, monkeypatch):
    _fake_kernel(monkeypatch)
    vae = _qwen21()
    next(
        m for m in vae.decoder.modules() if F._is_rms(m)
    )._hf_hook = object()  # accelerate's leaf hook marker
    assert not F.rocm_will_install(vae)
    assert F.install(vae) == 0 and not any("forward" in m.__dict__ for m in vae.modules())


def test_rocm_mixed_dtype_or_grad_runs_stock(rocm, monkeypatch):
    vae = _qwen21()
    norm = next(m for m in vae.decoder.modules() if F._is_rms(m))
    x = torch.randn(1, norm.gamma.shape[0], *(1, 4, 6)[-(norm.gamma.dim() - 1) :])
    assert F._rms_nchw_shape_ok(x, norm)
    assert not F._rms_nchw_shape_ok(
        x.to(torch.bfloat16), norm
    )  # stock promotes bf16 x fp32 gamma to fp32
    monkeypatch.setattr(F, "_rocm_device_ok", lambda _i: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with torch.no_grad():
        assert F._rms_nchw_fusable(x, norm)
    with torch.enable_grad():
        assert not F._rms_nchw_fusable(x, norm)


def _fake_kernel(monkeypatch):
    calls = []

    def fake(
        x,
        norm,
        act = True,
    ):
        if not F._rms_nchw_shape_ok(x, norm):
            return (
                F._torch().nn.functional.silu(type(norm).forward(norm, x))
                if act
                else type(norm).forward(norm, x)
            )
        calls.append(act)
        y = torch.nn.functional.normalize(x.float(), dim = 1) * norm.scale * norm.gamma.float()
        if isinstance(norm.bias, torch.Tensor):
            y = y + norm.bias.float()
        return (torch.nn.functional.silu(y) if act else y).to(x.dtype)

    monkeypatch.setattr(F, "rms_norm_act_nchw", fake)
    return calls


@pytest.mark.parametrize("make, z_shape", [(_qwen21, (1, 8, 1, 6, 5)), (_qwen, (1, 4, 1, 6, 5))])
def test_install_rocm_decoder_only_and_uninstall_restores(rocm, monkeypatch, make, z_shape):
    vae = make()
    z = torch.randn(z_shape)
    with torch.inference_mode():
        ref = vae.decode(z, return_dict = False)[0]
    calls = _fake_kernel(monkeypatch)
    n = F.install(vae)
    norms = [m for m in vae.decoder.modules() if F._is_rms(m)]
    assert n == len(norms) > 0
    assert F.install(vae) == n
    assert not getattr(
        vae, "_unsloth_vae_fused_installed", 0
    )  # NVIDIA-only consumers see no fused VAE
    assert not any("forward" in m.__dict__ for m in vae.encoder.modules())
    folded = [
        m for m in vae.decoder.modules() if isinstance(m, torch.nn.SiLU) and "forward" in m.__dict__
    ]
    assert folded and all(getattr(m, "_unsloth_vae_fused", False) for m in folded)
    with torch.inference_mode():
        out = vae.decode(z, return_dict = False)[0]
    assert (
        len(calls) == n
        and calls.count(True) == n - calls.count(False)
        and calls.count(True) > calls.count(False)
    )
    assert torch.allclose(out, ref, atol = 1e-5)
    F.uninstall(vae)
    assert not any("forward" in m.__dict__ for m in vae.modules())
    with torch.inference_mode():
        assert torch.equal(vae.decode(z, return_dict = False)[0], ref)


def test_install_rocm_skips_other_classes_and_archs(rocm, monkeypatch):
    _fake_kernel(monkeypatch)
    diffusers = pytest.importorskip("diffusers")
    kl = diffusers.AutoencoderKL(
        block_out_channels = (32, 64), down_block_types = ("DownEncoderBlock2D",) * 2,
        up_block_types = ("UpDecoderBlock2D",) * 2, latent_channels = 4, norm_num_groups = 32, layers_per_block = 1,
    )  # fmt: skip
    assert F.install(kl) == 0 and not any("forward" in m.__dict__ for m in kl.modules())
    rocm["arch"] = "gfx1201"
    vae = _qwen21()
    assert F.install(vae) == 0 and not any("forward" in m.__dict__ for m in vae.modules())


def test_frames_that_an_upsampler_hands_over_permuted_take_the_kernel(rocm, monkeypatch):
    wan = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_wan")
    norm = wan.WanRMS_norm(8, images = False)
    x = torch.randn(1, 2, 8, 6, 10).permute(0, 2, 1, 3, 4)
    seen = []
    monkeypatch.setattr(F, "_rms_nchw_fusable", lambda y, _n: seen.append(y.is_contiguous()))
    want = torch.nn.functional.silu(type(norm).forward(norm, x))
    got = F.rms_norm_act_nchw(x, norm, act = True)
    assert torch.allclose(got, want, atol = 1e-6) and seen == [True]


def test_a_wan_clip_decodes_the_same_through_the_norm_pass(rocm, monkeypatch):
    """Several latent frames, so the decoder's caches of earlier frames are used too."""
    calls = _fake_kernel(monkeypatch)
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLWan(
        base_dim = 16, z_dim = 4, dim_mult = [1, 2], num_res_blocks = 1, temperal_downsample = [True]
    ).eval()
    z = torch.randn(1, 4, 3, 6, 10)
    with torch.inference_mode():
        ref = vae.decode(z, return_dict = False)[0]
        assert F.install(vae) > 0
        out = vae.decode(z, return_dict = False)[0]
    assert ref.shape[2] > 1 and torch.allclose(out, ref, atol = 1e-5)
    assert calls
    F.uninstall(vae)
    with torch.inference_mode():
        assert torch.equal(vae.decode(z, return_dict = False)[0], ref)


def test_rocm_nonfusable_input_runs_stock_and_is_counted(rocm):
    vae = _qwen21()
    norm = next(m for m in vae.decoder.modules() if F._is_rms(m))
    x = torch.randn(1, norm.gamma.shape[0], 1, 6, 10).transpose(3, 4)
    before = F.ENGAGED.get("rocm_rms_stock", 0)
    out = F.rms_norm_act_nchw(x, norm, act = True)
    assert F.ENGAGED.get("rocm_rms_stock", 0) == before + 1
    want = torch.nn.functional.silu(type(norm).forward(norm, x))
    assert torch.allclose(out, want, atol = 1e-6)  # the frames are put in order first


def test_rocm_fused_planned_keeps_vae_compile_off(monkeypatch):
    from core.inference import diffusion_speed as S

    class Pipe:
        vae = object()
        transformer = object()

    class Unet(Pipe):
        unet = (
            object()
        )  # a U-Net always compiles its VAE decode: the control that flips with the ROCm plan

    monkeypatch.setattr(S, "_fused_vae_planned", lambda _p: False)
    monkeypatch.setattr(S, "_denoiser_unet", lambda p: getattr(p, "unet", None))
    monkeypatch.delenv(S.COMPILE_VAE_ENV, raising = False)
    monkeypatch.setattr(F, "rocm_will_install", lambda _v: False)
    assert S._vae_decode_compile_allowed(Unet(), "default") is True
    monkeypatch.setattr(F, "rocm_will_install", lambda _v: True)
    assert S._rocm_fused_vae_planned(Unet()) is True
    assert S._vae_decode_compile_allowed(Unet(), "default") is False
    monkeypatch.setenv(S.COMPILE_VAE_ENV, "1")
    assert S._rocm_fused_vae_planned(Unet()) is False


_KERNEL_CHILD = textwrap.dedent(
    """
    import copy, sys, torch
    sys.path.insert(0, sys.argv[1])
    from core.inference import diffusion_vae_fused as F
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import QwenImage21RMS_norm
    F._rms_nchw_fusable = F._rms_nchw_shape_ok  # CPU tensors under the interpreter
    torch.manual_seed(0)
    worst = 0.0
    for shape, images, bias in (((2, 20, 1, 9, 13), False, False), ((1, 40, 3, 5, 7), False, True),
                                ((1, 16, 8, 8), True, False), ((1, 3, 1, 300, 1), False, False)):
        norm = QwenImage21RMS_norm(shape[1], images = images, bias = bias)
        with torch.no_grad():
            norm.gamma.copy_(1 + 0.2 * torch.randn_like(norm.gamma))
            if bias:
                norm.bias.copy_(torch.randn_like(norm.bias))
        x = torch.randn(shape) * 3 + 0.5
        for act in (True, False):
            ref = type(norm).forward(norm, x)
            ref = torch.nn.functional.silu(ref) if act else ref
            with torch.no_grad():
                out = F.rms_norm_act_nchw(x, norm, act)
            assert out.shape == x.shape and out.is_contiguous() and out.dtype == x.dtype
            worst = max(worst, float((out - ref).abs().max()))
        xb = x.to(torch.bfloat16)
        nb = copy.deepcopy(norm).to(torch.bfloat16)
        n32 = copy.deepcopy(nb).float()  # the same bf16 weights, fp32 math
        with torch.no_grad():
            ref32 = torch.nn.functional.silu(type(n32).forward(n32, xb.float()))
            stock = torch.nn.functional.silu(type(nb).forward(nb, xb)).float()
            fused = F.rms_norm_act_nchw(xb, nb, True).float()
        # bf16: one rounding, so no further from the fp32 math than the stock chain
        assert (fused - ref32).norm() <= (stock - ref32).norm() * 1.01, ((fused - ref32).norm(), (stock - ref32).norm())
    nan_norm = QwenImage21RMS_norm(4, images = False)
    xn = torch.randn(1, 4, 1, 2, 3)
    xn[0, 1, 0, 1, 2] = float("nan")
    with torch.no_grad():
        got = F.rms_norm_act_nchw(xn, nan_norm, False)
        want = type(nan_norm).forward(nan_norm, xn)
    assert torch.equal(got.isnan(), want.isnan()), (got, want)  # the whole pixel is NaN, like F.normalize
    assert F.ENGAGED.get("rocm_rms_act", 0) >= 4 and F.ENGAGED.get("rocm_rms", 0) >= 4
    assert worst < 1e-5, worst
    print("OK", worst)
    """
)


def _version(mod) -> tuple:
    import re
    m = re.match(r"(\d+)\.(\d+)", str(getattr(mod, "__version__", "")))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def test_rms_nchw_kernel_matches_stock_module_interpreted(tmp_path):
    triton = pytest.importorskip("triton")
    pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage21")
    import numpy

    if _version(triton) < (3, 7) and _version(numpy) >= (2, 4):
        # Triton < 3.7 interpreter fails on NumPy >= 2.4 (triton#9171, fixed by #9172).
        pytest.skip("Triton interpreter before 3.7 with NumPy >= 2.4")
    script = tmp_path / "child.py"
    script.write_text(_KERNEL_CHILD, encoding = "utf-8")
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
    }
    r = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_install_rocm_skips_diffusers_offload_hooked_decoder(rocm, monkeypatch):
    hooks = pytest.importorskip("diffusers.hooks.hooks")
    _fake_kernel(monkeypatch)
    vae = _qwen21()
    norm = next(m for m in vae.decoder.modules() if F._is_rms(m))
    # diffusers leaf group offload owns the norm's forward slot without setting `_hf_hook`.
    hooks.HookRegistry.check_if_exists_or_initialize(norm).register_hook(
        hooks.ModelHook(), "group_offloading"
    )
    hooked = norm.forward
    assert not F.rocm_will_install(vae)
    assert F.install(vae) == 0 and norm.forward is hooked


def test_rocm_trainable_bias_runs_stock(rocm, monkeypatch):
    diffusers = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage21")
    norm = diffusers.QwenImage21RMS_norm(8, images = False, bias = True)
    norm.gamma.requires_grad_(False)
    x = torch.randn(1, 8, 1, 4, 6)
    monkeypatch.setattr(F, "_rocm_device_ok", lambda _i: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with torch.no_grad():
        assert F._rms_nchw_fusable(x, norm)
    with torch.enable_grad():
        assert not F._rms_nchw_fusable(x, norm)


def test_rocm_affine_length_must_match_channels(rocm):
    diffusers = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage21")
    norm = diffusers.QwenImage21RMS_norm(1, images = False, bias = True)
    x = torch.randn(
        1, 16, 1, 4, 6
    )  # stock broadcasts a one-element gamma / bias; the kernel would read past it
    assert not F._rms_nchw_shape_ok(x, norm)
    assert F._rms_nchw_shape_ok(torch.randn(1, 1, 1, 4, 6), norm)
    image_norm = diffusers.QwenImage21RMS_norm(
        3, images = True
    )  # gamma (3, 1, 1): on a 5D x stock scales T
    assert not F._rms_nchw_shape_ok(torch.randn(1, 3, 3, 1, 1), image_norm)
    assert F._rms_nchw_shape_ok(torch.randn(1, 3, 4, 4), image_norm)


def test_rocm_strided_affine_runs_stock(rocm):
    diffusers = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_qwenimage21")
    norm = diffusers.QwenImage21RMS_norm(4, images = True)
    x = torch.randn(1, 4, 3, 5)
    assert F._rms_nchw_shape_ok(x, norm)
    norm.gamma = torch.nn.Parameter(
        torch.randn(8, 1, 1)[::2]
    )  # stride 2 along C: the kernel reads unit stride
    assert not norm.gamma.is_contiguous() and not F._rms_nchw_shape_ok(x, norm)


def test_rocm_install_skips_whole_model_offload(rocm, monkeypatch):
    _fake_kernel(monkeypatch)
    vae = _qwen21()
    vae._hf_hook = object()
    assert not F.rocm_will_install(vae)
    assert F.install(vae) == 0


def test_rocm_install_reads_the_decoders_card(rocm, monkeypatch):
    archs = {0: "gfx942", 1: "gfx1151"}
    monkeypatch.setattr(F, "_gfx_arch", lambda _t, index = None: archs[0 if index is None else index])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    vae = _qwen21()
    monkeypatch.setattr(F, "_module_card", lambda _m: 1)
    assert F.rocm_will_install(vae)
    archs[0], archs[1] = "gfx1151", "gfx942"
    assert not F.rocm_will_install(vae)
