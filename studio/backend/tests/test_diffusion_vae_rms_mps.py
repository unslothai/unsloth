# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MPS VAE RMS norm without the fp32 activation copy: bit-identical to stock, installed only on an MPS target."""

import importlib
import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from core.inference import diffusion_vae_rms_mps as R  # noqa: E402

MPS = types.SimpleNamespace(backend = "mps", device = "mps")


def _norm_classes():
    out = []
    for mod, name in (
        ("autoencoder_kl_wan", "WanRMS_norm"),
        ("autoencoder_kl_qwenimage", "QwenImageRMS_norm"),
        ("autoencoder_kl_qwenimage21", "QwenImage21RMS_norm"),
    ):
        try:
            m = importlib.import_module(f"diffusers.models.autoencoders.{mod}")
        except ImportError:  # QwenImage21 is diffusers >= 0.41
            continue
        if hasattr(m, name) and R._stock_upcasts(getattr(m, name)(8)):
            out.append(getattr(m, name))
    return out


def _classes():
    out = _norm_classes()
    if not out:
        pytest.skip("diffusers < 0.41 normalizes in 16 bits: its norms stay stock")
    return out


class _Vae(torch.nn.Module):
    def __init__(self, norms):
        super().__init__()
        self.norms = torch.nn.ModuleList(norms)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(R.ENV, raising = False)
    R.STATS.update(calls = 0, stock_calls = 0)


def _make(
    cls,
    dim,
    dtype,
    *,
    channel_first = True,
    images = True,
    bias = False,
):
    g = torch.Generator().manual_seed(dim)
    norm = cls(dim, channel_first = channel_first, images = images, bias = bias)
    with torch.no_grad():
        norm.gamma.copy_(torch.randn(norm.gamma.shape, generator = g) * 0.5 + 1)
        if bias:
            norm.bias.copy_(torch.randn(norm.bias.shape, generator = g) * 0.1)
    return norm.to(dtype)


def _input(shape, dtype):
    g = torch.Generator().manual_seed(sum(shape))
    x = torch.randn(shape, generator = g) * 4
    x[..., :1] = 0  # an all-zero position exercises the eps clamp
    return x.to(dtype)


@pytest.mark.parametrize("cls", _norm_classes(), ids = lambda c: c.__name__)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "channel_first,images,bias,shape",
    [
        (True, False, False, (1, 96, 2, 9, 13)),  # video, causal conv layout
        (True, True, False, (2, 384, 17, 11)),  # image layout (attention block)
        (True, False, True, (1, 64, 1, 8, 8)),
        (False, True, True, (3, 5, 48)),  # channel-last head norm
    ],
)
def test_bit_identical_to_stock(cls, dtype, channel_first, images, bias, shape):
    norm = _make(
        cls,
        shape[1] if channel_first else shape[-1],
        dtype,
        channel_first = channel_first,
        images = images,
        bias = bias,
    )
    x = _input(shape, dtype)
    with torch.no_grad():
        ref = norm(x)
        assert R.install(_Vae([norm]), MPS) == 1
        out = norm(x)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert torch.equal(out, ref)
    assert R.STATS["calls"] == 1


def test_fp32_input_keeps_stock_forward():
    (cls,) = _classes()[:1]
    norm = _make(cls, 32, torch.float32)
    x = _input((1, 32, 1, 4, 4), torch.float32)
    ref = norm(x)
    R.install(_Vae([norm]), MPS)
    assert torch.equal(norm(x), ref)
    assert R.STATS == {"calls": 0, "stock_calls": 1}


@pytest.mark.parametrize("backend", ["cuda", "rocm", "cpu", "xpu", None])
def test_installs_only_on_mps(backend):
    norms = [_make(c, 16, torch.bfloat16) for c in _classes()]
    target = types.SimpleNamespace(backend = backend, device = backend)
    assert R.install(_Vae(norms), target) == 0
    assert not any("forward" in vars(n) for n in norms)


def test_kill_switch(monkeypatch):
    monkeypatch.setenv(R.ENV, "0")
    assert R.install(_Vae([_make(c, 16, torch.bfloat16) for c in _classes()]), MPS) == 0


def test_idempotent_uninstall_and_other_modules_untouched():
    norms = [_make(c, 16, torch.bfloat16) for c in _classes()]
    other = torch.nn.GroupNorm(4, 16)
    vae = _Vae(norms + [other])
    assert R.install(vae, MPS) == len(norms)
    assert R.install(vae, MPS) == 0
    assert "forward" not in vars(other)
    assert R.uninstall(vae) == len(norms)
    assert not any("forward" in vars(n) for n in norms)


@pytest.mark.parametrize("gamma_dtype", [torch.bfloat16, torch.float32])
def test_broadcasting_or_promoting_affine_matches_stock(gamma_dtype):
    # an image-layout norm fed a 5-D input broadcasts to a bigger tensor; an fp32 gamma promotes: both stay stock
    norm = _make(_classes()[0], 8, torch.bfloat16, images = True)
    norm.gamma.data = norm.gamma.data.to(gamma_dtype)
    x = _input((1, 8, 1, 3, 3), torch.bfloat16)
    with torch.no_grad():
        ref = norm(x)
        R.install(_Vae([norm]), MPS)
        out = norm(x)
    assert out.shape == ref.shape and out.dtype == ref.dtype and torch.equal(out, ref)


def test_skips_a_norm_another_layer_already_replaced():
    norm = _make(_classes()[0], 16, torch.bfloat16)
    norm.forward = lambda x: x
    assert R.install(_Vae([norm]), MPS) == 0


class _Fp32Tensors(TorchDispatchMode):
    """Counts new fp32 tensors the size of the activation (the stock upcast copy and the fp32 quotient)."""

    def __init__(self, numel):
        super().__init__()
        self.numel, self.count = numel, 0

    def __torch_dispatch__(
        self,
        func,
        types_,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if (
                isinstance(t, torch.Tensor)
                and t.dtype == torch.float32
                and t.numel() == self.numel
                and t.untyped_storage().nbytes() >= 4 * self.numel  # not the norm's expand_as view
            ):
                self.count += 1
        return out


def test_no_activation_sized_fp32_tensor():
    norm = _make(_classes()[0], 64, torch.bfloat16, images = False)
    x = _input((1, 64, 1, 16, 16), torch.bfloat16)
    with torch.no_grad():
        with _Fp32Tensors(x.numel()) as stock:
            norm(x)
        R.install(_Vae([norm]), MPS)
        with _Fp32Tensors(x.numel()) as head:
            norm(x)
    assert stock.count == 2 and head.count == 0


def _tiny_qwen21():
    cls = getattr(diffusers, "AutoencoderKLQwenImage21", None)
    if cls is None:
        pytest.skip("diffusers lacks AutoencoderKLQwenImage21")
    torch.manual_seed(0)
    return (
        cls(
            base_dim = 16,
            decoder_base_dim = 24,
            z_dim = 8,
            dim_mult = [1, 2, 2],
            num_res_blocks = 1,
            temperal_downsample = [False, True],
            latents_mean = [0.0] * 8,
            latents_std = [1.0] * 8,
            scale_factor_spatial = 8,
        )
        .to(torch.bfloat16)
        .eval()
    )


def test_whole_qwen21_decode_bit_identical():
    vae = _tiny_qwen21()
    z = torch.randn(1, 8, 1, 6, 5, generator = torch.Generator().manual_seed(1)).to(torch.bfloat16)
    with torch.no_grad():
        ref = vae.decode(z).sample
        n = R.install(vae, MPS)
        out = vae.decode(z).sample
    assert n > 0 and R.STATS["calls"] > 0
    assert torch.equal(out, ref)


class WanRMS_norm(torch.nn.Module):
    """diffusers < 0.41's forward: F.normalize in 16 bits, no fp32 upcast."""

    def __init__(self, dim):
        super().__init__()
        self.channel_first, self.scale = True, dim**0.5
        self.gamma = torch.nn.Parameter(torch.ones(dim, 1, 1, 1))
        self.bias = 0.0

    def forward(self, x):
        return torch.nn.functional.normalize(x, dim = 1) * self.scale * self.gamma + self.bias


def test_norm_without_stock_upcast_stays_stock():
    norm = WanRMS_norm(16).to(torch.bfloat16)
    assert R.install(_Vae([norm]), MPS) == 0
    assert "forward" not in vars(norm)


def test_autograd_input_keeps_stock_forward():
    norm = _make(_classes()[0], 16, torch.bfloat16)
    x = _input((1, 16, 1, 4, 4), torch.bfloat16).requires_grad_()
    ref = norm(x)
    R.install(_Vae([norm]), MPS)
    out = norm(x)
    out.sum().backward()
    assert torch.equal(out, ref) and x.grad is not None
    assert R.STATS == {"calls": 0, "stock_calls": 1}
