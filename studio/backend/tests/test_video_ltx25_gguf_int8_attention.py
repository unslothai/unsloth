# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 GGUF on a Ryzen AI Max or an RX 9000 card under Linux: once all its layers multiply in INT8, the load gives
the video self-attention of the full-size stage the INT8 kernel, as it does for the INT8 file. CPU: a tiny real denoiser
with packed layers, a faked card."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")
gguf_utils = pytest.importorskip("diffusers.quantizers.gguf.utils")

_TESTS = str(Path(__file__).resolve().parent)
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)
from test_diffusion_int8_attention_dispatch import _clean, card  # noqa: E402, F401 - fixtures by name
from test_video_backend import (  # noqa: E402, F401
    _assume_the_restricted_load_is_available,
    _FakeTransformer,
    _pin_video_fetch_to_the_named_repo,
    _roomy_host_ram,
    fake_runtime,
)
from test_video_ltx25_rocm_int8_attention import (  # noqa: E402, F401
    LAYERS,
    SWITCH,
    TARGET,
    _load_attention,
    _Pipe,
    _render,
    _routed,
    radeon,
)

from core.inference import diffusion_gguf_w8a8 as W  # noqa: E402
from core.inference import diffusion_int8_attention as I  # noqa: E402
from core.inference import diffusion_int8_attention_dispatch as D  # noqa: E402
from core.inference import diffusion_native_w8a8_cuda as cuda_rotq  # noqa: E402

T = gguf.GGMLQuantizationType
ATTN1 = {f"transformer_blocks.{i}.attn1": 8192 for i in range(LAYERS)}


def _pack(lin, kind):
    raw = gguf.quants.quantize(lin.weight.detach().float().numpy(), kind)
    packed = gguf_utils.GGUFLinear(
        lin.in_features,
        lin.out_features,
        bias = lin.bias is not None,
        compute_dtype = torch.bfloat16,
    )
    packed.weight = gguf_utils.GGUFParameter(torch.from_numpy(raw.copy()), quant_type = kind)
    packed.bias = lin.bias
    return packed


@pytest.fixture
def gguf_pipe(monkeypatch):
    # the tiny layers are 32 wide; the real kernels take groups of 256
    monkeypatch.setattr(cuda_rotq, "shape_ok", lambda *_a: True)
    monkeypatch.setattr(cuda_rotq, "gemm_shape_ok", lambda *_a: True)
    from core.inference import diffusion_transformer_quant as tq

    monkeypatch.setattr(tq, "DEFAULT_MIN_LINEAR_FEATURES", 32)

    def make(dense = "", upsampler = "upsampler"):
        pipe = _Pipe(upsampler = upsampler, quant = None)
        dit = pipe.transformer
        for name, lin in list(dit.named_modules()):
            # the audio's 16-wide layers do not fill a GGUF block; the INT8 build leaves them alone too
            if type(lin) is torch.nn.Linear and lin.in_features % 32 == 0:
                parent, _, leaf = name.rpartition(".")
                kind = T.F16 if name == dense else T.Q8_0
                setattr(dit.get_submodule(parent), leaf, _pack(lin, kind))
        return pipe

    return make


def _load(pipe, **kwargs):
    """The two steps of a load: the attention pick, then the marks and the second look."""
    assert _load_attention(pipe, **kwargs) is None and not _routed(pipe)
    W.mark(pipe.transformer, "ltx-2.5")
    return D.install_ltx2_gguf(pipe, TARGET)


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1200", "gfx1201"])
def test_the_gguf_takes_it_once_its_layers_multiply_in_int8(radeon, gguf_pipe, arch):  # noqa: F811
    seen = radeon(arch)
    pipe = gguf_pipe()
    assert _load(pipe) == LAYERS
    assert _routed(pipe) == ATTN1
    assert {(s["heads"], s["head_dim"], s["timed"]) for s in seen} == {(2, 16, True)}


@pytest.mark.parametrize(
    "arch, platform",
    [("gfx1100", "linux"), ("gfx1151", "win32"), ("gfx1200", "win32"), ("gfx1201", "win32")],
)
def test_cards_not_measured_with_the_gguf_keep_their_attention(
    radeon,  # noqa: F811
    gguf_pipe,
    arch,
    platform,
):
    seen = radeon(arch, platform)
    pipe = gguf_pipe()
    assert _load(pipe) == 0
    assert not _routed(pipe) and not seen


@pytest.mark.parametrize("arch", ["gfx1151", "gfx1201"])
@pytest.mark.parametrize(
    "case", ["mixed", "lora", "one stage", "unmarked", "switch", "kernel off", "speed off"]
)
def test_other_ggufs_and_loads_keep_their_attention(radeon, gguf_pipe, monkeypatch, case, arch):  # noqa: F811
    from core.inference.video_lora import LORAS_BAKED_ATTR

    seen = radeon(arch)
    pipe = gguf_pipe(
        dense = "transformer_blocks.1.ff.net.2" if case == "mixed" else "",
        upsampler = None if case == "one stage" else "upsampler",
    )
    dit = pipe.transformer
    W.mark(dit, "ltx-2.5")
    if case == "mixed":
        assert W._marked(dit) and not W.whole(dit)
    elif case == "lora":
        setattr(dit, LORAS_BAKED_ATTR, True)
    elif case == "unmarked":  # what a failed start check leaves behind
        W.unmark(dit)
    elif case == "switch":
        monkeypatch.setenv(SWITCH, "0")
    elif case == "kernel off":
        monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL", "0")
    assert D.install_ltx2_gguf(pipe, TARGET, speed_active = case != "speed off") == 0
    assert not _routed(pipe) and not seen


def test_the_8_gb_rx_9060_xt_keeps_its_attention(radeon, gguf_pipe, monkeypatch):  # noqa: F811
    """Its GGUF multiplies in 16 bits (``diffusion_gguf_w8a8``), so no layer carries the INT8 mark."""
    from types import SimpleNamespace

    from core.inference import diffusion_gguf_compile, rocm_bf16

    seen = radeon("gfx1200")
    monkeypatch.setattr(rocm_bf16, "_device_gfx_arch", lambda *_a: "gfx1200")
    monkeypatch.setattr(diffusion_gguf_compile, "is_forward_patched", lambda: True)
    monkeypatch.setattr(W, "_rdna", lambda: object())  # a Radeon: nothing to build ahead
    monkeypatch.setattr(W, "_multiply_refusal", lambda *_a: None)
    target = SimpleNamespace(
        device = "cuda", torch_device = "cuda:0", backend = "rocm", dtype = torch.bfloat16
    )
    family = SimpleNamespace(name = "ltx-2.5")
    for gib, layers in ((8, 0), (16, LAYERS)):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *_a, total = gib << 30: SimpleNamespace(total_memory = total, gcnArchName = "gfx1200"),
        )
        pipe = gguf_pipe()
        assert bool(W.install(pipe.transformer, family, target)) is bool(layers)
        assert D.install_ltx2_gguf(pipe, TARGET) == layers
        assert len(_routed(pipe)) == layers == len(seen)


def test_a_plain_denoiser_is_not_looked_at_again(radeon, monkeypatch):  # noqa: F811
    radeon("gfx1151")
    pipe = _Pipe()  # the INT8 file took its route in the first look
    assert _load_attention(pipe) == I.BACKEND
    monkeypatch.setattr(D, "install", lambda *_a, **_k: pytest.fail("a second look"))
    assert D.install_ltx2_gguf(pipe, TARGET) == 0
    assert _routed(pipe) == ATTN1


@pytest.mark.parametrize(
    "attention, marked, asked",
    [(None, 480, True), ("auto", 480, True), ("native", 480, False), (None, 0, False)],
)
def test_the_load_looks_again_after_the_marks(
    fake_runtime,  # noqa: F811
    tmp_path,
    monkeypatch,
    attention,
    marked,
    asked,
):
    """The real ``load_pipeline``: attention pick, marks, second look, and the status names the kernel."""
    from core.inference import diffusion_autoopt as autoopt
    from core.inference import video_ltx25
    from core.inference.video import VideoBackend

    order: list = []
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SDPA_PIN", "0")
    monkeypatch.setattr(W, "install", lambda *_a, **_k: order.append("marks") or marked)
    monkeypatch.setattr(
        D, "install_ltx2_gguf", lambda _pipe, target, **_k: order.append(str(target.dtype)) or 48
    )
    monkeypatch.setattr(video_ltx25, "load_ltx25_transformer", lambda *_a, **_k: _FakeTransformer())
    monkeypatch.setattr(autoopt, "run_speed_layer", lambda *_a, **_k: {"compiled_dequant": True})
    name = "ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"
    (tmp_path / name).write_bytes(b"weights")
    backend = VideoBackend()
    status = backend.load_pipeline(
        str(tmp_path),
        gguf_filename = name,
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        attention_backend = attention,
        _load_token = backend._load_token,
    )
    assert order[0] == "marks" and len(order) == (2 if asked else 1)
    assert (status["attention_backend"] == I.BACKEND) is asked
