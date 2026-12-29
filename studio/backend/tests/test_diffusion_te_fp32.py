# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import os
import subprocess
import sys
import threading
import types
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_te_fp32 as te32  # noqa: E402
from core.inference import diffusion_te_fused as te_fused  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]


def _family(name):
    for fam in families._FAMILIES:
        if fam.name == name:
            return fam
    raise AssertionError(f"no family {name}")


def _measured_family(name, sizes = (64,)):
    return dataclasses.replace(_family(name), te_fp16_weights = sizes)


def _tiny_qwen3(seed = 0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 160,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        max_position_embeddings = 128,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        # the outlier channel klein's encoder carries
        model.model.embed_tokens.weight[:, 3] = 4096.0
    return model


def _hidden(model, ids):
    # Layer outputs are hooked because what leaves the model is in the stored dtype.
    got = []

    def grab(module, args, out):
        got.append((out[0] if isinstance(out, tuple) else out).float())

    handles = [layer.register_forward_hook(grab) for layer in model.model.layers]
    try:
        with torch.no_grad():
            model(input_ids = ids, attention_mask = torch.ones_like(ids))
    finally:
        for h in handles:
            h.remove()
    return torch.stack(got)


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def test_klein_family_is_eligible_for_fp32_encode():
    assert _family("flux.2-klein").te_fp32_compute is True
    assert _family("flux.3-klein").te_fp32_compute is True
    assert _family("qwen-image-2.1").te_fp32_compute is True
    assert _family("moss-image").te_fp32_compute is True
    assert _family("flux.1").te_fp32_compute is False


def test_zimage_offers_the_fp32_encode(monkeypatch):
    assert _family("flux.3-klein-base").te_fp32_compute is False
    assert _family("krea-2").te_fp32_compute is False
    ref = _tiny_qwen3().model
    enc = copy.deepcopy(ref).to(torch.bfloat16)
    bf16 = copy.deepcopy(enc)
    pipe = type("Pipe", (), {})()
    pipe.text_encoder = enc
    monkeypatch.setenv(te32.TE_FP32_ENV, "1")
    assert te32.apply_te_fp32(pipe, family = _family("z-image"))["applied"]["text_encoder"] > 0
    ids = torch.randint(0, 256, (2, 20))
    mask = torch.ones_like(ids, dtype = torch.bool)
    mask[1, 12:] = False

    def encode(model):
        with torch.no_grad():
            h = model(input_ids = ids, attention_mask = mask, output_hidden_states = True).hidden_states[
                -2
            ]
        assert h.dtype == torch.bfloat16 or model is ref
        return torch.cat([h[i][mask[i]] for i in range(2)]).float()[:, 4:]

    want = encode(ref)
    assert _rel(encode(enc), want) < _rel(encode(bf16), want)


def test_installed_encoder_matches_fp32_reference():
    ids = torch.randint(0, 256, (1, 24))
    ref = _tiny_qwen3()
    fp32 = copy.deepcopy(ref).float()
    stock = copy.deepcopy(ref).to(torch.bfloat16)
    patched = copy.deepcopy(ref).to(torch.bfloat16)
    n = te32.install_te_fp32(patched)
    assert n == sum(1 for m in patched.modules() if type(m) is torch.nn.Linear)
    assert all(p.dtype == torch.bfloat16 for p in patched.parameters())
    want = _hidden(fp32, ids)
    err_patched = _rel(_hidden(patched, ids), want)
    err_stock = _rel(_hidden(stock, ids), want)
    assert err_patched < 2e-3, err_patched
    assert err_stock > 4 * err_patched, (err_stock, err_patched)


def test_outputs_leave_in_the_stored_dtype():
    # Qwen-Image-2.1 takes its latent dtype from prompt_embeds, so outputs must not be fp32.
    ids = torch.randint(0, 256, (1, 12))
    model = _tiny_qwen3().to(torch.bfloat16)
    te32.install_te_fp32(model)
    with torch.no_grad():
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), output_hidden_states = True)
    assert out.logits.dtype == torch.bfloat16
    assert {h.dtype for h in out.hidden_states} == {torch.bfloat16}
    with torch.no_grad():
        inner = model.model(input_ids = ids, attention_mask = torch.ones_like(ids))
    assert inner.last_hidden_state.dtype == torch.bfloat16


def test_selective_hidden_states_leave_in_the_stored_dtype():
    # Qwen-Image-2.1 / FLUX.3 encode through diffusion_te_select, which records inside the encoder.
    from core.inference.diffusion_te_select import run_selected

    ids = torch.randint(0, 256, (1, 12))
    model = _tiny_qwen3().to(torch.bfloat16)
    te32.install_te_fp32(model)

    def call():
        with torch.no_grad():
            return model(
                input_ids = ids, attention_mask = torch.ones_like(ids), output_hidden_states = True
            )

    from core.inference import diffusion_te_select as sel

    before = sel.call_count()
    out = run_selected(model, (2, -1), call, last_pre_norm = True)
    assert sel.call_count() == before + 1  # the selective path ran, not the stock fallback
    assert out.hidden_states[2].dtype == torch.bfloat16
    assert out.hidden_states[-1].dtype == torch.bfloat16


def test_install_is_idempotent_and_skips_quantised_linears():
    model = _tiny_qwen3().to(torch.bfloat16)

    class _QuantLinear(torch.nn.Linear):
        pass

    model.model.layers[0].mlp.down_proj.__class__ = _QuantLinear
    first = te32.install_te_fp32(model)
    assert te32.install_te_fp32(model) == first
    assert "forward" not in model.model.layers[0].mlp.down_proj.__dict__
    assert "forward" in model.model.layers[0].mlp.up_proj.__dict__


def test_split_bf16_gemm_tracks_fp32():
    torch.manual_seed(0)
    x = torch.randn(32, 64) * 40.0
    x[:, 5] = 16391.75
    w = (torch.randn(48, 64) * 0.05).to(torch.bfloat16)
    want = x @ w.float().t()

    def emulated_mm(a, b):  # bf16 inputs, fp32 accumulate and output (CPU has no mm.dtype kernel)
        return a.float() @ b.float()

    got = te32.split_bf16_linear(x, w, mm = emulated_mm)
    bf16 = x.to(torch.bfloat16).float() @ w.float().t()
    assert got.dtype == torch.float32
    assert _rel(got, want) < 1e-5
    assert _rel(bf16, want) > 100 * _rel(got, want)


class _Pipe:
    def __init__(self, enc):
        self.text_encoder = enc


def test_apply_is_opt_in_and_respects_family_and_quant(monkeypatch):
    klein, other = _family("flux.2-klein"), _family("flux.1")
    enc = _tiny_qwen3().to(torch.bfloat16)
    monkeypatch.delenv(te32.TE_FP32_ENV, raising = False)
    assert "skipped" in te32.apply_te_fp32(_Pipe(enc), family = klein)
    assert not getattr(enc, "_unsloth_te_fp32", None)
    monkeypatch.setenv(te32.TE_FP32_ENV, "1")
    assert "skipped" in te32.apply_te_fp32(_Pipe(enc), family = other)
    assert "skipped" in te32.apply_te_fp32(_Pipe(enc), family = klein, te_quant = "int8")
    assert not getattr(enc, "_unsloth_te_fp32", None)
    out = te32.apply_te_fp32(_Pipe(enc), family = klein)
    assert out["applied"]["text_encoder"] > 0


def test_load_path_installs_before_placement():
    src = (BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8")
    call = src.index("                    apply_te_fp32(\n")
    assert src.index("te_outcome = quantize_text_encoders(") < call
    assert call < src.index("refined_plan = refine_memory_plan_for_components(")


@pytest.mark.parametrize("value", ["0", "off", None])
def test_encoder_untouched_when_off_or_without_the_gemm(monkeypatch, value):
    # None: the default on a device it is not measured on (the CPU)
    if value is None:
        monkeypatch.delenv(te32.TE_FP32_ENV, raising = False)
    else:
        monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: True)
        monkeypatch.setenv(te32.TE_FP32_ENV, value)
    ids = torch.randint(0, 256, (2, 24))
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc = copy.deepcopy(ref)
    te32.apply_te_fp32(_Pipe(enc), family = _family("flux.2-klein"), te_quant = None, device = "cpu")
    assert not any("forward" in m.__dict__ for m in enc.modules())
    assert not enc.model.embed_tokens._forward_hooks
    assert torch.equal(_hidden(enc, ids), _hidden(ref, ids))


def test_fp32_encode_keys_the_persistent_cache_apart(monkeypatch, tmp_path):
    from core.inference import diffusion_cond_cache as cond_cache

    monkeypatch.setenv("UNSLOTH_DIFFUSION_COND_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv(te32.TE_FP32_ENV, "1")
    calls = []

    class _CachePipe(_Pipe):
        def encode_prompt(
            self,
            prompt,
            device = None,
        ):
            calls.append(prompt)
            return (torch.zeros(1, 4), None)

    def _load(fp32):
        pipe = _CachePipe(_tiny_qwen3().to(torch.bfloat16))
        if fp32:
            te32.apply_te_fp32(pipe, family = _family("flux.2-klein"))
        cond_cache.install(pipe, family = "flux.2-klein", repo_id = "r", dtype = "torch.bfloat16")
        pipe.encode_prompt("a sloth")

    _load(False)
    _load(True)
    _load(False)
    _load(True)
    assert len(calls) == 2


def test_qwen3_vl_with_an_image_keeps_the_vision_tower_in_bf16():
    qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl")
    torch.manual_seed(0)
    cfg = qwen3_vl.Qwen3VLConfig(
        text_config = dict(
            vocab_size = 256,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 16,
            rope_scaling = {
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [2, 3, 3],
            },
        ),
        vision_config = dict(
            depth = 2,
            hidden_size = 16,
            intermediate_size = 32,
            num_heads = 2,
            patch_size = 4,
            out_hidden_size = 32,
            num_position_embeddings = 64,
            deepstack_visual_indexes = [1],
        ),
        image_token_id = 250,
        video_token_id = 251,
        vision_start_token_id = 252,
        vision_end_token_id = 253,
    )
    model = qwen3_vl.Qwen3VLForConditionalGeneration(cfg).eval().to(torch.bfloat16)
    n = te32.install_te_fp32(model)
    assert n and not any("forward" in m.__dict__ for m in model.model.visual.modules())
    grid = torch.tensor([[1, 4, 4]])
    ids = torch.tensor([[1, 252] + [250] * 4 + [253, 5, 6, 7]])
    kwargs = dict(
        input_ids = ids,
        attention_mask = torch.ones_like(ids),
        pixel_values = torch.randn(16, 3 * 2 * 4 * 4, dtype = torch.bfloat16),
        image_grid_thw = grid,
        output_hidden_states = True,
    )
    if "mm_token_type_ids" in inspect.signature(model.model.forward).parameters:  # transformers 5
        kwargs["mm_token_type_ids"] = (ids == 250).long()
    with torch.no_grad():
        out = model(**kwargs)
    assert out.hidden_states[-1].dtype == torch.bfloat16
    assert torch.isfinite(out.hidden_states[-1].float()).all()


class _GatedDeltaShaped(torch.nn.Module):
    def __init__(self, hidden, conv_dim, kernel, direct):
        super().__init__()
        self.direct = direct
        self.in_proj_qkv = torch.nn.Linear(hidden, conv_dim, bias = False)
        self.conv1d = torch.nn.Conv1d(
            conv_dim, conv_dim, kernel, groups = conv_dim, padding = kernel - 1, bias = False
        )
        self.out_proj = torch.nn.Linear(conv_dim, hidden, bias = False)

    def forward(self, x):
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        seq = qkv.shape[-1]
        if self.direct:
            w = self.conv1d.weight
            out = torch.nn.functional.conv1d(
                qkv, w, None, padding = w.shape[-1] - 1, groups = w.shape[0]
            )
        else:
            out = self.conv1d(qkv)
        out = torch.nn.functional.silu(out[:, :, :seq]).transpose(1, 2)
        return x + self.out_proj(out)


class _TinyGatedDeltaEncoder(torch.nn.Module):
    def __init__(
        self,
        direct,
        seed = 0,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.embed_tokens = torch.nn.Embedding(256, 64)
        self.layers = torch.nn.ModuleList(_GatedDeltaShaped(64, 96, 4, direct) for _ in range(3))
        with torch.no_grad():
            self.embed_tokens.weight[:, 3] = 4096.0

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x


def _layer_states(model, run):
    got = []
    handles = [
        layer.register_forward_hook(lambda m, a, o: got.append(o.float())) for layer in model.layers
    ]
    try:
        with torch.no_grad():
            run()
    finally:
        for h in handles:
            h.remove()
    return torch.stack(got)


@pytest.mark.parametrize("direct", [False, True])
def test_gated_delta_causal_conv_runs_in_fp32(direct):
    ids = torch.randint(0, 256, (2, 24))
    ref = _TinyGatedDeltaEncoder(direct).to(torch.bfloat16).float()
    enc = _TinyGatedDeltaEncoder(direct).to(torch.bfloat16)
    convs = [layer.conv1d.weight for layer in enc.layers]
    assert te32.install_te_fp32(enc) == 6
    # Group offloading keys pinned copies by Parameter, so the objects must not change.
    params = {p: None for layer in enc.layers for p in layer.conv1d.parameters()}
    seen = []
    for layer in enc.layers:
        inner = layer._unsloth_te_fp32_parent_forward

        def check(
            *a,
            _layer = layer,
            _inner = inner,
            **k,
        ):
            seen.append([p.dtype for p in _layer.conv1d.parameters() if params.get(p, 1) is None])
            return _inner(*a, **k)

        layer._unsloth_te_fp32_parent_forward = check
    got = _layer_states(enc, lambda: enc(ids))
    want = _layer_states(ref, lambda: ref(ids))
    assert _rel(got, want) < 1e-5
    assert seen and all(dtypes == [torch.float32] for dtypes in seen)
    assert [layer.conv1d.weight for layer in enc.layers] == convs
    assert all(layer.conv1d.weight.dtype == torch.bfloat16 for layer in enc.layers)
    assert enc(ids).dtype == torch.bfloat16


def test_qwen3_5_gated_delta_encoder_matches_fp32_reference():
    tf = pytest.importorskip(
        "transformers.models.qwen3_5", reason = "Qwen3.5 needs transformers >= 5.3"
    )
    cfg = tf.Qwen3_5TextConfig(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        linear_num_key_heads = 2,
        linear_num_value_heads = 2,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4,
        layer_types = ["linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    enc = tf.Qwen3_5TextModel(cfg).eval().to(torch.bfloat16)
    ref = copy.deepcopy(enc).float()
    te32.install_te_fp32(enc)
    ids = torch.randint(0, 256, (1, 24))
    got = _layer_states(enc, lambda: enc(input_ids = ids, use_cache = False))
    want = _layer_states(ref, lambda: ref(input_ids = ids, use_cache = False))
    assert _rel(got, want) < 1e-5
    assert enc.layers[0].linear_attn.conv1d.weight.dtype == torch.bfloat16


def _plain_kernels():
    def rms(x, weight, eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + eps) * weight.float()

    def add_norm(x, a, weight, eps):
        x = x if a is None else x + a.float()
        return x, rms(x, weight, eps).half()

    def swiglu(gate, up):
        return (torch.nn.functional.silu(gate.float()) * up.float()).half()

    def norm_rope(x, weight, eps, cos, sin, dtype):
        x = rms(x.float().view(*x.shape[:2], -1, weight.shape[0]), weight, eps).transpose(1, 2)
        a, b = x.chunk(2, -1)
        return (x * cos + torch.cat((-b, a), -1) * sin).to(dtype)

    return {"add_norm": add_norm, "swiglu": swiglu, "norm_rope": norm_rope}


def test_the_kernels_match_pytorch():
    """Triton's interpreter must be chosen before Triton is imported, hence a separate process."""
    pytest.importorskip("triton")
    code = """
import torch
from types import SimpleNamespace as NS
from core.inference import diffusion_te_fused as fused
cfg = NS(hidden_size = 96, head_dim = 16, rms_norm_eps = 1e-6, intermediate_size = 160, num_attention_heads = 8, num_key_value_heads = 2)
assert fused.check(cfg, "cpu")
stock = fused.swiglu
fused.swiglu = lambda g, u: stock(g, u) * 1.01
assert not fused.check(cfg, "cpu")
"""
    path = os.pathsep.join([str(BACKEND), *sys.path])
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": path}
    run = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    assert run.returncode == 0, run.stderr[-2000:]


@pytest.fixture
def fp16_gemm(monkeypatch):
    for name, plain in _plain_kernels().items():
        monkeypatch.setattr(te_fused, name, plain)
    monkeypatch.delenv(te32.TE_FP32_ENV, raising = False)
    monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: True)


def _installed(
    model,
    family = "flux.2-klein",
    logger = None,
):
    pipe = _Pipe(model)
    out = te32.apply_te_fp32(pipe, family = _measured_family(family), device = "cpu", logger = logger)
    return pipe, out


def test_fp16_weights_are_the_default_for_measured_families(monkeypatch):
    monkeypatch.delenv(te32.TE_FP32_ENV, raising = False)
    on = {f.name for f in families._FAMILIES if te32.te_compute_mode(f) == te32.MODE_FP16}
    assert on == {"flux.2-klein", "z-image"}
    assert all(_family(name).te_fp16_weights == (2560,) for name in on)
    assert all(f.te_fp32_compute for f in families._FAMILIES if f.te_fp16_weights)
    klein, moss = _family("flux.2-klein"), _family("moss-image")
    for value, want in (("0", (None, None)), ("1", ("fp32", "fp32")), ("fp16", ("fp16", "fp16"))):
        monkeypatch.setenv(te32.TE_FP32_ENV, value)
        assert (te32.te_compute_mode(klein), te32.te_compute_mode(moss)) == want
        assert te32.te_compute_mode(_family("flux.1")) is None


def test_an_encoder_size_without_pictures_stays_as_it_was_unless_asked(fp16_gemm, monkeypatch):
    """FLUX.2 klein 9B shares the family with the measured 4B."""
    enc = _tiny_qwen3().to(torch.bfloat16)
    pipe = _Pipe(enc)
    out = te32.apply_te_fp32(pipe, family = _family("flux.2-klein"), device = "cpu")
    assert "applied" not in out and te32.te_compute_tag(pipe) is None
    monkeypatch.setenv(te32.TE_FP32_ENV, "fp16")
    assert te32.apply_te_fp32(pipe, family = _family("flux.2-klein"), device = "cpu")["applied"]


@pytest.mark.parametrize("stored", [torch.bfloat16, torch.float16])
def test_fp16_weights_encode_closer_to_fp32(fp16_gemm, monkeypatch, stored):
    if stored == torch.float16:  # a T4: only when asked
        assert "skipped" in _installed(_tiny_qwen3().to(stored))[1]
        monkeypatch.setenv(te32.TE_FP32_ENV, "fp16")
    ids = torch.randint(0, 256, (1, 24))
    ref = _tiny_qwen3()
    stock, enc = copy.deepcopy(ref).to(stored), copy.deepcopy(ref).to(stored)
    pipe, out = _installed(enc)
    linears = [m for m in enc.modules() if type(m) is torch.nn.Linear]
    assert out["applied"]["text_encoder"] == len(linears)
    assert pipe._unsloth_te_fp32 == "fp16"
    want = _hidden(copy.deepcopy(ref).float(), ids)
    err, err_stock = _rel(_hidden(enc, ids), want), _rel(_hidden(stock, ids), want)
    assert err < 3e-3 and err_stock > 2 * err, (err, err_stock)
    assert enc._unsloth_te_fp16_state.fused == len(enc.model.layers)
    assert all(m.weight.dtype == torch.float16 for m in linears)
    assert enc.model.embed_tokens.weight.dtype == stored
    with torch.inference_mode():
        res = enc(input_ids = ids, output_hidden_states = True)
    assert {h.dtype for h in res.hidden_states} == {stored}
    assert not any(m.weight.is_inference() for m in linears)


@pytest.mark.parametrize("wheel", ["pytorch.org", "AMD SDK"])
def test_rocm_keeps_the_stored_dtype_unless_asked(fp16_gemm, monkeypatch, wheel):
    if wheel == "AMD SDK":  # torch.version.hip is unset there
        monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.13")
    else:
        monkeypatch.setattr(torch.version, "hip", "7.13")
    enc = _tiny_qwen3().to(torch.bfloat16)
    pipe, out = _installed(enc)
    assert "skipped" in out and te32.te_compute_tag(pipe) is None
    monkeypatch.setenv(te32.TE_FP32_ENV, "fp16")
    assert _installed(enc)[1]["applied"]


def test_layers_that_return_a_tuple_keep_the_stored_dtype(fp16_gemm, monkeypatch):
    enc = _tiny_qwen3().to(torch.bfloat16)

    def forward(
        self,
        hidden_states,
        output_attentions = False,
        **kwargs,
    ):  # transformers 4.52
        return (hidden_states,)

    monkeypatch.setattr(type(enc.model.layers[0]), "forward", forward)
    pipe, out = _installed(enc)
    assert "skipped" in out and te32.te_compute_tag(pipe) is None


def test_kernels_that_fail_their_check_leave_the_stored_dtype(fp16_gemm, monkeypatch):
    swiglu = te_fused.swiglu
    monkeypatch.setattr(te_fused, "swiglu", lambda g, u: swiglu(g, u) * 1.01)
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc = copy.deepcopy(ref)
    pipe, _ = _installed(enc)
    ids = torch.randint(0, 256, (1, 12))
    assert torch.equal(_hidden(enc, ids), _hidden(ref, ids))
    assert te32.te_compute_tag(pipe) is None and enc._unsloth_te_fp16_state.fused == 0


def test_the_kernel_check_runs_on_the_card_of_the_load(monkeypatch):
    """A new thread's current card is card 0, and Triton launches there."""
    current, seen = threading.local(), []
    current.index = 1

    @contextlib.contextmanager
    def card(device):
        before, current.index = getattr(current, "index", 0), device.index
        yield
        current.index = before

    monkeypatch.setattr(torch.cuda, "current_device", lambda: getattr(current, "index", 0))
    monkeypatch.setattr(torch.cuda, "device", card)

    def check(config, device):
        seen.append((device, torch.cuda.current_device()))
        return True

    monkeypatch.setattr(te_fused, "check", check)
    for device in ("cuda", "cuda:2"):
        state = te32._Fp16State(torch.bfloat16, [])
        te_fused.prepare(None, state, device)
        assert te_fused.ready(state)
    assert seen == [(torch.device("cuda:1"), 1), (torch.device("cuda:2"), 2)]


def test_the_bf16_matmul_of_the_image_model_is_loaded_beside_the_model_load(monkeypatch):
    for name, plain in _plain_kernels().items():
        monkeypatch.setattr(te_fused, name, plain)
    cfg = types.SimpleNamespace(
        hidden_size = 64,
        head_dim = 128,
        rms_norm_eps = 1e-6,
        intermediate_size = 96,
        num_attention_heads = 32,
        num_key_value_heads = 8,
    )
    calls, linear, real = [], torch.nn.functional.linear, te_fused._load_bf16_matmul

    def record(x, w):
        calls.append((x, w))
        return linear(x, w)

    def load(block):
        with monkeypatch.context() as m:
            m.setattr(torch.nn.functional, "linear", record)
            real(block)
        ((x, w),) = calls
        assert x.dtype == w.dtype == torch.bfloat16 and w.shape == (3072, 256)
        assert x.data_ptr() == w.data_ptr() == block.data_ptr()
        raise RuntimeError("out of memory")

    monkeypatch.setattr(te_fused, "_load_bf16_matmul", load)
    assert te_fused.check(cfg, torch.device("cpu")) and not calls
    # The check itself on the CPU, told that it runs on a card.
    monkeypatch.setattr(torch, "device", lambda device: types.SimpleNamespace(type = "cuda"))
    assert te_fused.check(cfg, "cpu")
    assert len(calls) == 1


def test_no_hidden_state_outlives_the_encode(fp16_gemm, monkeypatch):
    enc = _tiny_qwen3().to(torch.bfloat16)
    _installed(enc)
    state, ids = enc._unsloth_te_fp16_state, torch.randint(0, 256, (1, 12))
    _hidden(enc, ids)
    assert state.fused and state.last is None and state.mask is None
    monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: False)
    _hidden(enc, ids)
    assert state.last is None and state.mask is None


def test_padded_prompts_and_a_kv_cache(fp16_gemm):
    ref = _tiny_qwen3()
    enc, true = copy.deepcopy(ref).to(torch.bfloat16), copy.deepcopy(ref).float()
    _installed(enc)
    ids = torch.randint(0, 256, (3, 16))
    mask = torch.ones_like(ids)
    mask[1, 5:] = mask[2, 11:] = 0

    def last(model, **kwargs):
        with torch.no_grad():
            out = model(input_ids = ids, attention_mask = mask, output_hidden_states = True, **kwargs)
        return out.hidden_states[-2].float()[..., 4:]

    want, state = last(true), enc._unsloth_te_fp16_state
    assert _rel(last(enc), want) < 0.01 and state.fused == 4
    assert (
        _rel(last(enc, use_cache = True), want) < 0.01 and state.fused == 4
    )  # a cache: stock layers
    rows = torch.arange(16).repeat(3, 1)  # positions per row: stock layers without a cache
    assert _rel(last(enc, position_ids = rows), want) < 0.01 and state.fused == 4


def _offload(enc, how):
    if how == "whole module":
        pytest.importorskip("accelerate").cpu_offload_with_hook(enc, "cpu")
        return
    pytest.importorskip("diffusers")
    from core.inference.diffusion_memory import _offload_groups, _stream_companion_unpinned

    assert _stream_companion_unpinned(enc, "cpu")
    assert len(_offload_groups(enc)) > 7 * len(getattr(enc, "model", enc).layers)


@pytest.mark.parametrize("how", [None, "whole module", "layer by layer"])
def test_zimage_pipeline_encodes_batches_and_the_negative_prompt_fused(fp16_gemm, how):
    pipeline = pytest.importorskip("diffusers").ZImagePipeline
    from core.inference.diffusion_te_lean import lean_text_encode

    class _Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "<" + messages[0]["content"] + ">"

        def __call__(self, prompt, max_length, **kwargs):
            ids, mask = (torch.zeros(len(prompt), max_length, dtype = torch.long) for _ in range(2))
            for i, text in enumerate(prompt):
                row = torch.tensor([ord(c) for c in text])
                ids[i, : len(row)], mask[i, : len(row)] = row, 1
            return types.SimpleNamespace(input_ids = ids, attention_mask = mask)

    def encode(model):
        pipe = object.__new__(pipeline)
        pipe.__dict__.update(text_encoder = model, tokenizer = _Tokenizer())
        assert lean_text_encode(pipe)
        with torch.no_grad():
            pos, neg = pipe.encode_prompt(
                ["a sloth", "two sloths on a branch"],
                device = "cpu",
                negative_prompt = ["", "blurry"],
                max_sequence_length = 32,
            )
        return [*pos, *neg]

    ref = _tiny_qwen3().model
    stock, enc = copy.deepcopy(ref).to(torch.bfloat16), copy.deepcopy(ref).to(torch.bfloat16)
    assert _installed(enc, "z-image")[1]["applied"]
    if how:
        _offload(enc, how)
    want, got, plain = encode(ref), encode(enc), encode(stock)
    assert [len(x) for x in got] == [9, 24, 2, 8] and {x.dtype for x in got} == {torch.bfloat16}
    assert enc._unsloth_te_fp16_state.fused == 2 * len(enc.layers)
    for g, p, w in zip(got, plain, want):
        assert _rel(g[..., 4:].float(), w[..., 4:]) < _rel(p[..., 4:].float(), w[..., 4:])


def test_a_tied_head_leaves_the_embedding_alone(fp16_gemm):
    enc = _tiny_qwen3().to(torch.bfloat16)
    enc.lm_head.weight = enc.model.embed_tokens.weight
    _installed(enc)
    with torch.no_grad():
        enc(input_ids = torch.randint(0, 256, (1, 8)))
    assert enc.model.embed_tokens.weight.dtype == torch.bfloat16


def test_an_overflow_falls_back_to_the_stored_dtype_and_says_so(fp16_gemm):
    ids = torch.randint(0, 256, (1, 12))
    ref = _tiny_qwen3().to(torch.bfloat16)
    with torch.no_grad():
        # the MLP's inner product leaves fp16's range, not bf16's
        ref.model.layers[1].mlp.up_proj.weight.fill_(6.0e4)
        ref.model.layers[1].mlp.gate_proj.weight.mul_(50.0)
    enc = copy.deepcopy(ref)
    warnings = []

    class _Log:
        def info(self, *a):
            pass

        def warning(self, msg, *a):
            warnings.append(msg % a)

    _installed(enc, logger = _Log())
    from core.inference.diffusion_te_select import run_selected

    def encode(model):
        def call():
            with torch.no_grad():
                return model(input_ids = ids, output_hidden_states = True)

        states = run_selected(model, (2, -1), call, last_pre_norm = True).hidden_states
        return torch.stack([states[2], states[-1]])

    want = encode(ref)
    assert torch.isfinite(want).all()
    # tiny weights fp16 cannot hold must come back too
    assert any(
        not torch.equal(m.weight.half().to(torch.bfloat16), m.weight)
        for m in ref.modules()
        if type(m) is torch.nn.Linear
    )
    assert torch.equal(encode(enc), want)
    state = enc._unsloth_te_fp16_state
    n = state.fused
    assert n and torch.equal(encode(enc), want)
    assert state.fused == n  # the rest of the load does not try again
    for a, b in zip(enc.parameters(), ref.parameters()):
        assert a.dtype == b.dtype and float((a.float() - b.float()).abs().max()) <= 2**-25
    assert len(warnings) == 1 and "bfloat16" in warnings[0]


def test_quantised_encoders_and_convs_keep_their_path(fp16_gemm):
    enc = _tiny_qwen3().to(torch.bfloat16)
    pipe = _Pipe(enc)
    for quant in ("int8", "fp8"):
        out = te32.apply_te_fp32(
            pipe, family = _measured_family("z-image"), te_quant = quant, device = "cpu"
        )
        assert "skipped" in out
    assert not hasattr(pipe, "_unsloth_te_fp32")
    enc.model.extra = torch.nn.Conv1d(4, 4, 1).to(torch.bfloat16)
    assert te32.install_te_fp32(enc, te32.MODE_FP16) == 0
    assert not any("forward" in m.__dict__ for m in enc.modules())


def test_each_compute_mode_has_its_own_persistent_cache_key(fp16_gemm, monkeypatch, tmp_path):
    from core.inference import diffusion_cond_cache as cond_cache

    monkeypatch.setenv("UNSLOTH_DIFFUSION_COND_CACHE_DIR", str(tmp_path))
    calls = []

    class _CachePipe(_Pipe):
        def encode_prompt(
            self,
            prompt,
            device = None,
        ):
            calls.append(prompt)
            return (torch.zeros(1, 4), None)

    for _ in range(2):
        for value in ("0", "1", "fp16"):
            monkeypatch.setenv(te32.TE_FP32_ENV, value)
            pipe = _CachePipe(_tiny_qwen3().to(torch.bfloat16))
            te32.apply_te_fp32(pipe, family = _family("flux.2-klein"), device = "cpu")
            cond_cache.install(pipe, family = "flux.2-klein", repo_id = "r", dtype = "torch.bfloat16")
            pipe.encode_prompt("a sloth")
    assert len(calls) == 3


@pytest.mark.parametrize("held_before", [False, True])
def test_an_encoder_not_wholly_on_the_card_encodes_in_the_stored_dtype(
    fp16_gemm, monkeypatch, held_before
):
    ids = torch.randint(0, 256, (1, 12))
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc = copy.deepcopy(ref)
    pipe, _ = _installed(enc)
    if held_before:
        assert not torch.equal(_hidden(enc, ids), _hidden(ref, ids))
    n = enc._unsloth_te_fp16_state.fused
    monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: False)
    assert torch.equal(_hidden(enc, ids), _hidden(ref, ids))
    assert enc._unsloth_te_fp16_state.fused == n and te32.te_compute_tag(pipe) is None
    monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: True)
    assert te32.te_compute_tag(pipe) == "fp16"


@pytest.mark.parametrize("how", ["whole module", "layer by layer"])
def test_an_offloaded_encoder_encodes_as_a_resident_one(fp16_gemm, how):
    ids = torch.randint(0, 256, (1, 12))
    ref = _tiny_qwen3().to(torch.bfloat16)
    resident, enc = copy.deepcopy(ref), copy.deepcopy(ref)
    _installed(resident)
    pipe, out = _installed(enc)
    assert out.get("applied")
    _offload(enc, how)
    stored = {n: (p.data_ptr(), p._version) for n, p in enc.named_parameters()}
    want, plain = _hidden(resident, ids), _hidden(ref, ids)
    for encodes in (1, 2):
        assert te32.te_compute_tag(pipe) == "fp16"
        assert torch.equal(_hidden(enc, ids), want) and not torch.equal(want, plain)
        assert enc._unsloth_te_fp16_state.fused == encodes * len(enc.model.layers)
        assert {p.dtype for p in enc.parameters()} == {torch.bfloat16}
        assert {n: (p.data_ptr(), p._version) for n, p in enc.named_parameters()} == stored


def test_the_layers_that_stay_on_the_card_are_converted_once(fp16_gemm):
    from core.inference import diffusion_memory as dm

    ids = torch.randint(0, 256, (1, 12))
    ref = _tiny_qwen3().to(torch.bfloat16)
    resident, enc = copy.deepcopy(ref), copy.deepcopy(ref)
    _installed(resident)
    pipe, _ = _installed(enc)
    pipe.components = {"text_encoder": enc}
    want = _hidden(resident, ids)
    _offload(enc, "layer by layer")
    linears = enc._unsloth_te_fp16_state.linears
    # the tiny encoder is smaller than the MiB the planner counts in: keep one layer's groups
    layer = {id(g) for g in dm._offload_groups(enc.model.layers[1])}
    assert dm._keep_groups_resident(enc, 1, "cpu", only = layer) >= 0
    kept = [m for m in enc.model.layers[1].modules() if m in linears]
    assert len(kept) == 7 and all(m._diffusers_hook is not None for m in kept)
    for _ in range(2):
        assert torch.equal(_hidden(enc, ids), want)
        assert {m.weight.dtype for m in kept} == {torch.float16}
        assert {m.weight.dtype for m in linears if m not in kept} == {torch.bfloat16}
    assert te32.te_compute_tag(pipe) == "fp16"
    assert dm.release_resident_groups(pipe, 1, device = None) is not None
    assert torch.equal(_hidden(enc, ids), want)


def test_an_encoder_that_cannot_compute_as_announced_says_so_once(fp16_gemm, monkeypatch):
    said = []
    enc = _tiny_qwen3().to(torch.bfloat16)
    log = types.SimpleNamespace(info = lambda m, *a: said.append(m % a), warning = lambda *a: None)
    assert te32.install_te_fp32(enc, te32.MODE_FP16, log, "cpu")
    monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: False)
    for _ in range(2):
        _hidden(enc, torch.randint(0, 256, (1, 8)))
    assert len(said) == 1 and "encodes in bfloat16" in said[0]


@pytest.mark.parametrize("how", ["whole module", "layer by layer"])
def test_an_offloaded_encoder_that_overflows_encodes_as_before(fp16_gemm, how):
    ids = torch.randint(0, 256, (1, 12))
    ref = _tiny_qwen3().to(torch.bfloat16)
    with torch.no_grad():
        ref.model.layers[1].mlp.down_proj.weight.mul_(1e6)
    enc = copy.deepcopy(ref)
    pipe, _ = _installed(enc)
    _offload(enc, how)
    for _ in range(2):
        assert torch.equal(_hidden(enc, ids)[-4:], _hidden(ref, ids))
        assert te32.te_compute_tag(pipe) is None


def test_the_card_of_the_hooks_decides_and_not_where_the_weights_are(fp16_gemm, monkeypatch):
    enc = _tiny_qwen3().to(torch.bfloat16)
    pipe, _ = _installed(enc)
    monkeypatch.setattr(te32, "_split_supported", lambda device, dtype = None: device.type == "cuda")
    assert te32.te_compute_tag(pipe) is None
    for card, want in (("cuda", "fp16"), ("cuda:1", "fp16"), ("cpu", None), (None, None)):
        enc._hf_hook = types.SimpleNamespace(execution_device = card)
        assert te32.te_compute_tag(pipe) == want
    del enc._hf_hook
    from core.inference import diffusion_memory

    group = types.SimpleNamespace(onload_device = torch.device("cuda"))
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [group])
    assert te32.te_compute_tag(pipe) == "fp16"
    enc.to("meta")
    assert te32.te_compute_tag(pipe) is None


def test_the_same_hidden_state_is_cast_once_and_not_kept(fp16_gemm):
    # transformers hands out one tensor for every layer that truncation removed
    from transformers.modeling_outputs import BaseModelOutput

    a, b = torch.randn(2, 3), torch.randn(2, 3)
    gone = [weakref.ref(a), weakref.ref(b)]
    out = BaseModelOutput(last_hidden_state = b, hidden_states = (a, b, b))
    want = [x.to(torch.bfloat16) for x in (a, b, b)]
    del a, b
    alive = []
    cast = torch.Tensor.to

    def to(self, *args, **kwargs):
        alive.append(sum(g() is not None for g in gone))
        return cast(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.Tensor, "to", to)
        out = te32._cast_floats(out, torch.bfloat16)
    assert all(torch.equal(x, y) for x, y in zip(out.hidden_states, want))
    assert out.hidden_states[1] is out.hidden_states[2] is out.last_hidden_state
    assert len(alive) == 2 and [g() for g in gone] == [None, None]


def _held(ref):
    enc = copy.deepcopy(ref)
    pipe, _ = _installed(enc)
    ids = torch.randint(0, 256, (1, 12))
    first = _hidden(enc, ids)
    assert enc.model.layers[0].mlp.down_proj.weight.dtype == torch.float16
    return enc, pipe, ids, first


def test_a_held_weight_leaves_the_stored_values_to_whoever_reads_them(fp16_gemm):
    # the cast cache writes, and an idle host copy reads, the live weights beside the first encode
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc = copy.deepcopy(ref)
    reading = {n: p.data for n, p in enc.named_parameters()}
    _installed(enc)
    _hidden(enc, torch.randint(0, 256, (1, 12)))
    for name, stored in ref.named_parameters():
        assert torch.equal(reading[name], stored), name
    linear, stored = enc.model.layers[0].mlp.down_proj, ref.model.layers[0].mlp.down_proj.weight
    assert torch.equal(linear.weight, stored.half())
    back = te32._stored_weight(linear, torch.bfloat16)
    assert float((back.float() - stored.float()).abs().max()) <= 2**-25
    big = stored.abs() >= 2**-14
    assert torch.equal(back[big], stored[big])


@pytest.mark.parametrize("when", ["before the write", "during the write"])
def test_the_cast_cache_never_writes_held_weights(fp16_gemm, monkeypatch, tmp_path, when):
    from core.inference import diffusion_cast_cache as cast

    monkeypatch.setattr(cast._cache, "cache_root", lambda: tmp_path / "cache")
    (tmp_path / "config.json").write_text("{}")
    enc = _tiny_qwen3().to(torch.bfloat16)
    _installed(enc)
    cand = types.SimpleNamespace(
        component = "text_encoder",
        class_name = type(enc).__name__,
        names = cast._state_names(enc),
        key = "k" * 16,
        parts = {"dtype": "bfloat16"},
        shards = [],
        config_path = str(tmp_path / "config.json"),
    )
    monkeypatch.setattr(cast, "_matches_source", lambda cand, reader: None)
    encode = lambda: _hidden(enc, torch.randint(0, 256, (1, 12)))  # noqa: E731
    if when == "before the write":
        encode()
    else:
        stock, calls = cast._Reader.tensor, []

        def tensor(self, name):
            calls.append(name)
            if len(calls) == 5:
                encode()
            return stock(self, name)

        monkeypatch.setattr(cast._Reader, "tensor", tensor)
    assert cast.save(cand, enc) is None
    assert not list((tmp_path / "cache").rglob("*.safetensors"))


def test_a_released_encoder_reloads_from_its_own_files(fp16_gemm, monkeypatch, tmp_path):
    from core.inference import diffusion_te_release as release

    monkeypatch.setattr(release, "_MIN_RELEASE_BYTES", 1)
    monkeypatch.setattr(release, "_snapshot_root", lambda: tmp_path / "snapshots")
    ref = _tiny_qwen3().to(torch.bfloat16)
    ref.save_pretrained(tmp_path / "te")
    enc, pipe, ids, first = _held(ref)
    setattr(enc, release.WEIGHT_FILES_ATTR, sorted((tmp_path / "te").glob("*.safetensors")))
    releaser = release.TextEncoderReleaser([("text_encoder", enc)])
    linear = enc.model.layers[0].mlp.down_proj
    for _ in range(2):
        assert releaser.release() > 0 and linear.weight.numel() == 0
        assert not (tmp_path / "snapshots").exists()  # every weight was found in the files
        assert torch.equal(_hidden(enc, ids), first)
    releaser.close()


@pytest.mark.parametrize("path", ["host copy", "ram and back"])
def test_an_encoder_that_left_the_card_and_came_back(fp16_gemm, monkeypatch, path):
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc, pipe, ids, first = _held(ref)
    on_card = lambda yes: monkeypatch.setattr(  # noqa: E731
        te32, "_split_supported", lambda device, dtype = None: yes
    )
    on_card(False)
    if (
        path == "host copy"
    ):  # an offload group points the parameter at the copy it took of the stored weight
        for p, stored in zip(enc.parameters(), ref.parameters()):
            p.data = stored.data.clone()
        assert torch.equal(_hidden(enc, ids), _hidden(ref, ids))
    else:  # Module.to moves what is held
        for p in enc.parameters():
            p.data = p.data.clone()
        assert _rel(_hidden(enc, ids), _hidden(ref, ids)) < 1e-4
    assert te32.te_compute_tag(pipe) is None
    on_card(True)
    assert torch.equal(_hidden(enc, ids), first) and te32.te_compute_tag(pipe) == "fp16"


def test_the_switch_turned_off_later_leaves_the_loaded_encoder_whole(fp16_gemm, monkeypatch):
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc, pipe, ids, first = _held(ref)
    monkeypatch.setenv(te32.TE_FP32_ENV, "0")
    assert torch.equal(_hidden(enc, ids), first) and te32.te_compute_tag(pipe) == "fp16"
    fresh = copy.deepcopy(ref)
    again, out = _installed(fresh)
    assert "skipped" in out and te32.te_compute_tag(again) is None
    assert torch.equal(_hidden(fresh, ids), _hidden(ref, ids))


def test_a_second_pipeline_over_the_same_encoder(fp16_gemm):
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc, pipe, ids, first = _held(ref)
    second = _Pipe(enc)  # from_pipe: same modules, no mark of its own
    assert (
        te32.te_compute_tag(second) == "fp16"
    )  # else its prompts would be saved under the stock key
    te32.apply_te_fp32(second, family = _measured_family("flux.2-klein"), device = "cpu")
    assert torch.equal(_hidden(enc, ids), first)


def test_a_lora_merged_into_a_held_weight_counts(fp16_gemm):
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc, pipe, ids, first = _held(ref)
    true = copy.deepcopy(ref).float()
    for model in (enc, true):
        weight = model.model.layers[1].mlp.up_proj.weight
        delta = torch.randn(weight.shape, generator = torch.Generator().manual_seed(1)) * 0.02
        weight.data += delta.to(weight.dtype)
    # channel 3 holds the outlier: it hides the rest in a norm
    got, before, want = (x[..., 4:] for x in (_hidden(enc, ids), first, _hidden(true, ids)))
    assert _rel(got, want) < 0.01 < _rel(before, want)


def test_the_encode_runs_without_the_speed_profiles_fp16_accumulation(fp16_gemm, monkeypatch):
    """Studio enables fp16 accumulation after the first image; later encodes must not change."""
    matmul = torch.backends.cuda.matmul
    if not hasattr(matmul, "allow_fp16_accumulation"):
        pytest.skip("torch without fp16 accumulation")
    seen, swiglu = [], te_fused.swiglu

    def spy(gate, up):
        seen.append(bool(matmul.allow_fp16_accumulation))
        return swiglu(gate, up)

    model = _tiny_qwen3().to(torch.bfloat16)
    _installed(model)
    model._unsloth_te_fp16_state.worker.join()
    monkeypatch.setattr(te_fused, "swiglu", spy)
    before = bool(matmul.allow_fp16_accumulation)
    try:
        matmul.allow_fp16_accumulation = True
        _hidden(model, torch.randint(0, 128, (1, 16)))
        assert matmul.allow_fp16_accumulation
    finally:
        matmul.allow_fp16_accumulation = before
    assert seen and not any(seen)


def _prepared(monkeypatch, *answers):
    """The state after ``prepare`` with a check that raises or returns each of ``answers`` in turn."""
    from core.inference import diffusion_te_fused as fused

    left = list(answers)

    def check(config, device):
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fused, "check", check)
    state = types.SimpleNamespace(logger = None, checked = False, worker = None)
    fused.prepare(None, state, "cpu")
    fused.ready(state)
    return state, len(left)


@pytest.mark.parametrize("name", ["_DeadlockError", "ImportError"])
def test_a_race_in_tritons_imports_is_asked_again_once(monkeypatch, name):
    import importlib._bootstrap as bootstrap

    error = getattr(bootstrap, name, None) or ImportError
    state, left = _prepared(monkeypatch, error("met"), True)
    assert state.checked is True and left == 0
    state, left = _prepared(monkeypatch, error("met"), error("met"), True)
    assert state.checked is False and left == 1
    state, left = _prepared(monkeypatch, error("met"), False)
    assert (
        state.checked is False and state.check_error is None
    )  # the kernels were inexact, not the import


def test_a_check_that_fails_otherwise_is_not_asked_again(monkeypatch):
    state, left = _prepared(monkeypatch, RuntimeError("no kernel"), True)
    assert state.checked is False and left == 1
