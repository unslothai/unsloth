# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Opt-in fp32 prompt encoding for FLUX.2 klein, on tiny random Qwen3 encoders (CPU)."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from core.inference import diffusion_families as families  # noqa: E402
from core.inference import diffusion_te_fp32 as te32  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]


def _family(name):
    for fam in families._FAMILIES:
        if fam.name == name:
            return fam
    raise AssertionError(f"no family {name}")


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
    # the residual stream inside the encoder (each decoder layer's output); what leaves the model is stored dtype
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
    # Z-Image's encode: bare Qwen3Model, masked hidden_states[-2].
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
    # Qwen-Image-2.1 takes its latent dtype from prompt_embeds.dtype: an fp32 hidden state reaching the bf16 DiT
    # failed in img_in ("expected scalar type Float but found BFloat16"). Compute is fp32, outputs are not.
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
    # Qwen-Image-2.1 / FLUX.3 encode through diffusion_te_select, which records layer outputs inside the encoder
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
    call = src.index("apply_te_fp32(pipe, family = fam, te_quant = te_quant")
    assert src.index("te_outcome = quantize_text_encoders(") < call
    assert call < src.index("refined_plan = refine_memory_plan_for_components(")


def test_default_leaves_encoder_untouched(monkeypatch):
    monkeypatch.delenv(te32.TE_FP32_ENV, raising = False)
    ids = torch.randint(0, 256, (2, 24))
    ref = _tiny_qwen3().to(torch.bfloat16)
    enc = copy.deepcopy(ref)
    te32.apply_te_fp32(_Pipe(enc), family = _family("flux.2-klein"), te_quant = None)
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
    # Group offloading (use_stream) looks each Parameter up in a dict of pinned copies: the objects must not change.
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
