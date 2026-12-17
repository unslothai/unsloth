# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Inkling 2 flex attention (unsloth/models/inkling2_flex.py) against transformers' eager attention.

CPU only: flex has no CPU backward kernel, so the tests run its reference math (the HOP's dense path the CUDA kernels
are checked against) with the device check lifted. The kernels themselves are covered by the GPU runs in the PR."""

import importlib.util
import pathlib
import re
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
flex_mod = pytest.importorskip("torch.nn.attention.flex_attention")

_ROOT = pathlib.Path(__file__).resolve().parents[1]


_MODULE = []


@pytest.fixture
def fx(monkeypatch):
    # One module instance: the classes it wraps keep pointing at its counters.
    if not _MODULE:
        path = _ROOT / "unsloth" / "models" / "inkling2_flex.py"
        spec = importlib.util.spec_from_file_location("_unsloth_inkling2_flex", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULE.append(mod)
    mod = _MODULE[0]
    # Registered while a test runs: code dynamo compiles from it (flex, the whole-model trace) re-imports the module
    # by name for its guards.
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    if not mod.available():
        pytest.skip("flex_attention with captured-buffer gradients needs torch >= 2.7")
    monkeypatch.setattr(flex_mod, "_validate_device", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_ALLOW_CPU", True)
    monkeypatch.delenv(mod.ENV, raising = False)
    return mod


def _reference(q, k, v, rel, sink, scale, window, extent, keep):
    groups = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    L = q.shape[2]
    i = torch.arange(L)
    d = i[:, None] - i[None, :]
    s = q @ k.transpose(-1, -2) * scale
    bias = (
        rel.transpose(1, 2)
        .gather(-1, d.clamp(0, extent - 1).expand(*s.shape))
        .masked_fill((d < 0) | (d >= extent), 0)
    )
    visible = (d >= 0) & ((d < window) if window else True) & keep[:, None, None, :]
    s = (s + bias).masked_fill(~visible, torch.finfo(s.dtype).min)
    p = torch.softmax(torch.cat([s, sink.transpose(1, 2)[..., None]], -1), -1)[..., :-1]
    return (p @ v).transpose(1, 2)


@pytest.mark.parametrize("window", [None, 16])
def test_kernel_math_matches_eager_formula(fx, window):
    torch.manual_seed(0)
    B, H, KV, L, D, E = (
        2,
        4,
        2,
        150,
        8,
        24,
    )  # L > 128: two sparse blocks; E < L: bias stops at the extent
    q = torch.randn(B, H, L, D, dtype = torch.float64, requires_grad = True)
    k = torch.randn(B, KV, L, D, dtype = torch.float64, requires_grad = True)
    v = torch.randn(B, KV, L, D, dtype = torch.float64, requires_grad = True)
    rel = torch.randn(B, L, H, E, dtype = torch.float64, requires_grad = True)
    sink = torch.randn(B, L, H, dtype = torch.float64, requires_grad = True)
    keep = torch.ones(B, L, dtype = torch.bool)
    keep[1, :7] = False  # left padding: rows 0..6 of batch 1 see nothing

    def mask_mod(b, h, qi, ki):
        ok = (ki <= qi) & keep[b, ki]
        return ok & (ki > qi - window) if window else ok

    block_mask = flex_mod.create_block_mask(mask_mod, B, None, L, L, device = "cpu", _compile = False)
    out = fx.inkling2_flex_attention(q, k, v, block_mask, rel, sink, D**-0.5, E)
    ref = _reference(q, k, v, rel, sink, D**-0.5, window, E, keep)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol = 1e-10, atol = 1e-10)
    grad = torch.randn_like(ref)
    got = torch.autograd.grad((out * grad).sum(), (q, k, v, rel, sink))
    want = torch.autograd.grad((ref * grad).sum(), (q, k, v, rel, sink))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol = 1e-9, atol = 1e-10)


def _tiny(loop):
    from transformers import AutoModelForImageTextToText
    from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

    text = dict(
        vocab_size = 256,
        unpadded_vocab_size = 250,
        hidden_size = 32,
        num_hidden_layers = 12,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        swa_num_attention_heads = 4,
        swa_num_key_value_heads = 2,
        swa_head_dim = 8,
        d_rel = 4,
        rel_extent = 12,
        sliding_window_size = 6,
        n_routed_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 16,
        attention_dropout = 0.0,
    )
    vision = dict(
        model_type = "inkling2_vision",
        hidden_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        projection_hidden_dim = 32,
        text_hidden_size = 32,
    )
    if loop:
        text.update(
            loop_layer_index_start = 6, loop_layer_index_end = 12, loop_num_passes = 2, loop_gate_rank = 4
        )
        config = Inkling2LoopConfig(text_config = text, vision_config = vision)
    else:
        config = Inkling2Config(text_config = text, vision_config = vision)
    torch.manual_seed(0)
    # float64 and the reference expert loop (grouped_mm has no float64 kernel): both paths are exact up to rounding.
    model = AutoModelForImageTextToText.from_config(
        config, dtype = torch.float64, experts_implementation = "eager"
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point():
                noise = torch.randn(p.shape, generator = generator, dtype = torch.float64)
                p.copy_(
                    noise * (0.5 if p.ndim == 1 else 0.2)
                    + (1.0 if p.ndim == 1 and "norm" in name else 0.0)
                )
    return model


def _inputs(mode, L):
    generator = torch.Generator().manual_seed(L)
    if mode == "packed":
        ids = torch.randint(3, 250, (1, L), generator = generator)
        cut = L // 3
        position_ids = torch.cat([torch.arange(cut), torch.arange(L - cut)])[None]
        return dict(input_ids = ids, position_ids = position_ids), torch.ones(1, L, dtype = torch.bool)
    ids = torch.randint(3, 250, (2, L), generator = generator)
    mask = torch.ones_like(ids)
    if mode == "padded":
        mask[0, :3] = 0
        mask[1, -4:] = 0
    return dict(input_ids = ids, attention_mask = mask), mask.bool()


def _rel(a, b):
    # In float64: some gradients are float32 (e.g. a loop gate that gets exactly zero on this input), where the
    # 1e-300 floor rounds to 0 and 0 / 0 would put a NaN into the sorted error list.
    a, b = a.double(), b.double()
    diff = float((a - b).norm())
    return 0.0 if diff == 0 else diff / max(float(b.norm()), 1e-300)


def _assert_matches(flex_logits, eager_logits, flex_grads, eager_grads):
    # The fp32-strict islands (router, convolutions, residual queries, message gates) round at 1e-7 even in a float64
    # model, so this is the agreement bound, not exactness. A wrong bias / sink / mask term is off by O(1).
    assert _rel(flex_logits, eager_logits) < 1e-5
    # The random init can overflow the fp32 message residual of the loop: skip tensors eager itself gets non-finite.
    finite = {n for n in eager_grads if torch.isfinite(eager_grads[n]).all()}
    assert all(torch.isfinite(flex_grads[n]).all() for n in finite)
    errors = sorted((_rel(flex_grads[n], eager_grads[n]), n) for n in finite)
    assert errors[-1][0] < 1e-4, errors[-3:]
    assert errors[len(errors) // 2][0] < 1e-5, errors[len(errors) // 2]
    # The tensors the flex path feeds directly (the fp32 convolutions inside k_proj / v_proj round like the islands).
    # o_proj.gate_proj (sigmoid gate on islands-rounded hidden states) keeps the 1e-4 bound. The rest reach 2.3e-5
    # on some x86 CPUs; a relative bias off by 1e-4 gives 1.4e-4 or more, which the logits check can miss.
    direct = re.compile(
        r"self_attn\.(q_proj\.linear|k_proj\.linear|v_proj\.linear|o_proj(?!\.gate_proj)|sink_proj"
        r"|relative_position_bias)"
    )
    attention = [e for e in errors if direct.search(e[1])]
    assert attention and max(attention)[0] < 5e-5, max(attention)


def _forward_backward(model, inputs, valid):
    model.zero_grad(set_to_none = True)
    logits = model(**inputs, use_cache = False).logits
    loss = (logits.logsumexp(-1) * valid).sum() / valid.sum()
    loss.backward()
    grads = {
        n: p.grad.clone()
        for n, p in model.named_parameters()
        if p.grad is not None and "vision" not in n
    }
    return logits.detach(), grads


@pytest.mark.parametrize("loop", [True, False])
@pytest.mark.parametrize("mode,L", [("plain", 5), ("plain", 30), ("padded", 30), ("packed", 30)])
def test_model_matches_eager(fx, loop, mode, L):
    model = _tiny(loop)
    model.train()
    assert fx.enable_inkling2_flex(model, verbose = False), fx._FAILED
    text_config = model.config.text_config
    inputs, valid = _inputs(mode, L)

    text_config._attn_implementation = "eager"
    fx.reset_stats()
    eager_logits, eager_grads = _forward_backward(model, inputs, valid)
    assert fx.stats()["flex"] == 0

    text_config._attn_implementation = fx.ATTN_KEY
    fx.reset_stats()
    flex_logits, flex_grads = _forward_backward(model, inputs, valid)
    stats = fx.stats()
    assert (
        stats["flex"] == text_config.num_hidden_layers + (2 - 1) * 6 * loop and stats["eager"] == 0
    ), stats

    assert set(flex_grads) == set(eager_grads)
    _assert_matches(flex_logits[valid], eager_logits[valid], flex_grads, eager_grads)
    assert any("relative_position_bias.proj" in n for n in eager_grads)
    assert any("sink_proj" in n for n in eager_grads)


@pytest.mark.parametrize("reentrant", [False, True])
def test_gradient_checkpointing_matches_eager(fx, reentrant):
    model = _tiny(True)
    model.train()
    assert fx.enable_inkling2_flex(model, verbose = False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": reentrant})
    model.enable_input_require_grads()
    inputs, valid = _inputs("padded", 30)
    text_config = model.config.text_config
    text_config._attn_implementation = "eager"
    eager_logits, eager_grads = _forward_backward(model, inputs, valid)
    text_config._attn_implementation = fx.ATTN_KEY
    fx.reset_stats()
    flex_logits, flex_grads = _forward_backward(model, inputs, valid)
    if not reentrant:
        assert fx.stats()["recomputed"] > 0
    _assert_matches(flex_logits[valid], eager_logits[valid], flex_grads, eager_grads)


def test_accelerate_hooked_layers_take_flex(fx):
    # A model split over GPUs runs each layer through accelerate's hook, which calls the forward bound at load.
    hooks = pytest.importorskip("accelerate.hooks")
    model = _tiny(True)
    model.train()
    for module in model.modules():
        if type(module).__name__.endswith(("SlidingAttention", "FullAttention", "TextModel")):
            hooks.add_hook_to_module(module, hooks.ModelHook())
    assert fx.enable_inkling2_flex(model, verbose = False)
    inputs, valid = _inputs("plain", 30)
    model.config.text_config._attn_implementation = fx.ATTN_KEY
    fx.reset_stats()
    _forward_backward(model, inputs, valid)
    stats = fx.stats()
    assert stats["flex"] == 18 and stats["eager"] == 0 and stats["distance_skipped"] == 2, stats


def test_decode_keeps_eager_and_generation_matches(fx):
    model = _tiny(True)
    model.eval()
    assert fx.enable_inkling2_flex(model, verbose = False)
    ids = torch.randint(3, 250, (1, 20), generator = torch.Generator().manual_seed(1))
    out = {}
    for impl in ("eager", fx.ATTN_KEY):
        model.config.text_config._attn_implementation = impl
        fx.reset_stats()
        with torch.no_grad():
            out[impl] = (
                model.generate(input_ids = ids, max_new_tokens = 6, do_sample = False),
                fx.stats(),
            )
    assert torch.equal(out["eager"][0], out[fx.ATTN_KEY][0])
    # Prefill on flex, every one-token decode step on eager.
    assert out[fx.ATTN_KEY][1]["flex"] > 0 and out[fx.ATTN_KEY][1]["eager"] > 0


def test_kill_switch_and_fingerprint(fx, monkeypatch):
    model = _tiny(True)
    monkeypatch.setenv(fx.ENV, "0")
    assert not fx.enable_inkling2_flex(model, verbose = False)
    assert model.config.text_config._attn_implementation != fx.ATTN_KEY
    monkeypatch.delenv(fx.ENV)
    assert fx._patch_classes(model) is None, fx._FAILED


def test_changed_modeling_code_keeps_eager(fx, monkeypatch):
    import transformers.models.inkling2.modeling_inkling2 as modeling

    model = _tiny(False)
    original = modeling.Inkling2RelativePositionBias.forward

    def forward(self, hidden_states, relative_distance, position_ids):
        return original(self, hidden_states, relative_distance, position_ids) * 2

    monkeypatch.setattr(modeling.Inkling2RelativePositionBias, "forward", forward)
    assert not fx.enable_inkling2_flex(model, verbose = False)
    assert model.config.text_config._attn_implementation != fx.ATTN_KEY


def _hub_kernel_function(func):
    try:
        from kernels import use_kernel_forward_from_hub
    except ImportError:
        use_kernel_forward_from_hub = None
    if use_kernel_forward_from_hub is not None:
        return use_kernel_forward_from_hub("unsloth_test_relative_distance")(func)

    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func()


def _stock_relative_distance(modeling):
    original = getattr(
        modeling.get_relative_distance,
        "_unsloth_inkling2_flex_original",
        modeling.get_relative_distance,
    )
    if isinstance(original, torch.nn.Module):
        cells = [c.cell_contents for c in type(original).forward.__closure__ or ()]
        original = next(c for c in cells if getattr(c, "__name__", None) == "get_relative_distance")
    return original


def _modeling(loop):
    if loop:
        import transformers.models.inkling2_loop.modeling_inkling2_loop as modeling
    else:
        import transformers.models.inkling2.modeling_inkling2 as modeling
    return modeling


@pytest.mark.parametrize("loop", [True, False])
def test_hub_kernel_wrapped_relative_distance_takes_flex(fx, monkeypatch, loop):
    import functools

    modeling = _modeling(loop)
    model = _tiny(loop)
    model.train()
    original = _stock_relative_distance(modeling)
    received = []

    @functools.wraps(original)
    def get_relative_distance(inputs_embeds, cache, is_sliding, **kwargs):
        received.append(kwargs)
        return original(inputs_embeds, cache, is_sliding)

    monkeypatch.setattr(
        modeling, "get_relative_distance", _hub_kernel_function(get_relative_distance)
    )
    assert fx._patch_classes(model) is None, fx._FAILED
    assert fx.enable_inkling2_flex(model, verbose = False), fx._FAILED
    distance = modeling.get_relative_distance(
        torch.empty(1, 4, 8), None, is_sliding = False, sentinel = 7
    )
    assert received[-1] == {"sentinel": 7}
    assert torch.equal(distance, original(torch.empty(1, 4, 8), None, is_sliding = False))
    text_config = model.config.text_config
    inputs, valid = _inputs("padded", 30)
    text_config._attn_implementation = "eager"
    eager_logits, eager_grads = _forward_backward(model, inputs, valid)
    text_config._attn_implementation = fx.ATTN_KEY
    fx.reset_stats()
    flex_logits, flex_grads = _forward_backward(model, inputs, valid)
    stats = fx.stats()
    assert stats["flex"] > 0 and stats["eager"] == 0 and stats["distance_skipped"] == 2, stats
    _assert_matches(flex_logits[valid], eager_logits[valid], flex_grads, eager_grads)


@pytest.mark.parametrize("loop", [True, False])
def test_hub_kernel_wrappers_still_pickle_and_dispatch(fx, loop):
    import pickle

    layer = pytest.importorskip("kernels._internals.layer.layer")
    modeling = _modeling(loop)
    if not isinstance(modeling.get_relative_distance, torch.nn.Module):
        pytest.skip("get_relative_distance is not hub-kernel decorated in this transformers")
    model = _tiny(loop)
    assert fx.enable_inkling2_flex(model, verbose = False), fx._FAILED
    funcs = [m._kernel_funcs for m in model.modules() if "_kernel_funcs" in m.__dict__]
    assert funcs
    restored = [pickle.loads(pickle.dumps(kernel_funcs)) for kernel_funcs in funcs]
    assert [r.keys() for r in restored] == [k.keys() for k in funcs]
    stock = type(modeling.get_relative_distance)
    count = sum(type(v) is stock for k in funcs for v in k.values())
    assert count and sum(type(v) is stock for r in restored for v in r.values()) == count
    assert (
        pickle.loads(pickle.dumps(modeling.get_relative_distance)) is modeling.get_relative_distance
    )

    calls = []

    def kernel(*args, **kwargs):
        calls.append(kwargs)
        return torch.zeros(1, 1, dtype = torch.long)

    token = layer._ACTIVE_KERNEL_FUNCS.set({id(modeling.get_relative_distance): (kernel, None)})
    try:
        out = modeling.get_relative_distance(
            torch.empty(1, 4, 8), None, is_sliding = True, sentinel = 1
        )
    finally:
        layer._ACTIVE_KERNEL_FUNCS.reset(token)
    assert calls == [{"sentinel": 1}] and out.shape == (1, 1)


@pytest.mark.parametrize(
    "capability,mode,min_length,expected",
    [
        ((7, 5), "auto", None, False),  # T4: flex measured 1.7x slower, eager stays
        ((8, 9), "auto", None, True),  # L4: flex measured 15% faster
        ((9, 0), None, None, True),  # unset = auto
        ((7, 5), "1", None, True),
        ((8, 0), "0", None, False),
        ((7, 5), "auto", "512", True),
        ((8, 0), "auto", "4096", False),
    ],
)
def test_auto_policy(fx, monkeypatch, capability, mode, min_length, expected):
    monkeypatch.setattr(fx, "_capability", lambda device: capability)
    # NVIDIA capabilities: on a ROCm build torch.version.hip is set and auto keeps eager (test_auto_policy_keeps_rocm_eager).
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_VERSION)
    if mode is None:
        monkeypatch.delenv(fx.ENV, raising = False)
    else:
        monkeypatch.setenv(fx.ENV, mode)
    if min_length is None:
        monkeypatch.delenv(fx.MIN_LEN_ENV, raising = False)
    else:
        monkeypatch.setenv(fx.MIN_LEN_ENV, min_length)
    assert fx._wants_flex(1024, 1024, 0, 0, "cuda") is expected
    # Decode steps and cached continuations never take flex.
    assert fx._wants_flex(1, 1025, 1024, 0, "cuda") is False


_CUDA_VERSION = str(torch.__version__).split("+")[0] + "+cu130"


@pytest.mark.parametrize("mode,expected", [("auto", False), (None, False), ("1", True)])
def test_auto_policy_keeps_sdk_wheel_eager(fx, monkeypatch, mode, expected):
    # AMD SDK / Radeon wheels leave torch.version.hip unset; the ROCm tag is only in __version__.
    monkeypatch.setattr(fx, "_capability", lambda device: (11, 5))
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0] + "+rocm7.14.0")
    monkeypatch.delenv(fx.MIN_LEN_ENV, raising = False)
    if mode is None:
        monkeypatch.delenv(fx.ENV, raising = False)
    else:
        monkeypatch.setenv(fx.ENV, mode)
    assert fx._wants_flex(1024, 1024, 0, 0, "cuda") is expected


def test_sdk_wheel_compiles_flex_static(fx, monkeypatch):
    compiles = []
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0] + "+rocm7.14.0")
    monkeypatch.setattr(fx, "_COMPILED_FLEX", None)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiles.append(kw) or fn)
    fx._flex_function(torch.device("cuda", 0))
    assert compiles == [{"dynamic": False}]


@pytest.mark.parametrize("mode,expected", [("auto", False), (None, False), ("1", True)])
def test_auto_policy_keeps_rocm_eager(fx, monkeypatch, mode, expected):
    # ROCm reports gfx numbers as capability (gfx1151 = (11, 5)); the dynamic-shape compiled flex is unmeasured there and
    # gave NaN LoRA gradients on gfx1151 after a recompile (unsloth-zoo#2663), so only an explicit "1" takes it.
    monkeypatch.setattr(fx, "_capability", lambda device: (11, 5))
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising = False)
    monkeypatch.delenv(fx.MIN_LEN_ENV, raising = False)
    if mode is None:
        monkeypatch.delenv(fx.ENV, raising = False)
    else:
        monkeypatch.setenv(fx.ENV, mode)
    assert fx._wants_flex(1024, 1024, 0, 0, "cuda") is expected


@pytest.mark.parametrize("loop", [True, False])
def test_output_attentions_keeps_eager_maps(fx, loop):
    # flex never forms the attention probabilities: a forward that collects them keeps eager attention, so every
    # language layer still returns its map (transformers drops a layer's None from `attentions`).
    model = _tiny(loop)
    model.eval()
    assert fx.enable_inkling2_flex(model, verbose = False)
    inputs, _ = _inputs("padded", 9)
    text_config = model.config.text_config
    out = {}
    for impl in ("eager", fx.ATTN_KEY):
        text_config._attn_implementation = impl
        fx.reset_stats()
        with torch.no_grad():
            out[impl] = (model(**inputs, use_cache = False, output_attentions = True), fx.stats())
    eager, (flex, stats) = out["eager"][0], out[fx.ATTN_KEY]
    assert len(eager.attentions) == text_config.num_hidden_layers + (2 - 1) * 6 * loop
    assert len(flex.attentions) == len(eager.attentions), stats
    assert stats["flex"] == 0 and stats["block_masks"] == 0, stats
    for a, b in zip(eager.attentions, flex.attentions):
        assert torch.equal(a, b)
    assert torch.equal(eager.logits, flex.logits)
    # Without the request the same model takes flex.
    fx.reset_stats()
    with torch.no_grad():
        model(**inputs, use_cache = False)
    assert fx.stats()["flex"] > 0


def test_whole_model_compile_traces_eager_attention(fx):
    # torch.compile(model, fullgraph = True) over the whole model: stock eager Inkling 2 traces in one graph, so the
    # flex wrappers (ContextVar state, the eager-only mask builder) step aside inside that trace.
    model = _tiny(False)
    model.eval()
    if not hasattr(model, "set_experts_implementation"):
        pytest.skip("no set_experts_implementation")
    # The tiny model's eager expert loop (.nonzero) cannot be captured in one graph; the grouped one (no float64) can.
    model.set_experts_implementation("grouped_mm")
    model.float()
    assert fx.enable_inkling2_flex(model, verbose = False)
    ids = torch.randint(3, 250, (1, 9), generator = torch.Generator().manual_seed(2))
    with torch.no_grad():
        model.config.text_config._attn_implementation = "eager"
        want = model(input_ids = ids, use_cache = False).logits
        model.config.text_config._attn_implementation = fx.ATTN_KEY
        torch._dynamo.reset()
        compiled = torch.compile(
            lambda x: model(input_ids = x, use_cache = False).logits, fullgraph = True
        )
        got = compiled(ids)
    torch._dynamo.reset()
    assert fx._TRACING_TEXT_FORWARD == [False]
    # Inductor fusion rounding in float32; a wrong mask or bias term is off by O(1).
    torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)


def test_auto_policy_mixed_cards_keep_eager(fx, monkeypatch):
    # The mask takes flex from the embedding device: embeddings on an L4 and layers on a T4 would run flex on the T4.
    monkeypatch.setattr(fx, "_ALLOW_CPU", False)
    monkeypatch.delenv(fx.MIN_LEN_ENV, raising = False)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", _CUDA_VERSION)
    capability = {0: (8, 9), 1: (7, 5)}
    monkeypatch.setattr(fx, "_capability", lambda device: capability[device.index])
    model = _tiny(False)
    devices = {torch.device("cuda", 0), torch.device("cuda", 1)}
    monkeypatch.setattr(fx, "_cuda_devices", lambda m: devices)
    assert not fx.enable_inkling2_flex(model, verbose = False)
    assert model.config.text_config._attn_implementation != fx.ATTN_KEY
    monkeypatch.setenv(fx.ENV, "1")  # forcing still takes it
    assert fx.enable_inkling2_flex(model, verbose = False)
    fx.disable_inkling2_flex(model)
    monkeypatch.delenv(fx.ENV)
    capability[1] = (8, 0)
    assert fx.enable_inkling2_flex(model, verbose = False)
    fx.disable_inkling2_flex(model)


def test_rocm_compiles_flex_with_static_shapes(fx, monkeypatch):
    # A forced ROCm run: dynamic-shape compiled flex gave NaN LoRA gradients on gfx1151 after a recompile
    # (unsloth-zoo#2663), dynamic = False was clean.
    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: calls.append(kw) or fn)
    for hip, expected in (("6.4.0", False), (None, None)):
        monkeypatch.setattr(torch.version, "hip", hip, raising = False)
        monkeypatch.setattr(
            torch, "__version__", _CUDA_VERSION if hip is None else "2.11.0+rocm7.13.0"
        )
        monkeypatch.setattr(fx, "_COMPILED_FLEX", None)
        fx._flex_function(torch.device("cuda", 0))
        assert calls[-1]["dynamic"] is expected


def test_mask_interface_is_marked_eager_for_compiled_builders(fx):
    # unsloth_zoo's compiled create_*_mask call transformers' uncompiled builder for a marked interface, so the
    # torch.compiler.disable'd BlockMask builder below it no longer splits their graphs.
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    fx._register()
    assert ALL_MASK_ATTENTION_FUNCTIONS[fx.ATTN_KEY]._unsloth_eager_mask_builder is True


def test_loop_message_input_is_checkpointed_under_flex(fx, monkeypatch):
    # Under ATTN_KEY the residual still runs eager attention, so the message checkpoint must engage, exact to stock.
    spec = importlib.util.spec_from_file_location(
        "_unsloth_inkling2", _ROOT / "unsloth" / "models" / "inkling2.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert fx.ATTN_KEY in m._MESSAGE_EAGER_ATTENTION
    model = _tiny(True)
    model.train()
    assert fx.enable_inkling2_flex(model, verbose = False), fx._FAILED
    assert model.config.text_config._attn_implementation == fx.ATTN_KEY
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    inputs, valid = _inputs("padded", 30)

    def run():
        saved = [0]

        def pack(t):
            saved[0] += t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            logits, grads = _forward_backward(model, inputs, valid)
        return logits, grads, saved[0]

    stock_logits, stock_grads, stock_saved = run()
    assert m.checkpoint_inkling2_message_inputs(model) == 1
    calls = []
    math = m._message_input_math
    monkeypatch.setattr(m, "_message_input_math", lambda *a: calls.append(1) or math(*a))
    # Short rows keep the stock residual under flex (the recompute only pays off on long rows).
    run()
    assert calls == []
    monkeypatch.setenv("UNSLOTH_INKLING2_MESSAGE_CHECKPOINT_MIN_TOKENS", "60")
    fx.reset_stats()
    logits, grads, saved = run()
    # 6 message calls, each forward + recompute.
    assert len(calls) == 12, len(calls)
    assert fx.stats()["flex"] > 0
    assert saved < stock_saved
    assert torch.equal(logits, stock_logits)
    assert grads.keys() == stock_grads.keys()
    for n in stock_grads:
        torch.testing.assert_close(grads[n], stock_grads[n], rtol = 0, atol = 0, equal_nan = True, msg = n)


# ---------------------------------------------------------------------------------------------------------------------
# Split backward: flex for q / k / v with the relative bias constant, a banded pass for d rel_logits


def _bias_inputs(
    window,
    B = 2,
    H = 4,
    KV = 2,
    L = 150,
    D = 8,
    E = 24,
):
    torch.manual_seed(0)
    make = lambda *shape: torch.randn(*shape, dtype = torch.float64, requires_grad = True)
    q, k, v = make(B, H, L, D), make(B, KV, L, D), make(B, KV, L, D)
    rel, sink = make(B, L, H, E), make(B, L, H)
    keep = torch.ones(B, L, dtype = torch.bool)
    keep[1, :7] = False  # left padding: rows 0..6 of batch 1 see nothing

    def mask_mod(b, h, qi, ki):
        ok = (ki <= qi) & keep[b, ki]
        return ok & (ki > qi - window) if window else ok

    block_mask = flex_mod.create_block_mask(mask_mod, B, None, L, L, device = "cpu", _compile = False)
    return (q, k, v, rel, sink), block_mask, keep, D, E


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("window", [None, 16])
def test_split_backward_matches_eager_formula(fx, monkeypatch, window, checkpointed):
    monkeypatch.setattr(fx, "_SPLIT_ON_CPU", True)
    (q, k, v, rel, sink), block_mask, keep, D, E = _bias_inputs(window)

    def attention(*tensors):
        return fx.inkling2_flex_attention(
            *tensors[:3], block_mask, tensors[3], tensors[4], D**-0.5, E
        )

    fx.reset_stats()
    if checkpointed:  # saved-tensor hooks: the backward recomputes flex
        out = torch.utils.checkpoint.checkpoint(attention, q, k, v, rel, sink, use_reentrant = False)
    else:  # the forward keeps flex's graph
        out = attention(q, k, v, rel, sink)
    assert fx.stats()["split_backward"] >= 1 and fx.stats()["recomputed"] == 0, fx.stats()
    ref = _reference(q, k, v, rel, sink, D**-0.5, window, E, keep)
    torch.testing.assert_close(out, ref, rtol = 1e-10, atol = 1e-10)
    grad = torch.randn_like(ref)
    got = torch.autograd.grad((out * grad).sum(), (q, k, v, rel, sink))
    want = torch.autograd.grad((ref * grad).sum(), (q, k, v, rel, sink))
    for name, a, b in zip(("q", "k", "v", "rel", "sink"), got, want):
        torch.testing.assert_close(a, b, rtol = 1e-9, atol = 1e-10, msg = name)


def test_split_backward_matches_fused_backward(fx, monkeypatch):
    (q, k, v, rel, sink), block_mask, _, D, E = _bias_inputs(16)
    grad = torch.randn(q.shape[0], q.shape[2], q.shape[1], q.shape[3], dtype = torch.float64)

    def grads(split):
        monkeypatch.setattr(fx, "_SPLIT_ON_CPU", split)
        fx.reset_stats()
        out = fx.inkling2_flex_attention(q, k, v, block_mask, rel, sink, D**-0.5, E)
        assert fx.stats()["split_backward"] == int(split)
        return torch.autograd.grad((out * grad).sum(), (q, k, v, rel, sink))

    for a, b in zip(grads(True), grads(False)):
        torch.testing.assert_close(a, b, rtol = 1e-10, atol = 1e-11)


class _Spec:
    def __init__(
        self,
        device,
        head_dim = 128,
        requires_grad = True,
        length = 4096,
        dtype = torch.bfloat16,
    ):
        self.device = (
            torch.device(device) if device != "cuda" else types.SimpleNamespace(type = "cuda")
        )
        self.shape = (1, 48, length, head_dim)
        self.requires_grad = requires_grad
        self.dtype = dtype


@pytest.mark.parametrize(
    "env,device,full,length,head_dim,rel_grad,rocm,has_triton,expected",
    [
        (
            None,
            "cuda",
            True,
            4096,
            128,
            True,
            False,
            True,
            True,
        ),  # auto: full-attention layer from 4096 tokens
        ("auto", "cuda", True, 32768, 128, True, False, True, True),
        (
            None,
            "cuda",
            True,
            2048,
            128,
            True,
            False,
            True,
            False,
        ),  # auto: short sequences keep flex's gradient
        (
            None,
            "cuda",
            False,
            32768,
            128,
            True,
            False,
            True,
            False,
        ),  # auto: sliding layers keep flex's gradient
        ("1", "cuda", False, 2048, 128, True, False, True, True),  # forced: every layer
        ("0", "cuda", True, 32768, 128, True, False, True, False),  # opt-out
        (
            None,
            "cuda",
            True,
            4096,
            128,
            False,
            False,
            True,
            False,
        ),  # nothing to split: no bias gradient
        (
            "1",
            "cuda",
            True,
            4096,
            96,
            True,
            False,
            True,
            False,
        ),  # Triton tiles need a power-of-two head_dim
        (
            "1",
            "cuda",
            True,
            4096,
            128,
            True,
            True,
            True,
            False,
        ),  # ROCm keeps flex's own gradient (not measured)
        ("1", "cuda", True, 4096, 128, True, False, False, False),  # no Triton
        ("1", "cpu", True, 4096, 128, True, False, True, False),  # CPU only in tests
    ],
)
def test_split_backward_dispatch(
    fx, monkeypatch, env, device, full, length, head_dim, rel_grad, rocm, has_triton, expected
):
    if env is None:
        monkeypatch.delenv(fx.SPLIT_ENV, raising = False)
    else:
        monkeypatch.setenv(fx.SPLIT_ENV, env)
    module = fx._rel_bias_grad_module()
    assert module is not None, fx._FAILED
    monkeypatch.setattr(module, "triton_available", lambda: has_triton)
    monkeypatch.setattr(fx, "_is_rocm_torch", lambda: rocm)
    query = _Spec(device, head_dim, length = length)
    rel = _Spec(device, requires_grad = rel_grad)
    assert fx._split_backward_wanted(query, rel, full) is expected


@pytest.mark.parametrize(
    "dtype,head_dim,expected",
    [
        (torch.bfloat16, 128, True),
        (torch.float16, 64, True),
        (torch.float32, 128, False),  # TF32 tl.dot: d rel_logits far less exact than flex's own
        (torch.bfloat16, 256, False),  # tiles overflow shared memory on L4 / consumer cards
    ],
)
def test_split_backward_dtype_and_head_dim(fx, monkeypatch, dtype, head_dim, expected):
    monkeypatch.setenv(fx.SPLIT_ENV, "1")
    module = fx._rel_bias_grad_module()
    monkeypatch.setattr(module, "triton_available", lambda: True)
    monkeypatch.setattr(fx, "_is_rocm_torch", lambda: False)
    query = _Spec("cuda", head_dim, dtype = dtype)
    assert fx._split_backward_wanted(query, _Spec("cuda"), True) is expected


def test_flex_forward_marks_full_attention_layers(fx, monkeypatch):
    model = _tiny(False)
    assert fx.enable_inkling2_flex(model, verbose = False)
    seen = []
    original = fx.inkling2_flex_attention

    def spy(
        *args,
        full_attention = False,
        **kwargs,
    ):
        seen.append(full_attention)
        return original(*args, full_attention = full_attention, **kwargs)

    monkeypatch.setattr(fx, "inkling2_flex_attention", spy)
    with torch.no_grad():
        model(**_inputs("plain", 20)[0], use_cache = False)
    layer_types = model.config.text_config.layer_types
    assert seen == [t != "hybrid_sliding" for t in layer_types], (seen, layer_types)


def test_split_backward_falls_back_when_mask_mod_does_not_broadcast(fx, monkeypatch):
    monkeypatch.setattr(fx, "_SPLIT_ON_CPU", True)
    (q, k, v, rel, sink), block_mask, keep, D, E = _bias_inputs(None)
    original = block_mask.mask_mod

    def scalar_only(b, h, qi, ki):  # works under flex's vmap, not on broadcast index tensors
        if qi.ndim:
            raise RuntimeError("scalar indices only")
        return original(b, h, qi, ki)

    block_mask.mask_mod = scalar_only
    fx.reset_stats()
    out = fx.inkling2_flex_attention(q, k, v, block_mask, rel, sink, D**-0.5, E)
    assert fx.stats()["split_backward"] == 0
    ref = _reference(q, k, v, rel, sink, D**-0.5, None, E, keep)
    torch.testing.assert_close(out, ref, rtol = 1e-10, atol = 1e-10)


def test_rel_bias_grad_triton_kernel_matches_reference(fx, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    path = _ROOT / "unsloth" / "kernels" / "inkling2_rel_bias_grad.py"
    spec = importlib.util.spec_from_file_location("_inkling2_rel_bias_grad_interpret", path)
    kernels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernels)
    if not kernels.triton_available():
        pytest.skip(
            "triton imports but its language module does not (the kernel cannot be built here)"
        )
    torch.manual_seed(0)
    B, H, KV, L, D, E = 2, 4, 2, 150, 16, 40
    q, o, do = (torch.randn(B, H, L, D) for _ in range(3))
    k, v = torch.randn(B, KV, L, D), torch.randn(B, KV, L, D)
    rel = torch.randn(B, L, H, E)
    lse = torch.randn(B, H, L) + 5
    lse[1, :, :3] = float("-inf")  # rows that see nothing
    dlse = torch.randn(B, H, L)
    keep = torch.ones(B, L, dtype = torch.bool)
    keep[1, :7] = False
    visible = kernels.band_visibility(lambda b, h, qi, ki: (ki <= qi) & keep[b, ki], B, L, E, "cpu")
    for mask in (visible, None):
        args = (q, k, v, rel, lse, o, do, dlse, mask, D**-0.5)
        got = kernels.rel_bias_grad(*args, block_m = 32, block_n = 32)
        want = kernels.rel_bias_grad_reference(*args)
        torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)
        assert got.abs().sum() > 0


@pytest.mark.parametrize("reentrant", [None, False, True])
def test_model_split_backward_matches_eager(fx, monkeypatch, reentrant):
    monkeypatch.setattr(fx, "_SPLIT_ON_CPU", True)
    model = _tiny(False)
    model.train()
    assert fx.enable_inkling2_flex(model, verbose = False)
    if reentrant is not None:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs = {"use_reentrant": reentrant}
        )
        model.enable_input_require_grads()
    inputs, valid = _inputs("padded", 30)
    text_config = model.config.text_config
    text_config._attn_implementation = "eager"
    eager_logits, eager_grads = _forward_backward(model, inputs, valid)
    text_config._attn_implementation = fx.ATTN_KEY
    fx.reset_stats()
    flex_logits, flex_grads = _forward_backward(model, inputs, valid)
    assert fx.stats()["split_backward"] >= text_config.num_hidden_layers, fx.stats()
    assert fx.stats()["recomputed"] == 0
    _assert_matches(flex_logits[valid], eager_logits[valid], flex_grads, eager_grads)
