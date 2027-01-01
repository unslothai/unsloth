# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import importlib.machinery
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or tuple(int(n) for n in torch.__version__.split(".")[:2]) < (2, 7),
    reason = "needs a C++ compiler; torch 2.6 drops the option, and compiles no graph per row length",
)

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "unsloth")
_PKG = "_urow"
LENGTHS = [int(n) for n in os.environ.get("ROW_LENGTHS", "24,31,45,52,38,61").split(",")]


def _load(name):
    # By path: importing the unsloth package needs an accelerator.
    for package, path in ((_PKG, _ROOT), (_PKG + ".models", os.path.join(_ROOT, "models"))):
        if package not in sys.modules:
            module = types.ModuleType(package)
            module.__path__ = [path]
            module.__spec__ = importlib.machinery.ModuleSpec(package, None, is_package = True)
            sys.modules[package] = module
    return importlib.import_module(f"{_PKG}.models.{name}")


_BASE = dict(
    vocab_size = 256,
    hidden_size = 32,
    intermediate_size = 48,
    num_hidden_layers = 4,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    max_position_embeddings = 1024,
    pad_token_id = 0,
    bos_token_id = 1,
    eos_token_id = 2,
)
_GDN = dict(
    head_dim = 8,
    linear_key_head_dim = 8,
    linear_value_head_dim = 8,
    linear_num_key_heads = 2,
    linear_num_value_heads = 4,
)
_MOE = dict(moe_intermediate_size = 16, num_experts_per_tok = 2)
_MLA = dict(
    num_key_value_heads = 4,
    kv_lora_rank = 8,
    q_lora_rank = None,
    qk_rope_head_dim = 4,
    v_head_dim = 8,
    qk_nope_head_dim = 4,
)
_LINEAR = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
MODELS = {
    "qwen3_5_text": dict(_GDN),
    "qwen3_next": dict(
        _GDN,
        **_MOE,
        num_experts = 4,
        shared_expert_intermediate_size = 16,
        mlp_only_layers = [0, 1, 2, 3],
        layer_types = _LINEAR,
    ),
    "lfm2": dict(
        block_auto_adjust_ff_dim = False, layer_types = ["conv", "conv", "conv", "full_attention"]
    ),
    "olmo_hybrid": dict({k: v for k, v in _GDN.items() if k != "head_dim"}, layer_types = _LINEAR),
    "kimi_linear": dict(
        _MLA,
        **_MOE,
        num_local_experts = 4,
        linear_head_dim = 8,
        linear_num_heads = 4,
        layer_types = _LINEAR,
        mlp_layer_types = ["dense"] * 4,
    ),
    "zaya": dict(
        moe_intermediate_size = 16,
        num_experts_per_tok = 1,
        num_experts = 4,
        head_dim = 8,
        router_hidden_size = 16,
    ),
}

_NEMOCHONK = dict(
    vocab_size = 256,
    hidden_size = 32,
    intermediate_size = 48,
    layer_pattern = "M-M*EME*E",
    num_attention_heads = 4,
    head_dim = 8,
    index_n_heads = 2,
    index_head_dim = 8,
    index_topk = 12,
    linear_num_heads = 2,
    linear_key_head_dim = 8,
    linear_value_head_dim = 8,
    n_routed_experts = 4,
    num_experts_per_tok = 2,
    moe_intermediate_size = 16,
    moe_latent_size = 8,
)


def _model(kind):
    if kind == "nemochonk":
        pytest.importorskip("transformers.modeling_layers")
        configuration = _load("nemochonk.configuration")
        modeling = _load("nemochonk.modeling")
        config = configuration.NemoChonkConfig(**_NEMOCHONK)
        return modeling.NemoChonkForCausalLM(config)
    try:
        config = transformers.AutoConfig.for_model(kind, **{**_BASE, **MODELS[kind]})
    except ValueError as error:
        pytest.skip(f"this transformers has no {kind}: {error}")
    return transformers.AutoModelForCausalLM.from_config(config, attn_implementation = "sdpa")


@pytest.fixture(autouse = True)
def _compiled(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)
    # A graph from the disk cache skips the passes this file counts.
    monkeypatch.setattr("torch._inductor.config.fx_graph_cache", False)
    monkeypatch.setattr("torch._functorch.config.enable_autograd_cache", False, raising = False)


@pytest.fixture
def counted(monkeypatch):
    from torch._dynamo.testing import CompileCounterWithBackend

    real_compile = torch.compile
    count = types.SimpleNamespace(graphs = 0)

    class Counter(CompileCounterWithBackend):
        def __init__(self, options):
            super().__init__("inductor")
            self.options = {k: v for k, v in options.items() if k == "pre_grad_custom_pass"}

        def __call__(self, gm, example_inputs):
            from torch._inductor.compile_fx import compile_fx
            count.graphs += 1
            return compile_fx(gm, example_inputs, config_patches = self.options)

    def compile_(fn = None, **kwargs):
        if fn is None or "options" not in kwargs:  # not a decoder layer's own region
            return real_compile(fn, **kwargs)
        kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
        backend = Counter(kwargs["options"] or {})
        return real_compile(fn, backend = backend, fullgraph = False, dynamic = None, **kept)

    monkeypatch.setattr(torch, "compile", compile_)
    torch._dynamo.reset()
    yield count
    torch._dynamo.reset()


@pytest.mark.parametrize("kind", [*MODELS, "nemochonk"])
def test_new_row_lengths_reuse_the_first_graphs(counted, kind):
    M = _load("_block_compile")
    torch.manual_seed(0)
    model = _model(kind).train()
    layers = [layer for found, _ in M._find_layer_lists(model) for layer in found]
    assert layers
    rows = {n: torch.randint(3, 250, (1, n)) for n in LENGTHS}
    losses = {n: model(input_ids = ids, labels = ids, use_cache = False).loss for n, ids in rows.items()}
    grads = {}
    for n, loss in losses.items():
        model.zero_grad()
        loss.backward()
        grads[n] = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    classes = {type(layer) for layer in layers}
    for cls in classes:
        options = getattr(M, "shifted_rows_options", lambda layers: {})(
            [layer for layer in layers if type(layer) is cls]
        )
        M._wrap(cls, options, kinds = 4)
    counts = []
    try:
        for n, ids in rows.items():
            before = counted.graphs
            model.zero_grad()
            loss = model(input_ids = ids, labels = ids, use_cache = False).loss
            loss.backward()
            counts.append(counted.graphs - before)
            torch.testing.assert_close(loss, losses[n], rtol = 1e-4, atol = 1e-5)
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    torch.testing.assert_close(
                        parameter.grad,
                        grads[n][name],
                        rtol = 2e-2,
                        atol = 1e-4,
                        msg = f"{kind} {n} {name}",
                    )
        print("COUNTS", kind, torch.__version__, transformers.__version__, dict(zip(rows, counts)))
    finally:
        for cls in classes:
            cls.forward = getattr(cls.forward, "_unsloth_block_original", cls.forward)
    assert sum(counts[3:]) == 0, f"graphs compiled per row length: {dict(zip(rows, counts))}"


@pytest.mark.parametrize(
    "groups,bias,dilation,padding,autocast",
    [
        (6, False, 1, 3, False),
        (6, True, 2, 6, False),
        (6, True, 1, 0, True),
        (2, True, 2, 3, False),
        (3, False, 1, 0, True),
    ],
)
def test_shifted_rows_equal_the_convolution(groups, bias, dilation, padding, autocast):
    passes = _load("_short_conv_pass")
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(6, 12, 4, groups = groups, bias = bias, dilation = dilation, padding = padding)
    mixing = torch.nn.Conv1d(6, 6, 3, padding = 1)
    options = passes.shifted_rows_options([torch.nn.ModuleDict({"conv": conv})])
    plain = lambda x: conv(x) * 2
    compiled = torch.compile(plain, options = options)
    before = type(options["pre_grad_custom_pass"]).replaced
    for n in (24, 31, 45):
        x = torch.randn(2, 6, n, requires_grad = True)
        torch._dynamo.mark_dynamic(x, 2)  # as the decoder layers mark their rows
        results = {}
        for name, fn, half in (
            ("exact", plain, False),
            ("eager", plain, autocast),
            ("compiled", compiled, autocast),
        ):
            with torch.autocast("cpu", torch.bfloat16, enabled = half):
                out = fn(x)
            results[name] = [
                out,
                *torch.autograd.grad(out.float().pow(2).sum(), [x, *conv.parameters()]),
            ]
        assert results["compiled"][0].dtype == results["eager"][0].dtype
        for exact, eager, got in zip(*results.values()):
            # Half precision: no further from the exact numbers than PyTorch's own convolution.
            limit = 1.5 * (eager.float() - exact).abs().max().item() + 1e-5 * (
                1 + exact.abs().max().item()
            )
            torch.testing.assert_close(got.float(), exact, rtol = 0, atol = limit)
    assert type(options["pre_grad_custom_pass"]).replaced > before
    # A convolution that mixes all channels stays what it is.
    before = type(options["pre_grad_custom_pass"]).replaced
    x = torch.randn(2, 6, 24)
    torch._dynamo.mark_dynamic(x, 2)
    torch.testing.assert_close(torch.compile(mixing, options = options)(x), mixing(x))
    assert type(options["pre_grad_custom_pass"]).replaced == before
