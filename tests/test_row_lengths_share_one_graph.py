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

needs_pass = pytest.mark.skipif(
    sys.platform != "linux" or tuple(int(n) for n in torch.__version__.split(".")[:2]) < (2, 9),
    reason = "needs a C++ compiler, and torch 2.9: older versions keep PyTorch's convolution",
)

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "unsloth")
_PKG = "_urow"
LENGTHS = [int(n) for n in os.environ.get("ROW_LENGTHS", "24,31,45,52,38,61").split(",")]


def _load(name):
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

# Kimi's attention writes out one step per token of a chunk. 64 steps, its default, compile for a minute per graph.
KIMI_CHUNK = 16


def _model(kind):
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
        if fn is None or "options" not in kwargs:
            return real_compile(fn, **kwargs)
        kept = {k: v for k, v in kwargs.items() if k in ("isolate_recompiles", "recompile_limit")}
        backend = Counter(kwargs["options"] or {})
        return real_compile(fn, backend = backend, fullgraph = False, dynamic = None, **kept)

    monkeypatch.setattr(torch, "compile", compile_)
    torch._dynamo.reset()
    yield count
    torch._dynamo.reset()


@needs_pass
@pytest.mark.parametrize("kind", MODELS)
def test_new_row_lengths_reuse_the_first_graphs(counted, monkeypatch, kind):
    if kind == "qwen3_next" and torch.__version__.startswith(("2.10.", "2.11.")):
        pytest.skip(
            "this torch writes C++ that does not compile for it, with PyTorch's convolution too"
        )
    # Plain C++ compiles in half the time. The convolution tests below keep the vector code.
    monkeypatch.setattr("torch._inductor.config.cpp.simdlen", 1)
    M = _load("_block_compile")
    torch.manual_seed(0)
    model = _model(kind).train()
    layers = [layer for found, _ in M._find_layer_lists(model) for layer in found]
    assert layers
    lengths, extra = LENGTHS, {}
    if kind == "kimi_linear":
        # Shorter rows as well: another number of chunks is another graph.
        lengths, extra = [n * KIMI_CHUNK // 64 for n in LENGTHS], {"chunk_size": KIMI_CHUNK}
    rows = {n: torch.randint(3, 250, (1, n)) for n in lengths}
    assert len(rows) == len(LENGTHS)

    def loss_of(ids):
        return model(input_ids = ids, labels = ids, use_cache = False, **extra).loss

    losses = {n: loss_of(ids) for n, ids in rows.items()}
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
            loss = loss_of(ids)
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


@needs_pass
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
    options = {"pre_grad_custom_pass": passes.GroupedConvAsShiftedRows()}
    plain = lambda x: conv(x) * 2
    compiled = torch.compile(plain, options = options)
    before = type(options["pre_grad_custom_pass"]).replaced
    for n in (24, 31, 45):
        x = torch.randn(2, 6, n, requires_grad = True)
        torch._dynamo.mark_dynamic(x, 2)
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
            limit = 1.5 * (eager.float() - exact).abs().max().item() + 1e-5 * (
                1 + exact.abs().max().item()
            )
            torch.testing.assert_close(got.float(), exact, rtol = 0, atol = limit)
    assert type(options["pre_grad_custom_pass"]).replaced > before
    before = type(options["pre_grad_custom_pass"]).replaced
    x = torch.randn(2, 6, 24)
    torch._dynamo.mark_dynamic(x, 2)
    torch.testing.assert_close(torch.compile(mixing, options = options)(x), mixing(x))
    assert type(options["pre_grad_custom_pass"]).replaced == before


@needs_pass
def test_one_row_length_keeps_the_convolution_of_a_short_conv_layer(counted):
    M, passes = _load("_block_compile"), _load("_short_conv_pass")
    torch.manual_seed(0)
    layers = [layer for found, _ in M._find_layer_lists(_model("lfm2")) for layer in found]
    (row_pass,) = passes.shifted_rows_options(layers).values()
    linear = torch.nn.ModuleDict(
        {"linear_attn": torch.nn.ModuleDict({"conv1d": torch.nn.Conv1d(4, 4, 4, groups = 4)})}
    )
    assert (
        row_pass.waits and not passes.shifted_rows_options([linear])["pre_grad_custom_pass"].waits
    )
    assert passes.shifted_rows_options([torch.nn.Linear(4, 4)]) == {}
    first, replaced = row_pass.uuid(), type(row_pass).replaced
    cls = type(layers[0])
    conv_layer = next(layer for layer in layers if hasattr(layer, "conv"))
    M._wrap(cls, {"pre_grad_custom_pass": row_pass}, kinds = 4)
    graphs = []
    try:
        for n in (24, 24, 31, 45):
            rows = torch.randn(1, n, 32, requires_grad = True)
            conv_layer(rows, position_embeddings = None).sum().backward()
            graphs.append(counted.graphs)
            assert (type(row_pass).replaced > replaced) == (graphs[-1] > graphs[0]), n
        assert graphs[0] == graphs[1]
    finally:
        cls.forward = getattr(cls.forward, "_unsloth_block_original", cls.forward)
    assert row_pass.uuid() != first


@needs_pass
@pytest.mark.parametrize("reentrant", [False, True])
def test_a_second_length_before_the_backward(counted, reentrant):
    M, passes = _load("_block_compile"), _load("_short_conv_pass")
    torch.manual_seed(0)
    model = _model("lfm2").train()
    model.gradient_checkpointing_enable(dict(use_reentrant = reentrant))
    model.enable_input_require_grads()
    layers = [layer for found, _ in M._find_layer_lists(model) for layer in found]
    rows = [torch.randint(3, 250, (1, n)) for n in (24, 31)]

    def step():
        model.zero_grad()
        losses = [model(input_ids = ids, labels = ids, use_cache = False).loss for ids in rows]
        sum(losses).backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        return torch.stack(losses).detach(), grads

    want, cls = step(), type(layers[0])
    M._wrap(cls, passes.shifted_rows_options(layers), kinds = 4)
    try:
        for _ in range(2):
            torch.testing.assert_close(step(), want, rtol = 1e-3, atol = 1e-4)
    finally:
        cls.forward = getattr(cls.forward, "_unsloth_block_original", cls.forward)


@pytest.mark.parametrize(
    "version,rows", [("2.7.1+cu126", 0), ("2.8.0", 0), ("2.9.0", 1), ("2.14.1+cu130", 1)]
)
def test_older_torch_keeps_its_options(monkeypatch, version, rows):
    passes = _load("_short_conv_pass")
    monkeypatch.setattr(torch, "__version__", version)
    layer = torch.nn.ModuleDict({"conv": torch.nn.Conv1d(4, 4, 4, groups = 4)})
    assert list(passes.shifted_rows_options([layer])) == ["pre_grad_custom_pass"] * rows
