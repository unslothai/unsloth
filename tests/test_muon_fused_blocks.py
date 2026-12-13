# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
import torch
from real_accelerator import has_real_cuda  # tests/_shared, on sys.path via tests/conftest.py

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPT = os.path.join(_ROOT, "unsloth", "optimizers")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


M = _load("unsloth.optimizers.muon_fused_under_test", "muon.py")
COEFFS = M.DEFAULT_NS_COEFFICIENTS
F64 = torch.float64


def _ns64(x, steps = 5):
    a, b, c = COEFFS
    y = x.double()
    tall = y.shape[0] > y.shape[1]
    y = y.T if tall else y
    y = y / y.norm().clamp(min = 1e-7)
    for _ in range(steps):
        A = y @ y.T
        y = a * y + (b * A + c * A @ A) @ y
    return y.T if tall else y


def _grads(
    shape,
    steps,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator = g, dtype = F64) for _ in range(steps)]


def _run(params, grads_per_step, **kw):
    kw = {"lr": 0.02, "weight_decay": 0.1, "ns_dtype": F64, **kw}
    opt = M.UnslothMuon([{"params": params, "use_muon": True}], **kw)
    for grads in grads_per_step:
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
    return opt


def _index(t, axis, s):
    index = [slice(None)] * t.ndim
    index[axis] = s
    return t[tuple(index)]


SPECS = {
    "qkv_gqa": ((96, 32), (0, [slice(0, 32), slice(32, 64), slice(64, 96)])),
    "qkv_rows": ((64, 48), (0, [slice(0, 32), slice(32, 48), slice(48, 64)])),
    "qkv_negative": ((96, 32), (0, [slice(None, -64), slice(-64, -32), slice(-32, None)])),
    "gate_up": ((80, 24), (0, [slice(0, 40), slice(40, 80)])),
    "mla_kv_a": ((40, 32), (0, [slice(0, 32), slice(32, 40)])),
    "experts_rows": ((3, 32, 16), (1, [slice(0, 16), slice(16, 32)])),
    "experts_cols": ((3, 16, 40), (2, [slice(0, 20), slice(20, 40)])),
    "experts_interleaved": ((3, 16, 40), (2, [slice(0, None, 2), slice(1, None, 2)])),
}


@pytest.mark.parametrize("name", sorted(SPECS))
@pytest.mark.parametrize("batched", [True, False])
def test_fused_weight_steps_like_its_separate_blocks(name, batched):
    shape, spec = SPECS[name]
    axis, slices = spec
    g = torch.Generator().manual_seed(1)
    start = torch.randn(shape, generator = g, dtype = F64) * 0.1
    steps = _grads(shape, 3)
    fused = torch.nn.Parameter(start.clone())
    _run([fused], [[s] for s in steps], batched = batched, fused_blocks = {id(fused): spec})
    blocks = [torch.nn.Parameter(_index(start, axis, s).clone()) for s in slices]
    _run(blocks, [[_index(s, axis, b) for b in slices] for s in steps], batched = batched)
    for block, s in zip(blocks, slices):
        torch.testing.assert_close(
            _index(fused.detach(), axis, s), block.detach(), rtol = 0, atol = 1e-12
        )


def test_one_step_matches_float64_oracle_per_block():
    shape, spec = SPECS["qkv_gqa"]
    start = torch.zeros(shape, dtype = F64)
    grad = _grads(shape, 1, seed = 3)[0]
    fused = torch.nn.Parameter(start.clone())
    _run([fused], [[grad]], fused_blocks = {id(fused): spec}, nesterov = False, weight_decay = 0.0)
    # NS is scale-invariant, so step 1's momentum scaling drops out.
    for s in spec[1]:
        block = grad[s]
        lr = 0.02 * 0.2 * max(block.shape) ** 0.5
        torch.testing.assert_close(fused.detach()[s], -lr * _ns64(block), rtol = 0, atol = 1e-10)
    whole = -0.02 * 0.2 * max(shape) ** 0.5 * _ns64(grad)
    assert not torch.allclose(fused.detach(), whole, atol = 1e-3)


@pytest.mark.parametrize("off", ["env", "arg"])
def test_kill_switch_orthogonalizes_the_whole_matrix(monkeypatch, off):
    shape, spec = SPECS["gate_up"]
    start = torch.randn(shape, generator = torch.Generator().manual_seed(2), dtype = F64)
    steps = _grads(shape, 2)
    kw = {"fused_blocks": None}
    if off == "env":
        monkeypatch.setenv("UNSLOTH_MUON_SPLIT_FUSED", "0")
    else:
        kw["split_fused"] = False
    fused = torch.nn.Parameter(start.clone())
    kw["fused_blocks"] = {id(fused): spec}
    _run([fused], [[s] for s in steps], **kw)
    plain = torch.nn.Parameter(start.clone())
    _run([plain], [[s] for s in steps])
    torch.testing.assert_close(fused.detach(), plain.detach(), rtol = 0, atol = 0)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_compiled_step_splits_without_graph_breaks(name, monkeypatch):
    """torch.compile of opt.step: no data_ptr / storage_offset graph break, same per-block result as eager."""
    from torch._dynamo.utils import counters

    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False)
    shape, spec = SPECS[name]
    start = torch.randn(shape, dtype = torch.float32)
    steps = _grads(shape, 3, seed = 2)
    out = []
    for compiled in (False, True):
        torch._dynamo.reset()
        counters.clear()
        fused = torch.nn.Parameter(start.clone())
        opt = M.UnslothMuon(
            [{"params": [fused], "use_muon": True}], lr = 0.02, weight_decay = 0.1,
            fused_blocks = {id(fused): spec},
        )  # fmt: skip
        step = torch.compile(opt.step, backend = "eager") if compiled else opt.step
        if compiled:
            # A break seen only in CI (shared xdist worker): log where it happened, pytest shows it on failure.
            torch._logging.set_logs(graph_breaks = True)
        try:
            for g in steps:
                fused.grad = g.float()
                step()
        finally:
            if compiled:
                torch._logging.set_logs()
        out.append(fused.detach().clone())
        if compiled:
            assert sum(counters["graph_break"].values()) == 0, dict(counters["graph_break"])
            assert counters["stats"]["unique_graphs"] > 0
    whole = torch.nn.Parameter(start.clone())
    _run([whole], [[g.float()] for g in steps], ns_dtype = torch.float32)
    torch.testing.assert_close(out[1], out[0], rtol = 1e-5, atol = 1e-6)
    assert not torch.allclose(out[1], whole.detach(), rtol = 1e-4, atol = 1e-5)


def test_stale_spec_that_does_not_cover_the_weight_steps_it_whole():
    """A spec whose blocks no longer tile the weight (replaced / resized) must not leave rows unstepped."""
    shape = (128, 32)
    stale = (0, [slice(0, 32), slice(32, 64), slice(64, 96)])
    start = torch.randn(shape, dtype = F64)
    steps = _grads(shape, 2, seed = 3)
    fused = torch.nn.Parameter(start.clone())
    _run([fused], [[g] for g in steps], fused_blocks = {id(fused): stale})
    whole = torch.nn.Parameter(start.clone())
    _run([whole], [[g] for g in steps])
    torch.testing.assert_close(fused.detach(), whole.detach(), rtol = 0, atol = 0)


def test_momentum_state_keeps_the_fused_shape():
    shape, spec = SPECS["qkv_gqa"]
    fused = torch.nn.Parameter(torch.zeros(shape, dtype = F64))
    opt = _run([fused], [[g] for g in _grads(shape, 2)], fused_blocks = {id(fused): spec})
    assert opt.state[fused]["momentum_buffer"].shape == shape
    restored = M.UnslothMuon(
        [{"params": [fused], "use_muon": True}], lr = 0.02, fused_blocks = {id(fused): spec}
    )
    restored.load_state_dict(opt.state_dict())
    assert restored.state[fused]["momentum_buffer"].shape == shape


def _phi3(transformers):
    config = transformers.Phi3Config(
        vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, pad_token_id = 0,
    )  # fmt: skip
    return transformers.Phi3ForCausalLM(config)


def test_fused_blocks_for_phi3():
    transformers = pytest.importorskip("transformers")
    model = _phi3(transformers)
    blocks = M.fused_blocks_for(model)
    layer = model.model.layers[0]
    qkv = blocks[id(layer.self_attn.qkv_proj.weight)]
    assert qkv == (0, [slice(0, 32), slice(32, 48), slice(48, 64)])
    assert blocks[id(layer.mlp.gate_up_proj.weight)] == (0, [slice(0, 48), slice(48, 96)])
    assert len(blocks) == 2


def test_fused_blocks_for_mla_and_expert_stacks():
    def module(name, **attrs):
        return type(name, (torch.nn.Module,), {})()

    config = types.SimpleNamespace(
        hidden_size = 16, kv_lora_rank = 12, qk_rope_head_dim = 4, num_attention_heads = 2
    )
    root = torch.nn.Module()
    root.config = config
    attn = module("DeepseekV3Attention")
    attn.kv_a_proj_with_mqa = torch.nn.Linear(16, 16, bias = False)
    experts = module("Qwen3MoeExperts")
    experts.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 24, 16))
    transposed = module("Llama4TextExperts")
    transposed.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 16, 24))
    interleaved = module("GptOssExperts")
    interleaved.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 16, 24))
    flagged = module("SomeExperts")
    flagged.is_transposed, flagged.is_concatenated = False, False
    flagged.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 24, 16))
    root.layers = torch.nn.ModuleList([attn, experts, transposed, interleaved, flagged])
    blocks = M.fused_blocks_for(root)
    assert blocks[id(attn.kv_a_proj_with_mqa.weight)] == (0, [slice(0, 12), slice(12, 16)])
    assert blocks[id(experts.gate_up_proj)] == (1, [slice(0, 12), slice(12, 24)])
    assert blocks[id(transposed.gate_up_proj)] == (2, [slice(0, 12), slice(12, 24)])
    assert blocks[id(interleaved.gate_up_proj)] == (2, [slice(0, None, 2), slice(1, None, 2)])
    assert blocks[id(flagged.gate_up_proj)] == (1, [slice(0, None, 2), slice(1, None, 2)])


def test_unknown_or_mismatched_layouts_stay_whole():
    root = torch.nn.Module()
    root.config = types.SimpleNamespace(
        hidden_size = 16, num_attention_heads = 4, num_key_value_heads = 4, kv_lora_rank = 8,
        qk_rope_head_dim = 4,
    )  # fmt: skip
    codegen = type("CodeGenAttention", (torch.nn.Module,), {})()
    codegen.qkv_proj = torch.nn.Linear(16, 48, bias = False)  # mp_num interleaved layout
    mla = type("Attn", (torch.nn.Module,), {})()
    mla.kv_a_proj_with_mqa = torch.nn.Linear(16, 20, bias = False)
    square = type("Experts", (torch.nn.Module,), {})()
    square.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 16, 16))
    root.layers = torch.nn.ModuleList([codegen, mla, square])
    assert M.fused_blocks_for(root) == {}


def test_trainer_kwargs_carry_the_blocks_and_the_opt_out():
    transformers = pytest.importorskip("transformers")
    model = _phi3(transformers)
    args = types.SimpleNamespace(
        learning_rate = 1e-3, weight_decay = 0.0, adam_beta1 = 0.9, adam_beta2 = 0.999,
        adam_epsilon = 1e-8, optim_args = "split_fused=false",
    )  # fmt: skip
    cls, kwargs = M.get_muon_cls_and_kwargs(args, model)
    assert kwargs["split_fused"] is False and len(kwargs["fused_blocks"]) == 2
    opt = cls(
        M.muon_param_groups(model), **{k: v for k, v in kwargs.items() if k != "adamw_param_ids"}
    )
    assert opt.fused_blocks == {}
    args.optim_args = None
    _, kwargs = M.get_muon_cls_and_kwargs(args, model)
    opt = cls(
        M.muon_param_groups(model), **{k: v for k, v in kwargs.items() if k != "adamw_param_ids"}
    )
    assert len(opt.fused_blocks) == 2


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda() or torch.version.hip is not None, reason = "CUDA graphs")
def test_cuda_graph_step_splits_like_separate_blocks():
    shape, spec = (192, 64), (0, [slice(0, 64), slice(64, 128), slice(128, 192)])
    g = torch.Generator().manual_seed(5)
    start = torch.randn(shape, generator = g) * 0.1
    steps = [torch.randn(shape, generator = g) for _ in range(5)]

    def train(params, grads_of, **kw):
        opt = M.UnslothMuon([{"params": params, "use_muon": True}], lr = 0.02, weight_decay = 0.1, **kw)
        for s in steps:
            for p, grad in zip(params, grads_of(s)):
                p.grad = grad.cuda()
            opt.step()
        return opt

    fused = torch.nn.Parameter(start.clone().cuda())
    opt = train([fused], lambda s: [s], fused_blocks = {id(fused): spec})
    plans = opt.__dict__.get("_muon_graphs", {})
    assert (
        len(plans) == 1 and next(iter(plans.values())).graph
    ), "fused blocks must keep the CUDA graph"
    blocks = [torch.nn.Parameter(start[s].clone().cuda()) for s in spec[1]]
    train(blocks, lambda s: [s[b] for b in spec[1]])
    for block, s in zip(blocks, spec[1]):
        torch.testing.assert_close(fused.detach()[s], block.detach(), rtol = 0, atol = 1e-6)
