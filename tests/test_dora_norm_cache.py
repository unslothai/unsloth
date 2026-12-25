# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The factored DoRA norm is computed once per optimizer step and reused by every gradient accumulation
micro-batch and every gradient checkpointing recompute, with the same loss and gradients as recomputing it."""

import importlib.util
import os
import sys

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora import dora as peft_dora  # noqa: E402
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")
_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_LAYERS = 2
_MODULES = _LAYERS * len(_TARGETS)


@pytest.fixture
def dora_mod(monkeypatch):
    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    monkeypatch.delenv("UNSLOTH_DORA_FACTORED_NORM", raising = False)
    monkeypatch.delenv("UNSLOTH_DORA_NORM_CACHE", raising = False)
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_cache", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod.patch_peft_dora_factored_norm()
    yield mod


def _model(seed = 0):
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = _LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    base = transformers.LlamaForCausalLM(cfg).to(torch.bfloat16)
    lcfg = LoraConfig(
        r = 4,
        lora_alpha = 8,
        lora_dropout = 0.0,
        use_dora = True,
        target_modules = _TARGETS,
        init_lora_weights = False,  # random lora_B, so the norm sees a real update
    )
    model = get_peft_model(base, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    return model


def _gpt2():
    """Conv1D layers, whose weights PEFT transposes."""
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size = 128,
        n_embd = 64,
        n_layer = _LAYERS,
        n_head = 4,
        n_positions = 64,
        resid_pdrop = 0.0,
        embd_pdrop = 0.0,
        attn_pdrop = 0.0,
    )
    lcfg = LoraConfig(
        r = 4,
        use_dora = True,
        fan_in_fan_out = True,
        target_modules = ["c_attn", "c_proj", "c_fc"],
        init_lora_weights = False,
    )
    model = get_peft_model(transformers.GPT2LMHeadModel(cfg).to(torch.bfloat16), lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    return model


def _batches(steps, ga):
    g = torch.Generator().manual_seed(1)
    return [[torch.randint(0, 128, (2, 12), generator = g) for _ in range(ga)] for _ in range(steps)]


def _train(
    mod,
    cache,
    steps = 3,
    ga = 4,
    make = _model,
):
    mod._NORM_CACHE = cache
    model = make()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = 1e-2)
    losses, grads, norms = [], [], []
    for batch in _batches(steps, ga):
        before = mod.STATS["norm"]
        for ids in batch:
            loss = model(input_ids = ids, labels = ids).loss / ga
            loss.backward()
            losses.append(loss.detach().float())
        norms.append(mod.STATS["norm"] - before)
        grads.append([p.grad.detach().float().clone() for p in params])
        opt.step()
        opt.zero_grad(set_to_none = True)
    return losses, grads, norms


def test_one_norm_per_module_per_step_with_identical_loss_and_grads(dora_mod):
    mod = dora_mod
    l0, g0, n0 = _train(mod, cache = False)
    hits = mod.STATS["norm_cached"]
    l1, g1, n1 = _train(mod, cache = True)
    # GA 4 x (forward + checkpoint recompute) = 8 norms per module per step without the cache, 1 with it.
    assert n0 == [8 * _MODULES] * 3
    assert n1 == [_MODULES] * 3
    assert mod.STATS["norm_cached"] - hits == 3 * 7 * _MODULES
    for a, b in zip(l0, l1):
        assert torch.equal(a, b)
    for step0, step1 in zip(g0, g1):
        for a, b in zip(step0, step1):
            assert torch.equal(a, b)


def test_conv1d_layers_train_with_checkpointing(dora_mod):
    l0, g0, _ = _train(dora_mod, cache = False, make = _gpt2)
    l1, g1, _ = _train(dora_mod, cache = True, make = _gpt2)
    assert all(torch.equal(a, b) for a, b in zip(l0, l1))
    for step0, step1 in zip(g0, g1):
        assert all(torch.equal(a, b) for a, b in zip(step0, step1))


def _out(model, ids):
    with torch.no_grad():
        return model(input_ids = ids).logits.float()


def _uncached(mod, model, ids):
    mod._NORM_CACHE = False
    try:
        return _out(model, ids)
    finally:
        mod._NORM_CACHE = True


def test_invalidated_by_scaling_load_adapter_merge_and_updates(dora_mod):
    mod = dora_mod
    mod._NORM_CACHE = True
    model = _model()
    ids = torch.randint(0, 128, (2, 12), generator = torch.Generator().manual_seed(2))
    first = _out(model, ids)
    n = mod.STATS["norm"]
    assert torch.equal(_out(model, ids), first)
    assert mod.STATS["norm"] == n  # cached

    # Scaling change.
    for m in model.modules():
        if hasattr(m, "set_scale") and hasattr(m, "lora_A"):
            m.set_scale("default", 0.5)
    out = _out(model, ids)
    assert mod.STATS["norm"] == n + _MODULES
    assert torch.equal(out, _uncached(mod, model, ids))
    assert not torch.equal(out, first)

    # Loading adapter weights into the live adapter (in-place copy).
    other = get_peft_model_state_dict(_model(seed = 3))
    set_peft_model_state_dict(model, other)
    n = mod.STATS["norm"]
    out = _out(model, ids)
    assert mod.STATS["norm"] == n + _MODULES
    assert torch.equal(out, _uncached(mod, model, ids))

    # A second adapter and switching between them.
    second = LoraConfig(
        r = 4, lora_alpha = 8, use_dora = True, target_modules = _TARGETS, init_lora_weights = False
    )
    model.add_adapter("second", second)
    set_peft_model_state_dict(model, other, adapter_name = "second")
    model.set_adapter("second")
    assert torch.equal(_out(model, ids), _uncached(mod, model, ids))
    model.set_adapter("default")
    assert torch.equal(_out(model, ids), _uncached(mod, model, ids))

    # Merge then unmerge writes the base weight in place.
    model.base_model.merge_adapter()
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "base_layer") and isinstance(
                getattr(m.base_layer, "weight", None), torch.Tensor
            ):
                m.base_layer.weight.mul_(1.01)
    model.base_model.unmerge_adapter()
    n = mod.STATS["norm"]
    out = _out(model, ids)
    assert mod.STATS["norm"] == n + _MODULES
    assert torch.equal(out, _uncached(mod, model, ids))

    # An optimizer that writes through .data (no _version bump, like fused AdamW) still invalidates.
    class _DataSGD(torch.optim.Optimizer):
        def step(self, closure = None):
            for group in self.param_groups:
                for p in group["params"]:
                    p.data.add_(0.05)

    lora = [p for n_, p in model.named_parameters() if "lora_" in n_ and "default" in n_]
    versions = [p._version for p in lora]
    _DataSGD(lora, {}).step()
    assert versions == [p._version for p in lora]
    n = mod.STATS["norm"]
    out = _out(model, ids)
    assert mod.STATS["norm"] == n + _MODULES
    assert torch.equal(out, _uncached(mod, model, ids))


def test_inference_mode_norm_not_reused_for_training(dora_mod):
    mod = dora_mod
    mod._NORM_CACHE = True
    model = _model()
    ids = torch.randint(0, 128, (2, 12), generator = torch.Generator().manual_seed(2))
    with torch.inference_mode():
        model(input_ids = ids)
    n = mod.STATS["norm"]
    model(input_ids = ids, labels = ids).loss.backward()
    assert mod.STATS["norm"] > n


def test_kill_switch(dora_mod, monkeypatch):
    mod = dora_mod
    monkeypatch.setenv("UNSLOTH_DORA_NORM_CACHE", "0")
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_off", _PATH)
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    assert off._NORM_CACHE is False


def test_cache_disabled_copy_keeps_the_hooked_impl(dora_mod, monkeypatch):
    """A second copy loaded with UNSLOTH_DORA_NORM_CACHE=0 must not rebind the op to its unhooked cache: a compiled
    norm would then miss an optimizer step that writes through .data (no version bump) and stay stale."""
    mod = dora_mod
    if not mod._HAS_NORM_OP:
        pytest.skip(reason = "torch without the cudagraph_unsafe tag registers no op")
    mod._NORM_CACHE = True
    ops = torch.ops.unsloth.__dict__
    monkeypatch.setenv("UNSLOTH_DORA_NORM_CACHE", "0")
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_off_impl", _PATH)
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    assert off._NORM_CACHE is False
    assert ops["_dora_norm_impl"] is mod._cached_norm
    torch.manual_seed(0)
    base = torch.nn.Linear(8, 16, bias = False)
    lora_a = torch.nn.Parameter(torch.randn(4, 8))
    lora_b = torch.nn.Parameter(torch.randn(16, 4))
    torch._dynamo.reset()

    @torch.compile(backend = "eager", fullgraph = True)
    def norm():
        return mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.float32)

    before = norm().clone()
    version = lora_b._version
    lora_b.data.add_(1.0)  # an optimizer write that keeps the version counter
    other = torch.nn.Parameter(torch.zeros(1))
    other.grad = torch.zeros(1)
    torch.optim.SGD([other], lr = 1.0).step()  # fires the step hooks
    assert lora_b._version == version
    after = norm()
    fresh = mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 1.0, torch.float32)
    assert not torch.equal(after, before)
    torch.testing.assert_close(after, fresh)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_compiled_forward_reads_the_cache(dora_mod, backend):
    mod = dora_mod
    if not mod._HAS_NORM_OP:
        pytest.skip(
            reason = "torch without the cudagraph_unsafe tag registers no op, so there is nothing to test"
        )
    mod._NORM_CACHE = True
    model = _model()
    ids = torch.randint(0, 128, (2, 12), generator = torch.Generator().manual_seed(2))
    ref = _uncached(mod, model, ids)
    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    counters.clear()
    layers = model.base_model.model.model.layers
    for layer in layers:
        layer.compile(backend = backend)
    try:
        n = mod.STATS["norm"]
        out = _out(model, ids)
        assert torch.equal(out, ref)
        assert mod.STATS["norm"] - n == _MODULES
        hits = mod.STATS["norm_cached"]
        for _ in range(3):
            assert torch.equal(_out(model, ids), ref)
        assert mod.STATS["norm"] - n == _MODULES
        assert mod.STATS["norm_cached"] - hits == 3 * _MODULES
        assert not counters["recompiles"]
        # An optimizer step refreshes it without recompiling.
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr = 1.0)
        for p in params:
            p.grad = torch.full_like(p, 0.01)
        opt.step()
        out = _out(model, ids)
        assert mod.STATS["norm"] - n == 2 * _MODULES
        assert torch.equal(out, _uncached(mod, model, ids))
        assert not counters["recompiles"]
    finally:
        for layer in layers:
            layer._compiled_call_impl = None
        torch._dynamo.reset()
