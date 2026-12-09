# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora import dora as peft_dora  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")
_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_LAYERS = 2
_MODULES = _LAYERS * len(_TARGETS)
_STEPS = 3
_GA = 4


@pytest.fixture
def dora_mod(monkeypatch):
    from torch.optim import optimizer

    # Reloaded copies install global hooks and replace the custom op's implementation.
    # Keep both local to the test so later compiled optimizers cannot inherit them.
    monkeypatch.setattr(
        optimizer, "_global_optimizer_post_hooks", optimizer._global_optimizer_post_hooks.copy()
    )
    ops = torch.ops.unsloth.__dict__
    monkeypatch.setitem(ops, "_dora_norm_impl", ops.get("_dora_norm_impl"))
    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    monkeypatch.delenv("UNSLOTH_DORA_FACTORED_NORM", raising = False)
    monkeypatch.delenv("UNSLOTH_DORA_PEEK_NORM_CACHE", raising = False)
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_peek", _PATH)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    assert mod.patch_peft_dora_factored_norm()
    calls = [0]
    real = peft_dora.dequantize_module_weight

    def counting_dequantize(module):
        calls[0] += 1
        return real(module).detach().clone()

    monkeypatch.setattr(peft_dora, "dequantize_module_weight", counting_dequantize)
    mod._test_dequant_calls = calls
    yield mod


def _model(dropout):
    torch.manual_seed(0)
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
        lora_dropout = dropout,
        use_dora = True,
        target_modules = _TARGETS,
        init_lora_weights = False,
    )
    model = get_peft_model(base, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    return model


def _train(
    mod,
    peek,
    dropout = 0.0,
):
    mod._PEEK_BEFORE_DEQUANT = peek
    model = _model(dropout)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr = 1e-2)
    g = torch.Generator().manual_seed(1)
    losses, grads, dequants = [], [], []
    for _ in range(_STEPS):
        before = mod._test_dequant_calls[0]
        for _ in range(_GA):
            ids = torch.randint(0, 128, (2, 12), generator = g)
            torch.manual_seed(2)
            loss = model(input_ids = ids, labels = ids).loss / _GA
            loss.backward()
            losses.append(loss.detach().float())
        dequants.append(mod._test_dequant_calls[0] - before)
        grads.append([p.grad.detach().float().clone() for p in params])
        opt.step()
        opt.zero_grad(set_to_none = True)
    return losses, grads, dequants


def _assert_same(a, b):
    l0, g0, _ = a
    l1, g1, _ = b
    for x, y in zip(l0, l1):
        assert torch.equal(x, y)
    for s0, s1 in zip(g0, g1):
        for x, y in zip(s0, s1):
            assert torch.equal(x, y)


def test_cache_hit_skips_dequantize_with_identical_loss_and_grads(dora_mod):
    mod = dora_mod
    off = _train(mod, peek = False)
    skipped = mod.STATS.get("dequant_skipped", 0)
    on = _train(mod, peek = True)
    assert off[2] == [8 * _MODULES] * _STEPS
    assert on[2] == [_MODULES] * _STEPS
    assert mod.STATS.get("dequant_skipped", 0) - skipped == _STEPS * 7 * _MODULES
    _assert_same(off, on)


def test_dropout_path_still_dequantizes(dora_mod):
    mod = dora_mod
    skipped = mod.STATS.get("dequant_skipped", 0)
    off = _train(mod, peek = False, dropout = 0.1)
    on = _train(mod, peek = True, dropout = 0.1)
    assert on[2] == off[2] == [8 * _MODULES] * _STEPS
    assert mod.STATS.get("dequant_skipped", 0) == skipped
    _assert_same(off, on)


def test_no_peek_without_the_norm_cache(dora_mod):
    mod = dora_mod
    mod._NORM_CACHE = False
    try:
        _, _, dequants = _train(mod, peek = True)
    finally:
        mod._NORM_CACHE = True
    assert dequants == [8 * _MODULES] * _STEPS


def test_kill_switch(dora_mod, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DORA_PEEK_NORM_CACHE", "0")
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_peek_off", _PATH)
    off = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, off)
    spec.loader.exec_module(off)
    assert off._PEEK_BEFORE_DEQUANT is False


class _StoragelessWeight(torch.Tensor):
    @staticmethod
    def __new__(cls, t):
        return torch.Tensor._make_wrapper_subclass(cls, t.shape, dtype = t.dtype, device = t.device)

    def __init__(self, t):
        self.t = t

    @classmethod
    def __torch_dispatch__(
        cls,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        raise NotImplementedError(func)


def test_storageless_base_weight_skips_peek(dora_mod):
    lin = types.SimpleNamespace(weight = _StoragelessWeight(torch.randn(8, 8)))
    a, b = torch.randn(2, 8), torch.randn(8, 2)
    assert (
        dora_mod._peek_cached_norm((8, 8), torch.bfloat16, a.device, a, b, lin, 2.0, torch.bfloat16)
        is None
    )
