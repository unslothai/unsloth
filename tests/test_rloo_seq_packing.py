# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402
import unsloth.models.rl_replacements as rl  # noqa: E402
import unsloth.models._fused_rl_logprobs as rl_fused  # noqa: E402

pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
rloo = pytest.importorskip("trl.trainer.rloo_trainer")
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

V = 64


class _Model(torch.nn.Module):
    def __init__(
        self,
        dtype = torch.float64,
        leak = False,
    ):
        super().__init__()
        torch.manual_seed(0)
        config = Qwen3Config(
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            vocab_size = V,
            max_position_embeddings = 128,
            attn_implementation = "sdpa",
        )
        inner = Qwen3ForCausalLM(config).to(dtype).eval()
        self.config = inner.config
        self.model = inner.model
        self.lm_head = inner.lm_head
        self.leak = leak
        self.calls = []

    def get_output_embeddings(self):
        return self.lm_head

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(
        self,
        input_ids,
        attention_mask = None,
        position_ids = None,
        packed_seq_lengths = None,
        logits_to_keep = 0,
        use_cache = None,
        pixel_values = None,
        **kwargs,
    ):
        self.calls.append("packed" if packed_seq_lengths is not None else "padded")
        if self.leak and packed_seq_lengths is not None:
            position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)
        h = self.model(
            input_ids = input_ids,
            attention_mask = attention_mask,
            position_ids = position_ids,
            use_cache = False,
        ).last_hidden_state
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
            return SimpleNamespace(logits = h)
        return SimpleNamespace(logits = self.lm_head(h))


class _Accel:
    def unwrap_model(self, model, **kwargs):
        return model


def _methods():
    import ast

    text = open(rloo.__file__, encoding = "utf-8").read()
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "RLOOTrainer"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_get_per_token_logps_and_entropies"
    )
    stock = "\n".join(text.split("\n")[fn.lineno - 1 : fn.end_lineno]) + "\n"
    if "fused_lm_head=True" in stock:
        pytest.skip("TRL >= 1.15 scores through its own fused lm_head")
    new = rl.rloo_trainer_fused_logprobs("_get_per_token_logps_and_entropies", stock)
    assert new != stock
    namespace = dict(vars(rloo))
    exec(compile("class _T:\n" + new, "<rloo>", "exec"), namespace)
    exec(compile("class _S:\n" + stock, "<rloo_stock>", "exec"), namespace)
    return namespace["_T"], namespace["_S"]


def _trainer(cls):
    t = cls.__new__(cls)
    t.temperature = 0.7
    t.model_kwarg_keys = ("input_ids", "attention_mask", "logits_to_keep")
    t.accelerator = _Accel()
    return t


_ROWS = [(6, 5), (3, 2), (1, 1), (4, 0), (5, 4)]


def _batch(
    rows = _ROWS,
    P = 6,
    C = 5,
):
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(1, V, (len(rows), P + C), generator = gen)
    mask = torch.zeros(len(rows), P + C, dtype = torch.long)
    for i, (p, c) in enumerate(rows):
        mask[i, P - p : P + c] = 1
    ids = ids.masked_fill(mask == 0, 0)
    return ids, mask, C


def _score(
    t,
    model,
    ids,
    mask,
    k,
    entropy = True,
    batch_size = 3,
    **kw,
):
    out = t._get_per_token_logps_and_entropies(
        model, ids, mask, k, batch_size = batch_size, compute_entropy = entropy, **kw
    )
    return out[0], out[1]


def _close(a, b, cm, tol):
    keep = cm.bool()
    torch.testing.assert_close(a.double()[keep], b.double()[keep], atol = tol, rtol = tol)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_RLOO_SEQ_PACKING", raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING", raising = False)
    monkeypatch.delenv("UNSLOTH_FUSED_LINEAR", raising = False)


def _padded(T, model, ids, mask, k, monkeypatch, **kw):
    monkeypatch.setenv("UNSLOTH_RLOO_SEQ_PACKING", "0")
    try:
        return _score(_trainer(T), model, ids, mask, k, **kw)
    finally:
        monkeypatch.delenv("UNSLOTH_RLOO_SEQ_PACKING")


def test_rloo_packing_matches_padded_fp64(monkeypatch):
    T, S = _methods()
    model = _Model()
    ids, mask, k = _batch()
    cm = mask[:, -k:]
    t = _trainer(T)
    with torch.no_grad():
        ref_l, ref_e = _padded(T, model, ids, mask, k, monkeypatch)
    trl_l, trl_e = _score(_trainer(S), model, ids, mask, k)
    model.calls.clear()
    with torch.no_grad():
        l1, e1 = _score(t, model, ids, mask, k)
    assert t._unsloth_rloo_packed_chunks == 2
    assert model._unsloth_seq_packing_rloo_ok is True
    model.calls.clear()
    with torch.no_grad():
        l2, e2 = _score(t, model, ids, mask, k)
    assert model.calls == ["packed", "packed"]
    for logps, ent in ((l1, e1), (l2, e2)):
        _close(logps, ref_l, cm, 1e-12)
        _close(ent, ref_e, cm, 1e-12)
        _close(logps, trl_l, cm, 1e-6)
        _close(ent, trl_e, cm, 1e-6)
        assert bool((logps[~cm.bool()] == 0).all()) and bool((ent[~cm.bool()] == 0).all())


def test_rloo_packing_gradients_match_padded_fp64(monkeypatch):
    T, S = _methods()
    model = _Model()
    ids, mask, k = _batch()
    cm = mask[:, -k:].double()
    t = _trainer(T)
    with torch.no_grad():
        _score(t, model, ids, mask, k)
    grads = []
    for packed in (True, False):
        model.zero_grad()
        model.calls.clear()
        if packed:
            logps, _ = _score(t, model, ids, mask, k, batch_size = None)
        else:
            logps, _ = _padded(T, model, ids, mask, k, monkeypatch, batch_size = None)
        loss = -(logps.double() * cm * torch.linspace(-1, 1, k)).sum() / cm.sum()
        loss.backward()
        grads.append((model.calls[:], loss.detach(), [p.grad.clone() for p in model.parameters()]))
    assert grads[0][0] == ["packed"] and grads[1][0] == ["padded"]
    torch.testing.assert_close(grads[0][1], grads[1][1], atol = 1e-12, rtol = 1e-12)
    # Kernel backward is float32, so weight grads match only to float32 rounding.
    for a, b in zip(grads[0][2], grads[1][2]):
        torch.testing.assert_close(a, b, atol = 1e-6, rtol = 1e-4)


def test_rloo_packing_gradient_pass_waits_for_verify():
    T, _ = _methods()
    model = _Model()
    ids, mask, k = _batch()
    t = _trainer(T)
    _score(t, model, ids, mask, k, batch_size = None)
    assert model.calls[-1:] == ["padded"]
    assert not t.__dict__.get("_unsloth_rloo_packed_chunks")


def test_rloo_packing_bf16_error_not_worse_than_padded(monkeypatch):
    T, S = _methods()
    exact = _Model()
    ids, mask, k = _batch()
    cm = mask[:, -k:].bool()
    ref, _ = _score(_trainer(S), exact, ids, mask, k, entropy = False)
    low = copy.deepcopy(exact).to(torch.bfloat16)
    t = _trainer(T)
    with torch.no_grad():
        packed, _ = _score(t, low, ids, mask, k, entropy = False)
    assert t._unsloth_rloo_packed_chunks == 2
    with torch.no_grad():
        stock, _ = _padded(T, low, ids, mask, k, monkeypatch, entropy = False)
    err_packed = (packed.double() - ref)[cm].abs().mean()
    err_stock = (stock.double() - ref)[cm].abs().mean()
    assert err_packed <= 1.5 * err_stock + 1e-3, (err_packed, err_stock)


@pytest.mark.parametrize(
    "case",
    ["kill_switch", "grpo_kill_switch", "vision", "hole", "empty_prompt", "leak"],
)
def test_rloo_packing_falls_back_to_padded(case, monkeypatch):
    T, S = _methods()
    model = _Model(leak = case == "leak")
    ids, mask, k = _batch()
    kw = {}
    if case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_RLOO_SEQ_PACKING", "0")
    elif case == "grpo_kill_switch":
        monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    elif case == "vision":
        kw = {"pixel_values": torch.zeros(len(ids), 1)}
    elif case == "hole":
        mask[0, 7] = 0
    elif case == "empty_prompt":
        ids, mask, k = _batch(rows = [(0, 3), (2, 2)], P = 2, C = 3)
    t = _trainer(T)
    model.calls.clear()
    with torch.no_grad():
        logps, ent = _score(t, model, ids, mask, k, batch_size = len(ids), **kw)
    assert "packed" not in model.calls[-1:], model.calls
    assert not t.__dict__.get("_unsloth_rloo_packed_chunks")
    if case != "vision":
        ref_l, ref_e = _score(_trainer(S), model, ids, mask, k, batch_size = len(ids))
        _close(logps, ref_l, mask[:, -k:], 1e-6)


def test_rloo_packing_kill_holds_for_later_chunks(monkeypatch):
    T, _ = _methods()
    model = _Model()
    ids, mask, k = _batch()
    t = _trainer(T)
    verdicts = []

    def kill(unwrapped, *args):
        verdicts.append(1)
        unwrapped._unsloth_seq_packing_rloo_ok = False
        return False

    monkeypatch.setattr(rl_fused, "_rloo_verify", kill)
    _score(t, model, ids, mask, k, batch_size = 3)  # warm the one-time leak probe
    model.__dict__.pop("_unsloth_seq_packing_rloo_ok", None)
    verdicts.clear()
    model.calls.clear()
    with torch.no_grad():
        _score(t, model, ids, mask, k, batch_size = 3)
    assert verdicts == [1]
    assert model.calls == ["packed", "padded", "padded"]
    assert model._unsloth_seq_packing_rloo_ok is False


def test_rloo_check_for_rounding_asks_for_hidden_states(monkeypatch):
    """Logits of the whole vocabulary could run out of memory, which reads as a leak."""
    seen = []

    def rounding(*args):
        seen.append(os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES"))
        return True

    monkeypatch.delenv("UNSLOTH_RETURN_HIDDEN_STATES", raising = False)
    monkeypatch.setattr(rl, "_unsloth_seq_packing_rounding", rounding)
    keep = torch.ones(2, 6, dtype = torch.bool)
    reference = torch.zeros(2, 4)
    args = (keep, [6, 6], 12, 6, 2), reference + 2.0, reference, keep[:, -4:].float()
    model = _Model()
    assert rl_fused._rloo_verify(model, *args, torch.ones(2, 6, dtype = torch.long)) is True
    assert seen == ["1"] and "UNSLOTH_RETURN_HIDDEN_STATES" not in os.environ
    assert model._unsloth_seq_packing_rloo_ok is True
