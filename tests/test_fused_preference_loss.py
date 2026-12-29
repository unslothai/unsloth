# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL >= 0.29 DPO has no concatenated_forward, so the DPO cases need TRL 0.22-0.28."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import pathlib
import sys
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
trl = pytest.importorskip("trl")

from transformers import LlamaConfig


def _pristine_llama_for_causal_lm():
    """A fresh copy, since unsloth's patches on the shared Llama classes would reach this float64 CPU model."""
    import importlib.util
    import sys

    import transformers.models.llama.modeling_llama as installed

    name = "transformers.models.llama._pristine_modeling_llama"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, installed.__file__)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].LlamaForCausalLM


LlamaForCausalLM = _pristine_llama_for_causal_lm()
from transformers.modeling_outputs import CausalLMOutputWithPast

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_TRL_TRAINER_MODULES = {
    "DPOTrainer": ("trl.trainer.dpo_trainer",),
    "ORPOTrainer": ("trl.experimental.orpo.orpo_trainer", "trl.trainer.orpo_trainer"),
    "CPOTrainer": ("trl.experimental.cpo.cpo_trainer", "trl.trainer.cpo_trainer"),
}


def _trl_trainer(name):
    """Load TRL's class from its file: Unsloth's RL patch rebinds trl.<name> to the code under test."""
    for module_name in _TRL_TRAINER_MODULES[name]:
        try:
            spec = importlib.util.find_spec(module_name)
        except ModuleNotFoundError:
            continue
        if spec is None or spec.origin is None:
            continue
        # Same package so relative imports resolve; a private name so nothing patched reuses it.
        pristine_name = f"{module_name}_trl_reference_under_test"
        module = sys.modules.get(pristine_name)
        if module is None:
            module = importlib.util.module_from_spec(
                importlib.util.spec_from_file_location(pristine_name, spec.origin)
            )
            sys.modules[pristine_name] = module
            try:
                module.__spec__.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(pristine_name, None)
                raise
        trainer = getattr(module, name, None)
        if trainer is not None:
            assert not trainer.__name__.startswith("Unsloth"), trainer
            return trainer
    pytest.skip(f"this TRL has no {name}")


def _zoo_preference_loss():
    spec = importlib.util.find_spec("unsloth_zoo")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("unsloth_zoo not installed")
    path = (
        pathlib.Path(list(spec.submodule_search_locations)[0])
        / "fused_losses"
        / "preference_loss.py"
    )
    if not path.exists():
        pytest.skip("unsloth_zoo without fused_losses/preference_loss.py")
    return _load("_zoo_preference_loss_under_test", path)


@pytest.fixture
def dpo_module(monkeypatch):
    zoo = _zoo_preference_loss()
    module = _load("_unsloth_dpo_under_test", ROOT / "unsloth" / "models" / "dpo.py")
    monkeypatch.setattr(
        module, "_zoo_kernels", lambda: (zoo.fused_linear_token_logps, zoo.linear_mean_logits)
    )
    monkeypatch.setenv("UNSLOTH_FUSED_PREFERENCE_LOSS", "1")
    return module


VOCAB, HIDDEN = 61, 16


class HiddenStatesLlama(LlamaForCausalLM):
    softcap = 0.0
    calls = 0
    hidden_calls = 0

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        position_ids = None,
        logits_to_keep = 0,
        use_cache = None,
        **kwargs,
    ):
        type(self).calls += 1
        hidden = self.model(
            input_ids = input_ids,
            attention_mask = attention_mask,
            position_ids = position_ids,
            use_cache = False,
        ).last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
            type(self).hidden_calls += 1
            return CausalLMOutputWithPast(logits = hidden)
        logits = self.lm_head(hidden)
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return CausalLMOutputWithPast(logits = logits)


def _model(
    seed,
    softcap = 0.0,
    bias = False,
    vocab = VOCAB,
    hidden = HIDDEN,
):
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size = vocab,
        hidden_size = hidden,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    model = HiddenStatesLlama(config).double()
    if bias:
        model.lm_head.bias = torch.nn.Parameter(torch.randn(vocab, dtype = torch.float64))
    with torch.no_grad():
        model.lm_head.weight.mul_(8.0)
    model.softcap = softcap
    return model


class _Accelerator:
    device = torch.device("cpu")

    def unwrap_model(self, model):
        return model

    def gather_for_metrics(self, x):
        return x

    def gather(self, x):
        return x


def _rows(gen, n, lo, hi, pad, left):
    lengths = torch.randint(lo, hi + 1, (n,), generator = gen)
    width = int(lengths.max())
    ids = torch.full((n, width), pad, dtype = torch.long)
    mask = torch.zeros((n, width), dtype = torch.long)
    for i, length in enumerate(lengths.tolist()):
        tokens = torch.randint(1, VOCAB, (length,), generator = gen)
        if left:
            ids[i, width - length :] = tokens
            mask[i, width - length :] = 1
        else:
            ids[i, :length] = tokens
            mask[i, :length] = 1
    return ids, mask


PAD = 0


def _dpo_batch(seed, n = 3):
    gen = torch.Generator().manual_seed(seed)
    prompt_ids, prompt_mask = _rows(gen, n, 2, 6, PAD, left = True)
    chosen_ids, chosen_mask = _rows(gen, n, 1, 7, PAD, left = False)
    rejected_ids, rejected_mask = _rows(gen, n, 1, 5, PAD, left = False)
    return {
        "prompt_input_ids": prompt_ids,
        "prompt_attention_mask": prompt_mask,
        "chosen_input_ids": chosen_ids,
        "chosen_attention_mask": chosen_mask,
        "rejected_input_ids": rejected_ids,
        "rejected_attention_mask": rejected_mask,
    }


def _dpo_trainer(module, model, ref_model, fused, **overrides):
    DPOTrainer = _trl_trainer("DPOTrainer")

    if not hasattr(DPOTrainer, "concatenated_forward"):
        pytest.skip("TRL >= 0.29 DPOTrainer has no concatenated_forward")

    class Stub:
        concatenated_inputs = staticmethod(DPOTrainer.concatenated_inputs)
        dpo_loss = DPOTrainer.dpo_loss
        get_batch_loss_metrics = DPOTrainer.get_batch_loss_metrics
        compute_ref_log_probs = DPOTrainer.compute_ref_log_probs
        null_ref_context = DPOTrainer.null_ref_context

        def concatenated_forward(
            self,
            model,
            batch,
            is_ref_model = False,
        ):
            if fused:
                out = module.unsloth_fused_dpo_concatenated_forward(
                    self, model, batch, is_ref_model
                )
                assert out is not None, "fused path declined a supported case"
                return out
            out = DPOTrainer.concatenated_forward(self, model, batch, is_ref_model = is_ref_model)
            if self.args.ld_alpha is not None and not is_ref_model:
                # Legacy TRL splits LD-DPO at absolute positions; TRL 1.x counts within the completion.
                out["chosen_logps"], out["rejected_logps"] = _trl1_ld_logps(self, model, batch)
            if self.use_weighting:
                # Legacy TRL mixes post-roll logps with unrolled lssp; TRL 1.x aligns both.
                with torch.no_grad():
                    out["policy_weights"] = _trl1_policy_weights(self, model, batch)
            return out

    trainer = Stub()
    loss_type = overrides.pop("loss_type", "sigmoid")
    if loss_type == "aot_pair" and "aot_unpaired" in __import__("inspect").getsource(
        DPOTrainer.dpo_loss
    ):
        loss_type = "aot_unpaired"
    trainer.__dict__.update(
        accelerator = _Accelerator(),
        model = model,
        ref_model = ref_model,
        is_encoder_decoder = False,
        aux_loss_enabled = False,
        is_peft_model = False,
        ref_adapter_name = None,
        _peft_has_been_casted_to_bf16 = False,
        padding_value = PAD,
        pad_token_id = PAD,
        label_pad_token_id = -100,
        max_length = None,
        truncation_mode = "keep_end",
        use_logits_to_keep = False,
        padding_free = False,
        loss_type = loss_type if isinstance(loss_type, list) else [loss_type],
        loss_weights = None,
        beta = 0.1,
        label_smoothing = 0.0,
        reference_free = False,
        f_divergence_type = "reverse_kl",
        f_divergence_params = {},
        use_weighting = False,
    )
    args = dict(
        use_liger_loss = False,
        use_liger_kernel = False,
        rpo_alpha = None,
        ld_alpha = None,
        discopop_tau = 0.05,
    )
    for key in list(overrides):
        if key in args:
            args[key] = overrides.pop(key)
    trainer.args = types.SimpleNamespace(**args)
    trainer.__dict__.update(overrides)
    return trainer


def _completion_logps(trainer, model, batch):
    from trl.trainer.utils import flush_left

    cb = trainer.concatenated_inputs(batch, padding_value = PAD)
    input_ids = torch.cat((cb["prompt_input_ids"], cb["completion_input_ids"]), dim = 1)
    attention_mask = torch.cat(
        (cb["prompt_attention_mask"], cb["completion_attention_mask"]), dim = 1
    )
    completion = torch.cat(
        (torch.zeros_like(cb["prompt_attention_mask"]), cb["completion_attention_mask"]), dim = 1
    )
    attention_mask, input_ids, completion = flush_left(attention_mask, input_ids, completion)
    logits = model(input_ids = input_ids, attention_mask = attention_mask).logits
    logps = torch.log_softmax(logits[:, :-1].double(), dim = -1)
    logps = logps.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    return logps, completion[:, 1:].bool()


def _trl1_ld_logps(trainer, model, batch):
    logps, mask = _completion_logps(trainer, model, batch)
    pos = mask.cumsum(dim = 1)
    lens = mask.sum(dim = 1)
    n = lens.shape[0] // 2
    shared = torch.minimum(lens[:n], lens[n:]).repeat(2).unsqueeze(1)
    front = (logps * (mask & (pos <= shared))).sum(dim = 1)
    rear = (logps * (mask & (pos > shared))).sum(dim = 1)
    out = front + trainer.args.ld_alpha * rear
    return out[:n], out[n:]


def _trl1_policy_weights(trainer, model, batch):
    from trl.trainer.utils import flush_left

    cb = trainer.concatenated_inputs(batch, padding_value = PAD)
    input_ids = torch.cat((cb["prompt_input_ids"], cb["completion_input_ids"]), dim = 1)
    attention_mask = torch.cat(
        (cb["prompt_attention_mask"], cb["completion_attention_mask"]), dim = 1
    )
    completion = torch.cat(
        (torch.zeros_like(cb["prompt_attention_mask"]), cb["completion_attention_mask"]), dim = 1
    )
    attention_mask, input_ids, completion = flush_left(attention_mask, input_ids, completion)
    logits = model(input_ids = input_ids, attention_mask = attention_mask).logits[:, :-1].double()
    logprobs = torch.log_softmax(logits, dim = -1)
    logps = logprobs.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
    lssp = torch.logsumexp(2 * logprobs, dim = -1)
    mask = completion[:, 1:].bool()
    weights = ((logps - lssp) * mask).sum(dim = 1) / mask.sum(dim = 1)
    n = weights.shape[0] // 2
    return torch.clamp(torch.exp(weights[:n] + weights[n:]), max = 1)


def _run(trainer, model, batch):
    model.zero_grad(set_to_none = True)
    loss, metrics = trainer.get_batch_loss_metrics(model, dict(batch))
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), metrics, grads


def _assert_same(
    base,
    head,
    tol = 1e-9,
):
    (loss_b, metrics_b, grads_b), (loss_h, metrics_h, grads_h) = base, head
    assert torch.isfinite(loss_b)
    torch.testing.assert_close(loss_h, loss_b, rtol = tol, atol = tol)
    assert set(metrics_b) == set(metrics_h)
    for key in metrics_b:
        assert metrics_h[key] == pytest.approx(metrics_b[key], rel = tol, abs = tol), key
    assert set(grads_b) == set(grads_h)
    assert any(g.abs().sum() > 0 for g in grads_b.values())
    for name in grads_b:
        torch.testing.assert_close(grads_h[name], grads_b[name], rtol = tol, atol = tol, msg = name)


DPO_CASES = [
    dict(),
    dict(loss_type = "ipo"),
    dict(loss_type = "hinge"),
    dict(loss_type = "sigmoid", label_smoothing = 0.1),
    dict(loss_type = "robust", label_smoothing = 0.1),
    dict(loss_type = "exo_pair", label_smoothing = 0.1),
    dict(loss_type = "nca_pair"),
    dict(loss_type = "sppo_hard"),
    dict(loss_type = "apo_zero"),
    dict(loss_type = "apo_down"),
    dict(loss_type = "aot"),
    dict(loss_type = "aot_pair"),  # renamed aot_unpaired in TRL 0.28
    dict(loss_type = "discopop"),
    dict(loss_type = ["sigmoid", "sft"], loss_weights = [0.7, 0.3]),
    dict(rpo_alpha = 0.5),
    dict(ld_alpha = 0.5),
    dict(use_weighting = True),
    dict(beta = 2.0),
    dict(reference_free = True),
    dict(max_length = 7, truncation_mode = "keep_end"),
    dict(max_length = 7, truncation_mode = "keep_start"),
    dict(use_logits_to_keep = True),
    dict(padding_free = True),
    dict(softcap = 3.0),
    dict(bias = True),
]


@pytest.mark.parametrize(
    "case", DPO_CASES, ids = lambda c: "-".join(f"{k}={v}" for k, v in c.items()) or "default"
)
@pytest.mark.parametrize("reference", ["ref_model", "precomputed"])
def test_dpo_matches_trl(dpo_module, monkeypatch, case, reference):
    case = dict(case)
    softcap = case.pop("softcap", 0.0)
    bias = case.pop("bias", False)
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, softcap))
    batch = _dpo_batch(seed = 3)
    results = []
    for fused in (False, True):
        model = _model(0, softcap, bias)
        ref_model = _model(1, softcap, bias)
        trainer = _dpo_trainer(dpo_module, model, ref_model, fused, **dict(case))
        run_batch = dict(batch)
        if reference == "precomputed":
            with torch.no_grad():
                ref_chosen, ref_rejected = trainer.compute_ref_log_probs(run_batch)
            run_batch["ref_chosen_logps"], run_batch["ref_rejected_logps"] = (
                ref_chosen,
                ref_rejected,
            )
        HiddenStatesLlama.hidden_calls = 0
        results.append(_run(trainer, model, run_batch))
        if fused:
            assert HiddenStatesLlama.hidden_calls >= 1, "fused path never ran"
        else:
            assert HiddenStatesLlama.hidden_calls == 0
    _assert_same(*results)


def _explicit_batch(prompt, chosen, rejected):
    def rows(seqs, left):
        width = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), width), PAD, dtype = torch.long)
        mask = torch.zeros((len(seqs), width), dtype = torch.long)
        for i, x in enumerate(seqs):
            sl = slice(width - len(x), width) if left else slice(0, len(x))
            ids[i, sl] = torch.tensor(x)
            mask[i, sl] = 1
        return ids, mask

    batch = {}
    for key, seqs, left in (
        ("prompt", prompt, True),
        ("chosen", chosen, False),
        ("rejected", rejected, False),
    ):
        batch[f"{key}_input_ids"], batch[f"{key}_attention_mask"] = rows(seqs, left)
    return batch


@pytest.mark.parametrize("padding_free", [False, True])
def test_ld_dpo_prompt_longer_than_completion(dpo_module, monkeypatch, padding_free):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _explicit_batch(
        prompt = [[5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16]],
        chosen = [[20, 21], [22, 23, 24]],
        rejected = [[30, 31, 32], [33, 34]],
    )
    model = _model(0)
    trainer = _dpo_trainer(
        dpo_module, model, _model(1), fused = True, ld_alpha = 0.5, padding_free = padding_free
    )
    out = trainer.concatenated_forward(model, batch)
    with torch.no_grad():
        want_chosen, want_rejected = _trl1_ld_logps(trainer, model, batch)
    torch.testing.assert_close(out["chosen_logps"], want_chosen, rtol = 1e-9, atol = 1e-9)
    torch.testing.assert_close(out["rejected_logps"], want_rejected, rtol = 1e-9, atol = 1e-9)
    (out["chosen_logps"] - out["rejected_logps"]).sum().backward()
    assert model.lm_head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("key", ["rpo_alpha", "sft"])
@pytest.mark.parametrize("padding_free", [False, True])
def test_nll_keeps_completion_token_id_zero(dpo_module, monkeypatch, key, padding_free):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _explicit_batch(
        prompt = [[5, 6], [7, 8, 9]],
        chosen = [[0, 21, 0], [0, 0]],
        rejected = [[30], [31, 32]],
    )
    model = _model(0)
    extra = dict(rpo_alpha = 0.5) if key == "rpo_alpha" else dict(loss_type = ["sigmoid", "sft"])
    trainer = _dpo_trainer(
        dpo_module, model, _model(1), fused = True, padding_free = padding_free, **extra
    )
    out = trainer.concatenated_forward(model, batch)
    with torch.no_grad():
        logps, mask = _completion_logps(trainer, model, batch)
        n = logps.shape[0] // 2
        want = -logps[:n][mask[:n]].mean()
    assert torch.isfinite(out["nll_loss"])
    torch.testing.assert_close(out["nll_loss"], want, rtol = 1e-9, atol = 1e-9)


@pytest.mark.parametrize(
    "padding_free, use_logits_to_keep",
    [(False, False), (False, True), (True, False)],
)
def test_wpo_weighting_aligns_logps_and_lssp(
    dpo_module, monkeypatch, padding_free, use_logits_to_keep
):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _explicit_batch(
        prompt = [[5, 6], [7, 8, 9]],
        chosen = [[10, 11, 12], [13, 14]],
        rejected = [[20, 21, 22, 23], [24]],
    )
    model = _model(0)
    trainer = _dpo_trainer(
        dpo_module,
        model,
        _model(1),
        fused = True,
        use_weighting = True,
        padding_free = padding_free,
        use_logits_to_keep = use_logits_to_keep,
    )
    out = trainer.concatenated_forward(model, batch)
    with torch.no_grad():
        want = _trl1_policy_weights(trainer, model, batch)
    torch.testing.assert_close(out["policy_weights"], want, rtol = 1e-9, atol = 1e-9)


@pytest.mark.parametrize("padding_free", [False, True])
def test_ipo_averages_per_sequence(dpo_module, monkeypatch, padding_free):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _explicit_batch(
        prompt = [[5, 6], [7, 8, 9]],
        chosen = [[10, 11, 12], [13, 14]],
        rejected = [[20, 21, 22, 23], [24]],
    )
    model = _model(0)
    trainer = _dpo_trainer(
        dpo_module, model, _model(1), fused = True, loss_type = "ipo", padding_free = padding_free
    )
    out = trainer.concatenated_forward(model, batch)
    with torch.no_grad():
        logps, mask = _completion_logps(trainer, model, batch)
        avg = (logps * mask).sum(dim = 1) / mask.sum(dim = 1)
        n = avg.shape[0] // 2
    torch.testing.assert_close(out["chosen_logps"], avg[:n], rtol = 1e-9, atol = 1e-9)
    torch.testing.assert_close(out["rejected_logps"], avg[n:], rtol = 1e-9, atol = 1e-9)


def test_dpo_policy_equals_reference_gives_log2(dpo_module, monkeypatch):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    model = _model(0)
    trainer = _dpo_trainer(dpo_module, model, _model(0), fused = True)
    loss, metrics = trainer.get_batch_loss_metrics(model, _dpo_batch(seed = 5))
    assert loss.item() == pytest.approx(
        torch.log(torch.tensor(2.0, dtype = torch.float64)).item(), abs = 1e-12
    )
    assert metrics["rewards/margins"] == pytest.approx(0.0, abs = 1e-12)


def test_dpo_declines_vision_and_flag_off(dpo_module, monkeypatch):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    model = _model(0)
    trainer = _dpo_trainer(dpo_module, model, _model(1), fused = True)
    batch = _dpo_batch(seed = 3)
    batch["pixel_values"] = torch.zeros(3, 1)
    assert dpo_module.unsloth_fused_dpo_concatenated_forward(trainer, model, batch) is None
    monkeypatch.setenv("UNSLOTH_FUSED_PREFERENCE_LOSS", "0")
    assert (
        dpo_module.unsloth_fused_dpo_concatenated_forward(trainer, model, _dpo_batch(seed = 3))
        is None
    )


def test_dpo_falls_back_to_logits_when_forward_ignores_flag(dpo_module, monkeypatch):
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    monkeypatch.setattr(
        HiddenStatesLlama,
        "forward",
        lambda self, *a, **k: LlamaForCausalLM.forward(
            self, *a, **{x: y for x, y in k.items() if x != "use_cache"}
        ),
    )
    batch = _dpo_batch(seed = 3)
    results = []
    for fused in (False, True):
        model = _model(0)
        trainer = _dpo_trainer(dpo_module, model, _model(1), fused)
        results.append(_run(trainer, model, batch))
    _assert_same(*results)


def _orpo_batch(seed, n = 3):
    gen = torch.Generator().manual_seed(seed)
    batch = {}
    prompt_lengths = torch.randint(1, 5, (n,), generator = gen).tolist()
    prompts = [torch.randint(1, VOCAB, (p,), generator = gen) for p in prompt_lengths]
    for side, hi in (("chosen", 7), ("rejected", 5)):
        answers = [
            torch.randint(
                1, VOCAB, (int(torch.randint(1, hi + 1, (1,), generator = gen)),), generator = gen
            )
            for _ in range(n)
        ]
        width = max(len(p) + len(a) for p, a in zip(prompts, answers))
        ids = torch.full((n, width), PAD, dtype = torch.long)
        mask = torch.zeros((n, width), dtype = torch.long)
        labels = torch.full((n, width), -100, dtype = torch.long)
        for i, (p, a) in enumerate(zip(prompts, answers)):
            row = torch.cat([p, a])
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
            labels[i, len(p) : len(row)] = a
        batch[f"{side}_input_ids"], batch[f"{side}_attention_mask"], batch[f"{side}_labels"] = (
            ids,
            mask,
            labels,
        )
    return batch


def _orpo_trainer(module, model, method, fused, **overrides):
    Trainer = _trl_trainer("ORPOTrainer" if method == "orpo" else "CPOTrainer")

    class Stub:
        concatenated_inputs = staticmethod(Trainer.concatenated_inputs)
        get_batch_logps = staticmethod(Trainer.get_batch_logps)
        get_batch_loss_metrics = Trainer.get_batch_loss_metrics

        def concatenated_forward(self, model, batch):
            if fused:
                out = module.unsloth_fused_orpo_concatenated_forward(
                    self, model, batch, method = method
                )
                if out is not None:
                    return out
                assert fused == "auto", "fused path declined a supported case"
            return Trainer.concatenated_forward(self, model, batch)

    if method == "orpo":
        Stub.odds_ratio_loss = Trainer.odds_ratio_loss
    else:
        Stub.cpo_loss = Trainer.cpo_loss
    trainer = Stub()
    trainer.__dict__.update(
        accelerator = _Accelerator(),
        is_encoder_decoder = False,
        aux_loss_enabled = False,
        padding_value = PAD,
        pad_token_id = PAD,
        label_pad_token_id = -100,
        beta = 0.1,
        loss_type = "sigmoid",
        cpo_alpha = 1.0,
        simpo_gamma = 0.5,
        label_smoothing = 0.0,
        alpha = 0.0,
    )
    trainer.__dict__.update(overrides)
    return trainer


ORPO_CASES = [
    ("orpo", dict()),
    ("orpo", dict(beta = 1.0)),
    ("orpo", dict(softcap = 3.0)),
    ("cpo", dict()),
    ("cpo", dict(loss_type = "hinge")),
    ("cpo", dict(loss_type = "ipo")),
    ("cpo", dict(loss_type = "simpo", cpo_alpha = 0.0)),
    ("cpo", dict(loss_type = "simpo", cpo_alpha = 0.5, label_smoothing = 0.1)),
    ("cpo", dict(alpha = 0.3)),
    ("cpo", dict(bias = True)),
]


@pytest.mark.parametrize("method, case", ORPO_CASES, ids = lambda c: str(c))
def test_orpo_cpo_match_trl(dpo_module, monkeypatch, method, case):
    case = dict(case)
    softcap = case.pop("softcap", 0.0)
    bias = case.pop("bias", False)
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, softcap))
    batch = _orpo_batch(seed = 4)
    results = []
    for fused in (False, True):
        model = _model(0, softcap, bias)
        trainer = _orpo_trainer(dpo_module, model, method, fused, **case)
        if method == "cpo" and case.get("alpha", 0.0) and not hasattr(type(trainer), "cpo_loss"):
            pytest.skip("CPO alpha needs TRL with AlphaPO")
        HiddenStatesLlama.hidden_calls = 0
        results.append(_run(trainer, model, batch))
        assert (HiddenStatesLlama.hidden_calls >= 1) == fused
    _assert_same(*results)


def test_orpo_under_ddp_find_unused_falls_back(dpo_module, monkeypatch, tmp_path):
    """DDP(find_unused_parameters = True) would mark the trainable head ready twice."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    if dist.is_initialized():
        pytest.skip("a process group is already initialised")
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))

    class Unwrapping(_Accelerator):
        def unwrap_model(self, model):
            return getattr(model, "module", model)

    batch = _orpo_batch(seed = 4)
    reference = _run(_orpo_trainer(dpo_module, _model(0), "orpo", False), _model(0), batch)
    dist.init_process_group(
        "gloo", init_method = f"file://{tmp_path / 'store'}", rank = 0, world_size = 1
    )
    try:
        for find_unused in (True, False):
            model = _model(0)
            ddp = DistributedDataParallel(model, find_unused_parameters = find_unused)
            trainer = _orpo_trainer(dpo_module, model, "orpo", "auto", accelerator = Unwrapping())
            HiddenStatesLlama.hidden_calls = 0
            model.zero_grad(set_to_none = True)
            loss, metrics, _ = _run(trainer, ddp, batch)
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            assert (HiddenStatesLlama.hidden_calls >= 1) == (not find_unused)
            _assert_same(reference, (loss, metrics, grads))
    finally:
        dist.destroy_process_group()


def test_orpo_under_compiled_ddp_find_unused_falls_back(dpo_module, monkeypatch, tmp_path):
    """Accelerate's dynamo integration wraps DDP in torch.compile, leaving it on _orig_mod."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    if dist.is_initialized():
        pytest.skip("a process group is already initialised")
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))

    class Compiled(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

        def forward(self, *args, **kwargs):
            return self._orig_mod(*args, **kwargs)

    class Unwrapping(_Accelerator):
        def unwrap_model(self, model):
            return getattr(model, "_orig_mod", model).module

    batch = _orpo_batch(seed = 4)
    reference = _run(_orpo_trainer(dpo_module, _model(0), "orpo", False), _model(0), batch)
    dist.init_process_group(
        "gloo", init_method = f"file://{tmp_path / 'store'}", rank = 0, world_size = 1
    )
    try:
        for find_unused in (True, False):
            model = _model(0)
            compiled = Compiled(DistributedDataParallel(model, find_unused_parameters = find_unused))
            trainer = _orpo_trainer(dpo_module, model, "orpo", "auto", accelerator = Unwrapping())
            HiddenStatesLlama.hidden_calls = 0
            model.zero_grad(set_to_none = True)
            loss, metrics, _ = _run(trainer, compiled, batch)
            grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            assert (HiddenStatesLlama.hidden_calls >= 1) == (not find_unused)
            _assert_same(reference, (loss, metrics, grads))
    finally:
        dist.destroy_process_group()


def test_orpo_under_fsdp1_falls_back(dpo_module, monkeypatch, tmp_path):
    """FSDP1 reshards the head's parameter view after its forward, so the fused path must not read it."""
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a process group is already initialised")
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
    except Exception:
        pytest.skip("no FSDP1")
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))

    class Unwrapping(_Accelerator):
        def unwrap_model(self, model):
            return getattr(model, "module", model)

    batch = _orpo_batch(seed = 4)
    dist.init_process_group(
        "gloo", init_method = f"file://{tmp_path / 'store'}", rank = 0, world_size = 1
    )
    try:
        model = _model(0)
        wrapped = FullyShardedDataParallel(
            model, device_id = torch.device("cpu"), use_orig_params = True
        )
        trainer = _orpo_trainer(dpo_module, model, "orpo", "auto", accelerator = Unwrapping())
        assert dpo_module._output_head(trainer, wrapped) == (None, None)
        HiddenStatesLlama.hidden_calls = 0
        loss = _run(trainer, wrapped, batch)[0]
        assert torch.isfinite(loss) and HiddenStatesLlama.hidden_calls == 0
        assert dpo_module._output_head(trainer, model)[1] is not None
    finally:
        dist.destroy_process_group()


def _real_hidden_states_helpers():
    text = (ROOT / "unsloth" / "models" / "rl_replacements.py").read_text(encoding = "utf-8")
    start = text.index("def _unsloth_grpo_returns_hidden_states(")
    end = text.index("_GRPO_HIDDEN_STATES_WIDTH_DISPATCH = ")
    package = types.ModuleType("_fake_unsloth_models")
    package.__path__ = []
    helpers = types.ModuleType("_fake_unsloth_models.rl_replacements")
    exec(text[start:end], helpers.__dict__)
    return package, helpers


@pytest.mark.parametrize("honours_flag", [False, True])
def test_square_head_needs_explicit_hidden_states_signal(dpo_module, monkeypatch, honours_flag):
    """vocab_size == hidden_size: logits look like hidden states, so only a marked forward is fused."""
    package, helpers = _real_hidden_states_helpers()
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, helpers.__name__, helpers)
    monkeypatch.setattr(dpo_module, "__package__", package.__name__)
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    if honours_flag:
        monkeypatch.setattr(
            HiddenStatesLlama, "__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__", True, raising = False
        )
    else:
        monkeypatch.setattr(
            HiddenStatesLlama,
            "forward",
            lambda self, *a, **k: LlamaForCausalLM.forward(
                self, *a, **{x: y for x, y in k.items() if x != "use_cache"}
            ),
        )
    batch = _orpo_batch(seed = 4)
    results = []
    for fused in (False, "auto"):
        model = _model(0, vocab = 64, hidden = 64)
        trainer = _orpo_trainer(dpo_module, model, "orpo", fused)
        HiddenStatesLlama.hidden_calls = 0
        results.append(_run(trainer, model, batch))
        assert (HiddenStatesLlama.hidden_calls >= 1) == (honours_flag and bool(fused))
    _assert_same(*results)


def test_rl_replacement_injects_dispatch_only_when_enabled(monkeypatch):
    source = (
        "    def concatenated_forward(\n"
        "        self, model, batch, is_ref_model: bool = False\n"
        "    ) -> dict:\n"
        '        """Doc."""\n'
        "        num_examples = batch['prompt_input_ids'].shape[0]\n"
        "        return num_examples\n"
    )
    rl_path = ROOT / "unsloth" / "models" / "rl_replacements.py"
    text = rl_path.read_text(encoding = "utf-8")
    start = text.index("def _insert_after_docstring(")
    end = text.index('RL_FUNCTIONS["dpo_trainer"].append(dpo_trainer_fused_preference_forward)')
    namespace = {"os": os, "re": __import__("re"), "textwrap": __import__("textwrap")}
    exec(text[start:end], namespace)
    monkeypatch.setenv("UNSLOTH_FUSED_PREFERENCE_LOSS", "0")
    assert (
        namespace["dpo_trainer_fused_preference_forward"]("concatenated_forward", source) == source
    )
    monkeypatch.setenv("UNSLOTH_FUSED_PREFERENCE_LOSS", "1")
    patched = namespace["dpo_trainer_fused_preference_forward"]("concatenated_forward", source)
    assert patched != source
    compile(__import__("textwrap").dedent(patched), "<patched>", "exec")
    lines = patched.split("\n")
    doc = lines.index('        """Doc."""')
    assert (
        lines[doc + 1]
        .strip()
        .startswith("from unsloth.models.dpo import unsloth_fused_dpo_concatenated_forward")
    )
    assert (
        namespace["dpo_trainer_fused_preference_forward"]("concatenated_inputs", source) == source
    )


@pytest.mark.parametrize(
    "kind",
    ["forward_hook", "pre_hook", "global_forward_hook", "global_pre_hook", "hf_hook", "subclass"],
)
def test_hooked_or_custom_head_falls_back(dpo_module, monkeypatch, request, kind):
    """The kernel reads the head's weight directly, so a head whose forward does more is left to TRL."""
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _orpo_batch(seed = 4)
    model = _model(0)
    head = model.get_output_embeddings()
    if kind == "forward_hook":
        head.register_forward_hook(lambda m, i, o: o * 2)
    elif kind == "pre_hook":
        head.register_forward_pre_hook(lambda m, i: (i[0] * 2,))
    elif kind == "global_forward_hook":
        from torch.nn.modules.module import register_module_forward_hook
        handle = register_module_forward_hook(lambda m, i, o: o * 2 if m is head else None)
        request.addfinalizer(handle.remove)
    elif kind == "global_pre_hook":
        from torch.nn.modules.module import register_module_forward_pre_hook
        handle = register_module_forward_pre_hook(lambda m, i: (i[0] * 2,) if m is head else None)
        request.addfinalizer(handle.remove)
    elif kind == "hf_hook":
        head._hf_hook = object()
    else:

        class Scaled(torch.nn.Linear):
            def forward(self, x):
                return super().forward(x) * 2

        head.__class__ = Scaled
    trainer = _orpo_trainer(dpo_module, model, "orpo", "auto")
    assert dpo_module._output_head(trainer, model) == (None, None)
    if kind == "hf_hook":
        return
    reference = _run(_orpo_trainer(dpo_module, model, "orpo", False), model, batch)
    model.zero_grad(set_to_none = True)
    HiddenStatesLlama.hidden_calls = 0
    loss, metrics, _ = _run(trainer, model, batch)
    assert HiddenStatesLlama.hidden_calls == 0
    torch.testing.assert_close(loss, reference[0])


def _zero_head_input_grad(module, grad_input, grad_output):
    return (torch.zeros_like(grad_input[0]),)


@pytest.mark.parametrize(
    "kind",
    ["full_backward_hook", "backward_pre_hook", "legacy_backward_hook", "global_backward_hook"],
)
def test_backward_hooked_head_falls_back(dpo_module, monkeypatch, kind):
    """The kernel never calls the head module, so its module backward hooks would never fire."""
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _orpo_batch(seed = 4)
    model = _model(0)
    head = model.get_output_embeddings()
    calls = []

    def count(fn):
        def hook(*args):
            calls.append(1)
            return fn(*args)

        return hook

    with contextlib.ExitStack() as stack:
        if kind == "full_backward_hook":
            handle = head.register_full_backward_hook(count(_zero_head_input_grad))
        elif kind == "backward_pre_hook":
            handle = head.register_full_backward_pre_hook(
                count(lambda m, grad_output: (grad_output[0] * 3,))
            )
        elif kind == "legacy_backward_hook":
            handle = head.register_backward_hook(
                count(lambda m, gi, go: tuple(None if g is None else g * 3 for g in gi))
            )
        else:
            from torch.nn.modules.module import register_module_full_backward_hook
            def global_hook(module, grad_input, grad_output):
                if module is head:
                    return _zero_head_input_grad(module, grad_input, grad_output)

            handle = register_module_full_backward_hook(count(global_hook))
        stack.callback(handle.remove)
        trainer = _orpo_trainer(dpo_module, model, "orpo", "auto")
        assert dpo_module._output_head(trainer, model) == (None, None)
        reference = _run(_orpo_trainer(dpo_module, model, "orpo", False), model, batch)
        ref_calls = len(calls)
        assert ref_calls >= 1
        HiddenStatesLlama.hidden_calls = 0
        result = _run(trainer, model, batch)
        assert HiddenStatesLlama.hidden_calls == 0
        assert len(calls) == 2 * ref_calls
    _assert_same(reference, result)


def test_weight_tensor_hooks_still_take_fused_path(dpo_module, monkeypatch):
    """Tensor and AccumulateGrad hooks on the head weight see the kernel's dW, so it stays fused."""
    monkeypatch.setattr(dpo_module, "_logit_transforms", lambda unwrapped: (0.0, 0.0, 0.0))
    batch = _orpo_batch(seed = 4)
    model = _model(0)
    weight = model.get_output_embeddings().weight
    calls = []
    handles = [
        weight.register_hook(lambda g: (calls.append("tensor"), g * 2)[1]),
        weight.register_post_accumulate_grad_hook(lambda p: calls.append("post")),
    ]
    try:
        reference = _run(_orpo_trainer(dpo_module, model, "orpo", False), model, batch)
        assert calls == ["tensor", "post"]
        calls.clear()
        HiddenStatesLlama.hidden_calls = 0
        result = _run(_orpo_trainer(dpo_module, model, "orpo", True), model, batch)
        assert HiddenStatesLlama.hidden_calls >= 1
        assert calls == ["tensor", "post"]
    finally:
        for handle in handles:
            handle.remove()
    _assert_same(reference, result)
