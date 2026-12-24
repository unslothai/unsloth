# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Preference trainers run each row of a batch alone and unpadded: same hidden states and gradients as the padded
batch, one row's activations at a time. Llama packs its rows without this; Qwen3.5 stayed padded."""

import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_varlen_pack as packed  # noqa: E402

vp, dps = packed.vp, packed.dps
LENGTHS, WIDTH = [11, 5, 9, 14], 14


def _llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 48,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 64,
            attn_implementation = "sdpa",  # eager in float64: NaN where a left padded row sees nothing
        )
    )


def _multimodal():
    """A wrapper whose decoder sits one level deeper, as in Qwen3.5 and Gemma 4; it wants token types."""
    llama = _llama()

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = llama.model

        def forward(
            self,
            input_ids,
            attention_mask = None,
            token_type_ids = None,
            **kwargs,
        ):
            assert token_type_ids is None or token_type_ids.shape == input_ids.shape
            return self.language_model(input_ids = input_ids, attention_mask = attention_mask, **kwargs)

    class Causal(torch.nn.Module):
        base_model_prefix = "model"

        def __init__(self):
            super().__init__()
            self.model, self.lm_head, self.config = Wrapper(), llama.lm_head, llama.config

        def get_input_embeddings(self):
            return llama.get_input_embeddings()

    return Causal()


@pytest.fixture(autouse = True)
def _on_a_card(monkeypatch):
    monkeypatch.setattr(dps, "_decoder_device", lambda model: types.SimpleNamespace(type = "cuda"))
    monkeypatch.setenv("UNSLOTH_DPO_PREFIX_SHARE", "0")
    monkeypatch.setenv("UNSLOTH_VARLEN_PACKING", "0")
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "1")
    torch.manual_seed(0)


def _run(model, ids, mask, alone, **kwargs):
    seen = []
    decoder = model.model if hasattr(model.model, "layers") else model.model.language_model
    hook = decoder.layers[0].register_forward_pre_hook(
        lambda m, args, kw: seen.append(tuple(args[0].shape[:2])), with_kwargs = True
    )
    model.zero_grad()
    trainer = types.SimpleNamespace(model = model)
    try:
        if alone:
            with dps.preference_prefix_share(trainer, model):
                hidden = model.model(input_ids = ids, attention_mask = mask, **kwargs)[0]
        else:
            hidden = model.model(input_ids = ids, attention_mask = mask, **kwargs)[0]
    finally:
        hook.remove()
    logps = model.lm_head(hidden)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    logps = (logps * mask[:, 1:] * mask[:, :-1]).sum(
        -1
    )  # a row's first token has nothing before it
    chosen, rejected = logps.chunk(2)
    loss = -torch.nn.functional.logsigmoid(chosen - rejected).mean()
    loss.backward()
    return logps.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}, seen


@pytest.mark.parametrize("build", [_llama, _multimodal])
@pytest.mark.parametrize("left", [False, True])
def test_rows_alone_equal_the_padded_batch(build, left):
    model = build().double()
    ids, mask = packed._batch(LENGTHS, WIDTH, left)
    # Left padded rows need their own positions; alone they start at 0.
    want_kwargs = {"position_ids": (mask.cumsum(-1) - 1).clamp(min = 0)} if left else {}
    extra = {"token_type_ids": torch.zeros_like(ids)} if build is _multimodal else {}
    want, want_grads, padded = _run(model, ids, mask, False, **want_kwargs, **extra)
    count = vp.ALONE_COUNT
    got, got_grads, alone = _run(model, ids, mask, True, **extra)
    assert vp.ALONE_COUNT == count + 1
    assert padded == [(4, WIDTH)] and alone == [(1, n) for n in LENGTHS]
    torch.testing.assert_close(got, want, rtol = 1e-9, atol = 1e-9)
    for name, grad in want_grads.items():
        torch.testing.assert_close(got_grads[name], grad, rtol = 1e-8, atol = 1e-9)


def test_auto_keeps_a_batch_that_fits_together(monkeypatch):
    model = _llama()
    ids, mask = packed._batch(LENGTHS, WIDTH)
    together = [(4, WIDTH)]
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "0")
    assert _run(model, ids, mask, True)[2] == together
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "auto")
    assert _run(model, ids, mask, True)[2] == together
    layout = vp.build_rows_layout(ids, mask)
    assert not vp.rows_alone_wanted(layout, False) and not vp.rows_alone_wanted(layout, True)
    mask[0, 3] = 0  # a gap inside a row
    assert vp.build_rows_layout(ids, mask) is None


@pytest.mark.parametrize("micro_batches", [1, 3])
def test_a_step_that_runs_out_of_memory_is_run_again_one_row_at_a_time(
    monkeypatch, capsys, micro_batches
):
    import test_gc_skip_auto as skip

    ns, _ = skip._load()
    monkeypatch.setitem(sys.modules, "unsloth.models.varlen_pack", vp)
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "auto")
    model = _llama().double()
    ids, mask = packed._batch(LENGTHS, WIDTH)
    small = packed._batch([3, 2, 3, 3], 3)
    room = [4 * WIDTH - 1]

    def out_of_memory(module, grad_in, grad_out):
        if grad_out[0].shape[:2].numel() > room[0]:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    class DPOTrainer:
        def __init__(self):
            self.model = model
            self.state = types.SimpleNamespace(global_step = 0)
            self.args = types.SimpleNamespace(optim = "adamw_torch")
            self.shapes = []

        def training_step(self, ids, mask):
            hook = model.model.layers[0].register_forward_pre_hook(
                lambda m, args, kw: self.shapes.append(tuple(args[0].shape[:2])), with_kwargs = True
            )
            try:
                with dps.preference_prefix_share(self, model):
                    hidden = model.model(input_ids = ids, attention_mask = mask)[0]
                logits = model.lm_head(hidden).log_softmax(-1)
                (logits[:, :, 7] * mask).sum().backward()
            finally:
                hook.remove()

    monkeypatch.setattr(vp, "together_fits", lambda lm, tokens, device: tokens <= room[0])
    step = ns["_retry_step_on_oom"](DPOTrainer.training_step)
    batches = [small] * (micro_batches - 1) + [(ids, mask)]

    def grads(run, trainer):
        model.zero_grad(set_to_none = True)
        for batch in batches:
            run(trainer, *batch)
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    want = grads(DPOTrainer.training_step, DPOTrainer())
    # The first layer fails: gradients of the later layer and the head were already added.
    handle = model.model.layers[0].register_full_backward_hook(out_of_memory)
    trainer = DPOTrainer()
    try:
        got = grads(step, trainer)
        alone = [(1, n) for n in LENGTHS]
        first = micro_batches == 1  # only then has nothing been added to earlier gradients
        assert trainer.shapes == [(4, 3)] * (micro_batches - 1) + [(4, WIDTH)] * first + alone
        assert capsys.readouterr().out.count("one answer at a time") == 1
        trainer.shapes.clear()
        trainer.state.global_step = 1
        grads(step, trainer)
        # The long batch is alone at once, the small ones still run together.
        assert trainer.shapes == [(4, 3)] * (micro_batches - 1) + alone
        assert not capsys.readouterr().out
        monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "0")
        with pytest.raises(torch.cuda.OutOfMemoryError):
            grads(step, DPOTrainer())
    finally:
        handle.remove()
    for name, grad in want.items():
        torch.testing.assert_close(got[name], grad, rtol = 1e-9, atol = 1e-10)


def test_a_batch_fits_only_once_its_step_is_done(monkeypatch):
    """TRL 0.22 runs the reference pass between the policy's forward and its backward."""
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "auto")
    trainer = types.SimpleNamespace()

    def alone(tokens, first):
        trainer._unsloth_step_adds_to_grads = not first
        vp.step_starts(trainer)
        layout = types.SimpleNamespace(real = tokens, padded = tokens)
        policy = vp.rows_alone_wanted(layout, True, trainer)
        with torch.no_grad():
            vp.rows_alone_wanted(layout, True, trainer)
        return policy

    assert not alone(56, first = True)
    last, _ = trainer.__dict__.pop(vp.TOGETHER)  # its backward ran out of memory
    trainer.__dict__[vp.ALONE_FROM] = last * 9 // 10
    assert alone(56, first = True)
    assert alone(44, first = False)  # a failure here could not be repeated
    assert not alone(44, first = True) and not alone(44, first = False)


def test_the_length_dependent_rope_keeps_the_padded_batch():
    model = _llama()
    model.config.rope_scaling = {"rope_type": "dynamic", "factor": 2.0}
    ids, mask = packed._batch(LENGTHS, WIDTH)
    assert _run(model, ids, mask, True)[2] == [(4, WIDTH)]
