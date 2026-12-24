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
    # A batch that fits reads nothing back from the GPU for this.
    monkeypatch.setattr(
        vp, "build_rows_layout", lambda *a: pytest.fail("built for a batch that fits")
    )
    assert _run(model, ids, mask, True)[2] == together
    monkeypatch.undo()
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
        assert trainer.shapes == [(4, 3)] * (micro_batches - 1) + [(4, WIDTH)] + alone
        assert vp.HELD_GRADS not in trainer.__dict__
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


class _Trainer:
    """Its step: one forward per (tokens, with gradients) in `forwards`, then `body`."""

    def __init__(
        self,
        forwards,
        body = lambda: None,
        model = None,
    ):
        self.model = model or torch.nn.Linear(2, 2)
        self.state = types.SimpleNamespace(global_step = 0)
        self.args = types.SimpleNamespace(optim = "adamw_torch")
        self._metrics = {"train": {"loss": []}}
        self.forwards, self.body, self.fits, self.ran = forwards, body, True, []

    def training_step(self):
        for tokens, grads in self.forwards:
            with torch.set_grad_enabled(grads):
                alone = vp.rows_alone_wanted(tokens, self)
                self.ran.append((tokens, alone))
                if not alone:
                    vp.rows_run_together(self, tokens, lambda n: self.fits)
        self._metrics["train"]["loss"].append(1)
        return self.body()


@pytest.fixture
def retrying(monkeypatch):
    import test_gc_skip_auto as skip

    ns, _ = skip._load()
    monkeypatch.setitem(sys.modules, "unsloth.models.varlen_pack", vp)
    monkeypatch.setenv("UNSLOTH_PREFERENCE_ROWS_ALONE", "auto")
    return ns, ns["_retry_step_on_oom"](_Trainer.training_step)


def _fails(times):
    left = [times]

    def body():
        left[0] -= 1
        if left[0] >= 0:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    return body


def test_only_batches_as_long_as_the_failed_one_run_alone(retrying):
    _, step = retrying
    # KTO: a shorter forward without gradients comes last; the policy's is the one that failed.
    trainer = _Trainer([(56, True), (20, False)], _fails(1))
    step(trainer)
    assert trainer.ran == [(56, False), (20, False), (56, True), (20, False)]
    trainer.ran.clear()
    trainer.forwards = [(55, True), (57, True)]
    step(trainer)
    assert trainer.ran == [(55, False), (57, True)]
    trainer.model.eval()
    assert not vp.rows_alone_wanted(57, trainer)


def test_dropout_is_not_run_again_with_other_masks(retrying):
    _, step = retrying
    # Fails before or after the first mask is drawn.
    for draws in (False, True):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5))
        fail = _fails(1)
        trainer = _Trainer([(56, True)], lambda: (draws and model(torch.ones(1, 2)), fail()), model)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            step(trainer)
        assert vp.ALONE_FROM not in trainer.__dict__


def test_two_retries_leave_metrics_and_random_state_of_one_step(retrying, monkeypatch):
    ns, step = retrying
    give_back = iter(["kept", None])
    monkeypatch.setitem(ns, "_give_back_after_oom", lambda *a: next(give_back))
    zoo_gc = types.SimpleNamespace(CURRENT_GC_INDEX = 5, BACKWARD_PASS = False, FIRST_PASS = False)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", zoo_gc)
    trainer = _Trainer([(56, True)], _fails(2))
    before = torch.get_rng_state()
    step(trainer)
    assert [alone for _, alone in trainer.ran] == [False, False, True]
    assert trainer._metrics["train"]["loss"] == [1]
    assert torch.equal(torch.get_rng_state(), before)
    assert zoo_gc.CURRENT_GC_INDEX == 0 and zoo_gc.BACKWARD_PASS


def test_held_gradients_are_copied_only_for_a_batch_at_risk(retrying, monkeypatch):
    _, step = retrying
    copied = []
    monkeypatch.setattr(vp, "_copy_held_grads", lambda trainer: copied.append(trainer.ran[-1][0]))
    trainer = _Trainer([(56, True)])
    step(trainer)
    for tokens, fits in [(56, False), (90, True), (90, False), (91, False)]:
        trainer.forwards, trainer.fits = [(tokens, True)], fits
        step(trainer)
    assert copied == [91]


def test_the_length_dependent_rope_keeps_the_padded_batch():
    model = _llama()
    model.config.rope_scaling = {"rope_type": "dynamic", "factor": 2.0}
    ids, mask = packed._batch(LENGTHS, WIDTH)
    assert _run(model, ids, mask, True)[2] == [(4, WIDTH)]
