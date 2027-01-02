# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import copy
import importlib
import types

import pytest
import torch
import transformers
import unsloth  # noqa: F401
from peft import PeftModelForCausalLM

from unsloth.models import gemma as gemma_module
from unsloth.models import llama as llama_module
from unsloth.models import mistral as mistral_module
from unsloth.models._utils import patch_gradient_accumulation_fix
from unsloth.utils.packing import allow_overlength, cut_batch_to_rows

LIMIT, VOCAB = 8, 64
LONG, SHORT = LIMIT + 5, LIMIT - 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FAMILIES = {
    "llama": ("Llama", {}),
    "qwen3": ("Qwen3", {}),
    "gemma": ("Gemma", {}),
    "gemma2": ("Gemma2", dict(sliding_window = 4)),
    "mistral": ("Mistral", dict(sliding_window = None)),
    "mistral_window": ("Mistral", dict(sliding_window = 4)),
}


@pytest.fixture(params = FAMILIES)
def model(request, monkeypatch):
    name, extra = FAMILIES[request.param]
    key = name.lower()
    hf = importlib.import_module(f"transformers.models.{key}.modeling_{key}")
    module = importlib.import_module(f"unsloth.models.{key}")
    llama_module._restore_uncompiled_transformers_classes(getattr(module, f"Fast{name}Model"))
    # Registers the undo of pre_patch.
    for part in ("Attention", "DecoderLayer", "Model", "ForCausalLM"):
        cls = getattr(hf, name + part)
        monkeypatch.setattr(cls, "forward", cls.forward)
    monkeypatch.setattr(hf, f"{name}RotaryEmbedding", getattr(hf, f"{name}RotaryEmbedding"))
    monkeypatch.setattr(PeftModelForCausalLM, "forward", PeftModelForCausalLM.forward)
    if DEVICE == "cpu":
        for patched in (llama_module, gemma_module):
            monkeypatch.setattr(patched, "get_current_device", lambda: "cpu")
    getattr(module, f"Fast{name}Model").pre_patch()

    torch.manual_seed(0)
    config = getattr(transformers, f"{name}Config")(
        vocab_size = VOCAB,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = 32,
        **extra,
    )
    model = getattr(hf, f"{name}ForCausalLM")(config).float().to(DEVICE)
    for part in model.modules():
        part.max_seq_length = LIMIT
        if hasattr(part, "eps"):
            part.variance_epsilon = part.eps
    for layer in model.model.layers:
        layer.self_attn.rotary_emb = model.model.rotary_emb
    return model


def _batch(lengths, cut = None):
    generator = torch.Generator().manual_seed(1)
    rows = [torch.randint(1, VOCAB, (n,), generator = generator)[:cut] for n in lengths]
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first = True)
    mask = torch.nn.utils.rnn.pad_sequence([torch.ones_like(x) for x in rows], batch_first = True)
    labels = ids.masked_fill(mask == 0, -100)
    batch = dict(input_ids = ids, attention_mask = mask, labels = labels)
    return {k: v.to(DEVICE) for k, v in batch.items()}


def _score(model, batch):
    model.zero_grad()
    loss = model(**batch).loss
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]


def _assert_same(
    model,
    batch,
    reference,
    reference_model = None,
):
    loss, grads = _score(model, batch)
    expected, expected_grads = _score(reference_model or model, reference)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(grads, expected_grads, atol = 1e-6, rtol = 1e-4)


ROWS = {
    "long_short": (LONG, SHORT),
    "short_long": (SHORT, LONG),
    "long_alone": (LONG,),
    "all_long": (LONG, LONG + 1),
}


@pytest.mark.parametrize("fused", [True, False], ids = ["fused", "logits"])
@pytest.mark.parametrize("rows", ROWS)
def test_long_rows_train_as_rows_cut_by_hand(model, rows, fused, monkeypatch):
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "0" if fused else "1")
    _assert_same(model.train(), _batch(ROWS[rows]), _batch(ROWS[rows], cut = LIMIT))


@pytest.mark.parametrize("fused", [True, False], ids = ["fused", "logits"])
def test_token_count_follows_the_cut(model, fused, monkeypatch):
    monkeypatch.setenv("UNSLOTH_RETURN_LOGITS", "0" if fused else "1")
    batches = _batch((SHORT, LONG)), _batch((SHORT, LONG), cut = LIMIT)
    for batch in batches:
        batch["num_items_in_batch"] = (batch["labels"] != -100).sum()
    _assert_same(model.train(), *batches)
    only_cut_tokens = _batch((LONG,))
    only_cut_tokens["labels"][:, :LIMIT] = -100
    assert model(**only_cut_tokens, num_items_in_batch = LONG - LIMIT).loss == 0


@pytest.mark.parametrize("given", ["position_ids", "inputs_embeds", "shift_labels"])
def test_other_inputs_follow_the_cut(model, given):
    if given == "inputs_embeds" and model.config.model_type == "mistral":
        pytest.skip("The Mistral forward reads input_ids")
    batches = _batch((SHORT, LONG)), _batch((SHORT, LONG), cut = LIMIT)
    for batch in batches:
        ids = batch["input_ids"]
        if given == "position_ids":
            batch[given] = torch.arange(ids.shape[1], device = DEVICE).expand_as(ids)
        elif given == "shift_labels":
            batch[given] = torch.nn.functional.pad(batch.pop("labels")[:, 1:], (0, 1), value = -100)
            batch["num_items_in_batch"] = (batch[given] != -100).sum()
        else:
            batch[given] = model.model.embed_tokens(batch.pop("input_ids")).detach()
    _assert_same(model.train(), *batches)


@pytest.mark.parametrize("has_xformers", [True, False], ids = ["xformers", "sdpa"])
def test_padded_evaluation_batch(model, has_xformers, monkeypatch):
    if has_xformers and not mistral_module.HAS_XFORMERS:
        pytest.skip("needs xformers")
    monkeypatch.setattr(mistral_module, "HAS_XFORMERS", has_xformers)
    model.eval()
    with torch.no_grad():
        loss = model(**_batch((SHORT, LONG)), use_cache = False).loss
        expected = model(**_batch((SHORT, LONG), cut = LIMIT), use_cache = False).loss
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("case", ["fits", "packed", "allow_overlength"])
def test_rows_that_are_not_cut(model, case):
    roomy = copy.deepcopy(model)
    for part in roomy.modules():
        part.max_seq_length = 2 * LONG
    batch = _batch((LIMIT, SHORT) if case == "fits" else (LONG, SHORT))
    if case == "packed":
        batch = _batch((3 * SHORT,))
        batch["attention_mask"] = None
        batch["position_ids"] = torch.arange(SHORT, device = DEVICE).repeat(3)[None]
        batch["packed_seq_lengths"] = torch.tensor([SHORT] * 3, dtype = torch.int32)
    scope = allow_overlength(model) if case == "allow_overlength" else contextlib.nullcontext()
    with scope:
        _assert_same(model.train(), batch, batch, roomy.train())


def _trainer(model, tmp_path, cut, smoothing, **extra):
    class Trainer(transformers.Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    patch_gradient_accumulation_fix(Trainer)
    args = transformers.TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 3,
        max_steps = 1,
        logging_steps = 1,
        learning_rate = 1.0,
        lr_scheduler_type = "constant",
        optim = "sgd",
        max_grad_norm = 0.0,
        label_smoothing_factor = smoothing,
        use_cpu = DEVICE == "cpu",
        report_to = [],
        save_strategy = "no",
    )
    model = copy.deepcopy(model)
    lengths = (20 * LONG, SHORT, SHORT, SHORT, SHORT, LIMIT)
    rows = [{"input_ids": _batch((n,), cut = cut)["input_ids"][0].cpu()} for n in lengths]

    def collate(rows):
        ids = [row["input_ids"] for row in rows]
        pad = torch.nn.utils.rnn.pad_sequence
        return dict(
            input_ids = pad(ids, batch_first = True),
            attention_mask = pad([torch.ones_like(x) for x in ids], batch_first = True),
            labels = pad(ids, batch_first = True, padding_value = -100),
        )

    return Trainer(
        model = model,
        args = args,
        train_dataset = rows,
        eval_dataset = rows,
        data_collator = collate,
        **extra,
    )


def _accumulated_step(*args):
    trainer = _trainer(*args)
    trainer.train()
    return trainer.state.log_history[0]["loss"], list(trainer.model.parameters())


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_accumulated_step_counts_only_kept_labels(model, tmp_path, smoothing):
    loss, weights = _accumulated_step(model, tmp_path, None, smoothing)
    expected, expected_weights = _accumulated_step(model, tmp_path, LIMIT, smoothing)
    assert loss == pytest.approx(expected, abs = 2e-4)
    torch.testing.assert_close(weights, expected_weights, atol = 1e-5, rtol = 1e-4)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_evaluation_scores_only_kept_labels(model, tmp_path, smoothing):
    def metrics(output):
        kept = output.label_ids != -100
        assert output.predictions.shape[:2] == output.label_ids.shape
        return {"kept": int(kept.sum())}

    got, expected = (
        _trainer(model, tmp_path, cut, smoothing, compute_metrics = metrics).evaluate()
        for cut in (None, LIMIT)
    )
    assert got["eval_loss"] == pytest.approx(expected["eval_loss"], abs = 1e-5)
    assert got["eval_kept"] == expected["eval_kept"]


@pytest.mark.parametrize("rows", [None, 1, 2])
def test_early_cut_follows_shared_positions(model, rows):
    batch = _batch((SHORT, LONG))
    positions = torch.arange(LONG, device = DEVICE)
    batch["position_ids"] = positions if rows is None else positions.expand(rows, -1)
    out = cut_batch_to_rows(dict(batch), types.SimpleNamespace(model = model))
    assert out["position_ids"].shape[-1] == LIMIT
    _assert_same(model.train(), out, _batch((SHORT, LONG), cut = LIMIT))


def test_early_cut_drops_the_target_past_the_limit(model):
    trainer = types.SimpleNamespace(model = model)
    batch = _batch((SHORT, LONG))
    batch["shift_labels"] = torch.nn.functional.pad(batch["labels"][:, 1:], (0, 1), value = -100)
    given = batch["shift_labels"].clone()
    out = cut_batch_to_rows(dict(batch), trainer)["shift_labels"]
    assert torch.equal(out[:, :-1], given[:, : LIMIT - 1])
    assert (out[:, -1] == -100).all()
    assert torch.equal(batch["shift_labels"], given)


@pytest.mark.parametrize(
    "case",
    [
        "padded",
        "fits",
        "no_mask",
        "packed",
        "scoring",
        "overlength",
        "rounded",
        "stock",
    ],
)
def test_only_rows_the_forward_cuts_are_cut_early(model, case, monkeypatch):
    class Trainer:
        def compute_loss(self):
            pass

    trainer = Trainer()
    trainer.model = model
    batch = _batch((SHORT, LIMIT if case == "fits" else LONG))
    width = batch["input_ids"].shape[1]
    if case == "no_mask":
        del batch["attention_mask"]
    elif case == "packed":
        batch["packed_seq_lengths"] = torch.tensor([SHORT, LONG])
    elif case == "scoring":
        Trainer.compute_loss._unsloth_rl_scoring_overlength = True
    elif case == "rounded":
        model.model._unsloth_rows_rounded_to = LONG
    elif case == "stock":
        monkeypatch.setattr(type(model.model), "forward", lambda self: None)
    scope = allow_overlength(model) if case == "overlength" else contextlib.nullcontext()
    with scope:
        out = cut_batch_to_rows(dict(batch), trainer)
    expected = LIMIT if case == "padded" else width
    assert {out[k].shape[1] for k in ("input_ids", "labels")} == {expected}
