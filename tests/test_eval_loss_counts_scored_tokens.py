# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""eval_loss is the mean over the tokens the loss scores: padded evaluation batches were divided by one token too many
per row, so eval_loss came out below the train loss of the same rows."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

RL_SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl.py"
ROWS = [list(range(5, 5 + n)) for n in (4, 9, 6, 12, 3)]


def _prediction_step():
    tree = ast.parse(RL_SOURCE.read_text(encoding = "utf-8"))
    patch_rl = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "PatchRL")
    step = next(
        n
        for n in ast.walk(patch_rl)
        if isinstance(n, ast.FunctionDef) and n.name == "unsloth_prediction_step"
    )
    from transformers.trainer_pt_utils import nested_detach

    namespace = {"os": os, "torch": torch, "nested_detach": nested_detach}
    exec(compile(ast.Module(body = [step], type_ignores = []), str(RL_SOURCE), "exec"), namespace)
    return namespace["unsloth_prediction_step"]


def _collate(rows):
    width = max(len(r["input_ids"]) for r in rows)
    pad = lambda x, value: x + [value] * (width - len(x))
    return {
        "input_ids": torch.tensor([pad(r["input_ids"], 0) for r in rows]),
        "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in rows]),
        "labels": torch.tensor([pad(r["labels"], -100) for r in rows]),
    }


def _causal_model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    return transformers.LlamaForCausalLM(config)


def _trainer(model, tmp_path, **kwargs):
    step = _prediction_step()

    class EvalTrainer(transformers.Trainer):
        prediction_step = step

    args = transformers.TrainingArguments(
        output_dir = str(tmp_path),
        per_device_eval_batch_size = 2,
        report_to = "none",
        use_cpu = True,
        remove_unused_columns = False,
    )
    return EvalTrainer(model = model, args = args, data_collator = _collate, **kwargs)


def _exact(model, rows):
    # What Trainer.evaluate reports: every batch's token mean, weighted by its rows.
    total = 0.0
    for start in range(0, len(rows), 2):
        summed, count = 0.0, 0
        for row in rows[start : start + 2]:
            logits = model(input_ids = torch.tensor([row["input_ids"]])).logits[0, :-1]
            labels = torch.tensor(row["labels"])[1:]
            summed += float(torch.nn.functional.cross_entropy(logits, labels, reduction = "sum"))
            count += int((labels != -100).sum())
        total += summed / count * len(rows[start : start + 2])
    return total / len(rows)


@pytest.fixture(params = ["stock loss", "unsloth loss"])
def loss(request, monkeypatch):
    if request.param == "stock loss":
        return request.param
    from transformers.loss import loss_utils
    from transformers.modeling_utils import PreTrainedModel

    kernel = pytest.importorskip("unsloth.kernels.cross_entropy_loss")
    monkeypatch.setattr(PreTrainedModel, "loss_function", PreTrainedModel.loss_function)
    for key, value in list(loss_utils.LOSS_MAPPING.items()):
        monkeypatch.setitem(loss_utils.LOSS_MAPPING, key, value)
    monkeypatch.setenv("UNSLOTH_PATCHED", "1")
    kernel.patch_loss_functions(torch_compile = False)
    return request.param


@pytest.mark.parametrize("metrics", [False, True], ids = ["loss only", "compute_metrics"])
@pytest.mark.parametrize("masked", [False, True], ids = ["all tokens", "responses only"])
def test_eval_loss_is_the_mean_over_scored_tokens(loss, masked, metrics, tmp_path):
    rows = [{"input_ids": r, "labels": [-100, -100] + r[2:] if masked else list(r)} for r in ROWS]
    model = _causal_model().eval()
    with torch.no_grad():
        expected = _exact(model, rows)
    if loss == "unsloth loss":
        from unsloth.kernels import post_patch_loss_function
        post_patch_loss_function(model)
    kwargs = {"compute_metrics": lambda p: {"rows": len(p.label_ids)}} if metrics else {}
    result = _trainer(model, tmp_path, **kwargs).evaluate(rows)
    assert result["eval_loss"] == pytest.approx(expected, rel = 1e-5)
    if metrics:
        assert result["eval_rows"] == len(rows)


def test_labels_on_padding_are_counted_as_the_loss_scores_them(tmp_path):
    # A collator that copies the padding into the labels: the loss scores those tokens, whatever attention_mask says.
    model = _causal_model().eval()
    trainer = _trainer(model, tmp_path)
    ids = torch.tensor([[5, 6, 7, 8], [9, 10, 0, 0]])
    batch = {"input_ids": ids, "labels": ids, "attention_mask": (ids != 0).long()}
    loss, _, _ = trainer.prediction_step(model, dict(batch), True, None)
    with torch.no_grad():
        logits = model(input_ids = ids, attention_mask = batch["attention_mask"]).logits
    expected = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    assert float(loss) == pytest.approx(float(expected), rel = 1e-5)
    assert torch.equal(batch["labels"], ids) and int(ids[0, 0]) == 5, "the batch was changed"


def test_a_batch_that_scores_nothing_does_not_make_eval_loss_nan(tmp_path):
    from unsloth.models._utils import eval_count_batch

    trainer = _trainer(_causal_model(), tmp_path)
    labels = torch.tensor([[5], [6]])
    assert int(eval_count_batch(trainer, {"labels": labels})["labels"].ne(-100).sum()) == 2
    masked = torch.tensor([[5, -100], [6, 7]])
    assert eval_count_batch(trainer, {"labels": masked})["labels"].tolist() == [
        [-100, -100],
        [-100, 7],
    ]


def test_given_shift_labels_are_counted_as_they_are(tmp_path):
    from unsloth.models._utils import eval_count_batch

    trainer = _trainer(_causal_model(), tmp_path)
    batch = {"labels": torch.arange(1, 6)[None], "shift_labels": torch.tensor([[2, 3, -100, 5]])}
    assert int(trainer._get_num_items_in_batch([eval_count_batch(trainer, batch)], "cpu")) == 3


def test_losses_that_do_not_shift_keep_their_count(tmp_path):
    from unsloth.models._utils import eval_count_batch

    small = dict(vocab_size = 64, num_hidden_layers = 1, hidden_size = 16, intermediate_size = 32)
    tagger = transformers.BertForTokenClassification(
        transformers.BertConfig(num_attention_heads = 2, **small)
    )
    seq2seq = transformers.T5ForConditionalGeneration(
        transformers.T5Config(vocab_size = 64, d_model = 16, d_ff = 32, d_kv = 8, num_layers = 1, num_heads = 2)
    )
    batch = {"labels": torch.tensor([[1, 0, 1], [0, 1, -100]])}
    for model in (tagger, seq2seq):
        assert eval_count_batch(SimpleNamespace(model = model), batch) is batch


def test_pipeline_parallel_evaluation_counts_the_same_tokens(loss, tmp_path):
    from unsloth.models import pp_env

    trainer = _trainer(_causal_model(), tmp_path)
    labels = torch.tensor([[1, 2, -100], [3, 4, 5]])
    assert pp_env._eval_items(trainer, {"labels": labels}, labels) == 3
