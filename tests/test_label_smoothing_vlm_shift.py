# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import functools
import importlib.util
import pathlib
import tempfile

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Trainer, TrainingArguments
from transformers.trainer_pt_utils import LabelSmoother

# Loaded by path: importing the unsloth package needs a GPU on CI runners.
_spec = importlib.util.spec_from_file_location(
    "_unsloth_fused_label_smoothing_vlm",
    pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "fused_label_smoothing.py",
)
fls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fls)

EPS, V = 0.1, 96


def _qwen25vl():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        text_config = dict(
            vocab_size = V,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            rope_scaling = {"type": "mrope", "mrope_section": [2, 1, 1]},
        ),
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 64, num_heads = 2, out_hidden_size = 32
        ),
    )
    torch.manual_seed(0)
    return Qwen2_5_VLForConditionalGeneration(config).float().eval()


def _t5():
    from transformers import T5Config, T5ForConditionalGeneration
    return T5ForConditionalGeneration(
        T5Config(vocab_size = V, d_model = 16, d_ff = 32, num_layers = 1, num_heads = 2, d_kv = 8)
    ).eval()


def _trainer(model):
    args = TrainingArguments(
        output_dir = tempfile.mkdtemp(), label_smoothing_factor = EPS, use_cpu = True, report_to = []
    )
    return Trainer(model = model, args = args)


def _loss(trainer, model, inputs):
    return fls.fused_label_smoothing_compute_loss(
        trainer,
        model,
        inputs,
        False,
        None,
        lambda: Trainer.compute_loss(trainer, model, dict(inputs)),
    ).item()


def _inputs():
    ids = torch.randint(5, V, (2, 10), generator = torch.Generator().manual_seed(1))
    labels = ids.clone()
    labels[:, :3] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _oracle(model, inputs, shift):
    with torch.no_grad():
        logits = model(
            input_ids = inputs["input_ids"], attention_mask = inputs["attention_mask"]
        ).logits.double()
    return LabelSmoother(epsilon = EPS)(
        {"logits": logits}, inputs["labels"], shift_labels = shift
    ).item()


def test_vlm_label_smoothing_scores_next_tokens(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    model = _qwen25vl()
    trainer = _trainer(model)
    inputs = _inputs()
    assert fls._shift_missed(trainer, model)
    got = _loss(trainer, model, inputs)
    assert got == pytest.approx(_oracle(model, inputs, True), abs = 1e-5)
    assert got != pytest.approx(_oracle(model, inputs, False), abs = 1e-4)
    assert type(trainer.label_smoother) is LabelSmoother


def test_custom_smoother_callable_is_passed_through(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    model = _qwen25vl()
    trainer = _trainer(model)
    seen = []

    def custom(model_output, labels, **kwargs):
        seen.append(kwargs)
        return model_output["logits"].float().mean()

    trainer.label_smoother = custom
    _loss(trainer, model, _inputs())
    assert len(seen) == 1 and set(seen[0]) <= {"num_items_in_batch"}, seen
    assert trainer.label_smoother is custom


def test_kill_switch_keeps_the_stock_targets(monkeypatch):
    monkeypatch.setenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", "0")
    model = _qwen25vl()
    trainer = _trainer(model)
    inputs = _inputs()
    assert _loss(trainer, model, inputs) == pytest.approx(_oracle(model, inputs, False), abs = 1e-5)


def test_peft_root_is_named_by_its_base(monkeypatch):
    peft = pytest.importorskip("peft")
    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    model = peft.get_peft_model(_qwen25vl(), peft.LoraConfig(r = 2, target_modules = ["q_proj"]))
    assert fls._shift_missed(_trainer(model), model)


def test_causal_lm_and_encoder_decoder_are_left_alone(monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    llama = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = V,
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 1,
        )
    )
    assert not fls._shift_missed(_trainer(llama), llama)
    t5 = _t5()
    assert not fls._shift_missed(_trainer(t5), t5)


def test_agrees_with_the_native_fsdp2_rename(monkeypatch):
    import functools

    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    renamed = type("FSDPLlamaForCausalLM", (LlamaForCausalLM,), {})
    model = renamed(
        LlamaConfig(
            vocab_size = V,
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 1,
        )
    )
    trainer = _trainer(model)
    assert fls._shift_missed(trainer, model)
    model._get_name = functools.partial(getattr, LlamaForCausalLM, "__name__")
    assert not fls._shift_missed(trainer, model)


def _plain_loss(trainer, model, inputs):
    return fls.shift_missed_label_smoothing(
        trainer, model, lambda: Trainer.compute_loss(trainer, model, dict(inputs))
    ).item()


@pytest.mark.parametrize("seq2seq", [False, True])
def test_plain_trainer_vlm_scores_next_tokens(monkeypatch, seq2seq):
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    model = _qwen25vl()
    if seq2seq:
        args = Seq2SeqTrainingArguments(
            output_dir = tempfile.mkdtemp(), label_smoothing_factor = EPS, use_cpu = True, report_to = []
        )
        trainer = Seq2SeqTrainer(model = model, args = args)
    else:
        trainer = _trainer(model)
    inputs = _inputs()
    got = _plain_loss(trainer, model, inputs)
    assert got == pytest.approx(_oracle(model, inputs, True), abs = 1e-5)
    assert got != pytest.approx(_oracle(model, inputs, False), abs = 1e-4)
    assert type(trainer.label_smoother) is LabelSmoother


def test_plain_trainer_fsdp_renamed_vlm_scores_next_tokens(monkeypatch):
    # _native_causal_label_smoothing only renames causal LMs back from FSDP<Original>.
    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    model = _qwen25vl()
    model.__class__ = type("FSDPQwen2_5_VLForConditionalGeneration", (type(model),), {})
    trainer = _trainer(model)
    inputs = _inputs()
    assert _plain_loss(trainer, model, inputs) == pytest.approx(
        _oracle(model, inputs, True), abs = 1e-5
    )


def test_plain_trainer_leaves_encoder_decoder_and_kill_switch(monkeypatch):
    t5 = _t5()
    trainer = _trainer(t5)
    ids = torch.randint(5, V, (2, 6), generator = torch.Generator().manual_seed(2))
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "decoder_input_ids": ids,
        "labels": ids.clone(),
    }
    stock = Trainer.compute_loss(trainer, t5, dict(inputs)).item()
    assert _plain_loss(trainer, t5, inputs) == stock
    monkeypatch.setenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", "0")
    model = _qwen25vl()
    trainer = _trainer(model)
    inputs = _inputs()
    assert _plain_loss(trainer, model, inputs) == pytest.approx(
        _oracle(model, inputs, False), abs = 1e-5
    )


def test_unsloth_trainer_compute_loss_shifts_vlm_targets(monkeypatch):
    try:
        from unsloth.models import _utils
    except Exception as e:
        pytest.skip(f"unsloth.models._utils does not import here: {e!r}"[:200])
    monkeypatch.delenv("UNSLOTH_LABEL_SMOOTHING_CAUSAL_SHIFT", raising = False)
    model = _qwen25vl()
    trainer = _trainer(model)
    stock = getattr(Trainer, "_old_compute_loss", Trainer.compute_loss)
    trainer._old_compute_loss = functools.partial(stock, trainer)
    inputs = _inputs()
    got = _utils._unsloth_pre_compute_loss(trainer, model, dict(inputs)).item()
    assert got == pytest.approx(_oracle(model, inputs, True), abs = 1e-5)
    assert type(trainer.label_smoother) is LabelSmoother


@pytest.mark.parametrize("positional", [False, True])
def test_unsloth_trainer_compute_loss_averages_over_the_step(positional):
    # A Trainer subclass may hand num_items_in_batch to super().compute_loss by position.
    try:
        from unsloth.models import _utils
    except Exception as e:
        pytest.skip(f"unsloth.models._utils does not import here: {e!r}"[:200])
    model = _qwen25vl()
    trainer = _trainer(model)
    trainer.model_accepts_loss_kwargs = True
    trainer.args.average_tokens_across_devices = False
    stock = getattr(Trainer, "_old_compute_loss", Trainer.compute_loss)
    trainer._old_compute_loss = functools.partial(stock, trainer)
    inputs = _inputs()
    count = torch.tensor(2 * int((inputs["labels"][:, 1:] != -100).sum()))
    if positional:
        loss = _utils._unsloth_pre_compute_loss(trainer, model, dict(inputs), False, count)
    else:
        loss = _utils._unsloth_pre_compute_loss(
            trainer, model, dict(inputs), num_items_in_batch = count
        )
    assert loss.item() == pytest.approx(_oracle(model, inputs, True) / 2, abs = 1e-5)
