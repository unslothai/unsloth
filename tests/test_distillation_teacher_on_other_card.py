# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""One process, two visible cards: a teacher given by name ends on the second card, the student is on the first."""

from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
import textwrap
import types

import pytest
import torch


def _device(name):
    return types.SimpleNamespace(
        device = name,
        detach = lambda: _device(name),
        to = _device,
        nbytes = 0,
        is_meta = name == "meta",
    )


def _head(name, bias = False):
    head = torch.nn.Module()
    head.weight, head.bias = _device(name), _device(name) if bias else None
    return head


def test_the_teacher_head_is_copied_once_and_only_from_another_device(capsys):
    from unsloth.models.rl_replacements import _unsloth_teacher_head_beside_student as beside

    trainer, student = types.SimpleNamespace(), _head("cuda:0")
    for unchanged in (_head("cuda:0"), _head("meta")):
        assert beside(trainer, unchanged, student) is unchanged
    assert vars(trainer) == {}
    other, second = _head("cuda:1", bias = True), _head("cuda:1")
    copy = beside(trainer, other, student)
    assert (copy.weight.device, copy.bias.device) == ("cuda:0", "cuda:0")
    assert other.weight.device == "cuda:1" and beside(trainer, other, student) is copy
    assert beside(trainer, second, student) is not copy
    assert capsys.readouterr().out.count("copied to the student's cuda:0") == 2
    # A teacher trained further between two runs must not be scored with the old head.
    assert beside(types.SimpleNamespace(), other, student) is not copy


@pytest.mark.parametrize(
    "source",
    [
        "def _compute_loss(self):\n    pass\n",
        # The student's head is read after the teacher's.
        "def _compute_loss(self):\n"
        "    teacher_lm_head = unwrapped_teacher.get_output_embeddings()\n"
        "    student_lm_head = unwrapped_student.get_output_embeddings()\n",
        "def _compute_loss(self):\n"
        "    student_lm_head = unwrapped_student.get_output_embeddings()\n"
        "    self.teacher_lm_head = unwrapped_teacher.get_output_embeddings()\n",
    ],
)
def test_other_source_is_left_alone(source):
    from unsloth.models import rl_replacements as rl
    assert rl.distillation_trainer_teacher_on_other_card("_compute_loss", source) == source


def test_the_installed_trl_uses_the_copy():
    from unsloth.models import rl_replacements as rl

    spec = importlib.util.find_spec("trl.trainer.distillation_trainer")
    if spec is None:
        pytest.skip("this TRL has no DistillationTrainer")
    source = open(spec.origin, encoding = "utf-8").read()
    if "teacher_lm_head.weight" not in source:
        pytest.skip("this DistillationTrainer compares full logits")
    edited = rl.distillation_trainer_teacher_on_other_card("_compute_loss", source)
    assert edited.count("_unsloth_teacher_head_beside_student(") == 1
    compile(edited, "edited", "exec")
    before = edited.split("_unsloth_teacher_head_beside_student(")[0]
    assert (
        "The student `lm_head` is on" not in before
        and "teacher_lm_head.weight.device" not in before
    )
    assert rl.distillation_trainer_teacher_on_other_card in rl.RL_FUNCTIONS["distillation_trainer"]
    assert (
        inspect.getsource(rl._unsloth_teacher_head_beside_student)
        in rl.RL_PRE_ITEMS["distillation_trainer"]
    )


_TRAIN = textwrap.dedent(
    """
    import sys, torch
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import DistillationConfig, DistillationTrainer

    name, spread = sys.argv[1], sys.argv[2] == "spread"
    torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained(name, max_seq_length = 128, load_in_4bit = False, dtype = torch.float32)
    model = FastLanguageModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"], lora_alpha = 4)
    layers = model.config.num_hidden_layers
    split = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
    split.update({f"model.layers.{i}": int(i > 0) for i in range(layers)})
    args = DistillationConfig(
        output_dir = sys.argv[3], max_steps = 3, per_device_train_batch_size = 2, max_completion_length = 8, beta = 1.0,
        learning_rate = 1e-3, logging_steps = 1, report_to = "none", save_strategy = "no", bf16 = False, fp16 = False,
        teacher_model_init_kwargs = {"device_map": split if spread else {"": 0}, "dtype": "float32"}, seed = 3,
    )
    rows = Dataset.from_list([{"prompt": "a b c " * (i + 1)} for i in range(6)])
    trainer = DistillationTrainer(model = model, teacher_model = name, args = args, processing_class = tok, train_dataset = rows)
    teacher = next(iter(trainer.teacher_models.values()))
    print("HEAD", teacher.get_output_embeddings().weight.device, model.get_output_embeddings().weight.device)
    trainer.train()
    print("LOSSES", *(row["loss"] for row in trainer.state.log_history if "loss" in row))
    """
)


def test_two_cards_give_the_losses_of_one(tmp_path):
    from real_accelerator import has_real_cuda

    if not has_real_cuda() or torch.cuda.device_count() < 2:
        pytest.skip("needs two cards")
    if importlib.util.find_spec("trl.trainer.distillation_trainer") is None:
        pytest.skip("this TRL has no DistillationTrainer")
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    fixture = tmp_path / "model"
    torch.manual_seed(1)
    config = Qwen3Config(
        vocab_size = 151936,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        tie_word_embeddings = False,
    )
    Qwen3ForCausalLM(config).save_pretrained(fixture)
    AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B").save_pretrained(fixture)
    script = tmp_path / "train.py"
    script.write_text(_TRAIN)
    losses = {}
    for how in ("beside", "spread"):
        run = subprocess.run(
            [sys.executable, str(script), str(fixture), how, str(tmp_path / how)],
            capture_output = True,
            text = True,
            env = {**os.environ, "UNSLOTH_COMPILE_LOCATION": str(tmp_path / "compiled")},
        )
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
        head = next(line for line in run.stdout.splitlines() if line.startswith("HEAD"))
        assert head == ("HEAD cuda:1 cuda:0" if how == "spread" else "HEAD cuda:0 cuda:0")
        losses[how] = [
            float(x)
            for x in next(
                line for line in run.stdout.splitlines() if line.startswith("LOSSES")
            ).split()[1:]
        ]
    assert len(losses["spread"]) == 3 and losses["spread"] == pytest.approx(
        losses["beside"], rel = 1e-3
    )
