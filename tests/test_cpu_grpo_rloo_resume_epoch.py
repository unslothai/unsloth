# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
out, kind, cut = sys.argv[1], sys.argv[2], int(sys.argv[3])
import unsloth
from unsloth import FastLanguageModel
import torch, tokenizers, transformers
from datasets import Dataset
from transformers import PreTrainedTokenizerFast
import trl
assert unsloth.DEVICE_TYPE == "cpu"
torch.set_num_threads(1)
path = os.path.join(out, "tiny")
if not os.path.exists(path):
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 2, max_position_embeddings = 128, tie_word_embeddings = False,
        bos_token_id = 3, eos_token_id = 2, pad_token_id = 1)).save_pretrained(path)
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 128)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>",
                            model_input_names = ["input_ids", "attention_mask"]).save_pretrained(path)
prompts = Dataset.from_list([{"prompt": " ".join(f"t{10 + 7 * i + j}" for j in range(6)) + " "} for i in range(4)])
ids = {p: i for i, p in enumerate(prompts["prompt"])}
trainer_cls, config_cls = getattr(trl, f"{kind}Trainer"), getattr(trl, f"{kind}Config")
distill = kind == "Distillation"

def run(resume):
    torch.manual_seed(1)
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
                                                   use_gradient_checkpointing = False)
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                             use_gradient_checkpointing = False, random_state = 0)
    seen = []
    def reward(completion_ids, prompts, **kwargs):
        seen.append(ids[prompts[0]])
        return [float(sum(c) % 7) for c in completion_ids]
    args = config_cls(output_dir = os.path.join(out, "run"), use_cpu = True, bf16 = False, fp16 = False, max_steps = 8,
                      per_device_train_batch_size = 1 if distill else 2, gradient_accumulation_steps = 1, learning_rate = 1e-4,
                      report_to = "none", save_strategy = "steps", save_steps = cut, logging_steps = 1,
                      disable_tqdm = True, seed = 321, max_completion_length = 3, use_vllm = False, shuffle_dataset = True,
                      **({} if distill else dict(beta = 0.0, num_generations = 2)))
    trainer = trainer_cls(model = model, processing_class = tok, train_dataset = prompts, args = args,
                          **(dict(teacher_model = path) if distill else dict(reward_funcs = reward)))
    if distill:
        step = trainer.training_step
        def training_step(model, inputs, *a, **k):
            seen.extend(ids[row["prompt"]] for row in inputs)
            return step(model, inputs, *a, **k)
        trainer.training_step = training_step
    trainer.train(resume_from_checkpoint = os.path.join(out, "run", f"checkpoint-{cut}") if resume else None)
    return seen

full = run(False)
resumed = run(True)
json.dump({"full": full, "resumed": resumed}, open(os.path.join(out, "orders.json"), "w"))
"""


@pytest.mark.parametrize("cut", [4, 5], ids = ["epoch_boundary", "mid_epoch"])
@pytest.mark.parametrize("kind", ["GRPO", "RLOO", "Distillation"])
def test_cpu_resume_continues_the_shuffled_epoch(tmp_path, kind, cut):
    for name in ("trl", "datasets"):
        pytest.importorskip(name)
    if kind == "Distillation":
        utils = pytest.importorskip(
            "trl.trainer.distillation_trainer", reason = "no DistillationTrainer in this TRL"
        )
        if not hasattr(utils, "RepeatSampler"):
            pytest.skip("this TRL's DistillationTrainer uses another sampler")
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_CP_"))
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        # Otherwise zoo imports the distillation trainer first with TRL >= 1.18, which 1.10 to 1.17 do not get.
        UNSLOTH_CPU_COMPACT_HEAD_ROWS = "0",
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        PYTHONPATH = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")])),
    )
    proc = subprocess.run(
        [sys.executable, str(probe), str(tmp_path), kind, str(cut)],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]
    orders = json.loads((tmp_path / "orders.json").read_text())
    # One prompt per step, 4 per epoch; the two epochs must differ or a broken resume could pass unnoticed.
    assert orders["full"][:4] != orders["full"][4:], orders
    assert orders["resumed"] == orders["full"][cut:], orders
