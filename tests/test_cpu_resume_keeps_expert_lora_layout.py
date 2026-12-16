# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A one-process CPU resume must not import unsloth.models' __init__: it applies Zoo's GPU patches, which then read
the stock PEFT Llama 4 expert LoRA built before them as factor-swapped, so every save after the resume wrote the
other factorization (checkpoint-4's lora_A shapes differed from checkpoint-2's)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_RUN = r"""
import json, os, sys, warnings
from pathlib import Path

out, root, phase = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
import unsloth
from unsloth import FastModel
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch, tokenizers, transformers, trl
from datasets import Dataset
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

warnings.simplefilter("ignore")
fixture = out / "fixture"
if not fixture.exists():
    torch.manual_seed(190)
    cfg = transformers.Llama4TextConfig(
        vocab_size = 128, hidden_size = 32, intermediate_size = 24, intermediate_size_mlp = 32,
        num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        num_local_experts = 4, num_experts_per_tok = 1, interleave_moe_layer_step = 1,
        use_qk_norm = True, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    )
    transformers.Llama4ForCausalLM(cfg).save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t3"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t3", pad_token = "t0", eos_token = "t2", bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)

torch.manual_seed(601)
model, tok = FastModel.from_pretrained(
    str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
    use_gradient_checkpointing = False, local_files_only = True,
)
model = FastModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0, use_gradient_checkpointing = False,
    target_modules = ["q_proj"],
    target_parameters = ["feed_forward.experts.gate_up_proj", "feed_forward.experts.down_proj"],
)
rows = [dict(input_ids = [1, 9, 21, 33, 47, 44, 107, 61, 5, 88, 2]) for _ in range(8)]
args = trl.SFTConfig(
    output_dir = str(out / "run"), use_cpu = True, bf16 = False, fp16 = False, optim = "adamw_torch",
    max_steps = 2 if phase == "save" else 4, per_device_train_batch_size = 2, max_length = 64,
    dataset_num_proc = 1, learning_rate = 1e-2, report_to = "none", save_strategy = "steps", save_steps = 2,
    disable_tqdm = True, gradient_checkpointing = False, seed = 425, remove_unused_columns = False,
)
trainer = trl.SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), args = args)
if phase == "resume":
    trainer.train(resume_from_checkpoint = str(out / "run" / "checkpoint-2"))
else:
    trainer.train()
step = 2 if phase == "save" else 4
with safe_open(str(out / "run" / f"checkpoint-{step}" / "adapter_model.safetensors"), "pt") as f:
    shapes = {k: list(f.get_slice(k).get_shape()) for k in f.keys() if "experts" in k}
init = sys.modules.get("unsloth.models")
print("RESULT " + json.dumps({"shapes": shapes, "models_init_ran": hasattr(init, "FastLanguageModel")}))
"""


def _run(tmp_path, phase):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_DISABLE = "1",
        PYTHONPATH = str(_ROOT),
    )
    script = tmp_path / "run.py"
    script.write_text(_RUN)
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(_ROOT), phase],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
        cwd = tmp_path,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads(lines[-1][len("RESULT ") :])


def test_cpu_resume_then_save_keeps_the_expert_lora_layout(tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("trl")
    pytest.importorskip("peft")
    if not hasattr(transformers, "Llama4ForCausalLM"):
        pytest.skip("Llama 4 needs a newer transformers")
    saved = _run(tmp_path, "save")
    resumed = _run(tmp_path, "resume")
    assert saved["shapes"], saved
    assert not saved["models_init_ran"], saved
    assert not resumed["models_init_ran"], resumed
    assert resumed["shapes"] == saved["shapes"]
