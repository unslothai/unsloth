# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: with label_smoothing_factor the loss scores the next token, also for models that
transformers' Trainer does not count as causal LMs (NemoChonk, Qwen3-VL and most other VLMs)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("trl")
pytest.importorskip("peft")

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import torch
import torch.nn.functional as F
import unsloth
import transformers, trl
from datasets import Dataset
from unsloth import FastModel

path = sys.argv[1]
rows = [dict(input_ids = [3] + [(7 * i + 5 * j * (i % 3 + 1)) % 120 + 5 for j in range(11)]) for i in range(8)]


def smooth(logits, labels, e = 0.1):
    logp = F.log_softmax(logits.float(), -1)
    return float(-(1 - e) * logp.gather(-1, labels[..., None]).mean() - e * logp.mean())


out = {"device_type": unsloth.DEVICE_TYPE}
for kind in ("sft", "trainer"):
    model, tok = FastModel.from_pretrained(path, max_seq_length = 64, dtype = torch.float32, load_in_4bit = False)
    model = FastModel.get_peft_model(model, r = 4, random_state = 0, target_modules = ["q_proj", "v_proj"])
    args = dict(
        output_dir = path + "/out", use_cpu = True, bf16 = False, fp16 = False, max_steps = 1,
        per_device_train_batch_size = 4, optim = "adamw_torch", logging_steps = 1, report_to = "none",
        save_strategy = "no", seed = 1, label_smoothing_factor = 0.1)
    if kind == "sft":
        trainer = trl.SFTTrainer(
            model = model, processing_class = tok, train_dataset = Dataset.from_list(rows),
            args = trl.SFTConfig(max_length = 64, dataset_num_proc = 1, **args))
    else:
        trainer = transformers.Trainer(
            model = model, args = transformers.TrainingArguments(**args),
            train_dataset = [dict(r, labels = r["input_ids"]) for r in rows])
    trainer._get_train_sampler = lambda *a, **k: torch.utils.data.SequentialSampler(trainer.train_dataset)
    ids = torch.tensor([r["input_ids"] for r in rows[:4]])
    model.train()
    with torch.no_grad():
        logits = model(input_ids = ids, attention_mask = torch.ones_like(ids)).logits
    trainer.train()
    loss = next(h["loss"] for h in trainer.state.log_history if "loss" in h)
    out[kind] = [float(loss), smooth(logits[:, :-1], ids[:, 1:]), smooth(logits, ids)]
print("PROBE " + json.dumps(out))
"""

_TEXT = dict(
    vocab_size = 256,
    hidden_size = 32,
    intermediate_size = 64,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    head_dim = 16,
    pad_token_id = 1,
    eos_token_id = 2,
    bos_token_id = 3,
    max_position_embeddings = 256,
)


def _qwen3_vl():
    if not hasattr(transformers, "Qwen3VLConfig"):
        pytest.skip("Qwen3-VL needs a newer transformers")
    text = dict(
        _TEXT,
        rope_scaling = {"rope_type": "default", "mrope_section": [4, 2, 2]},
        rope_theta = 10000.0,
    )
    vision = dict(
        depth = 1,
        hidden_size = 32,
        intermediate_size = 32,
        num_heads = 2,
        out_hidden_size = 32,
        patch_size = 4,
        num_position_embeddings = 16,
        deepstack_visual_indexes = [0],
    )
    config = transformers.Qwen3VLConfig(
        text_config = text,
        vision_config = vision,
        image_token_id = 200,
        video_token_id = 201,
        vision_start_token_id = 202,
        vision_end_token_id = 203,
    )
    return transformers.Qwen3VLForConditionalGeneration(config)


def _qwen3():  # in the Trainer's list: must stay as it was
    return transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**_TEXT))


@pytest.mark.parametrize("build", [_qwen3_vl, _qwen3], ids = ["qwen3_vl", "qwen3"])
def test_the_smoothed_loss_scores_the_next_token(tmp_path, build):
    torch.manual_seed(0)
    path = str(tmp_path / "model")
    model = build()
    with torch.no_grad():
        model.get_output_embeddings().weight.normal_(0.0, 0.5)  # uneven logits: both losses differ
    model.save_pretrained(path)
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizers.Tokenizer(
            tokenizers.models.WordLevel(
                {
                    "<unk>": 0,
                    "<pad>": 1,
                    "</s>": 2,
                    "<s>": 3,
                    **{f"t{i}": i for i in range(4, 200)},
                },
                unk_token = "<unk>",
            )
        ),
        unk_token = "<unk>",
        pad_token = "<pad>",
        eos_token = "</s>",
        bos_token = "<s>",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(path)
    env = dict(
        os.environ,
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        HF_HUB_OFFLINE = "1",
    )
    env["PYTHONPATH"] = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, path],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    line = next((l for l in done.stdout.splitlines() if "PROBE " in l), None)
    assert line is not None, done.stdout[-2000:] + done.stderr[-3000:]
    out = json.loads(line.split("PROBE ", 1)[1])
    assert out["device_type"] == "cpu", out
    for kind in ("sft", "trainer"):
        loss, right, unshifted = out[kind]
        assert abs(right - unshifted) > 0.05, out  # else the check cannot fail
        assert abs(loss - right) < 1e-3, (kind, out)
