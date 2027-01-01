# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import dataclasses, json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
import torch
import trl
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback

out, kind = sys.argv[1], sys.argv[3]
V = 256
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, V)}}
backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                              unk_token = "<unk>", model_input_names = ["input_ids", "attention_mask"])
g = torch.Generator().manual_seed(1)
words = lambda n: " ".join(str(int(i)) for i in torch.randint(4, V, (n,), generator = g))  # noqa: E731
rows = [{"prompt": words(5)} for i in range(8)]
if sys.argv[4] == "generated":
    from unsloth.models.rl import _patch_trl_rl_trainers
    _patch_trl_rl_trainers(kind.lower() + "_trainer")
module = __import__("trl.trainer." + kind.lower() + "_trainer", fromlist = ["_"])
Config, Trainer = getattr(module, kind + "Config"), getattr(module, kind + "Trainer")
if sys.argv[4] == "generated":
    assert "Unsloth" in Trainer.__name__, Trainer
# The source file, not Trainer.__init__: a generated or wrapped __init__ hides the callback from co_names.
if "SyncRefModelCallback(" not in open(module.__file__, encoding = "utf-8").read():
    print("PROBE " + json.dumps({"skip": "this TRL has no SyncRefModelCallback in " + kind + "Trainer"}))
    raise SystemExit(0)

# TRL rebuilds an implicit reference from config._name_or_path, so the policy comes from disk.
tiny = os.path.join(out, "tiny")
torch.manual_seed(0)
Qwen3ForCausalLM(Qwen3Config(
    vocab_size = V, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256, pad_token_id = 0,
    tie_word_embeddings = False,
)).save_pretrained(tiny)


reward = lambda completions, **kw: [float(len(c)) for c in completions]  # noqa: E731


def run(folder, sync, resume, seen):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM.from_pretrained(tiny, dtype = torch.float32)
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}  # older TRL writes into it, Transformers 5 has none; Unsloth's own loads add it
    values = dict(
        output_dir = folder, per_device_train_batch_size = 4, num_generations = 2, max_completion_length = 4,
        max_steps = 2, learning_rate = 1e-2, beta = 0.1, use_vllm = False,
        sync_ref_model = sync, ref_model_sync_steps = 1, ref_model_mixup_alpha = 0.6, save_strategy = "steps",
        save_steps = 1, report_to = "none", use_cpu = True, disable_tqdm = True,
        lr_scheduler_type = "constant", optim = "adamw_torch", dataloader_num_workers = 0, bf16 = False,
        max_grad_norm = 0.0,
    )
    fields = {f.name for f in dataclasses.fields(Config)}
    args = Config(**{k: v for k, v in values.items() if k in fields})

    class Observe(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            if state.global_step == 1:
                seen["ref"] = {k: v.detach().clone() for k, v in trainer.ref_model.state_dict().items()}

    trainer = Trainer(model = model, reward_funcs = [reward], args = args, train_dataset = Dataset.from_list(rows),
                      processing_class = tok, callbacks = [Observe()])
    seen["init"] = {k: v.detach().clone() for k, v in trainer.ref_model.state_dict().items()}
    trainer.train(resume_from_checkpoint = os.path.join(folder, "checkpoint-1") if resume else None)
    return os.path.join(folder, "checkpoint-1", "unsloth_synced_ref.pt")


def equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(v, b[k]) for k, v in a.items())


full, resumed, fixed = {}, {}, {}
path = run(os.path.join(out, "sync"), True, False, full)
present = os.path.isfile(path)
saved = torch.load(path, map_location = "cpu", weights_only = True) if present else None
run(os.path.join(out, "sync"), True, True, resumed)
fixed_path = run(os.path.join(out, "fixed"), False, False, fixed)
print("PROBE " + json.dumps({
    "mixed": not equal(full["ref"], full["init"]),
    "present": present,
    "saved_matches_live": present and equal(saved, full["ref"]),
    "resumed_matches_uninterrupted": equal(resumed["ref"], full["ref"]),
    "fixed_file": os.path.isfile(fixed_path),
    "fixed_ref_untouched": equal(fixed["ref"], fixed["init"]),
}))
"""


@pytest.mark.parametrize("trainer", ["stock", "generated"])
@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_cpu_resume_restores_the_synced_reference(tmp_path, kind, trainer):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_", "UNSLOTH_FSDP2")
        )
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_DISABLE_CPU_FALLBACK")
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT), kind, trainer],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        if "No module named 'unsloth_zoo.cpu" in out.stderr:
            pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    result = json.loads(lines[-1][6:])
    if "skip" in result:
        pytest.skip(reason = result["skip"])
    assert result["mixed"], result
    assert result["present"] and result["saved_matches_live"], result
    assert result["resumed_matches_uninterrupted"], result
    assert not result["fixed_file"] and result["fixed_ref_untouched"], result
