# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generation_kwargs = {"max_new_tokens": N} overrides max_completion_length for Transformers generation in
GRPO / RLOO, so a non-EOS completion of N tokens was cut by the length limit and mask_truncated_completions must
drop it, exactly as with max_completion_length = N. Stock TRL does this (any non-EOS ending is truncated); Unsloth's
stop-string aware check compared against max_completion_length and trained on those rows. Real CPU flow: the
generated Unsloth trainers on a tiny Qwen3, override run vs direct-limit run (metrics, gradients, final weights)."""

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

out, kind, route = sys.argv[1], sys.argv[3], sys.argv[4]
V = 256
vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, V)}}
backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                              unk_token = "<unk>")
tok.model_input_names = ["input_ids", "attention_mask"]  # transformers 4.x would also return token_type_ids
g = torch.Generator().manual_seed(1)
words = lambda n: " ".join(str(int(i)) for i in torch.randint(4, V, (n,), generator = g))  # noqa: E731
rows = [{"prompt": words(5)} for i in range(8)]
if route == "generated":
    from unsloth.models.rl import _patch_trl_rl_trainers
    _patch_trl_rl_trainers(kind.lower() + "_trainer")
module = __import__("trl.trainer." + kind.lower() + "_trainer", fromlist = ["_"])
Config, Trainer = getattr(module, kind + "Config"), getattr(module, kind + "Trainer")
if route == "generated":
    assert "Unsloth" in Trainer.__name__, Trainer
    if "_unsloth_grpo_is_truncated(self" not in open(sys.modules[Trainer.__module__].__file__).read():
        print("PROBE " + json.dumps({"skip": "this TRL has no Unsloth truncation check in " + kind}))
        raise SystemExit(0)
fields = {f.name for f in dataclasses.fields(Config)}
if "mask_truncated_completions" not in fields or "generation_kwargs" not in fields:
    print("PROBE " + json.dumps({"skip": "this TRL has no mask_truncated_completions / generation_kwargs"}))
    raise SystemExit(0)

tiny = os.path.join(out, "tiny")
torch.manual_seed(0)
Qwen3ForCausalLM(Qwen3Config(
    vocab_size = V, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 1, num_attention_heads = 4,
    num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 256, pad_token_id = 0,
    eos_token_id = 2, tie_word_embeddings = False,
)).save_pretrained(tiny)
reward = lambda completion_ids, **kw: [sum(c) / 1000.0 for c in completion_ids]  # noqa: E731


def run(folder, limit, override):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM.from_pretrained(tiny, dtype = torch.float32)
    values = dict(
        output_dir = folder, per_device_train_batch_size = 4, num_generations = 4, max_completion_length = limit,
        max_steps = 2, learning_rate = 1e-3, beta = 0.0, use_vllm = False, save_strategy = "no",
        report_to = "none", use_cpu = True, disable_tqdm = True, lr_scheduler_type = "constant",
        optim = "adamw_torch", weight_decay = 0.0, dataloader_num_workers = 0, bf16 = False, max_grad_norm = 0.0,
        mask_truncated_completions = True, logging_steps = 1, seed = 321,
        generation_kwargs = {"max_new_tokens": override} if override else None,
    )
    args = Config(**{k: v for k, v in values.items() if k in fields})
    grads = []

    class Observe(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model = None, **kw):
            grads.append(sum(float(p.grad.double().norm() ** 2) for p in model.parameters() if p.grad is not None))

    try:
        trainer = Trainer(model = model, reward_funcs = [reward], args = args, train_dataset = Dataset.from_list(rows),
                          processing_class = tok, callbacks = [Observe()])
    except AttributeError as error:
        # Older stock TRL trainers predate transformers 5 (no PreTrainedModel.warnings_issued).
        if route == "stock" and "warnings_issued" in str(error):
            print("PROBE " + json.dumps({"skip": "stock TRL " + trl.__version__ + " does not run on this transformers"}))
            raise SystemExit(0)
        raise
    trainer.train()
    clipped = [h["completions/clipped_ratio"] for h in trainer.state.log_history if "completions/clipped_ratio" in h]
    lengths = [h["completions/max_length"] for h in trainer.state.log_history if "completions/max_length" in h]
    weights = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
    return dict(clipped = clipped, lengths = lengths, grads = grads), weights


direct, w_direct = run(os.path.join(out, "direct"), 5, None)
override, w_override = run(os.path.join(out, "override"), 16, 5)
w_init = Qwen3ForCausalLM.from_pretrained(tiny, dtype = torch.float32).state_dict()
changed = lambda w: sum(int((w[k] != w_init[k]).sum()) for k in w_init)  # noqa: E731
print("PROBE " + json.dumps({
    "direct": direct, "override": override,
    "weights_equal": all(torch.equal(w_direct[k], w_override[k]) for k in w_direct),
    "changed_direct": changed(w_direct), "changed_override": changed(w_override),
}))
"""


@pytest.mark.parametrize("route", ["stock", "generated"])
@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_max_new_tokens_override_masks_like_the_direct_limit(tmp_path, kind, route):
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
        [sys.executable, "-c", _PROBE, str(tmp_path), str(_ROOT), kind, route],
        capture_output = True,
        text = True,
        env = env,
        cwd = str(tmp_path),
        timeout = 1200,
    )
    lines = [l for l in out.stdout.splitlines() if l.startswith("PROBE ")]
    if not lines:
        if "unsloth_zoo" in out.stderr and "cpu" in out.stderr and "No module" in out.stderr:
            pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
        raise AssertionError(out.stdout[-4000:] + out.stderr[-4000:])
    result = json.loads(lines[-1][6:])
    if "skip" in result:
        pytest.skip(reason = result["skip"])
    print(result)
    direct, override = result["direct"], result["override"]
    # Both runs really sample at most 5 tokens, and the direct-limit run clips rows (else this proves nothing).
    assert max(direct["lengths"]) <= 5 and max(override["lengths"]) <= 5, result
    assert max(direct["clipped"]) > 0, result
    assert override["clipped"] == direct["clipped"], result
    assert override["grads"] == pytest.approx(direct["grads"], rel = 1e-6, abs = 1e-12), result
    assert result["weights_equal"], result
