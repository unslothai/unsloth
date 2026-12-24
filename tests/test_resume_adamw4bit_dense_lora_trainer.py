# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A LoRA run whose adapters are all below AdamW4bit's packing threshold, with embedding_bits=32 and frozen
embeddings, saves one dense optimizer group and no optim_bits marker. Resuming it into adamw_torch / adamw_8bit
(Trainer groups [decay, empty no-decay]) must restore the moments by position and continue exactly like a torch
AdamW seeded from the saved moments by parameter name. Real flow: FastLanguageModel + LoRA + UnslothTrainer on CPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
import unsloth
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(sys.argv[2]))
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
import torch, transformers as t, tokenizers
from datasets import Dataset
from transformers import TrainerCallback

out, phase, bits, optim, ckpt = sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
fixture = os.path.join(os.path.dirname(out), "fixture")
if not os.path.isdir(fixture):
    torch.manual_seed(0)
    t.Qwen2ForCausalLM(t.Qwen2Config(
        vocab_size = 128, hidden_size = 64, intermediate_size = 96, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False, bos_token_id = 1,
        eos_token_id = 2, pad_token_id = 0,
    )).save_pretrained(fixture)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 128)}}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    t.PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", bos_token = "<s>", eos_token = "</s>",
                              unk_token = "<unk>", model_input_names = ["input_ids", "attention_mask"]
                              ).save_pretrained(fixture)
torch.manual_seed(0)
model, tok = FastLanguageModel.from_pretrained(model_name = fixture, max_seq_length = 64, dtype = torch.float32,
                                               load_in_4bit = False)
# r = 4: q_proj / v_proj LoRA A and B hold 256 / 256 / 256 / 128 values, all below the 4096 packing threshold.
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, lora_dropout = 0,
                                         target_modules = ["q_proj", "v_proj"], use_gradient_checkpointing = False,
                                         random_state = 3407)
names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
rows = Dataset.from_dict({"input_ids": [list(range(4 + i, 20 + i)) for i in range(8)]})
extra = {"optim_args": f"embedding_bits={bits}"} if bits != "default" and phase == "save" else {}
args = UnslothTrainingArguments(
    output_dir = out, use_cpu = True, report_to = "none", weight_decay = 0.01, learning_rate = 2e-3,
    optim = optim, per_device_train_batch_size = 2, max_steps = 4, save_steps = 2,
    save_strategy = "steps" if phase == "save" else "no", lr_scheduler_type = "linear", warmup_steps = 0,
    disable_tqdm = True, dataloader_num_workers = 0, logging_steps = 1, max_grad_norm = 0.0, seed = 3407,
    dataset_kwargs = {"skip_prepare_dataset": True}, bf16 = False, fp16 = False, **extra,
)
seen = {}


def inner(opt):
    while hasattr(opt, "optimizer"):
        opt = opt.optimizer
    return opt


class Probe(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if phase == "save" and state.global_step == 2:
            opt = inner(trainer.optimizer)
            dense = {}
            for p, st in opt.state.items():
                if st and "exp_avg" in st and id(p) in names:
                    dense[names[id(p)]] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            torch.save(dense, os.path.join(out, "moments_by_name.pt"))
            seen["slots"] = len(dense)

    def on_pre_optimizer_step(self, args, state, control, **kw):
        if phase == "resume" and "grads" not in seen:
            opt = inner(trainer.optimizer)
            seen["hyper"] = [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]
            seen["before"] = [[p.detach().clone() for p in g["params"]] for g in opt.param_groups]
            seen["grads"] = [[p.grad.detach().clone() for p in g["params"]] for g in opt.param_groups]

    def on_optimizer_step(self, args, state, control, **kw):
        if phase == "resume" and "after" not in seen:
            opt = inner(trainer.optimizer)
            seen["after"] = [[p.detach().clone() for p in g["params"]] for g in opt.param_groups]


trainer = UnslothTrainer(model = model, args = args, train_dataset = rows, processing_class = tok,
                         callbacks = [Probe()])
try:
    trainer.train(resume_from_checkpoint = ckpt if phase == "resume" else None)
except Exception as exc:
    print("RESULT " + json.dumps({"error": repr(exc)[:400]}))
    raise SystemExit(0)
opt = inner(trainer.optimizer)
result = {"steps": trainer.state.global_step, "optimizer": type(opt).__module__.split(".")[0] + "." + type(opt).__name__,
          "groups": [len(g["params"]) for g in opt.param_groups],
          "finite": all(torch.isfinite(p).all().item() for p in model.parameters())}
if phase == "save":
    result["dense_slots"] = seen.get("slots")
    result["saved_groups"] = [len(g["params"]) for g in torch.load(os.path.join(out, "checkpoint-2", "optimizer.pt"),
                                                                   weights_only = False)["param_groups"]]
elif optim.startswith("adamw_torch"):
    # Independent reference: torch AdamW on clones, moments seeded by parameter name from the source run.
    saved = torch.load(os.path.join(os.path.dirname(ckpt), "moments_by_name.pt"), weights_only = False)
    clones = [[b.clone().requires_grad_(True) for b in g] for g in seen["before"]]
    groups = [{**hyper, "params": c} for hyper, c in zip(seen["hyper"], clones)]
    ref = torch.optim.AdamW(groups)
    for g_live, g_ref, grads in zip(opt.param_groups, ref.param_groups, seen["grads"]):
        for p_live, p_ref, grad in zip(g_live["params"], g_ref["params"], grads):
            st = saved[names[id(p_live)]]
            ref.state[p_ref] = {"step": torch.tensor(float(st["step"])), "exp_avg": st["exp_avg"].clone().float(),
                                "exp_avg_sq": st["exp_avg_sq"].clone().float()}
            p_ref.grad = grad
    ref.step()
    result["lr"] = [g["lr"] for g in seen["hyper"]]
    result["weights_max_abs_diff_vs_reference"] = max(
        float((a - c).abs().max()) for ga, gc in zip(seen["after"], clones) for a, c in zip(ga, gc))
    result["update_max_abs"] = max(
        float((a - b).abs().max()) for ga, gb in zip(seen["after"], seen["before"]) for a, b in zip(ga, gb))
print("RESULT " + json.dumps(result))
"""


def _bnb_cpu_8bit():
    try:
        import bitsandbytes as bnb
        import torch

        w = torch.nn.Parameter(torch.zeros(4096))
        w.grad = torch.ones(4096)
        opt = bnb.optim.AdamW8bit([w], lr = 1e-3)
        opt.step()
        return opt.state[w]["state1"].dtype == torch.uint8
    except Exception:
        return False


def _run(
    tmp_path,
    phase,
    bits,
    optim,
    out,
    ckpt = "",
):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_"))
        and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "UNSLOTH_DISABLE_CPU_FALLBACK")
        and k != "UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS"
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_8BIT_OPTIMIZER = "1",
        UNSLOTH_DISABLE_AUTO_UPDATES = "1",
        OMP_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / f"compiled_{phase}"),
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(out), str(_ROOT), phase, bits, optim, str(ckpt)],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if not lines and "No module named 'unsloth_zoo.cpu'" in proc.stderr:
        pytest.skip(reason = "installed unsloth_zoo predates the CPU backend")
    assert proc.returncode == 0 and lines, proc.stdout[-3000:] + proc.stderr[-6000:]
    return json.loads(lines[-1][len("RESULT ") :])


@pytest.mark.parametrize("bits", ["32", "default"])
@pytest.mark.parametrize("optim", ["adamw_torch", "adamw_torch_fused", "adamw_8bit"])
def test_dense_lora_adamw4bit_checkpoint_resumes_into_torch_or_bnb(tmp_path, bits, optim):
    if optim == "adamw_8bit" and not _bnb_cpu_8bit():
        pytest.skip(
            reason = "the CPU 8-bit backend needs bitsandbytes >= 0.50 with CPU 8-bit optimizers"
        )
    saved = _run(tmp_path, "save", bits, "adamw_4bit_unsloth", tmp_path / "run")
    assert "error" not in saved and saved["steps"] == 4 and saved["dense_slots"] == 4, saved
    got = _run(
        tmp_path, "resume", bits, optim, tmp_path / "resumed", tmp_path / "run" / "checkpoint-2"
    )
    print(saved, got)
    assert "error" not in got, (saved, got)
    assert got["steps"] == 4 and got["finite"] and got["groups"] == [4, 0], got
    want = "bitsandbytes.AdamW" if optim == "adamw_8bit" else "torch.AdamW"
    assert got["optimizer"] == want, got
    if optim.startswith("adamw_torch"):
        assert got["update_max_abs"] > 0, got
        assert got["weights_max_abs_diff_vs_reference"] <= 1e-7, got
