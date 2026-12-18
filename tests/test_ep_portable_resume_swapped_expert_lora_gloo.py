# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel (gloo, 2 CPU ranks) Trainer resume of a fused MoE adapter whose expert LoRA factors are saved
swapped against PEFT's (Llama 4, unsloth_zoo moe_lora_factor_swap) from a checkpoint written on another layout.

* The swap of the saved 1-GPU adapter back to the trained factors reshaped by the expert shard's num_experts
  (E // 2), so a one-process checkpoint resumed under UNSLOTH_EP_SIZE=2 got every expert's LoRA scrambled.
* The optimizer moments were not permuted with the weights: where the one-process run factors the stacks the
  other way (the CPU backend runs stock PEFT), the load stopped with a shape error.

Each case checks the resumed LoRA weights and Adam moments against the saved ones (both in the saved adapter's
factor layout) and the next step's loss and logits against an uninterrupted run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import faulthandler, json, os, sys, warnings
from pathlib import Path

faulthandler.enable()

out, root, arch, phase = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
import unsloth
from unsloth import FastModel
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import torch.distributed as dist
import tokenizers
import transformers
import trl
from datasets import Dataset
from transformers import PreTrainedTokenizerFast, TrainerCallback

warnings.simplefilter("ignore")
distributed = "RANK" in os.environ
if distributed:
    dist.init_process_group("gloo")
rank = dist.get_rank() if distributed else 0
if os.environ.get("PROBE_ZOO_LLAMA4") == "1":
    # The GPU backend applies Zoo's Llama 4 patch in every process (factors swapped on both layouts).
    from unsloth_zoo.temporary_patches.llama4_moe import patch_llama4_moe
    from unsloth_zoo.temporary_patches.moe_lora_factor_swap import patch_expert_lora_factor_swap
    patch_llama4_moe()
    patch_expert_lora_factor_swap()

fixture = out / f"fixture_{arch}"
if rank == 0 and not fixture.exists():
    torch.manual_seed(190)
    if arch == "llama4":
        cfg = transformers.Llama4TextConfig(
            vocab_size = 128, hidden_size = 32, intermediate_size = 24, intermediate_size_mlp = 32,
            num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
            num_local_experts = 4, num_experts_per_tok = 1, interleave_moe_layer_step = 1,
            use_qk_norm = True, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
        )
        model = transformers.Llama4ForCausalLM(cfg)
    else:
        cfg = transformers.Qwen3MoeConfig(
            vocab_size = 128, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 24,
            num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
            num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1, mlp_only_layers = [],
            pad_token_id = 0, bos_token_id = 1, eos_token_id = 2, tie_word_embeddings = False,
        )
        model = transformers.Qwen3MoeForCausalLM(cfg)
    model.save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t3"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t3", pad_token = "t0", eos_token = "t2", bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
if distributed:
    dist.barrier()

stack = "feed_forward.experts" if arch == "llama4" else "mlp.experts"
torch.manual_seed(601)
model, tok = FastModel.from_pretrained(
    str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
    use_gradient_checkpointing = False, local_files_only = True,
)
model = FastModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0, use_gradient_checkpointing = False,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    target_parameters = [f"{stack}.gate_up_proj", f"{stack}.down_proj"],
)
peft = model
# Every row the same: one process and two ranks see the same batches.
rows = [dict(input_ids = [1, 9, 21, 33, 47, 44, 107, 61, 5, 88, 2]) for _ in range(16)]
PROBE = torch.tensor([[1, 9, 17, 25, 33, 41, 49, 57]])
args = trl.SFTConfig(
    output_dir = str(out / f"run_{phase}"), use_cpu = True, bf16 = False, fp16 = False,
    optim = "adamw_torch", max_steps = 3, per_device_train_batch_size = 2, gradient_accumulation_steps = 1,
    max_length = 64, dataset_num_proc = 1, learning_rate = 5e-2, warmup_steps = 0, report_to = "none",
    logging_steps = 1, save_strategy = "steps" if phase == "save" else "no", save_steps = 2, disable_tqdm = True,
    gradient_checkpointing = False, seed = 425, remove_unused_columns = False,
)


def saved_layout(state):
    # Trained factors -> the saved adapter's (vanilla) layout over the whole expert count: compares across
    # layouts. One CPU process never imports unsloth.models (that would apply Zoo's patches after get_peft_model).
    from unsloth_zoo.temporary_patches.moe_lora_factor_swap import _to_vanilla

    if not os.environ.get("UNSLOTH_EP_SIZE"):
        return _to_vanilla(peft, state, "default")
    from unsloth.models.ep_native import _whole_expert_counts

    with _whole_expert_counts(peft):
        return _to_vanilla(peft, state, "default")


def lora_state():
    if os.environ.get("UNSLOTH_EP_SIZE"):
        from unsloth.models import ep_native

        state = ep_native.ep_full_adapter_state_dict(peft)
    else:
        state = dict(peft.state_dict())
    state = {k: v.detach().float().clone() for k, v in state.items() if "lora_" in k}
    return saved_layout(state)


def moments():
    if os.environ.get("UNSLOTH_EP_SIZE"):
        from unsloth.models.portable_resume import portable_optimizer_state

        full, why = portable_optimizer_state(peft, trainer.optimizer)
        if rank != 0:
            return None
        assert full is not None, why
        state = full["state"]
    else:
        optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
        state = {n: optimizer.state[p] for n, p in peft.named_parameters() if p in optimizer.state}
    out_ = {}
    for key in ("exp_avg", "exp_avg_sq"):
        part = {n: e[key].float() for n, e in state.items() if "lora_" in n and key in e}
        out_.update({f"{n}::{key}": v for n, v in saved_layout(part).items()})
    return out_


def logits():
    was = peft.training
    peft.eval()
    with torch.no_grad():
        value = peft(input_ids = PROBE).logits.float()
    peft.train(was)
    return value


def max_diff(live, ref):
    missing = sorted(k for k in ref if k not in live or live[k].shape != ref[k].shape)
    diffs = [float((live[k] - v).abs().max()) for k, v in ref.items() if k not in missing]
    return (max(diffs) if diffs else None), len(diffs), missing[:4]


result = {"phase": phase}


class Probe(TrainerCallback):
    def on_save(self, a, state, control, **kw):
        # The reference is checkpoint-2 itself; the run goes on to step 3 so its schedule is the full run's.
        if phase == "save" and state.global_step == 2:
            lora, m, value = lora_state(), moments(), logits()  # collectives under expert parallel
            if rank == 0:
                torch.save({"logits": value, "lora": lora, "moments": m}, out / "reference.pt")

    def on_train_begin(self, a, state, control, **kw):
        if phase != "resume":
            return
        ref = torch.load(out / "reference.pt", weights_only = True)
        result["step"] = int(state.global_step)
        result["logit_diff"] = float((logits() - ref["logits"]).abs().max())
        lora = lora_state()
        m = moments()
        if rank == 0:
            result["lora_diff"], result["lora_compared"], result["lora_missing"] = max_diff(lora, ref["lora"])
            result["moment_diff"], result["moment_compared"], result["moment_missing"] = max_diff(m, ref["moments"])


trainer = trl.SFTTrainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), args = args,
    callbacks = [Probe()],
)
try:
    if phase == "resume":
        trainer.train(resume_from_checkpoint = str(out / "run_save" / "checkpoint-2"))
    else:
        trainer.train()
    result["final_step"] = int(trainer.state.global_step)
    result["losses"] = {str(h["step"]): h["loss"] for h in trainer.state.log_history if "loss" in h}
    final = logits()
    if phase == "full" and rank == 0:
        torch.save({"logits": final}, out / "full.pt")
    if phase == "resume" and rank == 0:
        result["final_logit_diff"] = float((final - torch.load(out / "full.pt")["logits"]).abs().max())
except Exception as exc:  # noqa: BLE001
    result["error"] = f"{type(exc).__name__}: {exc}"[:800]
if rank == 0:
    (out / f"result_{phase}.json").write_text(json.dumps(result))
    print("PROBE_DONE", json.dumps(result), flush = True)
if distributed:
    dist.destroy_process_group()
"""


def _run(tmp_path, arch, phase, env, world):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    full = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("UNSLOTH_") or k == "UNSLOTH_COMPILE_DISABLE"
    }
    paths = [str(_ROOT), *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
    full.update(
        CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", PYTHONPATH = os.pathsep.join(paths), **env
    )
    cmd = [sys.executable]
    if world > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world}"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), arch, phase]
    proc = subprocess.run(cmd, env = full, capture_output = True, text = True, timeout = 1200, cwd = tmp_path)
    path = tmp_path / f"result_{phase}.json"
    assert proc.returncode == 0 and path.is_file(), proc.stdout[-3000:] + proc.stderr[-6000:]
    res = json.loads(path.read_text())
    print(json.dumps(res))
    return res


_EP2 = ({"UNSLOTH_EP_SIZE": "2"}, 2)
_ONE = ({}, 1)
_ZOO = {"PROBE_ZOO_LLAMA4": "1"}


@pytest.mark.parametrize(
    "arch,extra,saved_on,resumed_on",
    [
        (
            "llama4",
            {},
            _ONE,
            _EP2,
        ),  # CPU one process factors as stock PEFT, expert parallel swapped
        ("llama4", _ZOO, _ONE, _EP2),  # factors swapped on both layouts, as on GPU
        ("llama4", {}, _EP2, _EP2),  # same layout: the per-rank files
        (
            "llama4",
            {},
            _EP2,
            _ONE,
        ),  # expert parallel to one CPU process: name-keyed optimizer.pt, not positional
        ("qwen3_moe", {}, _ONE, _EP2),  # control: factors never swapped
    ],
    ids = ["llama4-1to2", "llama4-zoo-1to2", "llama4-2to2", "llama4-2to1", "qwen3_moe-1to2"],
)
def test_portable_resume_restores_swapped_expert_lora(tmp_path, arch, extra, saved_on, resumed_on):
    (save_env, save_world), (resume_env, resume_world) = saved_on, resumed_on
    full = _run(tmp_path, arch, "full", {**save_env, **extra}, save_world)
    assert "error" not in full and full["final_step"] == 3, full
    saved = _run(tmp_path, arch, "save", {**save_env, **extra}, save_world)
    assert "error" not in saved and (tmp_path / "reference.pt").is_file(), saved
    res = _run(tmp_path, arch, "resume", {**resume_env, **extra}, resume_world)
    assert "error" not in res, res
    assert res["step"] == 2 and res["final_step"] == 3, res
    assert res["lora_compared"] > 0 and not res["lora_missing"] and res["lora_diff"] < 1e-6, res
    assert (
        res["moment_compared"] > 0 and not res["moment_missing"] and res["moment_diff"] < 1e-6
    ), res
    assert res["logit_diff"] < 1e-4, res
    # The next step matches an uninterrupted run (same layout as the save).
    assert abs(res["losses"]["3"] - full["losses"]["3"]) < 1e-4, (res, full)
    assert res["final_logit_diff"] < 1e-3, res
