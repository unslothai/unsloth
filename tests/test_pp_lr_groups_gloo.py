# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA+ (loraplus_lr_ratio) and embedding_learning_rate under pipeline parallel (UNSLOTH_PP_SIZE=2, gloo CPU).

Each stage builds its optimizer from the parameters it holds, so its groups differ by stage: a stage with no LoRA B
(adapters on the last layer only) or no embedding table must still train, and UnslothTrainer, which only adds those
groups to SFTTrainer, runs like SFTTrainer. The pipeline's trained weights must match one process exactly as far as
fp32 reduction order allows, so every parameter got its requested rate. Whole-model misconfigurations (LoRA+ with no
LoRA B anywhere) are refused on every rank before the split, as one process refuses them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys, time
import unsloth
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
import torch
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM, TrainerCallback
from trl import SFTConfig, SFTTrainer

out, root, case, arm = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cpu = unsloth.DEVICE_TYPE == "cpu"
if cpu:
    assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
rank = int(os.environ.get("RANK", "0"))
torch.set_num_threads(1)
base = os.path.join(out, "base")
if rank == 0 and not os.path.exists(os.path.join(base, "tokenizer_config.json")):
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2, head_dim = 32,
        num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    )).save_pretrained(base + "_tmp")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(128)}, unk_token = "w0"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = words, unk_token = "w0", pad_token = "w1", eos_token = "w2").save_pretrained(base + "_tmp")
    os.rename(base + "_tmp", base)
while not os.path.exists(os.path.join(base, "tokenizer_config.json")):
    time.sleep(0.2)
# Identical rows: the update does not depend on the sampler order or the microbatch split.
rows = Dataset.from_list([{"input_ids": [(5 + 3 * j) % 120 + 3 for j in range(24)]} for _ in range(16)])

CASES = {
    # trainer, LoRA layers, modules_to_save, loraplus_lr_ratio, embedding_learning_rate
    "ut_plus": ("unsloth", None, None, 8.0, None),
    "ut_plus_emb_last": ("unsloth", [1], ["embed_tokens"], 8.0, 2e-4),
    "sft_plus_last": ("sft", [1], None, 8.0, None),
    "sft_emb_head": ("sft", None, ["lm_head"], None, 2e-4),
    "ut_plus_no_b": ("unsloth", None, ["embed_tokens"], 8.0, None),
}
kind, layers, save, ratio, emb_lr = CASES[case]
torch.manual_seed(0)
dtype = torch.float32
model, tokenizer = FastLanguageModel.from_pretrained(base, dtype = dtype, load_in_4bit = False,
                                                     max_seq_length = 64, use_gradient_checkpointing = False)
peft_kw = dict(r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"], random_state = 3407,
               use_gradient_checkpointing = False, modules_to_save = save)
if layers is not None:
    peft_kw["layers_to_transform"] = layers
model = FastLanguageModel.get_peft_model(model, **peft_kw)
if case == "ut_plus_no_b":  # no LoRA B trains anywhere: LoRA+ has nothing to scale
    for n, p in model.named_parameters():
        if ".lora_B." in n:
            p.requires_grad_(False)
init = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
common = dict(
    output_dir = os.path.join(out, arm + "_" + case), per_device_train_batch_size = 2, max_steps = 3,
    learning_rate = 5e-4, save_strategy = "no", report_to = "none", disable_tqdm = True,
    lr_scheduler_type = "constant", dataloader_num_workers = 0, seed = 3407, optim = "adamw_torch",
    max_length = 64, packing = False, dataset_num_proc = 1, bf16 = False, fp16 = False, weight_decay = 0.0,
    max_grad_norm = 0.0, logging_steps = 1,
)
if cpu:
    common["use_cpu"] = True
if ratio is not None:
    common["loraplus_lr_ratio"] = ratio
if emb_lr is not None:
    common["embedding_learning_rate"] = emb_lr
log = {"rank": rank, "case": case, "arm": arm}


class Snap(TrainerCallback):
    def on_train_begin(self, args, state, control, optimizer = None, **kwargs):
        if optimizer is not None:
            log["groups"] = [[len(g["params"]), float(g["lr"])] for g in optimizer.param_groups]


try:
    if kind == "unsloth":
        trainer = UnslothTrainer(model = model, args = UnslothTrainingArguments(**common),
                                 processing_class = tokenizer, train_dataset = rows, callbacks = [Snap()])
    else:
        trainer = SFTTrainer(model = model, args = SFTConfig(**common), processing_class = tokenizer,
                             train_dataset = rows, callbacks = [Snap()])
    from unsloth.models import pp_native
    log["pipeline"] = bool(pp_native.is_pipeline_parallel(trainer.model))
    trainer.train()
    log["losses"] = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    final = {n: p.detach().float().cpu() for n, p in model.named_parameters() if p.requires_grad and n in init}
    torch.save({"init": {n: init[n] for n in final}, "final": final},
               os.path.join(out, f"{arm}_{case}_weights{rank}.pt"))
except BaseException as exc:
    log["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
with open(os.path.join(out, f"{arm}_{case}_result{rank}.json"), "w") as f:
    json.dump(log, f)
sys.stdout.flush()
os._exit(0)
"""


def _pp_ok():
    import inspect
    try:
        from torch.distributed.pipelining import ScheduleGPipe
    except ImportError:
        return False
    return "return_outputs" in inspect.signature(ScheduleGPipe.step).parameters


def _env(pp):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("UNSLOTH_TP_", "UNSLOTH_PP_", "UNSLOTH_EP_", "UNSLOTH_CP_", "UNSLOTH_FSDP2")
        )
        and k
        not in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_PARALLEL",
        )
    }
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        WANDB_DISABLED = "true",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        PYTHONPATH = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")])),
    )
    if pp:
        env["UNSLOTH_PP_SIZE"] = "2"
    return env


def _run(
    tmp_path,
    case,
    pp,
    probe_text = _PROBE,
):
    from tests._rendezvous_port import free_port

    probe = tmp_path / "probe.py"
    probe.write_text(probe_text)
    arm = "pp" if pp else "ref"
    cmd = [sys.executable, str(probe), str(tmp_path), str(_ROOT), case, arm]
    if pp:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            f"--master_port={free_port()}",
        ] + cmd[1:]
    try:
        proc = subprocess.run(
            cmd, env = _env(pp), cwd = str(tmp_path), capture_output = True, text = True, timeout = 600
        )
        tail = proc.stdout[-3000:] + proc.stderr[-3000:]
    except subprocess.TimeoutExpired as e:
        tail = f"TIMEOUT {str(e.stdout or '')[-2000:]} {str(e.stderr or '')[-2000:]}"
    ranks = (0, 1) if pp else (0,)
    results = {}
    for rank in ranks:
        f = tmp_path / f"{arm}_{case}_result{rank}.json"
        results[rank] = (
            json.loads(f.read_text()) if f.is_file() else {"error": "no result: " + tail[-1500:]}
        )
    return results


def _weights(tmp_path, arm, case, ranks):
    import torch

    init, final = {}, {}
    for rank in ranks:
        d = torch.load(tmp_path / f"{arm}_{case}_weights{rank}.pt")
        for n in d["final"]:
            assert n not in final, f"{n} trained on two stages"
        init.update(d["init"])
        final.update(d["final"])
    return init, final


# expected lrs per stage (sorted group lrs, rank 0 then rank 1) for lr 5e-4
_STAGE_LRS = {
    "ut_plus": [[5e-4, 4e-3], [5e-4, 4e-3]],
    "ut_plus_emb_last": [[2e-4], [5e-4, 4e-3]],
    "sft_plus_last": [None, [5e-4, 4e-3]],  # rank 0: frozen stage, the stock (empty) groups
    "sft_emb_head": [[5e-4], [2e-4, 5e-4]],
}


@pytest.mark.parametrize("case", sorted(_STAGE_LRS))
def test_pp_lr_groups_match_one_process(tmp_path, case):
    if not _pp_ok():
        pytest.skip(reason = "pipeline parallelism needs torch >= 2.10")
    ref = _run(tmp_path, case, pp = False)[0]
    assert "error" not in ref, ref.get("error")
    got = _run(tmp_path, case, pp = True)
    assert all("error" not in r for r in got.values()), {k: r.get("error") for k, r in got.items()}
    assert all(r["pipeline"] for r in got.values()), got
    for rank, want in enumerate(_STAGE_LRS[case]):
        lrs = sorted({round(lr, 9) for n, lr in got[rank]["groups"] if n})
        if want is None:
            assert lrs == [], (rank, got[rank]["groups"])
        else:
            assert lrs == sorted(want), (rank, got[rank]["groups"])
    init, ref_final = _weights(tmp_path, "ref", case, (0,))
    _, pp_final = _weights(tmp_path, "pp", case, (0, 1))
    assert sorted(pp_final) == sorted(ref_final)
    for n, want in ref_final.items():
        moved = float((want - init[n]).abs().max())
        diff = float((pp_final[n] - want).abs().max())
        assert moved > 0, n
        assert diff <= 1e-3 * moved + 1e-7, (n, diff, moved)


def test_pp_refuses_loraplus_without_lora_b_on_every_rank(tmp_path):
    if not _pp_ok():
        pytest.skip(reason = "pipeline parallelism needs torch >= 2.10")
    got = _run(tmp_path, "ut_plus_no_b", pp = True)
    for rank, r in got.items():
        assert "ValueError" in r.get("error", "") and "no trainable LoRA B" in r["error"], (
            rank,
            got,
        )
        assert "any pipeline stage" in r["error"], (rank, got)


_LAYOUT = types.SimpleNamespace(env_vars = "UNSLOTH_PP_SIZE=2")


def test_pp_admits_unsloth_trainer_but_not_its_overrides(tmp_path):
    from unsloth import UnslothTrainer, UnslothTrainingArguments
    from unsloth.models import pp_env

    args = UnslothTrainingArguments(
        output_dir = str(tmp_path), loraplus_lr_ratio = 8, report_to = "none", use_cpu = True
    )
    pp_env.pp_trainer_refusals(UnslothTrainer, args, _LAYOUT)

    class CustomLoss(UnslothTrainer):
        def compute_loss(self, *a, **k):
            raise AssertionError

    with pytest.raises(NotImplementedError, match = "overrides compute_loss"):
        pp_env.pp_trainer_refusals(CustomLoss, args, _LAYOUT)

    class MyTrainer(UnslothTrainer):  # a user subclass: its own overrides are still checked
        def training_step(self, *a, **k):
            raise AssertionError

    with pytest.raises(NotImplementedError, match = "overrides training_step"):
        pp_env.pp_trainer_refusals(MyTrainer, args, _LAYOUT)
    q_galore = types.SimpleNamespace(
        **{k: getattr(args, k) for k in ("loss_type",) if hasattr(args, k)}
    )
    q_galore.q_galore_config = object()
    with pytest.raises(NotImplementedError, match = "q_galore_config"):
        pp_env.pp_trainer_refusals(UnslothTrainer, q_galore, _LAYOUT)


def test_lr_group_presence_whole_model():
    import torch
    from unsloth._optimizer_groups import _lr_group_presence

    class Lora(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias = False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias = False)})

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 4)
            self.q_proj = Lora()
            self.lm_head = torch.nn.Linear(4, 8, bias = False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    m = Tiny()
    for p in m.parameters():
        p.requires_grad_(False)
    assert _lr_group_presence(m) == (False, False)
    m.q_proj.lora_B["default"].weight.requires_grad_(True)
    assert _lr_group_presence(m) == (True, False)
    m.lm_head.weight.requires_grad_(True)
    assert _lr_group_presence(m) == (True, True)


# Two steps of a linear schedule, saved at step 2: the checkpoint's scheduler.pt is what a 1-GPU resume loads.
_SAVE_PROBE = (
    _PROBE.replace('save_strategy = "no"', 'save_strategy = "steps", save_steps = 2')
    .replace('lr_scheduler_type = "constant"', 'lr_scheduler_type = "linear"')
    .replace("max_steps = 3,", "max_steps = 4,")
)


def test_pp_checkpoint_scheduler_covers_every_stage(tmp_path):
    # LoRA on the last layer only: stage 0 is frozen and keeps stock (empty) groups at the base rate. scheduler.pt
    # used to be stage 0's, so a 1-GPU resume ran LoRA B at 1x instead of loraplus_lr_ratio.
    import torch

    if not _pp_ok():
        pytest.skip(reason = "pipeline parallelism needs torch >= 2.10")
    assert _SAVE_PROBE.count("save_steps = 2") == 1 and "max_steps = 4" in _SAVE_PROBE
    case = "sft_plus_last"
    ref = _run(tmp_path, case, pp = False, probe_text = _SAVE_PROBE)[0]
    assert "error" not in ref, ref.get("error")
    got = _run(tmp_path, case, pp = True, probe_text = _SAVE_PROBE)
    assert all("error" not in r for r in got.values()), {k: r.get("error") for k, r in got.items()}
    want = torch.load(
        tmp_path / f"ref_{case}" / "checkpoint-2" / "scheduler.pt", weights_only = False
    )
    saved = torch.load(
        tmp_path / f"pp_{case}" / "checkpoint-2" / "scheduler.pt", weights_only = False
    )
    assert [round(x, 9) for x in want["base_lrs"]] == [5e-4, 4e-3]
    for key in ("base_lrs", "_last_lr", "last_epoch"):
        assert saved[key] == want[key], (key, saved[key], want[key])


def test_pp_scheduler_merge_takes_each_group_from_a_training_stage():
    from unsloth.models.tp_native import _pp_merge_group_lists

    frozen = {
        "base_lrs": [1.0, 1.0],
        "_last_lr": [0.5, 0.5],
        "last_epoch": 2,
        "_schedulers": [{"base_lrs": [1.0, 1.0]}, {"base_lrs": [1.0, 1.0]}],
    }
    trained = {
        "base_lrs": [1.0, 8.0],
        "_last_lr": [0.5, 4.0],
        "last_epoch": 2,
        "_schedulers": [{"base_lrs": [1.0, 8.0]}, {"base_lrs": [1.0, 8.0]}],
    }
    merged = _pp_merge_group_lists([frozen, trained], [[False, False], [True, True]], 2)
    assert (
        merged["base_lrs"] == [1.0, 8.0]
        and merged["_last_lr"] == [0.5, 4.0]
        and merged["last_epoch"] == 2
    )
    assert [x["base_lrs"] for x in merged["_schedulers"]] == [[1.0, 8.0], [1.0, 8.0]]
    # Each group from the first stage that trains it; nothing trains a group: rank 0's entry.
    mixed = _pp_merge_group_lists([trained, frozen], [[True, False], [False, False]], 2)
    assert mixed["base_lrs"] == [1.0, 8.0]
    assert frozen["base_lrs"] == [1.0, 1.0]  # inputs untouched
