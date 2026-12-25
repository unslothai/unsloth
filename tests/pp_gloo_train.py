# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One plain Unsloth training script, run in one process or as the ranks of a layout (UNSLOTH_PARALLEL), on CPU
gloo and fp32 with tiny random checkpoints. Used by the test_pp_*_gloo.py files, which compare losses, gradients,
weights and logged metrics of the two."""

import json
import os
import subprocess
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOE = ("qwen3_moe", "mixtral", "olmoe", "qwen2_moe", "ernie4_5_moe")
DENSE = {
    "llama": ("Llama", {}),
    "qwen3": ("Qwen3", {"head_dim": 16}),
    "gemma3_text": (
        "Gemma3",
        {"head_dim": 16, "sliding_window": 8, "query_pre_attn_scalar": 16, "layer_types": None},
    ),
}

RUN = r"""
import faulthandler, json, os, sys
faulthandler.enable()  # an abort shows its Python stack
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import TrainerCallback
cfg = json.loads(sys.argv[1])
path, out, kind = cfg["path"], cfg["out"], cfg["trainer"]
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["TEST_REPO"]))
four = cfg.get("four", False)
if four:
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    for patch in list(TEMPORARY_PATCHES):
        patch()
gc = {} if cfg.get("gc") == "default" else {"use_gradient_checkpointing": cfg.get("gc", False)}
model, tok = FastLanguageModel.from_pretrained(
    path, max_seq_length = cfg.get("max_seq_length", 128), dtype = torch.float32, load_in_4bit = four,
    full_finetuning = bool(cfg.get("full")), **gc,
)
if not cfg.get("full"):
    model = FastLanguageModel.get_peft_model(
        model, r = 4, lora_alpha = 8, lora_dropout = 0, bias = "none", random_state = 3407,
        target_modules = cfg["targets"].split(","), **gc,
    )
grads = {}
def named():
    return {n: p for n, p in model.named_parameters() if p.requires_grad}
layer_runs = {"asked": 0, "ran": 0}  # checkpointed decoder layers: a recompute runs the function again
def counted(checkpoint):
    import torch.utils.checkpoint as tc
    original = getattr(tc, "_old_checkpoint", None) or tc.checkpoint
    original = getattr(original, "_unsloth_original", original)
    def call(fn, *args, **kwargs):
        def run(*a, **k):
            layer_runs["ran"] += 1
            return fn(*a, **k)
        layer_runs["asked"] += 1
        return checkpoint(run, *args, **kwargs)
    inner = getattr(checkpoint, "func", checkpoint)
    plain = inner is original and getattr(checkpoint, "keywords", {}).get("use_reentrant", True) is False
    if plain or getattr(inner, "_unsloth_original", None) is original:
        call._unsloth_original = original  # the pipeline reads whether it is torch's non-reentrant one
    call.counts = True
    return call
def count_layers():
    name = "_gradient_checkpointing_func"
    for cls in {type(m) for m in model.modules() if name in m.__dict__}:
        def put(self, key, value, _set = cls.__setattr__):  # leaving generation installs a new function
            if key == name and value is not None and not getattr(value, "counts", False):
                value = counted(value)
            _set(self, key, value)
        cls.__setattr__ = put
    for m in model.modules():
        if name in m.__dict__:
            setattr(m, name, m.__dict__[name])
class Record(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        from unsloth.models.pp_schedules import non_reentrant_checkpointing_only
        plain = non_reentrant_checkpointing_only(model)
        count_layers()
        assert non_reentrant_checkpointing_only(model) is plain
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        grads[state.global_step] = {n: None if p.grad is None else p.grad.cpu().clone() for n, p in named().items()}
def words(start, n):
    return " ".join(f"t{5 + (start * 37 + j * (start % 7 + 3)) % 100}" for j in range(n))
rows = cfg.get("rows", 16)
def prompt(i):
    return words(i, 4 + i % 5) + " "
def answer(i, shift = 50):
    return words(i + shift, 3 + (i * 7) % 20)
common = dict(
    output_dir = out + "_run", per_device_train_batch_size = 4, gradient_accumulation_steps = 1, max_steps = 3,
    num_train_epochs = 1, learning_rate = 2e-3, lr_scheduler_type = "constant", warmup_steps = 0, logging_steps = 1,
    optim = "adamw_torch", adam_epsilon = 1e-5, weight_decay = 0.0, seed = 3407, report_to = "none",
    save_strategy = "no", fp16 = False, bf16 = False,
)
common.update(cfg.get("args", {}))
sft = [dict(prompt = prompt(i), completion = answer(i)) for i in range(rows)]
pairs = [dict(prompt = prompt(i), chosen = answer(i), rejected = answer(i, 90)) for i in range(rows)]
extra = {}
if kind == "sft":
    from trl import SFTConfig as Config, SFTTrainer as Trainer
    data = sft
    common.setdefault("max_length", 128)
elif kind == "dpo":
    from trl import DPOConfig as Config, DPOTrainer as Trainer
    data = pairs
elif kind == "kto":
    from trl import KTOConfig as Config, KTOTrainer as Trainer
    data = [dict(prompt = prompt(i), completion = answer(i), label = i % 3 != 0) for i in range(rows)]
elif kind == "orpo":
    from trl import ORPOConfig as Config, ORPOTrainer as Trainer
    data = pairs
elif kind == "grpo":
    from trl import GRPOConfig as Config, GRPOTrainer as Trainer
    data = [dict(prompt = prompt(i)) for i in range(rows)]
    def reward(completions, **kwargs):
        texts = [c if isinstance(c, str) else c[0]["content"] for c in completions]
        return [float(sum(int(w[1:]) for w in t.split() if w[1:].isdigit()) % 17) for t in texts]
    extra["reward_funcs"] = [reward]
fields = Config.__dataclass_fields__
common = {k: v for k, v in common.items() if k in fields}
args = Config(**common)
if cfg.get("eval"):
    extra["eval_dataset"] = Dataset.from_list(data[:6])
trainer = Trainer(
    model = model, processing_class = tok, args = args, train_dataset = Dataset.from_list(data), callbacks = [Record()],
    **extra,
)
seen = []
collate = trainer.data_collator
def record(examples):
    batch = collate(examples)
    if isinstance(batch, dict) or hasattr(batch, "keys"):
        seen.append({k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})
    return batch
if kind == "sft":
    trainer.data_collator = record
trainer.train()
evals = {}
if cfg.get("eval"):
    evals = {k: v for k, v in trainer.evaluate().items() if isinstance(v, float) and "runtime" not in k and "per_second" not in k}
if cfg.get("save"):
    trainer.save_model(out + "_saved")
stage = getattr(trainer, "_unsloth_pipeline_parallel", None)
log = [x for x in trainer.state.log_history if "loss" in x]
torch.save(
    dict(
        layer_runs = layer_runs,
        loss = [x["loss"] for x in log], log = log, grads = grads, evals = evals, seen = seen,
        weights = {n: p.detach().cpu().clone() for n, p in named().items()},
        stage = str(stage), fold = dict(getattr(stage, "__dict__", {}).get("_unsloth_fold_stats") or {}),
        driver = dict(getattr(stage, "__dict__", {}).get("_unsloth_driver_stats") or {}),
        packing = bool(getattr(trainer.args, "packing", False)), padding_free = bool(getattr(trainer.args, "padding_free", False)),
    ),
    out + "." + os.environ.get("RANK", "0"),
)
"""


def checkpoint(
    family,
    path,
    layers = 4,
):
    """A tiny random checkpoint with a word tokenizer."""
    import transformers

    if family in MOE:
        from test_pp_moe_checkpoint_gloo import _checkpoint
        return _checkpoint(family, path)
    from test_pp_moe_checkpoint_gloo import _checkpoint

    _checkpoint("qwen3_moe", path)  # its tokenizer
    os.unlink(os.path.join(path, "model.safetensors"))
    prefix, extra = DENSE[family]
    extra = {k: v for k, v in extra.items() if v is not None}
    torch.manual_seed(0)
    config = getattr(
        transformers, prefix + ("TextConfig" if family == "gemma3_text" else "Config")
    )(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
        pad_token_id = 1,
        eos_token_id = 2,
        bos_token_id = 3,
        max_position_embeddings = 256,
        **extra,
    )
    model = getattr(transformers, prefix + "ForCausalLM")(config)
    model.save_pretrained(path)
    return path


def train(
    tmp,
    name,
    path,
    layout = "",
    world = 1,
    env = None,
    timeout = 900,
    **cfg,
):
    """The script's result of every rank. `layout` is UNSLOTH_PARALLEL (empty: one process)."""
    drop = (
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_FORCE_CPU",
        "UNSLOTH_DISABLE_CPU_FALLBACK",
        "UNSLOTH_FSDP2",
        "UNSLOTH_COMPILE_DISABLE",  # an earlier test's import of unsloth on a CPU leaves it at 1
    )
    full = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("UNSLOTH_P")}
    full.update(
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        TEST_REPO = REPO,
        PYTHONPATH = os.pathsep.join([REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
        UNSLOTH_CPU_LOAD_IN_4BIT = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_AUTO_GC = "0",  # a tiny model fits in RAM, and checkpointing would be turned off
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        TOKENIZERS_PARALLELISM = "false",
        **(env or {}),
    )
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        full.pop(key, None)
    if world > 1:
        from tests._rendezvous_port import free_port
        port = free_port()
        full.update(
            UNSLOTH_PARALLEL = layout,
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
        )
    script, out = os.path.join(tmp, "run.py"), os.path.join(tmp, name)
    with open(script, "w") as f:
        f.write(RUN)
    asked_gc = cfg.get("gc") in (True, "unsloth")
    cfg = json.dumps(
        {
            "path": path,
            "out": out,
            "targets": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
            **cfg,
        }
    )
    logs, procs = [], []
    for rank in range(world):
        ranked = dict(full, RANK = str(rank), LOCAL_RANK = str(rank)) if world > 1 else full
        logs.append(open(f"{out}.{rank}.log", "w+"))
        procs.append(
            subprocess.Popen(
                [sys.executable, script, cfg],
                env = ranked,
                cwd = tmp,
                stdout = logs[-1],
                stderr = subprocess.STDOUT,
            )
        )
    codes = []
    try:
        for p in procs:
            codes.append(p.wait(60 if any(codes) else timeout))
    except subprocess.TimeoutExpired:
        codes.append("timeout")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        text = []
        for log in logs:
            log.seek(0)
            text.append(log.read()[-6000:])
            log.close()
    written = [os.path.exists(f"{out}.{rank}") for rank in range(world)]
    assert codes == [0] * world, f"{codes}, results written {written}\n" + "\n=== next rank\n".join(
        text
    )
    results = [torch.load(f"{out}.{rank}", weights_only = False) for rank in range(world)]
    if asked_gc:
        for res in results:  # every layer really ran again in the backward
            assert res["layer_runs"]["ran"] > res["layer_runs"]["asked"] > 0, res["layer_runs"]
    return results


def close(
    got,
    want,
    limit,
    what = "",
):
    """Largest difference of any tensor, relative to the norm of all of them."""
    assert set(got) == set(want), (what, sorted(set(got) ^ set(want))[:8])
    scale = sum(float(t.double().square().sum()) for t in want.values() if t is not None) ** 0.5
    for name, tensor in want.items():
        assert (got[name] is None) == (tensor is None), (what, name)
        if tensor is not None:
            error = float((got[name] - tensor).norm())
            assert error <= limit * scale, (what, name, error, scale)


def merged(
    ranks,
    key,
    step = None,
):
    """The stages' disjoint parameters as one dict."""
    out = {}
    for res in ranks:
        part = res[key] if step is None else res[key][step]
        assert not set(out) & set(part), sorted(set(out) & set(part))[:4]
        out.update(part)
    return out


def same_training(
    ranks,
    one,
    limit = 2e-5,
    loss = 1e-5,
):
    import pytest

    assert one["loss"]
    for res in ranks:
        assert res["loss"] == pytest.approx(one["loss"], abs = loss)
        # The last stage sends no logits: evaluation returns the loss alone.
        for key in set(res["evals"]) & set(one["evals"]):
            assert res["evals"][key] == pytest.approx(one["evals"][key], abs = 10 * loss), key
        assert ("eval_loss" in res["evals"]) == ("eval_loss" in one["evals"])
    assert one["grads"]
    for step, want in one["grads"].items():
        close(merged(ranks, "grads", step), want, limit, f"gradients of step {step}")
    close(merged(ranks, "weights"), one["weights"], limit, "weights")
