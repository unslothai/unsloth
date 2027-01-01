# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from _rendezvous_port import free_port

_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS"
)

_PROBE = r"""
import json, os, sys
from pathlib import Path

out, root, name, accumulate, resume, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
fixture = sys.argv[7]
import unsloth
from unsloth import FastModel
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import trl
from datasets import Dataset
from transformers import TrainerCallback

rank = int(os.environ.get("RANK", "0"))
from unsloth.models import tp_env
if "loaded" in mode:  # the GPU loaders' wrappers: experts are cut while they load, the rest at get_peft_model
    FastModel.from_pretrained = tp_env.tensor_parallel_env_load(FastModel.from_pretrained)
    FastModel.get_peft_model = tp_env.tensor_parallel_env_peft(FastModel.get_peft_model)
asked, low = {}, next((kind for kind in ("fp8_lora", "fp8", "int8") if kind in mode), None)
if low:
    sys.path.insert(0, os.path.join(root, "tests"))
    import _low_precision_on_cpu
    FastModel.from_pretrained, asked = _low_precision_on_cpu.loader(FastModel.from_pretrained, low)
    FastModel.get_peft_model = tp_env.tensor_parallel_env_peft(FastModel.get_peft_model)
if "gguf" in mode:
    asked = dict(gguf_file = "model.gguf", gguf_packed = True)
model, tok = FastModel.from_pretrained(
    str(out / fixture), max_seq_length = 64, dtype = torch.bfloat16 if "bf16" in mode else torch.float32, load_in_4bit = "qlora" in mode,
    use_gradient_checkpointing = "gc" in mode, local_files_only = True, **asked,
)
from unsloth.models.tp_native import _holds_unapplied_shards
cut = bool(_holds_unapplied_shards(model))  # only this rank's experts were read
model = FastModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0.1 if "dropout" in mode else 0, random_state = 0, use_gradient_checkpointing = "gc" in mode,
    target_modules = ["q_proj", "v_proj"] + ([] if "attention" in mode else ["gate_proj", "up_proj", "down_proj"]),
    **(dict(lora_dtype = "bfloat16") if "bf16" in mode else {}),
    **(dict(target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]) if "experts" in mode else {}),
)
from unsloth.models.ep_native import is_expert_parallel
from unsloth.models.tp_native import is_tensor_parallel
wrapped = [bool(is_tensor_parallel(model)), bool(is_expert_parallel(model))]  # a CPU load leaves both to the Trainer
tokens = set()
if "loaded" in mode:
    layers = [m for n, m in model.named_modules() if n.endswith(".layers.0")]
    layers[0].register_forward_pre_hook(lambda m, a: tokens.add(a[0].shape[1]))
if "tower" in mode and resume == "-":  # as after a run on images; a resumed run may only read it from the checkpoint
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "vision" in n and "lora_B" in n:
                p.fill_(0.25)
seen, frozen, sums = {}, {}, []
last = [m for n, m in model.named_modules() if n.endswith("model.norm")]
if last:
    last[0].register_forward_pre_hook(lambda m, a: sums.append(a[0].detach().double().abs().sum().item()))


clipped, grown = {}, []


class Look(TrainerCallback):
    def on_optimizer_step(self, args, state, control, **kwargs):
        for n, p in model.named_parameters():
            if n in clipped:
                grown.append(float(p.grad.float().norm()) / clipped[n])

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        clipped.clear()
        for n, p in model.named_parameters() if "bf16" in mode else ():
            if hasattr(p, "_unsloth_ep") and p.grad is not None and p.grad.any():
                clipped[n] = float(p.grad.float().norm())
        if state.global_step == args.max_steps - 1:
            for n, p in model.named_parameters():
                if hasattr(p, "_unsloth_ep"):
                    (seen if p.requires_grad else frozen)[n] = list(p.shape)


rows = [dict(input_ids = [1] + [(7 * i + (3 + i % 5) * j) % 120 + 4 for j in range(11)]) for i in range(48)]
trainer = trl.SFTTrainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), callbacks = [Look()],
    args = trl.SFTConfig(
        output_dir = str(out / name), use_cpu = True, bf16 = "bf16" in mode, fp16 = False, optim = "adamw_torch", max_steps = 4,
        per_device_train_batch_size = 2, gradient_accumulation_steps = accumulate, max_length = 64,
        dataset_num_proc = 1, learning_rate = 1e-2 if fixture == "qwen3_moe" and "qlora" not in mode else 1e-3, report_to = "none", logging_steps = 1, disable_tqdm = True,
        max_grad_norm = 0.0 if "noclip" in mode else 1.0,
        adam_epsilon = 1e-4 if "fp32" in mode or "fp8" in mode else 1e-8,  # 1e-8 blows rounding of near-zero gradients up to full steps
        save_strategy = "no" if resume != "-" else "steps", save_steps = 2, seed = 425,
        **(dict(router_aux_loss_coef = None if fixture == "gemma4" or "noaux" in mode else 0.05) if hasattr(trl.SFTConfig, "router_aux_loss_coef") else {}),
    ),
)
if "noclip" in mode and hasattr(trainer, "_get_grad_norm"):
    # Transformers 5 still asks accelerate for the norm it logs, which syncs the gradients on the way.
    trainer._get_grad_norm = lambda *args, **kwargs: 0.0
if "auto" in mode:  # UNSLOTH_EP_KEEP_ROWS unset, on a GPU with 64 GiB free
    from types import SimpleNamespace
    from unsloth.models import ep_native
    room = ep_native._room_for_rows
    ep_native._room_for_rows = lambda shard, x: room(shard, SimpleNamespace(
        device = SimpleNamespace(type = "cuda"), shape = x.shape, element_size = x.element_size))
    torch.cuda.max_memory_allocated = torch.cuda.memory_reserved = lambda device: 0
    torch.cuda.mem_get_info = lambda device: (64 << 30, 64 << 30)
kind, low = low, _low_precision_on_cpu.before_training(model, low) if low else 0  # layers that hold the format
trainer.train(resume_from_checkpoint = None if resume == "-" else resume)
trainer.save_model(str(out / f"{name}_adapter"))
if "vocab" in mode:
    model.save_pretrained(str(out / f"{name}_embeddings"), save_embedding_layers = True)
if "merged" in mode:
    model.save_pretrained_merged(str(out / f"{name}_merged"), tok, save_method = "merged_16bit")
    trainer.save_model(str(out / f"{name}_after_adapter"))  # every process holds its own experts again
logits = []
if "logits" in mode:  # the trained model's, and in one process also those of the adapters named in TEST_ADAPTERS
    ids = torch.tensor([[1] + [(5 * i + (2 + i % 7) * j) % 120 + 4 for j in range(15)] for i in range(4)])

    def answer(m):
        with torch.no_grad():
            return m.eval()(input_ids = ids).logits.float().cpu()

    torch.save(answer(model), out / f"{name}.{rank}.logits.pt")
    for other in filter(None, os.environ.get("TEST_ADAPTERS", "").split(";")):
        saved, _ = FastModel.from_pretrained(
            str(out / f"{other}_adapter"), max_seq_length = 64, dtype = torch.float32, load_in_4bit = "qlora" in mode,
            use_gradient_checkpointing = False, local_files_only = True,
        )
        mine = answer(saved)
        with saved.disable_adapter():
            base = answer(saved)
        for f in sorted(out.glob(f"{other}.*.logits.pt")):
            logits.append([other, float((torch.load(f) - mine).abs().max()), float((mine - base).abs().max())])
from unsloth.models import ep_native
stage = trainer.__dict__.get("_unsloth_pipeline_parallel")
(out / f"{name}.{rank}.json").write_text(json.dumps(dict(
    trained = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}), grown = grown, cut = cut, wrapped = wrapped, sums = sums, tokens = sorted(tokens), logits = logits,
    low = low, low_calls = _low_precision_on_cpu.CALLS[kind] if kind else 0,
    packed = sum(type(m).__name__ == "UnslothGGUFLinear" for m in model.modules()),
    fsdp = any(type(m).__name__.startswith("FSDP") for m in trainer.model_wrapped.modules()),
    loss = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h],
    norm = [float(h.get("grad_norm") or 0.0) for h in trainer.state.log_history if "loss" in h],
    kept = ep_native.EP_KEPT_STATS, experts = seen, frozen = frozen, stages = getattr(stage, "num_stages", 1), aux = bool(getattr(trainer, "aux_loss_enabled", False)),
    layers = sorted({n.split(".layers.")[1].split(".")[0] for n in seen}),
)))
if torch.distributed.is_initialized():
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)  # a gloo thread that outlives its group aborts a normal exit: "terminate called without an active exception"
"""


def _fused_experts():
    import transformers
    return int(transformers.__version__.split(".")[0]) >= 5


def _needs_fused_experts():
    if not _fused_experts():
        pytest.skip("fused expert stacks (transformers >= 5)")


def _router_loss():
    """An older TRL cannot switch the router loss on and trains without it."""
    import trl
    return hasattr(trl.SFTConfig, "router_aux_loss_coef")


def _wrapper_fixture(
    out,
    family,
    wide = False,
):
    """wide: half of each projection stays whole 4-bit blocks for two-rank TP; four ranks get two experts each."""
    transformers = pytest.importorskip("transformers")
    name = {"qwen4_moe": "Qwen4MoeConfig", "qwen4_exp": "Qwen4ExpConfig"}.get(family)
    if name is not None and not hasattr(transformers, name):
        pytest.skip(f"this transformers has no {name}")
    _needs_fused_experts()
    if (out / family / "config.json").exists():
        return
    import torch
    import transformers

    torch.manual_seed(191)
    if family == "gemma4":
        if not hasattr(transformers, "Gemma4Config"):
            pytest.skip("Gemma 4 needs a newer transformers")
        text = transformers.Gemma4TextConfig(
            vocab_size = 512,
            hidden_size = 64,
            intermediate_size = 128 if wide else 96,
            num_hidden_layers = 4,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 32 if wide else 16,
            enable_moe_block = True,
            num_experts = 8 if wide else 4,
            top_k_experts = 2,
            moe_intermediate_size = 256,
            layer_types = ["sliding_attention", "full_attention"] * 2,
            sliding_window = 16,
            hidden_size_per_layer_input = 0,
            num_kv_shared_layers = 0,
            pad_token_id = 0,
            bos_token_id = 1,
            eos_token_id = 2,
        )
        vision = dict(
            hidden_size = 32,
            intermediate_size = 48,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            head_dim = 16,
        )
        config = transformers.Gemma4Config(
            text_config = text.to_dict(),
            vision_config = vision,
            audio_config = None,
            image_token_id = 508,
            video_token_id = 509,
            boi_token_id = 510,
            eoi_token_id = 511,
        )
        model = transformers.Gemma4ForConditionalGeneration(config)
    else:
        import test_pp_mm_moe_aux_gloo as wrappers
        text, extra = wrappers.TEXT, wrappers.QWEN4EXP
        try:
            wrappers.TEXT = dict(text, vocab_size = 512, moe_intermediate_size = 256)
            if wide:
                wrappers.TEXT.update(
                    head_dim = 32, linear_value_head_dim = 32, shared_expert_intermediate_size = 128
                )
                wrappers.QWEN4EXP = dict(extra, indexer_head_dim = 32)
            model = wrappers.build(family, aux = False, coef = 0.05)
        finally:
            wrappers.TEXT, wrappers.QWEN4EXP = text, extra
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("gate.weight", "router.weight", "router.proj.weight")):
                p.normal_(0.0, 0.5)  # routes to every expert
    model.save_pretrained(out / family)
    _tokenizer(out / family, 512)


def _tokenizer(path, size):
    import tokenizers
    import transformers

    words = {f"t{i}": i for i in range(size)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "t3"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        unk_token = "t3",
        pad_token = "t0",
        eos_token = "t2",
        bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(path)


def _run(
    out,
    name,
    world,
    layout = None,
    accumulate = 1,
    resume = "-",
    mode = "plain",
    family = "qwen3_moe",
):
    """Every rank's record, rank 0 first; a run of this name is reused."""
    if not (out / f"{name}.0.json").exists():
        args = [name, str(accumulate), str(resume), mode, family]
        codes, text = _launch(out, name, world, layout, args)
        if any(codes) and "EADDRINUSE" in text:  # another process took the free port first
            codes, text = _launch(out, name, world, layout, args)
        assert not any(codes), f"exit codes {codes}\n{text}"
    return [json.loads((out / f"{name}.{rank}.json").read_text()) for rank in range(world)]


def _launch(out, name, world, layout, args):
    """(exit codes, end of logs) per rank; the first failure ends the others."""
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_CPU_LOAD_IN_4BIT = "1",
        HF_HUB_OFFLINE = "1",
        OMP_NUM_THREADS = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(out / f"cc_{name}"),
    )
    if "keep" in args[3]:
        env["UNSLOTH_EP_KEEP_ROWS"] = "1"
    # A CPU without bfloat16 loads float32 otherwise; Unsloth reads this once, while it is imported.
    if any(name in args[3] for name in ("bf16", "fp8", "int8")):
        env["UNSLOTH_CPU_BF16"] = "1"
    if "fp32" in args[3]:  # 4-bit experts compute in bfloat16 otherwise
        env["UNSLOTH_CPU_BF16"] = "0"
    if "vocab" in args[3]:
        env["UNSLOTH_TP_VOCAB_PARALLEL"] = "1"
    if layout:
        env["UNSLOTH_PARALLEL"] = layout
    if world > 1:
        env.update(
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
        )
    logs = [open(out / f"{name}.{rank}.log", "w+") for rank in range(world)]
    procs = [
        subprocess.Popen(
            [sys.executable, "probe.py", str(out), str(_ROOT), *args],
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)) if world > 1 else env,
            stdout = logs[rank],
            stderr = subprocess.STDOUT,
            cwd = out,
        )
        for rank in range(world)
    ]
    deadline = time.monotonic() + 900
    try:
        while time.monotonic() < deadline:
            codes = [p.poll() for p in procs]
            if None not in codes or any(codes):
                break
            time.sleep(0.2)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        text = ""
        for log in logs:
            log.seek(0)
            text += log.read()[-3000:]
            log.close()
    return [p.returncode for p in procs], text


def _same_adapter(
    out,
    a,
    b,
    limit = 1e-3,
    file = "adapter_model.safetensors",
):
    """`limit` bounds the whole adapter, not one element: rounding-noise gradients still get full Adam steps."""
    from safetensors.torch import load_file

    x, y = (load_file(out / f"{n}_adapter" / file) for n in (a, b))
    assert x.keys() == y.keys() and x
    off = norm = 0.0
    for key in x:
        assert x[key].shape == y[key].shape, key
        off += float((x[key] - y[key]).double().square().sum())
        norm += float(x[key].double().square().sum())
    assert off**0.5 < limit * norm**0.5, (a, b, (off / norm) ** 0.5)


def _close_adapter(out, a, b):
    """4-bit AdamW magnifies bfloat16 rounding of near-zero expert gradients, so compare tensor norms."""
    from safetensors.torch import load_file

    x, y = (load_file(out / f"{n}_adapter" / "adapter_model.safetensors") for n in (a, b))
    assert x.keys() == y.keys() and x
    off = {k: float((x[k] - y[k]).norm() / x[k].norm()) for k in x if "lora_B" in k}
    worst = sorted(off.items(), key = lambda i: -i[1])[:3]
    assert all(v < (1e-1 if ".experts." in k else 1e-2) for k, v in off.items()), worst


def kept_rows_change_nothing(work, layout, family):
    """UNSLOTH_EP_KEEP_ROWS with checkpointing: every kept row is used, losses and adapter as without it."""
    _needs_fused_experts()
    sent = _run(work, f"{layout}-gc", 4, layout, mode = "gc", family = family)
    kept = _run(work, f"{layout}-gc-keep", 4, layout, mode = "gc-keep", family = family)
    for a, b in zip(kept, sent):
        assert b["kept"] == {"kept": 0, "reused": 0}
        assert a["kept"]["kept"] == a["kept"]["reused"] > 0, a["kept"]
        assert a["loss"] == b["loss"] and a["norm"] == b["norm"]
    _same_adapter(work, f"{layout}-gc", f"{layout}-gc-keep", 1e-7)
