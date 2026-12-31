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
import transformers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ep_layout_runs import _same_adapter  # noqa: E402
from _rendezvous_port import free_port  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
from pathlib import Path

out, root, name, accumulate, resume = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
full = sys.argv[6] == "full"
recompute = sys.argv[6].startswith("recompute")
import unsloth
from unsloth import FastModel
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import torch.distributed as dist
import transformers
import trl
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback

rank = int(os.environ.get("RANK", "0"))
model, tok = FastModel.from_pretrained(
    str(out / ("tied" if full else "fixture")), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
    full_finetuning = full,
    use_gradient_checkpointing = recompute, local_files_only = True,
)
model = model if full else FastModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0, use_gradient_checkpointing = recompute,
    **(
        dict(target_modules = ["q_proj", "v_proj"], target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
        if int(transformers.__version__.split(".")[0]) >= 5  # fused expert stacks; one module per expert before
        else dict(target_modules = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"])
    ),
)
kinds, seen = {}, {}


class Look(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step == args.max_steps - 1:
            for n, p in model.named_parameters():
                if p.requires_grad:
                    where = "experts" if ".experts." in n else "rest"
                    kinds.setdefault(where, set()).add(type(p).__name__ + ("/own" if hasattr(p, "_unsloth_ep") else ""))
                    seen[n] = list(p.shape)


rows = [dict(input_ids = [1] + [(7 * i + (3 + i % 5) * j) % 120 + 4 for j in range(11)]) for i in range(48)]
trainer = trl.SFTTrainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), callbacks = [Look()],
    args = trl.SFTConfig(
        output_dir = str(out / name), use_cpu = True, bf16 = False, fp16 = False, optim = sys.argv[7].split(":")[0],
        optim_args = sys.argv[7].partition(":")[2] or None, max_steps = 4,
        per_device_train_batch_size = 2, gradient_accumulation_steps = accumulate, max_length = 64,
        dataset_num_proc = 1, learning_rate = 1e-3 if full else 1e-2, report_to = "none", logging_steps = 1, disable_tqdm = True,
        save_strategy = "no" if resume != "-" else "steps", save_steps = 2, gradient_checkpointing = False, seed = 425,
    ),
)
trainer.train(resume_from_checkpoint = None if resume == "-" else resume)
trainer.save_model(str(out / f"{name}_adapter"))
if rank == 0:
    from unsloth.models import ep_native
    logs = [h for h in trainer.state.log_history if "loss" in h]
    (out / f"{name}.json").write_text(json.dumps(dict(
        loss = [float(h["loss"]) for h in logs], norm = [float(h["grad_norm"]) for h in logs],
        kinds = {k: sorted(v) for k, v in kinds.items()}, shapes = seen, kept = ep_native.EP_KEPT_STATS,
        optim = type(getattr(trainer.optimizer, "optimizer", trainer.optimizer)).__name__.lower(),
    )))
if dist.is_initialized():
    dist.barrier()  # rank 0 hosts the store the other ranks still read after a save
    dist.destroy_process_group()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)  # a gloo thread that outlives its group aborts a normal exit: "terminate called without an active exception"
"""


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    tokenizers = pytest.importorskip("tokenizers")

    out = tmp_path_factory.mktemp("ep_x_fsdp2")
    torch.manual_seed(190)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 24,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        decoder_sparse_step = 1,
        mlp_only_layers = [],
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        tie_word_embeddings = False,
    )
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(out / "fixture")
    config.tie_word_embeddings = True
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(out / "tied")
    words = {f"t{i}": i for i in range(128)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "t3"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        unk_token = "t3",
        pad_token = "t0",
        eos_token = "t2",
        bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    )
    for name in ("fixture", "tied"):
        tokenizer.save_pretrained(out / name)
    (out / "probe.py").write_text(_PROBE)
    return out


def _run(
    out,
    name,
    world,
    layout = None,
    accumulate = 1,
    resume = "-",
    mode = "plain",
    optim = "adamw_torch",
    dcp = False,
):
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        OMP_NUM_THREADS = "1",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(out / f"cc_{name}"),
    )
    if mode == "recompute, rows kept":
        env["UNSLOTH_EP_KEEP_ROWS"] = "1"
    if dcp:
        env["UNSLOTH_FSDP2_DCP_OPTIM"] = "1"
    if layout:
        env["UNSLOTH_PARALLEL"] = layout
    if world > 1:
        env.update(
            WORLD_SIZE = str(world),
            LOCAL_WORLD_SIZE = str(world),
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
        )
    procs, logs = [], []
    for rank in range(world):
        logs.append(open(out / f"{name}.{rank}.log", "w+"))
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "probe.py",
                    str(out),
                    str(_ROOT),
                    name,
                    str(accumulate),
                    str(resume),
                    mode,
                    optim,
                ],
                env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)) if world > 1 else env,
                stdout = logs[-1],
                stderr = subprocess.STDOUT,
                cwd = out,
            )
        )
    deadline = time.monotonic() + 900
    try:
        while time.monotonic() < deadline:
            codes = [p.poll() for p in procs]
            if None not in codes or any(codes):  # the first failure ends the others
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
            text += log.read()[-4000:]
            log.close()
    codes = [p.returncode for p in procs]
    assert not any(codes), f"exit codes {codes}\n{text}"
    return json.loads((out / f"{name}.json").read_text())


@pytest.fixture(scope = "module")
def one(work):
    return _run(work, "one2", 1, accumulate = 2)


@pytest.fixture(scope = "module")
def both(work):
    return _run(work, "both", 2, "ep=2,fsdp=1")


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_matches_one_process(work, one, both):
    assert both["kinds"] == {"experts": ["Parameter/own"], "rest": ["DTensor"]}
    split = [n for n in one["shapes"] if both["shapes"].get(n) != one["shapes"][n]]
    assert split and all(".experts." in n for n in split)
    assert both["loss"] == pytest.approx(one["loss"], abs = 2e-4)
    assert both["norm"] == pytest.approx(one["norm"], rel = 1e-3)
    _same_adapter(work, "one2", "both")


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize(
    "name, world, layout, accumulate",
    [
        ("same", 2, "ep=2,fsdp=1", 1),
        ("ep_alone", 2, "ep=2", 1),
        ("fsdp_alone", 2, "fsdp=1", 1),
        ("one_process", 1, None, 2),
    ],
)
def test_checkpoint_resumes_on_other_layouts(work, one, both, name, world, layout, accumulate):
    resumed = _run(work, name, world, layout, accumulate, resume = work / "both" / "checkpoint-2")
    assert resumed["loss"][-2:] == pytest.approx(one["loss"][-2:], abs = 2e-4)
    _same_adapter(work, "one2", name)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.skipif(
    int(transformers.__version__.split(".")[0]) < 5,
    reason = "expert parallel keeps rows for fused expert stacks (transformers >= 5)",
)
def test_rows_kept_for_the_recompute_change_nothing(work):
    sent = _run(work, "sent", 2, "ep=2,fsdp=1", mode = "recompute")
    kept = _run(work, "kept", 2, "ep=2,fsdp=1", mode = "recompute, rows kept")
    assert sent["kept"] == {"kept": 0, "reused": 0}
    assert kept["kept"]["kept"] == kept["kept"]["reused"] > 0, kept["kept"]
    assert kept["loss"] == sent["loss"] and kept["norm"] == sent["norm"]
    _same_adapter(work, "sent", "kept", 1e-7)


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_replica_groups(work):
    reference = _run(work, "one4", 1, accumulate = 4)
    replicas = _run(work, "replicas", 4, "ep=2,fsdp=1")
    assert replicas["kinds"] == {"experts": ["Parameter/own"], "rest": ["DTensor"]}
    assert replicas["loss"] == pytest.approx(reference["loss"], abs = 2e-4)
    _same_adapter(work, "one4", "replicas")


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize("optim", ["muon", "adafactor"])
def test_optimizers_that_read_the_whole_weight(work, optim):
    reference = _run(work, f"one_{optim}", 1, accumulate = 2, optim = optim)
    run = _run(work, f"both_{optim}", 2, "ep=2,fsdp=1", optim = optim)
    assert optim in reference["optim"] and optim in run["optim"], (reference["optim"], run["optim"])
    assert run["loss"] == pytest.approx(reference["loss"], abs = 2e-4)
    _same_adapter(work, f"one_{optim}", f"both_{optim}")
    resumed = _run(
        work,
        f"again_{optim}",
        2,
        "ep=2,fsdp=1",
        optim = optim,
        resume = work / f"both_{optim}" / "checkpoint-2",
    )
    assert resumed["loss"][-2:] == pytest.approx(run["loss"][-2:], abs = 2e-4)
    _same_adapter(work, f"both_{optim}", f"again_{optim}")


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_fsdp2_alone_resumes_its_sharded_optimizer(work):
    saved = _run(work, "dcp", 2, "fsdp=1", dcp = True)
    checkpoint = work / "dcp" / "checkpoint-2"
    assert list(checkpoint.rglob(".metadata")) and not (checkpoint / "optimizer.pt").exists()
    resumed = _run(work, "again_dcp", 2, "fsdp=1", dcp = True, resume = checkpoint)
    assert resumed["loss"][-2:] == pytest.approx(saved["loss"][-2:], abs = 2e-4)
    _same_adapter(work, "dcp", "again_dcp")


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
def test_full_finetune_with_tied_embeddings(work):
    reference = _run(work, "one_full", 1, accumulate = 2, mode = "full")
    run = _run(work, "both_full", 2, "ep=2,fsdp=1", mode = "full")
    assert run["kinds"] == {"experts": ["Parameter/own"], "rest": ["DTensor"]}
    assert run["loss"] == pytest.approx(reference["loss"], abs = 2e-4)
    _same_adapter(work, "one_full", "both_full", file = "model.safetensors")
    resumed = _run(
        work,
        "again_full",
        2,
        "ep=2,fsdp=1",
        mode = "full",
        resume = work / "both_full" / "checkpoint-2",
    )
    assert resumed["loss"][-2:] == pytest.approx(run["loss"][-2:], abs = 2e-4)
    _same_adapter(work, "both_full", "again_full", file = "model.safetensors")


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS")
@pytest.mark.parametrize("before, after", [(32, 4), (4, 32)])
def test_resume_with_other_embedding_bits(work, before, after):
    optim = "adamw_4bit_unsloth:embedding_bits="
    name = f"embedding_{before}"
    saved = _run(work, name, 2, "ep=2,fsdp=1", mode = "full", optim = f"{optim}{before}")
    resumed = _run(
        work,
        f"{name}_to_{after}",
        2,
        "ep=2,fsdp=1",
        mode = "full",
        optim = f"{optim}{after}",
        resume = work / name / "checkpoint-2",
    )
    assert resumed["loss"][-2:] == pytest.approx(saved["loss"][-2:], abs = 1e-3)
    _same_adapter(work, name, f"{name}_to_{after}", file = "model.safetensors")


def test_own_quantized_experts_keep_their_scales():
    torch = pytest.importorskip("torch")
    from unsloth.models import fsdp2_qlora

    mine, shared = torch.nn.Parameter(torch.zeros(4)), torch.nn.Parameter(torch.zeros(4))
    mine._unsloth_ep = ("4bit", 4, 2)
    assert fsdp2_qlora._own_experts(mine) and not fsdp2_qlora._own_experts(shared)


def test_own_experts_do_not_decide_the_dtype_of_the_fsdp2_shards(monkeypatch):
    torch = pytest.importorskip("torch")
    from unsloth.models import fsdp2_native

    monkeypatch.setattr(fsdp2_native, "_fsdp2_checks_frozen_dtypes", lambda: True)
    model = torch.nn.ModuleDict(
        {k: torch.nn.Linear(4, 4, bias = False) for k in ("expert", "base", "lora")}
    )
    model.requires_grad_(False)
    model["expert"].to(torch.bfloat16)
    model["base"].to(torch.bfloat16)
    model["lora"].requires_grad_(True)
    model.__dict__["_unsloth_ep"] = object()
    model["expert"].weight._unsloth_ep = ("stack", 4, 2)
    ignored, upcast = fsdp2_native._unify_dtypes(model, [model], torch.bfloat16, can_ignore = False)
    assert not ignored and upcast == 1
    assert model["expert"].weight.dtype == torch.bfloat16
    assert model["base"].weight.dtype == torch.float32


def test_a_third_axis_stays_refused():
    from unsloth import parallel_env
    with pytest.raises((ValueError, NotImplementedError), match = "ep"):
        parallel_env.translate(
            parallel_env.parse_parallel_spec("ep=2,fsdp=1,pp=2"), {"WORLD_SIZE": "4"}
        )
