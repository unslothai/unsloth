# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend under torchrun: two gloo ranks of DDP LoRA SFT train the same model as one process.

One process at per-device batch 2 with gradient_accumulation_steps = 2 and two DDP ranks at batch 2 sum the same
two micro-batches in the same order, so their losses, grad norms and trained LoRA weights must agree; rows of
different lengths also check that the ranks' losses are weighted by token count, against one batch of 4. A checkpoint
written during the DDP run (adapter, optimizer, one RNG file per rank) resumes to the same weights under torchrun
and in one process. UNSLOTH_PARALLEL=auto resolves to DDP on CPU ranks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_TRAIN = r"""
import json, os, sys
import torch
model_dir, out_dir, ga, resume, result_file = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
batch = int(sys.argv[6])
import unsloth
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 32, dtype = torch.float32,
                                               load_in_4bit = False, load_in_16bit = False)
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 3407,
                                         target_modules = ["q_proj", "v_proj", "down_proj"],
                                         use_gradient_checkpointing = False)
g = torch.Generator().manual_seed(0)
# Rows of different lengths: ranks see different token counts, so the loss must be weighted by tokens.
rows = [{"input_ids": torch.randint(3, 256, (int(torch.randint(4, 33, (1,), generator = g)),), generator = g).tolist()}
        for _ in range(32)]
args = SFTConfig(output_dir = out_dir, per_device_train_batch_size = batch, gradient_accumulation_steps = ga,
                 max_steps = 4, learning_rate = 1e-3, logging_steps = 1, report_to = "none",
                 save_strategy = "steps", save_steps = 2, seed = 3407, data_seed = 3407,
                 dataloader_num_workers = 0, lr_scheduler_type = "constant", warmup_steps = 0,
                 max_length = 32, optim = "adamw_torch", ddp_backend = "gloo" if world > 1 else None)
trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_list(rows), args = args)
trainer.train(resume_from_checkpoint = resume if resume != "-" else None)
hist = [h for h in trainer.state.log_history if "loss" in h]
weights = sum(float(p.detach().double().pow(2).sum()) for p in model.parameters() if p.requires_grad)
result = {"device_type": unsloth.DEVICE_TYPE, "losses": [h["loss"] for h in hist],
          "grad_norms": [h["grad_norm"] for h in hist], "weights": weights,
          "wrapper": type(trainer.model_wrapped).__name__, "world": world}
if world > 1:
    import torch.distributed as dist
    result["backend"] = dist.get_backend()
    gathered = [None] * world
    dist.all_gather_object(gathered, weights)
    result["rank_weights"] = gathered
if rank == 0:
    with open(result_file, "w") as f:
        json.dump(result, f)
if world > 1:
    dist.barrier()  # rank 0 has written the result before any rank starts tearing down
    dist.destroy_process_group()
sys.stdout.flush()
sys.stderr.flush()
# The run is done and its result is on disk. Interpreter teardown can still hit std::terminate on a joinable C++
# thread ("terminate called without an active exception", exit -6) even after destroy_process_group (#17244, the
# TP gloo suite), which failed this test once its training had finished: skip teardown.
os._exit(0)
"""


def _tiny_llama(path):
    pytest.importorskip("transformers")
    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    cfg = LlamaConfig(
        vocab_size = 256,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 128,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(path)
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    )
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tok, unk_token = "t0", pad_token = "t1", eos_token = "t2"
    ).save_pretrained(path)
    return str(path)


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _train(
    tmp_path,
    model_dir,
    out_dir,
    *,
    ranks,
    ga,
    batch = 2,
    resume = "-",
    extra_env = None,
):
    script = tmp_path / "train_ddp_cpu.py"
    script.write_text(_TRAIN)
    result_file = (
        tmp_path / f"result_{ranks}_{ga}_{batch}_{Path(resume).name}_{len(extra_env or {})}.json"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_FORCE_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK",
            "UNSLOTH_PARALLEL",
            "UNSLOTH_FSDP2",
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        )
    }
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "UNSLOTH_FORCE_GPU_PATH": "1",
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "UNSLOTH_CPU_COMPILE": "0",
        }
    )
    env.update(extra_env or {})
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    args = [
        str(script),
        model_dir,
        str(out_dir),
        str(ga),
        str(resume),
        str(result_file),
        str(batch),
    ]
    if ranks > 1:
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(ranks),
            "--master_addr",
            "127.0.0.1",
            "--master_port",
            str(_free_port()),
            *args,
        ]
    else:
        command = [sys.executable, *args]
    out = subprocess.run(command, capture_output = True, text = True, env = env, timeout = 1200)
    if out.returncode != 0 or not result_file.exists():
        pytest.fail(out.stdout[-3000:] + out.stderr[-6000:])
    return json.loads(result_file.read_text()), out.stdout + out.stderr


def _zoo_cpu_backend():
    try:
        from unsloth_zoo.cpu import loader  # noqa: F401
    except Exception:
        return False
    return True


def _close(
    a,
    b,
    rel = 1e-6,
):
    assert len(a) == len(b), (a, b)
    for x, y in zip(a, b):
        assert x == pytest.approx(y, rel = rel, abs = 1e-9), (a, b)


@pytest.mark.skipif(not _zoo_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
@pytest.mark.skipif(sys.platform == "win32", reason = "torchrun gloo on Windows is not covered here")
@pytest.mark.slow  # several torchrun launches: minutes on a loaded CPU
@pytest.mark.timeout(900)
@pytest.mark.xdist_group("cpu_ddp_gloo")
def test_cpu_ddp_gloo_matches_one_process_and_resumes(tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "torch.distributed without gloo")
    model_dir = _tiny_llama(tmp_path / "llama")

    one, _ = _train(tmp_path, model_dir, tmp_path / "one", ranks = 1, ga = 2)
    if one["device_type"] != "cpu":
        pytest.skip(reason = f"this host does not select the CPU backend ({one['device_type']})")
    ddp, _ = _train(tmp_path, model_dir, tmp_path / "ddp", ranks = 2, ga = 1)
    whole, _ = _train(tmp_path, model_dir, tmp_path / "whole", ranks = 1, ga = 1, batch = 4)

    assert ddp["world"] == 2 and ddp["backend"] == "gloo", ddp
    assert ddp["wrapper"] == "DistributedDataParallel", ddp
    assert len(ddp["losses"]) == 4
    # Same two micro-batches summed in the same order: equal to fp32 rounding.
    _close(ddp["losses"], one["losses"])
    _close(ddp["grad_norms"], one["grad_norms"], rel = 1e-5)
    assert ddp["weights"] == pytest.approx(one["weights"], rel = 1e-6)
    assert ddp["rank_weights"][0] == ddp["rank_weights"][1], ddp
    # One batch of 4 holding the same rows: the first step sees the same weights, so only the summation order
    # differs. A per-rank (or per micro-batch) mean would weight the ranks' rows wrongly here.
    assert ddp["losses"][0] == pytest.approx(whole["losses"][0], rel = 1e-5), (ddp, whole)
    assert ddp["grad_norms"][0] == pytest.approx(whole["grad_norms"][0], rel = 1e-3), (ddp, whole)

    checkpoint = tmp_path / "ddp" / "checkpoint-2"
    saved = {p.name for p in checkpoint.iterdir()}
    assert {
        "adapter_model.safetensors",
        "optimizer.pt",
        "rng_state_0.pth",
        "rng_state_1.pth",
    } <= saved, saved

    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        # transformers 4.x loads the optimizer with map_location = the CPU rank's device (cpu:0), which torch.load rejects.
        pytest.skip(
            reason = "transformers 4.x cannot reload a CPU DDP optimizer checkpoint (map_location cpu:0)"
        )
    # Resume the DDP checkpoint under torchrun, and in one process with the same global batch.
    resumed, _ = _train(tmp_path, model_dir, tmp_path / "ddp", ranks = 2, ga = 1, resume = checkpoint)
    _close(resumed["losses"][2:], ddp["losses"][2:])
    assert resumed["weights"] == pytest.approx(ddp["weights"], rel = 1e-6)
    resumed_one, _ = _train(tmp_path, model_dir, tmp_path / "ddp", ranks = 1, ga = 2, resume = checkpoint)
    _close(resumed_one["losses"][2:], ddp["losses"][2:])
    assert resumed_one["weights"] == pytest.approx(ddp["weights"], rel = 1e-6)


@pytest.mark.skipif(not _zoo_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
@pytest.mark.skipif(sys.platform == "win32", reason = "torchrun gloo on Windows is not covered here")
@pytest.mark.slow  # several torchrun launches: minutes on a loaded CPU
@pytest.mark.timeout(900)
@pytest.mark.xdist_group("cpu_ddp_gloo")
def test_cpu_parallel_auto_resolves_to_ddp(tmp_path):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "torch.distributed without gloo")
    model_dir = _tiny_llama(tmp_path / "llama")
    ddp, log = _train(
        tmp_path,
        model_dir,
        tmp_path / "auto",
        ranks = 2,
        ga = 1,
        extra_env = {"UNSLOTH_PARALLEL": "auto"},
    )
    if ddp["device_type"] != "cpu":
        pytest.skip(reason = f"this host does not select the CPU backend ({ddp['device_type']})")
    assert ddp["wrapper"] == "DistributedDataParallel", ddp
    assert "UNSLOTH_PARALLEL=auto picked DDP" in log, log[-3000:]
    assert ddp["rank_weights"][0] == ddp["rank_weights"][1], ddp
