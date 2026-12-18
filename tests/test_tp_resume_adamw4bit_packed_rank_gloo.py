# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tensor parallel (gloo, 2 CPU ranks) same-layout resume of an AdamW4bit SFT run from its rank files.

The rank file stored the dense float32 export of the 4-bit moments and the same-layout resume quantized them
again, so the resumed optimizer state differed from the one that was saved (new scales) and every rank file
held 8 bytes of moments per trainable element. The rank file now keeps the rank's own 4-bit codes: the
resumed state equals the saved state bit for bit, the next steps match the uninterrupted run exactly, and the
file shrinks. Dense rank files written before still resume, and so does the portable optimizer.pt fallback."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, shutil, sys, warnings
from pathlib import Path

out, root = Path(sys.argv[1]), sys.argv[2]
import unsloth
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu", unsloth.DEVICE_TYPE
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(root)), unsloth.__file__
import torch
import torch.distributed as dist
import tokenizers
import transformers
import trl
from datasets import Dataset
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast, TrainerCallback

assert not torch.cuda.is_available()
from unsloth.models import tp_native

warnings.simplefilter("ignore")
dist.init_process_group("gloo")
rank = dist.get_rank()
fixture = out / "fixture"
if rank == 0:
    torch.manual_seed(190)
    transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size = 4096, hidden_size = 512, intermediate_size = 1536, num_hidden_layers = 2,
        num_attention_heads = 8, num_key_value_heads = 4, max_position_embeddings = 256,
        tie_word_embeddings = False, bos_token_id = 3, eos_token_id = 2, pad_token_id = None,
    )).save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(4096)}, unk_token = "t0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
dist.barrier()


def local(x):
    x = x.to_local() if isinstance(x, DTensor) else x
    return x.detach().cpu().clone() if torch.is_tensor(x) else x


def trial(tag, kind, ckpt = None, legacy = False):
    os.environ["UNSLOTH_TP_VOCAB_PARALLEL"] = "1" if kind == "vocab8" else "0"
    torch.manual_seed(601)
    model, tok = FastLanguageModel.from_pretrained(
        str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
        full_finetuning = kind != "lora", use_gradient_checkpointing = False, local_files_only = True,
    )
    if kind == "lora":
        model = FastLanguageModel.get_peft_model(
            model, r = 64, lora_alpha = 64, lora_dropout = 0.0, random_state = 12,
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = False,
        )
    rows = [dict(input_ids = [3] + [(7 * i + 11 * j) % 4000 + 8 for j in range(20)] + [2]) for i in range(40)]
    args = trl.SFTConfig(
        output_dir = str(out / tag), use_cpu = True, bf16 = False, fp16 = False,
        optim = "adamw_4bit_unsloth", max_steps = 5,
        optim_args = "embedding_bits=8" if kind == "vocab8" else None,
        per_device_train_batch_size = 2, gradient_accumulation_steps = 2, max_length = 64,
        dataset_num_proc = 1, learning_rate = 1e-3, weight_decay = 0.01, report_to = "none", logging_steps = 1,
        save_strategy = "steps" if ckpt is None else "no", save_steps = 2, disable_tqdm = True,
        gradient_checkpointing = False, seed = 425,
    )
    res = {"weights": {}, "loss": []}

    class Rec(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer = None, **kw):
            if ckpt is None:
                return
            inner = getattr(optimizer, "optimizer", optimizer)
            torch.save(
                {n: {k: local(v) for k, v in inner.state[p].items()} for n, p in model.named_parameters()
                 if p.requires_grad},
                out / f"{tag}_loaded{rank}.pt",
            )

        def on_step_end(self, args, state, control, optimizer = None, **kw):
            inner = getattr(optimizer, "optimizer", optimizer)
            trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
            torch.save({n: local(p) for n, p in trained.items()}, out / f"{tag}_w{state.global_step}_{rank}.pt")
            if ckpt is None and state.global_step == 2:
                torch.save(
                    {n: {k: local(v) for k, v in inner.state[p].items()} for n, p in trained.items()},
                    out / f"{tag}_saved{rank}.pt",
                )

        def on_log(self, args, state, control, logs = None, **kw):
            if logs and "loss" in logs:
                res["loss"].append(logs["loss"])

    trainer = trl.SFTTrainer(
        model = model, processing_class = tok, args = args,
        train_dataset = Dataset.from_list(rows), callbacks = [Rec()],
    )
    assert tp_native.is_tensor_parallel(trainer.model)
    pack = getattr(tp_native, "_tp_pack_adam_shards", None)
    if legacy and pack is not None:
        tp_native._tp_pack_adam_shards = lambda *a, **k: None  # the dense rank file an older Unsloth wrote
    try:
        trainer.train(resume_from_checkpoint = str(ckpt) if ckpt else None)
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        if pack is not None:
            tp_native._tp_pack_adam_shards = pack
    dist.barrier()
    return res


results = {}
for kind in ("full", "lora", "vocab8"):
    src = f"{kind}_save"
    results[src] = trial(src, kind)
    ck = out / src / "checkpoint-2"
    f = ck / "unsloth_tp" / f"rank{rank:05d}.pt"
    obj = torch.load(f, map_location = "cpu", weights_only = True)
    results[src]["rank_bytes"] = f.stat().st_size
    results[src]["opt_bytes"] = sum(
        v.numel() * v.element_size() for st in obj["optimizer"]["state"].values() for v in st.values()
        if torch.is_tensor(v)
    )
    results[src]["trainable_bytes"] = sum(v.numel() * v.element_size() for v in obj["trainables"].values())
    results[src]["portable_bytes"] = (ck / "optimizer.pt").stat().st_size if (ck / "optimizer.pt").exists() else 0
    results[kind + "_resume"] = trial(kind + "_resume", kind, ck)
    # A dense rank file (the format every earlier Unsloth wrote) still resumes.
    results[kind + "_legacysave"] = trial(kind + "_legacysave", kind, legacy = True)
    results[kind + "_legacy"] = trial(kind + "_legacy", kind, out / (kind + "_legacysave") / "checkpoint-2")
    # No rank files: the portable optimizer.pt fallback (as for a changed layout).
    port = out / (kind + "_portck")
    if rank == 0:
        shutil.copytree(ck, port)
        shutil.rmtree(port / "unsloth_tp")
    dist.barrier()
    results[kind + "_portable"] = trial(kind + "_portable", kind, port)
(out / f"result{rank}.json").write_text(json.dumps(results))
dist.destroy_process_group()
"""


def _diff(out, a, b, step, rank):
    import torch

    x = torch.load(out / f"{a}_w{step}_{rank}.pt", weights_only = True)
    y = torch.load(out / f"{b}_w{step}_{rank}.pt", weights_only = True)
    assert x.keys() == y.keys()
    return max((x[k].float() - y[k].float()).abs().max().item() for k in x)


def _state_equal(out, saved, loaded, rank):
    import torch

    x = torch.load(out / f"{saved}_saved{rank}.pt", weights_only = True)
    y = torch.load(out / f"{loaded}_loaded{rank}.pt", weights_only = True)
    changed = 0
    for n in x:
        assert x[n].keys() == y[n].keys(), (n, x[n].keys(), y[n].keys())
        changed += sum(not torch.equal(x[n][k], y[n][k]) for k in x[n])
    return changed


def test_tp_adamw4bit_same_layout_resume_keeps_packed_moments(tmp_path):
    pytest.importorskip("trl")
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_CPU_COMPILE = "0",
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_CPU_ADAMW4BIT_NATIVE = "0",
        UNSLOTH_CPU_SR_NATIVE = "0",
        OMP_NUM_THREADS = "1",
        MKL_NUM_THREADS = "1",
        WANDB_DISABLED = "true",
        HF_HUB_OFFLINE = "1",
        ACCELERATE_USE_CPU = "true",
        GLOO_SOCKET_IFNAME = "lo",
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_TP_SIZE = "2",
    )
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT)]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 2400, cwd = tmp_path)
    files = [tmp_path / f"result{rank}.json" for rank in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    failures = []
    for rank, f in enumerate(files):
        res = json.loads(f.read_text())
        for tag, r in res.items():
            assert "error" not in r, (rank, tag, r)
        for kind in ("full", "lora", "vocab8"):
            save = res[f"{kind}_save"]
            summary = {
                "rank_bytes": save["rank_bytes"],
                "opt_bytes": save["opt_bytes"],
                "trainable_bytes": save["trainable_bytes"],
                "portable_bytes": save["portable_bytes"],
                "state_changed": _state_equal(tmp_path, f"{kind}_save", f"{kind}_resume", rank),
                "legacy_state_changed": _state_equal(
                    tmp_path, f"{kind}_legacysave", f"{kind}_legacy", rank
                ),
                "resume_diff": [
                    _diff(tmp_path, f"{kind}_save", f"{kind}_resume", s, rank) for s in (3, 4, 5)
                ],
                "legacy_diff": [
                    _diff(tmp_path, f"{kind}_legacysave", f"{kind}_legacy", s, rank)
                    for s in (3, 4, 5)
                ],
                "portable_diff": [
                    _diff(tmp_path, f"{kind}_save", f"{kind}_portable", s, rank) for s in (3, 4, 5)
                ],
                "loss_save": save["loss"],
                "loss_resume": res[f"{kind}_resume"]["loss"],
            }
            print("SUMMARY", rank, kind, json.dumps(summary), flush = True)
            # Dense rank files and the portable fallback still resume; their moments are requantized (lossy).
            assert max(summary["legacy_diff"] + summary["portable_diff"]) < 1e-3, (
                rank,
                kind,
                summary,
            )
            if summary["state_changed"] or max(summary["resume_diff"]) != 0.0:
                failures.append(
                    (
                        rank,
                        kind,
                        "resume not exact",
                        summary["state_changed"],
                        summary["resume_diff"],
                    )
                )
            # The vocab-parallel head keeps 8-bit moments dense (decoded) in the rank file; the restore
            # must still reproduce them exactly (a negative block peak used to shrink its scale).
            if kind != "vocab8" and summary["opt_bytes"] * 4 > summary["trainable_bytes"] * 2:
                failures.append((rank, kind, "dense moments in rank file", summary["opt_bytes"]))
    assert not failures, failures
