# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Resume is exact: packed DCP keeps 4-bit codes, and the default full optimizer.pt keeps the first-moment scales."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys, warnings
from pathlib import Path

out, root, kind, phase = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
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
from unsloth.models import fsdp2_native

warnings.simplefilter("ignore")
dist.init_process_group("gloo")
rank = dist.get_rank()
fixture = out / f"fixture_{kind}"
if rank == 0 and not fixture.exists():
    torch.manual_seed(7)
    cfg = dict(
        vocab_size = 256, hidden_size = 128 if kind == "moe" else 256, intermediate_size = 512,
        num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32,
        max_position_embeddings = 128, tie_word_embeddings = False,
        pad_token_id = 1, bos_token_id = 0, eos_token_id = 2,
    )
    if kind == "moe":
        m = transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
            **cfg, num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 128,
        ))
    else:
        m = transformers.LlamaForCausalLM(transformers.LlamaConfig(**cfg))
    m.save_pretrained(fixture)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"t0": 0, "t1": 1, "t2": 2, **{f"t{i}": i for i in range(3, 256)}}, unk_token = "t0",
    ))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(fixture)
dist.barrier()

torch.manual_seed(321)
model, tok = FastLanguageModel.from_pretrained(
    str(fixture), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False,
    full_finetuning = kind == "moe", use_gradient_checkpointing = False, local_files_only = True,
)
if kind == "lora":
    model = FastLanguageModel.get_peft_model(
        model, r = 16, lora_alpha = 32, lora_dropout = 0.0, random_state = 12,
        target_modules = ["q_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = False,
    )
rows = [dict(input_ids = [0] + [3 + (i * 7 + j * 13) % 250 for j in range(14)] + [2]) for i in range(64)]
run_dir = out / f"{kind}_run"
args = trl.SFTConfig(
    output_dir = str(run_dir), use_cpu = True, bf16 = False, fp16 = False,
    optim = "adamw_4bit_unsloth", max_steps = 6,
    per_device_train_batch_size = 2, gradient_accumulation_steps = 2, max_length = 64,
    dataset_num_proc = 1, lr_scheduler_type = "linear", warmup_steps = 0, learning_rate = 1e-3,
    weight_decay = 0.0, max_grad_norm = 1.0, report_to = "none", logging_steps = 1,
    save_strategy = "steps" if phase == "ref" else "no", save_steps = 3, disable_tqdm = True,
    gradient_checkpointing = False, seed = 321, data_seed = 321,
)
snaps, losses = {}, {}


def trained():
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


class Snap(TrainerCallback):
    def on_step_end(self, args, state, control, optimizer = None, **kw):
        if state.global_step > 3:
            snaps[state.global_step] = {
                n: (p.to_local() if isinstance(p, DTensor) else p).detach().float().clone()
                for n, p in trained()
            }

    def on_log(self, args, state, control, logs = None, **kw):
        if logs and "loss" in logs:
            losses[state.global_step] = float(logs["loss"])


trainer = trl.SFTTrainer(
    model = model, processing_class = tok, args = args,
    train_dataset = Dataset.from_list(rows), callbacks = [Snap()],
)
assert fsdp2_native.is_native_fsdp2(model)
ckpt = run_dir / "checkpoint-3"
trainer.train(resume_from_checkpoint = str(ckpt) if phase != "ref" else None)
inner = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
four_bit = sorted(n for n, p in trained() if "m_codes" in inner.state.get(p, {}))
torch.save(snaps, out / f"{kind}_{phase}_snap{rank}.pt")
res = {"losses": losses, "four_bit": four_bit}
if phase == "ref" and rank == 0 and os.environ["UNSLOTH_FSDP2_DCP_OPTIM"] == "0":
    # Default full-state file: dense moments in optimizer.pt.
    assert (ckpt / "optimizer.pt").is_file(), sorted(os.listdir(ckpt))
    res["bytes"], res["keys"] = (ckpt / "optimizer.pt").stat().st_size, []
elif phase == "ref" and rank == 0:
    d = ckpt / "optimizer_dcp"
    assert (d / ".metadata").is_file(), sorted(os.listdir(ckpt))
    from torch.distributed.checkpoint import FileSystemReader
    md = FileSystemReader(str(d)).read_metadata().state_dict_metadata
    res["bytes"] = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    res["keys"] = sorted(k for k in md if k.startswith("state.") and k.rsplit(".", 1)[-1] in (
        "m_codes", "exp_avg"))
(out / f"{kind}_{phase}_result{rank}.json").write_text(json.dumps(res))
dist.destroy_process_group()
"""


def _run(tmp_path, kind, phase, packed):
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
        UNSLOTH_FSDP2 = "1",
        UNSLOTH_FSDP2_DCP_OPTIM = "0" if packed == "full" else "1",
        UNSLOTH_ADAMW_4BIT_DCP_PACKED = "1" if packed == "full" else packed,
    )
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), kind, phase]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 1500, cwd = tmp_path)
    files = [tmp_path / f"{kind}_{phase}_result{r}.json" for r in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    return [json.loads(f.read_text()) for f in files]


def _diff(tmp_path, kind):
    import torch

    out = {}
    for r in (0, 1):
        ref = torch.load(tmp_path / f"{kind}_ref_snap{r}.pt", weights_only = True)
        got = torch.load(tmp_path / f"{kind}_resume_snap{r}.pt", weights_only = True)
        assert sorted(ref) == sorted(got) == [4, 5, 6], (sorted(ref), sorted(got))
        for step in ref:
            changed = sum(int((ref[step][n] != got[step][n]).sum()) for n in ref[step])
            absmax = max(float((ref[step][n] - got[step][n]).abs().max()) for n in ref[step])
            out[f"rank{r}_step{step}"] = (changed, absmax)
    return out


_CPU_FSDP2 = pytest.mark.skipif(
    tuple(int(x) for x in __import__("torch").__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails ('Stream' object has no attribute 'record_event')",
)


@_CPU_FSDP2
@pytest.mark.parametrize("packed", ["1", "0", "full"], ids = ["packed", "dense", "full"])
@pytest.mark.parametrize("kind", ["moe", "lora"])
def test_dcp_adamw4bit_resume_matches_uninterrupted(tmp_path, kind, packed):
    pytest.importorskip("trl")
    ref = _run(tmp_path, kind, "ref", packed)
    res = _run(tmp_path, kind, "resume", packed)
    narrow = [n for n in ref[0]["four_bit"] if (".experts." in n or "lora_B" in n)]
    diffs = _diff(tmp_path, kind)
    print(kind, packed, "bytes", ref[0]["bytes"], "keys", ref[0]["keys"])
    print(kind, packed, "diffs", json.dumps(diffs))
    print(kind, packed, "losses", ref[0]["losses"], res[0]["losses"])
    assert narrow, ref[0]["four_bit"]
    assert all(r["four_bit"] == ref[0]["four_bit"] for r in ref + res)
    if packed == "full":
        # The default optimizer.pt keeps dense moments plus the first-moment block scales, so the
        # re-quantized state matches what was saved and the resume is exact.
        assert all(v == (0, 0.0) for v in diffs.values()), diffs
        for r0, r1 in zip(ref, res):
            for step in ("4", "5", "6"):
                assert r0["losses"][step] == r1["losses"][step], (r0["losses"], r1["losses"])
    elif packed == "1":
        stored = {k.rsplit(".", 1)[0] for k in ref[0]["keys"] if k.endswith(".m_codes")}
        assert all(any(k.endswith(n) for k in stored) for n in narrow), (narrow, ref[0]["keys"])
        assert all(v == (0, 0.0) for v in diffs.values()), diffs
        for r0, r1 in zip(ref, res):
            for step in ("4", "5", "6"):
                assert r0["losses"][step] == r1["losses"][step], (r0["losses"], r1["losses"])
    else:
        # The older dense format still resumes (moments re-quantized, so within 4-bit noise).
        assert all(v[1] < 1e-2 for v in diffs.values()), diffs
