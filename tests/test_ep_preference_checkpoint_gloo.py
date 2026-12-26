# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""DPO and KTO under expert parallel with gradient checkpointing and no router loss (gloo, two CPU ranks): DDP stopped in
the first backward with "marked as ready twice". Losses and gradient norms match FSDP2 over the same ranks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from _rendezvous_port import free_port  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "gloo over torchrun variables, Linux / macOS"
)

_PROBE = r"""
import dataclasses, json, os, sys
from pathlib import Path

out, name, algo = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
import torch
import trl
from unsloth import FastLanguageModel
from datasets import Dataset

model, tok = FastLanguageModel.from_pretrained(
    str(out / "model"), max_seq_length = 64, dtype = torch.float32, load_in_4bit = False, local_files_only = True,
    use_gradient_checkpointing = True,
)
model = FastLanguageModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0, use_gradient_checkpointing = True,
)
Config, Trainer = getattr(trl, algo + "Config"), getattr(trl, algo + "Trainer")
word = lambda i: f"t{4 + i % 100}"
prompt = [f"{word(i)} {word(3 * i + 1)}" for i in range(16)]
good, bad = ([f" {word(k * i + 5)} {word(k * i + 9)}" for i in range(16)] for k in (5, 7))
rows = dict(prompt = prompt, chosen = good, rejected = bad) if algo == "DPO" else dict(
    prompt = prompt, completion = good, label = [i % 2 == 0 for i in range(16)]
)
extra = dict(router_aux_loss_coef = 0.0) if "router_aux_loss_coef" in {f.name for f in dataclasses.fields(Config)} else {}
trainer = Trainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_dict(rows),
    args = Config(
        output_dir = str(out / name), max_steps = 4, per_device_train_batch_size = 2, report_to = "none",
        save_strategy = "no", logging_steps = 1, learning_rate = 1e-3, seed = 3, use_cpu = True, bf16 = False, fp16 = False,
        optim = "adamw_torch", max_length = 32, **extra,
    ),
)
trainer.train()
(out / f"{name}.{os.environ['RANK']}.json").write_text(json.dumps(dict(
    loss = [h["loss"] for h in trainer.state.log_history if "loss" in h],
    norm = [h["grad_norm"] for h in trainer.state.log_history if "loss" in h],
    checkpointing = any(getattr(m, "gradient_checkpointing", False) for m in model.modules()),
    experts = any(hasattr(p, "_unsloth_ep") for p in model.parameters()),
)))
"""


@pytest.fixture(scope = "module")
def work(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    tokenizers = pytest.importorskip("tokenizers")
    import transformers

    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("fused expert stacks (transformers >= 5)")
    out = tmp_path_factory.mktemp("ep_preference")
    torch.manual_seed(190)
    config = transformers.Qwen3MoeConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        moe_intermediate_size = 32,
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
    transformers.Qwen3MoeForCausalLM(config).save_pretrained(out / "model")
    words = {f"t{i}": i for i in range(128)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "t3"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object = tokenizer,
        unk_token = "t3",
        pad_token = "t0",
        eos_token = "t2",
        bos_token = "t1",
        model_input_names = ["input_ids", "attention_mask"],
    ).save_pretrained(out / "model")
    (out / "probe.py").write_text(_PROBE)
    return out


def _run(
    out,
    name,
    layout,
    algo,
    retry = True,
):
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        PYTHONPATH = os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]),
        UNSLOTH_DISABLE_STATISTICS = "1",
        UNSLOTH_PARALLEL = layout,
        UNSLOTH_CPU_AUTO_GC = "0",
        UNSLOTH_COMPILE_LOCATION = str(out / f"cc_{name}"),
        HF_HUB_OFFLINE = "1",
        OMP_NUM_THREADS = "1",
        WORLD_SIZE = "2",
        LOCAL_WORLD_SIZE = "2",
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
    )
    logs = [open(out / f"{name}.{rank}.log", "w+") for rank in range(2)]
    procs = [
        subprocess.Popen(
            [sys.executable, "probe.py", str(out), name, algo],
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)),
            stdout = logs[rank],
            stderr = subprocess.STDOUT,
            cwd = out,
        )
        for rank in range(2)
    ]
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            codes = [p.poll() for p in procs]
            if None not in codes or any(codes):  # the first failure ends the other rank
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
    if retry and any(codes) and "EADDRINUSE" in text:  # another process took the free port first
        return _run(out, name, layout, algo, retry = False)
    assert not any(p.returncode for p in procs), text
    return json.loads((out / f"{name}.0.json").read_text())


@pytest.mark.parametrize("algo", ["DPO", "KTO"])
def test_preference_trainers_checkpoint_under_expert_parallel(work, algo):
    import trl

    if not hasattr(trl, f"{algo}Trainer"):
        pytest.skip(f"this TRL has no {algo}Trainer")
    whole = _run(work, f"fsdp-{algo}", "fsdp=1", algo)
    split = _run(work, f"ep-{algo}", "ep=2", algo)
    assert split["experts"] and not whole["experts"]
    assert split["checkpointing"] and whole["checkpointing"]
    assert len(split["loss"]) == 4 and split["loss"][0] != split["loss"][-1]
    assert split["loss"] == pytest.approx(whole["loss"], abs = 1e-4)
    assert split["norm"] == pytest.approx(whole["norm"], rel = 1e-3)
