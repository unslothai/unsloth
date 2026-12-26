# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Text-only training of a multimodal model over two pipeline stages leaves the vision / audio towers out. Their LoRA
still belongs in optimizer.pt and in the saved adapter: a checkpoint resumes with and without a pipeline in both
directions, and tower weights trained before the pipeline run are kept. CPU gloo, fp32, tiny random checkpoints."""

import os
import shutil
import subprocess
import sys
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables")

RUN = r"""
import os, sys
import torch
torch.set_num_threads(1)
import unsloth
from unsloth import FastLanguageModel
from datasets import Dataset
from transformers import PreTrainedTokenizerFast
from trl import SFTConfig, SFTTrainer
path, out, resume, tower = sys.argv[1:5]
assert os.path.realpath(unsloth.__file__).startswith(os.path.realpath(os.environ["TEST_REPO"]))
from transformers import AutoModelForImageTextToText
from unsloth_zoo.cpu import loader as cpu_loader
# The class a GPU run loads, with its tower: on a CPU the loader prefers a text-only one where it exists.
cpu_loader._causal_lm_from_pretrained = lambda name, load, kw: cpu_loader._load_with_its_weights(
    AutoModelForImageTextToText, name, **load, **kw)
model, _ = FastLanguageModel.from_pretrained(path, max_seq_length = 128, dtype = torch.float32, load_in_4bit = False)
tok = PreTrainedTokenizerFast.from_pretrained(path)
model = FastLanguageModel.get_peft_model(
    model, r = 4, lora_alpha = 8, lora_dropout = 0, bias = "none", random_state = 3407,
    # The last three: the layers of Qwen3.5's tower.
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                      "qkv", "linear_fc1", "linear_fc2"],
)
TOWERS = ("tower", "visual", "embed_vision", "embed_audio")
if float(tower):  # as after a run on images
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name and any(t in name for t in TOWERS):
                p.fill_(float(tower))
rows = [dict(input_ids = [3] + [(7 * i + (3 + i % 5) * j) % 100 + 5 for j in range(6 + i % 7)]) for i in range(16)]
trainer = SFTTrainer(
    model = model, processing_class = tok, train_dataset = Dataset.from_list(rows),
    args = SFTConfig(
        output_dir = out + "_run", per_device_train_batch_size = 4, gradient_accumulation_steps = 1, max_steps = 4,
        learning_rate = 2e-3, lr_scheduler_type = "constant", warmup_steps = 0, logging_steps = 1, optim = "adamw_torch",
        adam_epsilon = 1e-5, weight_decay = 0.01, seed = 3407, max_length = 128, report_to = "none", fp16 = False,
        bf16 = False, save_strategy = "steps", save_steps = 2, dataset_num_proc = 1,
    ),
)
trainer.train(resume_from_checkpoint = None if resume == "-" else resume)
trainer.save_model(out + "_saved")
pipeline = getattr(trainer, "_unsloth_pipeline_parallel", None) is not None
if pipeline:
    from unsloth.models.pp_env import gather_replica
    gather_replica(model)
torch.save(
    dict(
        loss = [x["loss"] for x in trainer.state.log_history if "loss" in x],
        pipeline = pipeline,
        towers = {
            n: p.detach().clone()
            for n, p in model.named_parameters() if "lora_B" in n and any(t in n for t in TOWERS)
        },
    ),
    out + "." + os.environ.get("RANK", "0"),
)
"""


def _checkpoint(family, path):
    import _tiny_mm
    import transformers
    from test_pp_moe_checkpoint_gloo import _checkpoint as word_tokenizer

    word_tokenizer("qwen3_moe", path)
    os.unlink(os.path.join(path, "model.safetensors"))
    model = _tiny_mm.build(family, 4, lora = False)
    model.generation_config = transformers.GenerationConfig(
        pad_token_id = 1, eos_token_id = 2, bos_token_id = 3
    )
    model.save_pretrained(path)


def _train(
    tmp,
    name,
    stages,
    resume = None,
    tower = 0.0,
):
    """(first rank's result, the saved adapter)."""
    from spawned_exit import rank_command
    from safetensors.torch import load_file

    drop = (
        "UNSLOTH_ALLOW_CPU",
        "UNSLOTH_FORCE_CPU",
        "UNSLOTH_DISABLE_CPU_FALLBACK",
        "UNSLOTH_FSDP2",
    )
    drop += ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
    env = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith("UNSLOTH_P")}
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        TEST_REPO = REPO,
        PYTHONPATH = os.pathsep.join([REPO, *filter(None, [os.environ.get("PYTHONPATH")])]),
        UNSLOTH_CPU_THREADS = "1",
        UNSLOTH_DISABLE_STATISTICS = "1",
        HF_HUB_OFFLINE = "1",
        TOKENIZERS_PARALLELISM = "false",
    )
    if stages > 1:
        from tests._rendezvous_port import free_port
        port = free_port()
        env.update(
            UNSLOTH_PARALLEL = f"pp={stages}",
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = str(port),
            WORLD_SIZE = str(stages),
            LOCAL_WORLD_SIZE = str(stages),
        )
    script, out = os.path.join(tmp, "run.py"), os.path.join(tmp, name)
    with open(script, "w") as f:
        f.write(RUN)
    command = rank_command(script, os.path.join(tmp, "model"), out, resume or "-", str(tower))
    logs = [open(f"{out}.{rank}.log", "w+") for rank in range(stages)]
    procs = [
        subprocess.Popen(
            command,
            env = dict(env, RANK = str(rank), LOCAL_RANK = str(rank)) if stages > 1 else env,
            cwd = tmp,
            stdout = log,
            stderr = subprocess.STDOUT,
        )
        for rank, log in enumerate(logs)
    ]
    deadline = time.monotonic() + 600
    codes = [None] * stages
    try:  # a rank that fails ends the others, which would wait for it until the deadline
        while None in codes and not any(codes) and time.monotonic() < deadline:
            time.sleep(0.2)
            codes = [p.poll() for p in procs]
    finally:
        text = []
        for p, log in zip(procs, logs):
            if p.poll() is None:
                p.kill()
            log.seek(0)
            text.append(log.read()[-3000:])
            log.close()
    assert codes == [0] * stages, "\n".join(text)
    results = [torch.load(f"{out}.{rank}", weights_only = False) for rank in range(stages)]
    result = results[0]
    assert result["pipeline"] == (stages > 1)
    # What generate and the merged / GGUF exports read: the whole model, back on every rank.
    for other in results[1:]:
        assert all(torch.equal(v, other["towers"][n]) for n, v in result["towers"].items())
    return result, load_file(os.path.join(f"{out}_saved", "adapter_model.safetensors"))


def _same(
    got,
    want,
    limit = 2e-5,
):
    assert set(got) == set(want), sorted(set(got) ^ set(want))[:4]
    scale = sum(float(t.double().square().sum()) for t in want.values()) ** 0.5
    for name, tensor in want.items():
        assert float((got[name] - tensor).norm()) <= limit * scale, name


def _towers(adapter):
    words = ("tower", "visual", "embed_vision", "embed_audio")
    return {k: v for k, v in adapter.items() if any(w in k for w in words)}


@pytest.mark.parametrize("family", ["gemma3", "gemma4_e2b", "qwen3_5"])
def test_checkpoints_resume_with_and_without_a_pipeline(family, tmp_path):
    pytest.importorskip("trl")
    pytest.importorskip(f"transformers.models.{'gemma4' if family == 'gemma4_e2b' else family}")
    if family == "gemma3":
        import transformers
        if int(transformers.__version__.split(".")[0]) < 5:
            pytest.skip("pipeline parallel refuses this transformers' Gemma 3 loss")
    tmp = str(tmp_path)
    _checkpoint(family, os.path.join(tmp, "model"))
    one, want = _train(tmp, "one", 1, tower = 0.25)
    assert _towers(want), "no tower LoRA: the test proves nothing"
    at_two = os.path.join(tmp, "{}_run", "checkpoint-2")
    # Written by one process, by a pipeline that resumed that file, and by a pipeline from the start.
    for name, stages, source in (
        ("one_to_two", 2, "one"),
        ("two", 2, None),
        ("two_to_one", 1, "two"),
        ("two_to_two", 2, "two"),
    ):
        resume = at_two.format(source) if source else None
        # The resumed run builds its adapter afresh, so tower values can only come from the checkpoint.
        got, adapter = _train(tmp, name, stages, resume, tower = 0.0 if source else 0.25)
        assert got["loss"][-2:] == pytest.approx(one["loss"][-2:], abs = 1e-5), name
        _same(adapter, want)
        assert set(got["towers"]) == set(one["towers"])
        for n, v in got["towers"].items():
            assert torch.equal(v, one["towers"][n]), (name, n)
    names = [
        n
        for g in torch.load(os.path.join(at_two.format("two"), "optimizer.pt"), weights_only = False)[
            "param_groups"
        ]
        for n in g["params"]
    ]
    assert len(names) == len(set(names)) == len(want)
    # The pipeline's own rank files hold no tower weights: the adapter beside them does.
    shutil.rmtree(at_two.format("one"))
    third = os.path.join(tmp, "one_to_two_run", "checkpoint-4")
    _, adapter = _train(tmp, "again", 2, third)
    assert all(torch.equal(v, _towers(want)[k]) for k, v in _towers(adapter).items())
