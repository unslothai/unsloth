# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Two real training steps on the CPU backend with a checkpoint at each, a GPU-side module of Unsloth imported on the way,
another save, and a resume, for every trainer. Checkpoints pickle the config, which needs one class per name."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._rendezvous_port import free_port

pytest.importorskip("trl")

ROOT = Path(__file__).resolve().parents[1]

_CLASSES = r"""
import importlib, io, os, pickle, sys
kind, way, out = sys.argv[1:4]
name = {"reward": "Reward"}.get(kind, kind.upper())

def own_module(which):
    for package in ("trl.trainer", f"trl.experimental.{kind}"):
        try:
            return importlib.import_module(f"{package}.{kind}_{which}")
        except ModuleNotFoundError:
            pass

def own_classes():
    return getattr(own_module("config"), name + "Config"), getattr(own_module("trainer"), name + "Trainer")

def public_classes():
    import trl
    where = trl if name + "Trainer" in dir(trl) else importlib.import_module(f"trl.experimental.{kind}")
    return getattr(where, name + "Config"), getattr(where, name + "Trainer")

take = own_classes if "own module" in way else public_classes
if "before" in way:
    Config, Trainer = take()
"""

_TRAIN = (
    _CLASSES
    + r"""
import importlib.util

if __name__ == "__main__":  # data loader workers load this file again where a process cannot be forked
    import unsloth
    if "before" not in way:
        Config, Trainer = take()
    import torch, transformers
    from datasets import Dataset
    from tokenizers import Tokenizer, models, pre_tokenizers

    letters = {c: i for i, c in enumerate(["<pad>", "<eos>", "<unk>", *"abcdefghijklmnopqrstuvwxyz ."])}
    raw = Tokenizer(models.WordLevel(letters, unk_token = "<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object = raw, pad_token = "<pad>", eos_token = "<eos>", unk_token = "<unk>",
        model_input_names = ["input_ids", "attention_mask"])
    config = transformers.LlamaConfig(vocab_size = len(letters), hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, pad_token_id = 0, eos_token_id = 1, bos_token_id = 1, num_labels = 1)
    prompts = ["the sky is", "water is", "one and one is", "a cat is"] * 4
    pairs = dict(chosen = [" good."] * 16, rejected = [" bad."] * 16)
    rows = dict(
        sft = dict(text = [p + " good." for p in prompts]),
        dpo = dict(prompt = prompts, **pairs), orpo = dict(prompt = prompts, **pairs),
        kto = dict(prompt = prompts, completion = [" good.", " bad."] * 8, label = [True, False] * 8),
        reward = dict(chosen = [p + " good." for p in prompts], rejected = [p + " bad." for p in prompts]),
        grpo = dict(prompt = prompts), rloo = dict(prompt = prompts),
    )[kind]
    settings = dict(output_dir = out, save_steps = 1, per_device_train_batch_size = 2, report_to = "none", use_cpu = True,
        bf16 = False, fp16 = False, dataloader_num_workers = 2 if "workers" in way else 0)
    extra = {}
    if kind in ("grpo", "rloo"):
        settings.update(num_generations = 2, max_completion_length = 4)
        extra = dict(reward_funcs = lambda completions, **_: [float(len(c)) for c in completions])
    if kind == "sft":
        settings.update(dataset_text_field = "text")

    def trainer(steps):
        head = transformers.LlamaForSequenceClassification if kind == "reward" else transformers.LlamaForCausalLM
        if not os.path.exists("model"):  # the trainers look the model up by its folder
            torch.manual_seed(0)
            head(config).save_pretrained("model")
            tokenizer.save_pretrained("model")
        return Trainer(model = head.from_pretrained("model"), args = Config(max_steps = steps, **settings), processing_class = tokenizer,
            train_dataset = Dataset.from_dict(rows), **extra)

    first = trainer(2)
    first.train()
    assert "unsloth.models.rl" not in sys.modules, "this was not the CPU backend"
    if sys.platform == "linux" or importlib.util.find_spec("triton"):  # without triton this part of Unsloth cannot load
        import unsloth.save
        assert "unsloth.models.rl" in sys.modules
    first.save_model(out + "/final")
    for folder in ("checkpoint-1", "checkpoint-2", "final"):
        saved = torch.load(f"{out}/{folder}/training_args.bin", weights_only = False)
        assert saved.max_steps == 2 and type(saved).__name__ == name + "Config", (folder, type(saved))
    second = trainer(3)
    second.train(resume_from_checkpoint = out + "/checkpoint-2")
    assert second.state.global_step == 3 and os.path.exists(out + "/checkpoint-3/training_args.bin")
    print("RESULT trained, saved and resumed")
"""
)

_GPU_PATH = (
    _CLASSES
    + r"""
if __name__ == "__main__":
    import torch
    import torch.nn.functional
    import _zoo_aggressive_cuda_spoof as spoof
    spoof.apply()
    import unsloth
    if "before" not in way:
        Config, Trainer = take()
    from unsloth.models import _lazy_trainers
    ranks = os.environ.get("WORLD_SIZE") == "2"
    assert bool(_lazy_trainers._PENDING) != ranks, "with several ranks every trainer is built at import"
    args = Config(output_dir = out, report_to = "none", use_cpu = True, bf16 = False, fp16 = False, max_steps = 7)
    import unsloth.save
    import unsloth.models._block_compile
    for step in (lambda: None, _lazy_trainers.build_all):
        step()
        file = io.BytesIO()
        torch.save(args, file)
        file.seek(0)
        assert type(torch.load(file, weights_only = False)) is type(args) is Config or "before" in way
    import multiprocessing
    import worker_of_the_test
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.apply(worker_of_the_test.look, (args,)) == (name + "Config", 7)
    print("RESULT saved")
"""
)

_WORKER = """
def look(args):
    return type(args).__name__, args.max_steps
"""


def _run(script, tmp_path, *args, **env):
    keep = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_LAZY_TRAINERS", "WORLD_SIZE", "RANK")
    }
    keep.update(env, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1", HF_HUB_OFFLINE = "1")
    keep["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), str(ROOT / "tests"), str(tmp_path), os.environ.get("PYTHONPATH")])
    )
    (tmp_path / "worker_of_the_test.py").write_text(_WORKER)
    (tmp_path / "script_of_the_test.py").write_text(script)
    ranks = [
        subprocess.Popen(
            [sys.executable, "script_of_the_test.py", *args, str(tmp_path / f"out{rank}")],
            cwd = tmp_path,
            env = dict(keep, RANK = str(rank), LOCAL_RANK = str(rank)) if "WORLD_SIZE" in keep else keep,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
        for rank in range(int(keep.get("WORLD_SIZE", "1")))
    ]
    try:
        for process in ranks:
            out = process.communicate(timeout = 900)[0]
            assert process.returncode == 0 and "RESULT" in out, out[-4500:]
    finally:
        for process in ranks:
            process.kill()


@pytest.mark.parametrize(
    "kind, way",
    [(kind, "after") for kind in ("sft", "dpo", "grpo", "kto", "orpo", "rloo", "reward")]
    + [
        (kind, way)
        for kind in ("dpo", "grpo")
        for way in ("before", "own module, before", "own module, after", "after, with workers")
    ],
)
def test_a_run_saves_after_a_late_import_and_resumes(tmp_path, kind, way):
    _run(_TRAIN, tmp_path, kind, way, UNSLOTH_FORCE_CPU = "1")


@pytest.mark.parametrize("way", ["before", "after", "own module, before", "own module, after"])
@pytest.mark.parametrize("kind", ["dpo", "grpo"])
def test_a_config_pickles_on_the_gpu_import_path(tmp_path, kind, way):
    _run(_GPU_PATH, tmp_path, kind, way)


@pytest.mark.parametrize("kind", ["dpo", "grpo"])
def test_a_config_pickles_in_a_run_with_two_ranks(tmp_path, kind):
    _run(
        _GPU_PATH,
        tmp_path,
        kind,
        "after",
        WORLD_SIZE = "2",
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(free_port()),
    )
