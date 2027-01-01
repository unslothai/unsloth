# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Checkpoints pickle the config, which needs one class per name."""

import functools
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._rendezvous_port import free_port

pytest.importorskip("trl")

ROOT = Path(__file__).resolve().parents[1]

_CLASSES = r"""
import importlib, io, os, sys, traceback
*orders, workers, out = sys.argv[1:]  # trainers whose classes are read before `import unsloth`, and after it
before, after = (order.split() for order in orders)

def read(kind):  # "dpo": from trl, "dpo.own": from its own module, trl.trainer.dpo_config
    kind, _, own = kind.partition(".")
    name = kind.capitalize() if kind == "reward" else kind.upper()

    def module(which):
        for package in ("trl.trainer", f"trl.experimental.{kind}"):
            try:
                return importlib.import_module(f"{package}.{kind}_{which}")
            except ModuleNotFoundError:
                pass
    if own:
        return getattr(module("config"), name + "Config"), getattr(module("trainer"), name + "Trainer")
    import trl
    where = trl if name + "Trainer" in dir(trl) else importlib.import_module(f"trl.experimental.{kind}")
    return getattr(where, name + "Config"), getattr(where, name + "Trainer")

def read_all(kinds):
    return {kind.partition(".")[0]: read(kind) for kind in kinds}

classes = read_all(before)
read_early = set(classes)
failed = []

def each(step):  # one broken trainer must not hide the others
    for kind in list(classes):
        try:
            step(kind)
        except Exception:
            traceback.print_exc()
            failed.append(kind)
            del classes[kind]
"""

_TRAIN = (
    _CLASSES
    + r"""
import importlib.util

if __name__ == "__main__":  # data loader workers load this file again where a process cannot be forked
    import unsloth
    classes.update(read_all(after))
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
    heads = dict(causal = transformers.LlamaForCausalLM, reward = transformers.LlamaForSequenceClassification)
    for folder, head in heads.items():  # the trainers look the model up by its folder
        torch.manual_seed(0)
        head(config).save_pretrained(folder)
        tokenizer.save_pretrained(folder)
    prompts = ["the sky is", "water is", "one and one is", "a cat is"] * 4
    pairs = dict(chosen = [" good."] * 16, rejected = [" bad."] * 16)
    rows = dict(
        sft = dict(text = [p + " good." for p in prompts]),
        dpo = dict(prompt = prompts, **pairs), orpo = dict(prompt = prompts, **pairs),
        kto = dict(prompt = prompts, completion = [" good.", " bad."] * 8, label = [True, False] * 8),
        reward = dict(chosen = [p + " good." for p in prompts], rejected = [p + " bad." for p in prompts]),
        grpo = dict(prompt = prompts), rloo = dict(prompt = prompts),
    )
    runs = {}

    def trainer(kind, steps, **settings):
        Config, Trainer = classes[kind]
        extra = {}
        if kind in ("grpo", "rloo"):
            settings.update(num_generations = 2, max_completion_length = 4)
            extra = dict(reward_funcs = lambda completions, **_: [float(len(c)) for c in completions])
        if kind == "sft":
            settings.update(dataset_text_field = "text")
        folder = "reward" if kind == "reward" else "causal"
        args = Config(output_dir = f"{out}/{kind}", max_steps = steps, save_steps = 1, per_device_train_batch_size = 2,
            report_to = "none", use_cpu = True, bf16 = False, fp16 = False, **settings)
        model = heads[folder].from_pretrained(folder)
        if not hasattr(model, "warnings_issued"):
            model.warnings_issued = {}  # older TRL writes into it, Transformers 5 has none; Unsloth's own loads add it
        return Trainer(model = model, args = args, processing_class = tokenizer,
            train_dataset = Dataset.from_dict(rows[kind]), **extra)

    def train(kind):
        runs[kind] = trainer(kind, 2, dataloader_num_workers = int(kind == workers))
        runs[kind].train()

    def save_and_resume(kind):
        folder = f"{out}/{kind}"
        runs[kind].save_model(folder + "/final")
        for part in ("checkpoint-1", "checkpoint-2", "final"):
            saved = torch.load(f"{folder}/{part}/training_args.bin", weights_only = False)
            assert saved.max_steps == 2 and type(saved).__name__ == classes[kind][0].__name__, (part, type(saved))
        second = trainer(kind, 3)
        second.train(resume_from_checkpoint = folder + "/checkpoint-2")
        assert second.state.global_step == 3 and os.path.exists(folder + "/checkpoint-3/training_args.bin")

    each(train)
    assert "unsloth.models.rl" not in sys.modules, "this was not the CPU backend"
    if sys.platform == "linux" or importlib.util.find_spec("triton"):  # without triton this part of Unsloth cannot load
        import unsloth.save
        assert "unsloth.models.rl" in sys.modules
    each(save_and_resume)
    print("RESULT", "failed: " + " ".join(failed) if failed else "all trained, saved and resumed")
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
    from unsloth.models import _lazy_trainers
    ranks = os.environ.get("WORLD_SIZE") == "2"
    assert bool(_lazy_trainers._PENDING) != ranks, "with several ranks every trainer is built at import"
    classes.update(read_all(after))
    configs = {
        kind: Config(output_dir = out, report_to = "none", use_cpu = True, bf16 = False, fp16 = False, max_steps = 7)
        for kind, (Config, _) in classes.items()
    }
    import unsloth.save
    import unsloth.models._block_compile

    def pickles(kind):
        file = io.BytesIO()
        torch.save(configs[kind], file)
        file.seek(0)
        saved = torch.load(file, weights_only = False)
        assert saved.max_steps == 7 and type(saved).__name__ == classes[kind][0].__name__, type(saved)
        # A config of a class read before Unsloth comes back as the class Unsloth put in its place.
        assert type(saved) is classes[kind][0] or kind in read_early, (type(saved), classes[kind][0])

    each(pickles)
    _lazy_trainers.build_all()
    each(pickles)
    if not ranks:
        import multiprocessing
        import worker_of_the_test
        def in_a_worker(kind):
            assert pool.apply(worker_of_the_test.look, (configs[kind],)) == (classes[kind][0].__name__, 7)
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            each(in_a_worker)
    print("RESULT", "failed: " + " ".join(failed) if failed else "all saved")
"""
)

_WORKER = """
def look(args):
    return type(args).__name__, args.max_steps
"""


def _start(script, folder, *args, **env):
    folder.mkdir()
    keep = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_LAZY_TRAINERS", "WORLD_SIZE", "RANK")
    }
    keep.update(env, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1", HF_HUB_OFFLINE = "1")
    keep["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), str(ROOT / "tests"), str(folder), os.environ.get("PYTHONPATH")])
    )
    (folder / "worker_of_the_test.py").write_text(_WORKER)
    (folder / "script_of_the_test.py").write_text(script)
    started = []
    for rank in range(int(keep.get("WORLD_SIZE", "1"))):
        output = folder / f"output{rank}.txt"
        with open(output, "wb") as file:
            process = subprocess.Popen(
                [sys.executable, "script_of_the_test.py", *args, str(folder / f"out{rank}")],
                cwd = folder,
                env = dict(keep, RANK = str(rank), LOCAL_RANK = str(rank))
                if "WORLD_SIZE" in keep
                else keep,
                stdout = file,
                stderr = subprocess.STDOUT,
            )
        started.append((process, output))
    return started


def _finish(started):
    broken = []
    try:
        for process, output in started:
            process.wait(timeout = 900)
            out = output.read_text(encoding = "utf-8", errors = "replace")
            if process.returncode != 0 or "RESULT all" not in out:
                broken.append(f"{output}, exit code {process.returncode}:\n{out[-9000:]}")
    finally:
        for process, _ in started:
            process.kill()
    assert not broken, "\n\n".join(broken)


@functools.lru_cache(maxsize = None)
def _trl_imports_without_unsloth():
    """TRL 0.23 does not with Transformers 5, so there no script can use its trainers before it imports unsloth."""
    code = "from trl import DPOTrainer, GRPOTrainer"
    return subprocess.run([sys.executable, "-c", code], capture_output = True).returncode == 0


def test_runs_save_after_a_late_import_and_resume(tmp_path):
    cpu = dict(UNSLOTH_FORCE_CPU = "1")
    unsloth_first = ("", "sft dpo grpo.own kto orpo.own rloo reward", "dpo")
    trl_first = ("dpo.own grpo", "rloo.own", "")
    started = _start(_TRAIN, tmp_path / "unsloth_first", *unsloth_first, **cpu)
    if _trl_imports_without_unsloth():
        started += _start(_TRAIN, tmp_path / "trl_first", *trl_first, **cpu)
    _finish(started)


def test_configs_pickle_on_the_gpu_import_path(tmp_path):
    kinds = ("dpo grpo.own", "kto orpo.own")
    if not _trl_imports_without_unsloth():
        kinds = ("", " ".join(kinds))
    _finish(_start(_GPU_PATH, tmp_path / "gpu", *kinds, ""))


def test_configs_pickle_in_a_run_with_two_ranks(tmp_path):
    ranks = dict(WORLD_SIZE = "2", MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(free_port()))
    _finish(_start(_GPU_PATH, tmp_path / "ranks", "", "dpo grpo.own", "", **ranks))
