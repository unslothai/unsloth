# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO with padding_free = True over two CPU processes: the CPU backend never loads unsloth/trainer.py, so the check for
packed rows has to come from a module it can import."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _rendezvous_port import free_port  # noqa: E402

ROOT = os.path.realpath(os.path.dirname(HERE))

WORKER = r"""
import json, os, sys
out, tiny, padding_free, mixes = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4] == "1"
rank = int(os.environ.get("RANK", "0"))
from unsloth import FastLanguageModel
import unsloth
assert os.path.realpath(unsloth.__file__).startswith(os.environ["TREE"]), unsloth.__file__
import torch
from datasets import Dataset
from trl import DPOConfig, DPOTrainer

if mixes:
    from unsloth.models import rl
    rl._packing_honored = lambda *args, **kwargs: False
model, tok = FastLanguageModel.from_pretrained(tiny, max_seq_length = 128, load_in_4bit = False, dtype = torch.float32)
model = FastLanguageModel.get_peft_model(model, r = 8, lora_alpha = 16, random_state = 0,
                                         target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"])
g = torch.Generator().manual_seed(1)
words = lambda n: " ".join(str(int(i)) for i in torch.randint(4, 256, (n,), generator = g))  # noqa: E731
rows = [{"prompt": words(5 + i % 3) + " ", "chosen": words(4 + i % 5), "rejected": words(3 + i % 4)} for i in range(16)]
args = DPOConfig(output_dir = out + ".dir", per_device_train_batch_size = 2, max_steps = 3, learning_rate = 1e-2, logging_steps = 1,
                 report_to = "none", save_strategy = "no", use_cpu = True, bf16 = False, seed = 0, max_length = 64,
                 lr_scheduler_type = "constant", optim = "adamw_torch", padding_free = padding_free)
trainer = DPOTrainer(model = model, args = args, train_dataset = Dataset.from_list(rows), processing_class = tok)
trainer.train()
if rank == 0:
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    json.dump({"losses": losses, "padding_free": bool(trainer.args.padding_free)}, open(out, "w"))
"""


@pytest.fixture(scope = "module")
def tiny(tmp_path_factory):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    folder = str(tmp_path_factory.mktemp("model"))
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{str(i): i for i in range(4, 256)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object = backend,
        pad_token = "<pad>",
        bos_token = "<s>",
        eos_token = "</s>",
        unk_token = "<unk>",
    ).save_pretrained(folder)
    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size = 256,
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            max_position_embeddings = 256,
            pad_token_id = 0,
            tie_word_embeddings = False,
        )
    ).save_pretrained(folder)
    return folder


def _run(
    tmp_path,
    tiny,
    layout = "tp=2",
    padding_free = True,
    mixes = False,
):
    out = str(tmp_path / f"{layout}_{padding_free}_{mixes}.json")
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding = "utf-8")
    env = dict(
        os.environ,
        TREE = ROOT,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "2",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_PARALLEL = layout,
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]),
    )
    launch = ["-m", "torch.distributed.run", "--nproc_per_node", "2"]
    launch += ["--master_port", str(free_port())]
    flags = [str(int(padding_free)), str(int(mixes))]
    p = subprocess.run(
        [sys.executable, *launch, str(script), out, tiny, *flags],
        env = env,
        capture_output = True,
        text = True,
        timeout = 900,
    )
    log = p.stdout + p.stderr
    assert p.returncode == 0 and os.path.exists(out), log[-4000:]
    with open(out, encoding = "utf-8") as f:
        return json.load(f), log


def test_padding_free_trains_like_padded_rows(tmp_path, tiny):
    padded, _ = _run(tmp_path, tiny, padding_free = False)
    packed, _ = _run(tmp_path, tiny)
    assert packed["padding_free"] and not padded["padding_free"]
    assert len(packed["losses"]) == 3
    assert packed["losses"] == pytest.approx(padded["losses"], abs = 1e-4)


def test_a_model_that_mixes_packed_rows_trains_on_padded_ones(tmp_path, tiny):
    result, log = _run(tmp_path, tiny, mixes = True)
    assert not result["padding_free"]
    assert "padding_free=True ignored" in log
