# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads checkpoint-1 of a training run, and of the same run in the Hub cache, with Unsloth."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
import test_trl_fake_train_cpu as _harness  # noqa: E402
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()
# FastLanguageModel builds its rotary tables on the current device, given as a number.
_is_cuda_device = _harness._is_cuda_dev
_harness._is_cuda_dev = lambda device: type(device) is int or _is_cuda_device(device)

SUB, REPO, COMMIT = "checkpoint-1", "someone/run", "a" * 40
ROOT_TEMPLATE = "ROOT{% for m in messages %}{{ m['content'] }}{% endfor %}"
OWN_TEMPLATE = "OWN{% for m in messages %}{{ m['content'] }}{% endfor %}"


def _checkpoint(folder, template, seed):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    tokenizer.chat_template = template
    config = LlamaConfig(
        vocab_size = len(tokenizer),
        hidden_size = 16 * seed,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        max_position_embeddings = 512,
        tie_word_embeddings = False,
        torch_dtype = "float32",
    )
    LlamaForCausalLM(config).save_pretrained(folder)
    tokenizer.save_pretrained(folder)


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "hub" / ("models--" + REPO.replace("/", "--"))
    snapshot = root / "snapshots" / COMMIT
    (root / "refs").mkdir(parents = True)
    (root / "refs" / "main").write_text(COMMIT)
    _checkpoint(snapshot, ROOT_TEMPLATE, 1)
    _checkpoint(snapshot / SUB, OWN_TEMPLATE, 2)
    return snapshot


def _load(
    run,
    where,
    entry,
    subfolder = SUB,
):
    import unsloth

    options = dict(subfolder = subfolder) if subfolder else {}
    if where == "hub_cache":
        options["cache_dir"] = str(run.parents[2])
    return getattr(unsloth, entry).from_pretrained(
        str(run) if where == "folder" else REPO,
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 128,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
        use_exact_model_name = True,
        local_files_only = True,
        **options,
    )


def _text(tokenizer):
    return tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], tokenize = False)


@pytest.mark.parametrize("entry", ["FastLanguageModel", "FastModel"])
@pytest.mark.parametrize("where", ["folder", "hub_cache"])
@pytest.mark.parametrize("only_checkpoints", [False, True])
def test_the_checkpoint_brings_its_config_and_tokenizer(run, where, entry, only_checkpoints):
    if only_checkpoints:
        for file in run.glob("*"):
            if file.is_file():
                file.unlink()
    model, tokenizer = _load(run, where, entry)
    assert model.config.hidden_size == 32
    assert _text(tokenizer) == "OWNhi"


@pytest.mark.parametrize("where", ["folder", "hub_cache"])
def test_a_checkpoint_without_a_tokenizer_uses_the_one_of_the_run(run, where):
    for file in (run / SUB).glob("*"):
        if "token" in file.name or file.name == "chat_template.jinja":
            file.unlink()
    model, tokenizer = _load(run, where, "FastLanguageModel")
    assert model.config.hidden_size == 32 and _text(tokenizer) == "ROOThi"


def test_the_run_itself_loads_as_before(run):
    model, tokenizer = _load(run, "folder", "FastLanguageModel", subfolder = None)
    assert model.config.hidden_size == 16 and _text(tokenizer) == "ROOThi"
