# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A checkpoint larger than the GPU is loaded sharded under native FSDP2: each rank holds its rows of the embedding.
FastLanguageModel compared the tokenizer's length with those rows, took the table for too short and grew it with
uninitialized memory, so every rank looked tokens up in the wrong rows and trained on garbage without an error."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytest.importorskip("bitsandbytes")  # patch_model_and_tokenizer needs it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port  # noqa: E402

WORLD, VOCAB, TOKENS = 2, 96, 90
keeps_tables_whole = pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 7),
    reason = "native FSDP2 keeps the embedding whole with fully_shard(ignored_params), torch 2.7+",
)


def _tokenizer(tokens, pad):
    import transformers
    from tokenizers import Tokenizer, models

    vocab = {f"t{i}": i for i in range(tokens)}
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "t0")),
        unk_token = "t0",
        eos_token = "t1",
        pad_token = f"t{pad}",
    )


PATCHERS = {
    "qwen3": ("llama", "FastLlamaModel"),
    "gemma": ("gemma", "FastGemmaModel"),
    "gemma2": ("gemma2", "FastGemma2Model"),
}


def _config(kind, tied, pad):
    import transformers
    return transformers.AutoConfig.for_model(
        kind, vocab_size = VOCAB, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2,
        num_key_value_heads = 2, head_dim = 16, tie_word_embeddings = tied, pad_token_id = pad, eos_token_id = 1,
    )  # fmt: skip


def _load(folder, tokenizer):
    """What FastLanguageModel.from_pretrained runs on the weights: transformers' load, then its own steps on the table."""
    import importlib

    import transformers
    from unsloth.tokenizer_utils import (
        _sync_pad_token_id,
        check_tokenizer,
        zero_pad_embedding_rows,
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32)
    for p in model.parameters():
        p.data = (
            p.data.clone()
        )  # a GPU load copies the rows out of the file, so they can be resized
    module, patcher = PATCHERS[model.config.model_type]
    patcher = getattr(importlib.import_module(f"unsloth.models.{module}"), patcher)
    model, _ = patcher.post_patch(model, tokenizer, correct_dtype = torch.float32)
    check_tokenizer(model, tokenizer, model_name = folder)
    model.config.pad_token_id = None
    _sync_pad_token_id(model, tokenizer)
    assert model.config.pad_token_id == tokenizer.pad_token_id
    zero_pad_embedding_rows(model, tokenizer)
    return model


def _check_the_table_is_left_alone(model, tokens, pad):
    """Adding tokens is refused, and the untrained token fix does not take this rank's rows for the first token ids."""
    from datasets import Dataset
    from unsloth.tokenizer_utils import add_new_tokens, fix_untrained_tokens

    table = model.get_input_embeddings().weight
    before = table.detach().clone()
    assert model.resize_token_embeddings(VOCAB) is model.get_input_embeddings()
    for resize in (
        lambda: model.resize_token_embeddings(VOCAB + 1),
        lambda: model.resize_token_embeddings(pad_to_multiple_of = 64),
        lambda: add_new_tokens(model, _tokenizer(tokens, pad), ["new"]),
    ):
        with pytest.raises(RuntimeError, match = "UNSLOTH_FSDP2_SHARDED_LOAD=0"):
            resize()
    rows = Dataset.from_dict({"input_ids": [list(range(tokens))]})
    fix_untrained_tokens(model, _tokenizer(tokens, pad), rows, [], eps = 1e9)
    assert model.get_input_embeddings().weight is table and torch.equal(table, before)


def _rank(rank, port, folder, tokens, pad, full_finetuning):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(WORLD),
                      LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(WORLD))  # fmt: skip
    import conftest  # noqa: F401  # the suite's CPU stand-in for CUDA, so that unsloth.models.llama imports
    import torch.distributed as dist
    from unsloth.models import fsdp2_load, fsdp2_native

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = WORLD, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        with fsdp2_load.fsdp2_sharded_loading() as state:
            try:
                model = _load(folder, _tokenizer(tokens, pad))
            except RuntimeError as error:
                torch.save(str(error), f"{folder}/rank{rank}.pt")
                return
        assert state["models"]
        _check_the_table_is_left_alone(model, tokens, pad)
        held = model.get_input_embeddings().weight.shape[0]
        devices = [layer.__dict__.get("_per_layer_device") for layer in model.model.layers]
        for name, p in model.named_parameters():
            p.requires_grad_(full_finetuning or "q_proj" in name)
        fsdp2_native.shard_model(
            model, fsdp2_native.FSDP2Config(param_dtype = torch.float32, device = "cpu")
        )
        with torch.no_grad():
            logits = model(input_ids = torch.arange(tokens)[None]).logits
        torch.save((held, devices, logits), f"{folder}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def _run(
    tmp_path,
    kind = "qwen3",
    tied = False,
    tokens = TOKENS,
    pad = 2,
    full_finetuning = False,
):
    import transformers

    torch.manual_seed(0)
    config = _config(kind, tied, pad)
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    ctx, port = multiprocessing.get_context("spawn"), _free_port()
    ranks = [
        ctx.Process(target = _rank, args = (r, port, str(tmp_path), tokens, pad, full_finetuning))
        for r in range(WORLD)
    ]
    for p in ranks:
        p.start()
    for p in ranks:
        p.join(300)
    assert [p.exitcode for p in ranks] == [0] * WORLD
    return [torch.load(f"{tmp_path}/rank{r}.pt", weights_only = False) for r in range(WORLD)]


@keeps_tables_whole
# The padding row belongs to the first rank (2) or to the second.
@pytest.mark.parametrize(
    "kind,tied,pad,full_finetuning",
    [
        ("qwen3", False, 2, False),
        ("qwen3", False, VOCAB // WORLD + 2, True),
        ("qwen3", True, VOCAB // WORLD + 2, False),
        ("gemma", True, 2, False),
        ("gemma2", True, 2, False),
    ],
)
def test_sharded_load_gives_the_outputs_of_a_full_load(tmp_path, kind, tied, pad, full_finetuning):
    ranks = _run(tmp_path, kind = kind, tied = tied, pad = pad, full_finetuning = full_finetuning)
    model = _load(str(tmp_path), _tokenizer(TOKENS, pad))
    with torch.no_grad():
        expected = model(input_ids = torch.arange(TOKENS)[None]).logits
    for held, devices, logits in ranks:
        torch.testing.assert_close(logits, expected, atol = 1e-5, rtol = 1e-5)
        assert held == VOCAB // WORLD
        # The model reads each layer's card from here; without it every rank takes cuda:0.
        assert devices == [torch.device("cpu")] * 2


def test_the_rows_of_the_whole_table_count():
    from unsloth.models import fsdp2_load
    from unsloth.models.loader import _resize_vocab

    whole, part = (torch.nn.Parameter(torch.zeros(rows, 4)) for rows in (8, 4))
    part._unsloth_fsdp2_preload = {"shape": (8, 4), "rows": (4, 8), "world": 2, "rank": 1}
    assert fsdp2_load.table_rows(whole) == fsdp2_load.table_rows(part) == 8
    assert [fsdp2_load.local_row(part, row) for row in (3, 4, 7, 8)] == [None, 0, 3, None]
    assert [fsdp2_load.local_row(whole, row) for row in (3, 8)] == [3, None]
    model = torch.nn.Module()
    table = torch.nn.Embedding(8, 4)
    table.weight = part
    model.get_input_embeddings = lambda: table
    with pytest.raises(RuntimeError, match = "UNSLOTH_FSDP2_SHARDED_LOAD=0"):
        _resize_vocab(model, 9)


def test_a_trained_copy_of_the_embedding_is_still_a_chunk():
    import transformers
    from peft import LoraConfig, get_peft_model
    from unsloth.models import fsdp2_load

    model = transformers.AutoModelForCausalLM.from_config(_config("qwen3", False, 2))
    table = model.get_input_embeddings()
    table.weight = torch.nn.Parameter(table.weight.detach()[: VOCAB // 2].clone())
    config = LoraConfig(target_modules = ["q_proj"], modules_to_save = ["embed_tokens"])
    assert not fsdp2_load.has_sharded_vocab(model)
    table.weight._unsloth_fsdp2_preload = {
        "shape": (VOCAB, 32), "rows": (0, VOCAB // 2), "world": 2, "rank": 0
    }  # fmt: skip
    model = get_peft_model(model, config)
    assert fsdp2_load.has_sharded_vocab(model)
    with pytest.raises(RuntimeError, match = "UNSLOTH_FSDP2_SHARDED_LOAD=0"):
        fsdp2_load.refuse_resize(model, VOCAB + 1)


def test_a_tokenizer_longer_than_the_whole_table_is_refused(tmp_path):
    for error in _run(tmp_path, tokens = VOCAB + 1):
        assert "UNSLOTH_FSDP2_SHARDED_LOAD=0" in error
