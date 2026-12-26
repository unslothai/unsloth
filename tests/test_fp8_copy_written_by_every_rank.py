# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Transformers 5 saves on rank 0 only once ranks are connected, but any rank may publish the copy."""

import os
import shutil
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
loader_utils = pytest.importorskip("unsloth.models.loader_utils")


@pytest.fixture
def source(monkeypatch, tmp_path):
    shape = dict(vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1)
    heads = dict(num_attention_heads = 2, num_key_value_heads = 2)
    config = transformers.LlamaConfig(**shape, **heads, architectures = ["LlamaForCausalLM"])
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path / "model")

    class Tokenizer:
        def save_pretrained(self, folder):
            open(os.path.join(folder, "tokenizer.json"), "w").close()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    # What is saved, and by whom, does not depend on the conversion: torchao's needs a card.
    monkeypatch.setattr(loader_utils, "_get_torchao_fp8_config", lambda mode: None)
    monkeypatch.setattr(transformers, "TorchAoConfig", lambda *a, **k: None)
    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(loader_utils, "_private_fp8_cache_dir", lambda: str(tmp_path / "cache"))
    return str(tmp_path / "model")


def _connected_as_rank(monkeypatch, rank):
    try:
        import transformers.distributed.mixin as mixin
    except ImportError:
        return  # Transformers 4 writes on every rank
    monkeypatch.setattr(mixin, "_is_torch_distributed_initialized", lambda: True)
    monkeypatch.setattr(mixin, "_get_torch_distributed_rank", lambda: rank)


@pytest.mark.parametrize("rank", [0, 1])
def test_the_copy_of_any_rank_loads(monkeypatch, source, rank):
    _connected_as_rank(monkeypatch, rank)
    copy = loader_utils._offline_quantize_to_fp8(source, "row")
    monkeypatch.undo()
    model = transformers.AutoModelForCausalLM.from_pretrained(copy)
    want = transformers.AutoModelForCausalLM.from_pretrained(source, torch_dtype = torch.bfloat16)
    want = want.state_dict()
    assert all(torch.equal(x, want[name].to(x.dtype)) for name, x in model.state_dict().items())


def _weights(folder):
    return sorted(name for name in os.listdir(folder) if name.endswith((".safetensors", ".bin")))


@pytest.fixture
def sharded(monkeypatch):
    save = transformers.PreTrainedModel.save_pretrained
    monkeypatch.setattr(
        transformers.PreTrainedModel,
        "save_pretrained",
        lambda *a, **k: save(*a, **{**k, "max_shard_size": "5KB"}),
    )


@pytest.mark.parametrize("lost", ["config and weights", "config", "weights", "one shard", "all"])
def test_an_incomplete_copy_is_converted_again(source, sharded, lost):
    copy = loader_utils._offline_quantize_to_fp8(source, "row")
    before = sorted(os.listdir(copy))
    assert len(_weights(copy)) > 1
    gone = {
        "config and weights": ["config.json", *_weights(copy)],
        "config": ["config.json"],
        "weights": _weights(copy),
        "one shard": _weights(copy)[1:2],
        "all": before,
    }[lost]
    for name in gone:
        os.remove(os.path.join(copy, name))
    assert loader_utils._offline_quantize_to_fp8(source, "row") == copy
    assert sorted(os.listdir(copy)) == before
    transformers.AutoModelForCausalLM.from_pretrained(copy)


@pytest.mark.parametrize("index", ["removed by another rank", "cut off"])
def test_an_unreadable_index_is_converted_again(monkeypatch, source, sharded, index):
    copy = loader_utils._offline_quantize_to_fp8(source, "row")
    before = sorted(os.listdir(copy))
    (name,) = [name for name in before if name.endswith(".index.json")]
    if index == "cut off":
        with open(os.path.join(copy, name), "r+") as f:
            f.truncate(20)
    else:
        os.remove(os.path.join(copy, _weights(copy)[1]))
        listdir = os.listdir

        def listed_then_removed(folder):
            files = listdir(folder)
            if folder == copy:
                shutil.rmtree(copy)
            return files

        monkeypatch.setattr(loader_utils.os, "listdir", listed_then_removed)
    assert loader_utils._offline_quantize_to_fp8(source, "row") == copy
    monkeypatch.undo()
    assert sorted(os.listdir(copy)) == before
    transformers.AutoModelForCausalLM.from_pretrained(copy)


def test_a_complete_copy_is_not_converted_again(monkeypatch, source, sharded):
    copy = loader_utils._offline_quantize_to_fp8(source, "row")
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: pytest.fail("again")
    )
    assert loader_utils._offline_quantize_to_fp8(source, "row") == copy


@pytest.mark.parametrize("stop", [KeyboardInterrupt, OSError])
def test_a_stopped_save_publishes_nothing(monkeypatch, source, tmp_path, stop):
    save = transformers.PreTrainedModel.save_pretrained

    def stopped(self, folder, **kwargs):
        save(self, folder, **kwargs)
        os.remove(os.path.join(folder, "config.json"))
        raise stop("no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(transformers.PreTrainedModel, "save_pretrained", stopped)
        with pytest.raises(stop):
            loader_utils._offline_quantize_to_fp8(source, "row")
    assert os.listdir(tmp_path / "cache") == []
    transformers.AutoModelForCausalLM.from_pretrained(
        loader_utils._offline_quantize_to_fp8(source, "row")
    )


def test_a_save_that_wrote_no_model_says_so(monkeypatch, source, tmp_path):
    monkeypatch.setattr(transformers.PreTrainedModel, "save_pretrained", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match = "free disk space"):
        loader_utils._offline_quantize_to_fp8(source, "row")
    assert os.listdir(tmp_path / "cache") == []


@pytest.mark.parametrize("cards, want", [(1, {"": 0}), (2, "auto")])
def test_one_card_converts_on_that_card(monkeypatch, source, cards, want):
    """With "auto" the last layers may go to the CPU, and torchao refuses to save such a model."""
    monkeypatch.setattr(loader_utils, "DEVICE_TYPE_TORCH", "cuda")
    monkeypatch.setattr(loader_utils, "_fp8_convert_in_host_ram", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: cards)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 34, 1 << 34))
    card = types.SimpleNamespace(is_cuda = True)
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: card)
    seen = []

    def load(*args, **kwargs):
        seen.append(kwargs["device_map"])
        raise KeyboardInterrupt

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    with pytest.raises(KeyboardInterrupt):
        loader_utils._offline_quantize_to_fp8(source, "row")
    assert seen == [want]
