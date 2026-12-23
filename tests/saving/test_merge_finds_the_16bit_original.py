# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team.
"""A merge or a GGUF export of a model trained from an unsloth/*-bnb-4bit repo reads the 16-bit repo it was made from,
also when the mapper has no row for it (Qwen4, SmolLM2, LFM2, MedGemma 1.5, Gemma 3 QAT, Llama 4 Scout, ...). Before,
the 4-bit name stayed and the merge stopped with "base model should be a 16bit or mxfp4 base model"."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("unsloth")

import huggingface_hub
import torch
from huggingface_hub.utils import EntryNotFoundError
from safetensors.torch import save_file

from unsloth import save as saving
from unsloth.models import loader_utils

BNB = {"quant_method": "bitsandbytes", "load_in_4bit": True}
UNLISTED = [
    ("unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit", "unsloth/Qwen4-35B-A3B"),
    ("unsloth/SmolLM2-135M-Instruct-bnb-4bit", "unsloth/SmolLM2-135M-Instruct"),
    ("unsloth/LFM2-350M-unsloth-bnb-4bit", "unsloth/LFM2-350M"),
    ("unsloth/gemma-3-12b-it-qat-bnb-4bit", "unsloth/gemma-3-12b-it-qat"),
    ("unsloth/Llama-4-Scout-17B-16E-unsloth-dynamic-bnb-4bit", "unsloth/Llama-4-Scout-17B-16E"),
]
NORM = torch.arange(1.0, 65.0)


class Hub:
    """A Hub with only the repos a test adds; shards are never downloaded, only read by byte range or from the cache."""

    def __init__(self, folder):
        self.folder, self.asked, self.cached = folder, [], False

    def add(
        self,
        repo,
        quant = None,
        model_type = "llama",
        norm = NORM,
        key = "model.norm.weight",
        sharded = False,
    ):
        folder = self.folder / repo.replace("/", "--")
        folder.mkdir(parents = True)
        config = {"model_type": model_type, **({"quantization_config": quant} if quant else {})}
        (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
        tensors = {
            "model.embed_tokens.weight": torch.zeros(3, 64),
            "model.layers.0.norm.weight": torch.zeros(64),
            "visual.norm.weight": torch.zeros(8),
            "mtp.hc_norm.weight": torch.zeros(64),
            key: norm,
        }
        file = "model-00002-of-00002.safetensors" if sharded else "model.safetensors"
        save_file(tensors, str(folder / file))
        if sharded:
            index = {
                "weight_map": {
                    **{k: file for k in tensors},
                    "lm_head.weight": "model-00001-of-00002.safetensors",
                }
            }
            (folder / "model.safetensors.index.json").write_text(
                json.dumps(index), encoding = "utf-8"
            )

    def path(self, repo, filename):
        self.asked.append(repo)
        path = self.folder / repo.replace("/", "--") / filename
        if not path.parent.is_dir():
            raise OSError(f"{repo} is not on the Hub")
        if not path.is_file():
            raise EntryNotFoundError(f"{repo} has no {filename}")
        return str(path)

    def hf_hub_download(self, repo_id, filename, **kwargs):
        assert not filename.endswith(
            ".safetensors"
        ), "a shard must not be downloaded to compare one tensor"
        return self.path(repo_id, filename)

    def try_to_load_from_cache(self, repo_id, filename, **kwargs):
        return self.path(repo_id, filename) if self.cached else None

    def open(
        self,
        path,
        mode = "rb",
        **kwargs,
    ):
        assert not self.cached, "the local cache holds this file"
        owner, name, filename = path.split("/")
        return open(self.path(f"{owner}/{name}", filename), mode)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub = Hub(tmp_path / "hub")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", hub.try_to_load_from_cache)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda *args, **kwargs: hub)
    monkeypatch.setattr(loader_utils, "_get_new_mapper", lambda: ({}, {}, {}, {}, {}))
    clear = getattr(getattr(loader_utils, "_quantized_from", None), "cache_clear", lambda: None)
    clear()
    yield hub
    clear()


def merge_base(name):
    return saving._merge_base_model_name(name, load_in_4bit = False)


@pytest.mark.parametrize("repo, original", UNLISTED)
def test_a_merge_reads_the_original_of_an_unlisted_4bit_repo(hub, repo, original):
    hub.add(repo, BNB)
    hub.add(original)
    assert merge_base(repo) == original


@pytest.mark.parametrize("cached", [False, True], ids = ["by byte range", "from the cache"])
def test_shards_dtypes_and_tensor_names_may_differ(hub, cached):
    repo, original = UNLISTED[0]
    hub.cached = cached
    hub.add(
        repo, BNB, norm = NORM.to(torch.float32), key = "model.language_model.norm.weight", sharded = True
    )
    hub.add(original, norm = NORM.to(torch.bfloat16))
    assert merge_base(repo) == original


@pytest.mark.parametrize(
    "key",
    [
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.embedding_norm.weight",
        "backbone.norm_f.weight",
        "language_model.model.norm.weight",
    ],
    ids = ["Qwen4", "LFM2", "Nemotron H", "Llama 4"],
)
def test_the_norm_is_found_under_the_name_each_model_gives_it(hub, key):
    repo, original = UNLISTED[0]
    hub.add(repo, BNB, key = key, sharded = True)
    hub.add(original, key = key, sharded = True)
    assert merge_base(repo) == original


def test_a_repo_replaced_by_another_version_of_the_model_is_not_the_original(hub):
    # unsloth/Cosmos-Reason1-7B got new weights after its 4-bit repos were made: same name, same config.
    repo, original = "unsloth/Cosmos-Reason1-7B-unsloth-bnb-4bit", "unsloth/Cosmos-Reason1-7B"
    hub.add(repo, BNB)
    hub.add(original, norm = NORM * 1.01)
    assert merge_base(repo) == repo


def test_a_cached_snapshot_folder_of_the_repo_maps_too(hub, tmp_path):
    # Studio and offline runs record the cache folder, not the repo id.
    repo, original = UNLISTED[1]
    hub.add(repo, BNB)
    hub.add(original)
    snapshot = tmp_path / ("models--" + repo.replace("/", "--")) / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization_config": BNB})
    )
    assert merge_base(str(snapshot)) == original


def test_the_upstream_imatrix_is_the_one_of_the_original(hub):
    repo, original = UNLISTED[1]
    hub.add(repo, BNB)
    hub.add(original)
    model = SimpleNamespace(config = SimpleNamespace(_name_or_path = repo), peft_config = {})
    assert saving._gguf_repo_candidates(model) == [original + "-GGUF"]


def test_a_gpt_oss_original_is_mxfp4(hub):
    repo, original = "unsloth/gpt-oss-20b-bnb-4bit", "unsloth/gpt-oss-20b"
    hub.add(repo, BNB)
    hub.add(original, {"quant_method": "mxfp4"})
    assert merge_base(repo) == original


@pytest.mark.parametrize(
    "original",
    [
        None,
        {"model_type": "qwen3"},
        {"quant": BNB},
        {"quant": {"quant_method": "compressed-tensors"}},
        {"key": "model.layers.1.norm.weight"},
    ],
    ids = ["missing", "other architecture", "bitsandbytes", "fp8", "no text norm"],
)
def test_a_repo_that_is_not_provably_the_original_keeps_the_name(hub, original):
    repo, name = UNLISTED[1]
    hub.add(repo, BNB)
    if original is not None:
        hub.add(name, **original)
    assert merge_base(repo) == repo


def test_repos_of_others_and_listed_repos_never_ask_the_hub(hub, tmp_path):
    assert merge_base("someone/My-Model-bnb-4bit") == "someone/My-Model-bnb-4bit"
    assert (
        merge_base("unsloth/Llama-3.2-1B-Instruct-bnb-4bit").lower()
        == "unsloth/llama-3.2-1b-instruct"
    )
    assert merge_base("unsloth/Qwen4-35B-A3B") == "unsloth/Qwen4-35B-A3B"
    assert merge_base(str(tmp_path)) == str(tmp_path)
    assert hub.asked == []


def test_a_4bit_merge_and_a_4bit_load_keep_the_4bit_repo(hub):
    repo, original = UNLISTED[1]
    hub.add(repo, BNB)
    hub.add(original)
    assert saving._merge_base_model_name(repo, load_in_4bit = True) == repo
    assert loader_utils.get_model_name(repo, load_in_4bit = True) == repo
    assert loader_utils.get_model_name(repo, load_in_4bit = False) == repo
    assert hub.asked == []
