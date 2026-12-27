# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team.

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
WEIGHT = torch.randn(128, 64, generator = torch.Generator().manual_seed(0)).to(torch.bfloat16)
Q_PROJ = "layers.3.self_attn.q_proj.weight"


def nf4(weight):
    """Packed codes by nearest level, first value in the high half."""
    blocks = weight.float().view(-1, 64)
    blocks = blocks / blocks.abs().amax(1, keepdim = True)
    levels = torch.tensor(loader_utils._NF4_VALUES)
    codes = (blocks.reshape(-1, 1) - levels).abs().argmin(1).view(-1, 2)
    return (codes[:, 0] * 16 + codes[:, 1]).to(torch.uint8)


class Hub:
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
        weight = WEIGHT,
        prefix = "model.",
        folder = None,
    ):
        folder = folder or self.folder / repo.replace("/", "--")
        folder.mkdir(parents = True)
        config = {"model_type": model_type, **({"quantization_config": quant} if quant else {})}
        (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
        tensors = {
            "model.embed_tokens.weight": torch.zeros(3, 64),
            **({} if weight is None else {"model.layers.0.norm.weight": torch.zeros(64)}),
            "visual.norm.weight": torch.zeros(8),
            "mtp.hc_norm.weight": torch.zeros(64),
            f"{prefix}layers.1.ple.ngram_embedding.shard_0.weight": torch.ones(64).to(
                torch.float8_e4m3fn if quant is BNB else torch.bfloat16
            ),
            key: norm,
        }
        if weight is not None:
            tensors[prefix + Q_PROJ] = nf4(weight) if quant is BNB else weight
            if quant is BNB:
                state = f"{prefix}{Q_PROJ}.quant_state.bitsandbytes__nf4"
                tensors[state] = torch.zeros(1, dtype = torch.uint8)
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


@pytest.mark.parametrize("name", ["bnb-4bit", "bnb-4bit-fp8ngram"])
@pytest.mark.parametrize("changed", [False, True])
def test_the_qwen4_4bit_repo_outside_the_organisation_has_an_original(hub, changed, name):
    repo = f"danielhanchen/Qwen4-35B-A3B-unsloth-{name}"
    original = "unsloth/Qwen4-35B-A3B"
    hub.add(repo, dict(BNB))
    hub.add(original, weight = WEIGHT * 1.01 if changed else WEIGHT)
    assert merge_base(repo) == (repo if changed else original)
    assert saving._merge_base_model_name(repo, load_in_4bit = True) == repo
    other = repo.replace("danielhanchen/", "another/")
    assert merge_base(other) == other


@pytest.mark.parametrize("cached", [False, True], ids = ["by byte range", "from the cache"])
def test_shards_dtypes_and_tensor_names_may_differ(hub, cached):
    repo, original = UNLISTED[0]
    hub.cached = cached
    hub.add(
        repo,
        BNB,
        norm = NORM.to(torch.float32),
        key = "model.language_model.norm.weight",
        prefix = "model.language_model.",
        sharded = True,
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
    repo, original = "unsloth/Cosmos-Reason1-7B-unsloth-bnb-4bit", "unsloth/Cosmos-Reason1-7B"
    hub.add(repo, BNB)
    hub.add(original, norm = NORM * 1.01)
    assert merge_base(repo) == repo


def test_a_merged_lora_that_leaves_the_norms_alone_is_not_the_original(hub):
    repo, original = UNLISTED[1]
    delta = torch.outer(WEIGHT[:, 0], WEIGHT[0]).float() * 0.02
    hub.add(repo, BNB)
    hub.add(original, weight = (WEIGHT.float() + delta).to(torch.bfloat16))
    assert merge_base(repo) == repo


@pytest.mark.parametrize("changed", [False, True])
def test_a_layer_left_unquantized_is_compared_as_is(hub, changed):
    repo, original = UNLISTED[0]
    hub.add(original, weight = WEIGHT * 1.01 if changed else WEIGHT)
    hub.add(repo, dict(BNB))
    assert merge_base(repo) == (repo if changed else original)


@pytest.mark.parametrize("trained_on", ["the current weights", "older weights"])
def test_a_cached_snapshot_folder_is_compared_with_its_own_weights(hub, tmp_path, trained_on):
    repo, original = UNLISTED[1]
    hub.add(repo, BNB)
    hub.add(original)
    snapshot = tmp_path / ("models--" + repo.replace("/", "--")) / "snapshots" / ("a" * 40)
    current = trained_on == "the current weights"
    hub.add(repo, BNB, norm = NORM if current else NORM * 1.01, folder = snapshot)
    assert merge_base(str(snapshot)) == (original if current else str(snapshot))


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
        {"weight": None},
    ],
    ids = [
        "missing",
        "other architecture",
        "bitsandbytes",
        "fp8",
        "no text norm",
        "no layer weight to compare",
    ],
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
