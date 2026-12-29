# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads folders that hold two saves of a model with offload_layers and looks at the weights of the offloaded layer."""

import json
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

TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"
SHARDS, SINGLE = "200KB", "1GB"


class _Offloaded(Exception):
    """Ends the load: the layer itself needs a GPU."""


REPO, COMMIT = "someone/two-saves", "a" * 40


def _saved(
    folder,
    saves,
    names = None,
):
    """Saves other weights each time, and returns those that transformers loads of the folder."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(TINY, dtype = torch.bfloat16)
    for size in saves:
        model.save_pretrained(folder, max_shard_size = size)
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(0.5)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(folder)
    if names is not None:
        config = json.loads((folder / "config.json").read_text())
        (folder / "config.json").write_text(json.dumps({**config, "transformers_weights": names}))
    if names == "chat.safetensors":
        model.save_pretrained(folder / "x", max_shard_size = SINGLE)
        (folder / "x" / "model.safetensors").rename(folder / names)
    return AutoModelForCausalLM.from_pretrained(str(folder), dtype = torch.bfloat16).state_dict()


def _offloaded(monkeypatch, name, want, **kwargs):
    """The names of the weights of the offloaded layer that differ from `want`."""
    from transformers import modeling_utils
    from unsloth import FastLanguageModel
    from unsloth.models import _utils

    seen = {}

    def build(make, first, count, tensors, **kwargs):
        assert (first, count) == (1, 1)
        for key in want:
            if key.startswith("model.layers.1."):
                seen[key] = tensors[key]()
        raise _Offloaded

    def searched(*args, **kwargs):
        raise AssertionError("the files were searched again")

    read = _utils._checkpoint_tensors

    def checkpoint_tensors(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr("huggingface_hub.hf_hub_download", searched)
            return read(*args, **kwargs)

    monkeypatch.setattr(_utils, "build_host_layers", build)
    monkeypatch.setattr(_utils, "_checkpoint_tensors", checkpoint_tensors)
    resolve = modeling_utils._get_resolved_checkpoint_files
    with pytest.raises(_Offloaded):
        FastLanguageModel.from_pretrained(
            name,
            load_in_4bit = False,
            dtype = torch.bfloat16,
            max_seq_length = 128,
            device_map = {"": "cpu"},
            offload_layers = 1,
            **kwargs,
        )
    assert modeling_utils._get_resolved_checkpoint_files is resolve
    assert seen
    return [key for key in seen if not torch.equal(seen[key], want[key])]


@pytest.mark.parametrize(
    "saves, names",
    [
        ([SHARDS, SINGLE], None),  # the index of the first save is left, its shards are gone
        ([SINGLE, SHARDS], None),
        ([SINGLE, SHARDS], "model.safetensors.index.json"),
        ([SINGLE, SHARDS], "chat.safetensors"),
        ([SINGLE], None),
        ([SHARDS], None),
    ],
)
def test_the_offloaded_layer_comes_from_the_file_of_the_others(tmp_path, monkeypatch, saves, names):
    want = _saved(tmp_path / "model", saves, names)
    assert _offloaded(monkeypatch, str(tmp_path / "model"), want) == []


@pytest.mark.parametrize("config", [None, "of another repo"])
def test_a_hub_repo_with_two_saves(tmp_path, monkeypatch, config):
    import transformers

    repo = tmp_path / "hub" / ("models--" + REPO.replace("/", "--"))
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text(COMMIT)
    want = _saved(repo / "snapshots" / COMMIT, [SINGLE, SHARDS])
    kwargs = {}
    if config is not None:
        kwargs["config"] = transformers.AutoConfig.from_pretrained(TINY)
        kwargs["config"]._commit_hash = "b" * 40
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    hub = transformers.utils.hub  # 4.x copies both at its import
    monkeypatch.setattr(hub, "_is_offline_mode", True, raising = False)
    monkeypatch.setattr(hub, "TRANSFORMERS_CACHE", str(tmp_path / "hub"), raising = False)
    assert _offloaded(monkeypatch, REPO, want, **kwargs) == []
