# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Host cost of fp8 loads: one safetensors index read per from_pretrained, one module name map."""

import contextvars
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

import unsloth  # noqa: F401
import huggingface_hub
from unsloth.models.loader_utils import (
    _FP8_DTYPES,
    _dequantize_leftover_fp8_params,
    _load_fp8_weight_map,
    _load_probe_memo_scope,
)

REPO = "unsloth/not-a-real-fp8-repo"
DRAFT = "unsloth/not-a-real-fp8-draft"
INDEX = "model.safetensors.index.json"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Fake Hub: `index` maps a repo to its weight map, `single` to its lone file's keys."""
    state = {
        "fetched": [],
        "parses": 0,
        "fail": 0,
        "index": {REPO: {"a.weight": "s1"}},
        "single": {},
    }

    def fake_download(repo_id, filename, **kwargs):
        state["fetched"].append(filename)
        if state["fail"]:
            state["fail"] -= 1
            raise OSError("offline")
        path = tmp_path / (repo_id.replace("/", "--") + "--" + filename)
        if filename == INDEX and repo_id in state["index"]:
            path.write_text(json.dumps({"weight_map": state["index"][repo_id]}))
        elif filename == "model.safetensors" and repo_id in state["single"]:
            save_file({key: torch.zeros(1) for key in state["single"][repo_id]}, path)
        else:
            raise FileNotFoundError(filename)
        return str(path)

    real_load = json.load

    def counting_load(f, *a, **k):
        state["parses"] += 1
        return real_load(f, *a, **k)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(json, "load", counting_load)
    return state


def _read(
    repo = REPO,
    revision = "main",
    **kw,
):
    return _load_fp8_weight_map(repo, False, None, revision, **kw)


def _one_load():
    # backfill, scale restore, leftover dequant
    return [_read(index_only = True), _read(), _read(variant = None)]


def _in_one_load(fn):
    return _load_probe_memo_scope(fn)()


def test_one_load_reads_the_index_once(hub):
    maps = _in_one_load(_one_load)
    assert maps == [{"a.weight": "s1"}] * 3
    assert hub["fetched"] == [INDEX] and hub["parses"] == 1


def test_a_caller_cannot_change_the_next_callers_map(hub):
    def load():
        for _ in range(2):
            _read()["x"] = "y"
        return _read()

    assert _in_one_load(load) == {"a.weight": "s1"}


def test_the_next_load_sees_a_new_upload(hub):
    _in_one_load(_one_load)
    hub["index"][REPO] = {"a.weight": "s2"}
    assert _in_one_load(_one_load) == [{"a.weight": "s2"}] * 3
    assert len(hub["fetched"]) == 2


def test_a_load_that_raises_leaves_nothing_behind(hub):
    def load():
        _read()
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        _in_one_load(load)
    hub["index"][REPO] = {"a.weight": "s2"}
    assert _in_one_load(_read) == {"a.weight": "s2"}


def test_outside_a_load_nothing_is_cached(hub):
    assert _one_load() == [{"a.weight": "s1"}] * 3
    assert len(hub["fetched"]) == 3 and hub["parses"] == 3


def test_a_thread_started_by_the_load_reads_for_itself(hub):
    def load():
        _read()
        hub["index"][REPO] = {"a.weight": "s2"}
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(contextvars.copy_context().run, _read).result(), _read()

    assert _in_one_load(load) == ({"a.weight": "s2"}, {"a.weight": "s1"})


def test_a_failed_read_is_not_cached(hub):
    hub["fail"] = 2  # the index and the single file
    assert _in_one_load(lambda: [_read(), _read()]) == [None, {"a.weight": "s1"}]


@pytest.mark.parametrize("local", [False, True])
def test_index_only_and_a_full_read_stay_apart_for_a_single_file(hub, tmp_path, local):
    hub["single"][DRAFT] = ["b.weight"]
    repo = DRAFT
    if local:
        repo = str(tmp_path / "local")
        os.mkdir(repo)
        save_file({"b.weight": torch.zeros(1)}, os.path.join(repo, "model.safetensors"))
    keys = {"b.weight": "model.safetensors"}
    # A local file costs no download, so `index_only` lists it too.
    listed = keys if local else None

    def load():
        return [_read(repo, index_only = i) for i in (True, False, True, False)]

    assert _in_one_load(load) == [listed, keys, listed, keys]
    assert ("model.safetensors" in hub["fetched"]) is not local


def test_two_models_in_one_load_keep_their_own_map(hub):
    hub["index"][DRAFT] = {"b.weight": "s9"}

    def load():
        nested = _load_probe_memo_scope(lambda: _read(DRAFT))
        return [_read(), nested(), _read(), _read(DRAFT)]

    base, draft = {"a.weight": "s1"}, {"b.weight": "s9"}
    assert _in_one_load(load) == [base, draft, base, draft]
    assert hub["parses"] == 2


def test_another_place_of_the_same_repo_is_read_again(hub):
    def load():
        _read()
        _read(revision = "other")
        _read(subfolder = "text")
        _read(cache_dir = "elsewhere")
        _load_fp8_weight_map(REPO, True, None, "main")
        _load_fp8_weight_map(REPO, False, "token", "main")

    _in_one_load(load)
    assert len(hub["fetched"]) == 6


@pytest.mark.skipif(not _FP8_DTYPES, reason = "torch has no float8 dtype")
def test_shared_module_keeps_its_first_name_and_dequantizes_identically(tmp_path):
    fp8 = _FP8_DTYPES[0]
    torch.manual_seed(0)
    shared = nn.Linear(8, 8, bias = False)
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    model.layers[0].proj = shared
    model.layers[1].proj = shared  # named_modules yields only layers.0.proj
    model.layers[1].own = nn.Linear(8, 8, bias = False)
    model.config = None
    tensors, expected = {}, {}
    for name in ("layers.0.proj", "layers.1.proj", "layers.1.own"):
        w = torch.randn(8, 8)
        s = w.abs().amax() / 448.0
        tensors[name + ".weight"] = (w / s).to(fp8)
        tensors[name + ".weight_scale_inv"] = s.reshape(1)
        expected[name] = (tensors[name + ".weight"].float() * s).to(torch.bfloat16)
    shared.weight = nn.Parameter(tensors["layers.0.proj.weight"], requires_grad = False)
    model.layers[1].own.weight = nn.Parameter(tensors["layers.1.own.weight"], requires_grad = False)
    save_file(tensors, os.path.join(tmp_path, "s.safetensors"))
    with open(os.path.join(tmp_path, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "s.safetensors" for k in tensors}}, f)

    done, _ = _dequantize_leftover_fp8_params(model, str(tmp_path), torch.bfloat16)
    assert done == 2
    assert torch.equal(shared.weight.detach(), expected["layers.0.proj"])
    assert torch.equal(model.layers[1].own.weight.detach(), expected["layers.1.own"])
