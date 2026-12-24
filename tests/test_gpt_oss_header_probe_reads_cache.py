# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A gpt-oss load asks for the checkpoint's tensor dtypes twice: read cached shards locally, and the Hub at most once."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

huggingface_hub = pytest.importorskip("huggingface_hub")
save_file = pytest.importorskip("safetensors.torch").save_file

from unsloth.models import loader_utils

REPO = "someone/gpt-oss-bnb"
OLD, NEW = "a" * 40, "b" * 40
INDEX = "model.safetensors.index.json"
SPLIT = "model.layers.0.mlp.experts.gate_up_projs.0.weight"
FUSED = "model.layers.0.mlp.experts.gate_up_proj"


def _shards(name):
    return {
        "model-00001-of-00002.safetensors": {name: torch.zeros(2, dtype = torch.uint8)},
        "model-00002-of-00002.safetensors": {
            "model.norm.weight": torch.zeros(2, dtype = torch.bfloat16),
            "lm_head.weight": torch.zeros(2, dtype = torch.float16),
        },
    }


def _hub_metadata(files):
    names = {"torch.uint8": "U8", "torch.bfloat16": "BF16", "torch.float16": "F16"}
    return SimpleNamespace(
        weight_map = {n: f for f, tensors in files.items() for n in tensors},
        files_metadata = {
            f: SimpleNamespace(
                tensors = {n: SimpleNamespace(dtype = names[str(t.dtype)]) for n, t in tensors.items()}
            )
            for f, tensors in files.items()
        },
    )


class _Hub:
    """A fake Hub of commits plus a real on-disk cache."""

    def __init__(self, monkeypatch, tmp_path):
        self.cache = str(tmp_path / "hub")
        self.commits, self.head, self.requests, self.down = {}, NEW, [], False
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            monkeypatch.delenv(key, raising = False)
        # transformers < 5.18 shape: no resolver, so the commit comes from model_info.
        monkeypatch.setattr(loader_utils, "_hub_resolve_revision", None)
        monkeypatch.setattr(loader_utils, "_hub_live_commit", self._live_commit)
        monkeypatch.setattr(huggingface_hub, "get_safetensors_metadata", self._metadata)
        monkeypatch.setattr(huggingface_hub, "file_exists", self._file_exists)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", self._download)

    def _live_commit(
        self,
        repo,
        revision = None,
        token = None,
    ):
        self.requests.append("commit")
        return None if self.down else self.head

    def _metadata(
        self,
        repo,
        revision = None,
        token = None,
    ):
        self.requests.append("headers")
        if self.down:
            raise ConnectionError("hub down")
        return _hub_metadata(self.commits[revision or self.head])

    def _file_exists(
        self,
        repo,
        filename,
        revision = None,
        token = None,
    ):
        self.requests.append("exists")
        return filename in self.commits[revision]

    def _download(self, repo, filename, **kwargs):
        raise FileNotFoundError(filename)

    def publish(
        self,
        commit,
        files,
        cached = None,
        known_absent = False,
    ):
        self.commits[commit], self.head = files, commit
        repo = os.path.join(self.cache, "models--" + REPO.replace("/", "--"))
        snapshot = os.path.join(repo, "snapshots", commit)
        os.makedirs(snapshot, exist_ok = True)
        for filename in files if cached is None else cached:
            save_file(files[filename], os.path.join(snapshot, filename))
        if "model.safetensors" not in files:
            index = {"weight_map": {n: f for f, tensors in files.items() for n in tensors}}
            with open(os.path.join(snapshot, INDEX), "w", encoding = "utf-8") as f:
                json.dump(index, f)
            if known_absent:
                marker = os.path.join(repo, ".no_exist", commit)
                os.makedirs(marker)
                open(os.path.join(marker, "model.safetensors"), "w").close()

    def load(self, **kwargs):
        self.requests.clear()
        probe = lambda: loader_utils._checkpoint_tensor_dtypes(REPO, cache_dir = self.cache, **kwargs)
        return loader_utils._load_probe_memo_scope(lambda: [probe(), probe()])()


@pytest.fixture
def hub(monkeypatch, tmp_path):
    return _Hub(monkeypatch, tmp_path)


def _expected(files):
    return {
        n: i.dtype
        for f in _hub_metadata(files).files_metadata.values()
        for n, i in f.tensors.items()
    }


@pytest.mark.parametrize("known_absent", [True, False])
def test_cached_shards_are_read_locally(hub, known_absent):
    files = _shards(SPLIT)
    hub.publish(NEW, files, known_absent = known_absent)
    assert hub.load() == [_expected(files)] * 2
    assert hub.requests == ["commit"] + ([] if known_absent else ["exists"])


def test_cached_single_file_is_read_locally(hub):
    files = {"model.safetensors": _shards(SPLIT)["model-00002-of-00002.safetensors"]}
    hub.publish(NEW, files)
    assert hub.load() == [_expected(files)] * 2
    assert hub.requests == ["commit"]


def test_partial_cache_asks_the_hub_once(hub):
    files = _shards(SPLIT)
    hub.publish(NEW, files, cached = ["model-00001-of-00002.safetensors"])
    assert hub.load() == [_expected(files)] * 2
    assert hub.requests == ["commit", "headers"]


def test_uncached_single_file_beats_a_cached_index(hub):
    files = _shards(SPLIT)
    hub.publish(NEW, files)
    single = {"model.safetensors": {FUSED: torch.zeros(2, dtype = torch.uint8)}}
    hub.commits[NEW] = single
    assert hub.load() == [_expected(single)] * 2


def test_a_truncated_cached_shard_asks_the_hub(hub):
    files = _shards(SPLIT)
    hub.publish(NEW, files, known_absent = True)
    snapshot = os.path.join(hub.cache, "models--" + REPO.replace("/", "--"), "snapshots", NEW)
    with open(os.path.join(snapshot, "model-00002-of-00002.safetensors"), "wb") as f:
        f.write(b"\xff" * 64)
    assert hub.load() == [_expected(files)] * 2
    assert "headers" in hub.requests


def test_the_next_load_sees_a_new_commit(hub):
    hub.publish(OLD, _shards(SPLIT), known_absent = True)
    assert SPLIT in hub.load()[0]
    hub.publish(NEW, _shards(FUSED), cached = [])
    assert hub.load() == [_expected(_shards(FUSED))] * 2


def test_headers_come_from_the_commit_this_load_resolved(hub, monkeypatch):
    class Resolved(str):
        resolved = OLD

    seen = []

    def resolve(
        repo,
        revision,
        cache_dir = None,
        **kwargs,
    ):
        seen.append(cache_dir)
        return Resolved("main")

    monkeypatch.setattr(loader_utils, "_ResolvedRevision", Resolved)
    monkeypatch.setattr(loader_utils, "_hub_resolve_revision", resolve)
    hub.publish(OLD, _shards(SPLIT), cached = [])
    hub.publish(NEW, _shards(FUSED), cached = [])
    assert hub.load() == [_expected(_shards(SPLIT))] * 2
    assert seen == [hub.cache]


def test_a_variant_looks_the_commit_up_once(hub, monkeypatch):
    def no_header(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(loader_utils, "_hub_safetensors_header_dtypes", no_header)
    hub.publish(NEW, _shards(SPLIT), cached = [])
    hub.load(variant = "fp16")
    assert hub.requests.count("commit") == 1


def test_a_failure_is_never_kept(hub):
    hub.publish(NEW, _shards(SPLIT), cached = [])
    hub.down = True

    def load():
        first = loader_utils._checkpoint_tensor_dtypes(REPO, cache_dir = hub.cache)
        hub.down = False
        return first, loader_utils._checkpoint_tensor_dtypes(REPO, cache_dir = hub.cache)

    first, second = loader_utils._load_probe_memo_scope(load)()
    assert first is None and second == _expected(_shards(SPLIT))


def test_index_paths_outside_the_snapshot_are_not_opened(hub, tmp_path):
    files = _shards(SPLIT)
    hub.publish(NEW, files, known_absent = True)
    snapshot = os.path.join(hub.cache, "models--" + REPO.replace("/", "--"), "snapshots", NEW)
    outside = tmp_path / "outside.safetensors"
    save_file({FUSED: torch.zeros(2, dtype = torch.uint8)}, str(outside))
    with open(os.path.join(snapshot, INDEX), "w", encoding = "utf-8") as f:
        json.dump({"weight_map": {FUSED: os.path.relpath(outside, snapshot)}}, f)
    assert hub.load() == [_expected(files)] * 2
    assert "headers" in hub.requests
