# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A split GGUF loaded by repo id must fetch its other shards from the same revision."""

import os

import pytest

pytest.importorskip("huggingface_hub")
from unsloth.models import gguf_packed  # noqa: E402


@pytest.fixture(autouse = True)
def _fresh_hub_options():
    """Real loads set _HUB_OPTIONS first; reset it so an earlier local_files_only load cannot skip the fetch."""
    token = gguf_packed._HUB_OPTIONS.set((False, None))
    try:
        yield
    finally:
        gguf_packed._HUB_OPTIONS.reset(token)


def _snapshot(tmp_path, revision = "0123456789abcdef0123456789abcdef01234567"):
    hub = tmp_path / "hub"
    folder = hub / "models--org--Model-GGUF" / "snapshots" / revision / "UD-IQ1_S"
    folder.mkdir(parents = True)
    first = folder / "Model-UD-IQ1_S-00001-of-00003.gguf"
    first.write_bytes(b"GGUF")
    return hub, revision, first


def _fake_download(
    calls,
    fail = (),
    tokens = None,
):
    tokens = [] if tokens is None else tokens

    def hf_hub_download(
        repo_id,
        filename,
        revision = None,
        cache_dir = None,
        **kwargs,
    ):
        calls.append((repo_id, filename, revision, os.fspath(cache_dir)))
        tokens.append(kwargs.get("token"))
        if filename in fail:
            raise OSError("not found")
        path = os.path.join(cache_dir, "models--org--Model-GGUF", "snapshots", revision, filename)
        with open(path, "wb") as f:
            f.write(b"GGUF")
        return path

    return hf_hub_download


def test_missing_shards_are_fetched_from_the_same_revision(tmp_path, monkeypatch):
    import huggingface_hub

    hub, revision, first = _snapshot(tmp_path)
    calls = []
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download(calls))
    paths = gguf_packed.gguf_split_paths(str(first))
    assert [os.path.basename(p) for p in paths] == [
        f"Model-UD-IQ1_S-0000{i}-of-00003.gguf" for i in (1, 2, 3)
    ]
    assert all(os.path.exists(p) for p in paths)
    assert calls == [
        (
            "org/Model-GGUF",
            f"UD-IQ1_S/Model-UD-IQ1_S-0000{i}-of-00003.gguf",
            revision,
            str(hub).replace("\\", "/"),
        )
        for i in (2, 3)
    ]


def test_a_shard_that_cannot_be_fetched_is_still_refused(tmp_path, monkeypatch):
    import huggingface_hub

    hub, revision, first = _snapshot(tmp_path)
    calls = []
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        _fake_download(calls, fail = {"UD-IQ1_S/Model-UD-IQ1_S-00003-of-00003.gguf"}),
    )
    with pytest.raises(FileNotFoundError, match = "missing Model-UD-IQ1_S-00003-of-00003.gguf"):
        gguf_packed.gguf_split_paths(str(first))
    assert len(calls) == 2


def test_offline_or_outside_the_hub_cache_never_downloads(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download(calls))
    hub, revision, first = _snapshot(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(FileNotFoundError, match = "needs all 3 shards"):
        gguf_packed.gguf_split_paths(str(first))
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    local = tmp_path / "local" / "Model-00001-of-00002.gguf"
    local.parent.mkdir()
    local.write_bytes(b"GGUF")
    with pytest.raises(FileNotFoundError, match = "needs all 2 shards"):
        gguf_packed.gguf_split_paths(str(local))
    assert calls == []


def test_local_files_only_load_never_downloads(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download(calls))
    hub, revision, first = _snapshot(tmp_path)
    gguf_packed.check_gguf_packed_request({"gguf_file": str(first), "local_files_only": True})
    try:
        with pytest.raises(FileNotFoundError, match = "needs all 3 shards"):
            gguf_packed.gguf_split_paths(str(first))
    finally:
        gguf_packed.check_gguf_packed_request({})
    assert calls == []


def test_the_load_token_reaches_the_shard_fetch(tmp_path, monkeypatch):
    import huggingface_hub

    calls, tokens = [], []
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download(calls, tokens = tokens))
    hub, revision, first = _snapshot(tmp_path)
    gguf_packed.check_gguf_packed_request({"gguf_file": str(first)}, token = "hf_private")
    try:
        gguf_packed.gguf_split_paths(str(first))
    finally:
        gguf_packed.check_gguf_packed_request({})
    assert tokens == ["hf_private", "hf_private"]


@pytest.mark.parametrize("tensors_in_first", [0, 5])
def test_an_absent_part_is_named_before_the_large_downloads(
    tmp_path, monkeypatch, tensors_in_first
):
    import struct
    from types import SimpleNamespace

    import huggingface_hub

    calls, asked = [], []
    folder = "UD-IQ1_S/Model-UD-IQ1_S-0000"

    def get_paths_info(self, repo_id, paths, **kwargs):
        asked.append((repo_id, paths, kwargs["revision"]))
        return [SimpleNamespace(path = f"{folder}2-of-00003.gguf")]

    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub.HfApi, "get_paths_info", get_paths_info)
    absent = f"{folder}3-of-00003.gguf"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download(calls, fail = {absent}))
    hub, revision, first = _snapshot(tmp_path)
    first.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, tensors_in_first, 0))
    with pytest.raises(FileNotFoundError, match = "missing Model-UD-IQ1_S-00003-of-00003.gguf"):
        gguf_packed.gguf_split_paths(str(first))
    if tensors_in_first:  # its large downloads have begun: no extra request
        assert (len(calls), asked) == (2, [])
    else:
        both = [f"{folder}{i}-of-00003.gguf" for i in (2, 3)]
        assert (calls, asked) == ([], [("org/Model-GGUF", both, revision)])
