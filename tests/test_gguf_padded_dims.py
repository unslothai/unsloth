# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GGUF files quantized by a llama.cpp from December 2026 or later: every tensor is stored with 4 dimensions, the
missing ones as 1. transformers and the `gguf` package read a (32, 16) weight as (1, 1, 32, 16), so
`from_pretrained(..., gguf_file = ...)` failed with a reshape or size mismatch error, dense and packed."""

import pytest
import torch

gguf = pytest.importorskip("gguf")

from tests.test_gguf_load_fixes import _gguf_load, write_tiny_gguf_repo

NAME = "tiny.gguf"


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """The same tiny model twice: as llama.cpp wrote it before, and with all 4 dimensions."""
    write_tiny_gguf_repo(str(tmp_path / "short"))
    original = gguf.GGUFWriter.add_tensor

    def add_tensor(self, name, tensor, *args, **kwargs):
        shape = (1,) * (4 - tensor.ndim) + tensor.shape
        return original(self, name, tensor.reshape(shape), *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(gguf.GGUFWriter, "add_tensor", add_tensor)
        write_tiny_gguf_repo(str(tmp_path / "padded"))
    _gguf_load().require_gguf_package(NAME)  # what every Unsloth GGUF load calls first
    return tmp_path / "short", tmp_path / "padded"


def test_the_padded_file_loads_like_the_short_one(repos):
    from transformers import AutoModelForCausalLM

    ids = torch.arange(1, 13)[None]
    logits = []
    for repo in repos:
        model = AutoModelForCausalLM.from_pretrained(str(repo), gguf_file = NAME, dtype = torch.float32)
        with torch.no_grad():
            logits.append(model.eval()(input_ids = ids).logits)
    assert torch.equal(*logits)


def test_both_readers_report_the_real_shapes(repos):
    short, padded = (gguf.GGUFReader(str(repo / NAME)) for repo in repos)
    for a, b in zip(short.tensors, padded.tensors):
        assert (a.name, a.shape.tolist(), a.data.shape) == (b.name, b.shape.tolist(), b.data.shape)
        assert (a.data == b.data).all()
    try:
        from transformers.integrations.gguf.reader import GgufHeader
    except ImportError:
        return
    short, padded = (GgufHeader.from_file(str(repo / NAME)) for repo in repos)
    assert [info[:3] for info in short.tensors] == [info[:3] for info in padded.tensors]


def test_the_merged_export_matches_the_padded_tensors_to_the_layers(repos):
    from unsloth.models.gguf_stream_merge import read_gguf_layout
    short, padded = (read_gguf_layout(str(repo / NAME))["tensors"] for repo in repos)
    assert [info["ne"] for info in short] == [info["ne"] for info in padded]


def test_only_a_file_written_that_way_loses_its_ones():
    drop = _gguf_load().drop_padded_dims
    assert drop([(16, 32, 1, 1), (16, 1, 1, 1), (3, 3, 1, 8), (1, 1, 1, 1)]) == [
        (16, 32),
        (16,),
        (3, 3, 1, 8),
        (1,),
    ]
    older = [(16, 32), (3, 3, 8, 1)]
    assert drop(older) == older
