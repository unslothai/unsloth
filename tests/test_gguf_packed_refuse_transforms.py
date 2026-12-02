# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A packed GGUF load refuses a file whose stored weights are not the base weights on their own: a folded Hadamard
transform (`prism.hadamard.*`), or a `.scale` / `.input_scale` tensor of a layout the loader does not fold. Both
used to load silently with the wrong base."""

import types

import numpy as np
import pytest

from unsloth.models import gguf_packed as gp


def _write(
    path,
    extra_kv = None,
    tensors = (),
):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "llama")
    for key, value in (extra_kv or {}).items():
        if isinstance(value, str):
            writer.add_string(key, value)
        else:
            writer.add_uint32(key, value)
    for name, array in tensors or (("token_embd.weight", np.zeros((4, 8), np.float32)),):
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def test_hadamard_folded_gguf_is_refused(tmp_path):
    path = _write(
        tmp_path / "prism.gguf",
        {
            "prism.hadamard.version": 1,
            "prism.hadamard.block_size": 1024,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        },
    )
    with pytest.raises(NotImplementedError, match = "prism.hadamard"):
        gp._gguf_architecture(path)


def test_plain_gguf_reads_its_architecture(tmp_path):
    assert gp._gguf_architecture(_write(tmp_path / "plain.gguf")) == "llama"


def _info(
    name,
    shape,
    ggml_type = 0,
):
    return types.SimpleNamespace(name = name, shape = tuple(shape), ggml_type = ggml_type)


def _header(*infos):
    return types.SimpleNamespace(tensors = infos)


def test_known_scale_layouts_are_kept():
    header = _header(
        _info("blk.0.attn_q.weight", (8, 8), 12),
        _info("blk.0.attn_q.scale", (1,)),
        _info("blk.0.ffn_up_exps.weight", (4, 16, 8), 12),
        _info("blk.0.ffn_up_exps.scale", (4,)),
        # A `.scale` with no weight beside it is not a weight scale.
        _info("blk.0.other.scale", (3,)),
    )
    assert set(gp._weight_scale_tensors(header)) == {
        "blk.0.attn_q.weight",
        "blk.0.ffn_up_exps.weight",
    }


@pytest.mark.parametrize(
    "infos",
    [
        # Per output channel (llama.cpp: one value per row).
        (_info("blk.0.attn_q.weight", (8, 8), 12), _info("blk.0.attn_q.scale", (8,))),
        # Per output channel and expert.
        (
            _info("blk.0.ffn_up_exps.weight", (4, 16, 8), 12),
            _info("blk.0.ffn_up_exps.scale", (4, 16)),
        ),
        # An F16 scale.
        (_info("blk.0.attn_q.weight", (8, 8), 12), _info("blk.0.attn_q.scale", (1,), 1)),
        # An activation scale.
        (_info("blk.0.attn_q.weight", (8, 8), 12), _info("blk.0.attn_q.input_scale", (1,))),
    ],
    ids = ["per_channel", "per_channel_expert", "f16", "input_scale"],
)
def test_unknown_scale_layouts_are_refused(infos):
    with pytest.raises(NotImplementedError, match = "weight scale"):
        gp._weight_scale_tensors(_header(*infos))
