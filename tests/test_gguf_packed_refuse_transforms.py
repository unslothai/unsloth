# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Refuse GGUFs needing a folded transform or unknown scale layout: both used to load silently with the wrong base."""

import types

import numpy as np
import pytest
import torch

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
    pytest.importorskip("transformers.integrations.gguf.reader")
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
    pytest.importorskip("transformers.integrations.gguf.reader")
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
        _info("blk.0.other.scale", (3,)),
    )
    assert set(gp._weight_scale_tensors(header)) == {
        "blk.0.attn_q.weight",
        "blk.0.ffn_up_exps.weight",
    }


@pytest.mark.parametrize(
    "infos",
    [
        (_info("blk.0.attn_q.weight", (8, 8), 12), _info("blk.0.attn_q.scale", (8,))),
        (
            _info("blk.0.ffn_up_exps.weight", (4, 16, 8), 12),
            _info("blk.0.ffn_up_exps.scale", (4, 16)),
        ),
        (_info("blk.0.attn_q.weight", (8, 8), 12), _info("blk.0.attn_q.scale", (1,), 1)),
        (_info("blk.0.attn_q.weight", (8, 8), 12), _info("blk.0.attn_q.input_scale", (1,))),
    ],
    ids = ["per_channel", "per_channel_expert", "f16", "input_scale"],
)
def test_unknown_scale_layouts_are_refused(infos):
    with pytest.raises(NotImplementedError, match = "weight scale"):
        gp._weight_scale_tensors(_header(*infos))


def _nvfp4_blocks(
    rows,
    cols,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (rows, cols // 64, 36), dtype = torch.uint8, generator = g)
    blocks[:, :, :4] &= 0x7F
    return blocks.reshape(rows, -1)


def test_nvfp4_activation_scale_is_not_a_weight_scale():
    header = _header(
        _info("blk.0.ffn_up.weight", (8, 64), 40),
        _info("blk.0.ffn_up.scale", (1,)),
        _info("blk.0.ffn_up.input_scale", (1,)),
    )
    scales = gp._weight_scale_tensors(header)
    assert {k: v.name for k, v in scales.items()} == {"blk.0.ffn_up.weight": "blk.0.ffn_up.scale"}


def test_scaled_nvfp4_blocks_are_rearranged_without_loss():
    from unsloth.kernels import gguf_reference as ref
    from unsloth.kernels.nvfp4 import nvfp4_dequantize

    rows, cols, factor = 16, 256, 7.5e-5
    packed = _nvfp4_blocks(rows, cols)
    packed[0, 0], packed[0, 1] = 0x7F, 0  # both read as a zero scale by ggml
    codes, scale = gp._nvfp4_layout_of_gguf(packed)
    want = ref._deq_nvfp4(packed.reshape(-1, 36)).reshape(rows, cols) * factor
    got = nvfp4_dequantize(codes, scale, torch.tensor([1.0 / factor]), torch.float32)
    assert codes.numel() + scale.numel() == packed.numel()
    torch.testing.assert_close(got, want, rtol = 1e-6, atol = 0.0)


def test_nvfp4_scale_beyond_e4m3_is_left_to_the_dense_route():
    packed = _nvfp4_blocks(4, 64)
    packed[1, 2] = 0xFF
    assert gp._nvfp4_layout_of_gguf(packed) is None
