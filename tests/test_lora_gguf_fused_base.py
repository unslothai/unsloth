# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A LoRA exported for a base GGUF with fused tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject, as current
llama.cpp converters write Qwen3.5 / Qwen4 GGUFs) targets those fused tensors: llama.cpp refuses a LoRA tensor the base
does not have, and the converter writes one LoRA per half."""

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from unsloth.models import gguf_packed  # noqa: E402

_ALPHA = 8.0
_HIDDEN = 64
_QKV, _Z, _HEADS = 96, 32, 4


def _write_lora_gguf(
    path,
    tensors,
    alpha = _ALPHA,
):
    writer = gguf.GGUFWriter(str(path), arch = "qwen4exp")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _converter_lora(dtype = np.float32, rank_z = 4):
    """What convert_lora_to_gguf.py writes for a GDN layer: one LoRA per half, an attention one untouched."""
    rng = np.random.default_rng(0)

    def pair(rows, rank):
        a = rng.standard_normal((rank, _HIDDEN)).astype(dtype)
        b = rng.standard_normal((rows, rank)).astype(dtype)
        return a, b

    tensors = {}
    for name, rows, rank in (
        ("blk.0.attn_qkv", _QKV, 4),
        ("blk.0.attn_gate", _Z, rank_z),
        (
            "blk.0.ssm_beta",
            _HEADS,
            4,
        ),  # ssm_alpha has no LoRA: its rows of the fused delta are zero
        ("blk.3.attn_q", 128, 4),
    ):
        tensors[f"{name}.weight.lora_a"], tensors[f"{name}.weight.lora_b"] = pair(rows, rank)
    return tensors


def _delta(
    a,
    b,
    alpha = _ALPHA,
):
    # llama.cpp: alpha / r * B @ A, r read off each tensor (B's columns).
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (alpha / b.shape[1] if alpha else 1.0) * b @ a


def _read(path):
    reader = gguf.GGUFReader(str(path))
    return {
        t.name: (gguf.quants.dequantize(t.data, t.tensor_type), t.tensor_type)
        for t in reader.tensors
    }


_FUSED = {
    "blk.0.attn_qkv_gate.weight": [_QKV, _Z],
    "blk.0.ssm_beta_alpha.weight": [_HEADS, _HEADS],
    "blk.0.hc_attn_down_inject.weight": [8, 4],  # no LoRA on either half: nothing written
}


@pytest.mark.parametrize("dtype, rank_z", [(np.float32, 4), (np.float16, 4), (np.float32, 8)])
def test_halves_become_one_lora_on_the_fused_tensor(tmp_path, dtype, rank_z):
    path = tmp_path / "adapter-lora.gguf"
    halves = _converter_lora(dtype, rank_z)
    _write_lora_gguf(path, halves)
    identity = {"file": "Base-UD-IQ1_S-00001-of-00002.gguf", "size": 1, "fused": _FUSED}
    assert gguf_packed.stamp_lora_gguf_base(path, identity, "org/Base-GGUF") is True
    out = _read(path)
    stems = {name.rsplit(".lora_", 1)[0] for name in out}
    # Every LoRA names a tensor the fused base has.
    assert stems == {
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.3.attn_q.weight",
    }

    a, b = out["blk.0.attn_qkv_gate.weight.lora_a"][0], out["blk.0.attn_qkv_gate.weight.lora_b"][0]
    assert a.shape == (4 + rank_z, _HIDDEN) and b.shape == (_QKV + _Z, 4 + rank_z)
    want = np.concatenate(
        [
            _delta(halves["blk.0.attn_qkv.weight.lora_a"], halves["blk.0.attn_qkv.weight.lora_b"]),
            _delta(
                halves["blk.0.attn_gate.weight.lora_a"], halves["blk.0.attn_gate.weight.lora_b"]
            ),
        ]
    )
    tol = 1e-5 if dtype == np.float32 else 2e-2
    np.testing.assert_allclose(_delta(a, b), want, rtol = tol, atol = tol * np.abs(want).max())

    a, b = (
        out["blk.0.ssm_beta_alpha.weight.lora_a"][0],
        out["blk.0.ssm_beta_alpha.weight.lora_b"][0],
    )
    want = np.concatenate(
        [
            _delta(halves["blk.0.ssm_beta.weight.lora_a"], halves["blk.0.ssm_beta.weight.lora_b"]),
            np.zeros((_HEADS, _HIDDEN)),
        ]
    )
    np.testing.assert_allclose(_delta(a, b), want, rtol = tol, atol = tol * np.abs(want).max())

    # A tensor the base does not fuse is written as it was.
    for leaf in ("lora_a", "lora_b"):
        got, kind = out[f"blk.3.attn_q.weight.{leaf}"]
        np.testing.assert_array_equal(got, halves[f"blk.3.attn_q.weight.{leaf}"].astype(np.float32))


def test_alpha_zero_keeps_the_unscaled_factors(tmp_path):
    # llama.cpp reads alpha = 0 as "no scaling": the fused B must not be rescaled either.
    path = tmp_path / "adapter-lora.gguf"
    halves = _converter_lora()
    _write_lora_gguf(path, halves, alpha = 0.0)
    identity = {"file": "Base.gguf", "size": 1, "fused": _FUSED}
    assert gguf_packed.stamp_lora_gguf_base(path, identity, None) is True
    out = _read(path)
    a, b = out["blk.0.attn_qkv_gate.weight.lora_a"][0], out["blk.0.attn_qkv_gate.weight.lora_b"][0]
    want = np.concatenate(
        [
            _delta(
                halves["blk.0.attn_qkv.weight.lora_a"], halves["blk.0.attn_qkv.weight.lora_b"], 0.0
            ),
            _delta(
                halves["blk.0.attn_gate.weight.lora_a"],
                halves["blk.0.attn_gate.weight.lora_b"],
                0.0,
            ),
        ]
    )
    np.testing.assert_allclose(_delta(a, b, 0.0), want, rtol = 1e-5, atol = 1e-5 * np.abs(want).max())


def test_unfused_base_keeps_the_converter_names(tmp_path):
    path = tmp_path / "adapter-lora.gguf"
    halves = _converter_lora()
    _write_lora_gguf(path, halves)
    assert gguf_packed.stamp_lora_gguf_base(path, {"file": "Base.gguf", "size": 1}, None) is True
    out = _read(path)
    assert set(out) == set(halves)
    for name, data in halves.items():
        np.testing.assert_array_equal(out[name][0], data)


def test_a_lora_that_does_not_fit_the_fused_rows_is_refused(tmp_path):
    # Writing it would hand llama.cpp a LoRA of the wrong shape: refuse loudly, never return a half-stamped file.
    path = tmp_path / "adapter-lora.gguf"
    _write_lora_gguf(path, _converter_lora())
    bad = dict(_FUSED, **{"blk.0.attn_qkv_gate.weight": [_QKV + 1, _Z]})
    with pytest.raises(RuntimeError, match = "fused tensors"):
        gguf_packed.stamp_lora_gguf_base(path, {"file": "Base.gguf", "size": 1, "fused": bad}, None)
