# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# A LoRA trained on the Hugging Face weights of Qwen4-35B-A3B (qwen4_moe) converts to one LoRA per half of the
# tensors the base GGUF stores fused (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject); llama.cpp refuses those
# names on that base. The export merges them onto the fused names, with each half's rows read from the model.

import os

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")

from unsloth.models import gguf_packed  # noqa: E402

_HIDDEN, _QKV, _Z, _HEADS, _LOWRANK, _STREAMS = 64, 96, 32, 4, 8, 4


class _Linear(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.out_features = rows


class _Lora(torch.nn.Module):
    # PEFT keeps the base module under base_layer.
    def __init__(self, rows):
        super().__init__()
        self.base_layer = _Linear(rows)


def _hc():
    hc = torch.nn.Module()
    hc.input_mix_weight_down = _Lora(_LOWRANK)
    hc.input_mix_weight_up = _Lora(_HIDDEN * _STREAMS)
    hc.block_inject_weight = _Linear(_STREAMS)
    return hc


def _layer(linear):
    layer = torch.nn.Module()
    if linear:
        attn = torch.nn.Module()
        attn.in_proj_qkv = _Lora(_QKV)
        attn.in_proj_z = _Lora(_Z)
        attn.in_proj_b = _Linear(_HEADS)
        attn.in_proj_a = _Linear(_HEADS)
        layer.linear_attn = attn
    else:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.q_proj = _Lora(128)
    layer.attn_hyper_connection = _hc()
    layer.mlp_hyper_connection = _hc()
    return layer


def _model():
    root = torch.nn.Module()
    inner = torch.nn.Module()
    lm = torch.nn.Module()
    lm.layers = torch.nn.ModuleList([_layer(True), _layer(False)])
    inner.language_model = lm
    root.model = inner
    mtp = torch.nn.Module()
    mtp.layers = torch.nn.ModuleList([_layer(True)])
    root.mtp = mtp
    return root


def _write(
    path,
    tensors,
    arch = "qwen4exp",
    alpha = 8.0,
):
    writer = gguf.GGUFWriter(str(path), arch = arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _converter_lora():
    rng = np.random.default_rng(0)
    tensors = {}
    for name, rows in (
        ("blk.0.attn_qkv", _QKV),
        ("blk.0.attn_gate", _Z),
        ("blk.0.hc_attn_down", _LOWRANK),
        ("blk.0.hc_attn_up", _HIDDEN * _STREAMS),
        ("blk.1.hc_ffn_down", _LOWRANK),
        ("blk.1.attn_q", 128),
    ):
        tensors[f"{name}.weight.lora_a"] = rng.standard_normal((4, _HIDDEN)).astype(np.float32)
        tensors[f"{name}.weight.lora_b"] = rng.standard_normal((rows, 4)).astype(np.float32)
    return tensors


def _read(path):
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: gguf.quants.dequantize(t.data, t.tensor_type) for t in reader.tensors}
    keys = set(reader.fields)
    return tensors, keys


def _delta(
    a,
    b,
    alpha = 8.0,
):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return alpha / b.shape[1] * b @ a


def test_rows_come_from_the_text_decoder_layers():
    rows = gguf_packed._hf_fused_rows(_model(), "qwen4exp")
    assert rows == {
        "blk.0.attn_qkv_gate.weight": [_QKV, _Z],
        "blk.0.ssm_beta_alpha.weight": [_HEADS, _HEADS],
        "blk.0.hc_attn_down_inject.weight": [_LOWRANK, _STREAMS],
        "blk.0.hc_ffn_down_inject.weight": [_LOWRANK, _STREAMS],
        # Full-attention layers keep their hyper connections fused, but have no GDN pairs.
        "blk.1.hc_attn_down_inject.weight": [_LOWRANK, _STREAMS],
        "blk.1.hc_ffn_down_inject.weight": [_LOWRANK, _STREAMS],
    }
    assert gguf_packed._hf_fused_rows(_model(), "llama") == {}


def test_halves_become_one_lora_on_the_fused_tensor(tmp_path):
    path = tmp_path / "Qwen4-35B-A3B-lora-f16.gguf"
    halves = _converter_lora()
    _write(path, halves)
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _model()) == 3
    out, keys = _read(path)
    stems = {name.rsplit(".lora_", 1)[0] for name in out}
    assert stems == {
        "blk.0.attn_qkv_gate.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_attn_up.weight",
        "blk.1.hc_ffn_down_inject.weight",
        "blk.1.attn_q.weight",
    }
    # Nothing records a base GGUF: the HF weights are the base.
    assert not any(k.startswith(("adapter.unsloth.", "general.base_model.")) for k in keys)
    assert gguf.Keys.Adapter.LORA_ALPHA in keys

    def fused(stem):
        return _delta(out[f"{stem}.weight.lora_a"], out[f"{stem}.weight.lora_b"])

    def half(stem):
        return _delta(halves[f"{stem}.weight.lora_a"], halves[f"{stem}.weight.lora_b"])

    tol = dict(rtol = 1e-5, atol = 1e-4)
    np.testing.assert_allclose(
        fused("blk.0.attn_qkv_gate"),
        np.concatenate([half("blk.0.attn_qkv"), half("blk.0.attn_gate")]),
        **tol,
    )
    # Only the down projection carries a LoRA: the inject rows (from the model) stay zero.
    np.testing.assert_allclose(
        fused("blk.0.hc_attn_down_inject"),
        np.concatenate([half("blk.0.hc_attn_down"), np.zeros((_STREAMS, _HIDDEN))]),
        **tol,
    )
    np.testing.assert_allclose(
        fused("blk.1.hc_ffn_down_inject"),
        np.concatenate([half("blk.1.hc_ffn_down"), np.zeros((_STREAMS, _HIDDEN))]),
        **tol,
    )
    for stem in ("blk.0.hc_attn_up", "blk.1.attn_q"):
        for leaf in ("lora_a", "lora_b"):
            np.testing.assert_array_equal(
                out[f"{stem}.weight.{leaf}"], halves[f"{stem}.weight.{leaf}"]
            )


def test_opt_out_and_other_architectures_keep_the_converter_names(tmp_path, monkeypatch):
    halves = _converter_lora()
    path = tmp_path / "other.gguf"
    _write(path, halves, arch = "qwen35")
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _model()) == 0
    assert set(_read(path)[0]) == set(halves)

    path = tmp_path / "opt-out.gguf"
    _write(path, halves)
    monkeypatch.setenv("UNSLOTH_LORA_GGUF_FUSE", "0")
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _model()) == 0
    assert set(_read(path)[0]) == set(halves)


def test_a_lora_that_does_not_fit_the_model_rows_raises(tmp_path):
    path = tmp_path / "bad.gguf"
    halves = _converter_lora()
    halves["blk.0.attn_gate.weight.lora_b"] = np.zeros((_Z + 1, 4), np.float32)
    _write(path, halves)
    with pytest.raises(ValueError, match = "does not fit"):
        gguf_packed.fuse_hf_lora_gguf_halves(str(path), _model())
    assert set(_read(path)[0]) == set(halves)


def test_save_merges_halves_only_without_a_recorded_base_gguf():
    import inspect

    from unsloth import save

    source = inspect.getsource(save._unsloth_save_lora_gguf)
    assert "fuse_hf_lora_gguf_halves(partial_gguf, model)" in source
    # Core installs have no gguf package: the converter's gguf-py must be on the path.
    assert 'use_local_gguf(os.path.join(os.path.dirname(converter), "gguf-py"))' in source


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason = "needs /proc/self/maps")
def test_the_file_is_unmapped_before_the_replace(tmp_path, monkeypatch):
    # Windows refuses os.replace onto a file still memory mapped by this process.
    path = tmp_path / "Qwen4-35B-A3B-lora-f16.gguf"
    _write(path, _converter_lora())
    real_replace = os.replace
    mapped = []

    def replace(src, dst):
        with open("/proc/self/maps") as maps:
            mapped.append(str(dst) in maps.read())
        real_replace(src, dst)

    monkeypatch.setattr(gguf_packed.os, "replace", replace)
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _model()) == 3
    assert mapped == [False]
