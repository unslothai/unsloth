# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    assert 'use_local_gguf(os.path.join(os.path.dirname(converter), "gguf-py"))' in source


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason = "needs /proc/self/maps")
def test_the_file_is_unmapped_before_the_replace(tmp_path, monkeypatch):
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


def _qwen35_model():
    # Qwen3.5 dense: GDN layers (fused qkv / z and b / a in current llama.cpp) and full attention; no hyper-connections.
    root = torch.nn.Module()
    inner = torch.nn.Module()
    lm = torch.nn.Module()
    linear = _layer(True)
    full = _layer(False)
    for layer in (linear, full):
        del layer.attn_hyper_connection, layer.mlp_hyper_connection
    lm.layers = torch.nn.ModuleList([linear, full])
    inner.language_model = lm
    root.model = inner
    return root


def _qwen35_lora():
    rng = np.random.default_rng(1)
    tensors = {}
    for name, rows in (
        ("blk.0.attn_qkv", _QKV),
        ("blk.0.attn_gate", _Z),
        ("blk.0.ssm_beta", _HEADS),
        ("blk.0.ssm_alpha", _HEADS),
        ("blk.0.ssm_out", _HIDDEN),
        ("blk.1.attn_q", 128),
    ):
        tensors[f"{name}.weight.lora_a"] = rng.standard_normal((4, _HIDDEN)).astype(np.float32)
        tensors[f"{name}.weight.lora_b"] = rng.standard_normal((rows, 4)).astype(np.float32)
    return tensors


def test_qwen35_keeps_the_split_lora_and_writes_the_fused_one_beside_it(tmp_path):
    model = _qwen35_model()
    model.model.language_model.layers[0].linear_attn.in_proj_b = _Lora(_HEADS)
    model.model.language_model.layers[0].linear_attn.in_proj_a = _Lora(_HEADS)
    assert gguf_packed._hf_fused_rows(model, "qwen35") == {
        "blk.0.attn_qkv_gate.weight": [_QKV, _Z],
        "blk.0.ssm_beta_alpha.weight": [_HEADS, _HEADS],
    }
    path = tmp_path / "Qwen3.5-9B-lora-f16.gguf"
    halves = _qwen35_lora()
    _write(path, halves, arch = "qwen35")
    # In place: Hub Qwen3.5 GGUFs keep the split names, so the written file must not change.
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), model) == 0
    assert set(_read(path)[0]) == set(halves)
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), model, sibling = True) == 2
    sibling = tmp_path / "Qwen3.5-9B-lora-f16-fused.gguf"
    assert gguf_packed.fused_lora_gguf_sibling(str(path)) == str(sibling)
    assert set(_read(path)[0]) == set(halves)
    out, keys = _read(sibling)
    assert {name.rsplit(".lora_", 1)[0] for name in out} == {
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.ssm_out.weight",
        "blk.1.attn_q.weight",
    }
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
    np.testing.assert_allclose(
        fused("blk.0.ssm_beta_alpha"),
        np.concatenate([half("blk.0.ssm_beta"), half("blk.0.ssm_alpha")]),
        **tol,
    )
    for stem in ("blk.0.ssm_out", "blk.1.attn_q"):
        for leaf in ("lora_a", "lora_b"):
            np.testing.assert_array_equal(
                out[f"{stem}.weight.{leaf}"], halves[f"{stem}.weight.{leaf}"]
            )


def test_sibling_only_for_qwen35_and_only_when_the_gdn_halves_are_adapted(tmp_path, monkeypatch):
    # qwen4exp Hub bases are fused: its LoRA is merged in place, never into a sibling.
    path = tmp_path / "qwen4.gguf"
    _write(path, _converter_lora())
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _model(), sibling = True) == 0
    assert not os.path.exists(gguf_packed.fused_lora_gguf_sibling(str(path)))
    # Attention and MLP only (FastLanguageModel's default targets): no sibling.
    path = tmp_path / "attn-only.gguf"
    halves = {k: v for k, v in _qwen35_lora().items() if k.startswith(("blk.0.ssm_out", "blk.1."))}
    _write(path, halves, arch = "qwen35")
    # A sibling from an earlier save with the GDN projections targeted must not outlive this one.
    open(gguf_packed.fused_lora_gguf_sibling(str(path)), "wb").close()
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _qwen35_model(), sibling = True) == 0
    assert not os.path.exists(gguf_packed.fused_lora_gguf_sibling(str(path)))
    path = tmp_path / "opt-out.gguf"
    _write(path, _qwen35_lora(), arch = "qwen35")
    monkeypatch.setenv("UNSLOTH_LORA_GGUF_FUSE", "0")
    assert gguf_packed.fuse_hf_lora_gguf_halves(str(path), _qwen35_model(), sibling = True) == 0
    assert not os.path.exists(gguf_packed.fused_lora_gguf_sibling(str(path)))


def test_save_writes_the_qwen35_sibling_after_placing_the_lora():
    import inspect

    from unsloth import save

    source = inspect.getsource(save._unsloth_save_lora_gguf)
    place = source.index("_place_gguf_output(partial_gguf, out_gguf)")
    assert source.index("fuse_hf_lora_gguf_halves(out_gguf, model, sibling = True)") > place
