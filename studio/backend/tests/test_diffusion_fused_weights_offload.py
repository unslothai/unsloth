# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A denoiser under offload hooks keeps its own weights: the hooks stream only the weights they saw at placement."""

from __future__ import annotations

import logging
import types

import pytest

from core.inference import diffusion_int8_fused as i8f
from core.inference import diffusion_memory as dm

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
zmod = pytest.importorskip("diffusers.models.transformers.transformer_z_image")


class _Denoiser(torch.nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.layers = torch.nn.ModuleList(blocks)


def _int8(model):
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    config = Int8DynamicActivationInt8WeightConfig(version = 2, set_inductor_config = False)
    quantize_(model, config, filter_fn = lambda m, _n: isinstance(m, torch.nn.Linear))
    return model


def _z_image():
    return _int8(
        _Denoiser([zmod.ZImageTransformerBlock(i, 96, 2, 2, 1e-5, True) for i in range(2)])
    )


def _offload(model):
    """Real block-level group offload with host copies (as with a copy stream), every group resident."""
    from diffusers.hooks import apply_group_offloading

    cpu = torch.device("cpu")
    apply_group_offloading(
        model,
        onload_device = cpu,
        offload_device = cpu,
        offload_type = "block_level",
        num_blocks_per_group = 1,
    )
    groups = dm._offload_groups(model)
    for g in groups:
        g.stream, g.record_stream, g.low_cpu_mem_usage = (
            types.SimpleNamespace(synchronize = lambda: None),
            True,
            True,
        )
        g.cpu_param_dict = g._init_cpu_param_dict()
    assert dm._keep_groups_resident(model, 10_000, "cpu") >= 0
    assert groups and all(g._unsloth_resident for g in groups)
    return groups


@pytest.fixture(autouse = True)
def _as_on_a_card(monkeypatch):
    """The CPU stands in for a card that passed every kernel probe."""
    from core.inference import diffusion_zimage_fused as zf

    monkeypatch.delenv(zf.ZIMAGE_FUSED_ENV, raising = False)
    monkeypatch.setattr(i8f, "resident_cuda_cards", lambda _m: (0,))
    monkeypatch.setattr(i8f, "resident_cuda_device", lambda _m: torch.device("cuda", 0))
    monkeypatch.setattr(i8f, "_device_ok", lambda _i: True)
    monkeypatch.setattr(i8f, "_act_quant_device_ok", lambda _i: False)
    monkeypatch.setattr(i8f, "_op", lambda: None)
    monkeypatch.setitem(zf._FUSION, 0, None)
    yield
    zf.uninstall()


def _fuse_qkv(model):
    from core.inference import diffusion_zimage_fused as zf
    return zf.install_modules(model)["fused_qkv"]


def _fuse_mlp(model):
    i8f._finalize(model)
    return sum(i8f._SWIGLU_ATTR in m.__dict__ for m in model.modules())


@pytest.mark.parametrize("fuse", [_fuse_qkv, _fuse_mlp], ids = ["qkv", "mlp"])
def test_the_resident_groups_can_still_stream_out(fuse, caplog):
    assert fuse(_z_image()) == 2  # without hooks the weights are joined

    model = _z_image()
    groups = _offload(model)
    before = {n: id(p) for n, p in model.named_parameters()}
    assert fuse(model) == 0
    assert {n: id(p) for n, p in model.named_parameters()} == before

    pipe = types.SimpleNamespace(components = {"transformer": model}, transformer = model)
    with caplog.at_level(logging.WARNING):
        restore = dm.release_resident_groups(pipe, 10_000, logging.getLogger("test"))
    assert restore is not None and "failed" not in caplog.text
    assert not any(g._unsloth_resident for g in groups)


def _stand_in(monkeypatch, name):
    if name == "moss":
        from core.inference import diffusion_moss_fused as mod
        from core.inference import diffusion_moss_image as moss

        block = types.SimpleNamespace(
            proj = {n: torch.nn.Linear(4, 4) for n in ("q", "k", "v", "ffn_down")},
            q_norm = torch.nn.LayerNorm(4),
            k_norm = torch.nn.LayerNorm(4),
        )
        monkeypatch.setattr(mod, "_blocks", lambda _r: [block])
        monkeypatch.setattr(mod, "_int8_runnable", lambda _l: True)
        monkeypatch.setattr(i8f, "arm_linear", lambda _d: False)
        return mod, lambda: moss.FUSED_QKV_ATTR in block.__dict__
    attn = torch.nn.Module()
    for n in ("to_q", "to_k", "to_v"):
        setattr(attn, n, torch.nn.Linear(4, 4))
    attn.to_out = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    from core.inference import diffusion_qwenimage21_fused as q21f

    monkeypatch.setattr(q21f, "_patch_prepare", lambda _l: True)
    if name == "qwen_int8":
        monkeypatch.setattr(q21f, "arch_ok", lambda *_a: True)
        monkeypatch.setattr(q21f, "_plain", lambda _l: True)
        monkeypatch.setattr(q21f, "_rotated_group", lambda _p: 0)
        monkeypatch.setattr(i8f, "arm_rotated", lambda _i: False)
        parts = [attn.to_q, attn.to_k, attn.to_v]
        monkeypatch.setattr(q21f, "_rotated_attention", lambda _r: [(attn, parts)])
        return q21f, lambda: q21f._QKV_ATTR in attn.__dict__
    from core.inference import diffusion_qwenimage21_dense_fused as dense

    fused = []
    ff = type(dense._FF_CLASS, (torch.nn.Module,), {})()
    monkeypatch.setattr(dense, "_resident_device", lambda _r: torch.device("cuda", 0))
    monkeypatch.setattr(dense, "_release_parts", lambda _r: None)
    monkeypatch.setattr(dense, "_intact", lambda _m: None)
    monkeypatch.setattr(dense, "_fuse", lambda m: fused.append(m) or True)
    monkeypatch.setattr(dense, "_test_ff", ff, raising = False)
    return dense, lambda: bool(fused)


@pytest.mark.parametrize("hooked", [False, True], ids = ["resident", "offload hooks"])
@pytest.mark.parametrize("name", ["moss", "qwen_int8", "qwen_16_bit"])
def test_the_other_models_keep_their_weights_under_hooks_too(monkeypatch, name, hooked):
    mod, joined = _stand_in(monkeypatch, name)
    root = _Denoiser([torch.nn.Linear(4, 4), getattr(mod, "_test_ff", torch.nn.Linear(4, 4))])
    if hooked:
        from core.inference import diffusion_cond_blocks as cond
        monkeypatch.setattr(cond, "_offloaded", lambda _m: "layers.0 is group offloaded")
    mod.install_modules(root)
    assert joined() is not hooked
