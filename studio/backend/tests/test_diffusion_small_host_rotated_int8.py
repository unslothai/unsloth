# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Krea 2 on an fp16-only card with little host RAM: the per-row int8 build is ConvRot-rotated so its activations
can be int8 too. CPU, with an exact integer stand-in for ``torch._int_mm``."""

from __future__ import annotations

import types
import weakref

import pytest
import torch

import core.inference.diffusion_small_host as sh
import core.inference.diffusion_tp2 as tp2
from core.inference.diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation

K, N = 512, 96


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv(sh.INT8_ACT_ENV, raising = False)
    monkeypatch.setattr(sh, "_INT8_MIN_ELEMENTS", 1)
    monkeypatch.setattr(
        torch,
        "_int_mm",
        lambda a, b: (a.to(torch.int64) @ b.to(torch.int64)).to(torch.int32),
        raising = False,
    )


def _build(
    family,
    act_int8 = True,
    k = K,
    n = N,
):
    torch.manual_seed(0)
    lin = torch.nn.Linear(k, n)
    model = torch.nn.Sequential(torch.nn.Linear(k, n))
    model[0].load_state_dict(lin.state_dict())
    stats = sh.quantize_int8_weight_(
        model,
        compute_dtype = torch.float32,
        work_device = "cpu",
        act_int8 = act_int8,
        rot_group = sh.int8_act_rot_group(types.SimpleNamespace(name = family)),
    )
    return model, lin, stats


def _outlier_rows(m = 40, k = K):
    """A few channels carry most of the magnitude, as in a DiT."""
    x = torch.randn(m, k, generator = torch.Generator().manual_seed(1))
    x[:, ::97] *= 60
    return x


def _err(got, want):
    return float((got - want).norm() / want.norm())


def test_krea2_runs_int8_activations_and_is_rotated():
    krea = types.SimpleNamespace(name = "krea-2")
    assert sh.int8_act_family(krea)
    assert sh.int8_act_rot_group(krea) == 256
    for other in ("qwen-image", "qwen-image-edit", "flux.1", None):
        assert sh.int8_act_rot_group(types.SimpleNamespace(name = other)) == 0


def test_the_kill_switch_keeps_krea2_weight_only(monkeypatch):
    monkeypatch.setenv(sh.INT8_ACT_ENV, "0")
    assert not sh.int8_act_family("krea-2")
    model, _lin, stats = _build("krea-2", act_int8 = False)
    assert model[0].rot_group == 0 and not model[0].act_int8 and not stats.get("rotated")


@pytest.mark.parametrize("group", [256, 64, 16, 4])
def test_the_fast_rotation_is_the_block_hadamard(group):
    x = torch.randn(9, 512, dtype = torch.float64)
    h = build_convrot_hadamard(group, dtype = torch.float64)
    torch.testing.assert_close(sh._rotate_rows(x, group), rotate_convrot_activation(x, h, group))


def test_both_paths_of_a_rotated_layer_match_the_float_layer():
    model, lin, stats = _build("krea-2")
    new = model[0]
    assert stats["rotated"] == 1 and new.rot_group == 256 and new.act_int8
    x = torch.randn(2, 20, K)
    want = lin(x)
    assert _err(new(x), want) < 0.02  # weight-only path (a CPU input never takes the int8 GEMM)
    assert _err(new._forward_int8_act(x), want) < 0.02
    half = x.to(torch.bfloat16)
    assert _err(new(half).float(), want) < 0.05


def test_rotation_is_what_makes_outlier_activations_accurate():
    x = _outlier_rows()
    plain, lin, _ = _build("qwen-image")
    rotated, _, _ = _build("krea-2")
    want = lin(x)
    e_plain, e_rot = (_err(m[0]._forward_int8_act(x), want) for m in (plain, rotated))
    assert e_rot < 0.5 * e_plain


def test_layers_the_group_cannot_tile_stay_weight_only():
    model, _lin, stats = _build("krea-2", k = 200)
    assert stats["rotated"] == 0 and model[0].rot_group == 0 and not model[0].act_int8


def test_an_explicit_int8_request_does_not_arm_the_untiled_layers():
    model, _, _ = _build("krea-2")
    odd, _, _ = _build("krea-2", k = 200)
    both = torch.nn.ModuleList([model[0], odd[0]])
    assert sh.enable_int8_act_(both) == 1
    assert both[0].act_int8 and not both[1].act_int8
    plain, _, _ = _build("qwen-image", act_int8 = False, k = 200)
    assert sh.enable_int8_act_(plain) == 1 and plain[0].act_int8


@pytest.mark.parametrize("act", [False, True])
def test_two_card_shards_of_a_rotated_layer_give_the_whole_layer(act):
    model, lin, _ = _build("krea-2")
    whole = model[0]
    x = torch.randn(24, K)
    run = (lambda m, v: m._forward_int8_act(v)) if act else (lambda m, v: m(v))
    cols = [tp2.shard_linear(whole, 0, i, 2, "cpu") for i in range(2)]
    rows = [tp2.shard_linear(whole, 1, i, 2, "cpu") for i in range(2)]
    assert all(s.rot_group == 256 and s.act_int8 for s in cols + rows)
    assert _err(torch.cat([run(s, x) for s in cols], -1), lin(x)) < 0.02
    half = K // 2
    assert _err(run(rows[0], x[:, :half]) + run(rows[1], x[:, half:]), lin(x)) < 0.02


def test_a_row_split_through_a_rotation_group_is_refused():
    model, _, _ = _build("krea-2", k = 256)
    path = "attn.to_out.0"
    assert "ConvRot groups" in tp2._linear_refusal(model[0], path, row = (path,), int8w_ok = True)
    assert tp2._linear_refusal(model[0], "attn.to_q", row = (path,), int8w_ok = True) is None
    with pytest.raises(ValueError, match = "ConvRot group"):
        tp2.shard_linear(model[0], 1, 0, 2, "cpu")


# ------------------------------------------------------------------------- the load path a Krea 2 user takes on a T4


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(K, N)
        self.odd = torch.nn.Linear(200, N)
        self.txt_in = torch.nn.ModuleDict({"linear_1": torch.nn.Linear(K, N)})


def _load_through_the_route(monkeypatch, family):
    """``DiffusionBackend._apply_small_host_route`` on a card that passes the int8 GEMM probe; returns the converted
    layer, its float original and the number of int8 multiplies each call makes."""
    from core.inference.diffusion import DiffusionBackend

    monkeypatch.setattr(sh, "int8_act_device_ok", lambda device: True)
    gemms = []
    exact = torch._int_mm
    monkeypatch.setattr(torch, "_int_mm", lambda a, b: gemms.append(1) or exact(a, b))
    # a CPU input stands in for the card's
    monkeypatch.setattr(sh.int8_linear_class(), "_int8_act_ok", lambda self, x: bool(self.act_int8))
    torch.manual_seed(0)
    block = _Block()
    dense = torch.nn.Linear(K, N)
    dense.load_state_dict(block.to_q.state_dict())
    # the placement after the conversion is not under test
    monkeypatch.setattr(DiffusionBackend, "_small_host_encoders_resident", lambda *a, **k: None)
    monkeypatch.setattr(DiffusionBackend, "_small_host_plan", lambda self, pipe, plan, *a: plan)
    pipe = types.SimpleNamespace(transformer = block.to(torch.bfloat16))
    DiffusionBackend()._apply_small_host_route(
        pipe,
        types.SimpleNamespace(offload_policy = "group"),
        types.SimpleNamespace(storage_dtypes = {"transformer": "bfloat16"}, reason = "test"),
        types.SimpleNamespace(torch_device = "cpu"),
        torch.float32,
        types.SimpleNamespace(name = family),
        types.SimpleNamespace(info = lambda *a: None),
    )
    return pipe.transformer, dense, gemms


def test_a_krea2_load_multiplies_in_int8_instead_of_widening_its_weights(monkeypatch):
    block, dense, gemms = _load_through_the_route(monkeypatch, "krea-2")
    x = _outlier_rows()
    out = block.to_q(x)
    assert len(gemms) == 1, "the int8 weights were widened to float32 for the call"
    assert _err(out, dense(x)) < 0.05
    block.odd(torch.randn(20, 200))
    assert len(gemms) == 1  # 200 inputs do not tile the rotation: weight-only, as before


def test_a_krea2_load_keeps_its_prompt_layers_as_they_were(monkeypatch):
    on = _load_through_the_route(monkeypatch, "krea-2")
    monkeypatch.setenv(sh.INT8_ACT_ENV, "0")
    off = _load_through_the_route(monkeypatch, "krea-2")
    x = _outlier_rows()
    assert torch.equal(on[0].txt_in["linear_1"](x), off[0].txt_in["linear_1"](x))
    assert not on[2]


def test_the_weight_only_names_exist_in_krea2():
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "Krea2Transformer2DModel"):
        pytest.skip(reason = "this diffusers version has no Krea2Transformer2DModel")
    with torch.device("meta"):
        dit = diffusers.Krea2Transformer2DModel(num_layers = 1)
    names = [n for n, m in dit.named_modules() if type(m) is torch.nn.Linear]
    prefixes = sh.int8_act_weight_only(types.SimpleNamespace(name = "krea-2"))
    assert prefixes and all(any(n.startswith(p) for n in names) for p in prefixes)
    assert not any(n.startswith(prefixes) for n in names if n.startswith("transformer_blocks."))


def test_a_krea2_load_with_the_switch_off_is_the_old_build(monkeypatch):
    monkeypatch.setenv(sh.INT8_ACT_ENV, "0")
    block, dense, gemms = _load_through_the_route(monkeypatch, "krea-2")
    x = _outlier_rows()
    w = dense.weight.detach().to(torch.bfloat16).float()
    scale = w.abs().amax(1, keepdim = True) / 127.0
    old = torch.nn.functional.linear(
        x, torch.round(w / scale).clamp(-127, 127) * scale, dense.bias.to(torch.bfloat16).float()
    )
    torch.testing.assert_close(block.to_q(x), old)
    assert not gemms


def test_a_qwen_image_load_is_unchanged(monkeypatch):
    block, _dense, gemms = _load_through_the_route(monkeypatch, "qwen-image")
    block.to_q(_outlier_rows())
    block.odd(torch.randn(20, 200))
    assert len(gemms) == 2


# ----------------------------------------------------------------------- layers that read the same rows


def _tiny_krea2(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "Krea2Transformer2DModel"):
        pytest.skip(reason = "the installed diffusers has no Krea 2")
    from core.inference import diffusion_krea2_prefix_kv as pkv

    torch.manual_seed(0)
    dit = diffusers.Krea2Transformer2DModel(
        in_channels = 8,
        num_layers = 2,
        attention_head_dim = 16,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        intermediate_size = 128,
        timestep_embed_dim = 16,
        text_hidden_dim = 32,
        num_text_layers = 3,
        text_num_attention_heads = 2,
        text_num_key_value_heads = 2,
        text_intermediate_size = 32,
        num_layerwise_text_blocks = 1,
        num_refiner_text_blocks = 1,
        axes_dims_rope = (4, 6, 6),
    ).eval()
    with torch.no_grad():
        for param in dit.parameters():
            param.normal_(0, 0.05)
    assert pkv.install(dit) == 2
    sh.quantize_int8_weight_(
        dit, compute_dtype = torch.float32, work_device = "cpu", act_int8 = True, rot_group = 16
    )
    monkeypatch.setattr(sh.int8_linear_class(), "_int8_act_ok", lambda self, x: bool(self.act_int8))
    # in the order of a load: convert, share, split
    assert pkv.share_small_host_int8(dit) == 2
    monkeypatch.setattr(sh, "_INT8_ACT_COUNTS", {"int8_act": 0, "dequant": 0})
    return dit, pkv


def _krea2_inputs():
    g = torch.Generator().manual_seed(1)
    hh, ww = torch.meshgrid(torch.arange(4), torch.arange(4), indexing = "ij")
    grid = torch.stack([torch.zeros_like(hh), hh, ww], dim = -1).reshape(-1, 3)

    return dict(
        hidden_states = torch.randn(1, 16, 8, generator = g),
        encoder_hidden_states = torch.randn(1, 12, 3, 32, generator = g),
        timestep = torch.full((1,), 0.5),
        position_ids = torch.cat([torch.zeros(12, 3, dtype = grid.dtype), grid]),
        encoder_attention_mask = torch.ones(1, 12, dtype = torch.bool),
        return_dict = False,
    )


@pytest.mark.parametrize("two_cards", [False, True])
def test_layers_with_the_same_input_prepare_it_once(monkeypatch, two_cards):
    dit, pkv = _tiny_krea2(monkeypatch)
    cls, prepared = sh.int8_linear_class(), []
    rows = cls._int8_rows
    monkeypatch.setattr(cls, "_int8_rows", lambda self, x: prepared.append(1) or rows(self, x))
    if two_cards:
        tp2.install(dit, [torch.device("cpu")] * 2)

    def run():
        prepared.clear()
        sh._INT8_ACT_COUNTS["int8_act"] = 0
        with torch.no_grad():
            out = dit(**_krea2_inputs())[0]
        return out, len(prepared), sh._INT8_ACT_COUNTS["int8_act"]

    try:
        with monkeypatch.context() as m:
            m.setattr(sh, "shared_int8_linears", lambda *a: None)
            want, each, calls = run()
        got, once, calls_shared = run()
    finally:
        pkv.uninstall_swiglu_shared()
    assert torch.equal(got, want)
    # per block and card: four projections and gate / up
    assert each - once == 2 * (1 + two_cards) * (3 + 1)
    assert calls_shared == calls


def test_shared_outputs_are_freed_before_the_next_layer(monkeypatch):
    dit, pkv = _tiny_krea2(monkeypatch)
    block, made, alive = dit.transformer_blocks[0], {}, {}
    cls = sh.int8_linear_class()
    act = cls._forward_int8_act

    def record(
        self,
        x,
        rows = None,
    ):
        out = act(self, x, rows)
        made[id(self)] = weakref.ref(out)
        return out

    def probe(key, layers):
        def hook(module, args):
            alive[key] = [made[id(m)]() is not None for m in layers]

        return hook

    monkeypatch.setattr(cls, "_forward_int8_act", record)
    attn = block.attn
    attn.to_out[0].register_forward_pre_hook(probe("attn", (attn.to_q, attn.to_k, attn.to_v)))
    block.ff.down.register_forward_pre_hook(probe("ff", (block.ff.up,)))
    try:
        with torch.no_grad():
            dit(**_krea2_inputs())
    finally:
        pkv.uninstall_swiglu_shared()
    assert alive == {"attn": [False] * 3, "ff": [False]}


def test_a_hooked_layer_keeps_its_own_forward(monkeypatch):
    """An offload hook on one layer must see its call, so the whole group runs on its own."""
    dit, pkv = _tiny_krea2(monkeypatch)
    ff, seen = dit.transformer_blocks[0].ff, []
    x = torch.randn(1, 20, ff.up.in_features)
    try:
        with torch.no_grad():
            assert sh.shared_int8_linears(x, (ff.gate, ff.up)) is not None
            ff.up.register_forward_pre_hook(lambda module, args: seen.append(1))
            assert sh.shared_int8_linears(x, (ff.gate, ff.up)) is None
            ff(x)
    finally:
        pkv.uninstall_swiglu_shared()
    assert seen == [1]
