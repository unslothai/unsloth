# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import errno
import io
import json
import math
import os
import struct
import sys

import numpy as np
import pytest

from core.inference import diffusion_lora as dl

try:
    from .test_sd_cpp_flux1_lora import _read_safetensors, _stage, _write_safetensors
except ImportError:
    from test_sd_cpp_flux1_lora import _read_safetensors, _stage, _write_safetensors

H, RANK = 8, 2
REAL_WIDTH = dict(dl._NATIVE_LORA_WIDTH)


@pytest.fixture(autouse = True)
def _small_layers(monkeypatch):
    monkeypatch.setattr(dl, "_NATIVE_LORA_WIDTH", dict.fromkeys(REAL_WIDTH, H))


def _pair(
    stem,
    down = "lora_A.weight",
    up = "lora_B.weight",
    rows = H,
):
    rng = np.random.default_rng(len(stem))
    return {f"{stem}.{down}": rng.random((RANK, H)), f"{stem}.{up}": rng.random((rows, RANK))}


def _config(**fields):
    saved = {f"transformer.{k}": v for k, v in fields.items()}
    return {"format": "pt", "lora_adapter_metadata": json.dumps(saved)}


def _staged(
    tmp_path,
    tensors,
    family,
    metadata = None,
):
    src = tmp_path / "a.safetensors"
    _write_safetensors(src, tensors, metadata)
    out = _stage(tmp_path, src, family)[0].path
    return os.path.samefile(out, src), _read_safetensors(out)[1]


@pytest.mark.parametrize(
    "family",
    ["flux.3-klein", "flux.3-klein-base", "moss-image", "qwen-image", "qwen-image-edit", "krea-2"],
)
def test_the_native_engine_offers_loras(family):
    why = dl.lora_unavailable_reason(
        engine = "sd_cpp", family = family, model_kind = "gguf", transformer_quant = None
    )
    assert why is None


@pytest.mark.parametrize(
    "family, key, staged",
    [
        ("moss-image", "diffusion_model.layers.0.proj.o", None),
        ("moss-image", "diffusion_model.layers.0.proj.qkv", None),
        ("moss-image", "transformer.layers.0.proj.ffn_down", None),
        ("flux.3-klein", "transformer.mode_blocks.image.0.attn.to_q", None),
        ("flux.3-klein", "diffusion_model.content_mode_blocks.image.0.q_proj", None),
        ("moss-image", "layers.0.proj.o", "transformer.layers.0.proj.o"),
        (
            "flux.3-klein-base",
            "mode_blocks.image.0.ff.linear_in",
            "transformer.mode_blocks.image.0.ff.linear_in",
        ),
        ("flux.3-klein-base", "x_embedders.image", "diffusion_model.emb_in.image"),
        ("flux.3-klein", "transformer.context_embedder", "diffusion_model.txt_in"),
        (
            "flux.3-klein",
            "early_stream_modulations.image_cond.linear",
            "diffusion_model.early_stream_modulations.image_cond.lin",
        ),
        ("flux.3-klein", "transformer.proj_out", "diffusion_model.final_layer.image.linear"),
        (
            "flux.3-klein",
            "transformer.target_timestep_embedder.linear_2",
            "diffusion_model.ref_time_in.out_layer",
        ),
        ("qwen-image", "transformer.transformer_blocks.0.attn.to_q", None),
        ("qwen-image", "diffusion_model.transformer_blocks.0.img_mlp.net.0.proj", None),
        (
            "qwen-image-edit",
            "transformer_blocks.0.txt_mod.1",
            "transformer.transformer_blocks.0.txt_mod.1",
        ),
        ("qwen-image-edit", "proj_out", "transformer.proj_out"),
        (
            "qwen-image-edit",
            "base_model.model.transformer_blocks.0.attn.add_k_proj",
            "transformer.transformer_blocks.0.attn.add_k_proj",
        ),
        ("krea-2", "diffusion_model.blocks.0.attn.wq", None),
        ("krea-2", "transformer.text_fusion.projector", None),
        ("krea-2", "diffusion_model.last.modulation.lin", None),
        (
            "krea-2",
            "diffusion_model.blocks.0.attn.qknorm.knorm",
            "diffusion_model.blocks.0.attn.qknorm.knorm.scale",
        ),
        ("krea-2", "diffusion_model.blocks.0.mod", "diffusion_model.blocks.0.mod.lin"),
        ("krea-2", "blocks.0.mlp.up", "transformer.blocks.0.mlp.up"),
        (
            "krea-2",
            "diffusion_model.txtfusion.refiner.blocks.0.attn.wq",
            "diffusion_model.txtfusion.refiner_blocks.0.attn.wq",
        ),
        (
            "krea-2",
            "transformer_blocks.0.attn.to_gate",
            "transformer.transformer_blocks.0.attn.to_gate",
        ),
        ("flux.2-klein", "transformer.transformer_blocks.0.attn.to_out.0", None),
        ("flux.2-klein", "diffusion_model.double_blocks.0.img_attn.qkv", None),
        ("qwen-image-2.1", "diffusion_model.img_in", None),
        ("z-image", "diffusion_model.layers.0.attention.qkv", None),
        (
            "flux.2-klein",
            "transformer.single_transformer_blocks.19.attn.to_qkv_mlp_proj",
            "transformer.single_blocks.19.linear1",
        ),
        (
            "flux.2-klein",
            "single_transformer_blocks.47.attn.to_out",
            "transformer.single_blocks.47.linear2",
        ),
        (
            "flux.2-klein",
            "transformer.transformer_blocks.4.ff.linear_in",
            "transformer.double_blocks.4.img_mlp.0",
        ),
        (
            "flux.2-klein",
            "diffusion_model.transformer_blocks.4.ff_context.linear_out",
            "transformer.double_blocks.4.txt_mlp.2",
        ),
        (
            "flux.2-klein",
            "base_model.model.double_blocks.0.img_attn.qkv",
            "transformer.double_blocks.0.img_attn.qkv",
        ),
        ("flux.2-klein", "context_embedder", "transformer.txt_in"),
        (
            "flux.2-dev",
            "transformer.time_guidance_embed.guidance_embedder.linear_2",
            "transformer.guidance_in.out_layer",
        ),
        (
            "flux.2-klein",
            "transformer.single_stream_modulation.linear",
            "transformer.single_stream_modulation.lin",
        ),
        (
            "flux.2-klein",
            "lycoris_single_transformer_blocks_9_attn_to_qkv_mlp_proj",
            "transformer.single_blocks.9.linear1",
        ),
        ("qwen-image-2.1", "transformer.transformer_blocks.0.img_mlp.gate_layer", None),
        ("qwen-image-2.1", "img_in", "transformer.img_in"),
        ("qwen-image-2.1", "norm_out.linear", "transformer.norm_out.linear"),
        (
            "qwen-image-2.1",
            "time_text_embed.timestep_embedder.linear_1",
            "transformer.time_text_embed.timestep_embedder.linear_1",
        ),
        (
            "qwen-image-2.1",
            "lora_unet_transformer_blocks_3_img_mlp_gate_layer",
            "transformer.transformer_blocks.3.img_mlp.gate_layer",
        ),
        ("z-image", "transformer.layers.0.attention.to_out.0", None),
        (
            "z-image",
            "lora_unet_layers_12_feed_forward_w1",
            "transformer.layers.12.feed_forward.w1",
        ),
        (
            "z-image",
            "lora_unet_noise_refiner_1_adaLN_modulation_0",
            "transformer.noise_refiner.1.adaLN_modulation.0",
        ),
        (
            "z-image",
            "lora_unet__context_refiner_0_attention_to_out_0",
            "transformer.context_refiner.0.attention.to_out.0",
        ),
    ],
)
def test_published_names_reach_sdcpp(tmp_path, family, key, staged):
    original = _pair(key)
    linked, tensors = _staged(tmp_path, original, family)
    assert linked is (staged is None)
    for part in ("lora_A.weight", "lora_B.weight"):
        want = original[f"{key}.{part}"].astype(np.float32)
        assert np.array_equal(tensors[f"{staged or key}.{part}"], want)


@pytest.mark.parametrize(
    "family, key",
    [
        ("qwen-image", "lora_unet_transformer_blocks_0_attn_to_add_out"),
        ("qwen-image-edit", "lycoris_transformer_blocks_0_img_mlp_net_2"),
        ("krea-2", "lora_unet_blocks_0_attn_wq"),
    ],
)
def test_underscore_names_go_to_sdcpp_as_published(tmp_path, family, key):
    original = {**_pair(key, "lora_down.weight", "lora_up.weight"), f"{key}.alpha": np.ones(1)}
    linked, tensors = _staged(tmp_path, original, family)
    assert linked and set(tensors) == set(original)


@pytest.mark.parametrize(
    "family, layer",
    [
        ("qwen-image", "img_in"),
        ("qwen-image-edit", "time_text_embed.timestep_embedder.linear_1"),
        ("qwen-image", "norm_out.linear"),
        ("krea-2", "transformer_blocks.0.attn.to_gate"),
        ("krea-2", "text_fusion.refiner_blocks.1.attn.to_gate"),
        ("krea-2", "time_embed.linear_1"),
        ("flux.1", "context_embedder"),
        ("flux.1", "time_text_embed.text_embedder.linear_2"),
        ("flux.1", "transformer_blocks.0.attn.norm_added_k"),
    ],
)
@pytest.mark.parametrize("prefix", ["lora_unet_", "lycoris_"])
def test_underscores_the_engine_would_split_become_layer_names(tmp_path, family, layer, prefix):
    names = ("lora_down.weight", "lora_up.weight")
    same, out = _staged(tmp_path, _pair(prefix + layer.replace(".", "_"), *names), family)
    assert not same and set(out) == {f"transformer.{layer}.{part}" for part in names}


@pytest.mark.parametrize(
    "family, layer",
    [
        ("qwen-image", "proj_out"),
        ("krea-2", "text_fusion.layerwise_blocks.0.ff.up"),
        ("krea-2", "blocks.0.attn.wq"),
        ("flux.1", "x_embedder"),
        ("flux.1", "double_blocks.0.img_attn.qkv"),
    ],
)
def test_lycoris_layers_outside_the_transformer_blocks_get_the_engines_prefix(family, layer):
    key = f"lycoris_{layer.replace('.', '_')}.lokr_w1"
    assert dl.native_lora_key(key, family) == f"transformer.{layer}.lokr_w1"
    kept = "lycoris_transformer_blocks_0_attn_to_q.lokr_w1"
    assert dl.native_lora_key(kept, family) == kept


@pytest.mark.parametrize("family", ["flux.2-klein", "qwen-image", "krea-2", "flux.1"])
def test_lowercase_a_and_b_reach_the_engine(tmp_path, family):
    layer = "transformer.transformer_blocks.0.attn.to_q"
    tensors = _pair(layer, "lora_a.weight", "lora_b.weight")
    if family.startswith("flux"):
        for other in "kv":
            tensors |= _pair(f"{layer[:-1]}{other}", "lora_a.weight", "lora_b.weight")
    same, out = _staged(tmp_path, tensors, family)
    assert not same and len(out) == len(tensors)
    assert {name.rsplit(".", 2)[1] for name in out} == {"lora_A", "lora_B"}


@pytest.mark.parametrize("small", [False, True])
def test_lowercase_names_keep_the_scale_and_the_row_order(tmp_path, small):
    parts = [f"lora_{c.lower() if small else c}.weight" for c in "AB"]
    tensors = _pair("transformer.norm_out.linear", *parts)
    _, out = _staged(tmp_path, tensors, "flux.1", _config(r = RANK, lora_alpha = 4 * RANK))
    up = tensors[f"transformer.norm_out.linear.{parts[1]}"].astype(np.float32)
    want = np.concatenate([up[H // 2 :], up[: H // 2]])
    assert np.array_equal(out["transformer.norm_out.linear.lora_B.weight"], want)
    assert out["transformer.norm_out.linear.scale"] == [4.0]


@pytest.mark.parametrize(
    "family, stem, k",
    [
        ("flux.2-klein", "lora_unet_transformer_blocks_0_attn_to_", "transformer.transformer_blocks.0.attn.to_k"),
        ("flux.1", "transformer.transformer_blocks.0.attn.to_", "transformer.transformer_blocks.0.attn.to_k"),
        ("flux.1", "lora_unet_transformer_blocks_0_attn_to_", "lora_unet_transformer_blocks_0_attn_to_k"),
    ],
)  # fmt: skip
def test_a_file_with_only_q_and_v_is_completed_and_keeps_its_alpha(tmp_path, family, stem, k):
    tensors = {}
    for layer in "qv":
        tensors |= _pair(stem + layer, "lora_down.weight", "lora_up.weight")
        tensors[f"{stem}{layer}.alpha"] = np.ones(1)
    _, out = _staged(tmp_path, tensors, family)
    assert len(out) == 8 and sum(key.endswith(".alpha") for key in out) == 2
    assert not out[f"{k}.lora_A.weight"].any() and not out[f"{k}.lora_B.weight"].any()


def test_a_local_file_is_checked_without_pytorch(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    src = tmp_path / "a.safetensors"
    _write_safetensors(src, _pair("transformer.transformer_blocks.0.attn.to_q"), {"format": "pt"})
    shapes = dl.lora_file_shapes(str(src))
    assert sorted(map(tuple, shapes.values())) == [(RANK, H), (H, RANK)]


@pytest.mark.parametrize("damage", [lambda raw: raw[:-1], lambda raw: raw[:40], lambda raw: b""])
def test_a_cut_off_file_is_refused_when_its_header_is_read(tmp_path, damage):
    src = tmp_path / "a.safetensors"
    _write_safetensors(src, _pair("transformer.transformer_blocks.0.attn.to_q"), None)
    src.write_bytes(damage(src.read_bytes()))
    with pytest.raises(ValueError, match = "a.safetensors is not a complete .safetensors file"):
        dl.lora_file_shapes(str(src))


def test_the_older_diffusers_names_are_a_lora_not_a_replaced_layer(tmp_path):
    key = "transformer.transformer_blocks.0.attn.to_k"
    original = _pair(key, "lora.down.weight", "lora.up.weight")
    assert _staged(tmp_path, original, "qwen-image-edit")[0]
    _linked, tensors = _staged(tmp_path, original, "qwen-image-edit", _config(lora_alpha = 1, r = RANK))
    assert tensors[f"{key}.scale"] == pytest.approx(0.5)


def test_every_flux3_layer_name_is_the_inverse_of_the_diffusers_loader_table():
    from core.inference.diffusion_lora_files import flux3_module_name
    for old in dl._FLUX3_NATIVE_LAYERS:
        key = dl.native_lora_key(f"transformer.{old}x", "flux.3-klein")
        native = key.removeprefix("diffusion_model.").removesuffix(".x")
        assert flux3_module_name(native)[0] == old.rstrip(".")


def test_kohya_moss_names_reach_sdcpp(tmp_path):
    original = {
        **_pair("lora_unet_layers_3_proj_ffn_up_gate", "lora_down.weight", "lora_up.weight"),
        "lora_unet_layers_3_proj_ffn_up_gate.alpha": np.ones(1),
        **_pair("lora_unet_layers_3_proj_qkv", "lora_down.weight", "lora_up.weight", 3 * H),
    }
    _linked, tensors = _staged(tmp_path, original, "moss-image")
    assert set(tensors) == {
        "transformer.layers.3.proj.ffn_up_gate.lora_A.weight",
        "transformer.layers.3.proj.ffn_up_gate.lora_B.weight",
        "transformer.layers.3.proj.ffn_up_gate.alpha",
        "transformer.layers.3.proj.qkv.lora_A.weight",
        "transformer.layers.3.proj.qkv.lora_B.weight",
    }


@pytest.mark.parametrize(
    "down, part",
    [
        ("lora_A.weight", "lora_B.weight"),
        ("lora_A.default.weight", "lora_B.default.weight"),
        ("lora.down.weight", "lora.up.weight"),
    ],
)
def test_the_final_adaln_rows_change_order_with_the_name(tmp_path, down, part):
    key = "norm_out.linear"
    original = {**_pair(key, down, part, 2 * H), **_pair("proj_out")}
    _linked, tensors = _staged(tmp_path, original, "flux.3-klein")
    scale, shift = np.split(original[f"{key}.{part}"].astype(np.float32), 2)
    staged = part.replace("lora.up", "lora_B")
    got = tensors[f"diffusion_model.final_layer.image.adaLN_modulation.1.{staged}"]
    assert np.array_equal(got, np.concatenate([shift, scale]))
    want = original["proj_out.lora_B.weight"].astype(np.float32)
    assert np.array_equal(tensors["diffusion_model.final_layer.image.linear.lora_B.weight"], want)


@pytest.mark.parametrize(
    "family, staged",
    [
        ("flux.1", "transformer.norm_out.linear"),
        ("flux.1-kontext", "transformer.norm_out.linear"),
        ("flux.2-klein", "transformer.final_layer.adaLN_modulation.1"),
    ],
)
def test_the_final_rows_of_flux1_and_flux2_change_order_too(tmp_path, family, staged):
    original = _pair("transformer.norm_out.linear", rows = 2 * H)
    _linked, tensors = _staged(tmp_path, original, family)
    scale, shift = np.split(
        original["transformer.norm_out.linear.lora_B.weight"].astype(np.float32), 2
    )
    assert np.array_equal(tensors[f"{staged}.lora_B.weight"], np.concatenate([shift, scale]))


def test_flux2_with_only_q_and_v_is_completed(tmp_path):
    block = "transformer.transformer_blocks.0.attn."
    original = {**_pair(f"{block}to_q"), **_pair(f"{block}to_v")}
    _linked, tensors = _staged(tmp_path, original, "flux.2-klein")
    assert not tensors[f"{block}to_k.lora_A.weight"].any()


@pytest.mark.parametrize("names", [("lora_A", "lora_B"), ("lora.down", "lora.up")])
@pytest.mark.parametrize("prefix", ["transformer.", "diffusion_model.", ""])
def test_a_partly_targeted_fused_qkv_is_completed(tmp_path, prefix, names):
    parts = [f"{name}.weight" for name in names]
    original = {
        **_pair(f"{prefix}layers.0.proj.q", *parts),
        **_pair(f"{prefix}layers.0.proj.v", *parts),
    }
    _linked, tensors = _staged(tmp_path, original, "moss-image")
    lead = f"{prefix or 'transformer.'}layers.0.proj."
    assert not tensors[f"{lead}k.lora_A.weight"].any()
    assert tensors[f"{lead}k.lora_B.weight"].shape == (H, 1)
    want = original[f"{prefix}layers.0.proj.v.{parts[1]}"].astype(np.float32)
    assert np.array_equal(tensors[f"{lead}v.lora_B.weight"], want)


@pytest.mark.parametrize("family", ["flux.1", "flux.3-klein", "moss-image"])
@pytest.mark.parametrize(
    "fields, scale",
    [
        ({"lora_alpha": RANK, "r": RANK}, None),
        ({"lora_alpha": 1, "r": RANK}, 0.5),
        ({"lora_alpha": 8, "r": RANK}, 4.0),
        ({"lora_alpha": 8, "r": RANK, "use_rslora": True}, 8 / math.sqrt(RANK)),
        ({"lora_alpha": 8, "r": RANK, "alpha_pattern": {"layers.0.proj.o": 6}}, 3.0),
    ],
)
def test_the_scale_diffusers_stores_reaches_sdcpp(tmp_path, family, fields, scale):
    key = "transformer.layers.0.proj.o"
    if family.startswith("flux.3"):
        key = "transformer.mode_blocks.image.0.attn.to_q"
        fields = {
            k: {"mode_blocks.image.0.attn.to_q": 6} if k == "alpha_pattern" else v
            for k, v in fields.items()
        }
    elif family == "flux.1":
        key = "transformer.transformer_blocks.0.attn.to_out.0"
        fields = {
            k: {"transformer_blocks.0.attn.to_out.0": 6} if k == "alpha_pattern" else v
            for k, v in fields.items()
        }
    linked, tensors = _staged(tmp_path, _pair(key), family, _config(**fields))
    if scale is None:
        assert linked
    else:
        assert tensors[f"{key}.scale"] == pytest.approx(scale)
        assert f"{key}.alpha" not in tensors


@pytest.mark.parametrize(
    "dtype, raw", [("F32", "<f"), ("F16", "<e"), ("BF16", None), ("F64", "<d")]
)
def test_the_alpha_of_a_rank_one_layer_is_stored_as_a_scale(tmp_path, dtype, raw):
    """sd.cpp reads the rank of a [1, width] matrix as its width, so the alpha alone would all but disable it."""
    key = "transformer.layers.0.proj.o"
    data = struct.pack("<f", 0.5)[2:] if raw is None else struct.pack(raw, 0.5)
    header = {
        f"{key}.lora_A.weight": _entry(0, 32, shape = (1, 8)),
        f"{key}.lora_B.weight": _entry(32, 64, shape = (8, 1)),
        f"{key}.alpha": {**_entry(64, 64 + len(data), shape = ()), "dtype": dtype},
    }
    src = tmp_path / "a.safetensors"
    _raw(src, header, b"\0" * 64 + data)
    staged = _stage(tmp_path, src, "moss-image")[0].path
    header_len, got = dl._read_safetensors_header(staged)
    start, end = got[f"{key}.scale"]["data_offsets"]
    with open(staged, "rb") as f:
        assert struct.unpack("<f", f.read()[8 + header_len + start :][: end - start]) == (0.5,)


@pytest.mark.parametrize(
    "key, staged",
    [
        ("transformer.context_embedder", "diffusion_model.txt_in"),
        ("proj_out", "diffusion_model.final_layer.image.linear"),
        ("mode_blocks.image.0.attn.to_q", "transformer.mode_blocks.image.0.attn.to_q"),
    ],
)
def test_a_per_layer_alpha_is_found_under_the_name_the_file_uses(tmp_path, key, staged):
    name = key.removeprefix("transformer.")
    metadata = _config(lora_alpha = 8, r = RANK, alpha_pattern = {name: 1})
    _linked, tensors = _staged(tmp_path, _pair(key), "flux.3-klein", metadata)
    assert tensors[f"{staged}.scale"] == pytest.approx(0.5)


@pytest.mark.parametrize("extra", [{"alpha": "4"}, {"baked_scale": "1"}])
def test_a_scale_sdcpp_reads_itself_is_left_alone(tmp_path, extra):
    metadata = {**_config(lora_alpha = 8, r = RANK), **extra}
    assert _staged(tmp_path, _pair("transformer.layers.0.proj.o"), "moss-image", metadata)[0]


def test_an_alpha_in_the_file_wins_over_the_metadata(tmp_path):
    tensors = {**_pair("layers.0.proj.o"), "layers.0.proj.o.alpha": np.full(1, 3.0)}
    _linked, got = _staged(tmp_path, tensors, "moss-image", _config(lora_alpha = 8, r = RANK))
    assert got["transformer.layers.0.proj.o.alpha"] == 3.0


@pytest.mark.parametrize("family", ["flux.3-klein", "flux.3-klein-base"])
@pytest.mark.parametrize(
    "lead, down, up",
    [
        ("diffusion_model.content_mode_blocks.image.0.", "lora_down.weight", "lora_up.weight"),
        ("diffusion_model.txt_mode_blocks.4.", "lora_A.weight", "lora_B.weight"),
        ("transformer.single_blocks.27.", "lora_down.weight", "lora_up.weight"),
    ],
)
def test_a_flux3_qkv_layer_reaches_the_engine_as_three_layers(tmp_path, family, lead, down, up):
    original = {**_pair(f"{lead}qkv", down, up, 3 * H), **_pair(f"{lead}attn_out", down, up)}
    original[f"{lead}qkv.alpha"] = np.float32(2.0)
    linked, got = _staged(tmp_path, original, family)
    assert not linked and not any("qkv" in key for key in got)
    rows = np.split(original[f"{lead}qkv.{up}"].astype(np.float32), 3)
    for name, part in zip("qkv", rows):
        want = original[f"{lead}qkv.{down}"].astype(np.float32)
        assert np.array_equal(got[f"{lead}{name}_proj.{down}"], want)
        assert np.array_equal(got[f"{lead}{name}_proj.{up}"], part)
        assert got[f"{lead}{name}_proj.alpha"] == 2.0
    want = original[f"{lead}attn_out.{up}"].astype(np.float32)
    assert np.array_equal(got[f"{lead}attn_out.{up}"], want)


def test_a_flux3_qkv_layer_keeps_the_scale_of_its_metadata(tmp_path):
    lead = "transformer.content_mode_blocks.image.0."
    tensors = _pair(f"{lead}qkv", rows = 3 * H)
    _linked, got = _staged(tmp_path, tensors, "flux.3-klein", _config(lora_alpha = 2 * RANK, r = RANK))
    assert [got[f"{lead}{name}_proj.scale"] for name in "qkv"] == [2.0] * 3


@pytest.mark.parametrize(
    "extra, reason",
    [
        ({"rows": 3 * H + 1}, "damaged"),
        ({"twice": True}, "damaged"),
        ({"lokr": True}, "q, k and v as one layer"),
    ],
)
def test_a_flux3_qkv_layer_that_cannot_be_split_is_refused(tmp_path, extra, reason):
    lead = "diffusion_model.single_blocks.0."
    tensors = _pair(f"{lead}qkv", rows = extra.get("rows", 3 * H))
    if "twice" in extra:
        tensors |= _pair(f"{lead}k_proj")
    if "lokr" in extra:
        tensors = {f"{lead}qkv.lokr_w1": np.ones((3, 1)), f"{lead}qkv.lokr_w2": np.ones((H, H))}
    with pytest.raises(dl.LoraSelectionError, match = reason):
        _staged(tmp_path, tensors, "flux.3-klein")


@pytest.mark.parametrize("family", ["flux.3-klein", "moss-image"])
def test_a_file_the_engine_would_skip_is_refused(tmp_path, family):
    good = "layers.0.proj.o" if family == "moss-image" else "mode_blocks.image.0.attn.to_q"
    with pytest.raises(dl.LoraSelectionError, match = "no LoRA weights"):
        _staged(tmp_path, _pair("lora_unet_blocks_0_attn_wq"), family)
    with pytest.raises(dl.LoraSelectionError, match = "DoRA"):
        _staged(tmp_path, {**_pair(good), f"{good}.dora_scale": np.ones((H, 1))}, family)
    layer = "final_linear_video" if family == "moss-image" else "proj_out"
    with pytest.raises(dl.LoraSelectionError, match = "whole layer"):
        _staged(tmp_path, {**_pair(good), f"{layer}.weight": np.ones((H, H))}, family)
    assert _staged(
        tmp_path, {**_pair(good), "transformer.crepa_projector.0.weight": np.ones(H)}, family
    )
    assert _staged(tmp_path, _pair("lora_unet_blocks_0_attn_wq"), "sdxl")[0]


@pytest.mark.parametrize("family", ["flux.1", "flux.1-kontext"])
def test_xlabs_names_reach_sdcpp(tmp_path, family):
    want = {
        "qkv_lora1": "img_attn.qkv",
        "qkv_lora2": "txt_attn.qkv",
        "proj_lora1": "img_attn.proj",
        "proj_lora2": "txt_attn.proj",
    }
    rng, original, names = np.random.default_rng(0), {}, {}
    for block in (0, 18):
        for old, new in want.items():
            rows = 3 * H if old.startswith("qkv") else H
            for part, shape in (("down", (RANK, H)), ("up", (rows, RANK))):
                key = f"double_blocks.{block}.processor.{old}.{part}.weight"
                original[key] = rng.random(shape)
                names[key] = f"transformer.double_blocks.{block}.{new}.lora_{part}.weight"
    linked, tensors = _staged(tmp_path, original, family)
    assert not linked and set(tensors) == set(names.values())
    for key, name in names.items():
        assert np.array_equal(tensors[name], original[key].astype(np.float32)), key


@pytest.mark.parametrize(
    "key",
    [
        "transformer.transformer_blocks.0.attn.to_q",
        "transformer.single_transformer_blocks.0.attn.to_k",
        "diffusion_model.double_blocks.0.img_attn.qkv",
        "lora_unet_double_blocks_0_img_attn_qkv",
        "lora_unet_single_blocks_0_linear1",
        "lora_te3_encoder_block_0_layer_0_SelfAttention_k",
        "text_encoder.text_model.encoder.layers.0.self_attn.q_proj",
    ],
)
def test_a_flux1_file_the_engine_reads_keeps_its_names(key):
    for part in ("lora_A.weight", "lora_down.weight", "alpha", "lokr_w1"):
        assert dl.native_lora_key(f"{key}.{part}", "flux.1") == f"{key}.{part}"
    dl._check_native_lora({f"{key}.lora_down.weight": {"shape": [RANK, H]}}, "flux.1", "a")


def test_a_flux1_file_with_bare_or_peft_names_reaches_sdcpp():
    for prefix in ("", "base_model.model."):
        key = "double_blocks.0.img_attn.qkv.lora_A.weight"
        assert dl.native_lora_key(prefix + key, "flux.1-kontext") == f"transformer.{key}"


@pytest.mark.parametrize(
    "old, new",
    [
        ("lora_unet_final_layer_linear", "final_layer.linear"),
        ("lora_unet_final_layer_adaLN_modulation_1", "final_layer.adaLN_modulation.1"),
        ("lora_unet_guidance_in_in_layer", "guidance_in.in_layer"),
        ("lora_unet_time_in_out_layer", "time_in.out_layer"),
        ("lora_unet_img_in", "img_in"),
        ("unet.double_blocks.0.img_attn.qkv", "double_blocks.0.img_attn.qkv"),
    ],
)
def test_a_flux1_layer_the_engine_skipped_reaches_it(tmp_path, old, new):
    pair = _pair(old, "lora_down.weight", "lora_up.weight")
    tensors = _staged(tmp_path, {**pair, f"{old}.alpha": np.ones(())}, "flux.1-kontext")[1]
    assert set(tensors) == {
        f"transformer.{new}.{part}" for part in ("lora_down.weight", "lora_up.weight", "alpha")
    }
    for part in ("lora_down.weight", "lora_up.weight"):
        assert np.array_equal(
            tensors[f"transformer.{new}.{part}"], pair[f"{old}.{part}"].astype(np.float32)
        )


@pytest.mark.parametrize(
    "layer, width",
    [
        ("transformer_blocks.19.attn.to_q", H),
        ("lora_unet_transformer_blocks_59_attn_to_q", H),
        ("double_blocks.19.img_attn.qkv", H),
        ("single_blocks.38.linear1", H),
        ("transformer_blocks.0.attn.to_q", H // 2),
        ("diffusion_model.double_blocks.0.txt_attn.qkv", 2 * H),
        ("single_transformer_blocks.0.attn.to_qkv_mlp_proj", H),
        ("single_blocks.0.linear2", 4 * H),
    ],
)
def test_a_file_of_another_model_with_flux1_block_names_is_refused(tmp_path, layer, width):
    down = f"{layer}.{'lora_down' if layer.startswith('lora_') else 'lora_A'}.weight"
    other = {**_pair("transformer.transformer_blocks.0.attn.to_k"), down: np.ones((RANK, width))}
    with pytest.raises(dl.LoraSelectionError, match = "another model"):
        _staged(tmp_path, other, "flux.1")


def test_flux1s_last_blocks_and_widths_are_accepted():
    for layer, width in (
        ("transformer_blocks.18.attn.to_q", H),
        ("single_transformer_blocks.37.attn.to_v", H),
        ("single_transformer_blocks.37.proj_out", 5 * H),
        ("lora_unet_single_blocks_37_linear2", 5 * H),
        ("double_blocks.18.img_mlp.0", H),
        ("img_in", 64),
    ):
        header = {f"{layer}.lora_down.weight": {"shape": [RANK, width]}}
        dl._check_native_lora(header, "flux.1", "a")


@pytest.mark.parametrize(
    "keys, width, reason",
    [
        (["lora_unet_down_blocks_0_attentions_0_proj_in", "lora_te_text_model_encoder_layers_0_mlp_fc1"], H, "no LoRA weights"),
        (["unet.input_blocks.4.1.transformer_blocks.0.attn1.to_q"], H, "no LoRA weights"),
        (["diffusion_model.layers.0.attention.to_q"], H, "no LoRA weights"),
        (["img_in", "double_blocks.0.img_mod.lin"], 128, "needs a depth or edge picture"),
        (["x_embedder", "single_transformer_blocks.0.attn.to_k"], 128, "needs a depth or edge picture"),
        (["base_model.model.img_in", "base_model.model.double_blocks.0.img_attn.proj"], 128, "another model"),
        (["double_blocks.0.processor.proj_lora1", "single_blocks.1.processor.qkv_lora"], H, "single blocks as XLabs"),
    ],
)  # fmt: skip
def test_a_flux1_file_that_cannot_work_is_refused(tmp_path, keys, width, reason):
    down, up = (
        ("down.weight", "up.weight")
        if "processor" in keys[0]
        else ("lora_A.weight", "lora_B.weight")
    )
    tensors = {f"{k}.{down}": np.ones((RANK, H if ".attn." in k else width)) for k in keys}
    tensors |= {f"{k}.{up}": np.ones((H, RANK)) for k in keys}
    with pytest.raises(dl.LoraSelectionError, match = reason):
        _staged(tmp_path, tensors, "flux.1")


@pytest.mark.parametrize(
    "family, other, whole",
    [
        ("qwen-image", "double_blocks.0.img_attn.qkv", "transformer_blocks.0.attn.to_q"),
        ("qwen-image-edit", "lora_unet_double_blocks_0_img_attn_qkv", "proj_out"),
        ("krea-2", "layers.0.attention.to_q", "last.linear"),
        ("flux.2-klein", "layers.0.attention.to_q", "proj_out"),
        ("qwen-image-2.1", "lora_unet_blocks_0_cross_attn_q", "proj_out"),
        ("z-image", "transformer_blocks.0.attn.to_q", "cap_embedder.1"),
    ],
)
def test_a_file_for_another_model_or_kind_is_refused(tmp_path, family, other, whole):
    good = {"krea-2": "blocks.0.attn.wo", "z-image": "layers.0.attention.to_k"}.get(
        family, "transformer_blocks.0.attn.to_k"
    )
    with pytest.raises(dl.LoraSelectionError, match = "no LoRA weights"):
        _staged(tmp_path, _pair(other), family)
    for mark in ("dora_scale", "lora_magnitude_vector", "magnitude"):
        with pytest.raises(dl.LoraSelectionError, match = "DoRA"):
            _staged(tmp_path, {**_pair(good), f"{good}.{mark}": np.ones((H, 1))}, family)
    with pytest.raises(dl.LoraSelectionError, match = "whole layer"):
        _staged(tmp_path, {**_pair(good), f"{whole}.weight": np.ones((H, H))}, family)


@pytest.mark.parametrize(
    "family, shared, only_there",
    [
        ("qwen-image", "attn.to_q", "single_transformer_blocks.0.attn.to_q"),
        ("qwen-image-edit", "attn.to_q", "transformer_blocks.0.ff.net.0.proj"),
        ("krea-2", "attn.to_q", "transformer_blocks.0.attn.add_k_proj"),
        ("krea-2", "attn.to_q", "transformer_blocks.0.img_mlp.net.2"),
        ("qwen-image", "attn.to_q", "transformer_blocks.0.attn.to_gate"),
        ("qwen-image", "attn.to_q", "text_fusion.projector"),
        ("qwen-image", "attn.to_q", "transformer_blocks.0.attn1.to_q"),
        ("krea-2", "attn.to_q", "blocks.0.cross_attn.k"),
        ("krea-2", "attn.to_q", "double_blocks.0.img_attn.qkv"),
    ],
)
@pytest.mark.parametrize("prefix", ["", "transformer.", "lora_unet_"])
def test_a_file_that_shares_only_some_layer_names_is_refused(
    tmp_path, family, shared, only_there, prefix
):
    shared = f"transformer_blocks.0.{shared}"
    if prefix == "lora_unet_":
        shared, only_there = shared.replace(".", "_"), only_there.replace(".", "_")
    assert _staged(tmp_path, _pair(prefix + shared), family)
    with pytest.raises(dl.LoraSelectionError, match = "made for another model"):
        _staged(tmp_path, {**_pair(prefix + shared), **_pair(prefix + only_there)}, family)


@pytest.mark.parametrize(
    "key",
    ["diffusion_model.blocks.0.self_attn.q", "lora_unet_blocks_0_cross_attn_k_proj"]
    + ["transformer_blocks.0.attn1.to_q"],
)
def test_a_file_whose_blocks_only_look_alike_is_refused(tmp_path, key):
    with pytest.raises(dl.LoraSelectionError, match = "no LoRA weights"):
        _staged(tmp_path, _pair(key), "krea-2")


@pytest.mark.parametrize(
    "family, key, refused",
    [
        ("krea-2", "transformer.transformer_blocks.0.attn.to_k", 3072),
        ("qwen-image", "transformer.transformer_blocks.0.attn.to_k", 6144),
        ("qwen-image-edit", "lora_unet_transformer_blocks_0_attn_to_q", 2432),
        ("qwen-image-2.1", "transformer.transformer_blocks.0.attn.to_k", 3072),
    ],
)
def test_a_file_of_another_width_is_refused(tmp_path, monkeypatch, family, key, refused):
    monkeypatch.setattr(dl, "_NATIVE_LORA_WIDTH", REAL_WIDTH)

    def pair(width):
        return {
            f"{key}.lora_down.weight": np.ones((1, width), np.float32),
            f"{key}.lora_up.weight": np.ones((H, 1), np.float32),
        }

    with pytest.raises(dl.LoraSelectionError, match = "made for another model"):
        _staged(tmp_path, pair(refused), family)
    assert _staged(tmp_path, pair(REAL_WIDTH[dl._native_lora_family(family)]), family)


def test_text_encoder_and_text_fusion_layers_do_not_refuse_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "_NATIVE_LORA_WIDTH", REAL_WIDTH)
    fusion = _pair("diffusion_model.txtfusion.layerwise_blocks.0.attn.wq")
    assert _staged(tmp_path, {**fusion, **_pair("text_encoder.model.layers.0.q_proj")}, "krea-2")


@pytest.mark.parametrize(
    "key", ["blocks.0.attn.qkv", "transformer.transformer_blocks.0.attn.to_qkv"]
)
def test_krea2_with_one_layer_for_q_k_and_v_is_refused(tmp_path, key):
    with pytest.raises(dl.LoraSelectionError, match = "as one layer"):
        _staged(tmp_path, _pair(key, rows = 3 * H), "krea-2")


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-edit", "krea-2", "flux.2-klein", "qwen-image-2.1"]
)
def test_generate_hands_the_adapter_to_the_engine(tmp_path, monkeypatch, family):
    """The real generate path with a published key layout: main refuses here."""
    from PIL import Image

    from core.inference import sd_cpp_backend as bk
    from core.inference.diffusion_families import detect_family
    from core.inference.sd_cpp_args import SdCppModelFiles

    key = {
        "krea-2": "blocks.0.attn.wq",
        "flux.2-klein": "single_transformer_blocks.0.attn.to_out",
        "qwen-image-2.1": "img_in",
    }.get(family, "transformer_blocks.0.attn.to_q")
    src = tmp_path / "speed.safetensors"
    _write_safetensors(src, {**_pair(key), f"{key}.alpha": np.ones(1)})
    seen = {}

    class _Server:
        lora_dir = str(tmp_path / "server")
        binary = "/x/sd-server"

        def is_alive(self):
            return True

        def img_gen(self, payload, **_kwargs):
            entry = payload["lora"][0]
            seen["weight"] = entry["multiplier"]
            seen["tensors"] = set(_read_safetensors(os.path.join(self.lora_dir, entry["path"]))[1])
            png = io.BytesIO()
            Image.new("RGB", (256, 256)).save(png, "PNG")
            return [png.getvalue()]

    os.makedirs(_Server.lora_dir)
    fam = detect_family(family)
    backend = bk.SdCppDiffusionBackend()
    backend._state = bk._SdState(
        repo_id = "o/m-GGUF",
        base_repo = fam.base_repo,
        family = fam,
        device = "cpu",
        files = SdCppModelFiles(diffusion_model = "/m/d.gguf", vae = "/m/v", llm_vision = "/m/p"),
        vae_format = fam.sd_cpp_vae_format,
        sampling_method = fam.sd_cpp_sampling_method,
        flow_shift = fam.sd_cpp_flow_shift,
        mode = "server",
        server = _Server(),
    )
    monkeypatch.setattr(bk, "binary_carries_marker", lambda *_a, **_k: True)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_k: [dl.ResolvedLora("o/speed", "speed", str(src), "safetensors", 0.8)],
    )
    source = io.BytesIO()
    Image.new("RGB", (256, 256)).save(source, "PNG")
    edit = {"init_image": base64.b64encode(source.getvalue()).decode(), "workflow": "edit"}
    out = backend.generate(
        prompt = "a fox",
        width = 256,
        height = 256,
        steps = 4,
        guidance = 1.0,
        seed = 1,
        loras = [("o/speed", 0.8)],
        **(edit if fam.edit else {}),
    )
    assert len(out["images"]) == 1 and seen["weight"] == 0.8
    layer = key.replace("single_transformer_blocks.0.attn.to_out", "single_blocks.0.linear2")
    names = {f"transformer.{layer}.{part}" for part in ("lora_A.weight", "lora_B.weight", "alpha")}
    assert seen["tensors"] == names


def _raw(
    path,
    header,
    data = b"",
):
    blob = header if isinstance(header, bytes) else json.dumps(header).encode()
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + data)


def _entry(*offsets, shape = (2, 8)):
    return {"dtype": "F32", "shape": list(shape), "data_offsets": list(offsets)}


DOWN = "norm_out.linear.lora_A.weight"
UP = "norm_out.linear.lora_B.weight"
BAD_HEADERS = {
    "truncated data": {DOWN: _entry(0, 64), UP: _entry(64, 1 << 40)},
    "negative start": {DOWN: _entry(-64, 0), UP: _entry(-32, 64)},
    "end before start": {DOWN: _entry(0, 64), UP: _entry(64, 8)},
    "fractional offset": {DOWN: _entry(0, 64), UP: _entry(0.5, 64)},
    "no offsets": {DOWN: {"dtype": "F32", "shape": [2, 8]}},
    "not an object": {DOWN: 3},
    "a list": [1, 2],
    "not json": b"{" * 64,
    "deeply nested": b"[" * 200_000,
    "infinite rank": {
        "__metadata__": _config(lora_alpha = 8),
        DOWN: _entry(0, 64, shape = (float("inf"), 8)),
    },
    "bad pattern": {
        "__metadata__": _config(lora_alpha = 8, alpha_pattern = {"(": 6}),
        DOWN: _entry(0, 64),
    },
    "backtracking pattern": {
        "__metadata__": _config(lora_alpha = 8, alpha_pattern = {"([a-z_.]+)+!": 6}),
        DOWN: _entry(0, 64),
    },
    "scale too large": {
        "__metadata__": _config(lora_alpha = 1e300),
        DOWN: _entry(0, 64),
    },
    "scale not a number": {
        "__metadata__": _config(lora_alpha = float("nan")),
        DOWN: _entry(0, 64),
    },
    "two names for one layer": {
        "proj_out.lora_A.weight": _entry(0, 64),
        "transformer.proj_out.lora_A.weight": _entry(0, 64),
    },
}


@pytest.mark.parametrize("header", BAD_HEADERS.values(), ids = BAD_HEADERS)
def test_a_damaged_file_is_refused_and_leaves_nothing_behind(tmp_path, header):
    src = tmp_path / "a.safetensors"
    _raw(src, header, b"\0" * 64)
    with pytest.raises(dl.LoraSelectionError, match = "damaged or incomplete"):
        _stage(tmp_path, src, "flux.3-klein")
    assert os.path.samefile(_stage(tmp_path, src, "flux.1")[0].path, src)
    assert not [p for p in tmp_path.rglob("*.partial")]


def test_a_header_larger_than_the_limit_is_not_read(tmp_path):
    src = tmp_path / "a.safetensors"
    src.write_bytes((1 << 62).to_bytes(8, "little") + b"{}")
    with pytest.raises(dl.LoraSelectionError, match = "damaged or incomplete"):
        _stage(tmp_path, src, "moss-image")


@pytest.mark.parametrize("family", ["flux.1", "flux.3-klein"])
def test_a_full_disk_is_reported_instead_of_using_the_uncorrected_file(
    tmp_path, monkeypatch, family
):
    def full(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    src = tmp_path / "a.safetensors"
    key = "mode_blocks.image" if family == "flux.3-klein" else "transformer_blocks"
    key = f"transformer.{key}.0.attn.to_add_out"
    _write_safetensors(src, _pair(key), _config(lora_alpha = 8, r = RANK))
    monkeypatch.setattr(dl.os, "replace", full)
    with pytest.raises(dl.LoraSelectionError, match = "No space left on device"):
        _stage(tmp_path, src, family)
    assert not [p for p in tmp_path.rglob("*.partial")]


def test_a_lokr_on_the_final_adaln_under_its_diffusers_name_is_refused(tmp_path):
    key = "transformer.norm_out.linear"
    tensors = {f"{key}.lokr_w1": np.ones((2, 2)), f"{key}.lokr_w2": np.ones((H, H))}
    with pytest.raises(dl.LoraSelectionError, match = "norm_out"):
        _staged(tmp_path, tensors, "flux.3-klein")


@pytest.mark.parametrize("real_files", [False, True])
def test_two_adapters_keep_their_own_file_and_scale(tmp_path, real_files):
    """Names that differ only in case are one file on Windows and macOS."""
    key = "transformer.mode_blocks.image.0.attn.to_q"
    resolved = []
    for n, (alias, alpha) in enumerate((("Style", 1), ("style", 8), ("style_2", RANK))):
        src = tmp_path / f"{n}.safetensors"
        _write_safetensors(src, _pair(key), _config(lora_alpha = alpha, r = RANK))
        resolved.append(dl.ResolvedLora(f"o/{alias}", alias, str(src), "safetensors", 0.5 + n))
    out = dl.materialize_native_dir(
        resolved, tmp_path / "stage", real_files = real_files, family = "flux.3-klein"
    )
    assert len({m.alias.lower() for m in out}) == 3
    assert [m.weight for m in out] == [0.5, 1.5, 2.5]
    scales = [_read_safetensors(m.path)[1].get(f"{key}.scale") for m in out]
    assert scales[:2] == [pytest.approx(0.5), pytest.approx(4.0)] and scales[2] is None


UNSUPPORTED = [
    ("unsloth/MiniMax-H3-Image-GGUF", "MiniMax-H3-Image-Q4_K_M.gguf", "minimax-h3-image"),
    ("unsloth/Qwen-Image-Layered-GGUF", "qwen-image-layered-Q4_K_M.gguf", "qwen-image-layered"),
]


class _Reached(Exception):
    """The request passed every refusal and went on to evict or plan."""


@pytest.fixture
def native_routes(monkeypatch):
    import core.inference.diffusion_engine_router as router
    import core.inference.diffusion_hub_evidence as evidence
    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_families import detect_family_for_pick
    from core.inference.sd_cpp_backend import SdCppDiffusionBackend
    from core.inference.sd_cpp_engine import ENGINE_SD_CPP

    def reached(*_a, **_k):
        raise _Reached

    async def no_ordinal(_gpu_ids, **_k):
        return None

    monkeypatch.setattr(router, "predict_engine", lambda *a, **k: ENGINE_SD_CPP)
    monkeypatch.setattr(router, "select_and_activate_engine", reached)
    monkeypatch.setattr("core.inference.gpu_arbiter.acquire_for_request", reached)
    monkeypatch.setattr(SdCppDiffusionBackend, "download_plan", reached)
    monkeypatch.setattr(evidence, "prefetch_for_pick", lambda *a, **k: None)
    monkeypatch.setattr("routes.inference._guard_diffusion_load_against_training", lambda: None)
    monkeypatch.setattr("routes.inference._training_is_active", lambda: False)
    monkeypatch.setattr("routes.inference._selected_gpu_ordinal", no_ordinal)
    monkeypatch.setattr(
        DiffusionBackend,
        "validate_load_request",
        lambda self, repo, gguf_filename = None, **k: detect_family_for_pick(
            repo, gguf_filename, None
        ),
    )


def _load_and_plan(repo, gguf, weight):
    from models.inference import DiffusionLoadRequest
    from routes import inference as routes

    def request():
        return DiffusionLoadRequest(
            model_path = repo, gguf_filename = gguf, loras = [{"id": "a/b", "weight": weight}]
        )

    return [
        lambda: asyncio.run(
            routes.load_diffusion_model_gated(request(), "u", user_initiated = False)
        ),
        lambda: asyncio.run(routes.diffusion_download_plan(request(), current_subject = "u")),
    ]


@pytest.mark.parametrize("repo, gguf, family", UNSUPPORTED)
def test_an_adapter_the_engine_cannot_apply_is_refused_before_download_and_eviction(
    native_routes, repo, gguf, family
):
    from fastapi import HTTPException
    for call in _load_and_plan(repo, gguf, 0.8):
        with pytest.raises(HTTPException, match = family) as err:
            call()
        assert err.value.status_code == 400


@pytest.mark.parametrize(
    "repo, gguf, weight",
    [(repo, gguf, 0.0) for repo, gguf, _family in UNSUPPORTED]
    + [
        ("unsloth/MOSS-Image-SFT-GGUF", "MOSS-Image-SFT-Q4_K_M.gguf", 0.8),
        ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", 0.8),
        ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf", 0.8),
        ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf", 0.8),
        ("unsloth/Krea-2-Turbo-GGUF", "krea-2-turbo-Q4_K_M.gguf", 0.8),
    ],
)
def test_a_disabled_adapter_or_a_supported_family_still_loads(native_routes, repo, gguf, weight):
    for call in _load_and_plan(repo, gguf, weight):
        with pytest.raises(Exception) as err:
            call()
        assert "sd.cpp engine cannot apply" not in str(getattr(err.value, "detail", err.value))
        assert isinstance(err.value, _Reached) or getattr(err.value, "status_code", 0) == 500


@pytest.mark.parametrize(
    "key", ["transformer_blocks.0.attn.to_k", "transformer_blocks.0.img_mlp.out"]
)
def test_a_bare_qwen21_name_the_engine_reads_is_not_copied(tmp_path, key):
    assert _staged(tmp_path, _pair(key), "qwen-image-2.1")[0]


def test_the_final_rows_change_order_under_an_underscore_name_too(tmp_path):
    original = _pair("lora_unet_norm_out_linear", "lora_down.weight", "lora_up.weight", 2 * H)
    _linked, tensors = _staged(tmp_path, original, "flux.2-klein")
    scale, shift = np.split(
        original["lora_unet_norm_out_linear.lora_up.weight"].astype(np.float32), 2
    )
    got = tensors["transformer.final_layer.adaLN_modulation.1.lora_up.weight"]
    assert np.array_equal(got, np.concatenate([shift, scale]))


FLUX2_KEYS = [
    "transformer.transformer_blocks.0.attn.to_q",
    "transformer_blocks.3.attn.add_v_proj",
    "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj",
    "diffusion_model.double_blocks.0.img_attn.qkv",
    "base_model.model.single_blocks.0.linear1",
    "lora_unet_double_blocks_0_txt_attn_qkv",
]


@pytest.mark.parametrize("key", FLUX2_KEYS)
@pytest.mark.parametrize("width, made_for", [(4096, "FLUX.2-klein-9B"), (6144, "FLUX.2-dev")])
def test_a_flux2_lora_of_another_size_is_refused(key, width, made_for):
    header = {
        f"{key}.lora_A.weight": {"shape": [4, width]},
        f"{key}.lora_B.weight": {"shape": [width, 4]},
    }
    with pytest.raises(dl.LoraSelectionError, match = f"made for {made_for}.*not for .*klein-4B"):
        dl._check_native_lora(header, "flux.2-klein", "a.safetensors", 3072)
    dl._check_native_lora(header, "flux.2-klein", "a.safetensors", width)
    dl._check_native_lora(header, "flux.2-klein", "a.safetensors", None)


def test_a_flux2_lokr_of_another_size_is_refused_too():
    q = "diffusion_model.single_blocks.0.linear1"
    header = {f"{q}.lokr_w1": {"shape": [4, 4]}, f"{q}.lokr_w2": {"shape": [9216, 1024]}}
    with pytest.raises(dl.LoraSelectionError, match = "made for FLUX.2-klein-9B"):
        dl._check_native_lora(header, "flux.2-klein", "a.safetensors", 3072)
    dl._check_native_lora(header, "flux.2-klein", "a.safetensors", 4096)


@pytest.mark.parametrize("key", FLUX2_KEYS)
def test_a_klein_lora_is_refused_on_dev_without_a_known_size(key):
    for width in (3072, 4096):
        header = {f"{key}.lora_A.weight": {"shape": [4, width]}}
        with pytest.raises(dl.LoraSelectionError, match = "made for .*klein.*not for FLUX.2-dev"):
            dl._check_native_lora(header, "flux.2-dev", "a.safetensors")
    dl._check_native_lora({f"{key}.lora_A.weight": {"shape": [4, 6144]}}, "flux.2-dev", "a")


@pytest.mark.parametrize("key", ["transformer.norm_out.linear", "lycoris_norm_out_linear"])
def test_a_lokr_on_norm_out_is_refused_only_where_its_halves_must_swap(key):
    header = {f"{key}.lokr_w1": {"shape": [4, 4]}, f"{key}.lokr_w2": {"shape": [9, 9]}}
    with pytest.raises(dl.LoraSelectionError, match = "adapts norm_out"):
        dl._check_native_lora(header, "flux.2-klein", "a.safetensors")
    dl._check_native_lora(header, "qwen-image-2.1", "a.safetensors")


@pytest.mark.parametrize(
    "family, other, own",
    [
        ("flux.3-klein", "transformer.transformer_blocks.0.attn.to_q", None),
        ("flux.3-klein-base", "diffusion_model.single_blocks.0.linear1", None),
        ("flux.3-klein", "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj", None),
        ("flux.3-klein", "transformer.single_transformer_blocks.0.proj_mlp", None),
        ("flux.3-klein", "transformer.single_transformer_blocks.37.attn.to_q", None),
        ("flux.1-dev", "diffusion_model.content_mode_blocks.image.0.attn_out", None),
        ("flux.1-dev", "transformer.single_transformer_blocks.0.ff.linear_in", None),
        ("flux.2-klein", "diffusion_model.single_blocks.0.q_proj", "single_blocks.0.linear1"),
        ("flux.2-klein", "double_blocks.18.img_attn.qkv", "double_blocks.7.img_attn.qkv"),
    ],
)
def test_a_lora_of_another_flux_generation_is_refused(tmp_path, family, other, own):
    shared = _pair(own or "transformer.single_transformer_blocks.27.attn.to_q")
    assert _staged(tmp_path, shared, family)[1]
    with pytest.raises(dl.LoraSelectionError, match = "another model"):
        _staged(tmp_path, {**shared, **_pair(other)}, family)


def test_xlabs_layers_are_flux1s_only(tmp_path):
    pair = _pair("double_blocks.0.processor.proj_lora1", "down.weight", "up.weight")
    assert _staged(tmp_path, pair, "flux.1")[1]
    with pytest.raises(dl.LoraSelectionError, match = "another model"):
        _staged(tmp_path, pair, "flux.2-klein")


def test_a_flux2_block_is_not_taken_for_a_qwen21_one():
    header = {
        "img_in.lora_A.weight": {"shape": [4, 128]},
        "transformer_blocks.0.attn.add_q_proj.lora_A.weight": {"shape": [4, 4096]},
    }
    with pytest.raises(dl.LoraSelectionError, match = "another model"):
        dl._check_native_lora(header, "qwen-image-2.1", "a.safetensors")


@pytest.mark.parametrize(
    "family, shared, foreign",
    [
        ("z-image", "x_embedder", "transformer.single_transformer_blocks.0.attn.to_out"),
        ("z-image", "final_layer.linear", "lora_unet_double_blocks_0_img_attn_qkv"),
        ("flux.2-klein", "final_layer.linear", "diffusion_model.layers.0.attention.qkv"),
        ("flux.2-klein", "transformer_blocks.0.attn.to_q", "single_transformer_blocks.0.proj_mlp"),
        ("flux.2-klein", "transformer_blocks.0.attn.to_q", "transformer_blocks.0.img_mlp.out"),
        ("flux.2-klein", "transformer_blocks.7.attn.to_q", "transformer_blocks.8.attn.to_q"),
        ("z-image", "final_layer.linear", "base_model.model.double_blocks.0.img_attn.qkv"),
    ],
)
def test_a_layer_name_both_models_share_does_not_let_a_file_through(family, shared, foreign):
    shape = {"shape": [4, 3072]}
    header = {f"{shared}.lora_A.weight": shape, f"{foreign}.lora_A.weight": shape}
    with pytest.raises(dl.LoraSelectionError, match = "another model"):
        dl._check_native_lora(header, family, "a.safetensors")
    header = {f"{shared}.lora_A.weight": shape, "extra_projector.0.lora_A.weight": shape}
    dl._check_native_lora(header, family, "a.safetensors")


def test_a_flux1_lora_is_told_from_a_klein_4b_one_by_its_single_blocks():
    q = "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight"
    last = "lora_unet_single_blocks_0_linear2.lora_down.weight"
    header = {q: {"shape": [4, 3072]}, last: {"shape": [4, 15360]}}
    with pytest.raises(dl.LoraSelectionError, match = "made for another model"):
        dl._check_native_lora(header, "flux.2-klein", "a.safetensors", 3072)
    header[last] = {"shape": [4, 12288]}
    dl._check_native_lora(header, "flux.2-klein", "a.safetensors", 3072)
    with pytest.raises(dl.LoraSelectionError, match = "made for FLUX.2-klein-4B"):
        dl._check_native_lora({last: header[last]}, "flux.2-klein", "a.safetensors", 4096)


@pytest.mark.parametrize("engine", ["sd_cpp", "mlx"])
def test_a_load_from_the_cache_asks_the_hub_nothing_about_its_loras(monkeypatch, engine):
    from types import SimpleNamespace

    import huggingface_hub

    from core.inference import diffusion_compat, mlx_diffusion_routing
    from routes import inference

    asked = []

    def hub(*_a, **_k):
        asked.append("hub")
        raise ConnectionError("no network in this test")

    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", hub)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", hub)
    monkeypatch.setattr(
        diffusion_compat, "_shared_gguf_header", lambda *_a: asked.append("header") or {}
    )
    monkeypatch.setattr(
        mlx_diffusion_routing, "mlx_capabilities", lambda _n: SimpleNamespace(loras = True)
    )
    monkeypatch.setattr(dl, "lora_sources", lambda *_a, **_k: [("someone/a-lora", "a.safetensors")])
    request = SimpleNamespace(
        loras = [SimpleNamespace(id = "someone/a-lora:a.safetensors", weight = 1.0)],
        hf_token = None,
        model_path = "someone/not-here-GGUF",
        gguf_filename = "klein-Q4_K_M.gguf",
    )
    fam = SimpleNamespace(name = "flux.2-klein")
    refuse = getattr(inference, f"_refuse_{engine}_loras")
    asyncio.run(inference._refuse_loras_in_time(refuse, request, fam))
    assert "hub" in asked and ("header" in asked) == (engine == "sd_cpp")
    asked.clear()
    asyncio.run(inference._refuse_loras_in_time(refuse, request, fam, False))
    assert not asked


def test_a_lora_on_the_disk_is_still_checked_and_a_missing_one_named_without_the_hub(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    import numpy as np
    from safetensors.numpy import save_file

    from routes import inference

    path = tmp_path / "other.safetensors"
    save_file({"transformer_blocks.0.attn.to_q.dora_scale": np.zeros((4, 1), np.float32)}, path)
    monkeypatch.setattr(dl, "lora_sources", lambda *_a, **_k: [str(path)])
    request = SimpleNamespace(
        loras = [SimpleNamespace(id = "someone/a-lora:other.safetensors", weight = 1.0)],
        hf_token = None,
        model_path = str(tmp_path),
        gguf_filename = "klein-Q4_K_M.gguf",
    )
    fam, refuse = SimpleNamespace(name = "flux.2-klein"), inference._refuse_sd_cpp_loras
    with pytest.raises(inference.HTTPException, match = "other.safetensors is a DoRA"):
        asyncio.run(inference._refuse_loras_in_time(refuse, request, fam, False))
    with dl.cache_only_loras(), pytest.raises(dl.LoraSelectionError, match = "not downloaded"):
        dl.resolve_specs([("someone/not-here:a.safetensors", 1.0)], family = "flux.2-klein")


def test_a_silent_hub_does_not_hold_up_the_load(monkeypatch):
    import asyncio
    import threading

    from fastapi import HTTPException

    from routes import inference

    release = threading.Event()

    async def ask(refuse):
        try:
            await inference._refuse_loras_in_time(refuse, None, None)
        finally:
            release.set()

    monkeypatch.setattr(inference, "_LORA_CHECK_SECONDS", 0.05)
    asyncio.run(ask(lambda *_a: release.wait(30)))

    def refuse(*_a):
        raise HTTPException(status_code = 400, detail = "no")

    monkeypatch.setattr(inference, "_LORA_CHECK_SECONDS", 30)
    with pytest.raises(HTTPException, match = "no"):
        asyncio.run(ask(refuse))


def test_the_size_of_the_loaded_model_reaches_the_check(tmp_path):
    src = tmp_path / "a.safetensors"
    _write_safetensors(src, _pair("transformer.transformer_blocks.0.attn.to_q"))
    lora = [dl.ResolvedLora("me/a", "a", str(src), "safetensors", 1.0)]
    dl.materialize_native_dir(lora, tmp_path / "same", family = "flux.2-klein", flux2_inner_dim = H)
    with pytest.raises(dl.LoraSelectionError, match = "me/a was made for"):
        dl.materialize_native_dir(
            lora, tmp_path / "other", family = "flux.2-klein", flux2_inner_dim = 3072
        )


def test_a_lora_that_cannot_work_is_named_before_the_model_is_fetched(monkeypatch):
    shapes = {}
    monkeypatch.setattr(dl, "lora_sources", lambda loras, **_k: [("me/repo", i) for i, _w in loras])
    monkeypatch.setattr(dl, "lora_file_shapes", lambda source, _token = None: shapes[source[1]])
    q = "transformer.transformer_blocks.0.attn.to_q"
    shapes["good.safetensors"] = {f"{q}.lora_A.weight": [4, 3072], f"{q}.lora_B.weight": [3072, 4]}
    shapes["big.safetensors"] = {f"{q}.lora_A.weight": [4, 4096], f"{q}.lora_B.weight": [4096, 4]}
    shapes["other.safetensors"] = {"diffusion_model.layers.0.attention.qkv.lora_A.weight": [4, 9]}
    ask = lambda name, family = "flux.2-klein", dim = 3072: dl.native_lora_refusal(  # noqa: E731
        [(name, 1.0)], family, None, dim
    )
    assert ask("good.safetensors") is None and ask("big.safetensors", dim = None) is None
    assert "made for FLUX.2-klein-9B" in ask("big.safetensors")
    assert "holds no LoRA weights" in ask("other.safetensors")
    assert ask("other.safetensors", "z-image") is None and ask("big.safetensors", "sdxl") is None
    assert ask("missing.safetensors") is None


def test_two_repos_with_the_same_file_name_are_both_checked(monkeypatch):
    q, name = "transformer.transformer_blocks.0.attn.to_q.lora_A.weight", "lora.safetensors"
    width = {"me/big": 4096, "me/good": 3072}
    monkeypatch.setattr(dl, "lora_sources", lambda loras, **_k: [(i, name) for i, _w in loras])
    monkeypatch.setattr(dl, "lora_file_shapes", lambda source, _t = None: {q: [4, width[source[0]]]})
    for order in (["me/big", "me/good"], ["me/good", "me/big"]):
        reason = dl.native_lora_refusal([(i, 1.0) for i in order], "flux.2-klein", None, 3072)
        assert reason.startswith("me/big was made for FLUX.2-klein-9B")


def test_the_load_route_refuses_it(monkeypatch):
    from types import SimpleNamespace

    from fastapi import HTTPException

    from core.inference import diffusion_compat
    from routes import inference

    asked = {}

    def refusal(loras, *args):
        asked["args"] = args
        return "a.safetensors was made for another size."

    monkeypatch.setattr(diffusion_compat, "flux2_inner_dim_for_pick", lambda *_a, **_k: 3072)
    monkeypatch.setattr(dl, "native_lora_refusal", refusal)
    request = SimpleNamespace(
        loras = [SimpleNamespace(id = "me/a", weight = 1.0)],
        hf_token = "t",
        model_path = "unsloth/FLUX.2-klein-4B-GGUF",
        gguf_filename = "FLUX.2-klein-4B-Q4_K_M.gguf",
    )
    fam = SimpleNamespace(name = "flux.2-klein")
    with pytest.raises(HTTPException, match = "another size"):
        inference._refuse_sd_cpp_loras(request, fam)
    assert asked.pop("args") == ("flux.2-klein", "t", 3072)
    request.loras = [SimpleNamespace(id = "me/a", weight = 0)]
    inference._refuse_sd_cpp_loras(request, fam)
    assert not asked
