# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native-format Z-Image LoRAs (fused ``attention.qkv`` / ``attention.out``) land on to_q / to_k / to_v / to_out.0."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("safetensors")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "ZImagePipeline"):
    pytest.skip("this diffusers has no Z-Image pipeline", allow_module_level = True)

from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion_lora_files as lf  # noqa: E402

FAMILY = "z-image"
ENV = "UNSLOTH_DIFFUSION_ZIMAGE_NATIVE_LORA"
DIM, RANK, ALPHA = 32, 4, 2.0
BLOCKS = ("layers.0", "layers.1", "noise_refiner.0", "context_refiner.0")
# (native module, its rows): every block's fused attention plus an FFN layer diffusers already maps.
MODULES = (("attention.qkv", 3 * DIM), ("attention.out", DIM), ("feed_forward.w1", None))


def _pipe():
    torch.manual_seed(0)
    transformer = diffusers.ZImageTransformer2DModel(
        all_patch_size = (2,),
        all_f_patch_size = (1,),
        in_channels = 4,
        dim = DIM,
        n_layers = 2,
        n_refiner_layers = 1,
        n_heads = 2,
        n_kv_heads = 2,
        cap_feat_dim = 16,
        axes_dims = [4, 6, 6],
        axes_lens = [64, 32, 32],
    ).to(torch.float32)
    return diffusers.ZImagePipeline(
        scheduler = None, vae = None, text_encoder = None, tokenizer = None, transformer = transformer
    )


def _pairs():
    g = torch.Generator().manual_seed(7)
    ffn = _pipe().transformer.layers[0].feed_forward.w1.out_features
    pairs = {}
    for block in BLOCKS:
        for module, rows in MODULES:
            pairs[f"{block}.{module}"] = (
                torch.randn(RANK, DIM, generator = g),
                torch.randn(rows or ffn, RANK, generator = g),
            )
    return pairs


def _expected(pairs):
    out = {}
    for stem, (a, b) in pairs.items():
        delta = (ALPHA / RANK) * b @ a
        if stem.endswith(".attention.qkv"):
            for name, part in zip(("to_q", "to_k", "to_v"), delta.chunk(3, dim = 0)):
                out[stem[: -len("qkv")] + name] = part
        elif stem.endswith(".attention.out"):
            out[stem[: -len("out")] + "to_out.0"] = delta
        else:
            out[stem] = delta
    return out


def _native(
    pairs,
    down_up,
    prefix = "diffusion_model.",
):
    """The reference UI's native save: fused names, ``.alpha`` per module, as ``lora_down/up`` or ``lora_A/B``."""
    a_name, b_name = ("lora_down", "lora_up") if down_up else ("lora_A", "lora_B")
    sd = {}
    for stem, (a, b) in pairs.items():
        sd[f"{prefix}{stem}.{a_name}.weight"] = a
        sd[f"{prefix}{stem}.{b_name}.weight"] = b
        sd[f"{prefix}{stem}.alpha"] = torch.tensor(ALPHA)
    return sd


def _split_pairs(pairs):
    """``module -> (A, B)`` in diffusers' names with ``B @ A`` the same delta: q / k / v share the fused ``A``."""
    out = {}
    for stem, (a, b) in pairs.items():
        b = b * (ALPHA / RANK)
        if stem.endswith(".attention.qkv"):
            for name, part in zip(("to_q", "to_k", "to_v"), b.chunk(3, dim = 0)):
                out[stem[: -len("qkv")] + name] = (a, part)
        elif stem.endswith(".attention.out"):
            out[stem[: -len("out")] + "to_out.0"] = (a, b)
        else:
            out[stem] = (a, b)
    return out


def _diffusers_split(pairs):
    sd = {}
    for stem, (a, b) in _split_pairs(pairs).items():
        sd[f"transformer.{stem}.lora_A.weight"] = a
        sd[f"transformer.{stem}.lora_B.weight"] = b
    return sd


def _kohya(pairs):
    """kohya-style ``lora_unet_`` with split to_q / to_k / to_v and to_out_0, which diffusers already converts."""
    sd = {}
    for stem, (a, b) in _split_pairs(pairs).items():
        name = "lora_unet_" + stem.replace(".", "_")
        sd[f"{name}.lora_down.weight"] = a
        sd[f"{name}.lora_up.weight"] = b
        sd[f"{name}.alpha"] = torch.tensor(float(RANK))
    return sd


def _deltas(pipe, name = "a"):
    out = {}
    for module_name, module in pipe.transformer.named_modules():
        if hasattr(module, "get_delta_weight") and name in getattr(module, "lora_A", {}):
            out[module_name] = module.get_delta_weight(name)
    return out


def _save(tmp_path, sd):
    path = tmp_path / "adapter.safetensors"
    save_file({k: v.detach().clone().contiguous() for k, v in sd.items()}, str(path))
    return str(path)


def _load(path):
    pipe = _pipe()
    lf.load_adapter(pipe, path, "a", FAMILY)
    return pipe


@pytest.mark.parametrize("prefix", ["diffusion_model.", "transformer.", "model.diffusion_model."])
@pytest.mark.parametrize("down_up", [True, False], ids = ["lora_down_up", "lora_A_B"])
def test_native_fused_attention_loads_every_layer(tmp_path, monkeypatch, down_up, prefix):
    monkeypatch.delenv(ENV, raising = False)
    pairs = _pairs()
    expected = _expected(pairs)
    got = _deltas(_load(_save(tmp_path, _native(pairs, down_up, prefix))))
    assert sorted(got) == sorted(expected)
    for module, delta in expected.items():
        torch.testing.assert_close(got[module], delta, rtol = 1e-5, atol = 1e-5)


def test_native_matches_the_diffusers_split_of_the_same_adapter(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    pairs = _pairs()
    (tmp_path / "native").mkdir()
    (tmp_path / "split").mkdir()
    native = _deltas(_load(_save(tmp_path / "native", _native(pairs, True))))
    split = _deltas(_load(_save(tmp_path / "split", _diffusers_split(pairs))))
    assert sorted(native) == sorted(split)
    for module in split:
        torch.testing.assert_close(native[module], split[module], rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize("layout", ["diffusers_split", "kohya"])
def test_other_layouts_load_by_path_unchanged(tmp_path, monkeypatch, layout):
    """diffusers-format and ``lora_unet_`` files never reach the rewrite: the same path goes to diffusers."""
    monkeypatch.delenv(ENV, raising = False)
    pairs = _pairs()
    path = _save(tmp_path, (_diffusers_split if layout == "diffusers_split" else _kohya)(pairs))
    sources = []
    real = lf._load_lora_weights
    monkeypatch.setattr(
        lf,
        "_load_lora_weights",
        lambda pipe, src, name: (sources.append(src), real(pipe, src, name)),
    )
    got = _deltas(_load(path))
    assert sources == [path]
    expected = _expected(pairs)
    assert sorted(got) == sorted(expected)
    for module, delta in expected.items():
        torch.testing.assert_close(got[module], delta, rtol = 1e-4, atol = 1e-4)


def test_block_with_split_and_fused_names_is_left_to_diffusers(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    pairs = _pairs()
    sd = _native(pairs, True)
    a, b = pairs["layers.0.attention.qkv"]
    sd["diffusion_model.layers.0.attention.to_q.lora_down.weight"] = a
    sd["diffusion_model.layers.0.attention.to_q.lora_up.weight"] = b[:DIM]
    sd["diffusion_model.layers.0.attention.to_q.alpha"] = torch.tensor(ALPHA)
    path = _save(tmp_path, sd)
    sources = []
    monkeypatch.setattr(lf, "_load_lora_weights", lambda pipe, src, name: sources.append(src))
    monkeypatch.setattr(lf, "_require_loaded", lambda pipe, name: None)
    lf.load_adapter(_pipe(), path, "a", FAMILY)
    assert sources == [path]


@pytest.mark.parametrize("value", ["0", "off"])
def test_kill_switch_restores_the_diffusers_path(tmp_path, monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    path = _save(tmp_path, _native(_pairs(), True))
    sources = []
    real = lf._load_lora_weights
    monkeypatch.setattr(
        lf,
        "_load_lora_weights",
        lambda pipe, src, name: (sources.append(src), real(pipe, src, name)),
    )
    got = _deltas(_load(path))
    assert sources == [path]
    # diffusers leaves the fused qkv unsplit, so PEFT drops it: no to_q / to_k / to_v delta
    assert not any(m.endswith(("to_q", "to_k", "to_v")) for m in got)


def test_other_families_are_untouched(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    calls = []
    monkeypatch.setattr(lf, "_load_zimage", lambda *a: calls.append(a) or True, raising = False)
    monkeypatch.setattr(lf, "_load_lora_weights", lambda *a: None)
    monkeypatch.setattr(lf, "_require_loaded", lambda *a: None)
    lf.load_adapter(_pipe(), _save(tmp_path, _native(_pairs(), True)), "a", "flux.1")
    assert calls == []


def test_an_odd_qkv_row_count_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising = False)
    sd = {
        "diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.randn(RANK, DIM),
        "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.randn(3 * DIM + 1, RANK),
    }
    with pytest.raises(ValueError, match = "cannot be split"):
        lf.load_adapter(_pipe(), _save(tmp_path, sd), "a", FAMILY)
