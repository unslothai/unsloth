# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4's own -nf4 export: fused attention.qkv, attention.o, and a quantization_config in config.json. CPU only."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
bnb = pytest.importorskip("bitsandbytes")

from core.inference import diffusion_ideogram4 as ide4  # noqa: E402

from .test_diffusion_ideogram4_6 import _nf4_dequant, _nf4_quantize  # noqa: E402

CONFIG = {
    "_class_name": "Ideogram4Transformer2DModel",
    "adaln_dim": 64,
    "attention_head_dim": 32,
    "in_channels": 64,
    "intermediate_size": 128,
    "llm_features_dim": 64,
    "mrope_section": [6, 5, 5],
    "norm_eps": 1e-5,
    "num_attention_heads": 2,
    "num_layers": 1,
    "rope_theta": 10000,
}
# As published in transformer/config.json of unsloth/ideogram-4-nf4.
QUANTIZATION = {
    "_load_in_4bit": True,
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_quant_storage": "uint8",
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": False,
    "load_in_4bit": True,
    "quant_method": "bitsandbytes",
}


def _reference(seed: int):
    if not hasattr(diffusers, "Ideogram4Transformer2DModel"):
        pytest.skip("diffusers lacks Ideogram4Transformer2DModel")
    torch.manual_seed(seed)
    return diffusers.Ideogram4Transformer2DModel(
        **{k: v for k, v in CONFIG.items() if k != "_class_name"}
    ).eval()


def _write(folder, model) -> None:
    from safetensors.torch import save_file

    dense = {k: v.contiguous() for k, v in model.state_dict().items() if not k.endswith("inv_freq")}
    linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    names = {k[: -len(".weight")]: v for k, v in dense.items() if k.endswith(".weight")}
    weights = {n: v for n, v in names.items() if n in linears}
    for name in [n for n in weights if n.endswith("attention.to_q")]:
        base = name[: -len("to_q")]
        weights[base + "qkv"] = torch.cat([weights.pop(base + p) for p in ("to_q", "to_k", "to_v")])
        weights[base + "o"] = weights.pop(base + "to_out.0")
    out = {k: v.to(torch.bfloat16) for k, v in dense.items() if k[: -len(".weight")] not in linears}
    for name, weight in weights.items():
        key = name + ".weight"
        out[key], out[key + ".absmax"], out[key + ".quant_map"] = _nf4_quantize(weight)
        state = {
            "quant_type": "nf4",
            "blocksize": 64,
            "dtype": "bfloat16",
            "shape": list(weight.shape),
        }
        out[key + ".quant_state.bitsandbytes__nf4"] = torch.tensor(
            list(json.dumps(state).encode()), dtype = torch.uint8
        )
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({**CONFIG, "quantization_config": QUANTIZATION}))
    save_file(out, str(folder / "diffusion_pytorch_model.safetensors"))


@pytest.mark.parametrize("subfolder", ["transformer", "unconditional_transformer"])
def test_the_published_nf4_towers_load_with_every_weight(tmp_path, subfolder):
    reference = _reference(len(subfolder))
    _write(tmp_path / subfolder, reference)

    model = ide4.load_ideogram4_transformer(str(tmp_path), subfolder, torch.bfloat16)

    assert type(model) is diffusers.Ideogram4Transformer2DModel
    assert not [n for n, p in model.named_parameters() if p.is_meta]
    checked = 0
    for name, layer in reference.named_modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        loaded = model.get_submodule(name)
        assert isinstance(loaded, bnb.nn.Linear4bit), name
        state = loaded.weight.quant_state
        got = _nf4_dequant(
            loaded.weight.data, state.absmax, _nf4_quantize(layer.weight)[2], layer.weight.shape
        )
        want = _nf4_dequant(*_nf4_quantize(layer.weight), layer.weight.shape)
        assert torch.equal(got, want), name
        checked += 1
    assert checked >= 10
    # Ideogram's loader casts the position table with the rest of the model (quantized_loading.py), as our fp8 path does.
    table = reference.rotary_emb.inv_freq
    assert torch.equal(model.rotary_emb.inv_freq, table.to(torch.bfloat16))
