# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ideogram 4's own -nf4 export: fused attention.qkv, attention.o, and a quantization_config in config.json. CPU only."""

from __future__ import annotations

import json
from types import SimpleNamespace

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
        pytest.skip(reason = "this diffusers release has no Ideogram4Transformer2DModel")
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


@pytest.mark.parametrize("layout", ["vendor nf4", "vendor fp8", "vendor fp8 stored", "diffusers"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_the_position_table_is_the_bf16_one_on_every_card(tmp_path, layout, dtype):
    """The checkpoint expects the table its own loader rounds to bf16. A T4 computes in fp16 and drew garbled text."""
    if layout == "vendor nf4":
        reference = _reference(3)
        _write(tmp_path / "transformer", reference)
    elif layout == "diffusers":
        _reference(3).save_pretrained(str(tmp_path / "transformer"))
    else:
        from .test_diffusion_ideogram4_host_ram import _vendor_fp8_repo
        _vendor_fp8_repo(tmp_path)

    model = ide4.load_ideogram4_transformer(
        str(tmp_path), "transformer", dtype, fp8_storage = layout == "vendor fp8 stored"
    )

    head, base = model.config.attention_head_dim, model.config.rope_theta
    exact = 1.0 / (base ** (torch.arange(0, head, 2, dtype = torch.float32) / head))
    want = exact.to(torch.bfloat16).float()
    assert not torch.equal(want, exact)
    assert torch.equal(model.rotary_emb.inv_freq.float(), want)
    assert model.dtype == dtype


def test_both_towers_of_the_diffusers_version_get_the_bf16_table(tmp_path, monkeypatch):
    towers = ("transformer", "unconditional_transformer")
    for seed, name in enumerate(towers):
        _reference(seed).save_pretrained(str(tmp_path / name))
    monkeypatch.setattr(ide4, "_patch_create_causal_mask", lambda: None)
    monkeypatch.setattr(ide4, "load_krea2_tokenizer", lambda *_a, **_k: None)
    monkeypatch.setattr(ide4, "install_text_encoder_device_guard", lambda _pipe: True)
    part = SimpleNamespace(from_pretrained = lambda *_a, **_k: None)
    monkeypatch.setattr(diffusers, "AutoencoderKLFlux2", part)
    monkeypatch.setattr(diffusers, "FlowMatchEulerDiscreteScheduler", part)
    monkeypatch.setattr(diffusers, "Ideogram4Pipeline", lambda **parts: SimpleNamespace(**parts))

    pipe = ide4.load_ideogram4_pipeline(str(tmp_path), torch.float16, text_encoder = object())

    for seed, name in enumerate(towers):
        exact = _reference(seed).rotary_emb.inv_freq
        table = getattr(pipe, name).rotary_emb.inv_freq
        assert torch.equal(table.float(), exact.to(torch.bfloat16).float()), name


def test_ideogram46_in_the_diffusers_layout_keeps_its_exact_table(tmp_path):
    from core.inference import diffusion_ideogram4_6 as ide46

    from .test_diffusion_ideogram4_6 import _TINY

    cls = ide46._load_vendored("transformer_ideogram4_6").Ideogram46Transformer2DModel
    reference = cls(**_TINY)
    reference.save_pretrained(str(tmp_path / "transformer"))

    model = ide4.load_ideogram4_transformer(
        str(tmp_path), "transformer", torch.bfloat16, model_class = cls
    )

    assert model.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.equal(model.rotary_emb.inv_freq, reference.rotary_emb.inv_freq)


def test_an_offloaded_load_that_host_ram_cannot_hold_is_refused(tmp_path, monkeypatch):
    for name in ("transformer", "unconditional_transformer"):
        _write(tmp_path / name, _reference(1))
    (tmp_path / "text_encoder").mkdir()
    (tmp_path / "text_encoder" / "model.safetensors").write_bytes(b"")
    stored = {"transformer": 5000, "unconditional_transformer": 5000, "text_encoder": 5200}
    monkeypatch.setattr(ide4.os.path, "getsize", lambda p: stored[str(p).split("/")[-2]] << 20)

    def refusal(
        available,
        policy = "group",
        source = tmp_path,
        ready = False,
        **plan,
    ):
        return ide4.vendor_nf4_host_refusal(
            str(source),
            SimpleNamespace(offload_policy = policy, **{"stream_text_encoders": True, **plan}),
            text_encoder_ready = ready,
            host_total_mib = 12978,
            host_available_mib = available,
        )

    # a Colab T4: 10 GB free, 15.2 GB of weights and a 3 GB reserve
    assert "needs about 17.8 GB" in refusal(10240) and "10.0 GB is available" in refusal(10240)
    assert refusal(15200 + 3072) is None
    assert refusal(10000 + 3072, ready = True) is None
    assert refusal(10240, policy = "none") is None  # stays on the card
    assert refusal(10000 + 3072, policy = "model") is not None

    # the encoder stays on the card, or both denoisers leave host RAM before it arrives
    towers_only = [{"stream_text_encoders": False}, {"stream_transformer": False}]
    budget = {"requested_mode": "balanced", "stream_text_encoders": False}
    fits = {"group_floor_mib": 15000, "safe_device_budget_mib": 20000}
    towers_only.append({**budget, "estimates": fits})
    for plan in towers_only:
        assert refusal(10000 + 3072, **plan) is None
        assert "needs about 12.8 GB" in refusal(10240, **plan)
    # balanced on a card too small for the encoder: the post-load fit check offloads it too
    tight = {**budget, "estimates": {**fits, "safe_device_budget_mib": 13000}}
    assert "needs about 17.8 GB" in refusal(10240, **tight)

    assert refusal(None) is None
    assert refusal(10240, source = tmp_path / "missing") is None
    monkeypatch.setenv("UNSLOTH_DIFFUSION_HOST_RAM_CHECK", "0")
    assert refusal(10240) is None
