# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Published .safetensors files with a short mark after the last tensor: the library refuses them, Studio reads them."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")
nn = torch.nn

import core.inference.damaged_files as damaged  # noqa: E402
import core.inference.diffusion_comfy_quant as cq  # noqa: E402
from core.inference import diffusion_content as dc  # noqa: E402
from core.inference import video_ltx2, video_ltx25  # noqa: E402
from core.inference.prequant_safetensors import _mapped_tensors, open_tensors  # noqa: E402

from .test_diffusion_comfy_quant import DIM, GROUP, _conf, _convert, _int8, _save, _sfm, _Tiny  # noqa: E402

MARK = b"\nmark_model.safetensors_1785789862\n"


def _marked(path, extra = MARK):
    with open(path, "ab") as handle:
        handle.write(extra)
    return str(path)


def _denoiser(tmp_path, name):
    torch.manual_seed(2)
    dense, tensors = _Tiny(), {}
    for b, block in enumerate(dense.blocks):
        qkv = torch.cat([block.to_q.weight, block.to_k.weight, block.to_v.weight]).detach()
        bias = torch.cat([block.to_q.bias, block.to_k.bias, block.to_v.bias]).detach()
        codes, scale = _int8(qkv, GROUP)
        tensors[f"blocks.{b}.qkv.weight"], tensors[f"blocks.{b}.qkv.weight_scale"] = codes, scale
        tensors[f"blocks.{b}.qkv.bias"] = bias
        tensors[f"blocks.{b}.qkv.comfy_quant"] = _conf(
            format = "int8_tensorwise", convrot = True, convrot_groupsize = GROUP
        )
        tensors[f"blocks.{b}.out.weight"] = block.to_out.weight.detach().clone()
        tensors[f"blocks.{b}.out.bias"] = block.to_out.bias.detach().clone()
        for part in ("weight", "bias"):
            value = getattr(block.adaLN_modulation[0], part)
            tensors[f"blocks.{b}.adaLN_modulation.0.{part}"] = value.detach().clone()
    tensors["norm.weight"] = dense.norm.weight.detach().clone()
    tensors["norm.bias"] = dense.norm.bias.detach().clone()
    return _save(tmp_path / name, tensors)


@pytest.mark.parametrize("keep_key", [None, lambda key: True])
def test_a_marked_denoiser_loads_the_same_weights(tmp_path, monkeypatch, keep_key):
    from safetensors import SafetensorError, safe_open

    monkeypatch.setattr(cq, "_mapping", lambda cls: (_convert, _sfm()))

    def load(path):
        return cq.load_comfy_quant_transformer(
            _Tiny,
            path,
            cq.refuse_comfy_quant(path),
            {"torch_dtype": torch.float32, "config": "base/repo", "subfolder": "transformer"},
            family = "z-image",
            int8_backend = None,
            keep_key = keep_key,
        ).state_dict()

    want = load(_denoiser(tmp_path, "plain.safetensors"))
    path = _marked(_denoiser(tmp_path, "marked.safetensors"))
    with pytest.raises(SafetensorError):
        safe_open(path, "pt").keys()
    got = load(path)
    assert want.keys() == got.keys() and all(torch.equal(got[k], v) for k, v in want.items())
    assert any(k.endswith("to_q.weight") for k in got) and DIM in got["blocks.0.to_q.weight"].shape


def test_only_what_studio_reads_itself_is_let_through(tmp_path, monkeypatch):
    quantized = _marked(_denoiser(tmp_path, "q.safetensors"))
    dense = _marked(_save(tmp_path / "d.safetensors", {"a.weight": torch.zeros(4, 4)}))
    assert damaged.has_end_bytes(quantized) and damaged.has_end_bytes(dense)
    assert damaged.damaged_denoiser_reason(quantized) is None
    told = damaged.damaged_denoiser_reason(dense)
    assert f"{len(MARK)} extra bytes" in told and "a new download does not help" in told
    monkeypatch.setattr(dc, "refusal_for", lambda *_a: None)
    dc.assert_local_pick_is_dit(str(tmp_path), "q.safetensors", "images")
    with pytest.raises(ValueError, match = "pick another upload"):
        dc.assert_local_pick_is_dit(str(tmp_path), "d.safetensors", "images")


def test_a_file_that_is_cut_or_far_too_long_stays_damaged(tmp_path):
    long = _marked(_denoiser(tmp_path, "long.safetensors"), b"x" * (damaged.MAX_END_BYTES + 1))
    assert "longer than its list" in damaged.damaged_denoiser_reason(long)
    assert not damaged.has_end_bytes(long)
    whole = _denoiser(tmp_path, "whole.safetensors")
    assert damaged.damaged_denoiser_reason(whole) is None and not damaged.has_end_bytes(whole)
    cut = tmp_path / "cut.safetensors"
    with open(whole, "rb") as handle:
        cut.write_bytes(handle.read()[:-5])
    assert "not complete" in damaged.damaged_denoiser_reason(str(cut))
    assert not damaged.has_end_bytes(str(tmp_path / "missing.safetensors"))


def test_the_other_readers_of_a_single_file(tmp_path):
    tensors = {
        "model.diffusion_model.a.weight": torch.randn(2, 3),
        "vae.b": torch.randn(4),
        "vae.c": torch.ones(3, dtype = torch.uint8),
    }
    plain = _save(tmp_path / "plain.safetensors", tensors, {"who": "me"})
    marked = _marked(_save(tmp_path / "marked.safetensors", tensors, {"who": "me"}))
    for read in (
        video_ltx2._load_checkpoint_without_dit,
        lambda p: video_ltx25._read_tensors(p, lambda k: k.startswith("vae.")),
    ):
        want, got = read(plain), read(marked)
        assert want and want.keys() == got.keys()
        assert all(torch.equal(got[k], v) for k, v in want.items())
    assert video_ltx2.read_checkpoint_header(marked) == video_ltx2.read_checkpoint_header(plain)
    with open_tensors(marked) as handle:
        assert handle.metadata() == {"who": "me"} and sorted(handle.keys()) == sorted(tensors)
    with pytest.raises(ValueError, match = "does not match its header"):
        _mapped_tensors(marked)  # hosted checkpoints stay strict


def test_a_marked_text_encoder_loads(tmp_path):
    transformers = pytest.importorskip("transformers")
    import core.inference.diffusion_comfy_components as C

    cfg = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
    )
    ref = transformers.Qwen3Model(cfg).state_dict()
    path = _marked(
        _save(tmp_path / "qwen_3.safetensors", {f"model.{k}": v for k, v in ref.items()})
    )
    C._refuse_damaged_file(path)
    enc = C.build_text_encoder(
        path, encoder_cls = transformers.Qwen3Model, config = cfg, dtype = torch.float32
    )
    assert all(torch.equal(enc.state_dict()[k], v) for k, v in ref.items())
