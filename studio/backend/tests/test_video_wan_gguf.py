# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan GGUF files from sd.cpp's converter: folded patch embedding, no leading ones, small tensors quantized."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
gguf = pytest.importorskip("gguf")

from core.inference.diffusion_content import inspect_checkpoint  # noqa: E402
from core.inference.video_wan_gguf import engine_converted_state  # noqa: E402

BLOCK = [
    *(
        f"{a}.{p}.{w}"
        for a in ("self_attn", "cross_attn")
        for p in "qkvo"
        for w in ("weight", "bias")
    ),
    *(f"{a}.norm_{p}.weight" for a in ("self_attn", "cross_attn") for p in "qk"),
    *(f"{m}.{w}" for m in ("ffn.0", "ffn.2", "norm3") for w in ("weight", "bias")),
    "modulation",
]
TOP = [
    *(
        f"{m}.{w}"
        for m in ("text_embedding.0", "text_embedding.2", "time_embedding.0", "time_embedding.2")
        for w in ("weight", "bias")
    ),
    *(
        f"{m}.{w}"
        for m in ("time_projection.1", "head.head", "patch_embedding")
        for w in ("weight", "bias")
    ),
    "head.modulation",
]
NAMES = [f"blocks.0.{name}" for name in BLOCK] + TOP


@pytest.fixture
def tiny(tmp_path):
    """A tiny Wan transformer, and a function that writes it as a GGUF file."""
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    torch.manual_seed(0)
    model = diffusers.WanTransformer3DModel(
        num_attention_heads = 2,
        attention_head_dim = 32,
        in_channels = 4,
        out_channels = 4,
        text_dim = 32,
        freq_dim = 32,
        ffn_dim = 64,
        num_layers = 1,
        cross_attn_norm = True,
        rope_max_seq_len = 32,
    )
    model.save_pretrained(tmp_path / "base" / "transformer")
    marked = {name: torch.tensor([i]) for i, name in enumerate(NAMES)}
    ours = {int(v): k for k, v in convert_wan_transformer_to_diffusers(dict(marked)).items()}
    weights = {name: model.state_dict()[ours[i]].float() for i, name in enumerate(NAMES)}
    assert len(weights) == len(model.state_dict())

    def write(folded, small):
        path = tmp_path / "FastWan2.2-TI2V-5B-Q8_0.gguf"
        writer = gguf.GGUFWriter(str(path), "wan")
        for name, value in weights.items():
            kind = gguf.GGMLQuantizationType.F32
            if folded:
                value = value.flatten(0, 1) if value.ndim == 5 else value
                value = value.squeeze(0) if name.endswith("modulation") else value
            if name.endswith("weight") and value.ndim == 2:
                kind = gguf.GGMLQuantizationType.Q8_0
            elif small is not None and value.ndim <= 2 and value.shape[-1] % 32 == 0:
                kind = small
            data = gguf.quants.quantize(value.numpy(), kind)
            writer.add_tensor(name, data, raw_dtype = kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    return model, write, tmp_path / "base"


@pytest.mark.parametrize("small", [None, "BF16", "Q8_0"])
def test_diffusers_loads_a_file_from_the_engines_converter(tiny, small):
    from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor

    model, write, base = tiny
    path = write(True, small and gguf.GGMLQuantizationType[small])
    got = diffusers.WanTransformer3DModel.from_single_file(
        engine_converted_state(str(path)),
        config = str(base),
        subfolder = "transformer",
        torch_dtype = torch.float32,
        quantization_config = diffusers.GGUFQuantizationConfig(compute_dtype = torch.float32),
    )
    state, quantized = got.state_dict(), set()
    for name, want in model.state_dict().items():
        value = state[name]
        if isinstance(value, GGUFParameter):
            quantized.add(name)
            value = dequantize_gguf_tensor(value)
        assert value.shape == want.shape, name
        assert torch.allclose(value.float(), want.float(), atol = 0.02), name
    block = {n for n, v in model.state_dict().items() if n.startswith("blocks.") and v.ndim == 2}
    assert len(block) == 10 and block <= quantized
    call = dict(
        hidden_states = torch.randn(1, 4, 1, 8, 8),
        timestep = torch.tensor([500]),
        encoder_hidden_states = torch.randn(1, 4, 32),
        return_dict = False,
    )
    with torch.no_grad():
        assert torch.allclose(got(**call)[0], model.float()(**call)[0], atol = 0.05)


def test_a_file_with_wans_own_shapes_is_left_alone(tiny):
    _model, write, _base = tiny
    assert engine_converted_state(str(write(False, None))) is None


def _header(
    path,
    width = 3072,
    channels = 48,
):
    import numpy as np

    path.parent.mkdir(exist_ok = True)
    writer = gguf.GGUFWriter(str(path), "wan")
    shapes = {
        "patch_embedding.weight": (width * channels, 1, 2, 2),
        "patch_embedding.bias": (width,),
    }
    shapes |= {"blocks.0.modulation": (6, width), "head.modulation": (2, width)}
    for name, shape in shapes.items():
        writer.add_tensor(name, np.zeros(shape, dtype = np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


@pytest.mark.parametrize(
    ("width", "channels", "family"),
    [(3072, 48, "wan2.2-ti2v-5b"), (1536, 16, "wan2.1-t2v-1.3b"), (3072, 7, None)],
)
def test_the_family_is_read_from_a_folded_patch_embedding(tmp_path, width, channels, family):
    path = _header(tmp_path / "model.gguf", width, channels)
    assert inspect_checkpoint(path).family == family


@pytest.mark.parametrize("folder", ["FastWan2.2-TI2V-5B", "FastWan2.2-TI2V-5B-FullAttn", "clips"])
def test_a_fastwan_file_on_this_computer_loads_and_is_listed(tmp_path, folder):
    from core.inference.video import VideoBackend
    from hub.utils.comfy_models import _offer_loose_checkpoint

    path = _header(tmp_path / folder / "FastWan2.2-TI2V-5B-Q6_K.gguf")
    fam = VideoBackend().validate_load_request(
        str(tmp_path / folder), gguf_filename = "FastWan2.2-TI2V-5B-Q6_K.gguf", model_kind = "gguf"
    )
    assert fam.name == "wan2.2-ti2v-5b"
    assert _offer_loose_checkpoint(Path(path))
