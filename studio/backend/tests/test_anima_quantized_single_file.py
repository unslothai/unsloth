# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""INT8, ConvRot INT8 and FP8 Anima files were refused after their download; they load as the file's own weights."""

from __future__ import annotations

import json
import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
safetensors_torch = pytest.importorskip("safetensors.torch")
pytest.importorskip("diffusers.models.condition_embedders.condition_embedder_anima")

from core.inference.diffusion_anima import load_anima_single_file, split_anima_checkpoint  # noqa: E402
from core.inference.diffusion_convrot import build_convrot_hadamard  # noqa: E402

GROUP = 64
DIM = 64
# diffusers name -> the published file's name
_NAMES = (
    ("time_embed.t_embedder", "t_embedder.1"),
    ("time_embed.norm", "t_embedding_norm"),
    ("transformer_blocks", "blocks"),
    ("norm1.linear_1", "adaln_modulation_self_attn.1"),
    ("norm1.linear_2", "adaln_modulation_self_attn.2"),
    ("norm2.linear_1", "adaln_modulation_cross_attn.1"),
    ("norm2.linear_2", "adaln_modulation_cross_attn.2"),
    ("norm3.linear_1", "adaln_modulation_mlp.1"),
    ("norm3.linear_2", "adaln_modulation_mlp.2"),
    ("attn1", "self_attn"),
    ("attn2", "cross_attn"),
    ("norm_q", "q_norm"),
    ("norm_k", "k_norm"),
    ("to_q", "q_proj"),
    ("to_k", "k_proj"),
    ("to_v", "v_proj"),
    ("to_out.0", "output_proj"),
    ("ff.net.0.proj", "mlp.layer1"),
    ("ff.net.2", "mlp.layer2"),
    ("patch_embed.proj", "x_embedder.proj.1"),
    ("norm_out.linear_1", "final_layer.adaln_modulation.1"),
    ("norm_out.linear_2", "final_layer.adaln_modulation.2"),
    ("proj_out", "final_layer.linear"),
)


def _published(name: str) -> str:
    for ours, theirs in _NAMES:
        name = name.replace(ours, theirs)
    return "net." + name


@pytest.fixture(scope = "module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("anima")
    torch.manual_seed(3)
    transformer = diffusers.CosmosTransformer3DModel(
        in_channels = 16,
        out_channels = 16,
        num_attention_heads = 2,
        attention_head_dim = DIM // 2,
        num_layers = 2,
        mlp_ratio = 2.0,
        text_embed_dim = DIM,
        adaln_lora_dim = 16,
        max_size = (4, 16, 16),
        patch_size = (1, 2, 2),
        concat_padding_mask = True,
        extra_pos_embed_type = None,
    ).eval()
    conditioner = diffusers.AnimaTextConditioner(
        source_dim = DIM,
        target_dim = DIM,
        model_dim = DIM,
        num_layers = 1,
        num_attention_heads = 2,
        target_vocab_size = 32,
    ).eval()
    transformer.save_config(root / "transformer")
    conditioner.save_config(root / "text_conditioner")
    state = {_published(k): v.detach().clone() for k, v in transformer.state_dict().items()}
    state.update(
        {f"net.llm_adapter.{k}": v.detach().clone() for k, v in conditioner.state_dict().items()}
    )
    return root, state


def _quantized(
    state: dict,
    kind: str,
    *,
    marked: bool = True,
) -> tuple[dict, dict]:
    """The file as people publish it, and the same weights rounded the same way but stored whole."""
    file, whole = {}, {}
    for key, value in state.items():
        value = value.float()
        name = key.removesuffix(".weight")
        if (
            ".blocks." not in key.replace("net.blocks", ".blocks")
            or not (key.endswith("_proj.weight") or ".mlp.layer" in key)
            or "llm_adapter" in key
        ):
            file[key] = whole[key] = value.to(torch.bfloat16)
            continue
        if kind == "fp8":
            scale = value.abs().max() / 448.0
            codes = (value / scale).to(torch.float8_e4m3fn)
            whole[key] = (codes.float() * scale).to(torch.bfloat16)
            conf = {"format": "float8_e4m3fn"}
        else:
            hadamard = build_convrot_hadamard(GROUP) if kind == "convrot" else None
            rows = value
            if hadamard is not None:
                rows = (rows.reshape(len(rows), -1, GROUP) @ hadamard.T).reshape(rows.shape)
            scale = rows.abs().amax(dim = 1, keepdim = True) / 127.0
            codes = torch.round(rows / scale).to(torch.int8)
            back = codes.float() * scale
            if hadamard is not None:
                back = (back.reshape(len(rows), -1, GROUP) @ hadamard).reshape(rows.shape)
            whole[key] = back.to(torch.bfloat16)
            conf = {"format": "int8_tensorwise"}
            if hadamard is not None:
                conf.update(convrot = True, convrot_groupsize = GROUP)
        file[key] = codes
        file[name + ".weight_scale"] = scale
        file[name + ".comfy_quant"] = torch.tensor(
            list(json.dumps(conf).encode()), dtype = torch.uint8
        )
    return file, whole


def _save(path, tensors) -> str:
    safetensors_torch.save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(path))
    return str(path)


def _picture_step(transformer, conditioner) -> torch.Tensor:
    torch.manual_seed(5)
    text = conditioner(
        source_hidden_states = torch.randn(1, 6, DIM, dtype = torch.bfloat16),
        target_input_ids = torch.randint(0, 32, (1, 6)),
    )
    text = text if torch.is_tensor(text) else text[0]
    return transformer(
        hidden_states = torch.randn(1, 16, 1, 8, 8, dtype = torch.bfloat16),
        timestep = torch.tensor([0.5], dtype = torch.bfloat16),
        encoder_hidden_states = text.to(torch.bfloat16),
        padding_mask = torch.zeros(1, 1, 8, 8, dtype = torch.bfloat16),
        return_dict = False,
    )[0]


@pytest.mark.parametrize("kind", ["int8", "convrot", "fp8"])
def test_a_quantized_file_gives_the_output_of_the_same_weights_stored_whole(tmp_path, base, kind):
    root, state = base
    file, whole = _quantized(state, kind)
    assert sum(k.endswith(".comfy_quant") for k in file) == 20
    load = lambda tensors, name: load_anima_single_file(  # noqa: E731
        _save(tmp_path / name, tensors), str(root), torch.bfloat16, local_files_only = True
    )
    got, want = load(file, "quantized.safetensors"), load(whole, "whole.safetensors")
    for ours, theirs in zip(got, want):
        a, b = ours.state_dict(), theirs.state_dict()
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in b)
    with torch.no_grad():
        assert torch.equal(_picture_step(*got), _picture_step(*want))


def test_codes_are_never_taken_for_weights(tmp_path, base):
    _root, state = base
    file, _whole = _quantized(state, "int8")
    with pytest.raises(ValueError, match = "quantised"):
        split_anima_checkpoint(dict(file))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_memory_estimate_counts_quantized_layers_widened(tmp_path, monkeypatch, dtype):
    import core.inference.diffusion as d

    monkeypatch.setattr(d, "comfy_int8_backend", lambda *a, **k: "torchao")
    mark = json.dumps({"format": "int8_tensorwise"}).encode()
    header, at = {}, len(mark)
    for i in range(4):
        name = f"net.blocks.{i}.self_attn.q_proj"
        for leaf, tag, shape, size in (
            ("comfy_quant", "U8", [len(mark)], 0),
            ("weight", "I8", [4096, 4096], 4096 * 4096),
            ("weight_scale", "F32", [4096, 1], 4 * 4096),
        ):
            span = [at, at + size] if size else [0, len(mark)]
            header[f"{name}.{leaf}"] = {"dtype": tag, "shape": shape, "data_offsets": span}
            at += size
    raw = json.dumps(header).encode()
    path = tmp_path / "header_only.safetensors"
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + mark)
    target = types.SimpleNamespace(device = "cuda", dtype = dtype)
    fam = d.detect_family("circlestone-labs/Anima")
    assert d.is_anima_family(fam)
    for fp8_storage in (False, True):
        mib = d.DiffusionBackend._comfy_single_file_resident_mib(
            str(path), fam, target, None, fp8_storage = fp8_storage
        )
        assert mib == 4 * 32 + 1
