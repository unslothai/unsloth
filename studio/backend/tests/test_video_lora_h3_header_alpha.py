# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LightX2V's MiniMax-H3 Turbo LoRAs state their alpha in the file's header only (rank 128, alpha 8)."""

from __future__ import annotations

import json
import threading
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from safetensors.torch import save_file  # noqa: E402

from core.inference import video as vid  # noqa: E402
from core.inference import video_lora  # noqa: E402

H3 = "minimax-h3"
D, RANK = 32, 16
LAYER = "transformer_blocks.0.attn.to_out.0"
REQUEST = ("repo", None)
# As in minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors.
TURBO = {
    "alpha": "1",
    "format": "pt",
    "key_format": "minimax-h3-diffusers",
    "floating_dtype": "bfloat16",
}


def _net():
    torch.manual_seed(0)
    net = torch.nn.Module()
    net.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
    attn = net.transformer_blocks[0].attn = torch.nn.Module()
    attn.to_out = torch.nn.ModuleList([torch.nn.Linear(D, D, bias = False), torch.nn.Dropout(0.0)])
    return net


def _file(
    path,
    header,
    layer = LAYER,
    suffix = ".lora_{}.default.weight",
    alpha = None,
):
    torch.manual_seed(1)
    st = {
        layer + suffix.format("A"): torch.randn(RANK, D),
        layer + suffix.format("B"): torch.randn(D, RANK),
    }
    if alpha is not None:
        st[layer + ".alpha"] = torch.tensor(float(alpha))
    save_file(st, str(path), metadata = header)
    return str(path)


def _scale(path, family = H3):
    ((_a, _b, scale),) = video_lora.read_deltas([(path, 1.0)], family = family)[LAYER]
    return scale


def _moved(
    net,
    path,
    weight = 1.0,
):
    x = torch.randn(3, D, generator = torch.Generator().manual_seed(2))
    before = net.transformer_blocks[0].attn.to_out[0](x)
    video_lora.attach_side_branch_(net, [(path, weight)], family = H3)
    return net.transformer_blocks[0].attn.to_out[0](x) - before


def test_both_files_of_one_lora_change_the_model_alike(tmp_path):
    turbo = _file(tmp_path / "turbo.safetensors", TURBO)
    comfy = _file(
        tmp_path / "comfy.safetensors",
        {"format": "pt"},
        "diffusion_model.blocks.0.attn.out_proj",
        ".lora_{}.weight",
        alpha = 1,
    )
    assert _scale(turbo) == 1 / RANK
    assert torch.allclose(_moved(_net(), turbo), _moved(_net(), comfy), atol = 1e-5)


@pytest.mark.parametrize(
    "header, scale",
    [
        (None, 1.0),
        ({"format": "pt"}, 1.0),
        ({"alpha": str(RANK)}, 1.0),
        ({"alpha": "1", "rank": str(RANK)}, 1 / RANK),
        # A resized file: its header still names the rank and alpha of its source.
        ({"alpha": "256", "rank": "256"}, 1.0),
        ({"alpha": "256", "lora_rank": "256"}, 1.0),
        ({"alpha": "1", "baked_scale": "0.0625"}, 1.0),
        ({"alpha": "1", "alpha_tensors": "removed (scale baked)"}, 1.0),
        ({"alpha": "1", "alpha_normalized": "true"}, 1.0),
        ({"alpha": "0"}, 1.0),
        ({"alpha": "nan"}, 1.0),
        ({"alpha": "Dynamic"}, 1.0),
        ({"training_alpha": "1", "ss_network_alpha": "1"}, 1.0),
    ],
)
def test_only_a_plain_header_alpha_counts(tmp_path, header, scale):
    assert _scale(_file(tmp_path / "x.safetensors", header)) == scale


@pytest.mark.parametrize(
    "layer",
    [
        "diffusion_model.blocks.0.attn.out_proj",
        "lora_unet_blocks_0_attn_out_proj",
    ],
)
def test_layouts_of_other_loaders_keep_alpha_beside_the_layer(tmp_path, layer):
    # Their loaders ignore the header, so such a file already runs at alpha = rank elsewhere.
    path = _file(tmp_path / "x.safetensors", TURBO, layer, ".lora_{}.weight")
    assert _scale(path) == 1.0


def test_what_stands_closer_to_the_weights_comes_first(tmp_path):
    assert _scale(_file(tmp_path / "a.safetensors", TURBO, alpha = 4)) == 4 / RANK
    peft = {**TURBO, "lora_adapter_metadata": json.dumps({"r": RANK, "lora_alpha": 8})}
    assert _scale(_file(tmp_path / "b.safetensors", peft)) == 8 / RANK
    path = _file(tmp_path / "c.safetensors", TURBO)
    (tmp_path / "c.json").write_text(json.dumps({"lora_rank": RANK, "lora_alpha": 2}))
    assert _scale(path) == 2 / RANK


def test_the_first_turbo_file_states_no_alpha(tmp_path, monkeypatch):
    name = "minimax_h3_fl2v_turbo_4step_v0.1.safetensors"
    assert video_lora._H3_UNSTATED_ALPHA == {name: (128, 8.0)}
    path = _file(tmp_path / name, {"format": "pt"})
    # Another rank is another file under the same name.
    assert _scale(path) == 1.0
    monkeypatch.setitem(video_lora._H3_UNSTATED_ALPHA, name, (RANK, 1.0))
    assert _scale(path) == 1 / RANK
    assert _scale(_file(tmp_path / name, {"alpha": "2"})) == 2 / RANK
    assert _scale(_file(tmp_path / "other.safetensors", {"format": "pt"})) == 1.0


def test_other_models_read_no_header_alpha(tmp_path):
    assert _scale(_file(tmp_path / "x.safetensors", TURBO), family = "ltx-2") == 1.0


def test_a_new_strength_in_the_loaded_model_uses_it_too(tmp_path, monkeypatch):
    path = _file(tmp_path / "turbo.safetensors", TURBO)
    net = _net()
    video_lora.attach_side_branch_(net, [(path, 1.0)], family = H3)
    pipe = types.SimpleNamespace(transformer = net)
    video_lora.mark_baked(pipe, (("turbo", path, 1.0),), [("id", 1.0)])
    source = video_lora.side_branch_source(REQUEST, [("id", 1.0)], [path])
    setattr(pipe, video_lora.SIDE_BRANCH_SOURCE_ATTR, source)
    monkeypatch.setattr(
        video_lora,
        "resolve",
        lambda specs, **_k: tuple(("turbo", path, w, None) for _i, w in specs),
    )
    backend = vid.VideoBackend()
    backend._state = types.SimpleNamespace(
        pipe = pipe, h3_task = None, family = types.SimpleNamespace(name = H3)
    )
    fam = types.SimpleNamespace(name = H3, label = "MiniMax-H3", modular_workflow = True)
    asked = {"loras": [("id", 0.5)], "_lora_request": REQUEST}
    assert backend._change_lora_strength(fam, asked, None, threading.Event())
    fresh = _net()
    video_lora.attach_side_branch_(fresh, [(path, 0.5)], family = H3)
    got, want = (
        n.transformer_blocks[0].attn.to_out[0].lora_B[video_lora.SIDE_BRANCH_ADAPTER].weight
        for n in (net, fresh)
    )
    assert torch.equal(got, want)
    assert torch.allclose(want, _b(path) * 0.5 / RANK)


def _b(path):
    from safetensors.torch import load_file
    return load_file(path)[LAYER + ".lora_B.default.weight"]
