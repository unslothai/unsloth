# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A LoRA file may be named like anything torch's modules have: half.safetensors, to.safetensors, train.safetensors."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")

from safetensors.torch import save_file

from core.inference import diffusion_lora as dl
from core.inference import diffusion_lora_files as lf
from core.inference import video_lora
from core.inference.diffusion import DiffusionBackend
from core.inference.peft_names import adapter_name, adapter_names

TAKEN = ("half", "double", "float", "train", "to", "eval", "cpu", "keys", "forward", "training")


def test_only_taken_names_change_and_every_name_is_distinct():
    assert adapter_names(["style", "style", "Half", "weight"]) == [
        "style",
        "style_2",
        "Half",
        "weight",
    ]
    assert adapter_names(["half", "half", "half_lora"]) == [
        "half_lora",
        "half_lora_2",
        "half_lora_3",
    ]
    held = [
        n for d in (torch.nn.ModuleDict(), torch.nn.ParameterDict()) for n in dir(d) if n[0] != "_"
    ]
    assert not [n for n in map(adapter_name, held) if n in held]


def _specs(monkeypatch, tmp_path, names):
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda specs, **_: [
            dl.ResolvedLora(
                f"local/{n}.safetensors",
                dl.sanitize_alias(f"local/{n}.safetensors"),
                str(tmp_path / f"{n}.safetensors"),
                "safetensors",
                1.0,
            )
            for n in names
        ],
    )


@pytest.mark.parametrize("name", TAKEN)
def test_an_image_lora_with_such_a_file_name_loads_and_takes_a_strength(
    tmp_path, monkeypatch, name
):
    from diffusers import FluxPipeline, FluxTransformer2DModel

    net = FluxTransformer2DModel(
        patch_size = 1,
        in_channels = 4,
        num_layers = 1,
        num_single_layers = 1,
        attention_head_dim = 8,
        num_attention_heads = 2,
        joint_attention_dim = 16,
        pooled_projection_dim = 8,
        axes_dims_rope = (2, 2, 4),
    )
    pipe = FluxPipeline(None, None, None, None, None, None, net)
    stem = "transformer.transformer_blocks.0.attn.to_q"
    save_file(
        {
            f"{stem}.lora_A.weight": torch.ones(2, 16),
            f"{stem}.lora_B.weight": torch.ones(16, 2),
        },
        str(tmp_path / f"{name}.safetensors"),
    )
    _specs(monkeypatch, tmp_path, [name])
    [(adapter, path, weight)] = DiffusionBackend._resolve_lora_set(
        [(name, 1.0)], family = "flux.1", hf_token = None
    )
    lf.load_adapter(pipe, path, adapter, "flux.1")
    lf.set_adapter_weights(pipe, [adapter], [0.5])
    layer = net.transformer_blocks[0].attn.to_q
    assert layer.scaling == {adapter: 0.5} and layer.active_adapters == [adapter]
    lf.unload_adapters(pipe)
    assert not pipe.get_list_adapters()


def test_a_video_lora_gets_such_a_name_changed_too(tmp_path, monkeypatch):
    names = ["half", "style"]
    for name in names:
        save_file(
            {
                "transformer.a.lora_A.weight": torch.ones(1, 1),
                "transformer.a.lora_B.weight": torch.ones(1, 1),
            },
            str(tmp_path / f"{name}.safetensors"),
        )
    _specs(monkeypatch, tmp_path, names)
    monkeypatch.setattr(video_lora, "_fetch_hub_adapter_config", lambda *a, **k: None)
    got = video_lora.resolve([(n, 1.0) for n in names], family = "wan2.1-1.3b", hf_token = None)
    assert [entry[0] for entry in got] == ["half_lora", "style"]
