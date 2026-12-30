# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Video page plans, downloads 30 to 124 GB, then loads: a LoRA the load refuses must end the plan."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from core.inference import diffusion_lora, video_lora
from core.inference import video as video_mod
from core.inference.video_families import detect_video_family

H3, LTX, WAN = "MiniMaxAI/MiniMax-H3", "Lightricks/LTX-2.3", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
HUNYUAN = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
LAYER = {
    H3: "transformer.transformer_blocks.0.attn.to_q",
    LTX: "diffusion_model.transformer_blocks.0.attn1.to_q",
    WAN: "diffusion_model.blocks.0.self_attn.q",
    HUNYUAN: "transformer.transformer_blocks.0.attn.to_q",
}


class _Planned(Exception):
    """The plan went on to the model's files."""


def _pair(
    layer,
    down = "lora_A",
    up = "lora_B",
):
    return [f"{layer}.{down}.weight", f"{layer}.{up}.weight"]


@pytest.fixture
def pick(monkeypatch, tmp_path):
    """Picks a file with these tensor names for a model; ``reads`` counts header reads of a Hub file."""
    out = SimpleNamespace(reads = 0, tasks = [])

    def planned(*_a, **_k):
        raise _Planned

    def use(repo, keys):
        path = tmp_path / "style.safetensors"
        save_file({k: torch.zeros(1) for k in keys}, str(path))
        fam = detect_video_family(repo)
        real = diffusion_lora.lora_file_keys

        def sources(
            loras,
            *,
            task = None,
            **_k,
        ):
            out.tasks.append(task)
            return [("some/repo", "sub/style.safetensors")] if loras else []

        def keys_of(source, *_a):
            out.reads += isinstance(source, tuple)
            return real(str(path))

        monkeypatch.setattr(diffusion_lora, "lora_sources", sources)
        monkeypatch.setattr(diffusion_lora, "lora_file_keys", keys_of)
        monkeypatch.setattr(video_mod, "_detect_load_family", lambda *a, **k: fam)
        monkeypatch.setattr(video_mod, "_assert_pick_is_not_speech", lambda *a, **k: None)
        monkeypatch.setattr("core.inference.video_minimax_h3.is_h3_native", planned)
        monkeypatch.setattr(video_mod, "_h3_refuse_host_short_load", lambda *a, **k: None)
        out.fam, out.path = fam, str(path)

    def plan(
        repo,
        loras = ({"id": "some/repo", "weight": 1},),
        **asked,
    ):
        video_mod.VideoBackend().download_plan(
            repo, model_kind = "pipeline", loras = list(loras), **asked
        )

    out.use, out.plan = use, plan
    return out


def _load_refuses(pick, monkeypatch):
    """What the load says once the file is on disk."""
    monkeypatch.setattr(
        diffusion_lora,
        "resolve_specs",
        lambda *_a, **_k: [
            diffusion_lora.ResolvedLora("some/repo", "style", pick.path, "safetensors", 1.0)
        ],
    )
    try:
        video_lora.resolve([("some/repo", 1.0)], family = pick.fam.name, hf_token = None)
    except diffusion_lora.LoraSelectionError:
        return True
    return False


@pytest.mark.parametrize("repo", list(LAYER))
@pytest.mark.parametrize(
    "extra, says",
    [
        ([".lora_magnitude_vector"], "a DoRA"),
        ([".dora_scale"], "a DoRA"),
        ([".lokr_w1", ".lokr_w2"], "a LoKr"),
        ([".hada_w1_a", ".hada_w1_b"], "a LoHa"),
        ([".lora_B.bias"], "a LoRA-bias"),
        ([".diff"], "whole weights|full-weight"),
        ([".alpha"], None),
        ([], None),
    ],
)
def test_the_plan_refuses_what_the_load_refuses(pick, monkeypatch, repo, extra, says):
    layer = LAYER[repo]
    whole = any("lokr" in e or "hada" in e for e in extra)
    pick.use(repo, ([] if whole else _pair(layer)) + [layer + e for e in extra])
    with pytest.raises(ValueError if says else _Planned, match = says):
        pick.plan(repo)
    assert _load_refuses(pick, monkeypatch) is bool(says)


def test_a_wan_speed_lora_with_bias_and_norm_changes_passes(pick, monkeypatch):
    keys = _pair(LAYER[WAN]) + [
        f"diffusion_model.blocks.0.{part}"
        for part in ("self_attn.q.diff_b", "norm3.diff", "self_attn.norm_q.diff", "modulation.diff")
    ]
    pick.use(WAN, keys)
    with pytest.raises(_Planned):
        pick.plan(WAN)
    assert not _load_refuses(pick, monkeypatch)


@pytest.mark.parametrize(
    "layer, fits",
    [
        ("diffusion_model.blocks.7.attn.qkv_proj", True),
        ("blocks.7.mlp.fc1", True),
        ("diffusion_model.blocks.7.adaln_proj.linear", True),
        ("token_refiner.blocks.1.attn.out_proj", True),
        ("lora_unet_blocks_7_attn_qkv_proj", True),
        ("lora_unet_token_refiner_blocks_1_mlp_fc2", True),
        ("lora_unet_final_layer_adaln_proj_linear", True),
        ("transformer.transformer_blocks.7.attn.to_out.0", True),
        ("transformer.transformer_blocks.7.ff.net.0.proj", True),
        ("transformer.transformer_blocks.7.adaln_proj.linear", True),
        ("transformer.token_refiner.refiner_blocks.1.ff.net.2", True),
        ("transformer.time_embedder.linear_1", True),
        ("transformer.norm_out.linear", True),
        ("diffusion_model.blocks.0.self_attn.q", False),  # Wan
        ("transformer.blocks.0.attn1.to_q", False),
        ("diffusion_model.transformer_blocks.0.attn1.to_q", False),  # LTX-2
        ("transformer.transformer_blocks.0.attn.add_q_proj", False),  # FLUX, Qwen-Image
        ("transformer.single_transformer_blocks.0.attn.to_q", False),
        ("diffusion_model.double_blocks.0.img_attn.proj", False),
        ("diffusion_model.layers.0.attention.qkv", False),  # Z-Image
        ("lora_unet_double_blocks_0_img_attn_proj", False),
    ],
)
def test_a_lora_of_another_model_ends_an_h3_plan(pick, layer, fits):
    pick.use(H3, _pair(layer))
    with pytest.raises(_Planned if fits else ValueError, match = None if fits else "different model"):
        pick.plan(H3)


def test_the_plan_reads_the_file_that_the_task_picks(pick):
    pick.use(H3, _pair(LAYER[H3]))
    with pytest.raises(_Planned):
        pick.plan(H3)
    assert pick.tasks == ["fl2va"] and pick.reads == 1


@pytest.mark.parametrize("repo", [H3, LTX, WAN])
def test_the_second_lora_is_checked_too(pick, monkeypatch, repo):
    layer = LAYER[repo]
    pick.use(repo, _pair(layer))
    files = {
        "good.safetensors": _pair(layer),
        "bad.safetensors": _pair(layer) + [layer + ".dora_scale"],
    }
    monkeypatch.setattr(diffusion_lora, "lora_sources", lambda *_a, **_k: [("r", n) for n in files])
    monkeypatch.setattr(diffusion_lora, "lora_file_keys", lambda source, *_a: files[source[1]])
    with pytest.raises(ValueError, match = "'bad.safetensors' is a DoRA"):
        pick.plan(repo)


@pytest.mark.parametrize("repo", [H3, LTX, WAN])
@pytest.mark.parametrize("quant", [None, "none"])
@pytest.mark.parametrize(
    "error, ends",
    [
        (diffusion_lora.LoraFileChoiceError("holds several LoRA files"), True),
        (FileNotFoundError("no LoRA file found"), True),
        (ConnectionError("no route"), False),
        (TimeoutError("slow"), False),
    ],
)
def test_a_lora_the_load_cannot_open_ends_the_plan(pick, monkeypatch, repo, quant, error, ends):
    def refused(*_a, **_k):
        raise error

    pick.use(repo, _pair(LAYER[repo]))
    monkeypatch.setattr(diffusion_lora, "lora_sources", refused)
    with pytest.raises(diffusion_lora.LoraSelectionError if ends else _Planned):
        pick.plan(repo, transformer_quant = quant)


def test_no_lora_no_header_read(pick):
    pick.use(H3, _pair(LAYER[H3]))
    for loras in ((), ({"id": "some/repo", "weight": 0},)):
        with pytest.raises(_Planned):
            pick.plan(H3, loras)
    assert pick.reads == 0 and pick.tasks == []


def test_an_unreadable_header_is_left_to_the_load(pick, monkeypatch):
    pick.use(WAN, _pair(LAYER[WAN]))

    def offline(*_a, **_k):
        raise OSError("no network")

    monkeypatch.setattr(diffusion_lora, "lora_file_keys", offline)
    with pytest.raises(_Planned):
        pick.plan(WAN)
