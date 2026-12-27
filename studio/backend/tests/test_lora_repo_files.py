# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types
from pathlib import Path

import pytest

from core.inference import diffusion_lora as dl
from core.inference import video as vid
from core.inference import video_lora
from core.inference.video_families import detect_video_family

H3 = detect_video_family("", override = "minimax-h3")
PIKA = "Pika-Labs/Pika-H3-Flex"
TURBO = "Pika-Labs/Pika-H3-Flex-Turbo-LoRA"
LX = "lightx2v/Minimax-h3-Turbo"
REPOS = {
    PIKA: [
        "audio_vae/diffusion_pytorch_model.safetensors",
        "comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors",
        "comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
        "fl2va/adapter.safetensors",
        "fl2va/manifest.json",
        "ref2va/adapter.safetensors",
        "text_encoder/model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00007.safetensors",
        "transformer_ref/diffusion_pytorch_model-00001-of-00007.safetensors",
        "vae/diffusion_pytorch_model-00001-of-00002.safetensors",
    ],
    TURBO: [
        "pika_h3_flex_turbo_2step_draft_ref2va.safetensors",
        "pika_h3_flex_turbo_4step_fl2va.safetensors",
        "pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors",
        "pika_h3_flex_turbo_4step_ref2va.safetensors",
        "pika_h3_flex_turbo_8step_hd_fl2va.safetensors",
    ],
    LX: [
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_fp8.safetensors",
        "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
        "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors",
    ],
    "a/both": ["h3-realism-people-t2v-i2v-r2v.safetensors"],
    "a/style": ["style.safetensors"],
    "a/x-H3_Ref2VA-LoRA": ["warp_3500.safetensors"],
    "a/MiniMax-H3-Image-Swap": ["h3_image_swap.safetensors"],
    "a/two": ["one.safetensors", "two.safetensors"],
    "a/pipeline": ["transformer/diffusion_pytorch_model.safetensors", "vae/x.safetensors"],
    "a/sub": ["1000/anime-motion-1000.safetensors", "README.md"],
    "a/subs": ["high/a.safetensors", "low/b.safetensors"],
}


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_files", lambda _self, repo, **_k: list(REPOS[repo])
    )


def _picked(repo, task):
    ((name,),) = dl.lora_plan_files(
        [(repo, 1.0)], family = "minimax-h3", hf_token = None, task = task
    ).values()
    return name


@pytest.mark.parametrize(
    "repo, task, file",
    [
        (PIKA, "fl2va", "fl2va/adapter.safetensors"),
        (PIKA, "ref2va", "ref2va/adapter.safetensors"),
        (LX, "fl2va", "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"),
        ("a/both", "fl2va", "h3-realism-people-t2v-i2v-r2v.safetensors"),
        ("a/both", "ref2va", "h3-realism-people-t2v-i2v-r2v.safetensors"),
        ("a/style", "fl2va", "style.safetensors"),
        ("a/x-H3_Ref2VA-LoRA", "ref2va", "warp_3500.safetensors"),
        ("a/sub", "fl2va", "1000/anime-motion-1000.safetensors"),
    ],
)
def test_the_one_file_that_fits_the_loaded_model(hub, repo, task, file):
    assert _picked(repo, task) == file


@pytest.mark.parametrize(
    "repo, task, listed, left_out",
    [
        (TURBO, "fl2va", ["4step_fl2va.safe", "8step_hd_fl2va"], ["ref2va", "lite"]),
        (LX, "ref2va", ["4step_v0.1", "8step_v1.0"], ["fl2v"]),
        ("a/two", "fl2va", ["one", "two"], []),
        ("a/x-H3_Ref2VA-LoRA", "fl2va", ["made for another one", "warp_3500"], []),
        ("a/MiniMax-H3-Image-Swap", "fl2va", ["made for another one"], []),
    ],
)
def test_otherwise_the_user_is_asked_with_the_list(hub, repo, task, listed, left_out):
    with pytest.raises(dl.LoraFileChoiceError) as asked:
        _picked(repo, task)
    text = str(asked.value)
    assert all(part in text for part in listed) and "after a colon" in text
    assert not any(part in text for part in left_out)


def test_a_named_file_is_taken_as_it_is(hub):
    name = "pika_h3_flex_turbo_2step_draft_ref2va.safetensors"
    assert _picked(f"{TURBO}:{name}", "fl2va") == name


def test_a_pipeline_repo_has_no_lora(hub):
    for task in ("fl2va", None):
        with pytest.raises(FileNotFoundError, match = "no .safetensors/.gguf LoRA file"):
            dl.lora_plan_files([("a/pipeline", 1.0)], family = "minimax-h3", hf_token = None, task = task)


def test_other_models_keep_their_choice_and_find_a_subfolder(hub):
    assert _picked("a/two", None) == "one.safetensors"
    assert _picked("a/sub", None) == "1000/anime-motion-1000.safetensors"
    with pytest.raises(dl.LoraFileChoiceError, match = "high/a.safetensors, low/b.safetensors"):
        _picked("a/subs", None)


def test_a_cached_file_does_not_answer_for_the_user(hub, monkeypatch):
    monkeypatch.setattr(dl, "resolve_specs", lambda *_a, **_k: pytest.fail("took the cached file"))
    monkeypatch.setattr("core.inference.hub_reachability.offline_mode", lambda: False)
    with pytest.raises(dl.LoraFileChoiceError):
        video_lora.planned_side_branch_quant(H3, None, [(TURBO, 1.0)], hf_token = None, task = "fl2va")


def test_offline_the_cached_file_in_its_subfolder_is_found(monkeypatch, tmp_path):
    import huggingface_hub

    for name in ("fl2va/adapter.safetensors", "fl2va/manifest.json"):
        (tmp_path / name).parent.mkdir(exist_ok = True)
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_a, **_k: str(tmp_path))
    assert dl._pick_task_weight_file(PIKA, None, True, "fl2va") == "fl2va/adapter.safetensors"
    with pytest.raises(dl.LoraFileChoiceError):
        dl._pick_task_weight_file(PIKA, None, True, "ref2va")


@pytest.mark.parametrize("name, wanted", [("adapter", True), ("style", False)])
def test_the_manifest_comes_with_the_adapter(monkeypatch, tmp_path, name, wanted):
    import huggingface_hub

    snapshot = tmp_path / "models--Pika-Labs--Pika-H3-Flex" / "snapshots" / "abc" / "fl2va"
    path = snapshot / f"{name}.safetensors"
    asked = []
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda _repo, file, **_k: asked.append(file)
    )
    monkeypatch.setattr(video_lora, "_unbakeable_feature", lambda _path: None)
    monkeypatch.setattr(
        dl,
        "resolve_specs",
        lambda *_a, **_k: [dl.ResolvedLora(PIKA, "pika", str(path), "safetensors", 1.0)],
    )
    video_lora.resolve([(PIKA, 1.0)], family = "minimax-h3", hf_token = None, task = "fl2va")
    assert ("fl2va/manifest.json" in asked) is wanted
    asked.clear()
    video_lora.resolve([(PIKA, 1.0)], family = "ltx-2", hf_token = None)
    assert "fl2va/manifest.json" not in asked


def test_the_task_of_a_load():
    assert vid._lora_task(H3, "pipeline", None, None) == "fl2va"
    assert vid._lora_task(H3, "pipeline", None, "ref2va") == "ref2va"
    assert vid._lora_task(types.SimpleNamespace(name = "ltx-2.5"), "pipeline", None, None) is None


def test_every_h3_lora_lookup_of_a_load_says_the_task():
    source = Path(vid.__file__).read_text(encoding = "utf-8")
    lookups = source.count("video_lora.resolve(") + source.count(
        "video_lora.planned_side_branch_quant("
    )
    assert lookups == source.count("task = _lora_task(") == 4
