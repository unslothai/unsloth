# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Hub page and the API may pick an FP8 / INT8 repo of unsloth by its name."""

from __future__ import annotations

import pytest

from core.inference import diffusion_families as df
from core.inference import video_families as vf
from models.inference import DiffusionLoadRequest, VideoLoadRequest

IMAGES = {
    "unsloth/Qwen-Image-2.1-FP8": "Qwen/Qwen-Image-2.1",
    "unsloth/Qwen-Image-2.1-Turbo-FP8": "Qwen/Qwen-Image-2.1-Turbo",
    "unsloth/Qwen-Image-2512-FP8": "Qwen/Qwen-Image-2512",
    "unsloth/Qwen-Image-FP8": "Qwen/Qwen-Image",
    "unsloth/Z-Image-Turbo-FP8": "Tongyi-MAI/Z-Image-Turbo",
    "unsloth/FLUX.2-klein-4B-FP8": "black-forest-labs/FLUX.2-klein-4B",
    "unsloth/FLUX.2-dev-FP8": "black-forest-labs/FLUX.2-dev",
    "unsloth/FLUX.1-schnell-FP8": "black-forest-labs/FLUX.1-schnell",
    "unsloth/FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev",
    "unsloth/FLUX.1-Krea-dev-FP8": "black-forest-labs/FLUX.1-Krea-dev",
    "unsloth/Krea-2-Turbo-FP8": "krea/Krea-2-Turbo",
    "unsloth/MiniMax-H3-Image-FP8": "MiniMaxAI/MiniMax-H3-Image",
    "unsloth/MOSS-Image-SFT-FP8": "OpenMOSS-Team/MOSS-Image-SFT",
    "unsloth/MOSS-Image-Base-FP8": "OpenMOSS-Team/MOSS-Image-Base",
    "unsloth/Lumina-Image-2.0-FP8": "Alpha-VLLM/Lumina-Image-2.0",
    "unsloth/HunyuanImage-2.1-FP8": "hunyuanvideo-community/HunyuanImage-2.1-Diffusers",
    "unsloth/HiDream-I1-Full-FP8": "HiDream-ai/HiDream-I1-Full",
}


@pytest.mark.parametrize("repo, model", sorted(IMAGES.items()))
def test_an_fp8_image_repo_loads_the_model_it_belongs_to(repo, model):
    for name in (repo, repo.lower()):
        request = DiffusionLoadRequest(model_path = name)
        assert (request.model_path, request.gguf_filename) == (model, None)
    fam = df.detect_family(DiffusionLoadRequest(model_path = repo, model_kind = "pipeline").model_path)
    assert repo.lower() in {
        hosted.lower()
        for hosted in (
            *(row[1] for row in fam.prequant_repos),
            *(row[2] for row in fam.prequant_variant_repos),
        )
    }


def test_every_fp8_repo_that_is_no_full_model_has_one():
    named = {r for r in df.prequant_only_repo_ids() if r.endswith("-fp8")}
    assert named - {r.lower() for r in IMAGES} <= {"unsloth/flux.2-klein-9b-fp8"}
    assert not [r for r in named if df.fp8_repo_model(r) is None]


def test_a_file_of_an_fp8_repo_and_every_other_pick_stay_as_picked(tmp_path, monkeypatch):
    file = DiffusionLoadRequest(
        model_path = "unsloth/Qwen-Image-2.1-FP8",
        gguf_filename = "Qwen-Image-2.1-FP8.safetensors",
        model_kind = "single_file",
    )
    assert file.model_path == "unsloth/Qwen-Image-2.1-FP8"
    for repo in (
        "unsloth/Z-Image-GGUF",
        "unsloth/flux-3-image-klein-FP8",
        "ideogram-ai/ideogram-4-fp8",
        "someone/My-Model-FP8",
    ):
        assert DiffusionLoadRequest(model_path = repo).model_path == repo
    # A folder of one's own with the same name is the user's.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "unsloth/Qwen-Image-2.1-FP8").mkdir(parents = True)
    (tmp_path / "unsloth/MiniMax-H3-FP8").mkdir(parents = True)
    for request in (DiffusionLoadRequest, VideoLoadRequest):
        for repo in ("unsloth/Qwen-Image-2.1-FP8", "unsloth/MiniMax-H3-FP8"):
            assert request(model_path = repo).model_path == repo


def test_an_fp8_video_repo_loads_the_model_it_belongs_to():
    h3 = VideoLoadRequest(model_path = "unsloth/MiniMax-H3-FP8")
    assert (h3.model_path, h3.gguf_filename) == ("MiniMaxAI/MiniMax-H3", None)
    ltx = VideoLoadRequest(model_path = "unsloth/LTX-2.3-FP8")
    assert (ltx.model_path, ltx.gguf_filename, ltx.model_kind) == (
        "unsloth/LTX-2.3-FP8",
        "ltx-2.3-22b-distilled.safetensors",
        "single_file",
    )
    off = VideoLoadRequest(model_path = "unsloth/LTX-2.3-FP8", transformer_quant = "none")
    assert (off.model_path, off.display_repo_id) == ("Lightricks/LTX-2.3", "unsloth/LTX-2.3-FP8")
    # Full models by themselves: nothing to swap.
    for repo in ("unsloth/LTX-2.5-FP8", "unsloth/LTX-2-FP8", "unsloth/Wan2.2-TI2V-5B-FP8"):
        assert VideoLoadRequest(model_path = repo).model_path == repo


@pytest.mark.parametrize("size", ["480p", "720p"])
def test_a_hunyuan_video_repo_nobody_reads_is_refused_in_words(size):
    reason = vf.unsupported_video_checkpoint_reason(f"unsloth/HunyuanVideo-1.5-{size}-FP8")
    assert reason and "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers" in reason
    assert not vf.unsupported_video_checkpoint_reason(
        f"hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-{size}_t2v"
    )


def test_the_load_is_known_by_the_name_that_was_picked():
    pytest.importorskip("fastmcp")
    from studio_mcp.loading import _resident_matches

    request = DiffusionLoadRequest(model_path = "unsloth/Qwen-Image-2.1-FP8")
    status = {
        "loaded": True,
        "repo_id": request.model_path,
        "display_repo_id": request.display_repo_id,
    }
    for name in ("unsloth/Qwen-Image-2.1-FP8", "Qwen/Qwen-Image-2.1"):
        assert _resident_matches(status, name)
    assert DiffusionLoadRequest(model_path = "Qwen/Qwen-Image-2.1").display_repo_id is None


@pytest.mark.parametrize(
    "owner, name, model",
    [
        ("diffusion", "unsloth/Qwen-Image-2.1-FP8", "Qwen/Qwen-Image-2.1"),
        ("video", "unsloth/MiniMax-H3-FP8", "MiniMaxAI/MiniMax-H3"),
    ],
)
def test_a_request_that_names_an_fp8_repo_loads_its_model(monkeypatch, owner, name, model):
    from core.inference import media_auto_switch as mas

    asked = []

    def local(repo, *, task):
        asked.append(repo)
        return mas.MediaModelPick(repo, repo, None, "pipeline")

    monkeypatch.setattr(mas, "resolve_local_media_model", local)
    monkeypatch.setattr(mas, "_prequant_base_as_repo", lambda pick: pick)
    owner = mas.DIFFUSION if owner == "diffusion" else mas.VIDEO
    assert mas._resolve_pick(owner, name, "text-to-image").model_id == model
    assert asked == [model]


def test_the_ltx23_repo_asks_for_its_fp8_file_and_the_full_model_does_not():
    from core.inference import video as video_mod

    fam = vf.detect_video_family("Lightricks/LTX-2.3")
    file = "ltx-2.3-22b-distilled.safetensors"

    def pick(quant, repo):
        return video_mod._ltx23_prequant_pick(fam, "single_file", file, quant, repo)

    assert pick(None, "unsloth/LTX-2.3-FP8") and pick("auto", "unsloth/LTX-2.3-FP8")
    assert pick("fp8", "Lightricks/LTX-2.3")
    assert not pick(None, "Lightricks/LTX-2.3")


@pytest.mark.parametrize("name", ["Tongyi-MAI/Z-Image-Turbo", "unsloth/Z-Image-Turbo-FP8"])
def test_a_loaded_model_answers_to_both_names_without_a_download_index(monkeypatch, name):
    from core.inference import media_auto_switch as mas

    monkeypatch.setattr(mas, "resolve_local_media_model", lambda *_a, **_k: None)
    request = DiffusionLoadRequest(model_path = "unsloth/Z-Image-Turbo-FP8")
    resident = {
        "loaded": True,
        "repo_id": request.model_path,
        "display_repo_id": request.display_repo_id,
        "model_kind": "pipeline",
    }
    assert mas.resident_answers_media_request(resident, name, owner = mas.DIFFUSION)
    assert not mas.resident_answers_media_request(
        resident, "unsloth/Qwen-Image-2.1-FP8", owner = mas.DIFFUSION
    )


@pytest.mark.parametrize("quant", [None, "none"])
@pytest.mark.parametrize("name", ["Lightricks/LTX-2.3", "unsloth/LTX-2.3-FP8"])
def test_ltx23_is_found_on_disk_and_in_memory_by_both_names(monkeypatch, name, quant):
    from core.inference import gpu_residency
    from core.inference import media_auto_switch as mas

    monkeypatch.setattr(mas, "resolve_local_media_model", lambda *_a, **_k: None)
    monkeypatch.setattr(
        gpu_residency, "_cached_pick", lambda repo, _file: repo == "unsloth/LTX-2.3-FP8"
    )
    pick = mas._resolve_pick(mas.VIDEO, name, mas.VIDEO_TASK)
    assert (pick.model_id, pick.model_kind) == (name, "single_file")
    request = VideoLoadRequest(model_path = "unsloth/LTX-2.3-FP8", transformer_quant = quant)
    resident = {
        "loaded": True,
        "repo_id": request.model_path,
        "model_kind": request.model_kind,
        "gguf_filename": request.gguf_filename,
    }
    assert mas.resident_answers_media_request(resident, name, owner = mas.VIDEO)
    other = {**resident, "gguf_filename": "ltx-2.3-22b-dev.safetensors"}
    monkeypatch.setattr(mas, "_resident_answers_exactly", lambda *_a: False)
    assert not mas.resident_answers_media_request(other, name, owner = mas.VIDEO)
