# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model whose large files lie in its FP8 / INT8 repo is a model on this computer, not a partial download."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

from core.inference import diffusion_prequant as dp
from hub.services.models import cache_inventory

QWEN = "unsloth/Qwen-Image-2.1"
QWEN_FP8 = "unsloth/Qwen-Image-2.1-FP8"
WAN = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_FP8 = "unsloth/Wan2.2-TI2V-5B-FP8"
WAN14 = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
WAN14_FP8 = "unsloth/Wan2.2-T2V-A14B-FP8"
QWEN_INDEX = '{"_class_name": "QwenImage21Pipeline", "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"], "transformer": ["diffusers", "QwenImage21Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLQwenImage21"]}'
WAN_INDEX = '{"_class_name": "WanPipeline", "text_encoder": ["transformers", "UMT5EncoderModel"], "transformer": ["diffusers", "WanTransformer3DModel"], "transformer_2": [null, null], "vae": ["diffusers", "AutoencoderKLWan"]}'
QWEN_SETTINGS = {
    "model_index.json": QWEN_INDEX,
    "transformer/config.json": "{}",
    "vae/config.json": "{}",
}
QWEN_HOSTED = {
    "Qwen-Image-2.1-INT8.safetensors": 9000,
    "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors": 5000,
    "vae/qwen_image_2.1_vae_bf16.safetensors": 700,
}
WAN_SETTINGS = {
    "model_index.json": WAN_INDEX,
    "transformer/config.json": "{}",
    "vae/config.json": "{}",
    "vae/diffusion_pytorch_model.safetensors": 700,
}
WAN_TEXT_ENCODER = {"Wan2.2-TI2V-5B-text_encoder-FP8.safetensors": 5000}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(dp, "_twin_cache_roots", lambda _dir: (str(tmp_path),))
    # Without torchao no INT8 / FP8 file counts, and some CI runners have none.
    monkeypatch.setattr(dp, "restricted_prequant_load_supported", lambda *_a, **_k: True)
    monkeypatch.setattr(
        cache_inventory.hf_cache_scan, "is_snapshot_partial", lambda *_a, **_k: False
    )
    monkeypatch.setattr(cache_inventory, "_cached_row_task", lambda *_a, **_k: "text-to-image")
    repos = []

    def add(repo: str, files: dict[str, object]) -> None:
        folder = tmp_path / f"models--{repo.replace('/', '--')}"
        snap = folder / "snapshots" / "rev1"
        listed = []
        for name, content in files.items():
            path = snap / name
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(content.encode() if isinstance(content, str) else bytes(content))
            listed.append(
                SimpleNamespace(
                    file_name = path.name,
                    file_path = path,
                    blob_path = str(path),
                    size_on_disk = path.stat().st_size,
                )
            )
        (folder / "refs").mkdir()
        (folder / "refs" / "main").write_text("rev1")
        repos.append(
            SimpleNamespace(
                repo_id = repo,
                repo_type = "model",
                repo_path = folder,
                revisions = [SimpleNamespace(files = listed, snapshot_path = snap, commit_hash = "rev1")],
            )
        )

    def rows() -> dict[str, dict]:
        monkeypatch.setattr(
            cache_inventory, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = repos)]
        )
        found = cache_inventory._scan_cached_models(active_hub_cache = Path(tmp_path))
        return {row["repo_id"]: row for row in found}

    return SimpleNamespace(add = add, rows = rows, repos = repos)


def test_a_model_of_settings_alone_is_listed_once_its_hosted_files_are_here(hub):
    hub.add(QWEN, QWEN_SETTINGS)
    assert QWEN not in hub.rows()
    hub.add(QWEN_FP8, QWEN_HOSTED)
    row = hub.rows()[QWEN]
    assert not row["partial"] and not row["companion"] and row["load_id"] == QWEN


@pytest.mark.parametrize("missing", QWEN_HOSTED)
def test_a_model_without_one_of_its_hosted_files_is_not_listed(hub, missing):
    hub.add(QWEN, QWEN_SETTINGS)
    hub.add(QWEN_FP8, {k: v for k, v in QWEN_HOSTED.items() if k != missing})
    assert QWEN not in hub.rows()


@pytest.mark.parametrize("gone", QWEN_HOSTED)
def test_a_file_that_went_away_unlists_the_model(hub, gone):
    hub.add(QWEN, QWEN_SETTINGS)
    hub.add(QWEN_FP8, QWEN_HOSTED)
    (hub.repos[-1].revisions[0].snapshot_path / gone).unlink()
    assert QWEN not in hub.rows()


def test_a_vae_in_the_local_mirror_counts_as_on_disk(hub, tmp_path, monkeypatch):
    vae = "vae/qwen_image_2.1_vae_bf16.safetensors"
    hub.add(QWEN, QWEN_SETTINGS)
    hub.add(QWEN_FP8, {k: v for k, v in QWEN_HOSTED.items() if k != vae})
    assert QWEN not in hub.rows()
    for name in QWEN_HOSTED:
        path = tmp_path / "mirror" / QWEN_FP8 / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(b"x")
    monkeypatch.setenv(dp.PREQUANT_MIRROR_ENV, str(tmp_path / "mirror"))
    assert not hub.rows()[QWEN]["partial"]


def test_an_encoder_left_in_an_older_revision_does_not_complete_the_model(hub, tmp_path):
    hub.add(QWEN, QWEN_SETTINGS)
    hub.add(QWEN_FP8, QWEN_HOSTED)
    folder = tmp_path / f"models--{QWEN_FP8.replace('/', '--')}"
    newer = folder / "snapshots" / "rev2"
    newer.mkdir()
    (newer / "Qwen-Image-2.1-INT8.safetensors").write_bytes(b"x")
    (folder / "refs" / "main").write_text("rev2")
    assert QWEN not in hub.rows()


def test_a_video_model_with_hosted_files_is_no_partial_download(hub):
    hub.add(WAN, WAN_SETTINGS)
    assert hub.rows()[WAN]["partial"]
    hub.add(WAN_FP8, {"Wan2.2-TI2V-5B-INT8.pt": 9000, **WAN_TEXT_ENCODER})
    row = hub.rows()[WAN]
    assert not row["partial"] and not row["companion"] and row["load_id"] == WAN


def test_a_video_model_without_its_text_encoder_stays_partial(hub):
    hub.add(WAN, WAN_SETTINGS)
    hub.add(WAN_FP8, {"Wan2.2-TI2V-5B-INT8.pt": 9000})
    assert hub.rows()[WAN]["partial"]


@pytest.mark.parametrize("experts", [1, 2])
def test_a_two_expert_model_needs_both(hub, experts):
    index = WAN_INDEX.replace("[null, null]", '["diffusers", "WanTransformer3DModel"]')
    hub.add(WAN14, {**WAN_SETTINGS, "model_index.json": index, "transformer_2/config.json": "{}"})
    hub.add(WAN_FP8, WAN_TEXT_ENCODER)
    names = ["Wan2.2-T2V-A14B-INT8.pt", "Wan2.2-T2V-A14B-INT8-2.pt"][:experts]
    hub.add(WAN14_FP8, dict.fromkeys(names, 9000))
    assert hub.rows()[WAN14]["partial"] is (experts == 1)


def test_moss_base_needs_the_encoder_in_the_other_moss_repo(hub):
    index = '{"_class_name": "MOSSImagePipeline", "text_encoder": ["transformers", "Qwen3_5Model"], "transformer": ["pipeline_moss_image", "MOSSImageTransformer"]}'
    mirror, base = "unsloth/MOSS-Image-Base-FP8", "OpenMOSS-Team/MOSS-Image-Base"
    hub.add(
        mirror,
        {
            "model_index.json": index,
            "transformer/config.json": "{}",
            "MOSS-Image-Base-INT8.safetensors": 6000,
        },
    )
    assert base not in hub.rows()
    hub.add(
        "unsloth/MOSS-Image-SFT-FP8", {"MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors": 9000}
    )
    assert not hub.rows()[base]["partial"]


def test_a_scan_without_hosted_video_files_judges_no_checkpoint(hub, monkeypatch):
    from core.inference import video_denoiser_prequant

    monkeypatch.setattr(
        video_denoiser_prequant, "denoiser_prequant_sources", lambda *_a: pytest.fail("probed")
    )
    hub.add(WAN, WAN_SETTINGS)
    assert hub.rows()[WAN]["partial"]


def test_deleting_a_model_listed_from_its_fp8_repo_names_what_goes_and_who_needs_it(
    hub, monkeypatch
):
    from hub.services.models import companion_cleanup
    from hub.utils import hf_cache_state

    index = '{"_class_name": "MOSSImagePipeline", "text_encoder": ["transformers", "Qwen3_5Model"], "transformer": ["pipeline_moss_image", "MOSSImageTransformer"], "vae": ["diffusers", "AutoencoderKLFlux2"]}'
    settings = {
        "model_index.json": index,
        "transformer/config.json": "{}",
        "vae/config.json": "{}",
        "vae/diffusion_pytorch_model.safetensors": 200,
    }
    sft, base = "unsloth/MOSS-Image-SFT-FP8", "unsloth/MOSS-Image-Base-FP8"
    hub.add(
        sft,
        {
            **settings,
            "MOSS-Image-SFT-INT8.safetensors": 5000,
            "MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors": 9000,
        },
    )
    hub.add(base, {**settings, "MOSS-Image-Base-INT8.safetensors": 6000})
    row = hub.rows()["OpenMOSS-Team/MOSS-Image-SFT"]
    assert not row["partial"] and not row["companion"]

    scans = [SimpleNamespace(repos = hub.repos)]
    monkeypatch.setattr(companion_cleanup, "_account_scans", lambda: scans)
    monkeypatch.setattr(
        hf_cache_state, "scoped_delete_root", lambda _type, _repo, path: Path(path).parent.resolve()
    )
    impact = companion_cleanup._delete_impact_blocking(row["repo_id"], None, row["cache_path"])
    assert impact["reclaimed_bytes"] > 14_000
    # The base model reads this text encoder.
    assert impact["blocked_by"] == [base]
