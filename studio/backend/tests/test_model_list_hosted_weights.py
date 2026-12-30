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
QWEN_INDEX = '{"_class_name": "QwenImagePipeline", "transformer": ["diffusers", "QwenImageTransformer2DModel"], "vae": ["diffusers", "AutoencoderKL"]}'
WAN_INDEX = '{"_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"], "vae": ["diffusers", "AutoencoderKLWan"]}'


@pytest.fixture
def hub(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(dp, "_twin_cache_roots", lambda _dir: (str(tmp_path),))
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
            if isinstance(content, str):
                path.write_text(content)
            else:
                with open(path, "wb") as f:
                    f.truncate(content)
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
    hub.add(QWEN, {"model_index.json": QWEN_INDEX, "transformer/config.json": "{}"})
    assert QWEN not in hub.rows()
    hub.add(
        QWEN_FP8, {"Qwen-Image-2.1-INT8.safetensors": 9000, "text_encoder-INT8.safetensors": 5000}
    )
    row = hub.rows()[QWEN]
    assert not row["partial"] and not row["companion"] and row["load_id"] == QWEN


def test_a_model_without_its_text_encoder_is_not_listed(hub):
    hub.add(QWEN, {"model_index.json": QWEN_INDEX, "transformer/config.json": "{}"})
    hub.add(QWEN_FP8, {"Qwen-Image-2.1-INT8.safetensors": 9000})
    assert QWEN not in hub.rows()


def test_a_video_model_with_a_hosted_denoiser_is_no_partial_download(hub):
    hub.add(
        WAN,
        {
            "model_index.json": WAN_INDEX,
            "transformer/config.json": "{}",
            "vae/diffusion_pytorch_model.safetensors": 700,
        },
    )
    row = hub.rows()[WAN]
    assert row["partial"] or row["companion"]
    hub.add(WAN_FP8, {"Wan2.2-TI2V-5B-INT8.pt": 9000})
    row = hub.rows()[WAN]
    assert not row["partial"] and not row["companion"] and row["load_id"] == WAN


def test_deleting_a_model_listed_from_its_fp8_repo_names_what_goes_and_who_needs_it(
    hub, monkeypatch
):
    from hub.services.models import companion_cleanup
    from hub.utils import hf_cache_state

    index = '{"_class_name": "MossImagePipeline", "transformer": ["diffusers", "MossImageTransformer2DModel"]}'
    settings = {
        "model_index.json": index,
        "transformer/config.json": "{}",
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
