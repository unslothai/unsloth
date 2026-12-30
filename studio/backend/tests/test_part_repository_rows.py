# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hub.services.models import companion_cleanup, deletion, local_inventory
from studio.backend.tests.test_model_list_hosted_weights import (  # noqa: F401
    QWEN,
    QWEN_FP8,
    QWEN_HOSTED,
    QWEN_SETTINGS,
    WAN14_FP8,
    WAN_FP8,
    WAN_SETTINGS,
    WAN_TEXT_ENCODER,
    hub,
)

ENCODER = {k: v for k, v in QWEN_HOSTED.items() if "text_encoder" in k}
WEIGHTS = {k: v for k, v in QWEN_HOSTED.items() if k.endswith("INT8.safetensors")}


@pytest.fixture
def pc(hub, monkeypatch, tmp_path):  # noqa: F811
    def scans():
        return [SimpleNamespace(repos = hub.repos)]

    monkeypatch.setattr(local_inventory.hf_cache_scan, "all_hf_cache_scans", scans)
    monkeypatch.setattr(companion_cleanup, "_account_scans", scans)
    monkeypatch.setattr(companion_cleanup.cache_inventory, "all_hf_cache_scans", scans)

    def rows():
        found = local_inventory._scan_hf_cache(tmp_path)
        for row in found:
            row.task = "text-to-image"
        return {row.model_id: row for row in local_inventory._parts_with_their_model(found)}

    def frees(repo, variant = None):
        return asyncio.run(companion_cleanup.delete_impact_response(repo, variant))

    return SimpleNamespace(add = hub.add, rows = rows, frees = frees)


def test_beside_its_model_the_fp8_repository_is_no_row(pc):
    pc.add(QWEN, QWEN_SETTINGS)
    pc.add(QWEN_FP8, QWEN_HOSTED)
    rows = pc.rows()
    assert set(rows) == {QWEN} and not rows[QWEN].partial


def test_deleting_the_model_frees_its_fp8_files_too(pc):
    pc.add(QWEN, QWEN_SETTINGS)
    pc.add(QWEN_FP8, QWEN_HOSTED)
    settings = sum(len(text.encode()) for text in QWEN_SETTINGS.values())
    impact = pc.frees(QWEN)
    assert [part["repo_id"] for part in impact["own_parts"]] == [QWEN_FP8]
    assert impact["reclaimed_bytes"] == settings + sum(QWEN_HOSTED.values())
    assert impact["freeable_companions"] == [] and impact["blocked_by"] == []


@pytest.mark.parametrize(
    "files, missing",
    [
        (QWEN_HOSTED, ["settings"]),
        (WEIGHTS, ["text_encoder", "vae", "settings"]),
    ],
)
def test_alone_the_row_says_what_is_missing(pc, files, missing):
    pc.add(QWEN_FP8, files)
    row = pc.rows()[QWEN_FP8]
    assert row.partial and (row.part_of, row.missing_parts) == (QWEN, missing)


def test_only_the_tensor_lists_read_for_a_download_size_are_no_row(pc):
    lists = {"transformer/diffusion_pytorch_model.safetensors.index.json": '{"weight_map": {}}'}
    pc.add(QWEN_FP8, lists)
    assert pc.rows() == {}
    pc.add(WAN_FP8, lists | {"Wan2.1-T2V-1.3B-FP8.safetensors": 900})
    assert set(pc.rows()) == {WAN_FP8}


def test_a_text_encoder_alone_stays_a_shared_asset(pc):
    pc.add(QWEN_FP8, ENCODER)
    row = pc.rows()[QWEN_FP8]
    assert row.companion_prefetch and row.part_of is None


def test_a_broken_off_download_keeps_its_row(pc, monkeypatch):
    pc.add(QWEN, QWEN_SETTINGS)
    pc.add(QWEN_FP8, QWEN_HOSTED)
    monkeypatch.setattr(
        local_inventory.hf_cache_scan,
        "repo_partial_verdicts",
        lambda repo, *_a, **_k: (repo == QWEN_FP8, False),
    )
    assert QWEN_FP8 in pc.rows() and pc.rows()[QWEN_FP8].missing_parts == []


def test_the_weights_of_another_model_of_the_family_keep_their_row(pc):
    index = '{"_class_name": "Flux2KleinPipeline"}'
    shards = {"model_index.json": index, "transformer/diffusion_pytorch_model.safetensors": 900}
    pc.add("unsloth/FLUX.2-klein-9B", {**shards, "transformer/config.json": "{}"})
    pc.add("unsloth/FLUX.2-klein-4B-FP8", {"FLUX.2-klein-4B-INT8.safetensors": 500})
    rows = pc.rows()
    assert rows["unsloth/FLUX.2-klein-4B-FP8"].part_of == "unsloth/FLUX.2-klein-4B"
    assert pc.frees("unsloth/FLUX.2-klein-9B")["own_parts"] == []


@pytest.mark.parametrize("name", ["LTX-2.3-INT8", "ltx-2.3-22b-dev", "ltx-2.3-22b-distilled"])
def test_weights_that_delete_leaves_keep_their_row(pc, name):
    model, parts = "Lightricks/LTX-2.3", "unsloth/LTX-2.3-FP8"
    pc.add(model, {"ltx-2.3-22b-distilled.safetensors": 900})
    pc.add(parts, {f"{name}.safetensors": 500})
    rows = pc.rows()
    assert pc.frees(model)["own_parts"] == []
    assert set(rows) == {model, parts} and rows[parts].missing_parts == []


def test_one_repository_for_two_models_goes_only_with_the_one_it_has_weights_of(pc):
    family = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers"
    parts = "unsloth/HunyuanVideo-1.5-NVFP4"
    index = '{"_class_name": "HunyuanVideo15Pipeline"}'
    weights = {
        "transformer/config.json": "{}",
        "transformer/diffusion_pytorch_model.safetensors": 9,
    }
    pc.add(f"{family}-480p_t2v", {"model_index.json": index, **weights})
    pc.add(parts, {"HunyuanVideo-1.5-Diffusers-720p_t2v-NVFP4.safetensors": 500})
    assert parts in pc.rows()
    assert pc.frees(f"{family}-480p_t2v")["own_parts"] == []


def test_a_folder_with_only_notes_of_the_model_hides_nothing(pc):
    parts = "unsloth/LTX-2.3-FP8"
    pc.add("Lightricks/LTX-2.3", {"README.md": "notes", "config.json": "{}"})
    pc.add(parts, {"LTX-2.3-FP8.safetensors": 500})
    assert parts in pc.rows()


def test_a_borrowed_text_encoder_belongs_to_the_model_that_reads_it(pc):
    index = WAN_SETTINGS["model_index.json"].replace(
        "[null, null]", '["diffusers", "WanTransformer3DModel"]'
    )
    experts = dict.fromkeys(["Wan2.2-T2V-A14B-INT8.pt", "Wan2.2-T2V-A14B-INT8-2.pt"], 9000)
    settings = {**WAN_SETTINGS, "model_index.json": index, "transformer_2/config.json": "{}"}
    pc.add(WAN14_FP8, {**settings, **experts})
    pc.add(WAN_FP8, WAN_TEXT_ENCODER)
    assert set(pc.rows()) == {WAN14_FP8}
    assert [part["repo_id"] for part in pc.frees(WAN14_FP8)["own_parts"]] == [WAN_FP8]


def test_files_that_another_model_still_reads_stay(pc):
    edit = {**QWEN_SETTINGS, "transformer/diffusion_pytorch_model.safetensors": 900}
    pc.add("unsloth/Qwen-Image", edit)
    pc.add("unsloth/Qwen-Image-2512", edit)
    pc.add("unsloth/Qwen-Image-FP8", {"Qwen-Image-text_encoder-FP8.safetensors": 5000})
    assert "unsloth/Qwen-Image-FP8" not in pc.rows()
    impact = pc.frees("unsloth/Qwen-Image")
    assert impact["own_parts"] == []
    assert impact["retained_companions"][0]["needed_by"] == ["unsloth/Qwen-Image-2512"]


def test_ltx25_whose_files_all_lie_in_its_fp8_repository_is_a_whole_model(pc):
    repo, whole = "unsloth/LTX-2.5-FP8", {"diffusion_pytorch_model.safetensors": 90}
    index = (
        '{"_class_name": "LTX2Pipeline", "text_encoder": ["transformers", "Gemma4"], "transformer": '
        '["diffusers", "LTX2VideoTransformer3DModel"], "vae": ["diffusers", "AutoencoderKLLTX2Video"]}'
    )
    files = {
        "model_index.json": index,
        "transformer/config.json": "{}",
        "text_encoder/config.json": "{}",
        "LTX-2.5-INT8-ConvRot.safetensors": 9000,
        "vae/config.json": "{}",
        **{f"vae/{name}": size for name, size in whole.items()},
    }
    pc.add(repo, files)
    assert pc.rows()[repo].partial
    snapshot = next(iter(local_inventory.hf_cache_scan.all_hf_cache_scans()[0].repos)).revisions[0]
    encoder = snapshot.snapshot_path / "LTX-2.5-text_encoder-INT8-ConvRot.safetensors"
    encoder.write_bytes(b"x")
    row = pc.rows()[repo]
    assert not row.partial and row.model_format == "safetensors"


def _deleted(
    monkeypatch,
    parts,
    refuse = (),
):
    asked = []

    async def impact(*_args):
        return {"own_parts": parts}

    async def delete(
        repo,
        variant,
        token,
        path,
        only_if_orphan = False,
        delete_with = (),
    ):
        asked.append((repo, variant, path, only_if_orphan))
        if repo in refuse:
            raise HTTPException(status_code = 409, detail = "in use")
        return {"status": "deleted", "repo_id": repo, "variant": variant}

    monkeypatch.setattr(deletion.account_access, "require_installation_owner", lambda: None)
    monkeypatch.setattr(companion_cleanup, "delete_impact_response", impact)
    monkeypatch.setattr(deletion, "delete_cached_model_response", delete)
    return asked, asyncio.run(deletion.delete_model_and_its_parts_response(QWEN))


def test_delete_takes_the_parts_only_while_nothing_else_needs_them(monkeypatch):
    part = {"repo_id": QWEN_FP8, "size_bytes": 5, "cache_path": "/hub/part"}
    asked, answer = _deleted(monkeypatch, [part])
    assert asked == [(QWEN, None, None, False), (QWEN_FP8, None, "/hub/part", True)]
    assert answer["also_deleted"] == [QWEN_FP8]


def test_a_part_that_cannot_go_does_not_fail_the_delete(monkeypatch):
    part = {"repo_id": QWEN_FP8, "size_bytes": 5, "cache_path": "/hub/part"}
    asked, answer = _deleted(monkeypatch, [part], refuse = (QWEN_FP8,))
    assert len(asked) == 2 and answer == {"status": "deleted", "repo_id": QWEN, "variant": None}
