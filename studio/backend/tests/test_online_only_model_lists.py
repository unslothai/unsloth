# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A list must not open files a cloud drive keeps only online: opening one downloads all of it."""

from __future__ import annotations

import io
import json
import os
import struct

import pytest

from core.inference import (
    audio_cpp_files,
    audio_cpp_models,
    diffusion_compat,
    diffusion_content,
    diffusion_lora,
    media_model_index,
    video_lora,
)
from hub.services.models import catalog_classification, local_inventory
from utils.models import gguf_metadata
from utils.scan_memo import scan_memo

from ._sparse_file import extend_sparse

DIT_KEYS = ("layers.0.attention.to_q.weight", "cap_embedder.0.weight", "x_embedder.weight")
FLUX_KEYS = (
    "transformer_blocks.0.attn.to_q.weight",
    "single_transformer_blocks.0.attn.to_q.weight",
    "x_embedder.weight",
    "context_embedder.weight",
    "time_text_embed.timestep_embedder.linear_1.weight",
)
LORA_KEYS = ("layers.0.attention.to_q.lora_A.weight", "layers.0.attention.to_q.lora_B.weight")


class _Flagged:
    def __init__(self, st, field, value):
        self._st = st
        setattr(self, field, value)

    def __getattr__(self, name):
        return getattr(self._st, name)

    def __getitem__(self, index):
        return self._st[index]


def _gguf(path):
    def text(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    head = struct.pack("<IIQQ", 0x46554747, 3, 0, 1)
    path.write_bytes(head + text("general.architecture") + struct.pack("<I", 8) + text(""))


def _safetensors(path, keys):
    path.parent.mkdir(exist_ok = True)
    entry = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    header = json.dumps(
        {k: {**entry, "data_offsets": [4 * i, 4 * i + 4]} for i, k in enumerate(keys)}
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * (4 * len(keys)))


@pytest.fixture(params = ["windows", "macos"])
def drive(request, tmp_path, monkeypatch):
    """(folder, online: the files kept only online, opened: the model files that were opened)."""
    folder = (tmp_path / "OneDrive").resolve()
    folder.mkdir()
    _gguf(folder / "z-image-turbo-Q4_K_M.gguf")
    _gguf(folder / "Wan2.2-TI2V-5B-Q4_K_M.gguf")
    _safetensors(folder / "z_image_turbo_bf16.safetensors", DIT_KEYS)
    _safetensors(folder / "z_image_style_lora.safetensors", LORA_KEYS)
    _safetensors(folder / "loras" / "style.safetensors", LORA_KEYS)
    online = {str(p) for p in folder.rglob("*") if p.is_file()}
    opened: list[str] = []
    flag = {"windows": ("st_file_attributes", 0x00400020), "macos": ("st_flags", 0x40000000)}[
        request.param
    ]
    real_stat, real_open = os.stat, io.open

    def stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        named = os.fspath(path) if isinstance(path, (str, os.PathLike)) else None
        return _Flagged(st, *flag) if named in online else st

    def opening(path, *args, **kwargs):
        if str(path).startswith(str(folder)) and str(path).endswith((".gguf", ".safetensors")):
            opened.append(os.path.basename(str(path)))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr("builtins.open", opening)
    monkeypatch.setattr(diffusion_lora, "_scan_folder_roots", lambda: [folder, folder / "loras"])
    monkeypatch.setattr(diffusion_lora, "loras_dir", lambda: tmp_path / "own")
    for cache in (
        diffusion_content._CACHE,
        diffusion_compat._SPEECH_ARCH_CACHE,
        gguf_metadata._CACHE,
    ):
        cache.clear()
    return folder, online, opened


def _listed(folder):
    with scan_memo():
        rows = local_inventory._scan_models_dir(folder)
        found = {}
        for row in rows:
            task = catalog_classification._local_model_task(row)
            name = os.path.basename(row.path)
            found[name] = catalog_classification.local_media_facts(row, task)[0]
    return found


def test_a_list_names_online_only_models_without_opening_them(drive):
    folder, online, opened = drive
    expected = {
        "z-image-turbo-Q4_K_M.gguf": "z-image",
        "Wan2.2-TI2V-5B-Q4_K_M.gguf": "wan2.2-ti2v-5b",
        "z_image_turbo_bf16.safetensors": "z-image",
    }
    assert _listed(folder).items() >= expected.items()
    assert {e.display_name for e in diffusion_lora._scan_local()} == {"style", "z_image_style_lora"}
    assert opened == []
    # Downloaded since: the same files are read.
    online.clear()
    assert _listed(folder).items() >= expected.items()
    assert set(expected) <= set(opened)


def test_the_audio_list_opens_no_online_only_file(drive, monkeypatch):
    folder, online, opened = drive
    hub, sha = folder / "hub", "a" * 40
    kokoro = "Kokoro-82M-GGUF/kokoro-82m"
    for repo, name in (
        ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"),
        ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q3_K_S.gguf"),
        (audio_cpp_models.AUDIO_CPP_REPO, f"{kokoro}-q8_0.gguf"),
        (audio_cpp_models.AUDIO_CPP_REPO, f"{kokoro}-q4_k.gguf"),
        # Two models in one repo: their headers are read in worker threads.
        ("someone/Voices-GGUF", "one-q8_0.gguf"),
        ("someone/Voices-GGUF", "two-q8_0.gguf"),
    ):
        root = hub / f"models--{repo.replace('/', '--')}"
        file = root / "snapshots" / sha / name
        file.parent.mkdir(parents = True, exist_ok = True)
        (root / "refs").mkdir(exist_ok = True)
        (root / "refs" / "main").write_text(sha)
        _gguf(file)
        online.add(str(file))
    for module in (audio_cpp_models, audio_cpp_files):
        monkeypatch.setattr(module, "_hub_cache", lambda: hub)
    monkeypatch.setattr(
        audio_cpp_models, "vouched_repos", lambda: {"someone/voices-gguf": "kokoro_tts"}
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    audio_cpp_models.forget()
    try:
        listed = [model.display_name for model in audio_cpp_models.downloaded_models()]
        assert (sorted(listed), opened) == (["Kokoro-82M-GGUF", "Voices-GGUF"], [])
        # A load right after the list reads the files itself.
        audio_cpp_models.resolve("someone/Voices-GGUF", network = False)
        assert set(opened) == {"one-q8_0.gguf", "two-q8_0.gguf"}
    finally:
        audio_cpp_models.forget()


def test_a_load_still_reads_an_online_only_file(drive):
    folder, _online, opened = drive
    style = folder / "loras" / "style.safetensors"
    with scan_memo():
        assert not diffusion_compat.speech_pick_refusal(str(folder), "z-image-turbo-Q4_K_M.gguf")
    assert opened == []
    assert diffusion_content.inspect_checkpoint(str(style)).what != diffusion_content.ONLINE_ONLY
    diffusion_compat.speech_pick_refusal(str(folder), "z-image-turbo-Q4_K_M.gguf")
    assert opened == ["style.safetensors", "z-image-turbo-Q4_K_M.gguf"]


def test_a_chosen_lora_whose_name_says_nothing_is_still_found(drive, tmp_path):
    folder, online, opened = drive
    for name in ("pixelart", "watercolor"):
        _safetensors(folder / f"{name}.safetensors", LORA_KEYS)
    chosen = {e.display_name: e.id for e in diffusion_lora._scan_local()}["pixelart"]
    online |= {str(folder / f"{name}.safetensors") for name in ("pixelart", "watercolor")}
    diffusion_content._CACHE.clear()
    opened.clear()
    assert chosen not in diffusion_lora._catalog_by_id()
    assert opened == []
    video_lora.check_families([(chosen, 1.0)], "wan2.2-ti2v-5b")
    (found,) = diffusion_lora.resolve_specs([(chosen, 1.0)])
    assert found.path == str(folder / "pixelart.safetensors")
    diffusion_content._CACHE.clear()
    out = diffusion_lora.export_local_lora(chosen, tmp_path / "out")
    assert out.name == "pixelart.safetensors"
    assert set(opened) == {"pixelart.safetensors"}
    with pytest.raises(diffusion_lora.LoraSelectionError):
        diffusion_lora.resolve_specs([("pixelart-00000000", 1.0)])


def test_a_picture_model_whose_name_says_nothing_is_listed_and_still_found(drive, monkeypatch):
    folder, online, opened = drive
    for name in ("mine", "another"):
        _safetensors(folder / f"{name}.safetensors", FLUX_KEYS)
        with open(folder / f"{name}.safetensors", "r+b") as handle:
            extend_sparse(handle, 1 << 30)
        online.add(str(folder / f"{name}.safetensors"))
    opened.clear()
    monkeypatch.setattr(
        "routes.models.collect_local_models",
        lambda *_args, **_kwargs: local_inventory._scan_models_dir(folder),
    )
    with scan_memo():
        (row,) = [r for r in local_inventory._scan_models_dir(folder) if "mine" in r.path]
        kind = catalog_classification._local_model_task(row)
        assert "only online" in catalog_classification.local_media_facts(row, kind)[1]
    media_model_index.invalidate_index()
    task = media_model_index.IMAGE_TASK
    assert "mine" not in media_model_index.available_media_model_ids(task)
    assert media_model_index.resolve_local_media_model("unknown", task = task) is None
    assert opened == []
    found = media_model_index.resolve_local_media_model("Mine", task = task)
    # That read downloaded it, and the kept index is older.
    online.discard(str(folder / "mine.safetensors"))
    assert media_model_index.resolve_local_media_model("Mine", task = task) == found
    media_model_index.invalidate_index()
    assert (found.model_path, found.gguf_filename) == (str(folder), "mine.safetensors")
    assert set(opened) == {"mine.safetensors"}


@pytest.mark.parametrize(
    ("name", "gib", "role"),
    [
        ("My-LoRA.safetensors", 1, diffusion_content.ROLE_LORA),
        ("loras/style.safetensors", 1, diffusion_content.ROLE_LORA),
        ("flux1-dev-lora-merged.safetensors", 6, diffusion_content.ROLE_UNKNOWN),
        ("qwen_image_vae.safetensors", 1, diffusion_content.ROLE_VAE),
        ("z_image_controlnet.safetensors", 1, diffusion_content.ROLE_CONTROLNET),
        ("krea2-lora-merged-Q4_K_M.gguf", 1, diffusion_content.ROLE_UNKNOWN),
    ],
)
def test_the_name_tells_what_an_unread_file_is(name, gib, role):
    assert diffusion_content._role_by_name(f"/models/{name}", gib << 30) == role
