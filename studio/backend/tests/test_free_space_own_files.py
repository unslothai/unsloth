# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from pathlib import Path

import huggingface_hub
import pytest

from fastapi import HTTPException

from hub.services.models import companion_cleanup, deletion, local_inventory, own_model_files
from hub.utils import companion_assets, inventory_scan
from storage import studio_db

from ._whole_model_files import write_whole

_HEADERS = json.loads(
    (Path(__file__).parent / "fixtures" / "comfy_checkpoint_headers.json").read_text(
        encoding = "utf-8"
    )
)
BASE = "unsloth/Qwen-Image-2.1"
PICK = "qwen_image_2.1_int8_convrot.safetensors"


def shapes(ending: str) -> dict:
    row = next(row for key, row in _HEADERS.items() if key.endswith(ending))
    return row.get("shapes") or row


@pytest.fixture
def pc(tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    cache.mkdir()
    own = tmp_path / "own"
    own.mkdir()
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(studio_db, "_denied_path_prefixes", lambda: [])
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda *_a: [cache])
    sources = local_inventory._local_inventory_sources()
    monkeypatch.setattr(
        local_inventory,
        "_local_inventory_sources",
        lambda: sources._replace(
            hf_cache_dir = cache,
            legacy_hf = tmp_path / "none",
            hf_default = cache,
            lm_dirs = (),
            ollama_dirs = (),
            hermes_dirs = (),
            known_hf_caches = (),
            omlx_dirs = (),
        ),
    )
    inventory_scan.invalidate_hf_cache_scans()

    class Pc:
        folder = own

        @staticmethod
        def cached(repo: str, files: dict) -> Path:
            root = cache / f"models--{repo.replace('/', '--')}"
            for name, text in files.items():
                path = root / "snapshots" / "rev1" / name
                path.parent.mkdir(parents = True, exist_ok = True)
                path.write_text(text, encoding = "utf-8")
            (root / "refs").mkdir()
            (root / "refs" / "main").write_text("rev1", encoding = "utf-8")
            (root / "blobs").mkdir()
            inventory_scan.invalidate_hf_cache_scans()
            return root

        def base(self, repo: str = BASE) -> Path:
            return self.cached(
                repo,
                {
                    "model_index.json": "{}",
                    "text_encoder/model.safetensors": "x" * 90,
                    "vae/diffusion_pytorch_model.safetensors": "x" * 10,
                },
            )

        @staticmethod
        def register(folder: Path = own) -> None:
            studio_db.add_scan_folder(str(folder))

        @staticmethod
        def free() -> list[str]:
            inventory_scan.invalidate_hf_cache_scans()
            found = asyncio.run(companion_cleanup.orphan_companions_response())
            return [row["repo_id"] for row in found["companions"]]

        @staticmethod
        def answer() -> dict:
            inventory_scan.invalidate_hf_cache_scans()
            return asyncio.run(companion_cleanup.orphan_companions_response())

        @staticmethod
        def delete(
            repo: str,
            variant = None,
            orphan: bool = False,
        ) -> dict:
            inventory_scan.invalidate_hf_cache_scans()
            return deletion._delete_cached_model_blocking(
                repo, variant, None, only_if_orphan = orphan
            )

        @staticmethod
        def ask(repo: str = BASE) -> dict:
            inventory_scan.invalidate_hf_cache_scans()
            return asyncio.run(companion_cleanup.delete_impact_response(repo))

    return Pc()


def test_a_file_in_a_custom_folder_keeps_its_base(pc):
    pc.base()
    pc.register()
    assert pc.free() == [BASE]
    pick = write_whole(pc.folder / PICK, shapes("/" + PICK))
    assert pc.free() == []
    asked = pc.ask()
    assert asked["blocked_by"] == asked["own_files_blocking"] == [PICK]
    assert asked["delete_with"] == []
    pick.unlink()
    assert pc.free() == [BASE] and pc.ask()["blocked_by"] == []


@pytest.mark.parametrize("orphan", (False, True))
def test_the_delete_itself_looks_again(pc, orphan):
    base = pc.base()
    pc.register()
    assert pc.free() == [BASE]
    pick = write_whole(pc.folder / "sub" / PICK, shapes("/" + PICK))
    with pytest.raises(HTTPException) as refused:
        pc.delete(BASE, orphan = orphan)
    assert refused.value.status_code == 400 and PICK in refused.value.detail
    assert (base / "snapshots").is_dir()
    pick.unlink()
    assert pc.delete(BASE, orphan = orphan)["status"] == "deleted"
    assert not (base / "snapshots").exists()


def test_a_renamed_file_is_known_by_its_tensors(pc):
    pc.base()
    pc.register()
    write_whole(pc.folder / "mix.safetensors", shapes("/" + PICK))
    assert pc.ask()["blocked_by"] == ["mix.safetensors"] and pc.free() == []


def test_a_gguf_file_keeps_the_encoder_and_vae_of_the_native_engine(pc):
    from core.inference.diffusion_families import detect_family

    specs = companion_assets._sd_cpp_component_specs(
        detect_family("Z-Image-Turbo"), "", "z-image-turbo-Q8_0.gguf"
    )
    known = companion_assets.known_companion_base_ids()
    encoder = next(repo for repo, name in specs if name.endswith("Q8_0.gguf"))
    vae = next(repo for repo, name in specs if name == "ae.safetensors")
    assert {encoder.lower(), vae.lower()} <= known
    for repo, name in ((encoder, "encoder-Q8_0.gguf"), (vae, "ae.safetensors")):
        pc.cached(repo, {name: "x"})
    pc.register()
    pick = write_whole(
        pc.folder / "mix-Q8_0.gguf", shapes("/z_image_turbo_bf16.safetensors"), "lumina2"
    )
    for repo in (encoder, vae):
        assert pc.ask(repo)["blocked_by"] == ["mix-Q8_0.gguf"]
    pick.unlink()
    assert pc.ask(vae)["blocked_by"] == []


def test_every_family_keeps_its_own_repositories(pc):
    from core.inference.diffusion_families import detect_family
    from core.inference.video_families import detect_video_family

    video = detect_video_family("Wan2.2-TI2V-5B")
    wan = companion_assets.OwnFile("w.gguf", "/m", "Wan2.2-TI2V-5B-Q8_0.gguf", "video", video)
    needed = companion_assets.required_companion_bases([], own_files = [wan])
    assert needed["wan-ai/wan2.2-ti2v-5b-diffusers"] == {"w.gguf"}
    assert needed["city96/umt5-xxl-encoder-gguf"] == {"w.gguf"}
    assert needed["unsloth/wan2.2-ti2v-5b-fp8"] == {"w.gguf"}
    files = companion_assets.required_companion_asset_files([], [wan])
    assert files["city96/umt5-xxl-encoder-gguf"]
    assert companion_assets.is_companion_base("Wan-AI/Wan2.2-TI2V-5B-Diffusers")

    image = detect_family("unsloth/Qwen-Image-2.1")
    pick = companion_assets.OwnFile("q", "/m", "q.safetensors", "image", image)
    needed = companion_assets.required_companion_bases([], own_files = [pick])
    for repo, _name in companion_assets._sd_cpp_component_specs(image, "/m", "q.safetensors"):
        assert needed[repo.lower()] == {"q"}

    def hosted(folder: str) -> bool:
        whole = companion_assets.OwnFile("p", folder, None, "image", image)
        needed = companion_assets.required_companion_bases([], own_files = [whole])
        assert "unsloth/qwen-image-2.1" not in needed
        return "unsloth/qwen-image-2.1-fp8" in needed

    assert hosted("/m/Qwen-Image-2.1") and not hosted("/m/my-mix")


def test_a_lora_and_a_vae_keep_nothing(pc):
    pc.base()
    pc.register()
    write_whole(pc.folder / "loras" / "style.safetensors", shapes("/krea2_darkbrush.safetensors"))
    write_whole(pc.folder / "vae" / "ae.safetensors", shapes("split_files/vae/ae.safetensors"))
    write_whole(pc.folder / "upscale_models" / "4x.safetensors", {"model.0.weight": [64, 3, 3, 3]})
    assert pc.free() == [BASE] and pc.ask()["blocked_by"] == []


def test_a_whole_pipeline_folder_keeps_nothing(pc):
    pc.base()
    pc.register()
    folder = pc.folder / "my-pipeline"
    write_whole(
        folder / "transformer" / "diffusion_pytorch_model.safetensors",
        shapes("/qwen_image_2.1_bf16.safetensors"),
    )
    (folder / "transformer" / "config.json").write_text("{}", encoding = "utf-8")
    (folder / "model_index.json").write_text(
        '{"_class_name": "QwenImage21Pipeline", "transformer": ["diffusers", "x"]}',
        encoding = "utf-8",
    )
    assert pc.free() == [BASE]


def test_a_folder_that_is_gone_leads_to_no_deletion(pc, tmp_path):
    base = pc.base()
    drive = tmp_path / "drive"
    drive.mkdir()
    pc.register(drive)
    assert pc.free() == [BASE]
    drive.rename(tmp_path / "unplugged")
    answer = pc.answer()
    assert (answer["companions"], answer["withheld"]) == ([], True)
    assert answer["unread_folders"] == [str(drive)]
    assert pc.ask()["unread_folders"] == [str(drive)]
    from hub.utils.host_paths import redact_host_paths

    assert str(drive) not in str(redact_host_paths(answer, via_api_key = True))
    with pytest.raises(HTTPException) as refused:
        pc.delete(BASE, orphan = True)
    assert refused.value.status_code == 409 and str(drive) not in refused.value.detail
    assert (base / "snapshots").is_dir()
    (tmp_path / "unplugged").rename(drive)
    assert pc.free() == [BASE]


def test_the_page_reads_no_folder_twice(pc, monkeypatch):
    pc.base()
    pc.register()
    write_whole(pc.folder / PICK, shapes("/" + PICK))
    asyncio.run(local_inventory.list_local_models_response())

    async def again(*_a, **_k):
        raise AssertionError("read again")

    monkeypatch.setattr(local_inventory, "list_local_models_response", again)
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []
    assert asyncio.run(companion_cleanup.delete_impact_response(BASE))["blocked_by"] == [PICK]


def test_a_file_loaded_by_a_typed_path_counts_until_it_is_gone(pc, tmp_path):
    pc.base()
    pick = write_whole(tmp_path / "elsewhere" / "mix.safetensors", shapes("/" + PICK))
    assert pc.free() == [BASE]
    companion_assets.record_companion_link(str(pick.parent), BASE)
    assert pc.free() == [] and pc.ask()["blocked_by"] == ["mix.safetensors"]
    pick.unlink()
    assert pc.free() == [BASE]


def test_a_file_loaded_beside_a_registered_pipeline_counts(pc, tmp_path):
    pc.base()
    write_whole(
        pc.folder / "transformer" / "diffusion_pytorch_model.safetensors",
        shapes("/qwen_image_2.1_bf16.safetensors"),
    )
    (pc.folder / "transformer" / "config.json").write_text("{}", encoding = "utf-8")
    (pc.folder / "model_index.json").write_text(
        '{"_class_name": "QwenImage21Pipeline", "transformer": ["diffusers", "x"]}',
        encoding = "utf-8",
    )
    pc.register()
    pick = write_whole(tmp_path / "mix.safetensors", shapes("/" + PICK))
    companion_assets.record_companion_link(str(pick), BASE)
    assert pc.free() == [] and pc.ask()["blocked_by"] == ["mix.safetensors"]


def hub_copy(root: Path, repo: str, names: tuple, *arch) -> Path:
    folder = root / f"models--{repo.replace('/', '--')}"
    for name in names:
        write_whole(folder / "snapshots" / "rev1" / name, shapes("/" + PICK), *arch)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("rev1", encoding = "utf-8")
    (folder / "blobs").mkdir()
    return folder / "snapshots" / "rev1"


@pytest.mark.parametrize("sub", ("", "hub"))
@pytest.mark.parametrize(
    "names, arch",
    (
        ((PICK,), ()),
        (("mix-Q8_0.gguf", "mix-Q4_0.gguf"), ("qwen_image",)),
    ),
)
def test_a_hub_cache_in_a_custom_folder_counts(pc, sub, names, arch):
    pc.base()
    pc.register()
    hub_copy(pc.folder / sub, "someone/Qwen-Image-2.1-mix", names, *arch)
    assert pc.free() == [] and pc.ask()["blocked_by"] == ["someone/Qwen-Image-2.1-mix"]
    with pytest.raises(HTTPException) as refused:
        pc.delete(BASE)
    assert refused.value.status_code == 400


def test_a_released_pipeline_in_such_a_cache_keeps_the_hosted_files(pc):
    pc.register()
    folder = hub_copy(pc.folder, BASE, ("transformer/diffusion_pytorch_model.safetensors",))
    (folder / "transformer" / "config.json").write_text("{}", encoding = "utf-8")
    (folder / "model_index.json").write_text(
        '{"_class_name": "QwenImage21Pipeline", "transformer": ["diffusers", "x"]}',
        encoding = "utf-8",
    )
    own = own_model_files.own_model_files(inventory_scan.all_hf_cache_scans()).files
    needed = companion_assets.required_companion_bases([], own_files = own)
    assert needed["unsloth/qwen-image-2.1-fp8"] == {BASE} and BASE.lower() not in needed


@pytest.mark.parametrize("source", ("lm_dirs", "omlx_dirs"))
@pytest.mark.parametrize(
    "folder, names, typed",
    (
        ("mix", (PICK,), False),
        ("Qwen-Image-2.1", (PICK, "other.safetensors"), False),
        ("mix", (PICK, "other.safetensors"), True),
    ),
)
def test_files_of_other_apps_count(pc, monkeypatch, tmp_path, source, folder, names, typed):
    pc.base()
    sources = local_inventory._local_inventory_sources()._replace(**{source: (tmp_path / "app",)})
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)
    for name in names:
        pick = write_whole(tmp_path / "app" / "maker" / folder / name, shapes("/" + PICK))
    if typed:
        companion_assets.record_companion_link(str(pick), BASE)
    shown = sorted(names) if len(names) == 1 or typed else [folder]
    assert pc.free() == [] and pc.ask()["blocked_by"] == shown


def test_files_in_the_models_folder_count(pc, monkeypatch, tmp_path):
    pc.base()
    monkeypatch.chdir(tmp_path)
    write_whole(tmp_path / "models" / "mix.safetensors", shapes("/" + PICK))
    assert pc.free() == [] and pc.ask()["blocked_by"] == ["mix.safetensors"]


@pytest.mark.parametrize("route", ("hub", "models"))
def test_removing_the_folder_releases_a_file_that_was_loaded(pc, tmp_path, route):
    from routes import models

    pc.base()
    pc.register()
    pick = write_whole(pc.folder / "sub" / PICK, shapes("/" + PICK))
    other = write_whole(tmp_path / "elsewhere" / "z.safetensors", shapes("/" + PICK))
    for file in (pick, other):
        companion_assets.record_companion_link(str(file), BASE)
    assert pc.ask()["blocked_by"] == [PICK, "z.safetensors"]
    folder = studio_db.list_scan_folders()[0]["id"]
    if route == "hub":
        local_inventory.remove_scan_folder_response(folder)
    else:
        asyncio.run(models.remove_scan_folder_endpoint(folder, current_subject = "tester"))
    assert pc.ask()["blocked_by"] == ["z.safetensors"]
    other.unlink()
    assert pc.free() == [BASE]


def test_another_account_sees_no_file_names(pc, monkeypatch):
    from hub.services.models import account_access

    pc.base()
    pc.register()
    write_whole(pc.folder / PICK, shapes("/" + PICK))
    scans = inventory_scan.all_hf_cache_scans()
    assert [file.name for file in own_model_files.own_model_files(scans).files] == [PICK]
    monkeypatch.setattr(account_access, "managed_account", lambda: True)
    monkeypatch.setattr(account_access, "filter_model_rows", lambda rows, **_k: [])
    found = own_model_files.own_model_files(scans)
    assert found == own_model_files.OwnFiles()


def test_a_chat_model_reads_no_folder(pc, monkeypatch):
    pc.cached("org/chat", {"config.json": "{}", "model.safetensors": "x"})
    pc.register()

    def read(*_a, **_k):
        raise AssertionError("read a folder")

    monkeypatch.setattr(companion_cleanup, "own_model_files", read)
    monkeypatch.setattr(own_model_files, "own_model_files", read)
    assert pc.ask("org/chat")["blocked_by"] == []
    assert pc.delete("org/chat")["status"] == "deleted"
