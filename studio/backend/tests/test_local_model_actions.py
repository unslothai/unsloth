# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

from hub.schemas.inventory import LocalModelInfo, LocalModelListResponse
from hub.services.models import account_access, local_inventory, local_model_actions as actions

REAL_GUARD = actions._load_state_blocks_delete


def _row(path: Path, source: str) -> LocalModelInfo:
    return LocalModelInfo(id = str(path), display_name = path.name, path = str(path), source = source)


@pytest.fixture
def lm_root(tmp_path, monkeypatch):
    root = tmp_path / "lmstudio"
    model = root / "unsloth" / "gemma-GGUF"
    model.mkdir(parents = True)
    (model / "gemma-Q4.gguf").write_bytes(b"GGUF")
    folder = tmp_path / "custom"
    (folder / "solo").mkdir(parents = True)
    rows = [
        _row(model, "lmstudio"),
        _row(folder, "custom"),
        _row(tmp_path / "hf" / "models--a--b", "hf_cache"),
        _row(tmp_path / "ollama" / "blob", "ollama"),
    ]

    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = rows)

    sources = local_inventory._LocalInventorySources(
        tmp_path / "hf", tmp_path / "legacy", tmp_path / "default", (root,), (), (), (), ()
    )
    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    monkeypatch.setattr(local_inventory, "_local_inventory_sources", lambda: sources)

    monkeypatch.setattr(local_inventory, "list_scan_folders", lambda: [{"path": str(folder)}])
    monkeypatch.setattr(account_access, "require_installation_owner", lambda: None)
    monkeypatch.setattr(actions, "_load_state_blocks_delete", lambda paths: None)
    return root, model, folder


def test_delete_removes_listed_lmstudio_model_and_empty_publisher(lm_root):
    root, model, _ = lm_root
    asyncio.run(actions.delete_local_model_response(str(model)))
    assert not model.exists()
    assert not model.parent.exists()
    assert root.is_dir()


def test_delete_refuses_unlisted_path_and_hf_cache_rows(lm_root, tmp_path):
    root, model, _ = lm_root
    stray = root / "unsloth" / "other"
    stray.mkdir()
    for path in (stray, tmp_path / "hf" / "models--a--b"):
        with pytest.raises(HTTPException) as caught:
            asyncio.run(actions.delete_local_model_response(str(path)))
        assert caught.value.status_code == 404
    assert stray.is_dir() and model.is_dir()


def _ollama_store(tmp_path, monkeypatch):
    from hub.services.models import ollama

    store = tmp_path / "ollama_store"
    blobs = store / "blobs"
    blobs.mkdir(parents = True)
    for name in ("sha256-own", "sha256-shared", "sha256-cfg"):
        (blobs / name).write_bytes(b"x")
    library = store / "manifests" / "registry.ollama.ai" / "library"
    own = {
        "config": {"digest": "sha256:cfg"},
        "layers": [{"digest": "sha256:own"}, {"digest": "sha256:shared"}],
    }
    other = {"layers": [{"digest": "sha256:shared"}]}
    (library / "gone").mkdir(parents = True)
    (library / "kept").mkdir(parents = True)
    (library / "gone" / "latest").write_text(json.dumps(own))
    (library / "kept" / "latest").write_text(json.dumps(other))
    monkeypatch.setattr(ollama, "_known_ollama_dirs", lambda: [store])
    ref = ollama._ollama_manifest_ref(Path(os.path.realpath(library / "gone" / "latest")))
    return store, ref


def test_delete_ollama_tag_keeps_layers_another_tag_uses(lm_root, tmp_path, monkeypatch):
    store, ref = _ollama_store(tmp_path, monkeypatch)
    blob = store / "blobs" / "sha256-own"
    row = LocalModelInfo(
        id = ref, load_id = ref, display_name = "gone:latest", path = str(blob), source = "ollama"
    )

    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = [row])

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    asyncio.run(actions.delete_local_model_response(str(blob)))
    library = store / "manifests" / "registry.ollama.ai" / "library"
    assert not (library / "gone").exists()
    assert (library / "kept" / "latest").is_file()
    assert sorted(p.name for p in (store / "blobs").iterdir()) == ["sha256-shared"]


def _v2_store(tmp_path, monkeypatch):
    """A pull's manifests-v2 tag + legacy downgrade anchor, and an ``ollama cp`` v2-only alias."""
    import hashlib

    from hub.services.models import ollama

    store = tmp_path / "ollama_v2"
    blobs = store / "blobs"
    blobs.mkdir(parents = True)
    (blobs / "sha256-model").write_bytes(b"GGUF")
    (blobs / "sha256-cfg").write_bytes(b"{}")
    child = json.dumps(
        {
            "config": {"digest": "sha256:cfg"},
            "layers": [
                {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:model"}
            ],
        }
    ).encode()
    child_digest = hashlib.sha256(child).hexdigest()
    (blobs / f"sha256-{child_digest}").write_bytes(child)
    parent = json.dumps(
        {
            "mediaType": "application/vnd.ollama.manifest.list.v2+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "digest": f"sha256:{child_digest}",
                },
                {
                    "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                    "digest": "sha256:" + "f" * 64,
                },
            ],
        }
    ).encode()
    parent_digest = hashlib.sha256(parent).hexdigest()
    (blobs / f"sha256-{parent_digest}").write_bytes(parent)
    anchor = json.loads(child)
    anchor["layers"] += [
        {
            "mediaType": "application/vnd.ollama.manifest.list.v2+json",
            "digest": f"sha256:{parent_digest}",
        },
        {
            "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
            "digest": f"sha256:{child_digest}",
        },
    ]
    legacy = store / "manifests" / "registry.ollama.ai" / "library" / "qwen" / "latest"
    legacy.parent.mkdir(parents = True)
    legacy.write_text(json.dumps(anchor))
    v2 = store / "manifests-v2" / "ollama.com" / "library"
    for name, data in (("qwen", parent), ("alias", child)):
        (v2 / name).mkdir(parents = True)
        (v2 / name / "latest").write_bytes(data)
    monkeypatch.setattr(ollama, "_known_ollama_dirs", lambda: [store])
    monkeypatch.setattr(ollama, "ollama_model_dirs", lambda: [store])
    return store, ollama._ollama_manifest_ref(Path(os.path.realpath(legacy))), child_digest


def test_delete_v2_pulled_tag_removes_both_trees_and_keeps_a_cp_alias(tmp_path, monkeypatch):
    from hub.services.models import ollama

    store, ref, child_digest = _v2_store(tmp_path, monkeypatch)
    assert [row.load_id for row in ollama.scan_ollama_dir(store)] == [ref]

    ollama.delete_ollama_model_ref(ref)

    assert not (store / "manifests" / "registry.ollama.ai" / "library" / "qwen").exists()
    assert not (store / "manifests-v2" / "ollama.com" / "library" / "qwen").exists()
    assert (store / "manifests-v2" / "ollama.com" / "library" / "alias" / "latest").is_file()
    assert sorted(p.name for p in (store / "blobs").iterdir()) == sorted(
        ["sha256-cfg", "sha256-model", f"sha256-{child_digest}"]
    )


def test_delete_v2_pulled_tag_keeps_blobs_an_inline_list_child_uses(tmp_path, monkeypatch):
    from hub.services.models import ollama

    store, ref, _ = _v2_store(tmp_path, monkeypatch)
    alias = store / "manifests-v2" / "ollama.com" / "library" / "alias" / "latest"
    inline = {
        "config": {"digest": "sha256:cfg"},
        "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:model"}],
    }
    alias.write_text(
        json.dumps(
            {"mediaType": "application/vnd.ollama.manifest.list.v2+json", "manifests": [inline]}
        )
    )

    ollama.delete_ollama_model_ref(ref)

    assert {"sha256-cfg", "sha256-model"} <= {p.name for p in (store / "blobs").iterdir()}


@pytest.mark.parametrize("unreadable", ["child", "tag", "tag dir", "v2 root"])
def test_delete_keeps_every_blob_when_a_retained_manifest_cannot_be_stat(
    tmp_path, monkeypatch, unreadable
):
    import errno

    from hub.services.models import ollama

    store, ref, child_digest = _v2_store(tmp_path, monkeypatch)
    alias = store / "manifests-v2" / "ollama.com" / "library" / "alias" / "latest"
    child_ref = {
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "digest": f"sha256:{child_digest}",
    }
    alias.write_text(
        json.dumps(
            {"mediaType": "application/vnd.ollama.manifest.list.v2+json", "manifests": [child_ref]}
        )
    )
    real_stat = os.stat

    # os.stat, not Path.is_file: Python 3.14's is_file returns False on EIO instead of raising.
    def flaky_stat(path, *args, **kwargs):
        target = {
            "child": f"sha256-{child_digest}",
            "tag": os.path.join("alias", "latest"),
            "v2 root": "manifests-v2",
        }[unreadable]
        if os.fspath(path).endswith(target):
            raise OSError(errno.EIO, "I/O error")
        return real_stat(path, *args, **kwargs)

    locked = alias.parent if unreadable == "tag dir" else None
    if locked is not None:
        if sys.platform == "win32" or os.geteuid() == 0:
            pytest.skip("needs a POSIX permission bit root does not bypass")
        locked.chmod(0)
    else:
        monkeypatch.setattr(os, "stat", flaky_stat)
    try:
        ollama.delete_ollama_model_ref(ref)
    finally:
        monkeypatch.setattr(os, "stat", real_stat)
        if locked is not None:
            locked.chmod(0o755)

    assert {"sha256-cfg", "sha256-model"} <= {p.name for p in (store / "blobs").iterdir()}


def test_delete_keeps_blobs_a_tag_under_a_symlinked_directory_uses(tmp_path, monkeypatch):
    from hub.services.models import ollama

    store, ref, child_digest = _v2_store(tmp_path, monkeypatch)
    alias_dir = store / "manifests-v2" / "ollama.com" / "library" / "alias"
    elsewhere = tmp_path / "relocated-alias"
    alias_dir.rename(elsewhere)
    try:
        alias_dir.symlink_to(elsewhere, target_is_directory = True)
    except OSError:
        pytest.skip("symlinks unavailable")

    ollama.delete_ollama_model_ref(ref)

    assert (elsewhere / "latest").is_file()
    assert {"sha256-cfg", "sha256-model", f"sha256-{child_digest}"} <= {
        p.name for p in (store / "blobs").iterdir()
    }


def test_delete_split_gguf_takes_every_shard(lm_root, tmp_path, monkeypatch):
    hermes = tmp_path / "hermes"
    hermes.mkdir()
    shards = [hermes / f"big-0000{i}-of-00002.gguf" for i in (1, 2)]
    for shard in shards:
        shard.write_bytes(b"GGUF")
    keep = hermes / "other.gguf"
    keep.write_bytes(b"GGUF")
    row = _row(shards[0], "hermes")

    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = [row])

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    asyncio.run(actions.delete_local_model_response(str(shards[0])))
    assert not any(s.exists() for s in shards)
    assert keep.is_file()


def test_delete_refuses_a_row_that_is_the_scan_folder_itself(lm_root):
    _, _, folder = lm_root
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.delete_local_model_response(str(folder)))
    assert caught.value.status_code == 400
    assert (folder / "solo").is_dir()


def test_delete_refuses_a_loaded_model(lm_root, monkeypatch):
    _, model, _ = lm_root
    monkeypatch.setattr(
        actions, "_load_state_blocks_delete", lambda paths: "Unload the model before deleting"
    )
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.delete_local_model_response(str(model)))
    assert caught.value.status_code == 400
    assert model.is_dir()


def test_load_guard_matches_a_gguf_loaded_from_inside_the_folder(lm_root, monkeypatch):
    from hub.services.models import deletion

    _, model, _ = lm_root
    loaded = str(model / "gemma-Q4.gguf")
    monkeypatch.setattr(
        deletion,
        "_llama_cpp_blocks_delete",
        lambda path, variant: deletion._loaded_id_matches_repo(loaded, path),
    )
    monkeypatch.setattr(deletion, "_inference_backend_blocks_delete", lambda path: False)
    monkeypatch.setattr(deletion, "_diffusion_blocks_delete", lambda path: None)
    monkeypatch.setattr(deletion, "_video_blocks_delete", lambda path: None)
    assert REAL_GUARD((str(model),)) == "Unload the model before deleting"


def test_reveal_accepts_listed_ollama_row_and_rejects_hf_cache(lm_root, tmp_path, monkeypatch):
    import utils.paths.path_utils as path_utils

    target = tmp_path / "ollama" / "blob"
    target.parent.mkdir(parents = True)
    target.write_bytes(b"x")
    seen = []
    monkeypatch.setattr(path_utils, "reveal_in_file_manager", lambda path: seen.append(path))
    asyncio.run(actions.reveal_local_model_response(str(target)))
    assert seen == [target]
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.reveal_local_model_response(str(tmp_path / "hf" / "models--a--b")))
    assert caught.value.status_code == 404


def test_reveal_accepts_inactive_custom_hf_cache_snapshot_while_delete_rejects_it(
    tmp_path, monkeypatch
):
    import utils.paths.path_utils as path_utils

    snapshot = tmp_path / "custom_hub" / "models--unsloth--demo-GGUF" / "snapshots" / "abc123"
    snapshot.mkdir(parents = True)
    (snapshot / "demo-Q4_K_M.gguf").write_bytes(b"GGUF")
    inactive_row = LocalModelInfo(
        id = str(snapshot),
        load_id = str(snapshot),
        display_name = "demo-GGUF",
        path = str(snapshot),
        source = "hf_cache",
        model_id = "unsloth/demo-GGUF",
        active_cache = False,
    )

    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = [inactive_row])

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    monkeypatch.setattr(account_access, "require_installation_owner", lambda: None)
    monkeypatch.setattr(actions, "_load_state_blocks_delete", lambda paths: None)

    seen = []
    monkeypatch.setattr(path_utils, "reveal_in_file_manager", lambda path: seen.append(path))

    assert asyncio.run(actions.reveal_local_model_response(str(snapshot), str(snapshot))) == {
        "status": "ok"
    }
    assert seen == [snapshot]

    seen.clear()
    alt_spelling = f"{snapshot.parent.as_posix()}/./{snapshot.name}/"
    assert asyncio.run(actions.reveal_local_model_response(alt_spelling)) == {"status": "ok"}
    assert seen == [snapshot]

    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.local_delete_plan_response(str(snapshot), str(snapshot)))
    assert caught.value.status_code == 404
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.delete_local_model_response(str(snapshot), str(snapshot)))
    assert caught.value.status_code == 404
    assert snapshot.is_dir()


def test_ollama_alias_tags_sharing_a_blob_delete_the_chosen_tag(lm_root, tmp_path, monkeypatch):
    from hub.services.models import ollama

    store, gone_ref = _ollama_store(tmp_path, monkeypatch)
    library = store / "manifests" / "registry.ollama.ai" / "library"
    kept_ref = ollama._ollama_manifest_ref(Path(os.path.realpath(library / "kept" / "latest")))
    blob = store / "blobs" / "sha256-shared"
    rows = [
        LocalModelInfo(
            id = kept_ref, load_id = kept_ref, display_name = "kept", path = str(blob), source = "ollama"
        ),
        LocalModelInfo(
            id = gone_ref, load_id = gone_ref, display_name = "gone", path = str(blob), source = "ollama"
        ),
    ]

    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = rows)

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    asyncio.run(actions.delete_local_model_response(str(blob), gone_ref))
    assert not (library / "gone").exists()
    assert (library / "kept" / "latest").is_file()


def test_dictation_sidecar_holding_the_model_blocks_delete(lm_root, monkeypatch):
    import types

    import core.inference.stt_audiocpp_sidecar as sidecar_module

    _, model, _ = lm_root
    sidecar = types.SimpleNamespace(loaded_model = str(model / "gemma-Q4.gguf"), loading_model = None)
    monkeypatch.setattr(sidecar_module, "get_audio_cpp_stt_sidecar", lambda: sidecar)
    assert actions._dictation_holds(str(model))
    sidecar.loaded_model = None
    assert not actions._dictation_holds(str(model))


def test_custom_row_inside_an_hf_cache_is_left_to_delete_cached(lm_root, tmp_path, monkeypatch):
    snapshot = tmp_path / "hf" / "models--a--b" / "snapshots" / "abc"
    snapshot.mkdir(parents = True)
    row = _row(snapshot, "custom")

    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = [row])

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.delete_local_model_response(str(snapshot)))
    assert caught.value.status_code == 400
    assert snapshot.is_dir()


def test_primary_backend_loading_the_model_blocks_delete(lm_root, monkeypatch):
    import types

    import core.inference.orchestrator as orchestrator

    _, model, _ = lm_root
    backend = types.SimpleNamespace(loading_models = [str(model)], active_model_name = None)
    monkeypatch.setattr(orchestrator, "peek_inference_backend", lambda: backend)
    assert actions._primary_loading(str(model))
    backend.loading_models = []
    assert not actions._primary_loading(str(model))


def _listing_of(monkeypatch, *rows):
    async def listing(models_dir: str = "./models"):
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = list(rows))

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)


def test_deleting_an_alias_keeps_the_listed_model_it_links_to(lm_root, monkeypatch):
    _, model, folder = lm_root
    alias = folder / "alias"
    try:
        alias.symlink_to(model, target_is_directory = True)
    except OSError:
        pytest.skip("symlinks unavailable")

    async def listing(models_dir: str = "./models"):
        rows = [_row(model, "lmstudio"), _row(alias, "custom")]
        return LocalModelListResponse(models_dir = "", hf_cache_dir = "", models = rows)

    monkeypatch.setattr(local_inventory, "list_local_models_response", listing)
    asyncio.run(actions.delete_local_model_response(str(alias), str(alias)))
    assert not alias.is_symlink() and any(model.iterdir())


def test_symlink_alias_into_an_hf_cache_unlinks_only_the_alias(lm_root, tmp_path, monkeypatch):
    _, _, folder = lm_root
    snapshot = tmp_path / "hf" / "models--a--b" / "snapshots" / "abc"
    snapshot.mkdir(parents = True)
    alias = folder / "alias"
    alias.symlink_to(snapshot, target_is_directory = True)
    _listing_of(monkeypatch, _row(alias, "custom"))
    asyncio.run(actions.delete_local_model_response(str(alias)))
    assert not alias.is_symlink() and snapshot.is_dir()


def test_symlinked_split_shards_lose_every_alias_but_keep_targets(lm_root, tmp_path, monkeypatch):
    _, _, folder = lm_root
    store = tmp_path / "store"
    store.mkdir()
    links = []
    for i in (1, 2):
        real = store / f"big-0000{i}-of-00002.gguf"
        real.write_bytes(b"GGUF")
        link = folder / real.name
        link.symlink_to(real)
        links.append(link)
    _listing_of(monkeypatch, _row(links[0], "custom"))
    asyncio.run(actions.delete_local_model_response(str(links[0])))
    assert not any(link.is_symlink() for link in links)
    assert all((store / link.name).is_file() for link in links)


def test_local_sources_advertise_can_delete():
    from hub.services.models.common import _capabilities_for_format
    for source in ("lmstudio", "custom", "ollama", "hermes", "omlx", "models_dir", "hf_cache"):
        assert _capabilities_for_format("gguf", source).can_delete


def test_ollama_tags_sharing_a_blob_need_an_id(lm_root, tmp_path, monkeypatch):
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    rows = [
        LocalModelInfo(id = ref, load_id = ref, display_name = ref, path = str(blob), source = "ollama")
        for ref in ("ollama-manifest:a", "ollama-manifest:b")
    ]
    _listing_of(monkeypatch, *rows)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.delete_local_model_response(str(blob)))
    assert caught.value.status_code == 400
    assert blob.is_file()


def test_format_rows_of_one_mixed_directory_still_delete(lm_root, monkeypatch):
    _, model, _ = lm_root
    _listing_of(monkeypatch, _row(model, "lmstudio"), _row(model, "lmstudio"))
    asyncio.run(actions.delete_local_model_response(str(model), str(model)))
    assert not model.exists()


def test_unreadable_scan_folders_fail_closed(lm_root, monkeypatch):
    _, model, _ = lm_root

    def broken():
        raise OSError("database is locked")

    monkeypatch.setattr(local_inventory, "list_scan_folders", broken)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(actions.delete_local_model_response(str(model)))
    assert caught.value.status_code == 503
    assert model.is_dir()
