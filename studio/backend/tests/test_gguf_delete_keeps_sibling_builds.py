# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""HF cache GGUF listings expose one build per quant (#13327), but deletion must preserve cached siblings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hub.utils.gguf import gguf_variant_keys_by_checkpoint, list_local_gguf_variants

PREFIX = "Huihui-Qwen3.8-27B-abliterated-"
LISTED = f"{PREFIX}GSQ-RCO-IQ3_S-mtp.gguf"
SWIFT = f"{PREFIX}Swift-1.5-GSQ-RCO-IQ3_S-mtp.gguf"
UD_DW = f"{PREFIX}UD-DW-IQ3_S.gguf"
BUILDS = [LISTED, SWIFT, UD_DW]


def _cache_repo(tmp_path: Path, names: list[str]):
    """model an HF cache whose snapshot symlinks match the deletion scan's input."""
    repo_dir = tmp_path / "models--huihui-ai--Model-GGUF"
    snap = repo_dir / "snapshots" / "rev1"
    blobs = repo_dir / "blobs"
    snap.mkdir(parents = True)
    blobs.mkdir(parents = True)
    files = []
    for index, name in enumerate(names):
        blob = blobs / f"sha{index}"
        blob.write_bytes(b"x" * 64)
        link = snap / name
        link.parent.mkdir(parents = True, exist_ok = True)
        link.symlink_to(blob)
        files.append(
            SimpleNamespace(
                file_name = name,
                file_path = str(link),
                blob_path = str(blob),
                size_on_disk = 64,
            )
        )
    return SimpleNamespace(
        repo_id = "huihui-ai/Model-GGUF",
        repo_type = "model",
        repo_path = repo_dir,
        revisions = [SimpleNamespace(files = files, snapshot_path = str(snap))],
    ), snap


def test_only_a_different_build_leaves_the_key():
    keys = gguf_variant_keys_by_checkpoint(
        [*BUILDS, "QwQ-32B-BF16.gguf", "QwQ-32B.BF16.gguf", "model-Q6_K-00001-of-00002.gguf"]
    )
    assert keys[LISTED] == "IQ3_S"
    assert keys[SWIFT] == SWIFT[: -len(".gguf")]
    assert keys[UD_DW] == UD_DW[: -len(".gguf")]
    # alternate spellings and split shards belong to the same checkpoint.
    assert keys["QwQ-32B-BF16.gguf"] == keys["QwQ-32B.BF16.gguf"] == "BF16"
    assert keys["model-Q6_K-00001-of-00002.gguf"] == "Q6_K"


def test_the_listing_still_offers_one_build_per_quant(tmp_path):
    _repo, snapshot = _cache_repo(tmp_path, BUILDS)
    variants, _ = list_local_gguf_variants(str(snapshot))
    assert [(v.quant, v.filename) for v in variants] == [("IQ3_S", LISTED)]


def test_a_custom_folder_lists_every_build_at_one_quant(tmp_path):
    from routes.models import _resolve_quant_gguf
    from utils.models.model_config import _find_local_gguf_by_variant

    # NVFP4 ends each name, so it is the shared quant (#13926).
    folder = tmp_path / "esatapedico" / "Qwen3.8-27B-MTP-NVFP4-GGUF"
    folder.mkdir(parents = True)
    names = [f"Qwen3.8-27B-MTP-{build}-NVFP4.gguf" for build in ("HIGHEST", "LOW", "MID-HIGH_enru")]
    for name in names:
        (folder / name).write_bytes(b"x" * 64)
    variants, _ = list_local_gguf_variants(str(folder))
    listed = {v.quant: v.filename for v in variants}
    # the first build keeps the bare quant so existing pins still name the same file
    assert listed == {"NVFP4": names[0], **{name[: -len(".gguf")]: name for name in names[1:]}}
    for quant, filename in listed.items():
        assert Path(_find_local_gguf_by_variant(str(folder), quant)).name == filename
        assert Path(_resolve_quant_gguf(str(folder), quant, True)[0]).name == filename
    assert {v.display_label for v in variants} == {
        f"NVFP4 · {name[: -len('.gguf')]}" for name in names
    }


def test_each_custom_build_reads_context_from_its_own_file(tmp_path, monkeypatch):
    import asyncio

    from routes import models as models_route

    names = ["alpha-Q4_K_M.gguf", "beta-Q4_K_M.gguf"]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    contexts = {names[0]: 4096, names[1]: 8192}
    reads = []

    async def read_context(model, _is_local):
        source = Path(model)
        reads.append(source)
        return contexts.get(source.name, 1024)

    monkeypatch.setattr(models_route, "_read_native_context_length_bounded", read_context)
    response = asyncio.run(
        models_route.get_gguf_variants(
            repo_id = str(tmp_path),
            prefer_local_cache = True,
            hf_token = None,
            hf_token_header = None,
            current_subject = "test-user",
            via_api_key = False,
        )
    )

    assert {variant.filename: variant.context_length for variant in response.variants} == contexts
    assert set(reads) == {tmp_path, *(tmp_path / name for name in names)}


def test_direct_file_reads_context_from_the_chosen_file_only(tmp_path, monkeypatch):
    import asyncio

    from routes import models as models_route

    (tmp_path / "config.json").write_text("{}")
    names = ["alpha-Q4_K_M.gguf", "beta-Q4_K_M.gguf"]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    contexts = {names[0]: 4096, names[1]: 8192}
    reads = []

    async def read_context(model, _is_local):
        source = Path(model)
        reads.append(source)
        return contexts[source.name]

    monkeypatch.setattr(models_route, "_read_native_context_length_bounded", read_context)
    response = asyncio.run(
        models_route.get_gguf_variants(
            repo_id = str(tmp_path / names[0]),
            prefer_local_cache = True,
            hf_token = None,
            hf_token_header = None,
            current_subject = "test-user",
            via_api_key = False,
        )
    )

    # the loader opens a direct file whatever variant is named, so its same-quant sibling is not offered
    assert {variant.filename: variant.context_length for variant in response.variants} == {
        names[0]: contexts[names[0]]
    }
    assert tmp_path / names[1] not in set(reads)


def test_ready_sibling_keeps_its_context_when_the_other_build_is_partial(tmp_path, monkeypatch):
    import asyncio

    from routes import models as models_route

    partial = "alpha-Q4_K_M-00001-of-00002.gguf"
    ready = "beta-Q4_K_M.gguf"
    for name in (partial, ready):
        (tmp_path / name).write_bytes(b"x")
    contexts = {partial: 4096, ready: 8192}
    reads = []

    async def read_context(model, _is_local):
        source = Path(model)
        reads.append(source)
        return contexts.get(source.name, 1024)

    monkeypatch.setattr(models_route, "_read_native_context_length_bounded", read_context)
    response = asyncio.run(
        models_route.get_gguf_variants(
            repo_id = str(tmp_path),
            prefer_local_cache = True,
            hf_token = None,
            hf_token_header = None,
            current_subject = "test-user",
            via_api_key = False,
        )
    )

    rows = {variant.filename: variant for variant in response.variants}
    assert rows[partial].downloaded is False
    assert rows[ready].downloaded is True
    assert rows[ready].context_length == contexts[ready]
    assert set(reads) == {tmp_path, tmp_path / ready}


def test_default_build_matches_variantless_local_file_ranking(tmp_path):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response

    alpha = "alpha-Q4_K_M.gguf"
    beta = "beta-Q4_K_M-00001-of-00002.gguf"
    (tmp_path / alpha).write_bytes(b"x" * 100)
    (tmp_path / beta).write_bytes(b"x" * 60)
    (tmp_path / "beta-Q4_K_M-00002-of-00002.gguf").write_bytes(b"x" * 60)

    response = asyncio.run(get_gguf_variants_response(str(tmp_path), prefer_local_cache = True))

    assert response.default_variant == "Q4_K_M"


def test_default_build_matches_variantless_ranking_for_a_relative_folder(tmp_path, monkeypatch):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response

    folder = tmp_path / "custom"
    folder.mkdir()
    (folder / "alpha-Q4_K_M.gguf").write_bytes(b"x" * 100)
    (folder / "beta-Q4_K_M-00001-of-00002.gguf").write_bytes(b"x" * 60)
    (folder / "beta-Q4_K_M-00002-of-00002.gguf").write_bytes(b"x" * 60)
    monkeypatch.chdir(tmp_path)

    response = asyncio.run(get_gguf_variants_response("custom", prefer_local_cache = True))

    assert response.default_variant == "Q4_K_M"


def test_the_detected_build_does_not_leave_a_curated_default_scope(tmp_path):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response

    folder = tmp_path / "unsloth" / "LTX-2.5-GGUF"
    (folder / "distilled").mkdir(parents = True)
    (folder / "a-Q4_K_M.gguf").write_bytes(b"x" * 100)
    (folder / "b-Q4_K_M.gguf").write_bytes(b"x" * 90)
    (folder / "distilled" / "model-Q4_K_M.gguf").write_bytes(b"x" * 80)

    response = asyncio.run(get_gguf_variants_response(str(folder), prefer_local_cache = True))

    assert response.default_variant == "distilled/model-Q4_K_M"


def test_a_larger_sibling_build_does_not_override_the_preferred_default(tmp_path):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response

    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"x" * 50)
    (tmp_path / "alpha-F16.gguf").write_bytes(b"x" * 100)
    (tmp_path / "beta-F16.gguf").write_bytes(b"x" * 120)

    response = asyncio.run(get_gguf_variants_response(str(tmp_path), prefer_local_cache = True))

    assert response.default_variant == "Q4_K_M"


def test_a_direct_file_listing_offers_no_same_quant_sibling_build(tmp_path):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "alpha-Q4_K_M.gguf").write_bytes(b"x" * 100)
    (tmp_path / "beta-Q4_K_M.gguf").write_bytes(b"x" * 90)
    (tmp_path / "gamma-Q8_0.gguf").write_bytes(b"x" * 80)

    response = asyncio.run(
        get_gguf_variants_response(str(tmp_path / "alpha-Q4_K_M.gguf"), prefer_local_cache = True)
    )

    files = {v.filename for v in response.variants}
    assert "beta-Q4_K_M.gguf" not in files
    assert {"alpha-Q4_K_M.gguf", "gamma-Q8_0.gguf"} <= files


def test_a_direct_non_first_shard_lists_no_same_quant_sibling(tmp_path):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "alpha-Q4_K_M-00001-of-00002.gguf").write_bytes(b"x" * 60)
    (tmp_path / "alpha-Q4_K_M-00002-of-00002.gguf").write_bytes(b"x" * 60)
    (tmp_path / "beta-Q4_K_M.gguf").write_bytes(b"x" * 90)

    response = asyncio.run(
        get_gguf_variants_response(
            str(tmp_path / "alpha-Q4_K_M-00002-of-00002.gguf"), prefer_local_cache = True
        )
    )

    assert "beta-Q4_K_M.gguf" not in {v.filename for v in response.variants}


def test_a_bare_named_sibling_cannot_collide_with_the_legacy_quant_key(tmp_path):
    import asyncio

    from hub.services.models.gguf_variants import get_gguf_variants_response
    from routes.models import _delete_gguf_variant_files, _resolve_quant_gguf
    from utils.models.model_config import _find_local_gguf_by_variant

    names = [
        "0-model-Q4_K_M.gguf",
        "Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M-00002-of-00002.gguf",
    ]
    for index, name in enumerate(names, 1):
        (tmp_path / name).write_bytes(b"x" * (index * 16))

    variants, _ = list_local_gguf_variants(str(tmp_path))
    listed = {v.quant: (v.filename, v.size_bytes) for v in variants}
    sibling_key = names[1]
    assert listed == {"Q4_K_M": (names[0], 16), sibling_key: (names[1], 80)}
    assert Path(_find_local_gguf_by_variant(str(tmp_path), "Q4_K_M")).name == names[0]
    assert Path(_find_local_gguf_by_variant(str(tmp_path), sibling_key)).name == names[1]
    resolved, size = _resolve_quant_gguf(str(tmp_path), sibling_key, True)
    assert Path(resolved).name == names[1]
    assert size == 80
    response = asyncio.run(get_gguf_variants_response(str(tmp_path), prefer_local_cache = True))
    assert response.default_variant == sibling_key
    assert response.loadable_variants[:2] == [sibling_key, "Q4_K_M"]
    assert _delete_gguf_variant_files(tmp_path, sibling_key)[0] == 2
    assert (tmp_path / names[0]).exists()
    assert not (tmp_path / names[1]).exists()
    assert not (tmp_path / names[2]).exists()


def test_an_ordinary_models_prefixed_folder_is_not_an_hf_snapshot(tmp_path):
    folder = tmp_path / "models--custom-collections" / "ordinary-folder"
    folder.mkdir(parents = True)
    names = ["alpha-Q4_K_M.gguf", "beta-Q4_K_M.gguf"]
    for name in names:
        (folder / name).write_bytes(b"x")

    variants, _ = list_local_gguf_variants(str(folder))
    assert {variant.filename for variant in variants} == set(names)


def test_split_build_labels_leave_other_rows_alone(tmp_path):
    for rel in ("model-Q6_K.gguf", "other-Q6_K.gguf", "distilled/model-Q6_K.gguf", "m-Q8_0.gguf"):
        (tmp_path / rel).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / rel).write_bytes(b"x" * 64)
    labels = {v.filename: v.display_label for v in list_local_gguf_variants(str(tmp_path))[0]}
    assert labels == {
        "model-Q6_K.gguf": "Q6_K · model-Q6_K",
        "other-Q6_K.gguf": "Q6_K · other-Q6_K",
        # a directory already tells this checkpoint apart, and an unsplit quant needs no name
        "distilled/model-Q6_K.gguf": "Q6_K · distilled",
        "m-Q8_0.gguf": None,
    }

    # two builds in one quant folder cannot be distinguished by the folder alone
    quant_dir = tmp_path / "quant-dir" / "Q4_K_M"
    quant_dir.mkdir(parents = True)
    for name in ("a-Q4_K_M.gguf", "b-Q4_K_M.gguf"):
        (quant_dir / name).write_bytes(b"x" * 64)
    labels = {v.display_label for v in list_local_gguf_variants(str(quant_dir.parent))[0]}
    assert labels == {"Q4_K_M · Q4_K_M/a-Q4_K_M", "Q4_K_M · Q4_K_M/b-Q4_K_M"}


def test_quant_key_case_exposes_and_deletes_the_same_build(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils.gguf import group_gguf_variant_files
    from utils.models.model_config import _group_gguf_variant_files

    alpha = "alpha-Q4_K_M.gguf"
    beta = "beta-q4_k_m.gguf"
    repo, cache_snapshot = _cache_repo(tmp_path / "cache", [alpha, beta])

    variants, _ = list_local_gguf_variants(str(cache_snapshot))
    assert [(variant.quant, variant.filename) for variant in variants] == [("Q4_K_M", alpha)]
    hub_grouped = group_gguf_variant_files([(alpha, 64), (beta, 128)])
    inference_grouped = _group_gguf_variant_files([(alpha, "Q4_K_M", 64), (beta, "q4_k_m", 128)])
    assert inference_grouped == hub_grouped == {"Q4_K_M": (alpha, 64)}

    _delete_gguf_variant_from_repos(repo.repo_id, variants[0].quant, [repo], None, root = tmp_path)
    assert not (cache_snapshot / alpha).is_symlink()
    assert (cache_snapshot / beta).is_symlink()


def test_deleting_the_row_keeps_the_other_builds(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    repo, snap = _cache_repo(tmp_path, BUILDS)
    _delete_gguf_variant_from_repos(repo.repo_id, "IQ3_S", [repo], None, root = tmp_path)
    assert not (snap / LISTED).is_symlink()
    assert (snap / SWIFT).is_symlink()
    assert (snap / UD_DW).is_symlink()
    assert (repo.repo_path / "blobs" / "sha1").exists()


def test_copies_of_the_listed_build_still_go_with_it(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    repo, snap = _cache_repo(tmp_path, ["Model-Q4_K_M.gguf", "Model.Q4_K_M.gguf"])
    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snap / "Model-Q4_K_M.gguf").is_symlink()
    assert not (snap / "Model.Q4_K_M.gguf").is_symlink()


def _planted_revision(link: Path, blob: Path):
    entry = SimpleNamespace(file_name = link.name, file_path = str(link), blob_path = str(blob))
    return SimpleNamespace(files = [entry], snapshot_path = str(link.parent))


def _outside_the_cache(tmp_path: Path, name: str):
    """the user's own files, which no delete of a cached quant may touch."""
    outside = tmp_path / "home"
    (outside / "models").mkdir(parents = True)
    (outside / "empty").mkdir()
    thesis = outside / "thesis.txt"
    thesis.write_text("chapter 1")
    (outside / "thesis.txt.incomplete").write_text("chapter 2")
    (outside / "models" / name).write_bytes(b"x" * 64)
    return outside, thesis


def test_deleting_a_quant_leaves_files_outside_the_repo_folder(tmp_path):
    """sandboxed tool calls can write the hub cache, so the scan may name links that lead out of it."""
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    name = "Model-Q4_K_M.gguf"
    outside, thesis = _outside_the_cache(tmp_path, name)
    repo, snap = _cache_repo(tmp_path / "cache", [name])
    snapshots = snap.parent
    # another revision of the same file that points out of the cache, directly and through a linked folder.
    (snapshots / "rev2").mkdir()
    (snapshots / "rev2" / name).symlink_to(thesis)
    (repo.repo_path / "elsewhere").symlink_to(outside, target_is_directory = True)
    (snapshots / "rev3").mkdir()
    (snapshots / "rev3" / name).symlink_to(repo.repo_path / "elsewhere" / thesis.name)
    # a revision folder that is itself a link: its entries are another folder's own files.
    (snapshots / "rev4").symlink_to(outside / "models", target_is_directory = True)
    repo.revisions += [
        _planted_revision(snapshots / "rev2" / name, thesis),
        _planted_revision(snapshots / "rev3" / name, repo.repo_path / "elsewhere" / thesis.name),
        _planted_revision(snapshots / "rev4" / name, snapshots / "rev4" / name),
    ]

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path / "cache")
    # the repo's own copy and the planted links go; what they pointed at stays.
    assert not (snap / name).is_symlink()
    assert not (repo.repo_path / "blobs" / "sha0").exists()
    assert not (snapshots / "rev2" / name).is_symlink()
    assert thesis.read_text() == "chapter 1"
    assert (outside / "models" / name).exists()


def test_deleting_a_quant_leaves_files_behind_a_linked_blobs_folder(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    name = "Model-Q4_K_M.gguf"
    outside, thesis = _outside_the_cache(tmp_path, name)
    repo, snap = _cache_repo(tmp_path / "cache", [name])
    # ``blobs`` is a link, so the entry's blob is in the repo by name only.
    blobs = repo.repo_path / "blobs"
    (blobs / "sha0").unlink()
    blobs.rmdir()
    blobs.symlink_to(outside, target_is_directory = True)
    (snap / name).unlink()
    (snap / name).symlink_to(blobs / thesis.name)
    repo.revisions = [_planted_revision(snap / name, blobs / thesis.name)]

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path / "cache")
    assert not (snap / name).is_symlink()
    assert thesis.read_text() == "chapter 1"
    # its name is not one of the repo's blob hashes either, so no partial is looked up under it.
    assert (outside / "thesis.txt.incomplete").exists()


def test_deleting_a_quant_leaves_files_behind_a_linked_snapshots_folder(tmp_path):
    import pytest
    from fastapi import HTTPException
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    name = "Model-Q4_K_M.gguf"
    outside, _thesis = _outside_the_cache(tmp_path, name)
    repo_path = tmp_path / "models--huihui-ai--Model-GGUF"
    (repo_path / "blobs").mkdir(parents = True)
    # ``snapshots`` is a link, so its revisions are another folder's subfolders.
    (repo_path / "snapshots").symlink_to(outside, target_is_directory = True)
    entry = repo_path / "snapshots" / "models" / name
    repo = SimpleNamespace(
        repo_id = "huihui-ai/Model-GGUF",
        repo_type = "model",
        repo_path = repo_path,
        revisions = [_planted_revision(entry, entry)],
    )

    # nothing here is the repo's own, so there is nothing to delete.
    with pytest.raises(HTTPException) as refused:
        _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert refused.value.status_code == 404
    assert (outside / "models" / name).exists()
    assert (outside / "empty").is_dir()


def test_reclaiming_an_update_leaves_files_behind_a_linked_blobs_folder(monkeypatch, tmp_path):
    from hub.services.models import cache_inventory as CI
    from hub.services.models import deletion as D

    name = "Model-Q4_K_M.gguf"
    outside, thesis = _outside_the_cache(tmp_path, name)
    repo_path = tmp_path / "cache" / "models--org--Model-GGUF"
    link = repo_path / "snapshots" / ("a" * 40) / name
    link.parent.mkdir(parents = True)
    (repo_path / "blobs").symlink_to(outside, target_is_directory = True)
    link.symlink_to(repo_path / "blobs" / thesis.name)
    repo_info = SimpleNamespace(
        repo_id = "org/Model-GGUF",
        repo_type = "model",
        repo_path = repo_path,
        revisions = [_planted_revision(link, repo_path / "blobs" / thesis.name)],
    )
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)

    D.reclaim_replaced_gguf_variant(
        repo_info.repo_id, "Q4_K_M", frozenset({"NEWsha"}), hub_cache = tmp_path / "cache"
    )
    assert thesis.read_text() == "chapter 1"


def test_an_unnamed_checkpoint_is_not_a_wildcard_for_named_builds(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    names = ["Q4_K_M.gguf", "model-a-Q4_K_M.gguf", "model-b-Q4_K_M.gguf"]
    repo, snap = _cache_repo(tmp_path, names)
    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snap / names[0]).is_symlink()
    assert (snap / names[1]).is_symlink()
    assert (snap / names[2]).is_symlink()


def test_hidden_big_endian_file_cannot_take_the_visible_rows_key(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    for index, hidden in enumerate(("model-Q4_K_M-be.gguf", "0-F16-be-checkpoint-Q4_K_M.gguf")):
        root = tmp_path / str(index)
        visible = "model-Q4_K_M.gguf"
        repo, snap = _cache_repo(root, [hidden, visible])
        _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = root)
        assert (snap / hidden).is_symlink()
        assert not (snap / visible).is_symlink()


def _revisioned_repo(tmp_path: Path, names_by_revision):
    """treat the final HF cache snapshot as newest."""
    import os

    repo_dir = tmp_path / "models--org--Model-GGUF"
    blobs = repo_dir / "blobs"
    blobs.mkdir(parents = True)
    revisions = []
    for age, (revision_name, names) in enumerate(names_by_revision):
        snapshot = repo_dir / "snapshots" / revision_name
        snapshot.mkdir(parents = True)
        files = []
        for name in names:
            blob = blobs / f"{revision_name}-{name}"
            blob.write_bytes(b"x" * 64)
            link = snapshot / name
            link.symlink_to(blob)
            files.append(
                SimpleNamespace(
                    file_name = name,
                    file_path = str(link),
                    blob_path = str(blob),
                    size_on_disk = 64,
                )
            )
        os.utime(snapshot, (1_000_000 + age, 1_000_000 + age))
        revisions.append(SimpleNamespace(files = files, snapshot_path = str(snapshot)))
    return SimpleNamespace(
        repo_id = "org/Model-GGUF",
        repo_type = "model",
        repo_path = repo_dir,
        revisions = revisions,
    ), repo_dir / "snapshots"


def test_the_newest_snapshot_names_the_rows_build(tmp_path):
    from hub.services.models.companion_cleanup import (
        _remaining_main_gguf_variants,
        _variant_bytes,
    )
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    repo, snapshots = _revisioned_repo(
        tmp_path,
        (
            ("old", ["alpha-Q4_K_M.gguf", "beta-Q4_K_M.gguf", "zeta-Q4_K_M.gguf"]),
            ("new", ["beta-Q4_K_M.gguf", "gamma-Q4_K_M.gguf"]),
        ),
    )
    assert _variant_bytes(repo, "Q4_K_M") == 128
    assert _remaining_main_gguf_variants(repo, excluding = "Q4_K_M") == {
        "alpha-q4_k_m",
        "zeta-q4_k_m",
        "gamma-q4_k_m",
    }
    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snapshots / "new/beta-Q4_K_M.gguf").is_symlink()
    assert not (snapshots / "old/beta-Q4_K_M.gguf").is_symlink()
    assert (snapshots / "old/alpha-Q4_K_M.gguf").is_symlink()
    assert (snapshots / "old/zeta-Q4_K_M.gguf").is_symlink()
    assert (snapshots / "new/gamma-Q4_K_M.gguf").is_symlink()


def test_a_build_alone_in_an_older_snapshot_is_not_the_rows(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    repo, snapshots = _revisioned_repo(tmp_path, (("old", [SWIFT]), ("new", [LISTED])))
    _delete_gguf_variant_from_repos(repo.repo_id, "IQ3_S", [repo], None, root = tmp_path)
    assert not (snapshots / "new" / LISTED).is_symlink()
    assert (snapshots / "old" / SWIFT).is_symlink()


def test_an_incomplete_newer_build_does_not_replace_the_complete_rows_build(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils.gguf import select_gguf_cache_snapshot_for_repo_dir

    old = "old-Q4_K_M.gguf"
    partial = "new-Q4_K_M-00001-of-00002.gguf"
    repo, snapshots = _revisioned_repo(tmp_path, (("old", [old]), ("new", [partial])))

    selected = select_gguf_cache_snapshot_for_repo_dir(repo.repo_path)
    assert selected is not None and selected[3] == snapshots / "old"
    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snapshots / "old" / old).is_symlink()
    assert (snapshots / "new" / partial).is_symlink()


def test_a_hidden_only_newer_snapshot_does_not_replace_the_visible_rows_build(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    partial = "model-Q4_K_M-00001-of-00002.gguf"
    hidden = "model-Q4_K_M-be.gguf"
    repo, snapshots = _revisioned_repo(tmp_path, (("old", [partial]), ("new", [hidden])))

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snapshots / "old" / partial).is_symlink()
    assert (snapshots / "new" / hidden).is_symlink()


def test_each_rows_build_is_selected_independently_across_snapshots(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    alpha = "alpha-Q4_K_M-00001-of-00002.gguf"
    beta = "beta-Q4_K_M-00001-of-00002.gguf"
    repo, snapshots = _revisioned_repo(
        tmp_path,
        (("old", [alpha, "model-Q6_K.gguf"]), ("new", [beta])),
    )

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snapshots / "new" / beta).is_symlink()
    assert (snapshots / "old" / alpha).is_symlink()
    assert (snapshots / "old/model-Q6_K.gguf").is_symlink()


def test_readiness_ranking_selects_the_healthy_rows_build(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils import download_manifest
    from hub.utils.gguf_sources import cached_gguf_manifest_complete

    alpha = "alpha-Q4_K_M.gguf"
    beta = "beta-Q4_K_M.gguf"
    old_revision = "a" * 40
    new_revision = "b" * 40
    repo, snapshots = _revisioned_repo(tmp_path, ((old_revision, [alpha]), (new_revision, [beta])))
    assert download_manifest.write_manifest(
        "model",
        repo.repo_id,
        "Q4_K_M",
        [
            download_manifest.ExpectedFile(beta, 64),
            download_manifest.ExpectedFile("mmproj-F16.gguf", 128),
        ],
        hub_cache = tmp_path,
        commit_hash = new_revision,
        metadata_derived = True,
    )
    assert not cached_gguf_manifest_complete(repo.repo_id, "Q4_K_M", snapshots / new_revision)
    assert cached_gguf_manifest_complete(repo.repo_id, "Q4_K_M", snapshots / old_revision)

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snapshots / old_revision / alpha).is_symlink()
    assert (snapshots / new_revision / beta).is_symlink()


def test_case_folded_sibling_cannot_lend_completeness_to_the_listed_build(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    partial = "alpha-Q4_K_M-00001-of-00002.gguf"
    case_sibling = "beta-q4_k_m.gguf"
    selected = "gamma-Q4_K_M.gguf"
    repo, snapshots = _revisioned_repo(
        tmp_path,
        (("old", [selected]), ("new", [partial, case_sibling])),
    )

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)

    assert not (snapshots / "old" / selected).is_symlink()
    assert (snapshots / "new" / partial).is_symlink()
    assert (snapshots / "new" / case_sibling).is_symlink()


def test_scoped_source_path_selects_the_rows_build(tmp_path):
    from hub.services.models.companion_cleanup import _variant_bytes
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils.gguf_sources import cached_gguf_action_path

    alpha = "alpha-Q4_K_M.gguf"
    beta = "beta-Q4_K_M.gguf"
    repo, snapshots = _revisioned_repo(tmp_path, (("old", [alpha]), ("new", [beta])))
    beta_entry = repo.revisions[1].files[0]
    Path(beta_entry.blob_path).write_bytes(b"x" * 128)
    beta_entry.size_on_disk = 128
    preferred_path = str(snapshots / "old" / alpha)

    assert cached_gguf_action_path(repo.repo_id, "Q4_K_M", preferred_path = preferred_path) == str(
        repo.repo_path
    )
    assert _variant_bytes(repo, "Q4_K_M") == 128
    assert _variant_bytes(repo, "Q4_K_M", preferred_path) == 64
    _delete_gguf_variant_from_repos(
        repo.repo_id,
        "Q4_K_M",
        [repo],
        None,
        root = tmp_path,
        preferred_path = preferred_path,
    )
    assert not (snapshots / "old" / alpha).is_symlink()
    assert (snapshots / "new" / beta).is_symlink()


def test_scoped_source_path_keeps_repo_ancestor_for_shared_blob(tmp_path):
    from hub.utils.gguf_sources import cached_gguf_action_path

    repo_dir = tmp_path / "hub" / "models--org--Model-GGUF"
    source = repo_dir / "snapshots" / "rev" / "model-Q4_K_M.gguf"
    shared = tmp_path / "xet" / "blobs" / "shared"
    source.parent.mkdir(parents = True)
    shared.parent.mkdir(parents = True)
    shared.write_bytes(b"x")
    source.symlink_to(shared)

    assert cached_gguf_action_path("org/Model-GGUF", "Q4_K_M", preferred_path = str(source)) == str(
        repo_dir
    )


def test_deleting_selected_build_preserves_sibling_partial_state(tmp_path, monkeypatch):
    from hub.services.models import gguf_variants
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils import download_manifest
    from utils import hf_cache_settings

    alpha = "alpha-Q4_K_M.gguf"
    beta = "beta-Q4_K_M.gguf"
    repo, snapshots = _revisioned_repo(tmp_path, (("old", [alpha]), ("new", [beta])))
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path),
    )
    monkeypatch.setattr(gguf_variants, "_fetch_gguf_variant_requirements", lambda *a, **k: {})
    partial_hash = "f" * 64
    incomplete = repo.repo_path / "blobs" / f"{partial_hash}.incomplete"
    incomplete.write_bytes(b"partial")
    empty_beta_dir = snapshots / "new" / "Q4_K_M"
    empty_beta_dir.mkdir()
    assert download_manifest.write_manifest(
        "model",
        repo.repo_id,
        "Q4_K_M",
        [download_manifest.ExpectedFile(beta, 128, partial_hash)],
        hub_cache = tmp_path,
        commit_hash = "new",
        metadata_derived = True,
    )
    assert download_manifest.write_cancel_marker(
        "model", repo.repo_id, "Q4_K_M", "http", hub_cache = tmp_path
    )

    _delete_gguf_variant_from_repos(
        repo.repo_id,
        "Q4_K_M",
        [repo],
        None,
        root = tmp_path,
        preferred_path = str(snapshots / "old" / alpha),
    )

    assert not (snapshots / "old" / alpha).is_symlink()
    assert (snapshots / "new" / beta).is_symlink()
    assert incomplete.exists()
    assert empty_beta_dir.is_dir()
    assert (
        download_manifest.read_manifest("model", repo.repo_id, "Q4_K_M", hub_cache = tmp_path)
        is not None
    )
    assert download_manifest.has_cancel_marker("model", repo.repo_id, "Q4_K_M", hub_cache = tmp_path)


def test_deleting_quant_only_build_preserves_named_sibling_partial(tmp_path, monkeypatch):
    from hub.services.models import gguf_variants
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils import download_manifest
    from utils import hf_cache_settings

    selected = "Q4_K_M.gguf"
    sibling = "alpha-Q4_K_M.gguf"
    repo, snapshots = _revisioned_repo(tmp_path, (("healthy", [selected]),))
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path),
    )
    monkeypatch.setattr(gguf_variants, "_fetch_gguf_variant_requirements", lambda *a, **k: {})
    partial_hash = "f" * 64
    incomplete = repo.repo_path / "blobs" / f"{partial_hash}.incomplete"
    incomplete.write_bytes(b"partial")
    empty_sibling_dir = snapshots / "healthy" / "Q4_K_M"
    empty_sibling_dir.mkdir()
    assert download_manifest.write_manifest(
        "model",
        repo.repo_id,
        "Q4_K_M",
        [download_manifest.ExpectedFile(sibling, 128, partial_hash)],
        hub_cache = tmp_path,
        commit_hash = "healthy",
        metadata_derived = True,
    )
    assert download_manifest.write_cancel_marker(
        "model", repo.repo_id, "Q4_K_M", "http", hub_cache = tmp_path
    )

    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)

    assert not (snapshots / "healthy" / selected).is_symlink()
    assert incomplete.exists()
    assert empty_sibling_dir.is_dir()
    assert (
        download_manifest.read_manifest("model", repo.repo_id, "Q4_K_M", hub_cache = tmp_path)
        is not None
    )
    assert download_manifest.has_cancel_marker("model", repo.repo_id, "Q4_K_M", hub_cache = tmp_path)


def test_deleting_selected_build_preserves_unmanifested_sibling_partial(tmp_path, monkeypatch):
    from hub.services.models import gguf_variants
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils import download_manifest
    from utils import hf_cache_settings

    beta = "beta-Q4_K_M.gguf"
    repo, snapshots = _revisioned_repo(tmp_path, (("healthy", [beta]),))
    monkeypatch.setattr(
        hf_cache_settings,
        "get_hf_cache_paths",
        lambda: SimpleNamespace(hub_cache = tmp_path),
    )
    partial_hash = "f" * 64
    incomplete = repo.repo_path / "blobs" / f"{partial_hash}.incomplete"
    incomplete.write_bytes(b"partial")
    empty_sibling_dir = snapshots / "healthy" / "Q4_K_M"
    empty_sibling_dir.mkdir()
    assert download_manifest.write_cancel_marker(
        "model", repo.repo_id, "Q4_K_M", "http", hub_cache = tmp_path
    )
    monkeypatch.setattr(
        gguf_variants,
        "gguf_variant_blob_hashes",
        lambda _repo_id, candidate, *_args, **_kwargs: (
            frozenset({partial_hash}) if candidate == "Q4_K_M" else frozenset()
        ),
    )

    _delete_gguf_variant_from_repos(
        repo.repo_id,
        "Q4_K_M",
        [repo],
        None,
        root = tmp_path,
    )

    assert not (snapshots / "healthy" / beta).is_symlink()
    assert incomplete.exists()
    assert empty_sibling_dir.is_dir()
    assert download_manifest.has_cancel_marker("model", repo.repo_id, "Q4_K_M", hub_cache = tmp_path)


def test_delete_preview_counts_the_whole_audio_package(tmp_path):
    from core.inference.audio_cpp_models import FAMILIES
    from hub.services.models.companion_cleanup import (
        _remaining_main_gguf_variants,
        _variant_bytes,
    )

    package = next(
        variant for variant in FAMILIES["minimax_music3"].package if variant.key == "Q8_0"
    )
    repo, _snap = _cache_repo(tmp_path, list(package.files))
    assert _variant_bytes(repo, "Q8_0") == 64 * len(package.files)
    assert _remaining_main_gguf_variants(repo, excluding = "Q8_0") == set()


def test_the_delete_preview_counts_only_the_listed_build(tmp_path):
    from hub.services.models.companion_cleanup import (
        _remaining_main_gguf_variants,
        _variant_bytes,
    )

    repo, _snap = _cache_repo(tmp_path, BUILDS)
    assert _variant_bytes(repo, "IQ3_S") == 64
    # surviving builds retain their companions, so those bytes are not reclaimable.
    assert _remaining_main_gguf_variants(repo, excluding = "IQ3_S") == {
        SWIFT[: -len(".gguf")].lower(),
        UD_DW[: -len(".gguf")].lower(),
    }


def test_the_delete_preview_excludes_a_blob_retained_by_a_sibling_build(tmp_path):
    from hub.services.models.companion_cleanup import _variant_bytes
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    repo, snap = _cache_repo(tmp_path, [LISTED, SWIFT])
    shared_blob = repo.repo_path / "blobs" / "sha0"
    (snap / SWIFT).unlink()
    (snap / SWIFT).symlink_to(shared_blob)
    repo.revisions[0].files[1].blob_path = str(shared_blob)

    assert _variant_bytes(repo, "IQ3_S") == 0
    _delete_gguf_variant_from_repos(repo.repo_id, "IQ3_S", [repo], None, root = tmp_path)
    assert shared_blob.exists()


def test_deleting_from_a_local_folder_keeps_the_other_builds(tmp_path):
    from routes.models import _delete_gguf_variant_files

    for name in BUILDS:
        (tmp_path / name).write_bytes(b"x" * 64)
    assert _delete_gguf_variant_files(tmp_path, "IQ3_S")[0] == 1
    assert not (tmp_path / LISTED).exists()
    assert (tmp_path / SWIFT).exists()
    assert (tmp_path / UD_DW).exists()


def test_reclaiming_an_update_leaves_the_other_builds(monkeypatch, tmp_path):
    from hub.services.models import cache_inventory as CI
    from hub.services.models import deletion as D

    repo_path = tmp_path / "models--huihui-ai--Model-GGUF"
    snap = repo_path / "snapshots" / ("b" * 40)
    entries = []
    for name, sha in ((LISTED, "NEWsha"), (SWIFT, "SWIFTsha")):
        link = snap / name
        blob = repo_path / "blobs" / sha
        for path in (link, blob):
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(sha.encode())
        entries.append(SimpleNamespace(file_name = name, file_path = str(link), blob_path = str(blob)))
    repo_info = SimpleNamespace(
        repo_id = "huihui-ai/Model-GGUF",
        repo_type = "model",
        repo_path = repo_path,
        revisions = [SimpleNamespace(files = entries)],
    )
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)

    D.reclaim_replaced_gguf_variant(
        repo_info.repo_id, "IQ3_S", frozenset({"NEWsha"}), hub_cache = tmp_path
    )
    assert (snap / SWIFT).exists()
    assert (repo_path / "blobs" / "SWIFTsha").exists()


def test_reclaiming_an_update_keeps_a_build_alone_in_an_older_snapshot(monkeypatch, tmp_path):
    import os

    from hub.services.models import cache_inventory as CI
    from hub.services.models import deletion as D

    repo_path = tmp_path / "models--huihui-ai--Model-GGUF"
    revisions = []
    layout = (
        ("a" * 40, LISTED, "OLDsha"),
        ("c" * 40, SWIFT, "SWIFTsha"),
        ("b" * 40, LISTED, "NEWsha"),
    )
    for age, (rev, name, sha) in enumerate(layout):
        snap = repo_path / "snapshots" / rev
        link = snap / name
        blob = repo_path / "blobs" / sha
        for path in (link, blob):
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_bytes(sha.encode())
        os.utime(snap, (1_000_000 + age, 1_000_000 + age))
        revisions.append(
            SimpleNamespace(
                files = [SimpleNamespace(file_name = name, file_path = str(link), blob_path = str(blob))],
                snapshot_path = str(snap),
            )
        )
    repo_info = SimpleNamespace(
        repo_id = "huihui-ai/Model-GGUF",
        repo_type = "model",
        repo_path = repo_path,
        revisions = revisions,
    )
    monkeypatch.setattr(CI, "all_hf_cache_scans", lambda: [SimpleNamespace(repos = [repo_info])])
    monkeypatch.setattr(CI, "invalidate_hf_cache_scans", lambda: None)

    D.reclaim_replaced_gguf_variant(
        repo_info.repo_id, "IQ3_S", frozenset({"NEWsha"}), hub_cache = tmp_path
    )
    assert not (repo_path / "blobs" / "OLDsha").exists()
    assert (repo_path / "snapshots" / ("c" * 40) / SWIFT).exists()
    assert (repo_path / "blobs" / "SWIFTsha").exists()
    assert (repo_path / "blobs" / "NEWsha").exists()


def test_builds_under_quant_named_directories_stay_apart(tmp_path):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos

    keys = gguf_variant_keys_by_checkpoint(
        [
            "alpha-Q4_K_M/model.gguf",
            "beta-Q4_K_M/model.gguf",
            "Q6_K/model-Q6_K-00001-of-00002.gguf",
            "model-Q6_K/model-Q6_K-00001-of-00002.gguf",
        ]
    )
    assert keys["alpha-Q4_K_M/model.gguf"] == "Q4_K_M"
    assert keys["beta-Q4_K_M/model.gguf"] == "beta-Q4_K_M/model"
    # a directory repeating the file's own name is still a copy of the build.
    assert keys["model-Q6_K/model-Q6_K-00001-of-00002.gguf"] == "Q6_K"

    repo, snap = _cache_repo(tmp_path, ["alpha-Q4_K_M/model.gguf", "beta-Q4_K_M/model.gguf"])
    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert not (snap / "alpha-Q4_K_M/model.gguf").is_symlink()
    assert (snap / "beta-Q4_K_M/model.gguf").is_symlink()


def test_deleting_a_bare_quant_never_takes_the_tagged_build(tmp_path):
    from hub.services.models.deletion import (
        _delete_gguf_variant_from_repos,
        _variant_keys_to_delete,
    )

    paired = "Q4_K_M-Paired/model-Q4_K_M-Paired"
    repo, snapshot = _cache_repo(tmp_path, [f"{paired}.gguf", "Q8_0/model-Q8_0.gguf"])
    assert _variant_keys_to_delete(repo, "Q4_K_M") == {"q4_k_m"}

    _delete_gguf_variant_from_repos(repo.repo_id, paired, [repo], None, root = tmp_path)
    assert [entry.name for entry in snapshot.iterdir()] == ["Q8_0"]


def test_deleting_a_root_build_without_a_record_keeps_a_sibling_partial(tmp_path, monkeypatch):
    from hub.services.models.deletion import _delete_gguf_variant_from_repos
    from hub.utils import download_manifest
    from utils import hf_cache_settings

    paths = SimpleNamespace(hub_cache = tmp_path)
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: paths)
    repo, snapshot = _cache_repo(tmp_path, ["Q4_K_M.gguf"])
    (snapshot / "Q4_K_M").mkdir()
    key = ("model", repo.repo_id, "Q4_K_M")
    assert download_manifest.write_cancel_marker(*key, "http", hub_cache = tmp_path)
    _delete_gguf_variant_from_repos(repo.repo_id, "Q4_K_M", [repo], None, root = tmp_path)
    assert (snapshot / "Q4_K_M").is_dir()
    assert download_manifest.has_cancel_marker(*key, hub_cache = tmp_path)


def test_an_empty_tagged_folder_is_not_the_bare_quant(tmp_path):
    from hub.utils.gguf import list_empty_gguf_variant_dirs

    _repo, snapshot = _cache_repo(tmp_path, ["Q8_0-X/m-Q8_0-X.gguf"])
    for name in ("Q4_K_M-Paired", "Q8_0"):
        (snapshot / name).mkdir()
    assert list_empty_gguf_variant_dirs("huihui-ai/Model-GGUF", root = tmp_path) == {"Q8_0"}


def test_a_tagged_build_loaded_by_its_bare_name_is_not_deleted(tmp_path):
    from hub.services.models.deletion import _loaded_repo_variant_blocks_delete

    def blocks(loaded_folder):
        path = f"/cache/snapshots/rev/{loaded_folder}/m-{loaded_folder.split('/')[-1]}.gguf"
        return _loaded_repo_variant_blocks_delete(
            "org/repo", "org/repo", "Q4_K_M-Paired/m-Q4_K_M-Paired", "Q4_K_M", path
        )

    assert blocks("Q4_K_M-Paired")
    assert not blocks("Q4_K_M")
    assert not blocks("distilled/Q4_K_M-Paired")

    paired = "Q4_K_M-Paired/m-Q4_K_M-Paired"
    folder = tmp_path / "models"
    loaded = {"Q4_K_M": False, "Q4_K_M-Paired": True}
    for name, blocked in loaded.items():
        file = str(folder / name / f"m-{name}.gguf")
        args = (str(folder), str(folder), paired, "Q4_K_M", file)
        assert _loaded_repo_variant_blocks_delete(*args) == blocked

    repo, snapshot = _cache_repo(tmp_path, [f"{paired}.gguf"])
    folder_link, file_link = tmp_path / "current", tmp_path / "m-Q4_K_M.gguf"
    try:
        folder_link.symlink_to(snapshot, target_is_directory = True)
        file_link.symlink_to(snapshot / f"{paired}.gguf")
    except OSError:
        return
    for file in (folder_link / f"{paired}.gguf", file_link):
        assert _loaded_repo_variant_blocks_delete(
            repo.repo_id, repo.repo_id, paired, "Q4_K_M", str(file)
        )
