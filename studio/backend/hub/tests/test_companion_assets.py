# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hub.services.models import cache_inventory, companion_cleanup, deletion
from hub.utils import companion_assets
from hub.utils.gguf import gguf_variant_key

GGUF_REPO = "unsloth/FLUX.2-klein-4B-GGUF"
BASE_REPO = "black-forest-labs/FLUX.2-klein-4B"
Q2_K_BYTES = 1_827_807_808
Q4_K_M_BYTES = 2_604_311_104
COMPANION_BYTES = 8_229_021_460


@pytest.fixture(autouse = True)
def _isolated_state_root(monkeypatch, tmp_path):
    """Companion links live under the app cache root; keep each test to its own."""
    monkeypatch.setattr("utils.paths.storage_roots.cache_root", lambda: tmp_path / "app-cache")


def _file(
    name: str,
    size: int,
    *,
    snapshot: str = "/cache/snap",
):
    return SimpleNamespace(
        file_name = name.rsplit("/", 1)[-1],
        file_path = f"{snapshot}/{name}",
        blob_path = f"/cache/blobs/{name.replace('/', '_')}",
        size_on_disk = size,
    )


def _repo(
    repo_id: str,
    files,
    *,
    cache: str = "/cache",
):
    snapshot = f"{cache}/models--{repo_id.replace('/', '--')}/snapshots/rev1"
    return SimpleNamespace(
        repo_id = repo_id,
        repo_type = "model",
        repo_path = f"{cache}/models--{repo_id.replace('/', '--')}",
        revisions = [
            SimpleNamespace(
                commit_hash = "rev1",
                snapshot_path = snapshot,
                files = [_file(name, size, snapshot = snapshot) for name, size in files],
            )
        ],
    )


def _gguf_repo(*quants):
    return _repo(GGUF_REPO, [(f"flux-2-klein-4b-{q}.gguf", size) for q, size in quants])


def _base_repo(repo_id: str = BASE_REPO):
    return _repo(
        repo_id,
        [
            ("model_index.json", 460),
            ("text_encoder/model-00001-of-00002.safetensors", COMPANION_BYTES - 1_000_000),
            ("vae/diffusion_pytorch_model.safetensors", 900_000),
            ("tokenizer/tokenizer.json", 99_540),
        ],
    )


def _install(monkeypatch, *repos):
    scans = [SimpleNamespace(repos = list(repos))]
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: scans)
    monkeypatch.setattr(companion_cleanup.cache_inventory, "all_hf_cache_scans", lambda: scans)
    return scans


def test_two_quants_of_one_family_resolve_to_a_single_companion_base():
    scans = [SimpleNamespace(repos = [_gguf_repo(("Q2_K", Q2_K_BYTES), ("Q4_K_M", Q4_K_M_BYTES))])]
    required = companion_assets.required_companion_bases(scans)
    assert BASE_REPO.lower() in required
    assert required[BASE_REPO.lower()] == {GGUF_REPO}


def test_deleting_one_of_two_quants_retains_the_companions(monkeypatch):
    _install(monkeypatch, _gguf_repo(("Q2_K", Q2_K_BYTES), ("Q4_K_M", Q4_K_M_BYTES)), _base_repo())
    impact = asyncio.run(companion_cleanup.delete_impact_response(GGUF_REPO, "Q2_K"))
    assert impact["reclaimed_bytes"] == Q2_K_BYTES
    retained = impact["retained_companions"]
    assert [r["repo_id"] for r in retained] == [BASE_REPO]
    assert retained[0]["size_bytes"] == COMPANION_BYTES
    assert retained[0]["needed_by"] == [GGUF_REPO]
    assert impact["freeable_companions"] == []


def test_deleting_the_last_quant_reports_the_companions_as_freeable(monkeypatch):
    _install(monkeypatch, _gguf_repo(("Q4_K_M", Q4_K_M_BYTES)), _base_repo())
    impact = asyncio.run(companion_cleanup.delete_impact_response(GGUF_REPO, "Q4_K_M"))
    assert impact["reclaimed_bytes"] == Q4_K_M_BYTES
    assert impact["retained_companions"] == []
    freeable = impact["freeable_companions"]
    assert [f["repo_id"] for f in freeable] == [BASE_REPO]
    assert freeable[0]["size_bytes"] == COMPANION_BYTES
    assert freeable[0]["needed_by"] == []


def test_whole_repo_delete_reclaims_every_quant(monkeypatch):
    _install(monkeypatch, _gguf_repo(("Q2_K", Q2_K_BYTES), ("Q4_K_M", Q4_K_M_BYTES)), _base_repo())
    impact = asyncio.run(companion_cleanup.delete_impact_response(GGUF_REPO))
    assert impact["reclaimed_bytes"] == Q2_K_BYTES + Q4_K_M_BYTES
    assert [f["repo_id"] for f in impact["freeable_companions"]] == [BASE_REPO]


def test_shared_base_cannot_be_deleted_while_a_quant_is_installed(monkeypatch):
    _install(monkeypatch, _gguf_repo(("Q2_K", Q2_K_BYTES), ("Q4_K_M", Q4_K_M_BYTES)), _base_repo())
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deletion.delete_cached_model_response(BASE_REPO))
    assert excinfo.value.status_code == 400
    assert GGUF_REPO in excinfo.value.detail
    assert "Delete those models first" in excinfo.value.detail


def test_shared_base_delete_is_still_blocked_by_a_single_remaining_quant(monkeypatch):
    _install(monkeypatch, _gguf_repo(("Q4_K_M", Q4_K_M_BYTES)), _base_repo())
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deletion.delete_cached_model_response(BASE_REPO))
    assert excinfo.value.status_code == 400


def test_shared_base_delete_is_blocked_through_the_ungated_mirror_identity(monkeypatch):
    """Mirror and upstream ids name one base, so either delete must be refused."""
    gguf = _repo("unsloth/FLUX.1-schnell-GGUF", [("flux1-schnell-Q4_K_M.gguf", Q4_K_M_BYTES)])
    _install(
        monkeypatch,
        gguf,
        _base_repo("unsloth/FLUX.1-schnell"),
        _base_repo("black-forest-labs/FLUX.1-schnell"),
    )
    for identity in ("unsloth/FLUX.1-schnell", "black-forest-labs/FLUX.1-schnell"):
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(deletion.delete_cached_model_response(identity))
        assert excinfo.value.status_code == 400, identity


def test_a_base_reached_only_through_a_card_tag_is_still_protected(monkeypatch):
    gguf = _repo("unsloth/FLUX.2-klein-9B-GGUF", [("flux-2-klein-9b-Q4_K_M.gguf", Q4_K_M_BYTES)])
    other_base = "black-forest-labs/FLUX.2-klein-9B"
    _install(monkeypatch, gguf, _base_repo(other_base))
    assert companion_cleanup.companion_dependents(other_base) == ["unsloth/FLUX.2-klein-9B-GGUF"]
    companion_assets.record_companion_link("unsloth/FLUX.2-klein-9B-GGUF", other_base)
    assert companion_cleanup.companion_dependents(other_base) == ["unsloth/FLUX.2-klein-9B-GGUF"]
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deletion.delete_cached_model_response(other_base))
    assert excinfo.value.status_code == 400


def test_a_link_for_an_uninstalled_checkpoint_does_not_protect_anything(monkeypatch):
    companion_assets.record_companion_link(GGUF_REPO, BASE_REPO)
    _install(monkeypatch, _base_repo())
    assert companion_cleanup.companion_dependents(BASE_REPO) == []


def test_delete_of_a_companion_base_fails_closed_when_the_cache_cannot_be_read(monkeypatch):
    def _boom():
        raise OSError("cache unreadable")

    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", _boom)
    monkeypatch.setattr(companion_cleanup.cache_inventory, "all_hf_cache_scans", _boom)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deletion.delete_cached_model_response(BASE_REPO))
    assert excinfo.value.status_code == 503


def test_the_guard_leaves_ordinary_repos_alone(monkeypatch):
    """Chat GGUFs that image checkpoints borrow as encoders count as companion bases."""
    assert not companion_assets.is_companion_base("unsloth/Qwen3-14B-GGUF")
    assert companion_assets.is_companion_base(BASE_REPO)
    for borrowed in ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "unsloth/Qwen3-8B-GGUF"):
        assert companion_assets.is_companion_base(borrowed), borrowed


def test_orphan_listing_is_empty_while_a_quant_is_installed(monkeypatch):
    _install(monkeypatch, _gguf_repo(("Q4_K_M", Q4_K_M_BYTES)), _base_repo())
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    assert result["companions"] == []
    assert result["total_bytes"] == 0


def test_orphan_listing_reports_the_stranded_companions_once_the_quants_are_gone(monkeypatch):
    _install(monkeypatch, _base_repo())
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    assert [c["repo_id"] for c in result["companions"]] == [BASE_REPO]
    assert result["total_bytes"] == COMPANION_BYTES
    assert result["companions"][0]["cache_path"] == str(
        Path("/cache/models--black-forest-labs--FLUX.2-klein-4B")
    )


def test_orphan_listing_never_offers_a_repo_that_holds_a_checkpoint(monkeypatch):
    base = _base_repo()
    base.revisions[0].files.append(
        _file("flux-2-klein-4b-Q4_K_M.gguf", Q4_K_M_BYTES, snapshot = base.revisions[0].snapshot_path)
    )
    _install(monkeypatch, base)
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_orphan_listing_never_offers_an_unrecognised_repo(monkeypatch):
    stranger = _repo("someone/private-weights", [("model.safetensors", 1_000)])
    companion_assets.record_companion_link(GGUF_REPO, "someone/private-weights")
    _install(monkeypatch, stranger)
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_a_repo_is_never_recorded_as_its_own_companion(monkeypatch):
    assert companion_assets.record_companion_link(BASE_REPO, BASE_REPO) is False
    assert companion_assets.record_companion_link(BASE_REPO, BASE_REPO.upper()) is False
    assert companion_assets.read_companion_links() == {}
    _install(monkeypatch, _base_repo())
    assert companion_cleanup.companion_dependents(BASE_REPO) == []
    assert [
        c["repo_id"]
        for c in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    ] == [BASE_REPO]


def test_orphan_listing_never_offers_a_base_installed_as_a_full_pipeline(monkeypatch):
    """A companion fetch skips the denoiser folder; a full pipeline pick includes it."""
    base = _base_repo()
    base.revisions[0].files.append(
        _file(
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            7_000_000_000,
            snapshot = base.revisions[0].snapshot_path,
        )
    )
    _install(monkeypatch, base)
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_recording_a_link_keeps_the_ones_already_there():
    assert companion_assets.record_companion_link(GGUF_REPO, BASE_REPO) is True
    assert (
        companion_assets.record_companion_link(
            "unsloth/FLUX.2-klein-9B-GGUF", "black-forest-labs/FLUX.2-klein-9B"
        )
        is True
    )
    links = companion_assets.read_companion_links()
    assert links[GGUF_REPO.lower()] == [BASE_REPO]
    assert links["unsloth/flux.2-klein-9b-gguf"] == ["black-forest-labs/FLUX.2-klein-9B"]
    assert companion_assets.record_companion_link(GGUF_REPO, BASE_REPO) is False
    assert companion_assets.read_companion_links()[GGUF_REPO.lower()] == [BASE_REPO]


def test_orphan_listing_reports_one_row_per_cache(monkeypatch):
    first = _base_repo()
    second = _repo(
        BASE_REPO,
        [("model_index.json", 460), ("vae/diffusion_pytorch_model.safetensors", 900_000)],
        cache = "/other-cache",
    )
    _install(monkeypatch, first, second)
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    assert [c["cache_path"] for c in result["companions"]] == [
        str(Path("/cache/models--black-forest-labs--FLUX.2-klein-4B")),
        str(Path("/other-cache/models--black-forest-labs--FLUX.2-klein-4B")),
    ]
    assert [c["size_bytes"] for c in result["companions"]] == [COMPANION_BYTES, 900_460]
    assert result["total_bytes"] == COMPANION_BYTES + 900_460


def test_a_cached_mirror_and_its_upstream_do_not_pin_each_other(monkeypatch):
    _install(
        monkeypatch,
        _base_repo("unsloth/FLUX.1-schnell"),
        _base_repo("black-forest-labs/FLUX.1-schnell"),
    )
    assert companion_cleanup.companion_dependents("unsloth/FLUX.1-schnell") == []
    assert companion_cleanup.companion_dependents("black-forest-labs/FLUX.1-schnell") == []
    offered = [
        c["repo_id"]
        for c in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    ]
    assert offered == ["black-forest-labs/FLUX.1-schnell", "unsloth/FLUX.1-schnell"]


def test_the_link_trim_keeps_the_newest_not_the_alphabetically_last(monkeypatch):
    """Link cap drops oldest by insertion order; sort_keys would evict the alphabetically smallest."""
    monkeypatch.setattr(companion_assets, "_MAX_LINKS", 3)
    for name in ("unsloth/zz-GGUF", "unsloth/mm-GGUF", "unsloth/aa-GGUF"):
        assert companion_assets.record_companion_link(name, BASE_REPO) is True
    assert list(companion_assets.read_companion_links()) == [
        "unsloth/zz-gguf",
        "unsloth/mm-gguf",
        "unsloth/aa-gguf",
    ]
    assert companion_assets.record_companion_link("unsloth/nn-GGUF", BASE_REPO) is True
    assert list(companion_assets.read_companion_links()) == [
        "unsloth/mm-gguf",
        "unsloth/aa-gguf",
        "unsloth/nn-gguf",
    ]


def test_recording_a_second_base_refreshes_the_checkpoints_recency(monkeypatch):
    monkeypatch.setattr(companion_assets, "_MAX_LINKS", 2)
    assert companion_assets.record_companion_link("unsloth/first-GGUF", BASE_REPO) is True
    assert companion_assets.record_companion_link("unsloth/second-GGUF", BASE_REPO) is True
    assert companion_assets.record_companion_link("unsloth/first-GGUF", "unsloth/other-base") is (
        True
    )
    assert list(companion_assets.read_companion_links()) == [
        "unsloth/second-gguf",
        "unsloth/first-gguf",
    ]
    assert companion_assets.read_companion_links()["unsloth/first-gguf"] == [
        BASE_REPO,
        "unsloth/other-base",
    ]
    assert companion_assets.record_companion_link("unsloth/third-GGUF", BASE_REPO) is True
    assert list(companion_assets.read_companion_links()) == [
        "unsloth/first-gguf",
        "unsloth/third-gguf",
    ]


def test_freeable_companions_only_names_bases_free_up_space_can_offer(monkeypatch):
    link_only = "some-vendor/private-encoder"
    companion_assets.record_companion_link(GGUF_REPO, link_only)
    _install(
        monkeypatch,
        _gguf_repo(("Q2_K", Q2_K_BYTES)),
        _repo(link_only, [("model_index.json", 460)]),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(GGUF_REPO))
    assert [c["repo_id"] for c in impact["freeable_companions"]] == []
    assert companion_assets.is_companion_base(link_only) is True
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert [c["repo_id"] for c in offered] == []


def test_reusing_an_existing_link_still_refreshes_its_recency(monkeypatch):
    monkeypatch.setattr(companion_assets, "_MAX_LINKS", 2)
    assert companion_assets.record_companion_link("unsloth/old-GGUF", BASE_REPO) is True
    assert companion_assets.record_companion_link("unsloth/new-GGUF", BASE_REPO) is True
    assert companion_assets.record_companion_link("unsloth/old-GGUF", BASE_REPO) is False
    assert companion_assets.read_companion_links()["unsloth/old-gguf"] == [BASE_REPO]
    assert companion_assets.record_companion_link("unsloth/third-GGUF", BASE_REPO) is True
    assert list(companion_assets.read_companion_links()) == [
        "unsloth/old-gguf",
        "unsloth/third-gguf",
    ]


def test_a_cached_community_repack_is_a_companion_identity_too(monkeypatch):
    from core.inference.diffusion_families import legacy_source_repo

    repack, mirror = _synthetic_legacy_row(monkeypatch)
    assert legacy_source_repo(mirror) == repack
    companion_assets.record_companion_link(GGUF_REPO, mirror)
    _install(
        monkeypatch,
        _gguf_repo(("Q2_K", Q2_K_BYTES)),
        _repo(repack, [("model_index.json", 460)]),
    )
    required = companion_assets.required_companion_bases(cache_inventory.all_hf_cache_scans())
    assert GGUF_REPO in required.get(repack.lower(), set())
    assert companion_cleanup.companion_dependents(repack) == [GGUF_REPO]
    assert companion_assets.is_companion_base(repack) is True


def test_a_native_component_repo_is_offered_once_nothing_needs_it(monkeypatch):
    from core.inference.diffusion_families import sd_cpp_companion_only_repo_ids

    component = next(iter(sorted(sd_cpp_companion_only_repo_ids())))
    assert component in companion_assets.known_companion_base_ids()
    _install(monkeypatch, _repo(component, [("vae.safetensors", 900_000)]))
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert [c["repo_id"].lower() for c in offered] == [component]


def test_a_chat_model_borrowed_as_an_encoder_is_never_offered(monkeypatch):
    borrowed = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"
    _install(monkeypatch, _repo(borrowed, [("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", 4_000_000)]))
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert offered == []


def test_a_family_named_only_by_the_cached_filename_still_pins_its_base(monkeypatch):
    _install(
        monkeypatch,
        _repo("some-owner/custom", [("FLUX.2-klein-4B-Q4_K_M.gguf", 2_000_000)]),
        _base_repo(),
    )
    required = companion_assets.required_companion_bases(cache_inventory.all_hf_cache_scans())
    assert "some-owner/custom" in required.get(BASE_REPO.lower(), set())
    assert companion_cleanup.companion_dependents(BASE_REPO) == ["some-owner/custom"]
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_one_full_copy_does_not_hide_an_orphaned_copy_in_another_cache(monkeypatch):
    full = _repo(
        BASE_REPO,
        [("transformer/diffusion_pytorch_model.safetensors", 5_000_000)],
        cache = "/full-cache",
    )
    orphan = _repo(BASE_REPO, [("vae/diffusion_pytorch_model.safetensors", 900_000)])
    _install(monkeypatch, full, orphan)
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert [c["cache_path"] for c in offered] == [
        str(Path("/cache/models--black-forest-labs--FLUX.2-klein-4B"))
    ]


def test_a_preexisting_native_gguf_still_protects_its_encoder(monkeypatch):
    """No link is recorded, so the derived fallback alone must protect the encoder."""
    from core.inference.diffusion_families import (
        detect_family_for_pick,
        sd_cpp_text_encoders_for,
    )

    gguf = "Qwen-Image-Q4_K_M.gguf"
    fam = detect_family_for_pick("some-owner/custom", gguf)
    assert fam is not None and fam.sd_cpp_vae, "pick a family with a native VAE for this test"
    vae_repo = fam.sd_cpp_vae[0]
    encoder_repo = sd_cpp_text_encoders_for(fam, "some-owner/custom", gguf)[0][0]

    _install(
        monkeypatch,
        _repo("some-owner/custom", [(gguf, 2_000_000)]),
        _repo(vae_repo, [("vae.safetensors", 300_000)]),
        _repo(encoder_repo, [("encoder.gguf", 900_000)]),
    )
    required = companion_assets.required_companion_bases(cache_inventory.all_hf_cache_scans())
    assert "some-owner/custom" in required.get(vae_repo.lower(), set())
    assert "some-owner/custom" in required.get(encoder_repo.lower(), set())
    offered = [
        c["repo_id"]
        for c in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    ]
    assert vae_repo not in offered and encoder_repo not in offered


def test_deleting_the_companion_quant_itself_runs_the_guard(monkeypatch):
    from hub.services.models import deletion

    encoder_repo = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"
    _install(
        monkeypatch,
        _repo("some-owner/qwen-image", [("Qwen-Image-Q4_K_M.gguf", 9_000_000)]),
        _repo(
            encoder_repo,
            [
                ("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", 4_000_000),
                ("Qwen2.5-VL-7B-Instruct-Q8_0.gguf", 8_000_000),
            ],
        ),
    )
    assert deletion._variant_is_a_required_companion_asset(encoder_repo, "Q4_K_M") is True
    assert deletion._variant_is_a_required_companion_asset(encoder_repo, "Q8_0") is False
    assert deletion._variant_is_a_required_companion_asset("some-owner/unrelated", "Q4_K_M") is (
        False
    )
    assert companion_cleanup.companion_dependents(encoder_repo) == ["some-owner/qwen-image"]


def test_a_gguf_in_a_subdirectory_still_pins_its_base(monkeypatch):
    """CachedFileInfo.file_name is the basename only; the family is in the directory part."""
    _install(
        monkeypatch,
        _repo("some-owner/custom", [("FLUX.2-klein-4B/model-Q4_K_M.gguf", 2_000_000)]),
        _base_repo(),
    )
    required = companion_assets.required_companion_bases(cache_inventory.all_hf_cache_scans())
    assert "some-owner/custom" in required.get(BASE_REPO.lower(), set())
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


_EXAMPLE_ENCODER = "unsloth/FLUX.2-dev-example-encoder"
_EXAMPLE_VAE = "unsloth/FLUX.2-dev-example-vae"
_EXAMPLE_REPACK = "some-org/FLUX.2-dev-example-repack"


def _synthetic_legacy_row(
    monkeypatch,
    mirror = "unsloth/example-repack-mirror",
    repack = "some-org/example-repack",
):
    from core.inference import diffusion_families
    monkeypatch.setitem(diffusion_families._SD_CPP_LEGACY_SOURCES, mirror.lower(), repack)
    return repack, mirror


def _synthetic_flux2_dev_components(monkeypatch):
    import dataclasses

    from core.inference import diffusion_families

    families = tuple(
        dataclasses.replace(
            fam,
            sd_cpp_vae = (_EXAMPLE_VAE, "vae.safetensors"),
            sd_cpp_text_encoders = ((_EXAMPLE_ENCODER, "mistral.safetensors", "llm"),),
        )
        if fam.name == "flux.2-dev"
        else fam
        for fam in diffusion_families._FAMILIES
    )
    monkeypatch.setattr(diffusion_families, "_FAMILIES", families)
    companions = diffusion_families.sd_cpp_companion_only_repo_ids()
    assert {_EXAMPLE_ENCODER.lower(), _EXAMPLE_VAE.lower()} <= companions


def test_orphaned_native_components_do_not_hold_each_other_on_disk(monkeypatch):
    _synthetic_flux2_dev_components(monkeypatch)
    encoder, vae = _EXAMPLE_ENCODER, _EXAMPLE_VAE
    _install(
        monkeypatch,
        _repo(encoder, [("mistral.safetensors", 9_000)]),
        _repo(vae, [("vae.safetensors", 300_000)]),
    )
    assert companion_cleanup.companion_dependents(vae) == []
    offered = {
        c["repo_id"]
        for c in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    }
    assert offered == {encoder, vae}


def test_a_component_repo_holding_a_checkpoint_is_still_a_checkpoint(monkeypatch):
    _synthetic_flux2_dev_components(monkeypatch)
    encoder, vae = _EXAMPLE_ENCODER, _EXAMPLE_VAE
    _install(
        monkeypatch,
        _repo(encoder, [("flux2-dev-Q4_K_M.gguf", 8_000_000)]),
        _repo(vae, [("vae.safetensors", 300_000)]),
    )
    assert companion_cleanup.companion_dependents(vae) == [encoder]


def test_a_vae_only_prequant_fetch_is_not_a_dependent(monkeypatch):
    """#11825: a VAE-only fetch from a prequant repo must not pin the base."""
    gguf = "unsloth/Qwen-Image-2.1-GGUF"
    prequant = "unsloth/Qwen-Image-2.1-FP8"
    base = "Qwen/Qwen-Image-2.1"
    _install(
        monkeypatch,
        _repo(gguf, [("qwen-image-2.1-Q4_K_M.gguf", 4_199_565_024)]),
        _repo(prequant, [("vae/qwen_image_2.1_vae_bf16.safetensors", 680_000_000)]),
        _base_repo(base),
    )
    assert companion_cleanup.companion_dependents(base) == [gguf]
    assert companion_cleanup.companion_dependents(base, ignore_repo_ids = [gguf]) == []
    impact = asyncio.run(companion_cleanup.delete_impact_response(base))
    assert impact["blocked_by"] == [gguf]


@pytest.mark.parametrize(
    "denoiser", ["Qwen-Image-2.1-FP8.safetensors", "Qwen-Image-2.1-INT8-ConvRot.safetensors"]
)
def test_a_speed_loaded_base_and_its_hosted_checkpoint_are_one_install(monkeypatch, denoiser):
    prequant = "unsloth/Qwen-Image-2.1-FP8"
    base = "Qwen/Qwen-Image-2.1"
    _install(
        monkeypatch,
        _repo(
            prequant,
            [
                (denoiser, 7_120_000_000),
                ("vae/qwen_image_2.1_vae_bf16.safetensors", 680_000_000),
            ],
        ),
        _base_repo(base),
    )
    assert companion_cleanup.companion_dependents(base, ignore_repo_ids = [base]) == []
    assert companion_cleanup.companion_dependents(prequant) == [base]
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert offered == []
    impact = asyncio.run(companion_cleanup.delete_impact_response(base))
    assert impact["blocked_by"] == [] and impact["freeable_companions"] == []
    assert [row["repo_id"] for row in impact["own_parts"]] == [prequant]


def test_an_unknown_weight_in_a_hosted_repo_still_pins_the_base(monkeypatch):
    prequant = "unsloth/Qwen-Image-2.1-FP8"
    base = "Qwen/Qwen-Image-2.1"
    _install(
        monkeypatch,
        _repo(prequant, [("my-own.safetensors", 7_120_000_000)]),
        _base_repo(base),
    )
    assert companion_cleanup.companion_dependents(base, ignore_repo_ids = [base]) == [prequant]


def test_repos_that_need_each_other_are_deletable_together(monkeypatch):
    prequant = "unsloth/Qwen-Image-2.1-FP8"
    base = "unsloth/Qwen-Image-2.1"
    _install(
        monkeypatch,
        _repo(
            prequant,
            [
                ("my-own.safetensors", 7_120_000_000),
                ("Qwen-Image-2.1-text_encoder-FP8.safetensors", 9_400_000_000),
            ],
        ),
        _repo(
            base,
            [
                ("model_index.json", 460),
                ("transformer/diffusion_pytorch_model.safetensors", 14_000_000_000),
            ],
        ),
    )
    for target, other in ((base, prequant), (prequant, base)):
        impact = asyncio.run(companion_cleanup.delete_impact_response(target))
        assert impact["blocked_by"] == [other]
        assert [row["repo_id"] for row in impact["delete_with"]] == [other]
        assert deletion._companion_share_blocks_delete(other) is not None
        assert deletion._companion_share_blocks_delete(other, [target]) is None


def test_delete_with_lists_only_installed_copies(monkeypatch):
    shared_only = _repo(GGUF_REPO, [("vae/diffusion_pytorch_model.safetensors", 5)], cache = "/old")
    _install(
        monkeypatch,
        _gguf_repo(("Q2_K", Q2_K_BYTES), ("Q4_K_M", Q4_K_M_BYTES)),
        shared_only,
        _base_repo(),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(BASE_REPO))
    assert impact["delete_with"] == [
        {
            "repo_id": GGUF_REPO,
            "size_bytes": Q2_K_BYTES + Q4_K_M_BYTES,
            "cache_path": str(Path(f"/cache/models--{GGUF_REPO.replace('/', '--')}")),
        }
    ]
    impact = asyncio.run(companion_cleanup.delete_impact_response(GGUF_REPO))
    assert impact["blocked_by"] == [] and impact["delete_with"] == []


@pytest.mark.parametrize("other_id", [BASE_REPO, "unsloth/FLUX.2-klein-4B"])
def test_a_duplicate_base_copy_never_offers_to_delete_its_models(monkeypatch, other_id):
    other = _repo(other_id, [("vae/diffusion_pytorch_model.safetensors", 5)], cache = "/old")
    _install(monkeypatch, _gguf_repo(("Q4_K_M", Q4_K_M_BYTES)), _base_repo(), other)
    impact = asyncio.run(companion_cleanup.delete_impact_response(BASE_REPO))
    assert impact["blocked_by"] == [GGUF_REPO]
    assert impact["delete_with"] == []


def test_a_base_stored_as_its_artifact_mirror_does_not_block_itself(monkeypatch):
    mirror = "unsloth/Z-Image-GGUF"
    _install(
        monkeypatch,
        _repo(
            mirror,
            [
                ("model_index.json", 460),
                ("transformer/diffusion_pytorch_model.safetensors", 12_000_000_000),
                ("vae/diffusion_pytorch_model.safetensors", 900_000),
            ],
        ),
    )
    assert cache_inventory.artifact_mirror_delete_id("Tongyi-MAI/Z-Image", None) == mirror
    impact = asyncio.run(companion_cleanup.delete_impact_response("Tongyi-MAI/Z-Image"))
    assert impact["blocked_by"] == [] and impact["delete_with"] == []


def test_the_hosted_table_names_every_denoiser_the_loader_requests(monkeypatch):
    """Switched-off names still matter: a file cached while on outlives its switch."""
    from core.inference.diffusion_prequant import candidate_filenames_of, resolve_prequant_source

    monkeypatch.setenv("UNSLOTH_NVFP4_DIFFUSION", "1")
    monkeypatch.delenv("UNSLOTH_PREQUANT_SAFETENSORS_TWINS", raising = False)
    requested = set()
    for convrot in (None, "1", "0"):
        if convrot is None:
            monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_CONVROT", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CONVROT", convrot)
        for _registry, fam in companion_assets._family_tables():
            bases = [None, fam.base_repo, *(getattr(fam, "named_variant_bases", ()) or ())]
            bases += [row[0] for row in getattr(fam, "prequant_variant_repos", ()) or ()]
            rows = getattr(fam, "prequant_filenames", ()) or ()
            tasks = [None, *(row[1] for row in rows if len(row) == 3)]
            for scheme in ("int8", "fp8", "nvfp4", "mxfp8"):
                for base in bases:
                    for task in tasks:
                        source = resolve_prequant_source(fam, scheme, base_repo = base, task = task)
                        if source is None or source.kind != "repo":
                            continue
                        for name in candidate_filenames_of(source):
                            requested.add((scheme, source.location.lower(), name.lower()))

    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CONVROT", "0")
    monkeypatch.setenv("UNSLOTH_PREQUANT_SAFETENSORS_TWINS", "0")
    table = companion_assets._hosted_component_table()
    listed = {row for row in requested if row[1] in table}
    assert {scheme for scheme, _repo_id, _name in listed} >= {"int8", "fp8", "nvfp4"}
    assert sorted(row for row in listed if row[2] not in table[row[1]]) == []


def test_a_pre_cast_encoder_fetch_is_not_a_dependent(monkeypatch):
    """The default pre-cast fp8 encoder is fetched to the prequant repo root."""
    prequant = "unsloth/Qwen-Image-2.1-FP8"
    base = "Qwen/Qwen-Image-2.1"
    _install(
        monkeypatch,
        _repo(prequant, [("Qwen-Image-2.1-text_encoder-FP8.safetensors", 9_400_000_000)]),
        _base_repo(base),
    )
    assert companion_cleanup.companion_dependents(base) == []
    impact = asyncio.run(companion_cleanup.delete_impact_response(base))
    assert impact["blocked_by"] == []


def test_a_hosted_checkpoint_and_encoder_are_freed_with_the_last_dependent(monkeypatch):
    prequant = "unsloth/Qwen-Image-2.1-FP8"
    base = "Qwen/Qwen-Image-2.1"
    _install(
        monkeypatch,
        _repo(
            prequant,
            [
                ("Qwen-Image-2.1-FP8.safetensors", 7_120_000_000),
                ("Qwen-Image-2.1-text_encoder-FP8.safetensors", 9_400_000_000),
            ],
        ),
        _base_repo(base),
    )
    assert companion_cleanup.companion_dependents(prequant) == [base]
    impact = asyncio.run(companion_cleanup.delete_impact_response(base))
    assert impact["freeable_companions"] == []
    assert [(row["repo_id"], row["size_bytes"]) for row in impact["own_parts"]] == [
        (prequant, 16_520_000_000)
    ]


def test_a_borrowed_chat_repo_is_never_advertised_as_freeable(monkeypatch):
    borrowed = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"
    checkpoint = "some-owner/qwen-image"
    _install(
        monkeypatch,
        _repo(checkpoint, [("Qwen-Image-Q4_K_M.gguf", 9_000_000)]),
        _repo(borrowed, [("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", 4_000_000)]),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(checkpoint))
    assert borrowed not in {c["repo_id"] for c in impact["freeable_companions"]}
    offered = {
        c["repo_id"]
        for c in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    }
    assert borrowed not in offered


def test_an_sdxl_single_file_install_is_never_offered_as_a_leftover(monkeypatch):
    sdxl = "stabilityai/stable-diffusion-xl-base-1.0"
    _install(monkeypatch, _repo(sdxl, [("sd_xl_base_1.0.safetensors", 6_900_000_000)]))
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_a_variant_named_by_an_alias_spelling_still_pins_its_base(monkeypatch):
    """Filename spells FLUX.1 as flux1; punctuation folding must still match it."""
    dev = "black-forest-labs/FLUX.1-dev"
    _install(
        monkeypatch,
        _repo("some-owner/custom", [("flux1-dev-Q4_K_M.gguf", 2_000_000)]),
        _repo(dev, [("model_index.json", 460), ("text_encoder/m.safetensors", 9_000)]),
    )
    assert companion_cleanup.companion_dependents(dev) == ["some-owner/custom"]
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_a_turbo_gguf_pins_the_turbo_index_without_a_recorded_link(monkeypatch):
    """A native Turbo load reads the Turbo repo's model_index.json for its sampling grid."""
    turbo = "Qwen/Qwen-Image-2.1-Turbo"
    _install(
        monkeypatch,
        _repo(
            "someone/Qwen-Image-2.1-Turbo-GGUF", [("qwen_image_2.1_turbo_Q4_K_M.gguf", 2_000_000)]
        ),
        _repo(turbo, [("model_index.json", 460)]),
    )
    assert companion_cleanup.companion_dependents(turbo) == ["someone/Qwen-Image-2.1-Turbo-GGUF"]
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_every_cached_gguf_in_one_repo_pins_its_own_base(monkeypatch):
    """Probe every GGUF in the repo: probing only the first orphaned the other family's base."""
    klein = "black-forest-labs/FLUX.2-klein-4B"
    dev = "black-forest-labs/FLUX.2-dev"
    _install(
        monkeypatch,
        _repo(
            "some-owner/multi",
            [("FLUX.2-klein-4B/a-Q4_K_M.gguf", 2_000_000), ("FLUX.2-dev/b-Q4_K_M.gguf", 3_000_000)],
        ),
        _repo(klein, [("model_index.json", 460)]),
        _repo(dev, [("model_index.json", 460)]),
    )
    assert companion_cleanup.companion_dependents(klein) == ["some-owner/multi"]
    assert companion_cleanup.companion_dependents(dev) == ["some-owner/multi"]


def test_copies_in_two_cache_roots_are_probed_together(monkeypatch):
    """Probe every cache root's copy: keeping only the first copy's names lost a base."""
    klein = "black-forest-labs/FLUX.2-klein-4B"
    qwen = "Qwen/Qwen-Image"
    scans = [
        SimpleNamespace(
            repos = [
                _repo(
                    "some-owner/custom", [("FLUX.2-klein-4B-Q4_K_M.gguf", 2_000_000)], cache = "/c1"
                )
            ]
        ),
        SimpleNamespace(
            repos = [_repo("some-owner/custom", [("Qwen-Image-Q4_K_M.gguf", 9_000_000)], cache = "/c2")]
        ),
        SimpleNamespace(
            repos = [
                _repo(klein, [("model_index.json", 460)]),
                _repo(qwen, [("model_index.json", 460)]),
            ]
        ),
    ]
    monkeypatch.setattr(cache_inventory, "all_hf_cache_scans", lambda: scans)
    monkeypatch.setattr(companion_cleanup.cache_inventory, "all_hf_cache_scans", lambda: scans)
    assert companion_cleanup.companion_dependents(klein) == ["some-owner/custom"]
    assert companion_cleanup.companion_dependents(qwen) == ["some-owner/custom"]


def test_a_single_file_safetensors_pick_pins_its_base(monkeypatch):
    dev = "black-forest-labs/FLUX.2-dev"
    _install(
        monkeypatch,
        _repo("unsloth/custom", [("FLUX.2-dev-fp8.safetensors", 9_000_000)]),
        _repo(dev, [("model_index.json", 460)]),
    )
    assert companion_cleanup.companion_dependents(dev) == ["unsloth/custom"]
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []


def test_a_legacy_component_repack_is_not_read_as_a_checkpoint(monkeypatch):
    """Upgraded installs hold components under the legacy repack id."""
    _synthetic_flux2_dev_components(monkeypatch)
    legacy, _mirror = _synthetic_legacy_row(monkeypatch, _EXAMPLE_ENCODER, _EXAMPLE_REPACK)
    vae = _EXAMPLE_VAE
    _install(
        monkeypatch,
        _repo(legacy, [("mistral.safetensors", 9_000)]),
        _repo(vae, [("vae.safetensors", 300_000)]),
    )
    assert companion_cleanup.companion_dependents(vae) == []
    offered = {
        c["repo_id"]
        for c in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    }
    assert offered == {legacy, vae}


def test_free_up_space_refuses_a_row_that_became_an_installed_model(monkeypatch):
    from hub.services.models import deletion

    base = BASE_REPO
    _install(monkeypatch, _repo(base, [("transformer/diffusion_pytorch_model.safetensors", 9_000)]))
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(deletion.delete_cached_model_response(base, only_if_orphan = True))
    assert excinfo.value.status_code == 409
    assert "no longer an unused asset" in excinfo.value.detail


def test_the_orphan_precondition_lets_a_real_orphan_through(monkeypatch):
    from hub.services.models import deletion
    _install(monkeypatch, _repo(BASE_REPO, [("model_index.json", 460)]))
    try:
        deletion._delete_cached_model_blocking(BASE_REPO, None, None, only_if_orphan = True)
    except HTTPException as exc:
        assert exc.status_code != 409, exc.detail


def test_a_transformer_only_single_file_in_its_own_base_repo_is_a_checkpoint(monkeypatch):
    from hub.services.models import deletion

    dev = "black-forest-labs/FLUX.2-dev"
    _install(monkeypatch, _repo(dev, [("flux2-dev-fp8.safetensors", 9_000_000)]))
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(dev, None, None, only_if_orphan = True)
    assert excinfo.value.status_code == 409


def test_the_orphan_precondition_is_scoped_to_the_cache_being_deleted(monkeypatch):
    from hub.services.models import deletion

    dev = "black-forest-labs/FLUX.2-dev"
    _install(
        monkeypatch,
        _repo(dev, [("transformer/diffusion_pytorch_model.safetensors", 9_000)], cache = "/c1"),
        _repo(dev, [("model_index.json", 460)], cache = "/c2"),
    )
    rows = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert [r["cache_path"] for r in rows] == [
        str(Path("/c2/models--black-forest-labs--FLUX.2-dev"))
    ]
    try:
        deletion._delete_cached_model_blocking(
            dev, None, None, rows[0]["cache_path"], only_if_orphan = True
        )
    except HTTPException as exc:
        assert exc.status_code != 409, exc.detail


def test_one_checkpoints_recorded_bases_are_bounded(monkeypatch):
    for i in range(companion_assets._MAX_BASES_PER_CHECKPOINT + 5):
        companion_assets.record_companion_link(GGUF_REPO, f"some-vendor/base-{i}")
    bases = companion_assets.read_companion_links()[GGUF_REPO.lower()]
    assert len(bases) == companion_assets._MAX_BASES_PER_CHECKPOINT
    assert bases[-1] == f"some-vendor/base-{companion_assets._MAX_BASES_PER_CHECKPOINT + 4}"
    assert "some-vendor/base-0" not in bases


def test_re_resolving_a_base_refreshes_its_place_in_the_list(monkeypatch):
    companion_assets.record_companion_link(GGUF_REPO, "some-vendor/a")
    companion_assets.record_companion_link(GGUF_REPO, "some-vendor/b")
    companion_assets.record_companion_link(GGUF_REPO, "some-vendor/a")
    assert companion_assets.read_companion_links()[GGUF_REPO.lower()] == [
        "some-vendor/b",
        "some-vendor/a",
    ]


def test_the_orphan_precondition_refuses_when_the_target_root_is_not_in_the_scan(monkeypatch):
    from hub.services.models import deletion

    dev = "black-forest-labs/FLUX.2-dev"
    _install(monkeypatch, _repo(dev, [("model_index.json", 460)], cache = "/c1"))
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(
            dev, None, None, "/unscanned/models--black-forest-labs--FLUX.2-dev", only_if_orphan = True
        )
    assert excinfo.value.status_code == 503


def test_the_preview_reads_a_path_qualified_variant(monkeypatch):
    """Rows key on gguf_variant_key, which keeps the directory, not the bare quant."""
    repo = "unsloth/LTX-2.3-22B-GGUF"
    variant = "distilled/ltx-2.3-22b-distilled-Q6_K"
    _install(
        monkeypatch,
        _repo(repo, [("distilled/ltx-2.3-22b-distilled-Q6_K.gguf", 6_000_000)]),
    )
    impact = asyncio.run(companion_cleanup.delete_impact_response(repo, variant))
    assert impact["reclaimed_bytes"] == 6_000_000


def test_the_curated_bases_carry_the_whole_mirror_table():
    from core.inference.diffusion_families import _MIRROR_PAIRS

    curated = companion_assets._curated_base_ids()
    missing = [rid for pair in _MIRROR_PAIRS for rid in pair if rid not in curated]
    assert missing == []


def test_a_turbo_checkpoint_does_not_depend_on_the_base_whose_name_it_contains():
    """Family match must not be a substring: zimage is inside zimageturbo."""
    scans = [
        SimpleNamespace(
            repos = [_repo("unsloth/Z-Image-Turbo-GGUF", [("z-image-turbo-Q4_K_M.gguf", 5_000)])]
        )
    ]
    required = companion_assets.required_companion_bases(scans)
    assert "tongyi-mai/z-image-turbo" in required
    assert "tongyi-mai/z-image" not in required
    assert "unsloth/z-image-gguf" not in required
    scans = [
        SimpleNamespace(
            repos = [
                _repo(
                    "unsloth/Qwen-Image-Edit-2511-GGUF",
                    [("qwen-image-edit-2511-Q4_K_M.gguf", 5_000)],
                )
            ]
        )
    ]
    required = companion_assets.required_companion_bases(scans)
    assert "qwen/qwen-image-edit-2511" in required
    assert "qwen/qwen-image-edit" not in required
    assert "unsloth/qwen-image-edit-gguf" not in required


def test_an_artifact_mirror_checkpoint_still_protects_its_cached_upstream_base():
    scans = [
        SimpleNamespace(
            repos = [
                _repo("unsloth/Z-Image-GGUF", [("z-image-Q4_K_M.gguf", 5_000)]),
                _base_repo("Tongyi-MAI/Z-Image"),
            ]
        )
    ]
    required = companion_assets.required_companion_bases(scans)
    assert required.get("tongyi-mai/z-image") == {"unsloth/Z-Image-GGUF"}


@pytest.mark.parametrize(
    "retired", ["unsloth/Z-Image-Turbo-ComfyUI", "unsloth/flux-text-encoders", "unsloth/FLUX.2-VAE"]
)
def test_a_retired_comfy_companion_left_by_a_released_build_is_offered_for_cleanup(
    monkeypatch, retired
):
    from core.inference.diffusion_families import sd_cpp_companion_only_repo_ids

    assert retired.lower() in sd_cpp_companion_only_repo_ids()
    assert retired.lower() in companion_assets.known_companion_base_ids()
    _install(monkeypatch, _repo(retired, [("split_files/vae/ae.safetensors", 900_000)]))
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert [c["repo_id"].lower() for c in offered] == [retired.lower()]


def test_a_link_to_a_retired_sd_cli_repack_no_longer_pins_it(monkeypatch):
    gguf = "unsloth/Z-Image-Turbo-GGUF"
    retired = "unsloth/Z-Image-Turbo-ComfyUI"
    repack = "Comfy-Org/z_image_turbo"
    for stale in (retired, repack, "Tongyi-MAI/Z-Image-Turbo"):
        assert companion_assets.record_companion_link(gguf, stale) is True
    links = companion_assets.read_companion_links()
    assert links[gguf.lower()] == ["Tongyi-MAI/Z-Image-Turbo"]

    scans = _install(
        monkeypatch,
        _repo(gguf, [("z-image-turbo-Q4_K_M.gguf", 5_000)]),
        _repo(retired, [("split_files/vae/ae.safetensors", 900_000)]),
    )
    required = companion_assets.required_companion_bases(scans)
    assert retired.lower() not in required
    assert repack.lower() not in required
    assert required["tongyi-mai/z-image-turbo"] == {gguf}
    offered = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert retired.lower() in [c["repo_id"].lower() for c in offered]


H3_BASE = "unsloth/MiniMax-H3"
H3_QUANT = "unsloth/MiniMax-H3-FP8"
H3_ASSETS = [
    ("MiniMax-H3-INT8-ConvRot.pt", 20_250_000_000),
    ("text_encoders/official/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27_140_000_000),
]


def test_h3_orphan_sidecars_are_offered_with_actual_blob_bytes(monkeypatch):
    _install(monkeypatch, _repo(H3_QUANT, H3_ASSETS))
    result = asyncio.run(companion_cleanup.orphan_companions_response())
    assert result["companions"] == [
        {
            "repo_id": H3_QUANT,
            "size_bytes": 47_390_000_000,
            "cache_path": str(Path("/cache/models--unsloth--MiniMax-H3-FP8")),
        }
    ]
    assert result["total_bytes"] == 47_390_000_000


@pytest.mark.parametrize("base", [H3_BASE, "MiniMaxAI/MiniMax-H3"])
def test_h3_speed_loaded_pipeline_protects_hosted_components_without_links(monkeypatch, base):
    # Speed load: the pipeline repo holds only VAEs; DiT and TE live in the FP8 repo.
    _install(
        monkeypatch,
        _repo(base, [("vae/diffusion_pytorch_model.safetensors", 11_100_000_000)]),
        _repo(H3_QUANT, H3_ASSETS),
    )
    assert companion_cleanup.companion_dependents(H3_QUANT) == [base]
    assert H3_QUANT not in {
        row["repo_id"]
        for row in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    }
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(H3_QUANT, None, None)
    assert excinfo.value.status_code == 400


def test_h3_delete_preview_counts_its_sidecars(monkeypatch):
    _install(
        monkeypatch,
        _repo(H3_BASE, [("vae/diffusion_pytorch_model.safetensors", 11_100_000_000)]),
        _repo(H3_QUANT, H3_ASSETS),
    )
    result = asyncio.run(companion_cleanup.delete_impact_response(H3_BASE, None))
    assert result["reclaimed_bytes"] == 11_100_000_000 + 47_390_000_000
    assert result["retained_companions"] == result["freeable_companions"] == []
    assert [(row["repo_id"], row["size_bytes"]) for row in result["own_parts"]] == [
        (H3_QUANT, 47_390_000_000)
    ]


def test_h3_delete_preview_retains_sidecars_for_another_cached_checkpoint(monkeypatch):
    gguf = "unsloth/MiniMax-H3-GGUF"
    _install(
        monkeypatch,
        _repo(H3_BASE, [("vae/diffusion_pytorch_model.safetensors", 11_100)]),
        _repo(H3_QUANT, H3_ASSETS),
        _repo(gguf, [("MiniMax-H3-Q4_K_M.gguf", 99_000)]),
    )
    result = asyncio.run(companion_cleanup.delete_impact_response(H3_BASE, None))
    assert result["freeable_companions"] == []
    assert result["retained_companions"] == [
        {"repo_id": H3_QUANT, "size_bytes": 47_390_000_000, "needed_by": [gguf]}
    ]


@pytest.mark.parametrize(
    "name", ["custom-model.safetensors", "transformer/model.safetensors", "custom/model.pt"]
)
def test_h3_cleanup_preserves_unknown_weights_alongside_sidecars(monkeypatch, name):
    _install(monkeypatch, _repo(H3_QUANT, [*H3_ASSETS, (name, 90_000)]))
    assert asyncio.run(companion_cleanup.orphan_companions_response())["companions"] == []
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(H3_QUANT, None, None, only_if_orphan = True)
    assert excinfo.value.status_code == 409


H3_IMAGE = "MiniMaxAI/MiniMax-H3-Image"
H3_GGUF = "unsloth/MiniMax-H3-GGUF"
H3_VAE = ("vae/official/minimax_h3_video_vae_fp16.safetensors", 5_207_808_496)
H3_AUDIO = ("vae/official/minimax_h3_audio_vae_fp32.safetensors", 605_254_808)
H3_QUANT_GGUF = ("minimax_h3_fl2va_pruned-Q4_K.gguf", 99_000)
H3_SHARDS = [
    (f"vae/diffusion_pytorch_model-0000{i}-of-00003.safetensors", 5_000) for i in (1, 2, 3)
]
_DENOISER = ("transformer/diffusion_pytorch_model-00001-of-00014.safetensors", 50_000)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("video", [False, True])
def test_the_h3_image_model_keeps_the_encoder_it_shares_with_the_video_model(
    monkeypatch, video, dense
):
    base = [("model_index.json", 400), ("vae/diffusion_pytorch_model.safetensors", 2_000)]
    repos = [_repo(H3_IMAGE, [*base, _DENOISER] if dense else base), _repo(H3_QUANT, H3_ASSETS[1:])]
    if not dense:
        denoiser = ("MiniMax-H3-Image-INT8-ConvRot.safetensors", 20_300)
        repos.append(_repo("unsloth/MiniMax-H3-Image-FP8", [denoiser]))
    if video:
        repos.append(_repo(H3_BASE, [_DENOISER, *H3_SHARDS]))
    _install(monkeypatch, *repos)
    want = [H3_IMAGE, H3_BASE] if video else [H3_IMAGE]
    assert companion_cleanup.companion_dependents(H3_QUANT) == want
    assert H3_QUANT not in _offered()


def test_an_h3_image_gguf_does_not_hold_the_encoder_only_the_pipeline_reads(monkeypatch):
    image = _repo("unsloth/MiniMax-H3-Image-GGUF", [("minimax_h3_image_pruned-Q4_K_M.gguf", 9)])
    _install(monkeypatch, image, _repo(H3_QUANT, H3_ASSETS[1:]))
    assert companion_cleanup.companion_dependents(H3_QUANT) == []
    assert set(_offered()) == {H3_QUANT}


def _h3_on_disk(cache, repo_id, files):
    """The loader's VAE check reads the folder, so these files exist."""
    repo = _repo(repo_id, files, cache = str(cache))
    index = {"weight_map": {str(i): Path(name).name for i, (name, _size) in enumerate(H3_SHARDS)}}
    for file in repo.revisions[0].files:
        path = Path(file.file_path)
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps(index) if path.name.endswith(".index.json") else "{}")
    return repo


_META = [("vae/config.json", 1), ("vae/diffusion_pytorch_model.safetensors.index.json", 1)]


@pytest.mark.parametrize("denoiser", [[], [_DENOISER]], ids = ["int8", "bf16"])
@pytest.mark.parametrize(
    "vae, elsewhere, held",
    [
        (_META[:1], [], True),
        ([*_META, *H3_SHARDS], [], False),
        ([*_META, *H3_SHARDS[:2]], [], True),
        (H3_SHARDS, [], True),
        ([], [*_META, *H3_SHARDS], False),
        ([*_META, *H3_SHARDS[:2]], [*_META, *H3_SHARDS[2:]], True),
    ],
    ids = ["config-only", "whole", "half", "no-config", "other-cache", "split-over-caches"],
)
@pytest.mark.parametrize("other", [H3_BASE, "MiniMaxAI/MiniMax-H3"])
def test_the_h3_pipeline_keeps_the_hosted_vae_only_without_the_released_one(
    monkeypatch, tmp_path, denoiser, vae, elsewhere, held, other
):
    audio = ("audio_vae/diffusion_pytorch_model.safetensors", 700)
    repos = [
        _h3_on_disk(tmp_path / "a", H3_BASE, [audio, *denoiser, *vae]),
        _repo(H3_QUANT, H3_ASSETS),
        _repo(H3_GGUF, [H3_QUANT_GGUF, H3_VAE, H3_AUDIO]),
    ]
    if elsewhere:
        repos.append(_h3_on_disk(tmp_path / "b", other, elsewhere))
    _install(monkeypatch, *repos)
    dependents = companion_cleanup.companion_dependents(H3_GGUF)
    assert (H3_BASE in dependents) is held
    if not held:
        assert dependents == []
        return
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(H3_GGUF, None, None)
    assert excinfo.value.status_code == 400
    impact = asyncio.run(companion_cleanup.delete_impact_response(H3_GGUF, "Q4_K"))
    assert impact["blocked_by"] == []


def test_another_h3_gguf_keeps_the_hosted_vaes(monkeypatch, tmp_path):
    other = "leejet/MiniMax-H3-GGUF"
    _install(
        monkeypatch,
        _repo(other, [("minimax_h3_fl2va-Q4_K_M.gguf", 99_000)]),
        _h3_on_disk(tmp_path, H3_BASE, [_DENOISER, *_META, *H3_SHARDS]),
        _repo(H3_GGUF, [H3_VAE, H3_AUDIO]),
    )
    assert companion_cleanup.companion_dependents(H3_GGUF) == [other]
    assert _offered() == {}


@pytest.mark.parametrize("files", [[H3_VAE], [H3_AUDIO], [H3_VAE, H3_AUDIO]])
@pytest.mark.parametrize("old", [False, True])
def test_h3_vaes_left_without_a_model_are_offered(monkeypatch, files, old):
    if old:
        files = [(name.replace("/official/", "/"), size) for name, size in files]
    _install(monkeypatch, _repo(H3_GGUF, files), _repo(H3_QUANT, H3_ASSETS))
    assert set(_offered()) == {H3_GGUF, H3_QUANT}
    _install(monkeypatch, _repo(H3_GGUF, [H3_QUANT_GGUF, *files]))
    assert _offered() == {}
    assert companion_cleanup.companion_dependents(H3_GGUF) == []


def test_h3_metadata_only_pipeline_does_not_pin_orphan_sidecars(monkeypatch):
    _install(monkeypatch, _repo(H3_BASE, [("model_index.json", 400)]), _repo(H3_QUANT, H3_ASSETS))
    assert companion_cleanup.companion_dependents(H3_QUANT) == []
    assert H3_QUANT in {
        row["repo_id"]
        for row in asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    }


def test_h3_legacy_conditioner_copy_is_also_a_companion(monkeypatch):
    legacy = H3_ASSETS[1][0].replace("/official/", "/")
    _install(monkeypatch, _repo(H3_QUANT, [(legacy, 27_140_000_000)]))
    assert (
        asyncio.run(companion_cleanup.orphan_companions_response())["total_bytes"] == 27_140_000_000
    )


# Tuple fields: hosted repo, cached files, reading install and files, second install sharing a file.
_VAE = [("vae/diffusion_pytorch_model.safetensors", 300_000)]
HOSTED_CASES = {
    "image-prequant": (
        "unsloth/Z-Image-Turbo-FP8",
        [("Z-Image-Turbo-FP8.safetensors", 6_100_000)],
        "Tongyi-MAI/Z-Image-Turbo",
        [("model_index.json", 400), *_VAE, ("text_encoder/model.safetensors", 800_000)],
        ("unsloth/Z-Image-Turbo", [("model_index.json", 400), *_VAE]),
    ),
    "hosted-te": (
        "unsloth/Qwen-Image-FP8",
        [("Qwen-Image-text_encoder-FP8.safetensors", 9_400_000)],
        "unsloth/Qwen-Image-GGUF",
        [("qwen-image-Q4_K_M.gguf", 12_000_000)],
        ("unsloth/HunyuanImage-2.1-GGUF", [("hunyuanimage2.1-Q4_K_M.gguf", 11_000_000)]),
    ),
    "video-nvfp4": (
        "unsloth/HunyuanVideo-1.5-NVFP4",
        [("HunyuanVideo-1.5-NVFP4.safetensors", 4_800_000)],
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
        [("model_index.json", 400), *_VAE],
        ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v", [*_VAE]),
    ),
    "video-mirror-fp8": (
        "unsloth/Wan2.2-TI2V-5B-FP8",
        [
            ("Wan2.2-TI2V-5B-FP8.safetensors", 5_000_000),
            ("Wan2.2-TI2V-5B-text_encoder-FP8.safetensors", 6_000_000),
        ],
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        [("model_index.json", 400), *_VAE],
        ("unsloth/Wan2.2-TI2V-5B-GGUF", [("Wan2.2-TI2V-5B-Q4_K_M.gguf", 3_000_000)]),
    ),
    "minimax-h3": (
        H3_QUANT,
        H3_ASSETS,
        H3_BASE,
        [("model_index.json", 400), *_VAE],
        ("unsloth/MiniMax-H3-GGUF", [("MiniMax-H3-Q4_K_M.gguf", 99_000)]),
    ),
}
_CASE_IDS = list(HOSTED_CASES)


def _offered() -> dict:
    rows = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    return {row["repo_id"]: row["size_bytes"] for row in rows}


H3_QWEN = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
LTX25_GGUF = "unsloth/LTX-2.5-GGUF"
LTX23_GGUF = "unsloth/LTX-2.3-GGUF"
_LTX23_PARTS = [
    "text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors",
    "vae/ltx-2.3-22b-dev_video_vae.safetensors",
    "vae/ltx-2.3-22b-distilled_audio_vae.safetensors",
]
# Repository, its parts, a model file that reads them.
NATIVE_PARTS = {
    "h3": (H3_GGUF, [H3_QWEN, H3_VAE[0], H3_AUDIO[0]], "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"),
    "h3-q2": (H3_GGUF, [H3_QWEN.replace("Q4", "Q2")], "minimax_h3_ref2va_pruned-Q2_K.gguf"),
    "ltx-2.5": (
        LTX25_GGUF,
        [
            "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
            "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        ],
        "distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf",
    ),
    "ltx-2.3": (LTX23_GGUF, _LTX23_PARTS, "ltx-2.3-22b-dev-Q4_K_M.gguf"),
    "wan-5b": (
        "unsloth/Wan2.2-TI2V-5B-GGUF",
        ["VAE/Wan2.2_VAE.safetensors"],
        "Wan2.2-TI2V-5B-Q4_K_M.gguf",
    ),
    "wan-encoder": (
        "city96/umt5-xxl-encoder-gguf",
        ["umt5-xxl-encoder-Q8_0.gguf", "umt5-xxl-encoder-Q4_K_M.gguf"],
        "wan2.2_t2v_high_noise_14B_Q4_K_M.gguf",
    ),
}


def _parts(case: str):
    repo, names, model = NATIVE_PARTS[case]
    return _repo(repo, [(name, 100) for name in names]), model


@pytest.mark.parametrize("case", list(NATIVE_PARTS))
def test_parts_of_a_deleted_video_gguf_are_offered(monkeypatch, case):
    left, model = _parts(case)
    _install(monkeypatch, left)
    assert _offered() == {left.repo_id: 100 * len(NATIVE_PARTS[case][1])}
    # The model itself, or a file nobody knows, in any revision.
    for name in (model, "unknown.gguf", "other/file.pt"):
        left.revisions[1:] = _repo(left.repo_id, [(name, 9)]).revisions
        assert _offered() == {}, name
        with pytest.raises(HTTPException) as refused:
            deletion._delete_cached_model_blocking(left.repo_id, None, None, only_if_orphan = True)
        assert refused.value.status_code == 409


@pytest.mark.parametrize("case", list(NATIVE_PARTS))
@pytest.mark.parametrize("own", [False, True])
def test_parts_of_a_video_gguf_stay_for_another_file_of_the_family(monkeypatch, case, own):
    from core.inference.video_families import detect_video_family

    left, model = _parts(case)
    _install(monkeypatch, left, *([] if own else [_repo("someone/tune", [(model, 9)])]))
    if own:
        mine = companion_assets.OwnFile(model, "/mine", model, "video", detect_video_family(model))
        files = companion_cleanup.OwnFiles((mine,))
        monkeypatch.setattr(companion_cleanup, "own_model_files", lambda *_a, **_k: files)
    assert _offered() == {}
    assert companion_cleanup.companion_dependents(left.repo_id) == (
        [model] if own else ["someone/tune"]
    )


def test_a_deleted_h3_gguf_is_no_model_of_the_list(tmp_path):
    from huggingface_hub import scan_cache_dir

    def listed() -> list[str]:
        rows = cache_inventory._scan_cached_gguf(
            cache_scans = [scan_cache_dir(tmp_path)], active_hub_cache = tmp_path
        )
        return [row["repo_id"] for row in rows]

    snapshot = tmp_path / "models--unsloth--MiniMax-H3-GGUF" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (snapshot / H3_QWEN).write_bytes(b"x")
    assert listed() == []
    (snapshot / H3_QUANT_GGUF[0]).write_bytes(b"x")
    assert listed() == [H3_GGUF]


@pytest.mark.parametrize("case", list(NATIVE_PARTS))
def test_the_last_model_file_points_at_the_parts_and_leaves_them(monkeypatch, case):
    left, model = _parts(case)
    _install(monkeypatch, left, _repo("someone/tune", [(model, 9)]))
    impact = asyncio.run(companion_cleanup.delete_impact_response("someone/tune"))
    assert impact["own_parts"] == impact["retained_companions"] == []
    assert [row["repo_id"] for row in impact["freeable_companions"]] == [left.repo_id]


def test_deleting_the_last_h3_quant_names_the_parts_it_leaves(monkeypatch):
    quants = [H3_QUANT_GGUF, ("minimax_h3_ref2va_pruned-Q2_K.gguf", 7)]
    parts = [(H3_QWEN, 100), H3_AUDIO]
    left = {"repo_id": H3_GGUF, "size_bytes": 100 + H3_AUDIO[1], "needed_by": []}

    def ask(variant: str, *repos) -> dict:
        _install(monkeypatch, *repos)
        return asyncio.run(companion_cleanup.delete_impact_response(H3_GGUF, variant))

    last = gguf_variant_key(H3_QUANT_GGUF[0])
    both = ask(last, _repo(H3_GGUF, [*quants, *parts]))
    assert both["freeable_companions"] == both["retained_companions"] == []
    alone = ask(last, _repo(H3_GGUF, [H3_QUANT_GGUF, *parts]))
    assert alone["freeable_companions"] == [left] and alone["retained_companions"] == []
    assert alone["reclaimed_bytes"] == H3_QUANT_GGUF[1]
    image = _repo("unsloth/MiniMax-H3-Image-GGUF", [("minimax_h3_image_pruned-Q4_K_M.gguf", 9)])
    shared = ask(last, _repo(H3_GGUF, [H3_QUANT_GGUF, *parts]), image)
    assert shared["freeable_companions"] == []
    assert shared["retained_companions"] == [{**left, "needed_by": [image.repo_id]}]


def test_only_ltx_2_3_reads_the_parts_of_ltx_2_3(monkeypatch):
    left, _model = _parts("ltx-2.3")
    old = _repo("Lightricks/LTX-2", [("model_index.json", 9), *_VAE, _DENOISER])
    _install(monkeypatch, left, old)
    assert LTX23_GGUF in _offered()
    _install(monkeypatch, left, _repo("someone/tune", [("ltx-2.3-22b-tune.safetensors", 9)]))
    assert _offered() == {}


def test_the_h3_encoder_stays_where_the_pipeline_is_told_to_read_it(monkeypatch):
    left = _repo(H3_GGUF, [(H3_QWEN, 100)])
    pipeline = _repo(H3_BASE, [("modular_model_index.json", 400), _DENOISER, *H3_SHARDS])
    _install(monkeypatch, left, pipeline)
    assert _offered() == {H3_GGUF: 100}
    monkeypatch.setenv("UNSLOTH_H3_TE_QUANT_AUTO", "q4_k_m")
    assert _offered() == {}


def test_an_unfinished_model_file_keeps_the_parts_beside_it(monkeypatch, tmp_path):
    left = _repo(H3_GGUF, [(H3_QWEN, 100)], cache = str(tmp_path))
    _install(monkeypatch, left)
    part = Path(left.repo_path) / "blobs" / f"{'a' * 64}.incomplete"
    part.parent.mkdir(parents = True)
    part.write_bytes(b"part")
    assert _offered() == {}
    part.unlink()
    assert _offered() == {H3_GGUF: 100}


@pytest.mark.parametrize(
    "parts, model",
    [
        (_parts("h3")[0], H3_GGUF),
        (_parts("h3")[0], "unsloth/MiniMax-H3-Image-GGUF"),
        (_parts("wan-encoder")[0], "QuantStack/Wan2.2-T2V-A14B-GGUF"),
        (_base_repo(), GGUF_REPO),
    ],
    ids = ["h3", "h3-image", "wan-a14b", "klein"],
)
def test_a_stopped_download_in_another_folder_keeps_its_parts(monkeypatch, tmp_path, parts, model):
    stopped = _repo(model, [], cache = str(tmp_path))
    _install(monkeypatch, parts, stopped)
    assert set(_offered()) == {parts.repo_id}
    part = Path(stopped.repo_path) / "blobs" / f"{'a' * 64}.incomplete"
    part.parent.mkdir(parents = True)
    part.write_bytes(b"part")
    assert _offered() == {}
    with pytest.raises(HTTPException) as refused:
        deletion._delete_cached_model_blocking(
            parts.repo_id, None, None, parts.repo_path, only_if_orphan = True
        )
    assert refused.value.status_code == 409


def test_the_gated_ltx_2_5_file_keeps_the_parts_of_its_mirror(monkeypatch):
    from core.inference.video_ltx25 import LTX25_SINGLE_DIT, LTX25_SINGLE_FILE_REPO

    left, _model = _parts("ltx-2.5")
    model = _repo(LTX25_SINGLE_FILE_REPO, [(LTX25_SINGLE_DIT, 9)])
    _install(monkeypatch, left, model)
    assert _offered() == {}
    assert companion_cleanup.companion_dependents(left.repo_id) == [model.repo_id]


def test_a_deleted_part_is_not_named_as_left_behind(monkeypatch):
    _install(monkeypatch, _repo(H3_GGUF, [(H3_QWEN, 100), H3_AUDIO]))
    impact = asyncio.run(
        companion_cleanup.delete_impact_response(H3_GGUF, gguf_variant_key(H3_QWEN))
    )
    assert impact["reclaimed_bytes"] == 100
    assert [row["size_bytes"] for row in impact["freeable_companions"]] == [H3_AUDIO[1]]


def test_a_copy_of_the_parts_is_offered_once_the_model_has_its_own(monkeypatch):
    spare = _repo(H3_GGUF, [(H3_QWEN, 100)])
    model = _repo(H3_GGUF, [H3_QUANT_GGUF], cache = "/other-cache")
    _install(monkeypatch, spare, model)
    assert _offered() == {}
    with pytest.raises(HTTPException) as refused:
        deletion._delete_cached_model_blocking(
            H3_GGUF, None, None, spare.repo_path, only_if_orphan = True
        )
    assert refused.value.status_code == 409
    full = _repo(H3_GGUF, [H3_QUANT_GGUF, (H3_QWEN, 100)], cache = "/other-cache")
    _install(monkeypatch, spare, full)
    found = asyncio.run(companion_cleanup.orphan_companions_response())["companions"]
    assert [row["cache_path"] for row in found] == [str(Path(spare.repo_path))]


def test_the_vae_and_encoders_of_native_flux_1_are_no_model(monkeypatch):
    parts = [("ae.safetensors", 30), ("text_encoder_2/model-00001-of-00002.safetensors", 70)]
    repo = "black-forest-labs/FLUX.1-schnell"
    _install(monkeypatch, _repo(repo, parts))
    assert _offered() == {repo: 100}
    _install(monkeypatch, _repo(repo, [*parts, ("flux1-schnell.safetensors", 900)]))
    assert _offered() == {}
    turbo = _repo("unsloth/Z-Image-Turbo-GGUF", [("z-image-turbo-Q4_K_M.gguf", 9)])
    _install(monkeypatch, _repo(repo, parts), turbo)
    assert _offered() == {}


@pytest.fixture
def downloads_running():
    from hub.utils import download_registry

    registry, keys = download_registry.get_models_registry(), []

    def start(
        repo_id,
        variant = None,
        files = None,
    ) -> None:
        keys.append(f"{repo_id}::{variant or 'files'}" if variant or files else f"{repo_id}::")
        accepted, _state = registry.claim(
            keys[-1],
            "http",
            repo_type = "model",
            repo_id = repo_id,
            variant = variant,
            scoped_files = files,
        )
        assert accepted

    yield start
    for key in keys:
        registry.set_job(key, "complete")


@pytest.mark.parametrize(
    "parts, job",
    [
        (_base_repo(), (GGUF_REPO, "Q4_K_M")),
        (_parts("h3")[0], (H3_GGUF, "UD-Q3_K_XL")),
        (_parts("h3")[0], ("unsloth/MiniMax-H3-Image-GGUF", "Q4_K")),
        (_parts("ltx-2.5")[0], ("someone/ltx-2.5-tune-GGUF", "Q4_K_M")),
        (_parts("wan-encoder")[0], ("QuantStack/Wan2.2-T2V-A14B-GGUF", "Q4_K_M")),
        (
            _base_repo("Tongyi-MAI/Z-Image-Turbo"),
            ("unsloth/Z-Image-Turbo-FP8", None, ["Z-Image-Turbo-FP8.safetensors"]),
        ),
        (
            _repo(
                "unsloth/Wan2.2-TI2V-5B-FP8", [("Wan2.2-TI2V-5B-text_encoder-FP8.safetensors", 9)]
            ),
            ("Wan-AI/Wan2.2-TI2V-5B-Diffusers",),
        ),
    ],
    ids = ["klein", "h3", "h3-image", "ltx-2.5", "wan-a14b", "z-image-int8", "wan-5b"],
)
def test_parts_of_a_model_that_is_being_downloaded_are_not_offered(
    monkeypatch, downloads_running, parts, job
):
    _install(monkeypatch, parts)
    assert set(_offered()) == {parts.repo_id}
    downloads_running(*job)
    assert _offered() == {}
    if job[0] != parts.repo_id:
        with pytest.raises(HTTPException) as refused:
            deletion._delete_cached_model_blocking(parts.repo_id, None, None, only_if_orphan = True)
        assert refused.value.status_code == 400 and job[0] in refused.value.detail


@pytest.mark.parametrize("case", _CASE_IDS)
def test_hosted_component_with_no_dependent_is_offered_with_its_bytes(monkeypatch, case):
    hosted, files, *_ = HOSTED_CASES[case]
    _install(monkeypatch, _repo(hosted, files))
    assert _offered() == {hosted: sum(size for _n, size in files)}


@pytest.mark.parametrize("case", _CASE_IDS)
def test_hosted_component_stays_protected_while_its_install_remains(monkeypatch, case):
    hosted, files, dependent, dependent_files, _second = HOSTED_CASES[case]
    _install(monkeypatch, _repo(hosted, files), _repo(dependent, dependent_files))
    assert companion_cleanup.companion_dependents(hosted) == [dependent]
    assert hosted not in _offered()
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(hosted, None, None)
    assert excinfo.value.status_code == 400


@pytest.mark.parametrize("case", _CASE_IDS)
def test_deleting_the_last_install_frees_the_hosted_component_too(monkeypatch, case):
    hosted, files, dependent, dependent_files, _second = HOSTED_CASES[case]
    _install(monkeypatch, _repo(hosted, files), _repo(dependent, dependent_files))
    impact = asyncio.run(companion_cleanup.delete_impact_response(dependent, None))
    assert impact["reclaimed_bytes"] == sum(size for _n, size in [*dependent_files, *files])
    assert impact["blocked_by"] == []
    assert impact["retained_companions"] == impact["freeable_companions"] == []
    assert [(row["repo_id"], row["size_bytes"]) for row in impact["own_parts"]] == [
        (hosted, sum(size for _n, size in files))
    ]


@pytest.mark.parametrize("case", _CASE_IDS)
def test_a_shared_hosted_component_is_retained_for_the_other_install(monkeypatch, case):
    hosted, files, dependent, dependent_files, (second, second_files) = HOSTED_CASES[case]
    _install(
        monkeypatch,
        _repo(hosted, files),
        _repo(dependent, dependent_files),
        _repo(second, second_files),
    )
    assert companion_cleanup.companion_dependents(hosted) == sorted([dependent, second])
    impact = asyncio.run(companion_cleanup.delete_impact_response(dependent, None))
    assert impact["freeable_companions"] == []
    assert impact["retained_companions"] == [
        {"repo_id": hosted, "size_bytes": sum(size for _n, size in files), "needed_by": [second]}
    ]
    assert hosted not in _offered()


@pytest.mark.parametrize("case", _CASE_IDS)
@pytest.mark.parametrize("extra", ["custom-model.safetensors", "transformer/model.safetensors"])
def test_a_hosted_repo_with_an_unknown_weight_is_preserved(monkeypatch, case, extra):
    hosted, files, *_ = HOSTED_CASES[case]
    _install(monkeypatch, _repo(hosted, [*files, (extra, 90_000)]))
    assert hosted not in _offered()
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(hosted, None, None, only_if_orphan = True)
    assert excinfo.value.status_code == 409


def test_a_shared_repo_is_pinned_only_by_the_families_whose_files_are_cached(monkeypatch):
    """Qwen-Image-FP8 also serves HunyuanImage-2.1's encoder; only Qwen-Image's DiT is cached."""
    hosted = "unsloth/Qwen-Image-FP8"
    gguf = "unsloth/HunyuanImage-2.1-GGUF"
    dit = [("Qwen-Image-FP8.safetensors", 20_000_000)]
    _install(monkeypatch, _repo(hosted, dit), _repo(gguf, [("hunyuanimage2.1-Q4_K_M.gguf", 9)]))
    assert companion_cleanup.companion_dependents(hosted) == []
    assert _offered() == {hosted: 20_000_000}
    encoder = [("Qwen-Image-text_encoder-INT8-ConvRot.safetensors", 7_000_000)]
    _install(
        monkeypatch,
        _repo(hosted, [*dit, *encoder]),
        _repo(gguf, [("hunyuanimage2.1-Q4_K_M.gguf", 9)]),
    )
    assert companion_cleanup.companion_dependents(hosted) == [gguf]
    assert _offered() == {}


def test_a_gguf_install_does_not_pin_a_hosted_denoiser(monkeypatch):
    hosted = "unsloth/Z-Image-Turbo-FP8"
    _install(
        monkeypatch,
        _repo(hosted, [("Z-Image-Turbo-FP8.safetensors", 6_100_000)]),
        _repo("unsloth/Z-Image-Turbo-GGUF", [("z-image-turbo-Q4_K_M.gguf", 3_000_000)]),
    )
    assert companion_cleanup.companion_dependents(hosted) == []
    assert hosted in _offered()


def test_a_speed_loaded_image_base_is_never_offered_as_unused(monkeypatch):
    """Base without its denoiser plus the hosted DiT is one install, not leftovers."""
    base = "Tongyi-MAI/Z-Image-Turbo"
    _install(
        monkeypatch,
        _repo(base, [("model_index.json", 400), *_VAE]),
        _repo("unsloth/Z-Image-Turbo-FP8", [("Z-Image-Turbo-FP8.safetensors", 6_100_000)]),
    )
    assert _offered() == {}
    _install(monkeypatch, _repo(base, [("model_index.json", 400), *_VAE]))
    assert base in _offered()


def test_a_scoped_delete_of_one_speed_load_copy_retains_the_hosted_components(monkeypatch):
    from hub.utils import hf_cache_state

    base, hosted = "Tongyi-MAI/Z-Image-Turbo", "unsloth/Z-Image-Turbo-FP8"
    copies = [_repo(base, [("model_index.json", 400), *_VAE], cache = c) for c in ("/a", "/b")]
    monkeypatch.setattr(
        hf_cache_state, "resolve_delete_target_root", lambda *a: Path(a[2]).parent.resolve()
    )
    _install(monkeypatch, *copies, _repo(hosted, [("Z-Image-Turbo-FP8.safetensors", 6_100_000)]))
    impact = asyncio.run(
        companion_cleanup.delete_impact_response(base, None, cache_path = copies[0].repo_path)
    )
    assert impact["freeable_companions"] == []
    assert impact["retained_companions"] == [
        {"repo_id": hosted, "size_bytes": 6_100_000, "needed_by": [base]}
    ]


def test_the_orphan_recheck_refuses_a_base_that_became_a_speed_load(monkeypatch):
    base = "Tongyi-MAI/Z-Image-Turbo"
    _install(
        monkeypatch,
        _repo(base, [("model_index.json", 400), *_VAE]),
        _repo("unsloth/Z-Image-Turbo-FP8", [("Z-Image-Turbo-FP8.safetensors", 6_100_000)]),
    )
    with pytest.raises(HTTPException) as excinfo:
        deletion._delete_cached_model_blocking(base, None, None, only_if_orphan = True)
    assert excinfo.value.status_code == 409


_HOSTED_21 = "unsloth/Qwen-Image-2.1-FP8"
_HOSTED_21_FILES = [
    ("Qwen-Image-2.1-FP8.safetensors", 7_120_000),
    ("Qwen-Image-2.1-text_encoder-FP8.safetensors", 9_400_000),
    ("vae/qwen_image_2.1_vae_bf16.safetensors", 680_000),
]
_CONFIG_ONLY_21 = [
    ("model_index.json", 400),
    ("transformer/config.json", 300),
    ("text_encoder/config.json", 300),
    ("vae/config.json", 300),
    ("tokenizer/tokenizer.json", 9_000),
]


def test_a_fully_hosted_speed_load_is_an_install(monkeypatch):
    """Base keeps only configs and tokenizer; the hosted DiT, encoder and VAE supply the rest."""
    base = "Qwen/Qwen-Image-2.1"
    _install(monkeypatch, _repo(base, _CONFIG_ONLY_21), _repo(_HOSTED_21, _HOSTED_21_FILES))
    assert companion_cleanup.companion_dependents(_HOSTED_21) == [base]
    assert _offered() == {}
    impact = asyncio.run(companion_cleanup.delete_impact_response(base, None))
    assert impact["blocked_by"] == []
    assert impact["freeable_companions"] == []
    assert [row["repo_id"] for row in impact["own_parts"]] == [_HOSTED_21]
    for repo_id, refusal in ((base, 409), (_HOSTED_21, 400)):
        with pytest.raises(HTTPException) as excinfo:
            deletion._delete_cached_model_blocking(repo_id, None, None, only_if_orphan = True)
        assert excinfo.value.status_code == refusal


def test_a_config_only_base_with_no_hosted_weights_stays_an_orphan(monkeypatch):
    base = "Qwen/Qwen-Image-2.1"
    _install(monkeypatch, _repo(base, _CONFIG_ONLY_21))
    assert base in _offered()


def test_a_config_only_base_missing_a_hosted_component_is_kept(monkeypatch):
    base = "Qwen/Qwen-Image-2.1"
    _install(monkeypatch, _repo(base, _CONFIG_ONLY_21), _repo(_HOSTED_21, _HOSTED_21_FILES[:2]))
    assert _offered() == {}


_HV_TE = (
    "unsloth/HunyuanVideo-1.5-FP8",
    [("HunyuanVideo-1.5-text_encoder-FP8.safetensors", 7_000_000)],
)
_HV_BASE = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"


@pytest.mark.parametrize(
    "pick",
    ["hunyuanvideo1.5_480p_t2v.safetensors", "split_files/hunyuanvideo1.5_480p_t2v.safetensors"],
)
def test_a_video_single_file_checkpoint_pins_its_hosted_encoder(monkeypatch, pick):
    checkpoint = "some-owner/custom-video"
    _install(
        monkeypatch,
        _repo(checkpoint, [(pick, 16_000_000)]),
        _repo(*_HV_TE),
        _repo(_HV_BASE, [("model_index.json", 400), *_VAE]),
    )
    assert companion_cleanup.companion_dependents(_HV_TE[0]) == [checkpoint]
    assert _offered() == {}


def _sd_cpp_repos(repo_id: str, gguf: str) -> list:
    from core.inference.diffusion_families import detect_family_for_pick

    fam = detect_family_for_pick(repo_id, gguf)
    specs = sorted(companion_assets._sd_cpp_component_specs(fam, repo_id, gguf))
    by_repo: dict[str, list] = {}
    for repo, filename in specs:
        by_repo.setdefault(repo, []).append((filename, 1_000))
    return [_repo(repo, files) for repo, files in by_repo.items()]


def _shape(name):
    """Repos one install reads, by install shape; none may be offered while cached."""
    base_files = [("model_index.json", 400), *_VAE, ("text_encoder/model.safetensors", 800_000)]
    klein_te = (
        "unsloth/FLUX.2-klein-4B-FP8",
        [("FLUX.2-klein-4B-text_encoder-FP8.safetensors", 9)],
    )
    wan_mirror = "unsloth/Wan2.2-TI2V-5B-FP8"
    wan_base = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    wan_te = (wan_mirror, [("Wan2.2-TI2V-5B-text_encoder-FP8.safetensors", 9)])
    shapes = {
        "diffusers-base-image": [
            _repo(BASE_REPO, [*base_files, ("transformer/model.safetensors", 9)]),
            _repo(*klein_te),
        ],
        "diffusers-base-video": [
            _repo(wan_base, [("model_index.json", 400), *_VAE, ("transformer/m.safetensors", 9)]),
            _repo(*wan_te),
        ],
        "speed-load-image": [
            _repo("Tongyi-MAI/Z-Image-Turbo", base_files),
            _repo(
                "unsloth/Z-Image-Turbo-FP8",
                [
                    ("Z-Image-Turbo-FP8.safetensors", 9),
                    ("Z-Image-Turbo-text_encoder-FP8.safetensors", 9),
                ],
            ),
        ],
        "speed-load-video": [
            _repo(wan_base, [("model_index.json", 400), *_VAE]),
            _repo(wan_mirror, [("Wan2.2-TI2V-5B-FP8.safetensors", 9), *wan_te[1]]),
        ],
        "fully-hosted-image": [
            _repo("Qwen/Qwen-Image-2.1", _CONFIG_ONLY_21),
            _repo(_HOSTED_21, _HOSTED_21_FILES),
        ],
        "single-file-image": [
            _repo("some-owner/custom", [("flux-2-klein-4b.safetensors", 9)]),
            _repo(BASE_REPO, base_files),
            _repo(*klein_te),
        ],
        "single-file-video": [
            _repo("some-owner/custom-video", [("hunyuanvideo1.5_480p_t2v.safetensors", 9)]),
            _repo(_HV_BASE, [("model_index.json", 400), *_VAE]),
            _repo(*_HV_TE),
        ],
        "gguf-image": [
            _repo(GGUF_REPO, [("flux-2-klein-4b-Q4_K_M.gguf", 9)]),
            _repo(BASE_REPO, base_files),
            _repo(*klein_te),
        ],
        "gguf-video": [
            _repo("unsloth/Wan2.2-TI2V-5B-GGUF", [("Wan2.2-TI2V-5B-Q4_K_M.gguf", 9)]),
            _repo(wan_base, [("model_index.json", 400), *_VAE]),
            _repo(*wan_te),
        ],
        "sd-cpp-image": [
            _repo("unsloth/Z-Image-Turbo-GGUF", [("z-image-turbo-Q4_K_M.gguf", 9)]),
            *_sd_cpp_repos("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"),
        ],
        "modular-h3": [
            _repo(H3_BASE, [("modular_model_index.json", 400), *_VAE]),
            _repo(H3_QUANT, H3_ASSETS),
        ],
        "modular-h3-gguf": [
            _repo("unsloth/MiniMax-H3-GGUF", [("MiniMax-H3-Q4_K_M.gguf", 9)]),
            _repo(H3_QUANT, H3_ASSETS[1:]),
        ],
    }
    return shapes[name]


INSTALL_SHAPES = [
    "diffusers-base-image",
    "diffusers-base-video",
    "speed-load-image",
    "speed-load-video",
    "fully-hosted-image",
    "single-file-image",
    "single-file-video",
    "gguf-image",
    "gguf-video",
    "sd-cpp-image",
    "modular-h3",
    "modular-h3-gguf",
]


@pytest.mark.parametrize("shape", INSTALL_SHAPES)
def test_nothing_an_install_reads_is_offered_while_it_is_cached(monkeypatch, shape):
    repos = _shape(shape)
    _install(monkeypatch, *repos)
    assert _offered() == {}
    for repo in repos:
        if (
            not repo.repo_id.endswith("-GGUF")
            and repo.repo_id.lower() in companion_assets._hosted_component_table()
        ):
            assert companion_cleanup.companion_dependents(repo.repo_id) != []


def test_each_cache_root_contributes_its_own_nested_video_pick(monkeypatch):
    checkpoint = "some-owner/custom-video"
    wan_te = ("unsloth/Wan2.2-TI2V-5B-FP8", [("Wan2.2-TI2V-5B-text_encoder-FP8.safetensors", 9)])
    _install(
        monkeypatch,
        _repo(checkpoint, [("split_files/hunyuanvideo1.5_480p_t2v.safetensors", 9)]),
        _repo(checkpoint, [("split_files/wan2.2-ti2v-5b.safetensors", 9)], cache = "/other-cache"),
        _repo(*_HV_TE),
        _repo(*wan_te),
    )
    assert companion_cleanup.companion_dependents(_HV_TE[0]) == [checkpoint]
    assert companion_cleanup.companion_dependents(wan_te[0]) == [checkpoint]
    assert _offered() == {}


def _split_roots(repos: list) -> list:
    out = []
    for repo in repos:
        revision = repo.revisions[0]
        files = [
            (Path(f.file_path).relative_to(Path(revision.snapshot_path)).as_posix(), f.size_on_disk)
            for f in revision.files
        ]
        first, second = files[: len(files) // 2], files[len(files) // 2 :]
        if first:
            out.append(_repo(repo.repo_id, first))
        out.append(_repo(repo.repo_id, second, cache = "/other-cache"))
    return out


@pytest.mark.parametrize("shape", INSTALL_SHAPES)
def test_nothing_an_install_reads_is_offered_across_two_roots(monkeypatch, shape):
    repos = _split_roots(_shape(shape))
    _install(monkeypatch, *repos)
    # A base copy with no denoiser in its root stays an orphan; hosted repos never are.
    hosted = companion_assets._hosted_component_table()
    assert not {r.lower() for r in _offered()} & set(hosted)
    for repo in repos:
        if not repo.repo_id.endswith("-GGUF") and repo.repo_id.lower() in hosted:
            assert companion_cleanup.companion_dependents(repo.repo_id) != []


RETIRED_COPY = "unsloth/flux-3-image-klein"


def _hf_snapshot(
    cache,
    repo_id,
    files,
    revision = "main",
):
    repo = cache / f"models--{repo_id.replace('/', '--')}"
    (repo / "refs").mkdir(parents = True, exist_ok = True)
    (repo / "refs" / "main").write_text(revision)
    snapshot = repo / "snapshots" / revision
    for i, (name, contents) in enumerate(files.items()):
        path = snapshot / name
        path.parent.mkdir(parents = True, exist_ok = True)
        blob = repo / "blobs" / f"{revision}-{i}"
        blob.parent.mkdir(exist_ok = True)
        blob.write_text(contents)
        path.symlink_to(blob)
    return snapshot


def _flux3_snapshot(
    cache,
    repo_id,
    revision = "main",
    *,
    missing = (),
    extra = "",
):
    files = dict.fromkeys(
        (
            ".gitattributes",
            "LICENSE.md",
            "NOTICE.md",
            "README.md",
            "ae.safetensors",
            "model.safetensors",
            "launch-gallery.jpg",
            "teaser.jpg",
            "text_encoder/LICENSE",
            "text_encoder/README.md",
            "text_encoder/merges.txt",
            "vae/diffusion_pytorch_model.safetensors",
        ),
        "weights",
    )
    if repo_id == RETIRED_COPY:
        files.update(
            dict.fromkeys(
                ("assets/1_figurine.png", "assets/2_coffee.png", "assets/balloons.png"), "image"
            )
        )
    files.update(
        dict.fromkeys(
            (
                "config.json",
                "manifest.json",
                "text_encoder/chat_template.json",
                "text_encoder/config.json",
                "text_encoder/generation_config.json",
                "text_encoder/preprocessor_config.json",
                "text_encoder/tokenizer.json",
                "text_encoder/tokenizer_config.json",
                "text_encoder/video_preprocessor_config.json",
                "text_encoder/vocab.json",
                "transformer/config.json",
                "vae/config.json",
            ),
            "{}",
        )
    )
    pipeline = "Flux3ModularPipeline" if "-base" in repo_id else "Flux3DistilledModularPipeline"
    files["modular_model_index.json"] = json.dumps({"_class_name": pipeline})
    for folder, stem in (("text_encoder", "model"), ("transformer", "diffusion_pytorch_model")):
        shards = [f"{stem}-{i:05d}-of-00002.safetensors" for i in (1, 2)]
        files[f"{folder}/{stem}.safetensors.index.json"] = json.dumps(
            {"weight_map": {f"tensor{i}": name for i, name in enumerate(shards)}}
        )
        files.update(dict.fromkeys((f"{folder}/{name}" for name in shards), "weights"))
    for variant in ("fp8r", "nvfp4"):
        prefix = f"variants/{variant}"
        for name in ("config.json", "hf_quant_config.json", "manifest.json"):
            files[f"{prefix}/{name}"] = "{}"
        files[f"{prefix}/model.safetensors"] = "weights"
    if extra:
        files[extra] = "weights"
    files = {
        name: data
        for name, data in files.items()
        if not any(name == part or name.startswith(f"{part}/") for part in missing)
    }
    return _hf_snapshot(cache, repo_id, files, revision)


PREQUANT_REPO = "unsloth/Qwen-Image-2.1-FP8"
QWEN_BASE = "unsloth/Qwen-Image-2.1"


@pytest.fixture
def pair_cache(monkeypatch, tmp_path):
    """Two repos on disk that each need the other: the page's old deadlock."""
    from hub.utils import hf_cache_state, inventory_scan
    from utils import hf_cache_settings

    cache = tmp_path / "active"
    paths = hf_cache_settings.HuggingFaceCachePaths(tmp_path, cache, tmp_path / "xet", "studio")
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: paths)
    monkeypatch.setattr(inventory_scan, "hf_cache_roots", lambda *_: [cache])
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *_: [cache])
    monkeypatch.setattr(
        cache_inventory, "all_hf_cache_scans", inventory_scan._compute_all_hf_cache_scans
    )
    _hf_snapshot(
        cache,
        PREQUANT_REPO,
        {"my-own.safetensors": "own", "Qwen-Image-2.1-text_encoder-FP8.safetensors": "te"},
    )
    _hf_snapshot(
        cache,
        QWEN_BASE,
        {"model_index.json": "{}", "transformer/diffusion_pytorch_model.safetensors": "dit"},
    )
    return cache


def _cached(cache) -> set[str]:
    return {path.name for path in cache.glob("models--*")}


def _group_delete(
    repo_id,
    delete_with = None,
    **kwargs,
):
    if delete_with is None:
        impact = asyncio.run(companion_cleanup.delete_impact_response(repo_id))
        delete_with = [(row["repo_id"], row["cache_path"]) for row in impact["delete_with"]]
    return asyncio.run(
        deletion.delete_cached_model_response(repo_id, delete_with = delete_with, **kwargs)
    )


@pytest.mark.parametrize("target", [PREQUANT_REPO, QWEN_BASE])
def test_a_confirmed_pair_is_deleted_by_one_request(pair_cache, target):
    before = _cached(pair_cache)
    with pytest.raises(HTTPException, match = "Delete those models first"):
        _group_delete(target, [])
    assert _cached(pair_cache) == before
    assert _group_delete(target)["repo_id"] == target
    assert _cached(pair_cache) == set()
    assert not deletion.downloads.registry._deleting


@pytest.mark.parametrize("named", ["unrelated", "other copy"])
def test_a_client_cannot_lift_the_guard_with_names_the_server_did_not_list(pair_cache, named):
    _hf_snapshot(pair_cache, "someone/chat", {"model.safetensors": "x"})
    before = _cached(pair_cache)
    copy = (
        ("someone/chat", str(pair_cache / "models--someone--chat"))
        if named == "unrelated"
        else (PREQUANT_REPO, "/elsewhere/models--unsloth--Qwen-Image-2.1-FP8")
    )
    with pytest.raises(HTTPException) as excinfo:
        _group_delete(QWEN_BASE, [copy])
    assert excinfo.value.status_code == 409
    assert _cached(pair_cache) == before


def test_an_unrelated_name_beside_the_listed_one_is_left_alone(pair_cache):
    _hf_snapshot(pair_cache, "someone/chat", {"model.safetensors": "x"})
    _group_delete(
        QWEN_BASE,
        [
            (PREQUANT_REPO, str(pair_cache / f"models--{PREQUANT_REPO.replace('/', '--')}")),
            ("someone/chat", str(pair_cache / "models--someone--chat")),
        ],
    )
    assert _cached(pair_cache) == {"models--someone--chat"}


@pytest.mark.parametrize("target", [PREQUANT_REPO, QWEN_BASE])
@pytest.mark.parametrize("busy", ["loaded", "downloading", "read-only"])
def test_a_group_with_a_busy_member_deletes_nothing(monkeypatch, pair_cache, busy, target):
    before = _cached(pair_cache)
    if busy == "loaded":
        monkeypatch.setattr(
            deletion, "_llama_cpp_blocks_delete", lambda repo_id, _variant: repo_id == QWEN_BASE
        )
    elif busy == "downloading":
        registry = deletion.downloads.registry
        begin = registry.begin_delete
        monkeypatch.setattr(
            registry,
            "begin_delete",
            lambda key, variant = None: key != QWEN_BASE and begin(key, variant),
        )
    else:
        access = deletion.os.access
        monkeypatch.setattr(
            deletion.os,
            "access",
            lambda path, mode: not str(path).endswith("Qwen-Image-2.1") and access(path, mode),
        )
    with pytest.raises(HTTPException) as excinfo:
        _group_delete(target)
    assert excinfo.value.status_code in (400, 409)
    assert _cached(pair_cache) == before
    assert not deletion.downloads.registry._deleting


def test_the_whole_group_stays_reserved_until_the_last_delete(monkeypatch, pair_cache):
    registry = deletion.downloads.registry
    delete, held = deletion._delete_cached_model_blocking, []

    def spy(repo_id, *args, **kwargs):
        held.append((repo_id, set(registry._deleting)))
        assert not registry.claim_repository_owner(PREQUANT_REPO, object())[0]
        return delete(repo_id, *args, **kwargs)

    monkeypatch.setattr(deletion, "_delete_cached_model_blocking", spy)
    _group_delete(QWEN_BASE)
    both = {PREQUANT_REPO.lower(), QWEN_BASE.lower()}
    assert held == [(PREQUANT_REPO, both), (QWEN_BASE, both)]


@pytest.mark.parametrize("event", ["failure", "load", "download"])
def test_a_base_survives_whatever_happens_between_two_deletes(monkeypatch, pair_cache, event):
    delete = deletion._delete_cached_model_blocking
    after = []

    def interrupted(repo_id, *args, **kwargs):
        if event == "failure":
            raise HTTPException(status_code = 500, detail = "disk error")
        result = delete(repo_id, *args, **kwargs)
        after.append(repo_id)
        if event == "download" and len(after) == 1:
            _hf_snapshot(
                pair_cache, "unsloth/Qwen-Image-2.1-GGUF", {"qwen-image-2.1-Q4_K_M.gguf": "g"}
            )
        return result

    monkeypatch.setattr(deletion, "_delete_cached_model_blocking", interrupted)
    if event == "load":
        monkeypatch.setattr(
            deletion,
            "_llama_cpp_blocks_delete",
            lambda repo_id, _v: bool(after) and repo_id == QWEN_BASE,
        )
    with pytest.raises(HTTPException):
        _group_delete(QWEN_BASE)
    assert "models--unsloth--Qwen-Image-2.1" in _cached(pair_cache)
    assert not deletion.downloads.registry._deleting


def test_a_base_stored_as_its_artifact_mirror_goes_with_its_dependent(pair_cache):
    """The page names the upstream id, but the files sit under the mirror's folder."""
    before = _cached(pair_cache)
    _hf_snapshot(
        pair_cache,
        "unsloth/Z-Image-GGUF",
        {
            "model_index.json": "{}",
            "transformer/diffusion_pytorch_model.safetensors": "dit",
            "vae/diffusion_pytorch_model.safetensors": "vae",
        },
    )
    _hf_snapshot(pair_cache, "someone/Z-Image-GGUF", {"z-image-Q4_K_M.gguf": "g"})
    impact = asyncio.run(companion_cleanup.delete_impact_response("Tongyi-MAI/Z-Image"))
    assert impact["blocked_by"] == ["someone/Z-Image-GGUF"]
    assert [row["repo_id"] for row in impact["delete_with"]] == ["someone/Z-Image-GGUF"]
    _group_delete("Tongyi-MAI/Z-Image")
    assert _cached(pair_cache) == before


def test_a_dependent_loaded_under_its_upstream_id_refuses_the_group(monkeypatch, pair_cache):
    """A pipeline reports the id it was picked by, not the mirror holding its files."""
    before = _cached(pair_cache)
    monkeypatch.setattr(
        deletion,
        "_diffusion_blocks_delete",
        lambda repo_id: "Unload the model before deleting"
        if repo_id == "Qwen/Qwen-Image-2.1"
        else None,
    )
    with pytest.raises(HTTPException, match = "Unload the model"):
        _group_delete(PREQUANT_REPO)
    assert _cached(pair_cache) == before


@pytest.mark.parametrize("flux3_cache", ["with_mirror"], indirect = True)
def test_a_leftover_copy_that_still_needs_the_target_is_listed_too(flux3_cache):
    """Otherwise the group removes the full copy and is then refused on the target."""
    target = f"{RETIRED_COPY}-FP8"
    _flux3_snapshot(flux3_cache, RETIRED_COPY, missing = ("vae",))
    _hf_snapshot(flux3_cache.parent / "earlier", RETIRED_COPY, {"modular_model_index.json": "{}"})
    impact = asyncio.run(companion_cleanup.delete_impact_response(target))
    assert impact["blocked_by"] == [RETIRED_COPY]
    assert len(impact["delete_with"]) == 2
    _group_delete(target)
    assert not _cached(flux3_cache) and not _cached(flux3_cache.parent / "earlier")


def test_a_dependent_that_appears_before_the_reservation_refuses_the_group(monkeypatch, pair_cache):
    registry, begin = deletion.downloads.registry, deletion.downloads.registry.begin_delete

    def install_then_reserve(key, variant = None):
        if len(_cached(pair_cache)) == 2:
            _hf_snapshot(
                pair_cache, "unsloth/Qwen-Image-2.1-GGUF", {"qwen-image-2.1-Q4_K_M.gguf": "g"}
            )
        return begin(key, variant)

    monkeypatch.setattr(registry, "begin_delete", install_then_reserve)
    with pytest.raises(HTTPException) as excinfo:
        _group_delete(QWEN_BASE)
    assert excinfo.value.status_code == 409
    assert len(_cached(pair_cache)) == 3


@pytest.fixture
def flux3_cache(monkeypatch, tmp_path, request):
    from hub.utils import hf_cache_state, inventory_scan
    from utils import hf_cache_settings

    cache = tmp_path / "active"
    if getattr(request, "param", "with_mirror") == "with_mirror":
        _hf_snapshot(
            cache, f"{RETIRED_COPY}-FP8", {"flux-3-image-klein-FP8.safetensors": "weights"}
        )
    paths = hf_cache_settings.HuggingFaceCachePaths(tmp_path, cache, tmp_path / "xet", "studio")
    monkeypatch.setattr(hf_cache_settings, "get_hf_cache_paths", lambda: paths)

    def roots(scan_errors = None):
        return [root for root in (cache, tmp_path / "earlier") if root.is_dir()]

    monkeypatch.setattr(inventory_scan, "hf_cache_roots", roots)
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", roots)
    monkeypatch.setattr(
        cache_inventory, "all_hf_cache_scans", inventory_scan._compute_all_hf_cache_scans
    )
    return cache


def _complete_cached_load(monkeypatch, request):
    from core.inference import diffusion

    backend = diffusion.DiffusionBackend()
    backend._loading = diffusion._LoadingState(request.model_path, request.base_repo)
    monkeypatch.setattr("utils.torch_warmup.gate_torch_stack_import", lambda *_: None)
    monkeypatch.setattr(
        backend, "_target_for_ordinal", lambda *_: SimpleNamespace(device = "mps", backend = "mps")
    )
    assembled = {}
    monkeypatch.setattr(backend, "load_pipeline", lambda **kwargs: assembled.update(kwargs))
    backend._run_load(
        repo_id = request.model_path,
        gguf_filename = request.gguf_filename,
        model_kind = request.model_kind,
        base_repo = request.base_repo,
        local_files_only = True,
        transformer_quant = request.transformer_quant,
        text_encoder_quant = request.text_encoder_quant,
        _load_token = backend._load_token,
    )
    assert backend._loading is None, backend._loading.error
    return assembled


@pytest.mark.parametrize("suffix", ["", "-base"])
@pytest.mark.parametrize("by_id", [True, False], ids = ["id", "snapshot"])
@pytest.mark.parametrize("single", [False, True], ids = ["pipeline", "root"])
def test_a_complete_retired_full_copy_does_not_pin_its_mirror(
    monkeypatch, flux3_cache, suffix, by_id, single
):
    from models.inference import DiffusionLoadRequest

    copy = RETIRED_COPY + suffix
    snapshot = _flux3_snapshot(flux3_cache, copy)
    mirror = f"{copy}-FP8"
    if suffix:
        _hf_snapshot(flux3_cache, mirror, {"flux-3-image-klein-base-FP8.safetensors": "weights"})
        _flux3_snapshot(flux3_cache.parent / "earlier", copy)
    source = copy if by_id else str(snapshot)
    request = DiffusionLoadRequest(
        model_path = source,
        model_kind = "single_file" if single else "pipeline",
        gguf_filename = "model.safetensors" if single else None,
    )
    assembled = _complete_cached_load(monkeypatch, request)
    assert (assembled["base_repo"], assembled["_fetch_base"]) == (source, source)
    assert assembled["gguf_filename"] is None
    assert copy not in companion_assets.read_companion_links()
    encoder_dependents = companion_cleanup.companion_dependents("unsloth/Qwen3-VL-4B-Instruct-GGUF")
    assert copy not in encoder_dependents and mirror in encoder_dependents

    mirror_dir = flux3_cache / f"models--{mirror.replace('/', '--')}"
    result = deletion._delete_cached_model_blocking(mirror, None, None, str(mirror_dir))
    assert result["status"] == "deleted"
    assert not mirror_dir.exists()
    assert (snapshot / "vae/diffusion_pytorch_model.safetensors").is_file()


@pytest.mark.parametrize("flux3_cache", ["without_mirror"], indirect = True)
@pytest.mark.parametrize(
    "suffix,samples",
    [
        (
            "",
            ("fp8_fox_1024_s0.png", "fp8_tea_tin.png", "int8_fox_1024_s0.png", "int8_tea_tin.png"),
        ),
        (
            "-base",
            (
                "fp8_eval_steampunk_watch.png",
                "fp8_eval_text_rendering.png",
                "int8_eval_steampunk_watch.png",
                "int8_eval_text_rendering.png",
            ),
        ),
    ],
    ids = ["distilled", "base"],
)
def test_a_complete_retired_copy_allows_deleting_the_whole_download(flux3_cache, suffix, samples):
    copy = RETIRED_COPY + suffix
    snapshot = _flux3_snapshot(flux3_cache, copy)
    mirror = f"{copy}-FP8"
    stem = copy.split("/")[-1]
    files = {
        path.relative_to(snapshot).as_posix(): path.read_text()
        for folder in ("text_encoder", "transformer", "vae")
        for path in (snapshot / folder).iterdir()
    }
    files.update(
        dict.fromkeys((".gitattributes", "LICENSE.md", "NOTICE.md", "README.md"), "metadata")
    )
    files.update(dict.fromkeys((f"samples/{name}" for name in samples), "image"))
    files.update(
        dict.fromkeys(
            (
                f"{stem}-{kind}.safetensors"
                for kind in (
                    "FP8",
                    "INT8",
                    "INT8-ConvRot",
                    "text_encoder-FP8",
                    "text_encoder-INT8-ConvRot",
                )
            ),
            "weights",
        )
    )
    files["modular_model_index.json"] = (snapshot / "modular_model_index.json").read_text()
    assert len(files) == 34
    downloaded = _hf_snapshot(flux3_cache, mirror, files)
    result = deletion._delete_cached_model_blocking(mirror, None, None, str(downloaded.parents[1]))
    assert result["status"] == "deleted"
    assert not downloaded.exists()
    from core.inference.diffusion_families import retired_copy_loads_from_disk

    assert retired_copy_loads_from_disk(copy) and retired_copy_loads_from_disk(str(snapshot))


@pytest.mark.parametrize("suffix", ["", "-base"])
def test_an_explicit_mirror_load_of_the_retired_root_keeps_it_pinned(
    monkeypatch, flux3_cache, suffix
):
    from models.inference import DiffusionLoadRequest
    from numpy import zeros
    from safetensors.numpy import save_file

    copy = RETIRED_COPY + suffix
    mirror = f"{copy}-FP8"
    snapshot = _flux3_snapshot(flux3_cache, copy)
    mirror_snapshot = _flux3_snapshot(flux3_cache, mirror, "companion")
    time_key = "time_in.in_layer.weight" if suffix else "ref_time_in.in_layer.weight"
    save_file(
        {"emb_in.image.weight": zeros(1, dtype = "float32"), time_key: zeros(1, dtype = "float32")},
        str((snapshot / "model.safetensors").resolve()),
    )
    assert companion_cleanup.companion_dependents(mirror) == []
    request = DiffusionLoadRequest(
        model_path = copy,
        model_kind = "single_file",
        gguf_filename = "model.safetensors",
        base_repo = mirror,
    )
    assembled = _complete_cached_load(monkeypatch, request)
    assert assembled["gguf_filename"] == "model.safetensors"
    assert (assembled["base_repo"], assembled["_fetch_base"]) == (mirror, mirror)
    assert companion_assets.read_companion_links()[copy] == [mirror]
    with pytest.raises(HTTPException, match = copy) as exc:
        deletion._delete_cached_model_blocking(mirror, None, None, str(mirror_snapshot.parents[1]))
    assert exc.value.status_code == 400 and mirror_snapshot.is_dir()


def test_a_complete_retired_copy_keeps_its_shared_blob_after_mirror_delete(flux3_cache):
    shared = pytest.importorskip("huggingface_hub.utils._shared_blobs")
    snapshot = _flux3_snapshot(flux3_cache, RETIRED_COPY)
    vae = snapshot / "vae/diffusion_pytorch_model.safetensors"
    mirror = f"{RETIRED_COPY}-FP8"
    mirror_dir = flux3_cache / f"models--{mirror.replace('/', '--')}"
    for blob in (vae.resolve(), mirror_dir / "blobs/main-0"):
        assert shared.publish_blob_to_shared_store(
            blob_path = str(blob), xet_hash = "a" * 64, cache_dir = flux3_cache, expected_size = 7
        )
    result = deletion._delete_cached_model_blocking(mirror, None, None, str(mirror_dir))
    assert result["status"] == "deleted"
    assert vae.read_text() == "weights"


@pytest.mark.parametrize(
    "missing",
    [
        ("vae",),
        ("text_encoder/model-00002-of-00002.safetensors",),
        ("transformer/diffusion_pytorch_model-00002-of-00002.safetensors",),
    ],
)
def test_an_incomplete_retired_full_copy_still_pins_its_mirror(flux3_cache, missing):
    _flux3_snapshot(flux3_cache, RETIRED_COPY, "older")
    _flux3_snapshot(flux3_cache, RETIRED_COPY, missing = missing)
    mirror = f"{RETIRED_COPY}-FP8"
    mirror_dir = flux3_cache / f"models--{mirror.replace('/', '--')}"
    with pytest.raises(HTTPException, match = RETIRED_COPY) as exc:
        deletion._delete_cached_model_blocking(mirror, None, None, str(mirror_dir))
    assert exc.value.status_code == 400 and mirror_dir.is_dir()


def test_only_a_retired_pipeline_manifest_pins_without_a_denoiser(flux3_cache):
    mirror = f"{RETIRED_COPY}-FP8"
    config = {"text_encoder/config.json": "{}"}
    manifest = {"modular_model_index.json": '{"_class_name":"Flux3ModularPipeline"}'}
    _hf_snapshot(flux3_cache, RETIRED_COPY, config)
    _hf_snapshot(flux3_cache, "other/flux-3-image-klein", manifest)
    assert companion_cleanup.companion_dependents(mirror) == []
    _hf_snapshot(flux3_cache, RETIRED_COPY, manifest, "after")
    assert companion_cleanup.companion_dependents(mirror) == [RETIRED_COPY]


@pytest.mark.parametrize("earlier_cache", [False, True])
def test_a_complete_main_does_not_hide_an_incomplete_retired_snapshot(flux3_cache, earlier_cache):
    old_cache = flux3_cache.parent / "earlier" if earlier_cache else flux3_cache
    _flux3_snapshot(old_cache, RETIRED_COPY, "older", missing = ("vae",))
    _flux3_snapshot(flux3_cache, RETIRED_COPY)
    assert companion_cleanup.companion_dependents(f"{RETIRED_COPY}-FP8") == [RETIRED_COPY]


@pytest.mark.parametrize(
    "extra", ["other.safetensors", "split_files/other.safetensors", "split_files/other.gguf"]
)
def test_a_single_file_in_a_complete_retired_copy_still_pins_its_mirror(flux3_cache, extra):
    from core.inference import diffusion
    from models.inference import DiffusionLoadRequest

    _flux3_snapshot(flux3_cache, RETIRED_COPY, extra = extra)
    mirror = f"{RETIRED_COPY}-FP8"
    assert companion_cleanup.companion_dependents(mirror) == [RETIRED_COPY]
    upstream = "black-forest-labs/flux-3-image-klein"
    request = DiffusionLoadRequest(model_path = RETIRED_COPY, gguf_filename = extra, base_repo = upstream)
    assert (request.model_path, request.gguf_filename) == (RETIRED_COPY, extra)
    family = diffusion.detect_family_for_pick(request.model_path, request.gguf_filename)
    base = diffusion._resolve_base_repo(
        request.model_path, request.base_repo, family, None, request.gguf_filename
    )
    assert diffusion.prefer_ungated_mirror(base) == mirror


def test_a_separate_vae_does_not_make_a_retired_pipeline_depend_on_its_mirror(flux3_cache):
    from numpy import zeros
    from safetensors.numpy import save_file

    snapshot = _flux3_snapshot(flux3_cache, RETIRED_COPY, extra = "extra-vae.safetensors")
    save_file(
        {"encoder.conv_in.weight": zeros(1), "decoder.conv_out.weight": zeros(1)},
        str((snapshot / "extra-vae.safetensors").resolve()),
    )
    assert companion_cleanup.companion_dependents(f"{RETIRED_COPY}-FP8") == []


def test_non_pick_entries_leave_the_retired_copy_self_contained(flux3_cache):
    snapshot = _flux3_snapshot(flux3_cache, RETIRED_COPY)
    scans = cache_inventory.all_hf_cache_scans()
    (snapshot / "._x.safetensors").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00")
    (snapshot / "missing.safetensors").symlink_to(snapshot / "missing")
    (snapshot.parent / "not-a-snapshot").touch()
    assert companion_cleanup.companion_dependents(f"{RETIRED_COPY}-FP8", scans) == []


def test_a_complete_retired_copy_keeps_recorded_links_and_other_dependents(flux3_cache):
    from core.inference import diffusion

    snapshot = _flux3_snapshot(flux3_cache, RETIRED_COPY)
    base = "someone/custom-base"
    family = diffusion.detect_family_for_pick(RETIRED_COPY)
    base_path = str(_hf_snapshot(flux3_cache, base, {"model_index.json": "{}"}))
    assert diffusion._resolve_base_repo(str(snapshot), base_path, family, None) == base_path
    assert companion_cleanup.companion_dependents(base) == [RETIRED_COPY]
    other = f"{RETIRED_COPY}-GGUF"
    _hf_snapshot(flux3_cache, other, {"flux-3-image-klein-Q4_K_M.gguf": "weights"})
    assert companion_cleanup.companion_dependents(f"{RETIRED_COPY}-FP8") == [other]


def test_a_retired_snapshot_with_a_missing_blob_or_bad_main_pins_its_mirror(
    monkeypatch, flux3_cache
):
    from huggingface_hub import try_to_load_from_cache

    snapshot = _flux3_snapshot(flux3_cache, RETIRED_COPY)
    mirror = f"{RETIRED_COPY}-FP8"
    scans = cache_inventory.all_hf_cache_scans()
    iterdir = Path.iterdir

    def reject_snapshots(path):
        if path == snapshot.parent:
            raise PermissionError(path)
        return iterdir(path)

    with monkeypatch.context() as unreadable:
        unreadable.setattr(Path, "iterdir", reject_snapshots)
        assert companion_cleanup.companion_dependents(mirror, scans) == [RETIRED_COPY]
    ref = snapshot.parents[1] / "refs" / "main"
    ref.write_text("main\n")
    assert (
        try_to_load_from_cache(RETIRED_COPY, "modular_model_index.json", cache_dir = flux3_cache)
        is None
    )
    assert companion_cleanup.companion_dependents(mirror) == [RETIRED_COPY]
    ref.write_text("main")
    shard = snapshot / "text_encoder/model-00002-of-00002.safetensors"
    shard.resolve().unlink()
    assert companion_cleanup.companion_dependents(mirror) == [RETIRED_COPY]
