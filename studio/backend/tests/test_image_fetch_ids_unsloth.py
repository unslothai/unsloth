# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.inference import diffusion_families as df
from core.inference.diffusion_families import (
    _FAMILIES,
    _UNGATED_MIRROR_PAIRS,
    canonical_base,
    detect_family,
    mirror_repo,
    prefer_ungated_mirror,
    sd_cpp_text_encoder_candidates,
    upstream_is_gated,
)

_LICENCE_BLOCKED: dict[str, str] = {
    # Tencent's licence excludes the EU, UK and South Korea, which a public mirror cannot honour.
    "hunyuanvideo-community/hunyuanimage-2.1-diffusers": "territory-restricted licence",
}
_UNMIRRORED: dict[str, str] = {
    "lodestones/chroma1-hd": "Chroma",
    "circlestone-labs/anima-base-v1.0-diffusers": "Anima",
    "minimaxai/minimax-h3-image": "MiniMax-H3-Image",
    "nvidia/qwen-image-flash": "Qwen-Image-Flash",
    "ideogram-ai/ideogram-4.6-dev": "Ideogram 4.6",
    "ideogram-ai/ideogram-4.6-dev-fp8": "Ideogram 4.6",
    "ideogram-ai/ideogram-4.6-dev-nf4": "Ideogram 4.6",
}

# Not licence-blocked: no unsloth GGUF yet; companions come from unsloth/FLUX.1-Krea-dev and unsloth/Krea-2-Turbo.
_THIRD_PARTY_DENOISER_ROWS: frozenset[str] = frozenset(
    {"quantstack/flux.1-krea-dev-gguf", "vantagewithai/krea-2-turbo-gguf"}
)

# No family table names card-tag-only variants, so their bases come from the card tag.
_CARD_BASES: dict[str, str] = {
    "unsloth/Z-Image-Turbo-GGUF": "Tongyi-MAI/Z-Image-Turbo",
    "unsloth/Z-Image-Turbo-unsloth-bnb-4bit": "Tongyi-MAI/Z-Image-Turbo",
    "unsloth/Z-Image-GGUF": "Tongyi-MAI/Z-Image",
    "unsloth/Qwen-Image-2.1-GGUF": "Qwen/Qwen-Image-2.1",
    "unsloth/Qwen-Image-2.1-Turbo-GGUF": "Qwen/Qwen-Image-2.1-Turbo",
    "unsloth/Qwen-Image-2512-GGUF": "Qwen/Qwen-Image-2512",
    "unsloth/Qwen-Image-2512-unsloth-bnb-4bit": "Qwen/Qwen-Image-2512",
    "unsloth/Qwen-Image-GGUF": "Qwen/Qwen-Image",
    "unsloth/Qwen-Image-Edit-GGUF": "Qwen/Qwen-Image-Edit",
    "unsloth/Qwen-Image-Edit-2509-GGUF": "Qwen/Qwen-Image-Edit-2509",
    "unsloth/Qwen-Image-Edit-2511-GGUF": "Qwen/Qwen-Image-Edit-2511",
    "unsloth/Qwen-Image-Layered-GGUF": "Qwen/Qwen-Image-Layered",
    "unsloth/FLUX.1-schnell-GGUF": "black-forest-labs/FLUX.1-schnell",
    "unsloth/FLUX.1-dev-GGUF": "black-forest-labs/FLUX.1-dev",
    "QuantStack/FLUX.1-Krea-dev-GGUF": "black-forest-labs/FLUX.1-Krea-dev",
    "vantagewithai/Krea-2-Turbo-GGUF": "krea/Krea-2-Turbo",
    "unsloth/FLUX.1-Kontext-dev-GGUF": "black-forest-labs/FLUX.1-Kontext-dev",
    "unsloth/FLUX.2-dev-GGUF": "black-forest-labs/FLUX.2-dev",
    "unsloth/FLUX.2-klein-4B-GGUF": "black-forest-labs/FLUX.2-klein-4B",
    "unsloth/FLUX.2-klein-9B-GGUF": "black-forest-labs/FLUX.2-klein-9B",
    "unsloth/FLUX.2-klein-base-4B-GGUF": "black-forest-labs/FLUX.2-klein-base-4B",
    "unsloth/FLUX.2-klein-base-9B-GGUF": "black-forest-labs/FLUX.2-klein-base-9B",
    "unsloth/flux-3-image-klein-GGUF": "black-forest-labs/flux-3-image-klein",
    "unsloth/flux-3-image-klein-base-GGUF": "black-forest-labs/flux-3-image-klein-base",
    "unsloth/MOSS-Image-SFT-GGUF": "OpenMOSS-Team/MOSS-Image-SFT",
    "unsloth/MOSS-Image-Base-GGUF": "OpenMOSS-Team/MOSS-Image-Base",
    "unsloth/MiniMax-H3-Image-GGUF": "MiniMaxAI/MiniMax-H3-Image",
}

# No mirror repo: diffusers folders live in the unsloth -FP8 repo if any, else -GGUF.
_NEW_PAIRS = (
    ("Qwen/Qwen-Image-2.1-Turbo", "unsloth/Qwen-Image-2.1-Turbo-FP8"),
    ("Qwen/Qwen-Image-Edit", "unsloth/Qwen-Image-Edit-GGUF"),
    ("Qwen/Qwen-Image-Edit-2509", "unsloth/Qwen-Image-Edit-2509-GGUF"),
    ("Qwen/Qwen-Image-Layered", "unsloth/Qwen-Image-Layered-GGUF"),
    ("Tongyi-MAI/Z-Image", "unsloth/Z-Image-GGUF"),
    ("OpenMOSS-Team/MOSS-Image-SFT", "unsloth/MOSS-Image-SFT-FP8"),
    ("OpenMOSS-Team/MOSS-Image-Base", "unsloth/MOSS-Image-Base-FP8"),
)

# ComfyUI-built repacks: no image load may fetch one, even via the legacy-cache fallback.
_COMFY_MADE: frozenset[str] = frozenset(
    {
        "unsloth/flux-text-encoders",
        "unsloth/qwen-image-comfyui",
        "unsloth/flux.2-vae",
        "unsloth/flux.2-dev-comfyui",
        "unsloth/z-image-turbo-comfyui",
        "unsloth/flux.2-klein-9b-comfyui",
    }
)


def _is_comfy(repo: str) -> bool:
    r = repo.lower()
    return (
        r in _COMFY_MADE
        or r.startswith(("comfy-org/", "comfyanonymous/"))
        or "comfyui" in r
        or "comfy" in r.split("/")[0]
    )


@pytest.fixture(autouse = True)
def _fresh_install(monkeypatch):
    monkeypatch.setattr(df, "_upstream_is_cached", lambda repo_id, files = None, **_k: False)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_NO_MIRROR", raising = False)


def _fetch_id(repo: str) -> str:
    return prefer_ungated_mirror(repo)


def _allowed(repo: str) -> bool:
    if _is_comfy(repo):
        return False
    r = repo.lower()
    return r.startswith("unsloth/") or r in _LICENCE_BLOCKED or r in _UNMIRRORED


def _family_fetch_ids() -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []

    def add(fam, role, repo):
        if repo:
            rows.append((fam.name, role, repo, _fetch_id(repo)))

    for fam in _FAMILIES:
        add(fam, "base_repo", fam.base_repo)
        for repo in fam.named_variant_bases:
            add(fam, "named_variant", repo)
        for _scheme, repo in fam.prequant_repos:
            add(fam, "prequant", repo)
        for base, _scheme, repo in fam.prequant_variant_repos:
            add(fam, "prequant_variant_base", base)
            add(fam, "prequant_variant", repo)
        for _scheme, _component, repo, *_built_as in fam.te_prequant_repos:
            add(fam, "te_prequant", repo)
        for repo in fam.train_base_repos:
            add(fam, "train_base", repo)
        add(fam, "deploy_base", fam.deploy_base_repo)
        for training, inference in fam.deploy_base_repos:
            add(fam, "deploy_base", training)
            add(fam, "deploy_base", inference)
        for base, _config in fam.mlx_model_config_by_base:
            add(fam, "mlx_base", base)
    return rows


def _sd_cpp_fetch_ids() -> list[tuple[str, str, str, str]]:
    from core.inference.sd_cpp_backend import _fetch_repo_map

    rows: list[tuple[str, str, str, str]] = []
    for fam in _FAMILIES:
        specs = []
        if fam.sd_cpp_vae:
            specs.append((fam.sd_cpp_vae[0], fam.sd_cpp_vae[1], "vae"))
        specs.extend(sd_cpp_text_encoder_candidates(fam))
        fetch = _fetch_repo_map(specs, None)
        rows.extend((fam.name, f"sd_cpp:{kind}", repo, fetch[repo]) for repo, _f, kind in specs)
    return rows


def test_new_mirror_pairs_round_trip():
    for upstream, mirror in _NEW_PAIRS:
        assert (upstream, mirror) in _UNGATED_MIRROR_PAIRS
        assert mirror_repo(upstream) == mirror
        assert mirror_repo(upstream.lower()) == mirror
        assert canonical_base(mirror) == upstream
        # Ungated upstreams: the mirror must not override a user's cache.
        assert not upstream_is_gated(upstream)
        assert _fetch_id(upstream) == mirror


def test_every_image_family_fetch_id_is_unsloth():
    bad = [row for row in _family_fetch_ids() if not _allowed(row[3])]
    assert not bad, "image family fetch ids outside unsloth/*:\n" + "\n".join(map(str, bad))


def test_every_sd_cpp_asset_fetch_id_is_unsloth():
    rows = _sd_cpp_fetch_ids()
    assert rows
    bad = [row for row in rows if not _allowed(row[3])]
    assert not bad, "sd-cli asset fetch ids outside unsloth/*:\n" + "\n".join(map(str, bad))


def test_moss_image_components_come_from_its_fp8_repos():
    fam = detect_family("OpenMOSS-Team/MOSS-Image-SFT")
    assert fam is not None and fam.name == "moss-image"
    assert fam.base_repo == "OpenMOSS-Team/MOSS-Image-SFT"
    for variant in ("SFT", "Base"):
        upstream, mirror = (
            f"OpenMOSS-Team/MOSS-Image-{variant}",
            f"unsloth/MOSS-Image-{variant}-FP8",
        )
        assert _fetch_id(upstream) == mirror
        assert df.mirror_hosts_artifacts(mirror)
    sd_cpp = {r[1]: r[3] for r in _sd_cpp_fetch_ids() if r[0] == "moss-image"}
    assert sd_cpp["sd_cpp:vae"] == "unsloth/MOSS-Image-SFT-FP8"
    assert fam.sd_cpp_tokenizer == ("unsloth/MOSS-Image-SFT-FP8", "tokenizer/tokenizer.json")


def test_layered_sd_cpp_vae_comes_from_the_mirror():
    fam = detect_family("", override = "qwen-image-layered")
    assert fam is not None and fam.sd_cpp_vae
    rows = [r for r in _sd_cpp_fetch_ids() if r[0] == "qwen-image-layered" and r[1] == "sd_cpp:vae"]
    assert rows and rows[0][3] == "unsloth/Qwen-Image-Layered-GGUF"


def _image_catalog() -> str:
    text = (
        Path(__file__).resolve().parents[2]
        / "frontend/src/features/model-picker/components/model-selector/model-catalog.ts"
    ).read_text(encoding = "utf-8")
    images = text.split("export const IMAGE_CATALOG", 1)[1].split("export const VIDEO_CATALOG", 1)[
        0
    ]
    # Comments name withdrawn repos; only live code counts.
    return re.sub(r"^\s*//.*$", "", images, flags = re.M)


def _catalog_rows() -> list[tuple[str, str]]:
    images = _image_catalog()
    rows = []
    for helper in ("gguf", "bf16Pipeline", "bf16Mirror", "fp8Pipeline", "bnb4bit", "bf16Single"):
        rows.extend((helper, repo) for repo in re.findall(helper + r'\(\s*"([^"]+)"', images))
    rows.extend(("prequantRepo", repo) for repo in re.findall(r'prequantRepo:\s*"([^"]+)"', images))
    assert len(rows) > 20, rows
    return rows


def _catalog_fetch_id(helper: str, repo: str) -> str:
    if helper == "bf16Mirror":
        return f"unsloth/{repo.split('/', 1)[1]}"
    return _fetch_id(repo)


def test_every_image_catalog_row_fetches_from_unsloth():
    bad = []
    for helper, repo in _catalog_rows():
        fetch = _catalog_fetch_id(helper, repo)
        if helper == "bf16Mirror":
            assert mirror_repo(repo) == fetch, repo
        if _allowed(fetch) or repo.lower() in _THIRD_PARTY_DENOISER_ROWS:
            continue
        bad.append((helper, repo, fetch))
    assert not bad, f"image catalog rows fetching outside unsloth/*: {bad}"


def test_every_quantised_catalog_row_takes_its_companions_from_unsloth():
    quantised = {repo for helper, repo in _catalog_rows() if helper in ("gguf", "bnb4bit")}
    unmapped = sorted(
        r for r in quantised if r not in _CARD_BASES and not r.lower().startswith("ideogram-ai/")
    )
    assert (
        not unmapped
    ), f"add the base_model card tag of these catalog rows to _CARD_BASES: {unmapped}"
    bad = []
    for repo, base in _CARD_BASES.items():
        fam = detect_family(repo)
        assert fam is not None, repo
        assert detect_family(base) is fam, (repo, base)
        fetch = _fetch_id(base)
        if not _allowed(fetch):
            bad.append((repo, base, fetch))
    assert not bad, f"companion bases fetched outside unsloth/*: {bad}"


def test_licence_allowlist_is_still_needed():
    ids = {row[2].lower() for row in _family_fetch_ids()} | {r.lower() for _h, r in _catalog_rows()}
    for repo in _LICENCE_BLOCKED:
        assert repo in ids, f"{repo} is no longer fetched; drop it from _LICENCE_BLOCKED"
        assert mirror_repo(repo) is None, f"{repo} is mirrored now; drop it from _LICENCE_BLOCKED"
    for repo in _UNMIRRORED:
        assert repo in ids, f"{repo} is no longer fetched; drop it from _UNMIRRORED"
        assert mirror_repo(repo) is None, f"{repo} is mirrored now; drop it from _UNMIRRORED"
    rows = {r.lower() for _h, r in _catalog_rows()}
    for repo in _THIRD_PARTY_DENOISER_ROWS:
        assert (
            repo in rows
        ), f"the catalog no longer offers {repo}; drop it from _THIRD_PARTY_DENOISER_ROWS"


def test_no_image_asset_names_a_comfy_repack():
    rows = _family_fetch_ids() + _sd_cpp_fetch_ids()
    bad = [r for r in rows if _is_comfy(r[2]) or _is_comfy(r[3])]
    assert not bad, bad
    image_assets = {r[2].lower() for r in rows} | {r[3].lower() for r in rows}
    for key, legacy in df._SD_CPP_LEGACY_SOURCES.items():
        assert key not in image_assets, (key, legacy)
        assert key not in _COMFY_MADE, key


def test_sd_cpp_text_encoders_are_unsloth_ggufs_or_official_files():
    for fam, role, repo, fetch in _sd_cpp_fetch_ids():
        if role == "sd_cpp:vae":
            continue
        assert fetch.lower().startswith("unsloth/") and not _is_comfy(fetch), (
            fam,
            role,
            repo,
            fetch,
        )


def test_every_sampling_grid_index_is_read_from_an_unsloth_repo(monkeypatch):
    from core.inference import diffusion_families as families
    from core.inference import sd_cpp_backend as bk

    monkeypatch.setattr(families, "_upstream_is_cached", lambda *a, **k: False)
    bases = {
        b
        for fam in families._FAMILIES
        if fam.name in bk._SAMPLE_SIGMAS_FAMILIES
        for b in (fam.base_repo, *(getattr(fam, "named_variant_bases", ()) or ()))
        if b
    }
    assert bases
    for base in sorted(bases):
        assert bk._grid_fetch_repo(base, None).lower().startswith("unsloth/"), base
