# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Optional

from hub.utils import companion_assets as assets
from hub.utils.model_files_here import (
    ModelFilesHere,
    _encoder_files,
    _is_weight,
    _vae_files,
    _weight_folders,
)

_INDEXES = ("model_index.json", "modular_model_index.json")


@dataclass(frozen = True)
class PartRepo:
    part_of: str
    missing: tuple[str, ...]


@lru_cache(maxsize = None)
def _models_of() -> dict[str, tuple[tuple[Any, str], ...]]:
    weights: dict[str, dict[str, Any]] = {}
    encoders: dict[str, dict[str, Any]] = {}
    for _kind, fam in assets._family_tables():
        base = str(getattr(fam, "base_repo", "") or "")
        rows = [(base, repo) for _scheme, repo in getattr(fam, "prequant_repos", ()) or ()]
        rows += [
            (own, repo) for own, _scheme, repo in getattr(fam, "prequant_variant_repos", ()) or ()
        ]
        for own, repo in rows:
            weights.setdefault(assets._normalise(repo), {}).setdefault(own, fam)
        rows = [(base, row[2]) for row in getattr(fam, "te_prequant_repos", ()) or ()]
        rows += [(row[0], row[3]) for row in getattr(fam, "te_prequant_variant_repos", ()) or ()]
        for own, repo in rows:
            encoders.setdefault(assets._normalise(repo), {}).setdefault(own, fam)
    return {
        repo: tuple((fam, own) for own, fam in found.items())
        for repo, found in {**encoders, **weights}.items()
    }


def _ids(names: Iterable[str]) -> set[str]:
    return {assets._normalise(name) for name in assets._with_mirrors(names)}


def _model_ids(repo_key: str) -> set[str]:
    return _ids(own for _fam, own in _models_of().get(repo_key, ()))


def _official(repo_id: str) -> str:
    from core.inference.diffusion_families import _ALL_MIRROR_PAIRS, mirror_repo

    key = assets._normalise(repo_id)
    own = next((up for up, _mirror in _ALL_MIRROR_PAIRS if up.lower() == key), repo_id)
    return mirror_repo(own) or own


class PartRepos:
    def __init__(self, cache_scans: Iterable[Any]):
        self._scans = list(cache_scans or ())
        self._table = assets._hosted_component_table()
        self._kinds = {
            key: {kind for _registry, _family, kind in owners}
            for key, owners in assets._cached_hosted_owners(self._table, self._scans).items()
        }
        self._here = ModelFilesHere(self._scans)

    def _is_read_by(self, key: str, models: Iterable[str]) -> bool:
        from hub.services.models.common import _is_main_gguf_filename

        own = {blob for blob, _size in self._here.files(key).values()}
        for model in models:
            quants = [name for name in self._here.files(model) if _is_main_gguf_filename(name)]
            if own & self._here.elsewhere(model, quants).keys():
                return True
        return False

    def belongs_to(
        self,
        repo_id: str,
        models: Iterable[str],
        *,
        media: Optional[Iterable[str]] = None,
    ) -> bool:
        """Whether one of ``models`` is what these files are for; only ``media`` are asked what they read."""
        models = list(models)
        key, ids = assets._normalise(repo_id), _ids(models)
        if key not in self._table or key in map(assets._normalise, models):
            return False
        # Delete keeps a repository with weights it does not know, so its row has to stay too.
        if any(map(assets.repo_holds_denoiser, self._here._repos.get(key, ()))):
            return False
        if _model_ids(key) & ids:
            return True
        # Weights belong to their own model alone; a family shares only its encoders and VAE.
        return assets._HOSTED_DENOISER not in self._kinds.get(key, ()) and self._is_read_by(
            key, models if media is None else media
        )

    def needed(self, media: Iterable[str]) -> set[str]:
        """The repositories some model here depends on. Only media models can, and asking the others is slow."""
        asked = {*self._table, *assets._base_families(), *map(assets._normalise, media)}
        repos = [repo for key, found in self._here._repos.items() if key in asked for repo in found]
        return set(assets.required_companion_bases([SimpleNamespace(repos = repos)]))

    def has_weights(self, repo_id: str) -> bool:
        return any(map(_is_weight, self._here.files(repo_id)))

    def alone(self, repo_id: str) -> PartRepo:
        key = assets._normalise(repo_id)
        found = _models_of().get(key, ())
        own = self._here.files(key)
        # LTX-2.3-FP8 can hold a whole checkpoint, which lacks nothing named here.
        whole = any(
            _is_weight(name) and "/" not in name and name not in self._table.get(key, ())
            for name in own
        )
        if whole or not found:
            return PartRepo("", ())
        fam, base = found[0]
        here, ids = self._here, _model_ids(key) | {key}
        folders = set().union(*(_weight_folders(here.files(model)) for model in ids))
        encoders = _encoder_files(fam, base)
        has = {
            "model": assets._HOSTED_DENOISER in self._kinds.get(key, ())
            or bool(folders & {"transformer", "unet"}),
            "text_encoder": all(
                slot in folders or here._first(files) for slot, files in encoders.items()
            )
            if encoders
            else any(name.startswith("text_encoder") for name in folders),
            "vae": "vae" in folders or bool(here._first(_vae_files(fam, base))),
            "settings": any(name in here.files(model) for model in ids for name in _INDEXES),
        }
        return PartRepo(_official(base), tuple(part for part, there in has.items() if not there))
