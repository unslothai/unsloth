# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a picture, video or audio model has on this computer outside its own repository. Reads the cache scan, never the Hub."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import re
from typing import Any, Optional

from hub.utils import companion_assets as assets
from loggers import get_logger

logger = get_logger(__name__)

_File = tuple[str, str]  # repository, name in it; both lower case
_Blobs = dict[str, int]  # blob -> bytes

_DENOISER = re.compile(r"^(transformer(_\d)?|unet(_\d)?)/")
_SCHEMES = ("int8", "fp8", "nvfp4")
_SHARD = re.compile(r"-\d{5}-of-\d{5}$")


def _is_weight(name: str) -> bool:
    return name.endswith(assets._WEIGHT_SUFFIXES)


def _file(repo_id: Any, name: Any) -> _File:
    return assets._normalise(str(repo_id)), str(name).lower()


def _current_files(repos: Iterable[Any]) -> dict[str, tuple[str, int]]:
    """Name -> (blob, bytes), each from the newest revision that has it, without weights that a newer one split anew."""
    from hub.services.models.cache_inventory import (
        _blob_key,
        _cached_repo_file_name,
        cached_repo_files,
    )

    def newest_first(revision: Any) -> tuple[bool, float]:
        main = "main" in (getattr(revision, "refs", None) or ())
        return main, float(getattr(revision, "last_modified", None) or 0)

    found: dict[str, tuple[str, int]] = {}
    seen: set[str] = set()
    for repo in repos:
        for revision in sorted(repo.revisions, key = newest_first, reverse = True):
            weights = set()
            for file in cached_repo_files(revision):
                name = _cached_repo_file_name(file).lower()
                stem = _SHARD.sub("", name.rpartition(".")[0]) if _is_weight(name) else ""
                if not name or name in found or stem in seen:
                    continue
                if stem:
                    weights.add(stem)
                key = _blob_key(file, f"{repo.repo_id}:{name}".lower())
                found[name] = (key, int(file.size_on_disk or 0))
            seen |= weights
    return found


def _families(repo_id: str, names: Iterable[str]) -> list[tuple[str, Any]]:
    found = assets._checkpoint_families(repo_id, names)
    if not found:
        return []
    return [(kind, fam) for kind, fam in assets._family_tables() if (kind, str(fam.name)) in found]


def _denoiser_files(
    fam: Any, base: str, scheme: str, has: Callable[[str], bool]
) -> list[list[_File]]:
    """For each denoiser of ``base`` the names its hosted file can have; the other models of a family have their own."""
    from core.inference.diffusion_families import family_prequant_repo
    from core.inference.diffusion_prequant import candidate_filenames_of, resolve_prequant_source
    from core.inference.video_denoiser_prequant import denoiser_components

    own = assets._normalise(assets._canonical(base))
    named = {str(row[0]).lower() for row in getattr(fam, "prequant_variant_repos", ()) or ()}
    if own not in named | {str(fam.base_repo).lower()}:
        return []
    hosted = family_prequant_repo(fam, scheme, base_repo = base)
    if not hosted or not has(hosted):
        return []
    found: list[list[_File]] = []
    for part in denoiser_components(fam):
        task = None if part == "transformer" else part
        source = resolve_prequant_source(fam, scheme, base_repo = base, task = task)
        if source is None or source.kind != "repo":
            return []
        found.append([_file(source.location, name) for name in candidate_filenames_of(source)])
    return found


def _encoder_files(fam: Any, base: str) -> dict[str, list[_File]]:
    """Text encoder -> its hosted files, the preferred first."""
    from core.inference.diffusion_te_prequant import (
        TE_INT8_CONVROT_FILES,
        family_te_int8_convrot,
        resolve_te_prequant_source,
        te_base_equivalent,
        te_candidate_filenames,
        te_variant_family_view,
    )
    from core.inference.video_ltx25 import LTX25_TE_HOSTED_FILE, LTX25_TE_HOSTED_REPO
    from core.inference.video_minimax_h3_te import H3_TE_QUANT_FILES, H3_TE_QUANT_REPO

    name = str(fam.name)
    if name in ("minimax-h3", "minimax-h3-image"):
        return {"text_encoder": [_file(H3_TE_QUANT_REPO, H3_TE_QUANT_FILES["int8"])]}
    if name == "ltx-2.5":
        return {"text_encoder": [_file(LTX25_TE_HOSTED_REPO, LTX25_TE_HOSTED_FILE)]}
    view = te_variant_family_view(fam, base)
    # LTX-2.3 reads the text encoder of LTX-2.
    same = name == "ltx-2" or te_base_equivalent(str(getattr(view, "base_repo", "") or ""), base)
    if not same:
        return {}
    slots = {str(row[1]) for row in getattr(view, "te_prequant_repos", ()) or ()}
    slots.update(TE_INT8_CONVROT_FILES.get(name, ()))
    found: dict[str, list[_File]] = {}
    for slot in sorted(slots):
        files = []
        # The pending rows too: whether the Hub has one does not matter, only whether it lies here.
        if int8 := family_te_int8_convrot(view, slot, include_pending = True):
            files.append(_file(int8[0], int8[1]))
        if fp8 := resolve_te_prequant_source(view, slot, "fp8"):
            files += [_file(fp8.location, name) for name in te_candidate_filenames(fp8)]
        if files:
            found[slot] = files
    return found


def _vae_files(fam: Any, base: str) -> list[_File]:
    from core.inference.diffusion_hosted_vae import hosted_vae_source
    from core.inference.video_minimax_h3 import H3_VIDEO_VAE, h3_component_source

    if str(fam.name) == "minimax-h3":
        return [_file(h3_component_source(H3_VIDEO_VAE), H3_VIDEO_VAE)]
    source = hosted_vae_source(fam, base)
    return [_file(*source)] if source is not None else []


def _native_files(kind: str, fam: Any, repo_id: str, name: str) -> list[list[_File]]:
    """What the native engine reads beside a GGUF; each entry lists the files that can stand in for one another."""
    if kind == "video":
        from core.inference.video_sd_cpp import native_files
        if not fam.name.startswith(("ltx", "wan")):
            return []
        try:
            return [[_file(item.repo, item.filename)] for item in native_files(fam, repo_id, name)]
        except ValueError:
            return []
    from core.inference.diffusion_families import (
        sd_cpp_text_encoder_cached_alternatives,
        sd_cpp_text_encoders_for,
    )

    def copies(repo: str, *names: str) -> list[_File]:
        return [_file(copy, n) for n in names for copy in sorted(assets._with_mirrors([repo]))]

    found = [
        copies(repo, file, *sd_cpp_text_encoder_cached_alternatives(repo, file, role))
        for repo, file, role in sd_cpp_text_encoders_for(fam, repo_id, name) or ()
    ]
    vae = getattr(fam, "sd_cpp_vae", None)
    return [*found, copies(vae[0], vae[1])] if vae and vae[0] else found


def _bases(kind: str, fam: Any, repo_id: str, name: str) -> list[str]:
    """The full models a GGUF can take its other parts from, the one it was made from first."""
    if kind == "video":
        return sorted(assets._with_mirrors([fam.base_repo]))
    from core.inference.diffusion_families import resolve_base_repo

    own = assets._curated_variant_bases(fam, repo_id, name)
    shared = {resolve_base_repo(fam, None)}
    return [*sorted(assets._with_mirrors(own)), *sorted(assets._with_mirrors(shared))]


class ModelFilesHere:
    """One look at the cache for a whole list of models."""

    def __init__(self, cache_scans: Iterable[Any]):
        self._repos: dict[str, list[Any]] = {}
        for scan in cache_scans or ():
            for repo in getattr(scan, "repos", ()) or ():
                if str(getattr(repo, "repo_type", "")) == "model":
                    self._repos.setdefault(assets._normalise(repo.repo_id), []).append(repo)
        self._listed: dict[str, dict[str, tuple[str, int]]] = {}

    def _has(self, repo_id: str) -> bool:
        return assets._normalise(repo_id) in self._repos

    def files(self, repo_id: str) -> dict[str, tuple[str, int]]:
        key = assets._normalise(repo_id)
        if key not in self._listed:
            self._listed[key] = _current_files(self._repos.get(key, ()))
        return self._listed[key]

    def _first(self, files: Iterable[_File]) -> _Blobs:
        for repo, name in files:
            blob = self.files(repo).get(name)
            if blob is not None:
                return dict([blob])
        return {}

    def elsewhere(
        self,
        repo_id: str,
        gguf_names: Iterable[str] = (),
        *,
        stored_id: Optional[str] = None,
    ) -> _Blobs:
        names = [name for name in gguf_names if name]
        stored = stored_id or repo_id
        found: _Blobs = {}
        for kind, fam in _families(repo_id, names):
            for name in names:
                found.update(self._beside_gguf(kind, fam, repo_id, name, stored))
            if not names:
                found.update(self._of_pipeline(fam, repo_id, stored))
            found.update(self._separate_parts(fam, repo_id, names, found))
        own = {blob for blob, _size in self.files(stored).values()}
        return {blob: size for blob, size in found.items() if blob not in own}

    def sizes(self, repo_id: str, repo_info: Any, *, gguf: bool) -> tuple[int, int]:
        """Bytes on disk of its own repository and of its files in others; 0, 0 when there is nothing to add.

        ``repo_info`` is the copy on disk, whose id can be that of the mirror."""
        from hub.services.models.cache_inventory import repo_unique_size_bytes
        from hub.services.models.common import _is_main_gguf_filename

        try:
            stored = str(repo_info.repo_id)
            names = [n for n in self.files(stored) if gguf and _is_main_gguf_filename(n)]
            if not _families(repo_id, names):
                return 0, 0
            others = self.elsewhere(repo_id, names, stored_id = stored)
            if not others and not gguf and not self.older_bytes(repo_info):
                return 0, 0
            return repo_unique_size_bytes(repo_info), sum(others.values())
        except Exception as exc:  # noqa: BLE001 -- the size of its own repository is still right
            logger.debug("Could not size the other files of %s: %s", repo_id, exc)
            return 0, 0

    @staticmethod
    def older_bytes(repo_info: Any) -> int:
        """What only older versions of the repository use."""
        from hub.services.models.cache_inventory import repo_unique_size_bytes

        if len(repo_info.revisions) < 2:
            return 0
        current = dict(_current_files([repo_info]).values())
        return max(0, repo_unique_size_bytes(repo_info) - sum(current.values()))

    def audio_bytes(self, audio_type: Optional[str], snapshot: Any) -> int:
        """Bytes of the codecs an audio model loads beside its own files."""
        from core.inference.native_audio import native_audio_companions
        try:
            codecs = dict.fromkeys(native_audio_companions(str(snapshot), audio_type))
            return sum(dict(b for repo in codecs for b in self.files(repo).values()).values())
        except Exception as exc:  # noqa: BLE001 -- the size of its own repository is still right
            logger.debug("Could not size the codecs of %s: %s", snapshot, exc)
            return 0

    def _own_parts(self, repo_id: str) -> set[str]:
        return {
            name.partition("/")[0]
            for name in self.files(repo_id)
            if "/" in name and _is_weight(name)
        }

    def _of_pipeline(self, fam: Any, repo_id: str, stored: str) -> _Blobs:
        found: _Blobs = {}
        own = self._own_parts(stored)
        for scheme in _SCHEMES:
            ready = [
                self._first(files) for files in _denoiser_files(fam, repo_id, scheme, self._has)
            ]
            if ready and all(ready):
                for blobs in ready:
                    found.update(blobs)
                break
        for slot, files in _encoder_files(fam, repo_id).items():
            if slot not in own:
                found.update(self._first(files))
        if "vae" not in own:
            found.update(self._first(_vae_files(fam, repo_id)))
        return found

    def _beside_gguf(self, kind: str, fam: Any, repo_id: str, name: str, stored: str) -> _Blobs:
        """Each part once, from the first place that has it."""
        if str(fam.name) == "minimax-h3":
            return {}  # Its text encoder and VAEs lie beside the GGUF files.
        found: _Blobs = {}
        filled = self._own_parts(stored)
        native_only = getattr(fam, "gguf_loadable", True) is False
        encoder_is_gguf = native_only or str(fam.name) == "minimax-h3-image"
        bases = [
            base
            for base in _bases(kind, fam, repo_id, name)
            if assets._normalise(base) != assets._normalise(repo_id)
        ]

        def take_hosted() -> None:
            for base in bases:
                hosted = {} if encoder_is_gguf else _encoder_files(fam, base)
                for part, files in (*hosted.items(), ("vae", _vae_files(fam, base))):
                    if part not in filled and (blobs := self._first(files)):
                        found.update(blobs)
                        filled.add(part)

        def take_folders() -> None:
            settings: set[_File] = set()
            for base in bases:
                weights: dict[str, _Blobs] = {}
                for file, (blob, size) in self.files(base).items():
                    part, _, rest = file.partition("/")
                    if not rest or (encoder_is_gguf and part.startswith("text_encoder")):
                        continue
                    if not _is_weight(file):
                        if (part, rest) not in settings:
                            settings.add((part, rest))
                            found[blob] = size
                    elif part not in filled and not _DENOISER.match(file):
                        weights.setdefault(part, {})[blob] = size
                if "2.3" in f"{repo_id} {name}" and kind == "video":
                    # LTX-2.3 shares only the text encoder of LTX-2.
                    weights = {k: v for k, v in weights.items() if k == "text_encoder"}
                for blobs in weights.values():
                    found.update(blobs)
                filled.update(weights)

        takes = [take_hosted, take_folders]
        for take in takes if getattr(fam, "te_quant_auto", None) else reversed(takes):
            take()
        has_encoder = any(part.startswith("text_encoder") for part in filled)
        for files in _native_files(kind, fam, repo_id, name):
            is_vae = "vae" in files[0][1] or files[0][1].startswith("ae.")
            if not (("vae" in filled) if is_vae else has_encoder):
                found.update(self._first(files))
        return found

    def _separate_parts(self, fam: Any, repo_id: str, names: list[str], found: _Blobs) -> _Blobs:
        from core.inference.diffusion_hidream import HIDREAM_FAMILY_NAME, HIDREAM_LLAMA_REPO
        from core.inference.video_ltx2 import LTX23_EXTRAS_REPO

        if str(fam.name) == HIDREAM_FAMILY_NAME:
            hosted = self._first(_encoder_files(fam, fam.base_repo).get("text_encoder_4", ()))
            llama = self.files(HIDREAM_LLAMA_REPO).items()
            dense = not (hosted.keys() & found.keys())
            return dict(blob for name, blob in llama if dense or not _is_weight(name))
        if str(fam.name) != "ltx-2" or "2.3" not in " ".join([repo_id, *names]):
            return {}
        extras = {
            name: blob
            for name, blob in self.files(LTX23_EXTRAS_REPO).items()
            if "/" in name and name.endswith(".safetensors")
        }
        variant = "dev" if "dev" in " ".join(names).lower() else "distilled"
        return dict(blob for name, blob in extras.items() if variant in name)
