# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from collections.abc import Callable, Iterable
import functools
import os
from pathlib import Path
import re
from typing import Any, Optional

from hub.utils import companion_assets as assets
from loggers import get_logger

logger = get_logger(__name__)

_File = tuple[str, str]
_Blobs = dict[str, int]
_Files = dict[str, tuple[str, int]]

_DENOISER = re.compile(r"^(transformer(_\d)?|unet(_\d)?)/")
_SCHEMES = ("int8", "fp8", "nvfp4")
_ADD_ON = re.compile(r"lora|control|adapter|lightning|upscal")
_QUANTIZED = re.compile(r"fp8|int8|nvfp4|nf4|[48]bit")
_LTX2_BASE_SETTINGS = {
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
}
_SHARD = re.compile(r"-\d{5}-of-(\d{5})$")


def _is_weight(name: str) -> bool:
    return name.endswith(assets._WEIGHT_SUFFIXES)


def _file(repo_id: Any, name: Any) -> _File:
    return assets._normalise(str(repo_id)), str(name).lower()


def _current_files(
    repos: Iterable[Any],
    *,
    loaded: bool = False,
    snapshot: Any = None,
) -> _Files:
    """Per file: the snapshot, then main, then newest revision; ``loaded`` limits older revisions to main GGUFs."""
    from hub.services.models.cache_inventory import (
        _blob_key,
        _cached_repo_file_name,
        cached_repo_files,
    )
    from hub.services.models.common import _is_main_gguf_filename
    from hub.utils.hf_cache_state import snapshot_selection_key

    wanted = os.path.realpath(snapshot) if snapshot is not None else None

    def rank(revision: Any) -> tuple:
        path = Path(str(getattr(revision, "snapshot_path", None) or ""))
        main = "main" in (getattr(revision, "refs", None) or ())
        return os.path.realpath(path) == wanted, main, snapshot_selection_key(path)

    found: _Files = {}
    seen: set[str] = set()
    for repo in repos:
        revisions = list(repo.revisions)
        if len(revisions) > 1:
            revisions.sort(key = rank, reverse = True)
        for index, revision in enumerate(revisions):
            weights = set()
            for file in cached_repo_files(revision):
                name = _cached_repo_file_name(file).lower()
                stem = _SHARD.sub("", name.rpartition(".")[0]) if _is_weight(name) else ""
                if not name or name in found or stem in seen:
                    continue
                if loaded and index and not _is_main_gguf_filename(name):
                    continue
                if stem:
                    weights.add(stem)
                key = _blob_key(file, f"{repo.repo_id}:{name}".lower())
                found[name] = (key, int(file.size_on_disk or 0))
            seen |= weights
    return found


@functools.lru_cache(maxsize = 64)
def _ltx23_parts_lacking(path: str, blob: str, size: int, name: str) -> tuple[str, ...]:
    """``blob`` and ``size`` are not read here; they only key the cache."""
    from core.inference.diffusion_component_sizes import read_safetensors_header, tensor_entries
    from core.inference.video_ltx2 import ltx23_extras_files

    header = read_safetensors_header(path)
    if header is None:
        raise OSError(path)
    return ltx23_extras_files(name, [tensor for tensor, _meta in tensor_entries(header)])


def _denoiser_only_files(own: _Files) -> list[str]:
    if any(name.endswith("model_index.json") for name in own):
        return []
    return [
        name
        for name in own
        if "/" not in name.removeprefix("diffusion_models/")
        and _is_weight(name)
        and not _ADD_ON.search(name)
    ]


def _weight_folders(names: Iterable[str]) -> set[str]:
    return {name.partition("/")[0] for name in names if "/" in name and _is_weight(name)}


def one_file_model_id(repo_id: str) -> str:
    """The model whose single file lies in ``repo_id``: Studio keeps LTX-2.5 in ``unsloth/LTX-2.5-GGUF``."""
    from core.inference.diffusion_families import canonical_base
    return canonical_base(repo_id)


def holds_one_file_model(repo_id: str) -> bool:
    from core.inference.video_ltx2 import LTX23_PREQUANT_BASE
    from core.inference.video_ltx25 import LTX25_SINGLE_FILE_REPO
    return one_file_model_id(repo_id) in (LTX23_PREQUANT_BASE, LTX25_SINGLE_FILE_REPO)


def _whole_weights(names: Iterable[str]) -> bool:
    counts: dict[tuple[str, int], int] = {}
    for stem in (name.rpartition(".")[0] for name in names):
        shard = _SHARD.search(stem)
        key = (_SHARD.sub("", stem), int(shard[1]) if shard else 1)
        counts[key] = counts.get(key, 0) + 1
    return any(count >= total for (_stem, total), count in counts.items())


def _families(repo_id: str, names: Iterable[str]) -> list[tuple[str, Any]]:
    found = assets._checkpoint_families(repo_id, names)
    if not found:
        return []
    return [(kind, fam) for kind, fam in assets._family_tables() if (kind, str(fam.name)) in found]


def _denoiser_files(
    fam: Any, base: str, scheme: str, has: Callable[[str], bool]
) -> list[list[_File]]:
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
    if kind == "video":
        from core.inference.video_sd_cpp import native_files
        if not fam.name.startswith(("ltx", "wan")):
            return []
        try:
            return [
                [_file(item.repo, item.filename)]
                for item in native_files(fam, repo_id, name)
                if not item.role.endswith("diffusion_model")
            ]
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
    if kind == "video":
        return sorted(assets._with_mirrors([fam.base_repo]))
    from core.inference.diffusion_families import resolve_base_repo

    own = assets._curated_variant_bases(fam, repo_id, name)
    shared = {resolve_base_repo(fam, None)}
    return [*sorted(assets._with_mirrors(own)), *sorted(assets._with_mirrors(shared))]


class ModelFilesHere:
    def __init__(self, cache_scans: Iterable[Any]):
        self._repos: dict[str, list[Any]] = {}
        for scan in cache_scans or ():
            for repo in getattr(scan, "repos", ()) or ():
                if str(getattr(repo, "repo_type", "")) == "model":
                    self._repos.setdefault(assets._normalise(repo.repo_id), []).append(repo)
        self._listed: dict[str, _Files] = {}

    def _has(self, repo_id: str) -> bool:
        return assets._normalise(repo_id) in self._repos

    def files(self, repo_id: str) -> _Files:
        key = assets._normalise(repo_id)
        if key not in self._listed:
            self._listed[key] = _current_files(self._repos.get(key, ()))
        return self._listed[key]

    def holds(self, repo_id: str, path: str) -> Any:
        # The scan resolves links, the list does not: a cache is often a link to another disk.
        wanted = Path(os.path.realpath(path))
        for repo in self._repos.get(assets._normalise(repo_id), ()):
            if wanted.is_relative_to(os.path.realpath(repo.repo_path)):
                return repo
        return None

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
        own: Optional[_Files] = None,
    ) -> _Blobs:
        names = [name for name in gguf_names if name]
        own = self.files(repo_id) if own is None else own
        parts = _weight_folders(own)
        found: _Blobs = {}
        singles = [] if names else _denoiser_only_files(own)
        for kind, fam in _families(repo_id, names):
            whole = getattr(fam, "single_file_is_pipeline", False) or not (names or singles)
            for name in names or ([] if whole else singles):
                found.update(self._beside_denoiser(kind, fam, repo_id, name, set(parts)))
            if whole and not names:
                found.update(self._of_pipeline(fam, repo_id, parts))
            found.update(self._separate_parts(fam, repo_id, names or singles, found, own))
        blobs = {blob for blob, _size in own.values()}
        # The same repository can lie in a second cache folder.
        other = self.files(repo_id)
        blobs |= {other[name][0] for name in own if name in other}
        return {blob: size for blob, size in found.items() if blob not in blobs}

    def sizes(
        self,
        repo_id: str,
        repo_info: Any,
        *,
        gguf: bool,
        snapshot: Any = None,
    ) -> tuple[int, int]:
        from hub.services.models.common import _is_main_gguf_filename
        try:
            own = _current_files([repo_info], loaded = True, snapshot = snapshot)
            names = [n for n in own if gguf and _is_main_gguf_filename(n)]
            if not _families(repo_id, names):
                return 0, 0
            others = self.elsewhere(repo_id, names, own = own)
            # A row counts one weight format, but an INT8 file is .pt and its text encoder is not.
            formats = {name.rpartition(".")[2] for name in own if _is_weight(name)}
            if not (others or gguf or len(formats) > 1 or self.older_bytes(repo_info, snapshot)):
                return 0, 0
            return sum(dict(own.values()).values()), sum(others.values())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not size the other files of %s: %s", repo_id, exc)
            return 0, 0

    def one_file_model(
        self, repo_id: str, repo_info: Any
    ) -> tuple[int, int, Optional[tuple[str, ...]]]:
        """Own bytes, bytes elsewhere, and the parts not here; None if Studio does not load it by a repo id."""
        try:
            own = _current_files([repo_info], loaded = True)
            names = [name for name in _denoiser_only_files(own) if not _QUANTIZED.search(name)]
            missing = self._ltx_missing(repo_id, own) if _families(repo_id, ()) else None
            if not names:
                return 0, 0, missing
            return *self.sizes(repo_id, repo_info, gguf = False), missing
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not size the single file of %s: %s", repo_id, exc)
            return 0, 0, None

    def _ltx_missing(self, repo_id: str, own: _Files) -> Optional[tuple[str, ...]]:
        from core.inference.video_ltx2 import (
            LTX23_EXTRAS_REPO,
            LTX23_PREQUANT_SOURCE_FILES,
            LTX23_PREQUANT_SOURCE_REPOS,
        )
        from core.inference.video_ltx25 import (
            LTX25_SINGLE_COMPANIONS,
            LTX25_SINGLE_DIT,
            LTX25_SINGLE_FILE_REPO,
        )

        ltx25 = one_file_model_id(repo_id) == LTX25_SINGLE_FILE_REPO
        loaded: Iterable[str] = ()
        if ltx25:
            other = LTX25_SINGLE_DIT not in own and _denoiser_only_files(own)
            loaded = () if other else (LTX25_SINGLE_DIT, *LTX25_SINGLE_COMPANIONS)
        elif assets._normalise(repo_id) in LTX23_PREQUANT_SOURCE_REPOS:
            loaded = LTX23_PREQUANT_SOURCE_FILES
        name = next((name for name in loaded if name in own), None)
        if name is None:
            return None
        ((kind, fam),) = _families(repo_id, ())
        if ltx25:
            files = [file for (file,) in _native_files(kind, fam, repo_id, LTX25_SINGLE_DIT)]
            lacking = [
                part for repo, part in files if not (part in own or self._first([(repo, part)]))
            ]
            if LTX25_SINGLE_DIT not in own:
                lacking.append(LTX25_SINGLE_DIT)
        else:
            filled = _weight_folders(own)
            found = self._beside_denoiser(kind, fam, repo_id, name, filled)
            for base in _bases(kind, fam, repo_id, name):
                shards = [
                    file
                    for file, (blob, _size) in self.files(base).items()
                    if file.startswith("text_encoder/") and _is_weight(file) and blob in found
                ]
                if shards and not _whole_weights(shards):
                    filled.discard("text_encoder")
            if not any(
                _LTX2_BASE_SETTINGS <= self.files(base).keys()
                for base in _bases(kind, fam, repo_id, name)
            ):
                filled.discard("text_encoder")
            extras = self.files(LTX23_EXTRAS_REPO)
            parts = self._ltx23_parts(repo_id, name, own)
            lacking = [part for part in parts if part not in extras]
            if "text_encoder" not in filled:
                lacking.append("text_encoder")
        kinds = {"diffusion_models": "model", "text_encoder": "text_encoder"}
        kinds["text_encoders"] = "text_encoder"
        return tuple(sorted({kinds.get(part.partition("/")[0], "vae") for part in lacking}))

    @staticmethod
    def older_bytes(repo_info: Any, snapshot: Any = None) -> int:
        from hub.services.models.cache_inventory import repo_unique_size_bytes

        if len(repo_info.revisions) < 2:
            return 0
        current = dict(_current_files([repo_info], loaded = True, snapshot = snapshot).values())
        return max(0, repo_unique_size_bytes(repo_info) - sum(current.values()))

    def audio_bytes(self, audio_type: Optional[str], snapshot: Any) -> int:
        from core.inference.native_audio import native_audio_companions
        try:
            codecs = dict.fromkeys(native_audio_companions(str(snapshot), audio_type))
            return sum(dict(b for repo in codecs for b in self.files(repo).values()).values())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not size the codecs of %s: %s", snapshot, exc)
            return 0

    def _of_pipeline(self, fam: Any, repo_id: str, own: set[str]) -> _Blobs:
        found: _Blobs = {}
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

    def _beside_denoiser(
        self, kind: str, fam: Any, repo_id: str, name: str, filled: set[str]
    ) -> _Blobs:
        """``filled`` is the parts of its own, and gets the parts found elsewhere."""
        if str(fam.name) == "minimax-h3":
            return {}  # Its text encoder and VAEs lie beside the GGUF files.
        found: _Blobs = {}
        if str(fam.name) == "ltx-2.5" and not name.endswith(".gguf"):
            for files in _native_files(kind, fam, repo_id, name):
                found.update(self._first(files))
            return found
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
                    weights = {k: v for k, v in weights.items() if k == "text_encoder"}
                for blobs in weights.values():
                    found.update(blobs)
                filled.update(weights)

        takes = [take_hosted, take_folders]
        for take in takes if getattr(fam, "te_quant_auto", None) else reversed(takes):
            take()
        has_encoder = any(part.startswith("text_encoder") for part in filled)
        for files in _native_files(kind, fam, repo_id, name) if name.endswith(".gguf") else ():
            is_vae = "vae" in files[0][1] or files[0][1].startswith("ae.")
            if not (("vae" in filled) if is_vae else has_encoder):
                found.update(self._first(files))
        return found

    def _separate_parts(
        self, fam: Any, repo_id: str, names: list[str], found: _Blobs, own: _Files
    ) -> _Blobs:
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
        if not extras:
            return {}
        hosted = {assets._normalise(str(row[2])) for row in fam.prequant_variant_repos}
        if assets._normalise(repo_id) in hosted:
            return {}  # Its 16-bit files are full, and its FP8 file is read beside one of them.
        needed = {part for name in names for part in self._ltx23_parts(repo_id, name, own)}
        return dict(blob for name, blob in extras.items() if name in needed)

    def _ltx23_parts(self, repo_id: str, name: str, own: _Files) -> tuple[str, ...]:
        from core.inference.video_ltx2 import ltx23_extras_files
        from hub.services.models.cache_inventory import _blob_key, _cached_repo_file_name

        blob, size = own.get(name, ("", 0))
        for repo in self._repos.get(assets._normalise(repo_id), ()):
            for file in (file for revision in repo.revisions for file in revision.files):
                if (
                    name.endswith(".safetensors")
                    and _cached_repo_file_name(file).lower() == name
                    and _blob_key(file, "") == blob
                ):
                    try:
                        return _ltx23_parts_lacking(str(file.file_path), blob, size, name)
                    except OSError:
                        break
        return ltx23_extras_files(name, ())
