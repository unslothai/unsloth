# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Advisory Hub single-file header evidence; call prefetch_for_pick only for user requests."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional

_SINGLE_FILE_SUFFIXES = (".safetensors", ".sft", ".gguf")
_GGUF_TABLE_BYTES = 1024 * 1024

# (lowercased repo id, filename) -> (monotonic time, family or None); a refresh replaces, never clears first.
_HEADER_VERDICTS: dict[tuple[str, str], tuple[float, Optional[str]]] = {}
_GGUF_HEADERS: dict[tuple[str, str], tuple[float, Any]] = {}
_VIDEO_VERDICTS: dict[tuple[str, str], tuple[float, Optional[str]]] = {}
_LOCK = threading.Lock()
_MAX_VERDICTS = 1024
_VERDICT_TTL_S = 600.0


def is_hub_id(repo_id: Optional[str]) -> bool:
    rid = (repo_id or "").strip()
    if rid.count("/") != 1 or "\\" in rid or rid.startswith((".", "/", "~")):
        return False
    try:
        return not Path(rid).expanduser().exists()
    except (OSError, RuntimeError, ValueError):
        return True


def _is_single_file(filename: Optional[str]) -> bool:
    return bool(filename) and str(filename).lower().endswith(_SINGLE_FILE_SUFFIXES)


def _key(repo_id: str, filename: str) -> tuple[str, str]:
    return repo_id.strip().lower(), str(filename).strip()


def _dit_family(info: Any) -> Optional[str]:
    """A denoiser-only file is not evidence: SDXL loads its single file through the whole pipeline."""
    from .diffusion_content import ROLE_DIT
    from .diffusion_families import IDEOGRAM_VERSIONS, detect_family

    if info.role == ROLE_DIT and info.family in IDEOGRAM_VERSIONS:
        return info.family
    if info.role != ROLE_DIT or not info.whole_pipeline or not info.family:
        return None
    fam = detect_family("", override = info.family)
    return info.family if fam is not None and fam.single_file_is_pipeline else None


def _verdict(key: tuple[str, str], verdicts: Optional[dict] = None) -> tuple[bool, Optional[str]]:
    verdicts = _HEADER_VERDICTS if verdicts is None else verdicts
    with _LOCK:
        hit = verdicts.get(key)
        if hit is None:
            return False, None
        if time.monotonic() - hit[0] > _VERDICT_TTL_S:
            del verdicts[key]
            return False, None
        return True, hit[1]


def cached_family(repo_id: Optional[str], filename: Optional[str] = None) -> Optional[str]:
    if not is_hub_id(repo_id) or not _is_single_file(filename):
        return None
    repo_id = str(repo_id).strip()
    known, family = _verdict(_key(repo_id, str(filename)))
    if known:
        return family
    from utils.models.gguf_metadata import is_tokenized_llama_gguf

    from .diffusion_compat import _local_gguf_path

    local = _local_gguf_path(repo_id, str(filename))
    if not local or is_tokenized_llama_gguf(local):
        return None
    from .diffusion_content import inspect_checkpoint

    return _dit_family(inspect_checkpoint(local))


def read_hub_checkpoint_family(
    repo_id: str,
    filename: str,
    hf_token: Any,
    revision: Optional[str] = None,
) -> Optional[str]:
    return _dit_family(_read_hub_header(repo_id, filename, hf_token, revision))


def _read_hub_header(
    repo_id: str,
    filename: str,
    hf_token: Any,
    revision: Optional[str] = None,
) -> Any:
    return _classified(_hub_metadata(repo_id, filename, hf_token, revision))


def _hub_metadata(
    repo_id: str,
    filename: str,
    hf_token: Any,
    revision: Optional[str] = None,
) -> Any:
    from huggingface_hub import HfApi

    from hub.utils.hf_tokens import normalize_token
    return HfApi().parse_safetensors_file_metadata(
        repo_id, filename, token = normalize_token(hf_token), revision = revision
    )


def _quantization_is_refused(meta: Any) -> bool:
    """Whether names and types alone show a quantization the loader refuses; the marks are tensor data, not read here."""
    from .diffusion_comfy_quant import (
        _SCALE_SUFFIXES,
        FP8_FORMATS,
        QUANT_METADATA_KEY,
        foreign_quant_format,
        legacy_marker_key,
    )

    keys = set(meta.tensors)
    if foreign_quant_format(keys) is not None:
        return True
    if QUANT_METADATA_KEY in (meta.metadata or {}) or legacy_marker_key(keys) is not None:
        return False
    scaled = {
        k[: -len(s)] for k in keys for s in _SCALE_SUFFIXES if s != ".weight" and k.endswith(s)
    }
    return any(
        name + ".weight" in keys
        and name + ".comfy_quant" not in keys
        and meta.tensors[name + ".weight"].dtype not in FP8_FORMATS.values()
        for name in scaled
    )


def _classified(meta: Any) -> Any:
    from .diffusion_content import classify_tensors
    shapes = {name: list(info.shape) for name, info in meta.tensors.items()}
    return classify_tensors(shapes, meta.metadata)


def read_hub_gguf_family(repo_id: str, filename: str, hf_token: Any) -> Optional[str]:
    from .diffusion_compat import _read_gguf_header
    from .diffusion_content import classify_tensors
    from .diffusion_families import _gguf_header_tensors

    from hub.utils.hf_tokens import normalize_token

    tensors = _gguf_header_tensors(
        _read_gguf_header(repo_id, filename, normalize_token(hf_token), max_bytes = _GGUF_TABLE_BYTES)
    )
    if tensors is None:
        raise ValueError("no complete GGUF tensor table in the header read")
    shapes = {str(t.name): [int(d) for d in reversed(t.shape)] for t in tensors}
    return _dit_family(classify_tensors(shapes, gguf = True))


def prefetch_for_pick(
    repo_id: Optional[str],
    filename: Optional[str],
    family_override: Optional[str],
    hf_token: Any,
    allow_network: bool = True,
) -> None:
    """Fails open; hf_token False stays anonymous."""
    if not allow_network or not is_hub_id(repo_id) or not _is_single_file(filename):
        return
    repo_id = str(repo_id).strip()
    filename = str(filename)
    try:
        from .diffusion_compat import _local_gguf_path
        from .diffusion_families import (
            IDEOGRAM_VERSIONS,
            _family_from_hub_evidence,
            detect_family,
            detect_family_for_pick,
        )

        is_gguf = filename.lower().endswith(".gguf")
        fam = (
            detect_family("", override = family_override)
            if family_override
            else detect_family_for_pick(repo_id, filename, None)
        )
        if is_gguf and fam is not None and fam.name == "minimax-h3-image":
            if not _local_gguf_path(repo_id, filename):
                _prefetch_gguf_header(repo_id, filename, hf_token)
            return
        # An uncached whole-pipeline-family GGUF loads only if its header is whole, even under an override.
        unread_whole_gguf = (
            is_gguf
            and fam is not None
            and fam.single_file_is_pipeline
            and not _local_gguf_path(repo_id, filename)
        )
        unread_version = (
            fam is not None
            and fam.name in IDEOGRAM_VERSIONS
            and cached_family(repo_id, filename) is None
        )
        if not (unread_whole_gguf or unread_version) and (
            family_override
            or (fam is not None and _family_from_hub_evidence(repo_id, filename) is None)
        ):
            return
        if is_gguf:
            family = read_hub_gguf_family(repo_id, filename, hf_token)
        else:
            family = read_hub_checkpoint_family(repo_id, filename, hf_token)
    except Exception:  # noqa: BLE001 - evidence is best effort; validation and the load still decide
        return
    _remember(repo_id, filename, family)


def _remember(
    repo_id: str,
    filename: str,
    family: Optional[str],
    verdicts: Optional[dict] = None,
) -> None:
    verdicts = _HEADER_VERDICTS if verdicts is None else verdicts
    with _LOCK:
        if len(verdicts) >= _MAX_VERDICTS:
            verdicts.clear()
        verdicts[_key(repo_id, filename)] = (time.monotonic(), family)


def hub_checkpoint_page(
    repo_id: str,
    filename: str,
    hf_token: Any,
    revision: Optional[str] = None,
) -> Optional[str]:
    """The page that loads this file, "images" or "video", or None. The loader's own checks decide, not the header alone."""
    from .diffusion_content import PAGE_IMAGE, PAGE_VIDEO, ROLE_DIT
    from .diffusion_families import detect_family_for_pick
    from .video_families import unsupported_video_checkpoint_reason

    # Names of a file or its folder such as Wan I2V or VACE answer without a read.
    if unsupported_video_checkpoint_reason(
        repo_id, *filename.split("/")
    ) and not detect_family_for_pick(repo_id, filename, None):
        return None
    meta = _hub_metadata(repo_id, filename, hf_token, revision)
    info = _classified(meta)
    if _quantization_is_refused(meta):
        return None
    if info.role != ROLE_DIT or not info.family:
        return None
    if info.page == PAGE_IMAGE and _loads_as_image(repo_id, filename, info):
        return "images"
    if info.page == PAGE_VIDEO and _loads_as_video(repo_id, filename, info, hf_token):
        return "video"
    return None


def _loads_as_video(repo_id: str, filename: str, info: Any, hf_token: Any) -> bool:
    from .diffusion_content import SAME_ARCH_VARIANTS
    from .video import get_video_backend

    prefetch_video_pick(repo_id, filename, None, hf_token)
    try:
        fam = get_video_backend().validate_load_request(
            repo_id, gguf_filename = filename, model_kind = "single_file", planning = True
        )
    except ValueError:
        return False
    return fam.name in SAME_ARCH_VARIANTS.get(info.family, frozenset({info.family}))


def _loads_as_image(repo_id: str, filename: str, info: Any) -> bool:
    """Name-vetoed variants (inpaint, edit) are not offered."""
    from .diffusion_content import SAME_ARCH_VARIANTS
    from .diffusion_families import IDEOGRAM_VERSIONS, detect_family_for_pick

    whole = _dit_family(info)
    if whole:
        _remember(repo_id, filename, whole)
    fam = detect_family_for_pick(repo_id, filename, None)
    if whole in IDEOGRAM_VERSIONS:
        return fam is not None and fam.name == whole and not fam.pipeline_only
    return (
        fam is not None
        and fam.single_file_is_pipeline == bool(whole)
        and fam.name in SAME_ARCH_VARIANTS.get(info.family, frozenset({info.family}))
    )


def cached_gguf_header(repo_id: Optional[str], filename: Optional[str]) -> Any:
    if not repo_id or not filename:
        return None
    key = _key(str(repo_id), str(filename))
    with _LOCK:
        hit = _GGUF_HEADERS.get(key)
        if hit is not None and time.monotonic() - hit[0] > _VERDICT_TTL_S:
            del _GGUF_HEADERS[key]
            hit = None
    return hit[1] if hit is not None else None


def _prefetch_gguf_header(repo_id: str, filename: str, hf_token: Any) -> None:
    import io

    from hub.utils.gguf import is_h3_bundle_repo
    from hub.utils.hf_tokens import normalize_token

    from .diffusion_compat import _read_gguf_header
    from .gguf_header_facts import read_facts

    if is_h3_bundle_repo(repo_id) or cached_gguf_header(repo_id, filename) is not None:
        return
    header = _read_gguf_header(
        repo_id, filename, normalize_token(hf_token), max_bytes = _GGUF_TABLE_BYTES
    )
    facts = read_facts(io.BytesIO(header)) if header else None
    if facts is None:
        return
    with _LOCK:
        if len(_GGUF_HEADERS) >= _MAX_VERDICTS:
            _GGUF_HEADERS.clear()
        _GGUF_HEADERS[_key(repo_id, filename)] = (time.monotonic(), facts)


def cached_video_family(repo_id: Optional[str], filename: Optional[str]) -> Optional[str]:
    if not repo_id or not filename:
        return None
    return _verdict(_key(str(repo_id), str(filename)), _VIDEO_VERDICTS)[1]


def _has_block_scaled_fp8(header: dict) -> bool:
    """MXFP8 stores the same type as FP8, with a scale per block instead of one per row or tensor."""
    import math

    for name, entry in header.items():
        if name.endswith(".weight") and entry["dtype"].startswith("F8_"):
            layer = name[: -len(".weight")]
            scale = header.get(layer + ".weight_scale") or header.get(layer + ".scale_weight")
            if scale and (
                scale["dtype"] in ("U8", "F8_E8M0")
                or math.prod(scale["shape"]) not in (1, entry["shape"][0])
            ):
                return True
    return False


def _h3_denoiser_family(raw: bytes) -> Optional[str]:
    import json

    from .diffusion_content import _MAX_SAFETENSORS_HEADER, ROLE_DIT, classify_tensors

    size = int.from_bytes(raw[:8], "little")
    if size > _MAX_SAFETENSORS_HEADER:
        return None
    # Some files pad their header with megabytes of spaces, so it may be whole although ``raw`` ends before it.
    header = json.loads(raw[8 : 8 + size])
    meta = header.pop("__metadata__", None)
    info = classify_tensors({name: list(entry["shape"]) for name, entry in header.items()}, meta)
    if info.role != ROLE_DIT or info.family != "minimax-h3" or info.layout != "comfy":
        return None
    # The quantization marks are tensor data, which is not read here; the stored types tell the same.
    stored = {entry["dtype"] for name, entry in header.items() if name.endswith(".weight")}
    loads = {"I8", "F8_E4M3", "F8_E5M2", "BF16", "F16", "F32"}
    if not stored or not stored <= loads or _has_block_scaled_fp8(header):
        return None
    return info.family


def prefetch_video_pick(
    repo_id: Optional[str],
    filename: Optional[str],
    family_override: Optional[str],
    hf_token: Any,
    allow_network: bool = True,
) -> None:
    if not allow_network or not is_hub_id(repo_id) or not filename:
        return
    repo_id, filename = str(repo_id).strip(), str(filename)
    is_gguf = filename.lower().endswith(".gguf")
    if not is_gguf and not filename.lower().endswith(".safetensors"):
        return
    try:
        from hub.utils.hf_tokens import normalize_token

        from .diffusion_compat import _read_gguf_header
        from .video import _cached_checkpoint_file
        from .video_families import detect_video_family
        from .video_minimax_h3_comfy import is_h3_comfy_name

        fam = detect_video_family(repo_id, family_override) or detect_video_family(
            f"{repo_id}/{filename}"
        )
        if (fam is not None and fam.name != "minimax-h3") or is_h3_comfy_name(filename):
            return
        if _cached_checkpoint_file(repo_id, filename) is not None:
            return
        if is_gguf:
            _prefetch_gguf_header(repo_id, filename, hf_token)
            return
        if _verdict(_key(repo_id, filename), _VIDEO_VERDICTS)[0]:
            return
        # Not HfApi: its timeout restarts with every chunk, and it takes the whole file where Range is ignored.
        raw = _read_gguf_header(
            repo_id, filename, normalize_token(hf_token), max_bytes = _GGUF_TABLE_BYTES
        )
        family = _h3_denoiser_family(raw)
    except Exception:  # noqa: BLE001
        return
    _remember(repo_id, filename, family, _VIDEO_VERDICTS)
