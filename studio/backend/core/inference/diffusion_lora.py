# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared LoRA catalog and id resolution; requests pass only an id, never a path (no arbitrary reads)."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import math
import os
import re
import stat
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback
from utils.paths.storage_roots import account_path

from .diffusion_content import ROLE_LORA, inspect_checkpoint
from .diffusion_families import DIFFUSION_CANCELLED_MSG
from .sd_cpp_args import strip_lora_tags
from .sd_cpp_lora_copies import KeptLoraCopies, file_identity
from utils.paths.path_utils import (
    file_contents_available_locally,
    is_appledouble_metadata,
    left_unread_in_a_list,
    names_own_place,
)
from utils.scan_listing import is_unlisted
from utils.scan_memo import in_scan_memo

_ALL_EXTS = (".safetensors", ".gguf")
# Sidecar kind marking the weight beside it as an image LoRA, not model weights.
LORA_SIDECAR_KIND = "diffusion-lora"
_MAX_SCAN_FOLDER_SUBDIRS = 200
_HUB_REPO_PREFIXES = ("models--", "datasets--", "spaces--")
_EXPORT_LOCK = threading.Lock()
# <stem>.json with these stems marks a model or pipeline folder to the model scanners.
_MODEL_SENTINEL_STEMS = frozenset(
    {"config", "adapter_config", "model_index", "modular_model_index"}
)


@dataclass(frozen = True)
class LoraCatalogEntry:
    id: str
    display_name: str
    source: str
    fmt: str
    # Compatible family names (empty = unknown, shown but not family-gated).
    families: tuple[str, ...] = ()
    repo_id: Optional[str] = None
    weight_name: Optional[str] = None
    local_path: Optional[str] = None
    size_bytes: int = 0
    weight_default: float = 1.0
    fine_tuned: bool = False
    # Id of the loras/diffusion adapter this file is an export of: listed once, still resolvable.
    copy_of: Optional[str] = None
    # Low-noise transformer_2 file of a two-expert video pair (Wan2.2-A14B); set only on pairs.
    weight_name_2: Optional[str] = None
    recommended_steps: Optional[int] = None
    recommended_guidance: Optional[float] = None
    # Scheduler config overrides on the loaded scheduler (empty = keep it).
    recommended_scheduler: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen = True)
class ResolvedLora:
    id: str
    alias: str
    path: str
    fmt: str
    weight: float
    path_2: Optional[str] = None


def _krea2_lora(style: str, display_name: str) -> LoraCatalogEntry:
    return LoraCatalogEntry(
        id = f"krea/Krea-2-LoRA-{style}",
        display_name = display_name,
        source = "hub",
        fmt = "safetensors",
        families = ("krea-2",),
        repo_id = f"krea/Krea-2-LoRA-{style}",
        weight_name = f"{style}.safetensors",
    )


def _distill_lora(
    repo_id: str,
    weight_name: str,
    display_name: str,
    family: str,
    steps: int,
    *,
    weight_name_2: Optional[str] = None,
    entry_id: Optional[str] = None,
    scheduler: tuple[tuple[str, Any], ...] = (),
) -> LoraCatalogEntry:
    return LoraCatalogEntry(
        id = entry_id or f"{repo_id}:{weight_name}",
        display_name = display_name,
        source = "hub",
        fmt = "safetensors",
        families = (family,),
        repo_id = repo_id,
        weight_name = weight_name,
        weight_name_2 = weight_name_2,
        recommended_steps = steps,
        recommended_guidance = 1.0,
        recommended_scheduler = scheduler,
    )


# UniPC at order 1 with the corrector off is the flow Euler step the few-step recipes use.
_WAN_EULER: tuple[tuple[str, Any], ...] = (
    ("solver_order", 1),
    ("disable_corrector", tuple(range(64))),
)


# lightx2v step-distill adapters (Apache-2.0). Wan2.2-A14B pairs: high-noise file -> transformer, low-noise ->
# transformer_2; the publisher's recipe is 4 Euler steps at shift 5, CFG 1 (2 steps per expert at boundary 0.875).
_DISTILL: tuple[LoraCatalogEntry, ...] = (
    _distill_lora(
        "lightx2v/Wan2.2-Distill-Loras",
        "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors",
        "Wan2.2 T2V A14B 4-step distill (lightx2v)",
        "wan2.2-t2v-a14b",
        4,
        weight_name_2 = "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors",
        entry_id = "lightx2v/Wan2.2-Distill-Loras",
        scheduler = _WAN_EULER,
    ),
    _distill_lora(
        "lightx2v/Wan2.2-Lightning",
        "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/high_noise_model.safetensors",
        "Wan2.2 T2V A14B Lightning 4-step V1.1",
        "wan2.2-t2v-a14b",
        4,
        weight_name_2 = "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors",
        entry_id = "lightx2v/Wan2.2-Lightning",
        scheduler = _WAN_EULER,
    ),
    _distill_lora(
        "Kijai/WanVideo_comfy",
        "LoRAs/Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors",
        "Wan2.2 TI2V 5B Turbo 4-step",
        "wan2.2-ti2v-5b",
        4,
    ),
    _distill_lora(
        "Kijai/WanVideo_comfy",
        "FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors",
        "Wan2.2 TI2V 5B FastWan 4-step",
        "wan2.2-ti2v-5b",
        4,
    ),
    _distill_lora(
        # lightx2v's own file also replaces two whole weights, which video_lora_diffs refuses.
        "Kijai/WanVideo_comfy",
        "Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors",
        "Wan2.1 T2V 14B 4-step distill (lightx2v)",
        "wan2.1-t2v-14b",
        4,
        scheduler = _WAN_EULER,
    ),
    _distill_lora(
        "lightx2v/Qwen-Image-Lightning",
        "Qwen-Image-Lightning-8steps-V2.0-bf16.safetensors",
        "Qwen-Image Lightning 8-step V2.0",
        "qwen-image",
        8,
    ),
    _distill_lora(
        "lightx2v/Qwen-Image-Lightning",
        "Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
        "Qwen-Image Lightning 4-step V2.0",
        "qwen-image",
        4,
    ),
    _distill_lora(
        "lightx2v/Qwen-Image-2512-Lightning",
        "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
        "Qwen-Image-2512 Lightning 8-step",
        "qwen-image",
        8,
    ),
    _distill_lora(
        "lightx2v/Qwen-Image-Edit-2511-Lightning",
        "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
        "Qwen-Image-Edit-2511 Lightning 8-step",
        "qwen-image-edit",
        8,
    ),
    _distill_lora(
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        "MiniMax-H3 Turbo 4-step (text or start picture)",
        "minimax-h3",
        4,
    ),
    _distill_lora(
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors",
        "MiniMax-H3 Turbo 8-step (text or start picture)",
        "minimax-h3",
        8,
    ),
)


_CURATED: tuple[LoraCatalogEntry, ...] = (
    *_DISTILL,
    _krea2_lora("retroanime", "Krea 2 Retro Anime"),
    _krea2_lora("neondrip", "Krea 2 Neon Drip"),
    _krea2_lora("darkbrush", "Krea 2 Dark Brush"),
    _krea2_lora("softwatercolor", "Krea 2 Soft Watercolor"),
    _krea2_lora("dotmatrix", "Krea 2 Dot Matrix"),
    _krea2_lora("rainywindow", "Krea 2 Rainy Window"),
    _krea2_lora("vintagetarot", "Krea 2 Vintage Tarot"),
    _krea2_lora("sunsetblur", "Krea 2 Sunset Blur"),
    _krea2_lora("kidsdrawing", "Krea 2 Kids Drawing"),
)


def loras_dir() -> Path:
    d = account_path("loras/diffusion")
    d.mkdir(parents = True, exist_ok = True)
    return d


def sanitize_alias(raw: str) -> str:
    """Dots are replaced too, as PEFT forbids them; the tag NAME may not hold spaces or colons."""
    stem = raw.rsplit("/", 1)[-1]
    for ext in _ALL_EXTS:
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")
    return stem or "lora"


def _weight_files(root: Path) -> list[Path]:
    try:
        children = sorted(root.iterdir())
    except OSError:
        return []
    return [
        p
        for p in children
        if p.suffix.lower() in _ALL_EXTS and not is_appledouble_metadata(p) and _is_file(p)
    ]


def _is_file(p: Path) -> bool:
    # Path.is_file() re-raises EACCES before Python 3.14; one unreadable entry must not fail the catalog.
    try:
        return p.is_file()
    except OSError:
        return False


def _is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def _scan_folder_roots() -> list[Path]:
    from hub.utils.comfy_models import comfy_lora_scan_roots
    from utils.hf_cache_settings import get_hf_cache_paths

    cache = get_hf_cache_paths()
    try:
        from storage.studio_db import list_scan_folders
        folders = list_scan_folders()
    except Exception:  # noqa: BLE001 -- discovery never fails on the scan-folder table
        folders = []
    entries = [(cache.hub_cache, False), (cache.cache_home, False)]
    entries.extend((folder.get("path") or "", bool(folder.get("recursive"))) for folder in folders)
    roots: list[Path] = []
    for path, recursive in entries:
        root = Path(path)
        if not _is_dir(root):
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            children = []
        subdirs = sorted(
            c for c in children if not c.name.startswith((".", *_HUB_REPO_PREFIXES)) and _is_dir(c)
        )
        roots.append(root)
        roots.extend(subdirs[:_MAX_SCAN_FOLDER_SUBDIRS])
        if recursive:
            # Same bounded walk the model scan uses for recursive folders, so
            # a LoRA nested below a sub-folder is picked up like a model is.
            from hub.services.models.local_inventory import nested_scan_roots
            roots.extend(nested_scan_roots(root, include_loadable = True))
        roots.extend(comfy_lora_scan_roots(root))
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = os.path.normcase(str(root))
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _account_allows():
    """Managed accounts only see adapters inside readable paths, so symlinks cannot leak files."""
    from hub.services.models import account_access

    if not account_access.managed_account():
        return lambda p: True

    def allows(p: Path) -> bool:
        sidecar = p.with_suffix(".json")
        return account_access.model_visible(str(p)) and (
            not os.path.lexists(sidecar) or account_access.model_visible(str(sidecar))
        )

    return allows


HIDDEN_LORA = "another account's LoRA"


def may_use(lora_id: str) -> bool:
    from hub.services.models import account_access

    if not account_access.managed_account():
        return True
    pick = SimpleNamespace(loras = [SimpleNamespace(id = lora_id)])
    try:
        for reference in account_access.media_adapter_references(pick):
            account_access.require_model_access(reference, offline = True)
    except Exception:  # noqa: BLE001 - a refusal or an unreadable folder must not fail a status or a recipe
        return False
    return True


def hidden_loras(brought: Any) -> set[str]:
    from hub.services.models import account_access
    from utils.account_context import current_account_id

    if not account_access.managed_account():
        return set()
    me = current_account_id()
    return {i for i, account in set(brought) if account != me and not may_use(i)}


def _open_pinned(path: Path):
    """Check the handle is the resolved file, so a swapped link cannot redirect."""
    f = open(path, "rb")
    try:
        real = os.path.realpath(path)
        st, now = os.fstat(f.fileno()), os.stat(real)
        if (st.st_dev, st.st_ino) != (now.st_dev, now.st_ino) or not _account_allows()(Path(real)):
            raise FileNotFoundError(f"LoRA file '{path.name}' is not readable here")
    except BaseException:
        f.close()
        raise
    return f


def _pinned_sidecar(weight_path: Path) -> Optional[dict]:
    try:
        with _open_pinned(weight_path.with_suffix(".json")) as f:
            data = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _scan_folder_id(path: Path, real: str) -> str:
    # Keyed on the path, not scan order, so saved recipes never drift to another folder's same-named file.
    return f"{path.stem}-{hashlib.sha1(os.fsencode(real)).hexdigest()[:8]}"


@in_scan_memo
def _scan_local() -> list[LoraCatalogEntry]:
    root_dir = loras_dir()
    allows = _account_allows()
    files = [p for p in _weight_files(root_dir) if allows(p)]
    # Same-stem files across extensions collide on id (== stem); they keep the full filename.
    stem_counts: dict[str, int] = {}
    for p in files:
        stem_counts[p.stem] = stem_counts.get(p.stem, 0) + 1
    found = [(p, p.name if stem_counts.get(p.stem, 0) > 1 else p.stem) for p in files]
    used = {entry_id for _, entry_id in found}
    seen = {os.path.normcase(os.path.realpath(p)) for p in files}
    for root in _scan_folder_roots():
        for p in _weight_files(root):
            key = os.path.normcase(os.path.realpath(p))
            if key in seen or not is_image_lora_file(p) or not allows(p):
                continue
            seen.add(key)
            entry_id = _scan_folder_id(p, key)
            if entry_id in used:
                continue
            used.add(entry_id)
            found.append((p, entry_id))

    entries: list[LoraCatalogEntry] = []
    # Size and metadata alone fit two different same-rank LoRAs, so the bytes at both ends must match too.
    originals: dict[tuple, tuple[str, Path]] = {}
    for p, entry_id in found:
        try:
            size = p.stat().st_size
        except OSError:
            size = 0
        sidecar = _sidecar_data(p) or {}
        meta = {k: v for k, v in sidecar.items() if k != "kind"}
        signature = (
            (size, json.dumps(meta, sort_keys = True, default = str)) if "created_at" in meta else None
        )
        copy_of = None
        if p.parent == root_dir:
            if signature:
                originals.setdefault(signature, (entry_id, p))
        elif signature in originals and _same_ends(originals[signature][1], p):
            copy_of = originals[signature][0]
        families, weight_default = _read_lora_sidecar(p)
        entries.append(
            LoraCatalogEntry(
                id = entry_id,
                display_name = entry_id if p.parent == root_dir else p.stem,
                source = "local",
                fmt = "gguf" if p.suffix.lower() == ".gguf" else "safetensors",
                local_path = str(p),
                size_bytes = size,
                families = families,
                weight_default = weight_default,
                fine_tuned = sidecar.get("source") == "studio-trained",
                copy_of = copy_of,
            )
        )
    return entries


def _same_ends(
    a: Path,
    b: Path,
    n: int = 1 << 16,
) -> bool:
    if left_unread_in_a_list(a) or left_unread_in_a_list(b):
        return False
    try:
        with _open_pinned(a) as fa, _open_pinned(b) as fb:
            if fa.read(n) != fb.read(n):
                return False
            for f in (fa, fb):
                f.seek(max(0, os.fstat(f.fileno()).st_size - n))
            return fa.read(n) == fb.read(n)
    except OSError:
        return False


def _sidecar_data(weight_path: Path) -> Optional[dict]:
    sidecar = weight_path.with_suffix(".json")
    if is_unlisted(sidecar):
        return None
    try:
        data = json.loads(sidecar.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _has_lora_sidecar(path: Path) -> bool:
    data = _sidecar_data(path)
    return data is not None and (
        data.get("kind") == LORA_SIDECAR_KIND or data.get("source") == "studio-trained"
    )


def is_image_lora_file(path: Path) -> bool:
    """Sidecar-marked image LoRA, or a LoRA-tensor .safetensors with no model marker beside it."""
    if path.suffix.lower() not in _ALL_EXTS:
        return False
    if _has_lora_sidecar(path):
        return True
    return (
        path.suffix.lower() == ".safetensors"
        and not any(
            os.path.lexists(path.with_name(f"{stem}.json")) for stem in _MODEL_SENTINEL_STEMS
        )
        and inspect_checkpoint(str(path)).role == ROLE_LORA
    )


def _read_lora_sidecar(weight_path: Path) -> tuple[tuple[str, ...], float]:
    data = _sidecar_data(weight_path)
    if data is None:
        return (), 1.0
    raw_family = data.get("family")
    raw_families = data.get("families")
    names: list[str] = []
    if isinstance(raw_families, (list, tuple)):
        names = [str(f).strip().lower() for f in raw_families if str(f).strip()]
    elif isinstance(raw_family, str) and raw_family.strip():
        names = [raw_family.strip().lower()]
    weight_default = 1.0
    raw_weight = data.get("weight_default")
    if isinstance(raw_weight, (int, float)) and raw_weight > 0:
        weight_default = float(raw_weight)
    return tuple(names), weight_default


def list_loras(
    *,
    family: Optional[str] = None,
    include_copies: bool = False,
    task: Optional[str] = None,
) -> list[LoraCatalogEntry]:
    from .lora_repo_files import made_for_another

    merged = [e for e in list(_CURATED) + _scan_local() if include_copies or not e.copy_of]
    if family:
        fam = family.strip().lower()
        merged = [e for e in merged if not e.families or fam in {f.lower() for f in e.families}]
    if task:
        merged = [
            e
            for e in merged
            if e.source == "local"
            or not made_for_another(e.repo_id or "", e.weight_name or "", task)
        ]
    merged.sort(key = lambda e: (e.source != "local", e.display_name.lower()))
    return merged


def two_expert_family(family: Optional[str]) -> bool:
    """A two-expert video family (Wan2.2-A14B) loads only high / low-noise pairs."""
    if not family:
        return False
    try:
        from .video_families import detect_video_family
        fam = detect_video_family("", override = family)
    except Exception:  # noqa: BLE001 - an image family name is not a video family
        return False
    return bool(getattr(fam, "is_moe", False))


def _catalog_by_id() -> dict[str, LoraCatalogEntry]:
    return {e.id: e for e in (list(_CURATED) + _scan_local())}


def unlisted_local_lora(lora_id: str) -> Optional[LoraCatalogEntry]:
    """A chosen LoRA that is only online, so no list could tell what it is: reads that one file."""
    allows = _account_allows()
    for root in _scan_folder_roots():
        for p in _weight_files(root):
            if (
                lora_id.startswith(p.stem)
                and not file_contents_available_locally(p)
                and _scan_folder_id(p, os.path.normcase(os.path.realpath(p))) == lora_id
                and allows(p)
                and is_image_lora_file(p)
            ):
                return next((e for e in _scan_local() if e.id == lora_id), None)
    return None


def recommended_scheduler(lora_ids: Any) -> tuple[tuple[str, Any], ...]:
    curated = {e.id: e for e in _CURATED if e.recommended_scheduler}
    for lora_id in lora_ids or ():
        entry = curated.get(str(lora_id))
        if entry is not None:
            return entry.recommended_scheduler
    return ()


def recommended_params(lora_ids: Any) -> Optional[tuple[int, float]]:
    """Curated entries only (in memory, no folder scan), so a status poll may call it."""
    curated = {e.id: e for e in _CURATED if e.recommended_steps}
    for lora_id in lora_ids or ():
        entry = curated.get(str(lora_id))
        if entry is not None:
            return int(entry.recommended_steps), float(entry.recommended_guidance or 1.0)
    return None


def _staging_name(dest_dir: Path, stem: str) -> str:
    # Not mkstemp: its 0600 file would publish an owner-only marker; a fresh open() honours the umask.
    import secrets
    return str(dest_dir / f".lora-export.{secrets.token_hex(8)}.part")


def export_local_lora(lora_id: str, dest_dir: Path) -> Path:
    """Copy a listed local adapter, by catalog id and not a path, with its sidecar; returns the weight file."""
    import filecmp
    import shutil

    entry = next((e for e in _scan_local() if e.id == lora_id), None)
    entry = entry or unlisted_local_lora(lora_id)
    if entry is None or not entry.local_path:
        raise FileNotFoundError(f"no local image LoRA named '{lora_id}'")
    src = Path(entry.local_path)
    dest_dir.mkdir(parents = True, exist_ok = True)

    def _free(out: Path) -> bool:
        # A "<x>.index" stem would write a weight index sidecar (model.safetensors.index.json).
        if out.stem.lower() in _MODEL_SENTINEL_STEMS or out.stem.lower().endswith(".index"):
            return False
        if out.exists() and os.path.samefile(src, out):
            return True
        # The sidecar is per stem, so a sibling weight of another format would share it.
        if any(
            c.name != out.name
            and c.stem.casefold() == out.stem.casefold()
            and c.suffix.lower() in _ALL_EXTS
            for c in dest_dir.iterdir()
        ):
            return False
        if not out.exists():
            return not out.with_suffix(".json").exists()
        return filecmp.cmp(src, out, shallow = False) and (
            not out.with_suffix(".json").exists() or _has_lora_sidecar(out)
        )

    with _EXPORT_LOCK:
        out, n = dest_dir / src.name, 2
        while not _free(out):
            out = dest_dir / f"{src.stem}-{n}{src.suffix}"
            n += 1
        meta = json.dumps({**(_pinned_sidecar(src) or {}), "kind": LORA_SIDECAR_KIND}, indent = 2)
        copy = not (out.exists() and os.path.samefile(src, out))
        # Both files are staged under names no scanner reads, so a failed export leaves nothing behind.
        sidecar = out.with_suffix(".json")
        staged: list[str] = []
        new_sidecar = not sidecar.exists()
        try:
            if copy:
                staged.append(_staging_name(dest_dir, src.stem))
                with _open_pinned(src) as fsrc, open(staged[-1], "xb") as fdst:
                    shutil.copyfileobj(fsrc, fdst)
                    st = os.fstat(fsrc.fileno())
                os.chmod(staged[-1], stat.S_IMODE(st.st_mode))
                os.utime(staged[-1], ns = (st.st_atime_ns, st.st_mtime_ns))
            staged.append(_staging_name(dest_dir, src.stem))
            Path(staged[-1]).write_text(meta, encoding = "utf-8")
            # Marker first: a scanner must never see the weight unmarked.
            os.replace(staged[-1], sidecar)
            if copy:
                os.replace(staged[0], out)
        except BaseException:
            for tmp in staged:
                Path(tmp).unlink(missing_ok = True)
            if new_sidecar and not out.exists():
                sidecar.unlink(missing_ok = True)
            raise
    return out


class LoraSelectionError(ValueError):
    """A LoRA selection the loaded model cannot take; the caller's to fix."""


class LoraFileChoiceError(LoraSelectionError):
    """A repo named without a file, where the file is the user's choice."""


_CACHE_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "diffusion_lora_cache_only", default = False
)


@contextlib.contextmanager
def cache_only_loras():
    token = _CACHE_ONLY.set(True)
    try:
        yield
    finally:
        _CACHE_ONLY.reset(token)


def _not_cached_message(spec_id: str) -> str:
    return (
        f"LoRA '{spec_id}' is not downloaded on this machine, and the chat only uses adapters that "
        "are. Download it on the Images page, or pick an installed adapter."
    )


LORA_RELOAD_REFUSAL = "lora-reload"
LORA_RELOAD_OPENAI_CODE = "lora_reload_required"

LORA_RELOAD_REMEDY = (
    "Reload the model with the LoRA selection: on the Images page click Reapply (Generate and this error offer "
    'the same reload), or send the adapters as "loras" in POST /api/inference/images/load. Without an '
    "int8 file that takes LoRAs, the reload rebuilds the transformer from its full-precision weights, which may "
    "download them first."
)


class LoraReloadRequiredError(LoraSelectionError):
    """The loaded build fixes its adapters at load time; never reload silently behind a generate."""

    refusal = LORA_RELOAD_REFUSAL
    openai_code = LORA_RELOAD_OPENAI_CODE


def _lora_source(
    spec_id: str,
    *,
    family: Optional[str],
    hf_token: Optional[str],
    catalog: dict[str, LoraCatalogEntry],
    local_files_only: bool,
    task: Optional[str] = None,
) -> LoraCatalogEntry:
    """Select the same adapter files for a preview and a load, without fetching weights."""
    entry = catalog.get(spec_id)
    if entry is None and "/" not in spec_id:
        entry = unlisted_local_lora(spec_id)
    if entry is not None:
        req_fam = (family or "").strip().lower()
        if entry.families and req_fam and req_fam not in {f.lower() for f in entry.families}:
            raise LoraSelectionError(
                f"LoRA '{spec_id}' is for {', '.join(entry.families)}, not the loaded "
                f"'{family}' model family; pick a LoRA built for this family."
            )
        if entry.source == "local":
            return entry
        if not entry.repo_id or not entry.weight_name:
            raise LoraSelectionError(f"LoRA '{spec_id}' has no downloadable weight")
        return entry

    if "/" in spec_id:
        repo_id, _, weight_name = spec_id.partition(":")
        weight_name = weight_name or None
        if weight_name is not None:
            # Reject traversal / absolute paths so the file stays inside the HF cache.
            if (
                ".." in weight_name
                or weight_name.startswith(("/", "\\", "~"))
                or "\\" in weight_name
                or names_own_place(weight_name)
            ):
                raise ValueError(f"invalid LoRA weight file path '{weight_name}'")
        if weight_name is None:
            weight_name = (
                _pick_task_weight_file(repo_id, hf_token, local_files_only, task)
                if task
                else _pick_repo_weight_file(repo_id, hf_token, local_files_only = local_files_only)
            )
        ext = os.path.splitext(weight_name)[1].lower()
        if ext not in _ALL_EXTS:
            raise ValueError(f"unsupported LoRA file '{weight_name}' (need .safetensors/.gguf)")
        return LoraCatalogEntry(
            id = spec_id,
            display_name = repo_id,
            source = "hub",
            fmt = "gguf" if ext == ".gguf" else "safetensors",
            repo_id = repo_id,
            weight_name = weight_name,
        )

    raise FileNotFoundError(
        f"unknown LoRA '{spec_id}': not a local adapter, catalog entry, or HF repo id"
    )


def lora_plan_files(
    specs: Any,
    *,
    family: Optional[str],
    hf_token: Optional[str],
    task: Optional[str] = None,
) -> dict[str, list[str]]:
    catalog = _catalog_by_id()
    files: dict[str, list[str]] = {}
    for spec in specs:
        spec_id, weight = (spec.id, spec.weight) if hasattr(spec, "id") else spec
        if not weight:
            continue
        entry = _lora_source(
            spec_id,
            family = family,
            hf_token = hf_token,
            catalog = catalog,
            local_files_only = _CACHE_ONLY.get(),
            task = task,
        )
        if entry.source == "local":
            continue
        if entry.fmt != "safetensors":
            raise LoraSelectionError(
                "GGUF LoRA adapters are not supported on the diffusers engine."
            )
        names = files.setdefault(entry.repo_id, [])
        for name in (entry.weight_name, entry.weight_name_2):
            if name and name not in names:
                names.append(name)
    return files


def lora_sources(
    loras: Any,
    *,
    family: Optional[str],
    hf_token: Optional[str],
    task: Optional[str] = None,
) -> list[tuple[str, str] | str]:
    """Files a load of loras opens, nothing downloaded: a Hub file as (repo, name), else a path on disk."""
    hf_token = (hf_token or "").strip() or None
    out: list[tuple[str, str] | str] = []
    for lora in loras:
        spec = (lora.id, lora.weight) if hasattr(lora, "id") else tuple(lora)
        if spec[1] == 0:
            continue
        hub_error: Optional[Exception] = None
        try:
            files = lora_plan_files([spec], family = family, hf_token = hf_token, task = task)
        except LoraFileChoiceError:
            raise
        except Exception as exc:  # noqa: BLE001 - the Hub did not answer: a cached copy decides
            files, hub_error = {}, exc
        if files:
            out += [(repo, name) for repo, names in files.items() for name in names]
            continue
        try:
            resolved = resolve_specs([spec], family = family, local_files_only = True, task = task)
        except Exception as exc:  # noqa: BLE001
            raise hub_error or exc
        out += [r.path for r in resolved]
    return out


def lora_file_keys(source: tuple[str, str] | str, hf_token: Optional[str] = None) -> list[str]:
    return list(lora_file_shapes(source, hf_token))


def lora_file_shapes(
    source: tuple[str, str] | str, hf_token: Optional[str] = None
) -> dict[str, list[int]]:
    hf_token = (hf_token or "").strip() or None
    if isinstance(source, tuple):
        from huggingface_hub import HfApi
        try:
            if _CACHE_ONLY.get():
                raise FileNotFoundError(f"'{source[1]}' of '{source[0]}' is not downloaded")
            meta = HfApi().parse_safetensors_file_metadata(*source, token = hf_token)
            return {key: list(info.shape) for key, info in meta.tensors.items()}
        except Exception as hub_error:  # noqa: BLE001 - offline
            from utils import hf_xet_fallback
            try:
                source = hf_xet_fallback.hf_hub_download_with_xet_fallback(
                    *source, hf_token, local_files_only = True, reuse_other_cache_root = True
                )
            except Exception:  # noqa: BLE001 - not cached either
                raise hub_error
    try:
        header_len, header = _read_safetensors_header(str(source))
        _tensor_data_end(header, os.path.getsize(source) - 8 - header_len)
        return {key: list(info["shape"]) for key, info in header.items() if key != "__metadata__"}
    except _BAD_HEADER_ERRORS as exc:
        raise ValueError(f"{Path(source).name} is not a complete .safetensors file.") from exc


def lora_refusal(exc: BaseException) -> Optional[LoraSelectionError]:
    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    if isinstance(exc, LoraSelectionError):
        return exc
    if isinstance(
        exc,
        (
            FileNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
            EntryNotFoundError,
            GatedRepoError,
        ),
    ):
        return LoraSelectionError(_scrub_hub_url(str(exc)))
    return None


def resolve_one(
    spec_id: str,
    weight: float,
    *,
    family: Optional[str] = None,
    hf_token: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    catalog: Optional[dict[str, LoraCatalogEntry]] = None,
    local_files_only: bool = False,
    task: Optional[str] = None,
) -> ResolvedLora:
    """Enforces family tags here, not only in the picker, so direct API calls cannot skip them."""
    local_files_only = local_files_only or _CACHE_ONLY.get()
    # An empty token triggers an auth error instead of anonymous access; normalise to None.
    hf_token = hf_token.strip() if hf_token and hf_token.strip() else None
    if catalog is None:
        catalog = _catalog_by_id()
    entry = _lora_source(
        spec_id,
        family = family,
        hf_token = hf_token,
        catalog = catalog,
        local_files_only = local_files_only,
        task = task,
    )
    if entry.source == "local":
        path = entry.local_path or ""
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"LoRA '{spec_id}' is no longer present on disk")
        # Re-checked here: the catalog can predate a slow download of an earlier stacked LoRA.
        if not _account_allows()(Path(path)):
            raise FileNotFoundError(f"LoRA '{spec_id}' is no longer present on disk")
        return ResolvedLora(spec_id, sanitize_alias(spec_id), path, entry.fmt, weight)

    def fetch(name: str) -> str:
        path = hf_hub_download_with_xet_fallback(
            entry.repo_id,
            name,
            hf_token,
            cancel_event = cancel_event,
            local_files_only = local_files_only,
            reuse_other_cache_root = local_files_only,
        )
        # On Windows a fresh download and a cache hit differ in slashes; loaded adapters are matched by path.
        return str(Path(path))

    path = fetch(entry.weight_name)
    path_2 = fetch(entry.weight_name_2) if entry.weight_name_2 else None
    alias = sanitize_alias(spec_id if spec_id in catalog else entry.repo_id)
    return ResolvedLora(spec_id, alias, path, entry.fmt, weight, path_2)


def _repo_file_names(repo_id: str, hf_token: Optional[str], local_files_only: bool) -> list[str]:
    from huggingface_hub import HfApi

    from hub.utils.gguf import drop_shadowed_appledouble_names

    if local_files_only:
        from huggingface_hub import snapshot_download

        from utils.hf_cache_settings import get_hf_cache_paths

        # Plan and fetch both check the configured cache and the original Hub cache.
        listed = []
        for cache_dir in (str(get_hf_cache_paths().hub_cache), None):
            try:
                root = snapshot_download(
                    repo_id, token = hf_token, local_files_only = True, cache_dir = cache_dir
                )
                listed.extend(
                    Path(folder, name).relative_to(root).as_posix()
                    for folder, _dirs, names in os.walk(root)
                    for name in names
                )
            except FileNotFoundError:
                if cache_dir is None and not listed:
                    raise
        listed = sorted(set(listed))
    else:
        listed = sorted(HfApi(token = hf_token).list_repo_files(repo_id))
    return drop_shadowed_appledouble_names(listed)


def _no_weight_file(repo_id: str) -> FileNotFoundError:
    return FileNotFoundError(f"no .safetensors/.gguf LoRA file found in '{repo_id}'")


def _pick_task_weight_file(
    repo_id: str, hf_token: Optional[str], local_files_only: bool, task: str
) -> str:
    from .lora_repo_files import choose_for_task

    def header(name: str) -> Optional[tuple[str, list[str]]]:
        from huggingface_hub import HfApi
        try:
            meta = HfApi().parse_safetensors_file_metadata(repo_id, name, token = hf_token)
        except Exception:  # noqa: BLE001 - an unread header leaves the file in the list
            return None
        return json.dumps(meta.metadata or {}), list(meta.tensors)

    names = _repo_file_names(repo_id, hf_token, local_files_only)
    name, why = choose_for_task(repo_id, names, task, None if local_files_only else header)
    if name:
        return name
    raise LoraFileChoiceError(why) if why else _no_weight_file(repo_id)


def _pick_repo_weight_file(
    repo_id: str,
    hf_token: Optional[str],
    local_files_only: bool = False,
) -> str:
    from hub.utils.gguf import is_imatrix_filename

    from .lora_repo_files import choose_in_subfolders

    files = _repo_file_names(repo_id, hf_token, local_files_only)
    safes = [f for f in files if f.lower().endswith(".safetensors") and "/" not in f]
    if len(safes) == 1:
        return safes[0]
    for f in safes:
        if "lora" in f.lower():
            return f
    if safes:
        return safes[0]
    ggufs = [
        f
        for f in files
        if f.lower().endswith(".gguf") and "/" not in f and not is_imatrix_filename(f)
    ]
    if ggufs:
        return ggufs[0]
    name, why = choose_in_subfolders(repo_id, files)
    if name:
        return name
    raise LoraFileChoiceError(why) if why else _no_weight_file(repo_id)


def _scrub_hub_url(msg: str) -> str:
    cleaned = re.sub(r"https?://\S+", "", msg)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def resolve_specs(
    specs: list[tuple[str, float]],
    *,
    family: Optional[str] = None,
    hf_token: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    local_files_only: bool = False,
    task: Optional[str] = None,
) -> list[ResolvedLora]:
    """Maps not-found and gated Hub errors to 400, but not base HfHubHTTPError, so a Hub 5xx stays 500."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    cache_only = _CACHE_ONLY.get()
    local_files_only = local_files_only or cache_only
    out: list[ResolvedLora] = []
    catalog = _catalog_by_id() if any(weight != 0 for _, weight in specs) else {}
    try:
        for spec_id, weight in specs:
            if weight == 0:
                continue
            try:
                resolved = resolve_one(
                    spec_id,
                    weight,
                    family = family,
                    hf_token = hf_token,
                    cancel_event = cancel_event,
                    catalog = catalog,
                    local_files_only = local_files_only,
                    task = task,
                )
            except LocalEntryNotFoundError as exc:
                if not cache_only:
                    raise
                raise LoraSelectionError(_not_cached_message(spec_id)) from exc
            out.append(resolved)
    except RuntimeError as exc:
        if str(exc) == "Cancelled":
            raise RuntimeError(DIFFUSION_CANCELLED_MSG) from exc
        raise
    except Exception as exc:
        refusal = lora_refusal(exc)
        if refusal is None or refusal is exc:
            raise
        raise refusal from exc
    return out


# Gaps in fused FLUX.1 / MOSS-Image q/k/v stop sd.cpp and GGUFs drop them; zero pairs fill them.
_FLUX1_SPLIT_FAMILIES = frozenset(
    {"flux.1", "flux.1-kontext", "flux.2-klein", "flux.2-dev", "moss-image"}
)
_FLUX1_SPLIT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("transformer_blocks", ("attn.to_q", "attn.to_k", "attn.to_v")),
    ("transformer_blocks", ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")),
    ("single_transformer_blocks", ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")),
    ("layers", ("proj.q", "proj.k", "proj.v")),
)
_FLUX1_SPLIT_KEY_RE = re.compile(
    r"^(?P<block>(?:transformer\.|diffusion_model\.|lora_unet_|lycoris_)?"
    r"(?P<kind>single_transformer_blocks|transformer_blocks|layers)[._]\d+[._])"
    r"(?P<mod>attn[._]to_[qkv]|attn[._]add_[qkv]_proj|proj_mlp|proj\.[qkv])"
    r"\.(?:lora_(?P<ab>[AB])(?:\.default)?|lora[._](?P<side>down|up))\.weight$"
)
_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I64": 8, "U64": 8, "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}  # fmt: skip
_FLUX1_MLP_RATIO = 4
# Real FLUX.1 pieces total under 1 MiB; a bigger header is not padded.
_FLUX1_MAX_SPLIT_PAD_BYTES = 256 * 1024 * 1024


def _read_safetensors_header(path: str) -> tuple[int, dict]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("not a safetensors file")
        n = int.from_bytes(raw, "little")
        if n <= 0 or n > 100 * 1024 * 1024:
            raise ValueError("implausible safetensors header size")
        header = json.loads(f.read(n))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object")
    return n, header


def flux1_missing_split_pieces(header: dict) -> dict[str, tuple[str, list[int]]]:
    present: dict[tuple[str, str], dict[str, dict]] = {}
    kinds: dict[str, str] = {}
    for name, info in header.items():
        m = _FLUX1_SPLIT_KEY_RE.match(name)
        if m is None or not isinstance(info, dict):
            continue
        part = m.group("ab") or {"down": "A", "up": "B"}[m.group("side")]
        mod = m.group("mod").replace("attn_", "attn.")
        present.setdefault((m.group("block"), mod), {})[part] = info
        kinds[m.group("block")] = m.group("kind")
    out: dict[str, tuple[str, list[int]]] = {}
    for block in sorted(kinds):
        kind = kinds[block]
        for group_kind, mods in _FLUX1_SPLIT_GROUPS:
            if group_kind != kind:
                continue
            have = [present.get((block, mod), {}) for mod in mods]
            ref = next((p for p in have if "A" in p and "B" in p), None)
            if ref is None:
                continue
            a_shape = ref["A"].get("shape") or []
            if len(a_shape) != 2:
                continue
            hidden = int(a_shape[1])
            dtype = str(ref["A"].get("dtype") or "F32")
            if dtype not in _SAFETENSORS_DTYPE_BYTES:
                continue
            for mod, pair in zip(mods, have):
                if "A" in pair and "B" in pair:
                    continue
                out_dim = hidden * _FLUX1_MLP_RATIO if mod == "proj_mlp" else hidden
                stem = block + (mod.replace(".", "_") if block.endswith("_") else mod)
                out[f"{stem}.lora_A.weight"] = (dtype, [1, hidden])
                out[f"{stem}.lora_B.weight"] = (dtype, [out_dim, 1])
    return out


_MOSS_KOHYA_KEY_RE = re.compile(
    r"^lora_unet_layers_(\d+)_proj_(qkv|q|k|v|o|ffn_up_gate|ffn_down)\.(.+)$"
)
_FLUX3_NATIVE_LAYERS = {
    "x_embedders.": "emb_in.",
    "context_embedder.": "txt_in.",
    "timestep_embedder.linear_1.": "time_in.in_layer.",
    "timestep_embedder.linear_2.": "time_in.out_layer.",
    "target_timestep_embedder.linear_1.": "ref_time_in.in_layer.",
    "target_timestep_embedder.linear_2.": "ref_time_in.out_layer.",
    "norm_out.linear.": "final_layer.image.adaLN_modulation.1.",
    "proj_out.": "final_layer.image.linear.",
}
_KOHYA_LORA_PREFIXES = ("lora_unet_", "lycoris_")
_FLUX2_NATIVE_LAYERS = {
    "x_embedder.": "img_in.",
    "context_embedder.": "txt_in.",
    "time_guidance_embed.timestep_embedder.linear_1.": "time_in.in_layer.",
    "time_guidance_embed.timestep_embedder.linear_2.": "time_in.out_layer.",
    "time_guidance_embed.guidance_embedder.linear_1.": "guidance_in.in_layer.",
    "time_guidance_embed.guidance_embedder.linear_2.": "guidance_in.out_layer.",
    "double_stream_modulation_img.linear.": "double_stream_modulation_img.lin.",
    "double_stream_modulation_txt.linear.": "double_stream_modulation_txt.lin.",
    "single_stream_modulation.linear.": "single_stream_modulation.lin.",
    "norm_out.linear.": "final_layer.adaLN_modulation.1.",
    "proj_out.": "final_layer.linear.",
}
_FLUX2_BLOCK_LAYERS = {
    "single_transformer_blocks": {"attn.to_qkv_mlp_proj": "linear1", "attn.to_out": "linear2"},
    "transformer_blocks": {
        "ff.linear_in": "img_mlp.0",
        "ff.linear_out": "img_mlp.2",
        "ff_context.linear_in": "txt_mlp.0",
        "ff_context.linear_out": "txt_mlp.2",
    },
}
_FLUX2_BLOCK_KEY_RE = re.compile(
    r"^(single_transformer_blocks|transformer_blocks)\.(\d+)\.((?:attn|ff|ff_context)\.\w+)\.(?!\d)(.+)$"
)
_KOHYA_LAYER_NAMES = {
    "flux.2": re.compile(
        r"(double_stream_modulation_img|double_stream_modulation_txt|single_stream_modulation"
        r"|single_transformer_blocks|transformer_blocks|double_blocks|single_blocks|(?:img|txt)_(?:attn|mlp|in)"
        r"|to_qkv_mlp_proj|to_add_out|to_[qkv]|to_out|add_[qkv]_proj|norm_added_[qk]|norm_[qk]|(?:query|key)_norm"
        r"|ff_context|linear_(?:in|out|1|2)|(?:x|context|timestep|guidance)_embedder|time_guidance_embed"
        r"|(?:time|guidance)_in|(?:in|out)_layer|final_layer|adaLN_modulation|proj_out|norm_out)"
    ),
    "qwen-image-2.1": re.compile(
        r"(transformer_blocks|to_[qkv]|to_out|norm_[qk]|img_mlp|gate_(?:layer|up)|(?:img|txt)_in|(?:in|out)_layer"
        r"|text_norm|time_text_embed|timestep_embedder|linear_[12]|norm_out|proj_out)"
    ),
    "z-image": re.compile(
        r"(noise_refiner|context_refiner|feed_forward|adaLN_modulation|(?:all_)?x_embedder|(?:cap|t)_embedder"
        r"|(?:all_)?final_layer|to_[qkv]|to_out|norm_[qk]|[qk]_norm)"
    ),
}
# Names the engine splits wrongly. Of a lycoris_ file it finds only the transformer blocks.
_LYCORIS_LOST = r"^lycoris_(?!(?:single_)?transformer_blocks_)|"
_KOHYA_SPLIT_BY_ENGINE = {
    "flux.1": re.compile(
        _LYCORIS_LOST
        + r"(?:^|_)(?:time_text_embed|context_embedder|norm_out|norm_added_k|norm_[qk])(?:_|$)"
    ),
    "qwen-image": re.compile(
        _LYCORIS_LOST
        + r"(?:^|_)(?:(?:img|txt)_in|txt_norm|norm_out|time_text_embed|norm_added_k|norm_[qk])(?:_|$)"
    ),
    "krea-2": re.compile(
        _LYCORIS_LOST
        + r"(?:^|_)(?:to_gate|img_in|txt_in|norm_[qk]|final_layer|time_embed|time_mod_proj)(?:_|$)"
    ),
}
_KOHYA_SPLIT_LAYER_NAMES = {
    "flux.1": re.compile(
        r"(single_transformer_blocks|transformer_blocks|(?:double|single)_blocks|(?:img|txt)_(?:attn|mlp|mod|in)"
        r"|to_[qkv]|to_out|to_add_out|add_[qkv]_proj|norm_added_[qk]|norm_[qk](?=_|$)|(?:query|key)_norm"
        r"|ff_context|norm1_context|proj_mlp|(?:time|vector|guidance)_in|(?:in|out)_layer|final_layer"
        r"|adaLN_modulation|time_text_embed|(?:x|context|timestep|guidance|text)_embedder|linear_[12]"
        r"|norm_out|proj_out)"
    ),
    "qwen-image": re.compile(
        r"(transformer_blocks|to_[qkv]|to_out|add_[qkv]_proj|to_add_out|norm_added_[qk]|norm_[qk]"
        r"|(?:img|txt)_(?:mlp|mod|in|norm)|time_text_embed|timestep_embedder|linear_[12]|norm_out|proj_out)"
    ),
    "krea-2": re.compile(
        r"(transformer_blocks|text_fusion|(?:layerwise|refiner)_blocks|to_[qkv]|to_out|to_gate|norm_[qk]"
        r"|(?:img|txt)_in|final_layer|time_embed|time_mod_proj|linear_[12])"
    ),
}
# Krea 2 names these scale / lin, not weight; published files leave that name out.
_KREA2_UNNAMED_PARAM_RE = re.compile(
    r"(\.qnorm|\.knorm|\.prenorm|\.postnorm|txtmlp\.0|last\.norm|\.mod|last\.modulation)(?=\.(?:lora[._]|(?:alpha|scale|diff)$))"
)
# XLabs' lora1 is the picture's layer, lora2 the prompt's (PyTorch's _convert_xlabs_flux_lora_to_diffusers).
_XLABS_KEY_RE = re.compile(
    r"double_blocks\.(\d+)\.processor\.(qkv|proj)_lora([12])\.(down|up)\.weight"
)
# sd.cpp does not split these underscores for FLUX.1.
_FLUX1_KOHYA_LAYERS = {
    name.replace(".", "_"): name
    for name in (
        "img_in",
        "txt_in",
        *(f"{part}_in.{layer}_layer" for part in ("time", "vector", "guidance") for layer in ("in", "out")),
        "final_layer.linear",
        "final_layer.adaLN_modulation.1",
    )
}  # fmt: skip
# A file adapting none of these layers would render the plain model without an error.
_NATIVE_LORA_LAYER_RE = {
    "flux.1": re.compile(
        r"(?:lora_unet_|lycoris_)?(?:(?:(?:double|single)_blocks|(?:single_)?transformer_blocks)[._]\d+[._]"
        r"(?!processor)|img_in|txt_in|time_in|vector_in|guidance_in|final_layer|(?:x|context)_embedder"
        r"|time_text_embed|norm_out|proj_out)"
    ),
    "flux.2": re.compile(
        r"(?:double_blocks|single_blocks|transformer_blocks\.[0-7]\.attn|(?:double|single)_stream_modulation\w*|img_in|txt_in"
        r"|time_in|guidance_in|final_layer)\."
    ),
    "qwen-image-2.1": re.compile(
        r"(?:transformer_blocks\.\d+\.(?:attn\.(?:to_(?:[qkv]|out)|norm_[qk])|img_mlp\.\w+)|img_in|txt_in|modulation"
        r"|time_text_embed|norm_out|proj_out)\."
    ),
    "z-image": re.compile(
        r"(?:(?:layers|noise_refiner|context_refiner)\.\d+\.(?:attention|feed_forward|adaLN_modulation)|cap_embedder"
        r"|t_embedder|(?:all_)?x_embedder|(?:all_)?final_layer)\."
    ),
    "qwen-image": re.compile(
        r"(?:lora_unet_|lycoris_)?(?:transformer_blocks[._]\d+[._](?:attn[._](?:to_[qkv]|add_[qkv]_proj|to_out|to_add_out"
        r"|norm_(?:added_)?[qk])|(?:img|txt)_(?:mlp|mod))|img_in|txt_in|txt_norm|time_text_embed|norm_out|proj_out)[._]"
    ),
    "krea-2": re.compile(
        r"(?:lora_unet_|lycoris_)?(?:(?:(?:txtfusion|text_fusion)[._](?:layerwise|refiner)_blocks|(?:transformer_)?blocks)"
        r"[._]\d+[._](?:attn[._](?:w[qkvo]|gate|qkv|qknorm|to_(?:[qkv]|qkv|out|gate)|norm_[qk])|mlp|ff|mod|prenorm|postnorm"
        r"|norm[12])|(?:txtfusion|text_fusion)[._]projector|first|last|tmlp|tproj|txtmlp|img_in|final_layer|time_embed"
        r"|time_mod_proj|txt_in)[._]"
    ),
    "moss-image": re.compile(
        r"(?:layers|text_embedder|time_embedding|video_embedder|shared_block_modulation|video_head_modulation"
        r"|final_linear_video)\."
    ),
    "flux.3": re.compile(
        r"(?:content_mode_blocks|mode_blocks|txt_mode_blocks|single_blocks|single_transformer_blocks|emb_in|txt_in"
        r"|time_in|ref_time_in|early_stream_modulations|single_stream_modulations|final_layer)\."
    ),
}
_NATIVE_LORA_WIDTH = {"flux.1": 3072, "qwen-image": 3072, "qwen-image-2.1": 4096, "krea-2": 6144}
_FLUX1_BLOCK_RE = re.compile(
    r"(?:lora_unet_|lycoris_)?(?:(single)_(?:transformer_)?|double_|transformer_)blocks[._](\d+)[._](.+)"
)
_FLUX1_ATTENTION_RE = re.compile(
    r"(?:img|txt)_attn[._]qkv|linear1|attn[._](?:to_[qkv]|add_[qkv]_proj)"
)
_ATTENTION_INPUT_RE = re.compile(
    r"(?:lora_unet_|lycoris_)?(?:transformer_)?blocks[._]\d+[._]attn[._](?:to_|w)[qkv]"
)
_FLUX2_HIDDEN_INPUT_RE = re.compile(
    r"(?:double_blocks\.\d+\.(?:img|txt)_attn\.qkv|single_blocks\.\d+\.linear[12]"
    r"|transformer_blocks\.\d+\.attn\.(?:to_[qkv]|add_[qkv]_proj))"
)
_BLOCK_KEY_RE = re.compile(
    r"(?:base_model\.model\.(?:transformer\.|diffusion_model\.)?)?(?:\w*blocks|layers)[._]\d+[._]"
)
_ADAPTER_KEY_RE = re.compile(r"\.(?:lora[._]|(?:lokr|hada|loha|oft)_)")
_TEXT_ENCODER_KEY_RE = re.compile(r"(?:lora_te|text_encoder|te\d?\.)")
_FULL_WEIGHT_KEY_RE = re.compile(
    r"^(?!.*\.(?:lora[._]|(?:lokr|hada|loha|oft)_|processor\.)).*\.(?:weight|bias)$"
)
# Older diffusers files write lora.down / lora.up.
_LORA_DOWN_KEY_RE = re.compile(r"^(.+)\.(?:lora_(?:[Aa]|down)(?:\.default)?|lora\.down)\.weight$")


def _native_lora_family(family: Optional[str]) -> str:
    fam = family or ""
    if fam == "qwen-image-edit":
        return "qwen-image"
    return next((base for base in ("flux.1", "flux.2", "flux.3") if fam.startswith(base)), fam)


_FLUX3_QKV_RE = re.compile(r"^(.+\.)qkv(\..+)$")


def _flux3_split_names(key: str) -> list[str]:
    fused = _FLUX3_QKV_RE.match(key)
    return [f"{fused[1]}{c}_proj{fused[2]}" for c in "qkv"] if fused else [key]


def _flux3_split_qkv_header(header: dict) -> dict:
    """The engine has no qkv layer. The three names share A's bytes, which sd.cpp reads and strict safetensors refuses."""
    out: dict = {}
    for key, info in header.items():
        names = _flux3_split_names(key)
        parts = [info] * len(names)
        if len(names) == 3 and re.search(r"\.(?:lora_B|lora_up)\.", key):
            rows, *rest = info["shape"]
            start, end = info["data_offsets"]
            size = (end - start) // 3
            if rows % 3 or size * 3 != end - start:
                raise ValueError("a qkv layer that is not three equal parts")
            parts = [
                {
                    **info,
                    "shape": [rows // 3, *rest],
                    "data_offsets": [start + i * size, start + (i + 1) * size],
                }
                for i in range(3)
            ]
        for name, part in zip(names, parts):
            if name in out or (len(names) == 3 and name in header):
                raise ValueError("two tensors name the same layer")
            out[name] = part
    return out


def _dotted_kohya_name(
    name: str,
    fam: str,
    layer_names: dict = _KOHYA_LAYER_NAMES,
) -> str:
    for prefix in _KOHYA_LORA_PREFIXES:
        if name.startswith(prefix):
            stem, dot, part = name[len(prefix) :].lstrip("_").partition(".")
            pieces = layer_names[fam].split(stem)
            pieces[::2] = [piece.replace("_", ".") for piece in pieces[::2]]
            return "".join(pieces) + dot + part
    return name


def _flux2_native_name(name: str) -> str:
    for old, new in _FLUX2_NATIVE_LAYERS.items():
        if name.startswith(old):
            return new + name[len(old) :]
    block = _FLUX2_BLOCK_KEY_RE.match(name)
    layer = block and _FLUX2_BLOCK_LAYERS[block[1]].get(block[3])
    if not layer:
        return name
    kind = "single_blocks" if block[1].startswith("single") else "double_blocks"
    return f"{kind}.{block[2]}.{layer}.{block[4]}"


def native_lora_key(key: str, family: Optional[str]) -> str:
    from .diffusion_lora_files import _strip

    fam = _native_lora_family(family)
    key = re.sub(r"\.lora_([ab])(?=\.)", lambda m: f".lora_{m[1].upper()}", key)
    if fam in ("moss-image", "flux.3"):
        key = key.replace(".lora.down.", ".lora_A.").replace(".lora.up.", ".lora_B.")
    if fam == "moss-image":
        kohya = _MOSS_KOHYA_KEY_RE.match(key)
        if kohya:
            layer, module, rest = kohya.groups()
            rest = rest.replace("lora_down.", "lora_A.").replace("lora_up.", "lora_B.")
            return f"transformer.layers.{layer}.proj.{module}.{rest}"
    elif fam == "flux.3":
        name = _strip(key)
        for old, new in _FLUX3_NATIVE_LAYERS.items():
            if name.startswith(old):
                return f"diffusion_model.{new}{name[len(old) :]}"
        if "_stream_modulations." in name:
            return f"diffusion_model.{name.replace('.linear.', '.lin.')}"
    elif fam in _KOHYA_LAYER_NAMES:
        plain = _strip(key.removeprefix("base_model.model."))
        name = _dotted_kohya_name(plain, fam)
        name = _flux2_native_name(name) if fam == "flux.2" else name
        if name == plain and not key.startswith("base_model."):
            if plain != key or name.startswith("transformer_blocks."):
                return key  # sd.cpp reads it as is; a new name would copy the whole file
        return f"transformer.{name}" if _NATIVE_LORA_LAYER_RE[fam].match(name) else key
    elif fam in _NATIVE_LORA_LAYER_RE:
        key = key.removeprefix("base_model.model.")
        if fam == "flux.1":
            key = key.removeprefix("unet.")
        xlabs = fam == "flux.1" and _XLABS_KEY_RE.fullmatch(_strip(key))
        if xlabs:
            block, layer, stream, part = xlabs.groups()
            stream = "img" if stream == "1" else "txt"
            return f"transformer.double_blocks.{block}.{stream}_attn.{layer}.lora_{part}.weight"
        if key.startswith(_KOHYA_LORA_PREFIXES):
            stem, dot, part = key.removeprefix("lora_unet_").partition(".")
            if fam == "flux.1" and stem in _FLUX1_KOHYA_LAYERS:
                return f"transformer.{_FLUX1_KOHYA_LAYERS[stem]}{dot}{part}"
            if _KOHYA_SPLIT_BY_ENGINE[fam].search(stem):
                return f"transformer.{_dotted_kohya_name(key, fam, _KOHYA_SPLIT_LAYER_NAMES)}"
            return key  # sd.cpp reads the other underscores itself
        if fam == "krea-2":
            key = re.sub(r"(txtfusion\.(?:layerwise|refiner))\.blocks\.", r"\1_blocks.", key)
            key = _KREA2_UNNAMED_PARAM_RE.sub(
                lambda m: m[1] + (".lin" if ".mod" in m[1] else ".scale"), key
            )
    else:
        return key
    return f"transformer.{key}" if _NATIVE_LORA_LAYER_RE[fam].match(key) else key


def _is_not_a_flux1_layer(key: str, info: dict) -> bool:
    """Qwen-Image, SD3 and FLUX.2 share FLUX.1's block names, with more blocks or other sizes."""
    from .diffusion_lora_files import _strip

    name = _strip(native_lora_key(key, "flux.1"))
    block = _FLUX1_BLOCK_RE.match(name)
    if not block:
        return False
    if int(block[2]) >= (38 if block[1] else 19) or "to_qkv_mlp_proj" in name:
        return True
    down, width = _LORA_DOWN_KEY_RE.match(block[3]), _NATIVE_LORA_WIDTH.get("flux.1")
    if not down or not width:
        return False
    if block[1] and down[1] == "linear2":
        return info["shape"][1] != 5 * width
    return bool(_FLUX1_ATTENTION_RE.fullmatch(down[1])) and info["shape"][1] != width


# The three FLUX generations share block names and widths. Only layers that one of them does not have count.
_OTHER_FLUX_LAYER_RE = {
    "flux.1": re.compile(
        r"(?:content_|txt_)?mode_blocks\."
        r"|single_blocks[._]\d+[._](?:attn_out|[qkv]_proj|mlp_in|mlp_out)\."
        r"|single_transformer_blocks\.\d+\.(?:attn\.to_out|ff)\."
    ),
    "flux.2": re.compile(
        r"double_blocks\.(?:(?:[89]|\d\d)\.|\d\.(?:processor|(?:img|txt)_mod)\.)"
        r"|single_blocks\.\d+\.(?:modulation|attn_out|[qkv]_proj|mlp_in|mlp_out)\."
    ),
    "flux.3": re.compile(
        r"(?:double_blocks|transformer_blocks)\."
        r"|single_(?:transformer_)?blocks\.(?:(?:2[89]|[3-9]\d)\."
        r"|\d+\.(?:linear[12]|modulation|proj_mlp|proj_out|norm\.linear|attn\.to_qkv_mlp_proj)\.)"
    ),
}


def _is_for_another_model(header: dict, family: Optional[str]) -> bool:
    from .diffusion_lora_files import _strip

    fam = _native_lora_family(family)
    foreign = _OTHER_FLUX_LAYER_RE.get(fam)
    if foreign and any(foreign.match(_strip(native_lora_key(key, family))) for key in header):
        return True
    if fam == "flux.1":
        return any(_is_not_a_flux1_layer(key, info) for key, info in header.items())
    width = _NATIVE_LORA_WIDTH.get(fam)
    if width is None and fam not in _KOHYA_LAYER_NAMES:
        return False
    for key, info in header.items():
        name = _strip(native_lora_key(key, family))
        if not _ADAPTER_KEY_RE.search(name) or _TEXT_ENCODER_KEY_RE.match(name):
            continue
        if not _NATIVE_LORA_LAYER_RE[fam].match(name):
            if width or _BLOCK_KEY_RE.match(name):
                return True
            continue
        down = width and _LORA_DOWN_KEY_RE.match(name)
        if down and _ATTENTION_INPUT_RE.fullmatch(down[1]) and info["shape"][1] != width:
            return True
    return False


def _check_flux1_lora(header: dict, stems: list[str], family: Optional[str], name: str) -> None:
    if any(re.search(r"single_blocks\.\d+\.processor\.", key) for key in header):
        raise LoraSelectionError(
            f"{name} names FLUX.1's single blocks as XLabs does, which the native sd.cpp engine cannot apply."
        )
    picture = (_LORA_DOWN_KEY_RE.match(key) for key in stems)
    # FLUX.1 reads 64 values per patch: a depth or edge LoRA adds a second picture, FLUX.2 reads 128.
    if any(
        down and down[1].endswith(("img_in", "x_embedder")) and header[down[0]]["shape"][1] == 128
        for down in picture
    ):
        if any(
            re.search(r"img_mod[._]|norm1[._]linear|single_\w+[._]\d+[._]attn[._]to_[qkv]\.", key)
            for key in stems
        ):
            raise LoraSelectionError(
                f"{name} needs a depth or edge picture as a second input, which the native sd.cpp engine"
                f" cannot give to {family}."
            )
        raise LoraSelectionError(
            f"{name} was made for another model than {family}. Remove it or pick a LoRA for this model."
        )


def _check_flux2_size(header: dict, family: Optional[str], name: str, inner_dim: int) -> None:
    """klein 4B, klein 9B and dev share their layer names; sd.cpp skips layers of another size."""
    from .diffusion_families import _FLUX2_INNER_DIMS
    from .diffusion_lora_files import _strip

    for key, info in header.items():
        layer = _strip(native_lora_key(key, family))
        down = _LORA_DOWN_KEY_RE.match(layer)
        other = header.get(f"{key[:-1]}2") if layer.endswith(".lokr_w1") else None
        if other:
            layer, made_for = layer[: -len(".lokr_w1")], info["shape"][1] * other["shape"][1]
        elif down:
            layer, made_for = down[1], info["shape"][1]
        if not (other or down) or not _FLUX2_HIDDEN_INPUT_RE.fullmatch(layer):
            continue
        if layer.endswith(".linear2"):
            made_for /= 4  # FLUX.1's is five times as wide as the model
        if made_for != inner_dim:
            made_for = _FLUX2_INNER_DIMS.get(made_for, "another model")
            loaded = _FLUX2_INNER_DIMS.get(inner_dim, family)
            raise LoraSelectionError(
                f"{name} was made for {made_for}, not for {loaded}. Remove it or pick a LoRA for this model."
            )


def _check_native_lora(
    header: dict,
    family: Optional[str],
    name: str,
    flux2_inner_dim: Optional[int] = None,
    engine: str = "native sd.cpp",
) -> None:
    from .diffusion_lora_files import _strip

    layers = _NATIVE_LORA_LAYER_RE[_native_lora_family(family)]
    dora = (".dora_scale", ".lora_magnitude_vector", ".magnitude")
    if any(mark in key for key in header for mark in dora):
        raise LoraSelectionError(
            f"{name} is a DoRA adapter, which the {engine} engine cannot apply to {family}."
        )
    stems = [key for key in header if layers.match(_strip(native_lora_key(key, family)))]
    flux1 = _native_lora_family(family) == "flux.1"
    if flux1 and all(_TEXT_ENCODER_KEY_RE.match(key) for key in header if key != "__metadata__"):
        return
    if not stems:
        raise LoraSelectionError(f"{name} holds no LoRA weights for {family}.")
    if _is_for_another_model(header, family):
        raise LoraSelectionError(
            f"{name} was made for another model than {family}. Remove it or pick a LoRA for this model."
        )
    if flux1:
        _check_flux1_lora(header, stems, family, name)
    if family == "flux.2-dev":
        flux2_inner_dim = 6144
    if flux2_inner_dim and _native_lora_family(family) == "flux.2":
        _check_flux2_size(header, family, name, flux2_inner_dim)
    if family != "qwen-image-2.1" and any(
        re.search(r"norm_out[._]linear\.(?:lokr|hada)_", key) for key in stems
    ):
        raise LoraSelectionError(
            f"{name} adapts norm_out with a LoKr / LoHa, which the native sd.cpp engine cannot apply to {family}."
        )
    if family == "krea-2" and any(re.search(r"[._]attn[._](?:to_)?qkv\.", key) for key in stems):
        raise LoraSelectionError(
            f"{name} adapts Krea 2's q, k and v as one layer, which the native sd.cpp engine cannot apply."
        )
    if _native_lora_family(family) == "flux.3" and any(
        re.search(r"\.qkv\.(?:lokr|hada)_", key) for key in stems
    ):
        raise LoraSelectionError(
            f"{name} adapts q, k and v as one layer with a LoKr / LoHa, which the {engine} engine cannot apply to {family}."
        )
    full = next((key for key in stems if _FULL_WEIGHT_KEY_RE.search(key)), None)
    if full:
        raise LoraSelectionError(
            f"{name} also replaces a whole layer ({full}), which the {engine} engine cannot apply to {family}."
        )


def native_lora_refusal(
    loras: Any,
    family: Optional[str],
    hf_token: Optional[str] = None,
    flux2_inner_dim: Optional[int] = None,
    engine: str = "native sd.cpp",
) -> Optional[str]:
    if _native_lora_family(family) not in _NATIVE_LORA_LAYER_RE:
        return None
    try:
        files = [
            (
                source[0] if isinstance(source, tuple) else Path(source).name,
                lora_file_shapes(source, hf_token),
            )
            for source in lora_sources(loras or (), family = family, hf_token = hf_token)
        ]
    except Exception:  # noqa: BLE001 - offline, gated, missing or a GGUF LoRA: the picture's own check names it
        return None
    try:
        for name, shapes in files:
            header = {key: {"shape": shape} for key, shape in shapes.items()}
            _check_native_lora(header, family, name, flux2_inner_dim, engine)
    except LoraSelectionError as exc:
        return str(exc)
    except _BAD_HEADER_ERRORS:
        return None
    return None


def _metadata_scales(header: dict) -> dict[str, float]:
    """Read .scale values from the metadata, not .alpha: sd.cpp divides alpha by the layer width at rank 1."""
    from .diffusion_lora_files import _metadata_scale, _strip, component_lora_config

    saved = header.get("__metadata__")
    if not isinstance(saved, dict) or "alpha" in saved or "baked_scale" in saved:
        return {}
    configs = {p: component_lora_config(saved, p) for p in ("transformer.", "unet.")}
    for config in configs.values():
        # The keys are regexes from the file: a repeated group can backtrack for hours holding the GIL.
        if config and any(re.search(r"\)[*+{]", key) for key in config.get("alpha_pattern") or ()):
            raise ValueError("alpha_pattern repeats a group")
    out: dict[str, float] = {}
    for key, info in header.items():
        down = _LORA_DOWN_KEY_RE.match(key)
        if down is None or key.startswith("text_encoder"):
            continue
        stem = down.group(1)
        config = configs["unet." if key.startswith("unet.") else "transformer."]
        if config is None or stem + ".alpha" in header or stem + ".scale" in header:
            continue
        scale = _metadata_scale(config, _strip(stem), int(info["shape"][0]) or 1)
        if not math.isfinite(scale):
            raise ValueError("the stored scale is not a number")
        if scale != 1.0:
            out[stem + ".scale"] = scale
    return out


def _rank_one_scales(src: str, data_start: int, header: dict) -> dict[str, float]:
    formats = {"F64": "<d", "F32": "<f", "F16": "<e", "BF16": "<f"}
    out: dict[str, float] = {}
    with open(src, "rb") as f:
        for key, info in header.items():
            down = _LORA_DOWN_KEY_RE.match(key)
            if down is None or info["shape"][0] != 1 or down.group(1) + ".scale" in header:
                continue
            alpha = header.get(down.group(1) + ".alpha")
            if alpha is None or alpha["dtype"] not in formats:
                continue
            f.seek(data_start + alpha["data_offsets"][0])
            raw = f.read(_SAFETENSORS_DTYPE_BYTES[alpha["dtype"]])
            value = struct.unpack(
                formats[alpha["dtype"]], b"\0\0" + raw if alpha["dtype"] == "BF16" else raw
            )[0]
            out[down.group(1) + ".scale"] = value
    return out


def _tensor_data_end(header: dict, available: int) -> int:
    end = 0
    for name, info in header.items():
        if name == "__metadata__":
            continue
        first, last = info["data_offsets"]
        if type(first) is not int or type(last) is not int or not 0 <= first <= last <= available:
            raise ValueError(f"{name} lies outside the file")
        end = max(end, last)
    return end


_BAD_HEADER_ERRORS = (
    ValueError, TypeError, LookupError, ArithmeticError, AttributeError, RecursionError, re.error, struct.error,
)  # fmt: skip


def file_stamp(path: Any) -> Optional[tuple[int, int]]:
    """Size and mtime, not inode or ctime: network drives renumber inodes, and a new hard link moves ctime."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return st.st_size, st.st_mtime_ns


def replaced_files(read: Optional[dict], paths: Iterable[str]) -> set[str]:
    changed = set()
    for path in dict.fromkeys(paths):
        then, now = (read or {}).get(path), file_stamp(path)
        if then is None or now is None or tuple(then) == now:
            continue
        try:
            header_len, header = _read_safetensors_header(path)
            _tensor_data_end(header, os.path.getsize(path) - 8 - header_len)
        except (OSError, *_BAD_HEADER_ERRORS) as exc:
            raise LoraSelectionError(
                f"The file of the LoRA {Path(path).stem} changed and is incomplete. If it is still being written, "
                "generate again when that is done."
            ) from exc
        changed.add(path)
    return changed


def refuse_rewritten(read: Optional[dict]) -> None:
    for path, then in (read or {}).items():
        if file_stamp(path) not in (None, tuple(then)):
            raise LoraSelectionError(
                f"The file of the LoRA {Path(path).stem} was written while Studio read it. Generate again."
            )


def write_native_lora_copy(
    src: str,
    dst: Path,
    family: Optional[str],
    name: str = "",
    kept: Optional[KeptLoraCopies] = None,
    flux2_inner_dim: Optional[int] = None,
) -> bool:
    """Write src to dst as sd.cpp needs it; False, nothing written, if it works as is; raises if the copy fails."""
    name = name or Path(src).name
    source = _kept_source(src, family)
    before = file_identity(src)
    known = _native_lora_family(family) in _NATIVE_LORA_LAYER_RE
    strict = (
        known and _native_lora_family(family) != "flux.1"
    )  # sd.cpp reports a damaged FLUX.1 file itself
    try:
        header_len, original = _read_safetensors_header(src)
        data_end = _tensor_data_end(original, os.path.getsize(src) - 8 - header_len)
        header = {native_lora_key(key, family): info for key, info in original.items()}
        if len(header) != len(original):
            raise ValueError("two tensors name the same layer")
        if known:
            _check_native_lora(original, family, name, flux2_inner_dim)
        flux3 = _native_lora_family(family) == "flux.3"
        if flux3:
            header = _flux3_split_qkv_header(header)
        extra = flux1_missing_split_pieces(header) if family in _FLUX1_SPLIT_FAMILIES else {}
        scales = {
            **{
                key: v
                for k, v in _metadata_scales(original).items()
                for key in (_flux3_split_names if flux3 else lambda k: [k])(
                    native_lora_key(k, family)
                )
            },
            **_rank_one_scales(src, 8 + header_len, header),
        }
        scale_bytes = struct.pack(f"<{len(scales)}f", *scales.values())
        pad_bytes = sum(
            _SAFETENSORS_DTYPE_BYTES[dtype] * shape[0] * shape[1] for dtype, shape in extra.values()
        )
        if pad_bytes > _FLUX1_MAX_SPLIT_PAD_BYTES:
            raise ValueError("implausible layer sizes")
    except LoraSelectionError:
        raise
    except (OSError, *_BAD_HEADER_ERRORS) as exc:
        if strict:
            raise LoraSelectionError(
                f"{name} is not a readable LoRA file: it is damaged or incomplete."
            ) from exc
        return False  # sd.cpp reports it itself
    # sd.cpp's final adaLN rows are [shift; scale], diffusers' norm_out.linear [scale; shift]
    swapped = [
        info["data_offsets"]
        for key, info in original.items()
        if _native_lora_family(family) in ("flux.1", "flux.2", "flux.3")
        and re.search(r"norm_out[._]linear\.lora(?:_[Bb]|[._]up)", key)
    ]
    if not extra and not scales and not swapped and header.keys() == original.keys():
        return False
    new_header = dict(header)
    cursor = data_end
    for key, (dtype, shape) in extra.items():
        nbytes = _SAFETENSORS_DTYPE_BYTES[dtype] * shape[0] * shape[1]
        new_header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes
    for key in scales:
        new_header[key] = {"dtype": "F32", "shape": [1], "data_offsets": [cursor, cursor + 4]}
        cursor += 4
    blob = json.dumps(new_header, separators = (",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    made_for = (before, blob, scale_bytes)
    if kept is not None and before is not None and kept.link(source, made_for, dst):
        return True
    tmp = dst.with_name(dst.name + ".partial")
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            fout.write(len(blob).to_bytes(8, "little"))
            fout.write(blob)
            fin.seek(8 + header_len)
            remaining = data_end
            while remaining > 0:
                chunk = fin.read(min(remaining, 16 * 1024 * 1024))
                if not chunk:
                    raise OSError("the file ended early")
                fout.write(chunk)
                remaining -= len(chunk)
            pad = pad_bytes
            zeros = b"\0" * min(pad, 1024 * 1024)
            while pad > 0:
                fout.write(zeros[: min(pad, len(zeros))])
                pad -= len(zeros)
            fout.write(scale_bytes)
            for start, end in swapped:
                fin.seek(8 + header_len + start)
                rows = fin.read(end - start)
                fout.seek(8 + len(blob) + start)
                fout.write(rows[len(rows) // 2 :] + rows[: len(rows) // 2])
        os.replace(tmp, dst)
    except OSError as exc:
        _unlink_quietly(tmp)
        raise LoraSelectionError(
            f"Could not write the temporary copy of {name} that the native sd.cpp engine needs: "
            f"{exc.strerror or exc}."
        ) from exc
    except BaseException:
        _unlink_quietly(tmp)
        raise
    # A source that changed during the copy may have given a mix of both files.
    if kept is not None and before is not None and file_identity(src) == before:
        kept.keep(source, made_for, dst)
    return True


def _kept_source(path: str, family: Optional[str]) -> tuple[Optional[str], str]:
    return family, os.path.realpath(path)


def _unlink_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def materialize_native_dir(
    resolved: list[ResolvedLora],
    dest: Path,
    *,
    real_files: bool = False,
    family: Optional[str] = None,
    kept: Optional[KeptLoraCopies] = None,
    flux2_inner_dim: Optional[int] = None,
) -> list[ResolvedLora]:
    """Returns LoRAs with the aliases written; real_files: hard links, as sd-server skips symlinks leading out."""
    dest.mkdir(parents = True, exist_ok = True)
    if kept is not None:
        kept.begin(_kept_source(r.path, family) for r in resolved)
    used: set[str] = set()
    out: list[ResolvedLora] = []
    for r in resolved:
        alias = r.alias
        n = 1
        # Windows and macOS fold case: the second file would replace the first.
        while alias.lower() in used:
            n += 1
            alias = f"{r.alias}_{n}"
        used.add(alias.lower())
        ext = os.path.splitext(r.path)[1].lower() or (
            ".gguf" if r.fmt == "gguf" else ".safetensors"
        )
        link = dest / f"{alias}{ext}"
        if link.exists() or link.is_symlink():
            link.unlink()
        if ext == ".safetensors" and write_native_lora_copy(
            r.path, link, family, r.id, kept, flux2_inner_dim
        ):
            out.append(ResolvedLora(r.id, alias, str(link), r.fmt, r.weight))
            continue
        try:
            if real_files:
                os.link(os.path.realpath(r.path), link)
            else:
                os.symlink(os.path.realpath(r.path), link)
        except OSError:
            import shutil
            try:
                shutil.copy2(r.path, link)
            except BaseException:
                # A partial multi-GB copy (disk full, cancelled) must not outlive the failed request.
                try:
                    link.unlink()
                except OSError:
                    pass
                raise
        out.append(ResolvedLora(r.id, alias, str(link), r.fmt, r.weight))
    return out


def inject_prompt_tags(prompt: str, resolved: list[ResolvedLora]) -> str:
    """User <lora:...> tags are stripped so the validated weight wins."""
    cleaned = re.sub(r"[ \t]{2,}", " ", strip_lora_tags(prompt)).strip()
    tags = [f"<lora:{r.alias}:{_fmt_weight(r.weight)}>" for r in resolved]
    if not tags:
        return cleaned
    sep = "" if not cleaned or cleaned.endswith(" ") else " "
    return f"{cleaned}{sep}{' '.join(tags)}"


def _fmt_weight(w: float) -> str:
    s = f"{w:.4f}".rstrip("0").rstrip(".")
    return s or "0"


# Substring match on families whose LoRA names sd-cli converts.
_NATIVE_LORA_FAMILY_TOKENS = (
    "flux.1",
    "flux.2",
    "flux.3",
    "moss-image",
    "qwen-image-2.1",
    "z-image",
    "sd1",
    "sd2",
    "sdxl",
    "sd3",
    "stable-diffusion",
)
# Matched whole: Qwen-Image-Layered shares the name but no LoRA was checked on it.
NATIVE_LORA_FAMILIES = ("krea-2", "qwen-image", "qwen-image-edit")
# Adapters bake before torchao quantize_: PEFT's TorchaoLoraLinear needs metadata a manual quantize_ lacks.
_DIFFUSERS_LORA_BAKED_QUANT = ("int8", "fp8", "nvfp4")
_DIFFUSERS_LORA_BLOCKED_QUANT = ("mxfp8",)
# Pipelines with no LoRA loader mixin would fail mid-generate.
_DIFFUSERS_LORA_UNSUPPORTED_FAMILIES: tuple[str, ...] = ("hunyuanimage-2.1",)


# The vendored pipeline lacks load_lora_weights without diffusers' mixin.
_DIFFUSERS_LORA_IN_TREE_LOADER_FAMILIES: tuple[str, ...] = ("ideogram-4.6",)


def _in_tree_pipeline_has_lora_loader(family: str) -> bool:
    try:
        from .diffusion_ideogram4_6 import pipeline_class
        return callable(getattr(pipeline_class(), "load_lora_weights", None))
    except Exception:  # noqa: BLE001 - diffusers missing or the vendored import failing: no loader either way
        return False


def diffusers_lora_family_supported(family: Optional[str]) -> bool:
    fam = (family or "").strip().lower()
    if fam in _DIFFUSERS_LORA_UNSUPPORTED_FAMILIES:
        return False
    if fam in _DIFFUSERS_LORA_IN_TREE_LOADER_FAMILIES:
        return _in_tree_pipeline_has_lora_loader(fam)
    return True


def diffusers_lora_family_message(family: Optional[str]) -> str:
    return (
        f"LoRA is not supported for {family} yet: its pipeline has no LoRA loader. "
        "Clear the LoRA selection to load or generate."
    )


def _whole_pipeline_label(family: str) -> Optional[str]:
    from .diffusion_families import detect_family

    fam = detect_family("", override = family) if family else None
    if fam is None or not fam.single_file_is_pipeline:
        return None
    return fam.label or fam.name


def lora_unavailable_reason(
    *,
    engine: Optional[str],
    family: Optional[str],
    model_kind: Optional[str],
    transformer_quant: Optional[str],
    base_repo: Optional[str] = None,
) -> Optional[str]:
    fam = (family or "").lower()
    name = family or "this model"
    if engine == "mlx":
        from .mlx_diffusion_routing import mlx_capabilities
        if mlx_capabilities(fam).loras:
            return None
        return f"The MLX engine does not apply LoRAs to {name} yet."
    if engine == "sd_cpp":
        if fam in NATIVE_LORA_FAMILIES or any(tok in fam for tok in _NATIVE_LORA_FAMILY_TOKENS):
            return None
        from .torch_free import torch_absent, torch_required_for

        if torch_absent() and diffusers_lora_family_supported(fam):
            # The page finds this refusal by the engine sentence, so it stays in front.
            return f"The native sd.cpp engine cannot apply LoRAs to {name}. {torch_required_for('That')}"
        if fam == "minimax-h3-image":
            return (
                f"The native sd.cpp engine cannot apply LoRAs to {name}. LoRAs need the diffusers engine: load "
                "MiniMaxAI/MiniMax-H3-Image (not a GGUF) with the LoRA selected."
            )
        return f"The native sd.cpp engine cannot apply LoRAs to {name}."
    if not diffusers_lora_family_supported(fam):
        return f"LoRAs are not supported for {name} yet: its pipeline has no LoRA loader."
    quant = (transformer_quant or "").lower()
    if quant in _DIFFUSERS_LORA_BAKED_QUANT:
        return None
    if quant in _DIFFUSERS_LORA_BLOCKED_QUANT:
        return f"LoRAs cannot be applied to a {quant.upper()} transformer."
    # PEFT wraps each GGUFLinear, so only a whole-pipeline GGUF is refused.
    whole = _whole_pipeline_label(fam) if model_kind == "gguf" else None
    if whole:
        return (
            f"LoRAs are not applied to a whole-pipeline {whole} GGUF. "
            "Load the .safetensors checkpoint to use LoRAs."
        )
    return None


def supports_lora(
    *,
    engine: Optional[str],
    family: Optional[str],
    model_kind: Optional[str],
    transformer_quant: Optional[str],
    base_repo: Optional[str] = None,
) -> bool:
    return (
        lora_unavailable_reason(
            engine = engine,
            family = family,
            model_kind = model_kind,
            transformer_quant = transformer_quant,
            base_repo = base_repo,
        )
        is None
    )
