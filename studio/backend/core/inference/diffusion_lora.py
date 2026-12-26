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
from typing import Any, Optional

from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback
from utils.paths.storage_roots import account_path

from .diffusion_content import ROLE_LORA, inspect_checkpoint
from .diffusion_families import DIFFUSION_CANCELLED_MSG
from .sd_cpp_args import strip_lora_tags
from .sd_cpp_lora_copies import KeptLoraCopies, file_identity
from utils.paths.path_utils import is_appledouble_metadata

_ALL_EXTS = (".safetensors", ".gguf")
# ``kind`` in a ``<stem>.json`` sidecar marking the weight beside it as an image LoRA, not model weights.
LORA_SIDECAR_KIND = "diffusion-lora"
_MAX_SCAN_FOLDER_SUBDIRS = 200
_HUB_REPO_PREFIXES = ("models--", "datasets--", "spaces--")
_EXPORT_LOCK = threading.Lock()
# ``<stem>.json`` with these stems marks a model or pipeline folder to the model scanners.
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
    weight_name: Optional[str] = None  # file within the repo (hub)
    local_path: Optional[str] = None
    size_bytes: int = 0
    weight_default: float = 1.0
    fine_tuned: bool = False
    # Id of the loras/diffusion adapter this custom-folder file is an export of: listed once, still resolvable.
    copy_of: Optional[str] = None
    # Low-noise transformer_2 file of a two-expert video pair (Wan2.2-A14B); set only on pairs.
    weight_name_2: Optional[str] = None
    # Step-distilled adapters: the publisher's (steps, guidance), applied as the generation defaults when picked.
    recommended_steps: Optional[int] = None
    recommended_guidance: Optional[float] = None
    # The publisher's sampler as scheduler config overrides on the loaded scheduler (empty = keep it).
    recommended_scheduler: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen = True)
class ResolvedLora:
    """A LoRA resolved to a concrete local file, ready to apply."""

    id: str
    alias: str  # sanitized stem for the <lora:ALIAS:w> tag / diffusers adapter name
    path: str
    fmt: str
    weight: float
    # The second expert's file of a two-expert pair (LoraCatalogEntry.weight_name_2), else None.
    path_2: Optional[str] = None


# Known-good diffusion LoRA catalog (single-file HF repos); any public HF LoRA repo id also works.
def _krea2_lora(style: str, display_name: str) -> LoraCatalogEntry:
    """One official krea/Krea-2-LoRA-* style adapter (single ``{style}.safetensors``, trained on
    Krea-2-Raw for Krea-2-Turbo per Krea's guidance)."""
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
    """A step-distilled adapter (CFG-free): picking it sets ``steps`` at guidance 1 as the defaults, and
    ``scheduler`` (config overrides) as the sampler when the loaded scheduler differs from the publisher's."""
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


# First-order Euler on the Wan scheduler's own grid: UniPC at order 1 with the corrector off is the flow Euler step
# x - (sigma - sigma_next) * v (data-prediction DDIM == Euler for a linear flow path), on the same shift-5 grid
# [1, .9375, .833, .625] the lightx2v recipes sample (LightX2V WanStepDistillScheduler, sample_shift 5; the
# Lightning V1.1 workflow's euler / simple at shift 5). The base Wan2.2 scheduler is 2nd-order UniPC with corrector.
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
    """Models, cache, custom folders and direct sub-folders (no hub repos) plus ComfyUI loras."""
    from hub.utils.comfy_models import comfy_lora_scan_roots
    from utils.hf_cache_settings import get_hf_cache_paths

    cache = get_hf_cache_paths()
    try:
        from storage.studio_db import list_scan_folders
        folders = list_scan_folders()
    except Exception:  # noqa: BLE001 -- discovery never fails on the scan-folder table
        folders = []
    roots: list[Path] = []
    for path in (
        cache.hub_cache,
        cache.cache_home,
        *(folder.get("path") or "" for folder in folders),
    ):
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
        roots.extend(comfy_lora_scan_roots(root))
    return roots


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


def _open_pinned(path: Path):
    """Open path and check the handle is the resolved file, so a swapped link cannot redirect."""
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
    # Custom models folders contribute only image LoRAs, so model weights never show up here.
    for root in _scan_folder_roots():
        for p in _weight_files(root):
            key = os.path.normcase(os.path.realpath(p))
            if key in seen or not is_image_lora_file(p) or not allows(p):
                continue
            seen.add(key)
            # Keyed on the path, not scan order, so saved recipes never drift to another folder's same-named file.
            entry_id = f"{p.stem}-{hashlib.sha1(os.fsencode(key)).hexdigest()[:8]}"
            if entry_id in used:
                continue
            used.add(entry_id)
            found.append((p, entry_id))

    entries: list[LoraCatalogEntry] = []
    # An export carries its source's sidecar plus ``kind``. Only trainer sidecars (``created_at``) qualify, and the
    # bytes at both ends must match too: equal size and metadata alone fit two different same-rank LoRAs.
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
        # The <stem>.json sidecar gives family and default weight, best-effort (else unknown).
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
    try:
        data = json.loads(weight_path.with_suffix(".json").read_text(encoding = "utf-8"))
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
    """Read the ``<stem>.json`` sidecar next to a local adapter -> ``(families, weight_default)``.
    Returns ``((), 1.0)`` when absent or unreadable, so discovery never fails on a bad file."""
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
    *, family: Optional[str] = None, include_copies: bool = False
) -> list[LoraCatalogEntry]:
    """Curated and local catalog, optionally family-filtered; cheap, network only in resolve()."""
    merged = [e for e in list(_CURATED) + _scan_local() if include_copies or not e.copy_of]
    if family:
        fam = family.strip().lower()
        merged = [e for e in merged if not e.families or fam in {f.lower() for f in e.families}]
    merged.sort(key = lambda e: (e.source != "local", e.display_name.lower()))
    return merged


def two_expert_family(family: Optional[str]) -> bool:
    """A two-expert video family (Wan2.2-A14B): it loads only high / low-noise pairs."""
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


def recommended_scheduler(lora_ids: Any) -> tuple[tuple[str, Any], ...]:
    """The publisher's scheduler overrides of the first curated adapter in ``lora_ids`` that has any, else ()."""
    curated = {e.id: e for e in _CURATED if e.recommended_scheduler}
    for lora_id in lora_ids or ():
        entry = curated.get(str(lora_id))
        if entry is not None:
            return entry.recommended_scheduler
    return ()


def recommended_params(lora_ids: Any) -> Optional[tuple[int, float]]:
    """The publisher's ``(steps, guidance)`` of the first step-distilled curated adapter in ``lora_ids``, else None.
    Curated entries only (in memory, no folder scan), so a status poll may call it."""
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
    """Copy a listed local adapter (by catalog id, not a path) to dest_dir with a <stem>.json
    sidecar, returning the weight file; a stem used by other bytes, format or .json is suffixed."""
    import filecmp
    import shutil

    entry = next((e for e in _scan_local() if e.id == lora_id), None)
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
        # The sidecar is per stem, so a sibling weight of another format would share it (case-insensitive FS too).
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


# X-Unsloth-Refusal / OpenAI error code, so a client can offer the reload instead of a failure.
LORA_RELOAD_REFUSAL = "lora-reload"
LORA_RELOAD_OPENAI_CODE = "lora_reload_required"

LORA_RELOAD_REMEDY = (
    "Reload the model with the LoRA selection: on the Images page click Reapply (Generate and this error offer "
    'the same reload), or send the adapters as "loras" in POST /api/inference/images/load. Without an '
    "int8 file that takes LoRAs, the reload rebuilds the transformer from its full-precision weights, which may "
    "download them first."
)


class LoraReloadRequiredError(LoraSelectionError):
    """The loaded build fixes its adapters at load time (int8 / fp8 / nvfp4 / mxfp8 bake, a merge into quantized or
    streamed weights), so this selection needs a reload that bakes it; never a silent reload behind a generate."""

    refusal = LORA_RELOAD_REFUSAL
    openai_code = LORA_RELOAD_OPENAI_CODE


def _lora_source(
    spec_id: str,
    *,
    family: Optional[str],
    hf_token: Optional[str],
    catalog: dict[str, LoraCatalogEntry],
    local_files_only: bool,
) -> LoraCatalogEntry:
    """Select the same adapter files for a preview and a load, without fetching weights."""
    entry = catalog.get(spec_id)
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

    # Not in the catalog: allow a bare public HF repo id (owner/name[:weight_file]).
    if "/" in spec_id:
        repo_id, _, weight_name = spec_id.partition(":")
        weight_name = weight_name or None
        if weight_name is not None:
            # Reject traversal / absolute paths so the file stays inside the HF cache.
            if (
                ".." in weight_name
                or weight_name.startswith(("/", "\\", "~"))
                or "\\" in weight_name
                or os.path.isabs(weight_name)
            ):
                raise ValueError(f"invalid LoRA weight file path '{weight_name}'")
        if weight_name is None:
            weight_name = _pick_repo_weight_file(
                repo_id, hf_token, local_files_only = local_files_only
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
    specs: Any, *, family: Optional[str], hf_token: Optional[str]
) -> dict[str, list[str]]:
    """Collect active Hub weights once per repository. A local adapter has no download."""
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
    loras: Any, *, family: Optional[str], hf_token: Optional[str]
) -> list[tuple[str, str] | str]:
    """The files a load of ``loras`` opens, nothing downloaded: a Hub file as (repo, name), else a path on disk.
    ``loras``: the plan route's LoraSpec objects or the load's (id, weight) pairs. Raises why one has no file."""
    hf_token = (hf_token or "").strip() or None
    out: list[tuple[str, str] | str] = []
    for lora in loras:
        spec = (lora.id, lora.weight) if hasattr(lora, "id") else tuple(lora)
        if spec[1] == 0:
            continue
        hub_error: Optional[Exception] = None
        try:
            files = lora_plan_files([spec], family = family, hf_token = hf_token)
        except Exception as exc:  # noqa: BLE001 - the Hub did not answer: a cached copy decides
            files, hub_error = {}, exc
        if files:
            out += [(repo, name) for repo, names in files.items() for name in names]
            continue
        try:
            resolved = resolve_specs([spec], family = family, local_files_only = True)
        except Exception as exc:  # noqa: BLE001
            raise hub_error or exc
        out += [r.path for r in resolved]
    return out


def lora_file_keys(source: tuple[str, str] | str, hf_token: Optional[str] = None) -> list[str]:
    """The tensor names of one ``lora_sources`` entry; of a Hub file only the header is read."""
    hf_token = (hf_token or "").strip() or None
    if isinstance(source, tuple):
        from huggingface_hub import HfApi
        try:
            meta = HfApi().parse_safetensors_file_metadata(*source, token = hf_token)
            return list(meta.tensors)
        except Exception as hub_error:  # noqa: BLE001 - offline
            from utils import hf_xet_fallback
            try:
                source = hf_xet_fallback.hf_hub_download_with_xet_fallback(
                    *source, hf_token, local_files_only = True, reuse_other_cache_root = True
                )
            except Exception:  # noqa: BLE001 - not cached either
                raise hub_error
    from safetensors import safe_open

    with safe_open(str(source), framework = "pt", device = "cpu") as f:
        return list(f.keys())


def lora_refusal(exc: BaseException) -> Optional[LoraSelectionError]:
    """``exc`` as the caller's error (URL scrubbed) when the adapter does not exist or may not be read, else None."""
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
    )
    if entry.source == "local":
        path = entry.local_path or ""
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"LoRA '{spec_id}' is no longer present on disk")
        # Re-checked here: a catalog can be built well before an earlier stacked LoRA finishes downloading.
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
        # Windows: a fresh download spells a subfolder with "\", a cache hit with "/"; loaded adapters are matched by path.
        return str(Path(path))

    path = fetch(entry.weight_name)
    path_2 = fetch(entry.weight_name_2) if entry.weight_name_2 else None
    alias = sanitize_alias(spec_id if spec_id in catalog else entry.repo_id)
    return ResolvedLora(spec_id, alias, path, entry.fmt, weight, path_2)


def _pick_repo_weight_file(
    repo_id: str,
    hf_token: Optional[str],
    local_files_only: bool = False,
) -> str:
    """Pick the single LoRA weight file in an HF repo (prefer safetensors); cache-only lists the cached snapshot."""
    from huggingface_hub import HfApi

    from hub.utils.gguf import drop_shadowed_appledouble_names, is_imatrix_filename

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
                listed.extend(os.listdir(root))
            except FileNotFoundError:
                if cache_dir is None and not listed:
                    raise
        listed = sorted(set(listed))
    else:
        listed = sorted(HfApi(token = hf_token).list_repo_files(repo_id))
    files = drop_shadowed_appledouble_names(listed)
    safes = [f for f in files if f.lower().endswith(".safetensors") and "/" not in f]
    if len(safes) == 1:
        return safes[0]
    for f in safes:
        if "lora" in f.lower():
            return f
    if safes:
        return safes[0]
    # gguf fallback only: skip imatrix files, which hold no adapter.
    ggufs = [
        f
        for f in files
        if f.lower().endswith(".gguf") and "/" not in f and not is_imatrix_filename(f)
    ]
    if ggufs:
        return ggufs[0]
    raise FileNotFoundError(f"no .safetensors/.gguf LoRA file found in '{repo_id}'")


def _scrub_hub_url(msg: str) -> str:
    """Strip embedded http(s) URLs from a Hub error message before it hits a 400 body."""
    cleaned = re.sub(r"https?://\S+", "", msg)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def resolve_specs(
    specs: list[tuple[str, float]],
    *,
    family: Optional[str] = None,
    hf_token: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    local_files_only: bool = False,
) -> list[ResolvedLora]:
    """Maps not-found and gated Hub errors to 400 (URL scrubbed), not base HfHubHTTPError so a Hub 5xx stays 500; mid-download cancel is 409."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    cache_only = _CACHE_ONLY.get()
    local_files_only = local_files_only or cache_only
    out: list[ResolvedLora] = []
    # One custom-folder scan per request, not one per stacked LoRA.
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


# Gaps in fused FLUX.1 / MOSS-Image q/k/v stop sd.cpp and GGUFs drop them; zero pairs keep partial updates.
_FLUX1_SPLIT_FAMILIES = frozenset({"flux.1", "flux.1-kontext", "moss-image"})
_FLUX1_SPLIT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("transformer_blocks", ("attn.to_q", "attn.to_k", "attn.to_v")),
    ("transformer_blocks", ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")),
    ("single_transformer_blocks", ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")),
    ("layers", ("proj.q", "proj.k", "proj.v")),
)
_FLUX1_SPLIT_KEY_RE = re.compile(
    r"^(?P<block>(?:transformer\.|diffusion_model\.)?(?P<kind>single_transformer_blocks|transformer_blocks|layers)\.\d+\.)"
    r"(?P<mod>attn\.to_[qkv]|attn\.add_[qkv]_proj|proj_mlp|proj\.[qkv])\.lora_(?P<ab>[AB])\.weight$"
)
_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I64": 8, "U64": 8, "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}  # fmt: skip
_FLUX1_MLP_RATIO = 4
# Real FLUX.1 pieces (hidden 3072, rank 1) total under 1 MiB; a bigger header is not padded.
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
    """New zero tensors (name -> (dtype, shape)) completing every partially-targeted FLUX.1 fused split."""
    present: dict[tuple[str, str], dict[str, dict]] = {}
    kinds: dict[str, str] = {}
    for name, info in header.items():
        m = _FLUX1_SPLIT_KEY_RE.match(name)
        if m is None or not isinstance(info, dict):
            continue
        present.setdefault((m.group("block"), m.group("mod")), {})[m.group("ab")] = info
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
                out[f"{block}{mod}.lora_A.weight"] = (dtype, [1, hidden])
                out[f"{block}{mod}.lora_B.weight"] = (dtype, [out_dim, 1])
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
# Krea 2 names these scale / lin, not weight; published files leave that name out.
_KREA2_UNNAMED_PARAM_RE = re.compile(
    r"(\.qnorm|\.knorm|\.prenorm|\.postnorm|txtmlp\.0|last\.norm|\.mod|last\.modulation)(?=\.(?:lora[._]|(?:alpha|scale|diff)$))"
)
# The layers each family's DiT has: a file adapting none of them would render the plain model without an error.
_NATIVE_LORA_LAYER_RE = {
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
# SD3 and Krea 2 share Qwen-Image's layer names; attention input width tells them apart.
_NATIVE_LORA_WIDTH = {"qwen-image": 3072, "krea-2": 6144}
_ATTENTION_INPUT_RE = re.compile(
    r"(?:lora_unet_|lycoris_)?(?:transformer_)?blocks[._]\d+[._]attn[._](?:to_|w)[qkv]"
)
_ADAPTER_KEY_RE = re.compile(r"\.(?:lora[._]|(?:lokr|hada|loha|oft)_)")
_TEXT_ENCODER_KEY_RE = re.compile(r"(?:lora_te|text_encoder|te\d?\.)")
_FULL_WEIGHT_KEY_RE = re.compile(
    r"^(?!.*\.(?:lora[._]|(?:lokr|hada|loha|oft)_)).*\.(?:weight|bias)$"
)
# Older diffusers files write lora.down / lora.up, not lora_A / lora_B.
_LORA_DOWN_KEY_RE = re.compile(r"^(.+)\.(?:lora_(?:A|down)(?:\.default)?|lora\.down)\.weight$")


def _native_lora_family(family: Optional[str]) -> str:
    fam = family or ""
    if fam == "qwen-image-edit":
        return "qwen-image"
    return "flux.3" if fam.startswith("flux.3") else fam


def native_lora_key(key: str, family: Optional[str]) -> str:
    from .diffusion_lora_files import _strip

    fam = _native_lora_family(family)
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
    elif fam in _NATIVE_LORA_LAYER_RE:
        key = key.removeprefix("base_model.model.")
        if key.startswith(_KOHYA_LORA_PREFIXES):
            return key  # sd.cpp reads the underscores itself
        if fam == "krea-2":
            key = re.sub(r"(txtfusion\.(?:layerwise|refiner))\.blocks\.", r"\1_blocks.", key)
            key = _KREA2_UNNAMED_PARAM_RE.sub(
                lambda m: m[1] + (".lin" if ".mod" in m[1] else ".scale"), key
            )
    else:
        return key
    return f"transformer.{key}" if _NATIVE_LORA_LAYER_RE[fam].match(key) else key


def _is_for_another_model(header: dict, family: Optional[str]) -> bool:
    """Whether the file adapts layers sd.cpp would skip: ``family`` lacks them, or they are another width."""
    from .diffusion_lora_files import _strip

    fam = _native_lora_family(family)
    width = _NATIVE_LORA_WIDTH.get(fam)
    if width is None:
        return False
    for key, info in header.items():
        name = _strip(native_lora_key(key, family))
        if not _ADAPTER_KEY_RE.search(name) or _TEXT_ENCODER_KEY_RE.match(name):
            continue
        if not _NATIVE_LORA_LAYER_RE[fam].match(name):
            return True
        down = _LORA_DOWN_KEY_RE.match(name)
        if down and _ATTENTION_INPUT_RE.fullmatch(down[1]) and info["shape"][1] != width:
            return True
    return False


def _check_native_lora(header: dict, family: Optional[str], name: str) -> None:
    """Refuse a file sd.cpp would skip with only a log line, leaving the plain (or half-applied) model."""
    from .diffusion_lora_files import _strip

    layers = _NATIVE_LORA_LAYER_RE[_native_lora_family(family)]
    dora = (".dora_scale", ".lora_magnitude_vector", ".magnitude")
    if any(mark in key for key in header for mark in dora):
        raise LoraSelectionError(
            f"{name} is a DoRA adapter, which the native sd.cpp engine cannot apply to {family}."
        )
    stems = [key for key in header if layers.match(_strip(native_lora_key(key, family)))]
    if not stems:
        raise LoraSelectionError(f"{name} holds no LoRA weights for {family}.")
    if _is_for_another_model(header, family):
        raise LoraSelectionError(
            f"{name} was made for another model than {family}. Remove it or pick a LoRA for this model."
        )
    if any("norm_out.linear.lokr_" in key or "norm_out.linear.hada_" in key for key in stems):
        raise LoraSelectionError(
            f"{name} adapts norm_out with a LoKr / LoHa, which the native sd.cpp engine cannot apply to {family}."
        )
    if family == "krea-2" and any(re.search(r"[._]attn[._](?:to_)?qkv\.", key) for key in stems):
        raise LoraSelectionError(
            f"{name} adapts Krea 2's q, k and v as one layer, which the native sd.cpp engine cannot apply."
        )
    full = next((key for key in stems if _FULL_WEIGHT_KEY_RE.search(key)), None)
    if full:
        raise LoraSelectionError(
            f"{name} also replaces a whole layer ({full}), which the native sd.cpp engine cannot apply to {family}."
        )


def _metadata_scales(header: dict) -> dict[str, float]:
    """``.scale`` values from the metadata, not ``.alpha``: sd.cpp divides alpha by the layer width at rank 1."""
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


def write_native_lora_copy(
    src: str,
    dst: Path,
    family: Optional[str],
    name: str = "",
    kept: Optional[KeptLoraCopies] = None,
) -> bool:
    """Write ``src`` to ``dst`` as sd.cpp needs it. False, nothing written, if it works as is.
    A needed copy that cannot be written raises. ``kept`` spares the writing when it holds this very copy."""
    name = name or Path(src).name
    source = _kept_source(src, family)
    before = file_identity(src)
    strict = _native_lora_family(family) in _NATIVE_LORA_LAYER_RE
    try:
        header_len, original = _read_safetensors_header(src)
        data_end = _tensor_data_end(original, os.path.getsize(src) - 8 - header_len)
        header = {native_lora_key(key, family): info for key, info in original.items()}
        if len(header) != len(original):
            raise ValueError("two tensors name the same layer")
        if strict:
            _check_native_lora(original, family, name)
        extra = flux1_missing_split_pieces(header) if family in _FLUX1_SPLIT_FAMILIES else {}
        scales = {
            **{native_lora_key(k, family): v for k, v in _metadata_scales(original).items()},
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
    if not extra and not scales and header.keys() == original.keys():
        return False
    # sd.cpp's final adaLN rows are [shift; scale], diffusers' norm_out.linear [scale; shift]
    swapped = [
        info["data_offsets"]
        for key, info in original.items()
        if _native_lora_family(family) == "flux.3"
        and re.search(r"norm_out\.linear\.lora(?:_B|[._]up)", key)
    ]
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
) -> list[ResolvedLora]:
    """Populate ``dest`` with symlinks (copy fallback) to the resolved LoRA files.

    sd-cli resolves ``<lora:ALIAS:w>`` against filenames in ``--lora-model-dir``, so each adapter
    needs a uniquely-named file in this dedicated managed directory. Returns the resolved list with
    aliases updated to the (collision-broken) stems written, so the caller injects matching tags.
    ``real_files``: hard links (copy fallback) instead of symlinks. sd-server (master-982+) canonicalizes
    each file under ``--lora-model-dir`` and skips one that resolves outside it, so a symlink into the
    LoRA cache is never listed and a request naming it is rejected.
    ``kept`` holds the converted files of the previous request; afterwards those of this one.
    """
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
        if ext == ".safetensors" and write_native_lora_copy(r.path, link, family, r.id, kept):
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
    """Strips all user <lora:...> tags first so the validated weight wins over any typed weight."""
    cleaned = re.sub(r"[ \t]{2,}", " ", strip_lora_tags(prompt)).strip()
    tags = [f"<lora:{r.alias}:{_fmt_weight(r.weight)}>" for r in resolved]
    if not tags:
        return cleaned
    sep = "" if not cleaned or cleaned.endswith(" ") else " "
    return f"{cleaned}{sep}{' '.join(tags)}"


def _fmt_weight(w: float) -> str:
    s = f"{w:.4f}".rstrip("0").rstrip(".")
    return s or "0"


# Families sd-cli LoRA name conversion supports; substring match. Qwen-Image-2.1's diffusers keys are
# the GGUF's tensor names, and sd.cpp folds proj / gate_layer into the fused img_mlp.gate_up (upstream #2057).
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
# Adapters bake on the dense transformer BEFORE torchao quantize_ + compile: peft's
# TorchaoLoraLinear needs quantizer metadata a manual quantize_ lacks.
_DIFFUSERS_LORA_BAKED_QUANT = ("int8", "fp8", "nvfp4")
# Prototype schemes with no validated LoRA path (and no shipped families needing one).
_DIFFUSERS_LORA_BLOCKED_QUANT = ("mxfp8",)
# Pipelines with no LoRA loader mixin; an adapter would otherwise fail mid-generate with an AttributeError.
_DIFFUSERS_LORA_UNSUPPORTED_FAMILIES: tuple[str, ...] = ("hunyuanimage-2.1",)


# LoRA support follows the resolved pipeline class: the vendored copy lacks load_lora_weights without diffusers' mixin.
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
    compiled: bool = False,
    base_repo: Optional[str] = None,
) -> Optional[str]:
    """Why ``engine`` cannot apply LoRAs to this build, shown on the Images page; None when it can."""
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
        if fam == "minimax-h3-image":
            # sd-cli has no key mapping for this DiT's adapters; the diffusers engine merges them at load.
            return (
                f"The native sd.cpp engine cannot apply LoRAs to {name}. LoRAs need the diffusers engine: load "
                "MiniMaxAI/MiniMax-H3-Image (not a GGUF) with the LoRA selected."
            )
        return f"The native sd.cpp engine cannot apply LoRAs to {name}."
    if not diffusers_lora_family_supported(fam):
        return f"LoRAs are not supported for {name} yet: its pipeline has no LoRA loader."
    quant = (transformer_quant or "").lower()
    if quant in _DIFFUSERS_LORA_BAKED_QUANT:
        return None  # load-time bake; adapters ride inside the compiled quantized build
    if quant in _DIFFUSERS_LORA_BLOCKED_QUANT:
        return f"LoRAs cannot be applied to a {quant.upper()} transformer."
    # A GGUF transformer takes adapters unfused (peft wraps each GGUFLinear); only a whole-pipeline GGUF is refused.
    whole = _whole_pipeline_label(fam) if model_kind == "gguf" else None
    if whole:
        return (
            f"LoRAs are not applied to a whole-pipeline {whole} GGUF. "
            "Load the .safetensors checkpoint to use LoRAs."
        )
    if compiled:
        return "Speed compiled this model, so LoRAs are off. Reload it with Speed set to Off or Eager to use LoRAs."
    return None


def supports_lora(
    *,
    engine: Optional[str],
    family: Optional[str],
    model_kind: Optional[str],
    transformer_quant: Optional[str],
    compiled: bool = False,
    base_repo: Optional[str] = None,
) -> bool:
    return (
        lora_unavailable_reason(
            engine = engine,
            family = family,
            model_kind = model_kind,
            transformer_quant = transformer_quant,
            compiled = compiled,
            base_repo = base_repo,
        )
        is None
    )
