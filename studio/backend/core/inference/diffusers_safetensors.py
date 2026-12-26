# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""use_safetensors=True errors on pickle fallback, so pass it only when all components ship safetensors."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional

from .diffusion_component_sizes import manifest_entry_loaded

_PICKLE_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle")


def is_pickle_weight(name: Optional[Any]) -> bool:
    return str(name or "").strip().lower().endswith(_PICKLE_WEIGHT_SUFFIXES)


_MANIFESTS = ("model_index.json", "modular_model_index.json")
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
# Pickle types no diffusers or transformers component load reads.
_NEVER_READ_PICKLES = (".pt", ".pth", ".ckpt", ".pkl", ".pickle")


# Only default weight names count; dtype variants and adapter or aux safetensors do not.
_MODEL_SAFETENSORS = re.compile(
    r"^(diffusion_pytorch_model|model)(-\d+-of-\d+)?\.safetensors(\.index\.json)?$"
)


def _is_model_safetensors(name: str) -> bool:
    return bool(_MODEL_SAFETENSORS.match(name.rsplit("/", 1)[-1]))


_MODEL_BIN = re.compile(r"^(diffusion_pytorch_model|pytorch_model)(-\d+-of-\d+)?\.bin$")


def _is_model_bin(name: str) -> bool:
    return bool(_MODEL_BIN.match(name.rsplit("/", 1)[-1]))


def _snapshot_identity(root: Path) -> Optional[tuple]:
    try:
        parts = Path(os.path.realpath(str(root))).parts
        if len(parts) < 3 or parts[-2] != "snapshots" or not parts[-3].startswith("models--"):
            return None
        return parts[-3][len("models--") :].replace("--", "/"), parts[-1]
    except Exception:  # noqa: BLE001
        return None


def _hub_offline() -> bool:
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:  # noqa: BLE001
        return True


def verified_bin_components(
    root: Any,
    components: Iterable[str],
    *,
    token: Optional[str] = None,
    offline: bool = False,
    revision: Optional[str] = None,
) -> set:
    """.bin-only components whose hashes match the Hub at the load's revision; offline skips hashing."""
    try:
        from .cached_weight_sha import cached_copy_matches_hub, hub_sha256s, reuse_enabled

        if not reuse_enabled():
            return set()
        ident = _snapshot_identity(Path(str(root)))
        if ident is None:
            return set()
        repo_id, _commit = ident
        offline = offline or _hub_offline()
        wanted: dict = {}
        for component in components:
            folder = Path(str(root)) / component
            if not folder.is_dir() or component_weight_state(folder) is not False:
                continue
            bins = [p.name for p in folder.iterdir() if p.is_file() and _is_model_bin(p.name)]
            if bins:
                wanted[component] = [f"{component}/{b}" for b in bins]
        if not wanted:
            return set()
        if offline:
            return set(wanted)
        shas = hub_sha256s(
            repo_id, [n for names in wanted.values() for n in names], revision = revision, token = token
        )
        return {
            component
            for component, names in wanted.items()
            if all(
                n in shas
                and cached_copy_matches_hub(
                    repo_id, n, str(Path(str(root)) / n), revision = revision, expected = shas[n]
                )
                for n in names
            )
        }
    except Exception:  # noqa: BLE001 - unverified: safetensors stays first
        return set()


def component_weight_state(folder: Any) -> Optional[bool]:
    """None means no weight file at all, or unreadable."""
    try:
        names = [p.name for p in Path(str(folder)).iterdir() if p.is_file()]
    except OSError:
        return None
    weights = [
        n for n in names if n.lower().endswith(_WEIGHT_SUFFIXES) or n.endswith(".index.json")
    ]
    if not weights:
        return None
    # A lone shard without its index is an interrupted download and not loadable.
    if any(
        _is_model_safetensors(n) and not re.search(r"-\d+-of-\d+\.safetensors$", n) for n in weights
    ):
        return True
    return False if any(not n.endswith(".index.json") for n in weights) else None


def _manifest_components(root: Path) -> Optional[list]:
    for manifest in _MANIFESTS:
        path = root / manifest
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding = "utf-8"))
        except Exception:  # noqa: BLE001 - unreadable manifest: unknown
            return None
        if not isinstance(data, dict):
            return None
        return [(key, value[1]) for key, value in data.items() if manifest_entry_loaded(key, value)]
    return None


_WEIGHTLESS_CLASS_SUFFIXES = (
    "Scheduler",
    "Tokenizer",
    "TokenizerFast",
    "Processor",
    "FeatureExtractor",
)


def _weightless(class_name: Any) -> bool:
    return isinstance(class_name, str) and class_name.endswith(_WEIGHTLESS_CLASS_SUFFIXES)


def local_pipeline_safetensors_complete(root: Any, passed: Iterable[str] = ()) -> bool:
    try:
        base = Path(str(root)).expanduser()
        if not base.is_dir():
            return False
    except (OSError, ValueError):
        return False
    components = _manifest_components(base)
    if components is None:
        return False
    skip = set(passed or ())
    seen = False
    for name, class_name in components:
        if name in skip:
            continue
        folder = base / name
        state = component_weight_state(folder) if folder.is_dir() else None
        if state is False:
            return False
        if state is None:
            if _weightless(class_name):
                continue
            return False
        seen = True
    return seen


def _cached_snapshot_dir(
    repo_id: str,
    probe: str,
    cache_dir: Optional[str],
    revision: Optional[str] = None,
) -> Optional[Path]:
    """Reads the local cache only."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # noqa: BLE001
        return None
    for root in dict.fromkeys((cache_dir, None)):
        try:
            hit = try_to_load_from_cache(
                repo_id, probe, cache_dir = root, **({"revision": revision} if revision else {})
            )
        except Exception:  # noqa: BLE001
            continue
        if isinstance(hit, str) and os.path.isfile(hit):
            return Path(hit).parents[len(probe.split("/")) - 1]
    return None


def _takes_use_safetensors(cls: Any, base_name: str) -> bool:
    if cls is None:
        return True
    try:
        import diffusers
        base = getattr(diffusers, base_name, None)
        return isinstance(cls, type) and base is not None and issubclass(cls, base)
    except Exception:  # noqa: BLE001
        return False


def pipeline_safetensors_kwargs(
    source: Any,
    *,
    passed: Iterable[str] = (),
    cache_dir: Optional[str] = None,
    pipeline_cls: Any = None,
) -> dict:
    try:
        if not _takes_use_safetensors(pipeline_cls, "DiffusionPipeline"):
            return {}
        text = str(source or "").strip()
        if not text:
            return {}
        if os.path.isdir(os.path.expanduser(text)):
            root: Optional[Path] = Path(text).expanduser()
            # A snapshot folder's own commit is the revision the load reads.
            revision = (_snapshot_identity(root) or (None, None))[1]
        else:
            root = None
            revision = passed.get("revision") if isinstance(passed, dict) else None
            for manifest in _MANIFESTS:
                root = _cached_snapshot_dir(text, manifest, cache_dir, revision)
                if root is not None:
                    break
        if root is not None and local_pipeline_safetensors_complete(root, passed):
            return {"use_safetensors": True}
        variant = passed.get("variant") if isinstance(passed, dict) else None
        # Variant loads read *.<variant>.* files, which the default-name .bin check does not cover.
        if root is not None and not variant and _snapshot_identity(root) is not None:
            components = _manifest_components(root) or []
            skip = set(passed or ())
            needed = [
                name
                for name, class_name in components
                if name not in skip and not _weightless(class_name)
            ]
            token = passed.get("token") if isinstance(passed, dict) else None
            offline = bool(passed.get("local_files_only")) if isinstance(passed, dict) else False
            if needed and verified_bin_components(
                root, needed, token = token, offline = offline, revision = revision
            ) == set(needed):
                return {"use_safetensors": False}
    except Exception:  # noqa: BLE001 - unknown keeps the library default
        pass
    return {}


def component_safetensors_kwargs(
    source: Any,
    subfolder: str,
    *,
    cache_dir: Optional[str] = None,
    model_cls: Any = None,
    local_files_only: bool = False,
    revision: Optional[str] = None,
) -> dict:
    try:
        if not _takes_use_safetensors(model_cls, "ModelMixin"):
            return {}
        text = str(source or "").strip()
        if not text or not subfolder:
            return {}
        if os.path.isdir(os.path.expanduser(text)):
            folder: Optional[Path] = Path(text).expanduser() / subfolder
            revision = (_snapshot_identity(folder.parent) or (None, revision))[1]
        else:
            snap = _cached_snapshot_dir(text, f"{subfolder}/config.json", cache_dir, revision)
            folder = snap / subfolder if snap is not None else None
        if folder is not None and component_weight_state(folder) is True:
            return {"use_safetensors": True}
        if folder is not None and verified_bin_components(
            folder.parent, [subfolder], offline = local_files_only, revision = revision
        ):
            return {"use_safetensors": False}
    except Exception:  # noqa: BLE001
        pass
    return {}


def pipeline_pickle_files(filenames: Iterable[str]) -> list:
    """A lone pickle is the only copy and must not be skipped."""
    names = [n for n in filenames if isinstance(n, str)]
    if not any(n in _MANIFESTS for n in names):
        return []
    st_dirs = {n.rsplit("/", 1)[0] if "/" in n else "" for n in names if _is_model_safetensors(n)}
    st_stems = {
        n[: -len(".safetensors")].lower() for n in names if n.lower().endswith(".safetensors")
    }
    out = []
    for n in names:
        low = n.lower()
        folder = n.rsplit("/", 1)[0] if "/" in n else ""
        if low.endswith(_NEVER_READ_PICKLES):
            if folder or low.rsplit(".", 1)[0] in st_stems:
                out.append(n)
        elif (low.endswith(".bin") or low.endswith(".bin.index.json")) and folder in st_dirs:
            out.append(n)
    return out


def is_never_read_pickle(name: Optional[str]) -> bool:
    return bool(name) and is_pickle_weight(name) and str(name).lower().endswith(_NEVER_READ_PICKLES)
