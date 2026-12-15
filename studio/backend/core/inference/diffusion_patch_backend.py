# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""unsloth_zoo diffusion patches: lazy import, no-op on failure, changed forward unpatched."""

from __future__ import annotations

from typing import Any, Callable, Optional

# Memoised: resolution can import unsloth_zoo, too heavy per call.
_HELPERS: Optional[dict] = None


def _retry_could_help(exc: BaseException) -> bool:
    """Whether the UNSLOTH_IS_PRESENT retry could fix exc; the zoo import is costly, so only try where it can succeed."""
    import importlib.util
    import os
    import sys

    if not isinstance(exc, ImportError) or "unsloth" in sys.modules:
        return False
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    if os.environ.get("UNSLOTH_ALLOW_CPU", "").strip().lower() not in ("1", "true", "yes", "on"):
        try:
            xpu = getattr(torch, "xpu", None)
            if not (torch.cuda.is_available() or (xpu is not None and xpu.is_available())):
                return False
        except Exception:  # noqa: BLE001 - an unprobeable device is not one unsloth can use
            return False
    try:
        return importlib.util.find_spec("unsloth") is not None
    except Exception:  # noqa: BLE001 - an unimportable package cannot set the sentinel either
        return False


def _helpers() -> Optional[dict]:
    """Retries the zoo import once, only with torch loaded and a supported accelerator, with UNSLOTH_IS_PRESENT set.

    Sets the sentinel instead of importing unsloth: ``import unsloth`` runs its training-time temporary patches
    (Gemma 3 attention / RMSNorm, ...) on the whole process, which changed the in-process LTX-2.3 Gemma 3 text
    encoder's prompt embeddings in the default speed mode. Only patch_function / restore_original are needed here."""
    global _HELPERS
    if _HELPERS is not None:
        return _HELPERS or None

    def _load() -> dict:
        from unsloth_zoo.temporary_patches.utils import patch_function, restore_original
        return {"patch": patch_function, "restore": restore_original}

    for attempt in (0, 1):
        try:
            _HELPERS = _load()
            return _HELPERS
        except Exception as exc:  # noqa: BLE001 - no unsloth_zoo / no-GPU host -> skip the patch
            if attempt or not _retry_could_help(exc):
                break
            import os

            # The sentinel unsloth would set; the zoo import alone applies no temporary patch.
            os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    _HELPERS = {}
    return None


def _helper(name: str) -> Optional[Callable]:
    helpers = _helpers()
    return helpers.get(name) if helpers else None


def apply_patch(
    target: Any,
    attr: str,
    new_fn: Any,
    *,
    match_level: str = "relaxed",
    force: bool = False,
) -> bool:
    """Returns False instead of raising when unsloth_zoo is missing; force skips the fingerprint check."""
    patch_function = _helper("patch")
    if patch_function is None:
        return False
    try:
        return bool(patch_function(target, attr, new_fn, match_level = match_level, force = force))
    except Exception:  # noqa: BLE001 - best-effort; leave the original in place
        return False


def revert_patch(target: Any, attr: str) -> bool:
    """Undo apply_patch; idempotent, False (never raises) if nothing stored or no unsloth_zoo."""
    restore_original = _helper("restore")
    if restore_original is None:
        return False
    try:
        return bool(restore_original(target, attr))
    except Exception:  # noqa: BLE001
        return False
