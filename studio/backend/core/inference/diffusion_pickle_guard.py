# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch < 2.6 runs code hidden in a pickled checkpoint even with ``weights_only=True``
(CVE-2025-32434). Transformers refuses such loads there; diffusers does not, so image loads
(and the memory planner that sizes the same files) refuse pickled weights on old torch.
Same rule as ``unsloth/import_fixes.py::refuse_pickle_checkpoint_on_old_torch`` and
``core/training/diffusion_checkpoint.py::_refuse_pickle_on_old_torch`` (diffusion never imports
unsloth). A no-op on torch >= 2.6."""

from __future__ import annotations

import functools
import sys
from typing import Any, Optional

_MARK = "_unsloth_old_torch_pickle_guard"


def torch_pickle_unsafe(torch: Any = None) -> bool:
    try:
        if torch is None:
            import torch
        from packaging.version import Version
        return Version(str(torch.__version__).split("+")[0]).release[:2] < (2, 6)
    except Exception:  # noqa: BLE001 - an unparsable version is a newer build, not an old one
        return False


def _is_safetensors(checkpoint_file: Any) -> bool:
    name = str(checkpoint_file)
    return name.endswith((".safetensors", ".gguf"))


def install_diffusers_pickle_guard(logger: Optional[Any] = None) -> bool:
    """Wrap diffusers' ``load_state_dict`` (and every module that imported it by name) once."""
    if not torch_pickle_unsafe():
        return False
    try:
        from diffusers.models import model_loading_utils
    except Exception:  # noqa: BLE001
        return False
    original = model_loading_utils.load_state_dict
    if getattr(original, _MARK, False):
        return True

    @functools.wraps(original)
    def load_state_dict(checkpoint_file: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(checkpoint_file, dict) and not _is_safetensors(checkpoint_file):
            import torch
            raise RuntimeError(
                f"'{checkpoint_file}' is a pickled checkpoint and torch {torch.__version__} can "
                "execute code hidden in it even with weights_only=True (CVE-2025-32434). "
                "Upgrade to torch >= 2.6 or use a safetensors version of this model."
            )
        return original(checkpoint_file, *args, **kwargs)

    setattr(load_state_dict, _MARK, True)
    for name, module in list(sys.modules.items()):
        if (
            name.startswith("diffusers")
            and module is not None
            and getattr(module, "load_state_dict", None) is original
        ):
            setattr(module, "load_state_dict", load_state_dict)
    if logger is not None:
        logger.warning(
            "diffusion.load: torch < 2.6, pickled (.bin/.pt/.ckpt) image weights are refused"
        )
    return True
