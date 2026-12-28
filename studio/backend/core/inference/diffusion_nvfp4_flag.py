# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The one NVFP4 switch for Studio image/video; read at call time, never cached, so tests can monkeypatch it."""

from __future__ import annotations

import os
from typing import Iterable, Optional

NVFP4_DIFFUSION_ENV = "UNSLOTH_NVFP4_DIFFUSION"

# Off until the hosted *-NVFP4 repos are public.
NVFP4_DIFFUSION_DEFAULT = False

NVFP4_SCHEME = "nvfp4"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def nvfp4_diffusion_enabled() -> bool:
    raw = os.environ.get(NVFP4_DIFFUSION_ENV)
    if raw is None:
        return NVFP4_DIFFUSION_DEFAULT
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return NVFP4_DIFFUSION_DEFAULT


def is_nvfp4(value: Optional[str]) -> bool:
    if value is None:
        return False
    return str(value).strip().lower().replace("-", "_") == NVFP4_SCHEME


def nvfp4_blocked(scheme: Optional[str]) -> bool:
    return is_nvfp4(scheme) and not nvfp4_diffusion_enabled()


def nvfp4_repo_blocked(repo_id: Optional[str]) -> bool:
    if nvfp4_diffusion_enabled() or not repo_id:
        return False
    return str(repo_id).strip().rstrip("/").lower().endswith("-nvfp4")


def without_nvfp4(schemes: Iterable[str]) -> tuple[str, ...]:
    if nvfp4_diffusion_enabled():
        return tuple(schemes)
    return tuple(scheme for scheme in schemes if not is_nvfp4(scheme))


def nvfp4_disabled_message(control: str = "transformer_quant") -> str:
    return (
        f"{control}='nvfp4' could not be used: NVFP4 is disabled in this build. Pick another "
        f"precision, or set {NVFP4_DIFFUSION_ENV}=1 on the Unsloth backend to enable it."
    )


def refuse_disabled_nvfp4(
    *, transformer_quant: Optional[str] = None, text_encoder_quant: Optional[str] = None
) -> None:
    """Call before any silent fallback could swap the scheme."""
    if nvfp4_diffusion_enabled():
        return
    if is_nvfp4(transformer_quant):
        raise ValueError(nvfp4_disabled_message("transformer_quant"))
    if is_nvfp4(text_encoder_quant):
        raise ValueError(nvfp4_disabled_message("text_encoder_quant"))


def nvfp4_checkpoint_disabled_message() -> str:
    return (
        "model_path could not be used: it is an NVFP4 checkpoint and NVFP4 is disabled in this "
        f"build. Pick another model, or set {NVFP4_DIFFUSION_ENV}=1 on the Unsloth backend to "
        "enable it."
    )


def refuse_disabled_nvfp4_checkpoint(
    model_path: Optional[str],
    base_repo: Optional[str] = None,
    filename: Optional[str] = None,
    hf_token: Optional[str] = None,
    allow_network: bool = False,
) -> None:
    """An NVFP4 checkpoint path bypasses the scheme gates."""
    if nvfp4_diffusion_enabled():
        return
    from .diffusion_prequant import declares_nvfp4_checkpoint

    if declares_nvfp4_checkpoint(model_path, filename) or declares_nvfp4_checkpoint(base_repo):
        raise ValueError(nvfp4_checkpoint_disabled_message())
    if allow_network and filename and "nvfp4" in f"{model_path}/{filename}".lower():
        # A mirror of Unsloth's file that is not downloaded yet: only its header tells.
        from .diffusion_compat import single_file_pick_refusal
        if (
            single_file_pick_refusal(str(model_path or "").strip(), filename, hf_token)
            == nvfp4_checkpoint_disabled_message()
        ):
            raise ValueError(nvfp4_checkpoint_disabled_message())
