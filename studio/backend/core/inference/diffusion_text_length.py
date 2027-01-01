# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ComfyUI's text-conditioning defaults; FLUX.1 T5 runs unmasked, so padding changes embeddings."""

from __future__ import annotations

import itertools
import math
import os
from typing import Any, Iterable, Optional

# ComfyUI's Ideogram 4 "Default" preset.
IDEOGRAM4_COMFY_STEPS = 20
IDEOGRAM4_COMFY_MU = 0.0
IDEOGRAM4_COMFY_STD = 1.75
IDEOGRAM4_COMFY_GUIDANCE = 7.0
IDEOGRAM4_COMFY_TAIL_GUIDANCE = 3.0
IDEOGRAM4_COMFY_TAIL_SIGMA = 0.3
# ComfyUI's other presets: steps to (mu, std).
_IDEOGRAM4_COMFY_PRESETS = {48: (0.0, 1.5), 12: (0.5, 1.75)}
_IDEOGRAM4_LOGSNR_MIN = -15.0
_IDEOGRAM4_LOGSNR_MAX = 18.0


def ideogram4_sigmas(steps: int, width: int, height: int, mu: float, std: float) -> list[float]:
    from statistics import NormalDist

    mean = float(mu) + 0.5 * math.log((int(width) * int(height)) / (512 * 512))
    t_min = 1.0 / (1.0 + math.exp(0.5 * _IDEOGRAM4_LOGSNR_MAX))
    t_max = 1.0 / (1.0 + math.exp(0.5 * _IDEOGRAM4_LOGSNR_MIN))
    out = []
    for i in range(int(steps)):
        u = 1.0 - i / int(steps)
        if u >= 1.0:
            t = 0.0
        else:
            y = mean + float(std) * NormalDist().inv_cdf(u)
            t = 1.0 - 1.0 / (1.0 + math.exp(-y))
        out.append(1.0 - min(max(t, t_min), t_max))
    return out


def ideogram4_comfy_mu_std(steps: int) -> tuple[float, float]:
    return _IDEOGRAM4_COMFY_PRESETS.get(int(steps), (IDEOGRAM4_COMFY_MU, IDEOGRAM4_COMFY_STD))


def ideogram4_comfy_guidance_schedule(steps: int, width: int, height: int) -> list[float]:
    mu, std = ideogram4_comfy_mu_std(steps)
    return [
        IDEOGRAM4_COMFY_TAIL_GUIDANCE
        if sigma <= IDEOGRAM4_COMFY_TAIL_SIGMA
        else IDEOGRAM4_COMFY_GUIDANCE
        for sigma in ideogram4_sigmas(steps, width, height, mu, std)
    ]


FLUX_T5_FAMILIES = frozenset({"flux.1", "flux.1-kontext"})
FLUX_T5_MIN_TOKENS = 256
FLUX_T5_MAX_TOKENS = 512


def _texts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str)]
    return []


def t5_token_count(tokenizer: Any, text: str) -> int:
    ids = tokenizer(text, add_special_tokens = True)["input_ids"]
    return len(ids)


def flux_t5_sequence_length(
    tokenizer: Any,
    prompts: Iterable[Any],
    *,
    floor: int = FLUX_T5_MIN_TOKENS,
    cap: int = FLUX_T5_MAX_TOKENS,
) -> Optional[int]:
    if tokenizer is None or not callable(tokenizer):
        return None
    texts: list[str] = []
    for value in prompts:
        texts.extend(_texts(value))
    if not texts:
        return None
    try:
        longest = max(t5_token_count(tokenizer, t) for t in texts)
    except Exception:  # noqa: BLE001 - an odd tokenizer only keeps the pipeline default
        return None
    # Bucketed: new lengths recompile or recapture CUDA graphs.
    return int(floor) if longest <= int(floor) else int(cap)


def flux_t5_kwarg(
    family_name: str, pipe: Any, call_params: Any, chunk_kwargs: dict
) -> Optional[int]:
    """Never overrides a caller's value; the negative prompt counts only if true CFG encodes it."""
    if family_name not in FLUX_T5_FAMILIES:
        return None
    if "max_sequence_length" not in call_params or "max_sequence_length" in chunk_kwargs:
        return None
    prompts: list[Any] = [chunk_kwargs.get("prompt_2") or chunk_kwargs.get("prompt")]
    negative = chunk_kwargs.get("negative_prompt_2") or chunk_kwargs.get("negative_prompt")
    try:
        true_cfg = float(chunk_kwargs.get("true_cfg_scale", 1.0) or 1.0)
    except (TypeError, ValueError):
        true_cfg = 1.0
    if negative and true_cfg > 1.0:
        prompts.append(negative)
    return flux_t5_sequence_length(getattr(pipe, "tokenizer_2", None), prompts)


ZIMAGE_LONG_PROMPTS_ENV = "UNSLOTH_ZIMAGE_LONG_PROMPTS"
ZIMAGE_DEFAULT_TOKENS = 512
ZIMAGE_MAX_TOKENS = 1024
_ZIMAGE_TOKEN_STEP = 32  # the model pads text to this multiple


def _switched_on(env: str) -> bool:
    return (os.environ.get(env) or "").strip().lower() not in ("0", "off", "false", "no")


def zimage_long_prompts() -> bool:
    return _switched_on(ZIMAGE_LONG_PROMPTS_ENV)


def zimage_sequence_length(tokenizer: Any, texts: list, positions: int) -> Optional[int]:
    """positions is the model's first rotary axis, shared by text and image."""
    if not zimage_long_prompts():
        return None
    try:
        longest = max(
            len(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    add_generation_prompt = True,
                    enable_thinking = True,
                    return_dict = True,
                )["input_ids"]
            )
            for text in texts
        )
        cap = min(ZIMAGE_MAX_TOKENS, int(positions) - _ZIMAGE_TOKEN_STEP)
    except Exception:  # noqa: BLE001 - an odd tokenizer or model keeps the pipeline default
        return None
    if min(longest, cap) <= ZIMAGE_DEFAULT_TOKENS:
        return None
    return min(cap, math.ceil(longest / _ZIMAGE_TOKEN_STEP) * _ZIMAGE_TOKEN_STEP)


def zimage_kwarg(
    family_name: str, pipe: Any, call_params: Any, chunk_kwargs: dict
) -> Optional[int]:
    if family_name != "z-image" or "max_sequence_length" not in call_params:
        return None
    texts = _texts(chunk_kwargs.get("prompt"))
    if float(chunk_kwargs.get("guidance_scale") or 0) > 0:
        texts += _texts(chunk_kwargs.get("negative_prompt"))
    config = getattr(getattr(pipe, "transformer", None), "config", None)
    axes = getattr(config, "axes_lens", None) or (0,)
    return zimage_sequence_length(getattr(pipe, "tokenizer", None), texts, axes[0])


KLEIN_FAMILY = "flux.2-klein"
KLEIN_LONG_PROMPTS_ENV = "UNSLOTH_FLUX2_KLEIN_LONG_PROMPTS"
KLEIN_DEFAULT_TOKENS = 512
KLEIN_MAX_TOKENS = 1024
_KLEIN_TOKEN_STEP = 32


def klein_sequence_length(tokenizer: Any, texts: list) -> Optional[int]:
    """None keeps the pipeline's 512 tokens, which drop the end of a longer prompt."""
    if not texts or not _switched_on(KLEIN_LONG_PROMPTS_ENV):
        return None
    try:
        longest = 0
        for text in texts:
            # Counted the way the pipeline encodes it.
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize = False,
                add_generation_prompt = True,
                enable_thinking = False,
            )
            longest = max(longest, len(tokenizer(chat)["input_ids"]))
    except Exception:  # noqa: BLE001 - an odd tokenizer keeps the pipeline default
        return None
    if longest <= KLEIN_DEFAULT_TOKENS:
        return None
    return min(KLEIN_MAX_TOKENS, math.ceil(longest / _KLEIN_TOKEN_STEP) * _KLEIN_TOKEN_STEP)


def klein_kwarg(family_name: str, pipe: Any, call_params: Any, chunk_kwargs: dict) -> Optional[int]:
    if family_name != KLEIN_FAMILY or "max_sequence_length" not in call_params:
        return None
    if "max_sequence_length" in chunk_kwargs:
        return None
    return klein_sequence_length(
        getattr(pipe, "tokenizer", None), _texts(chunk_kwargs.get("prompt"))
    )


def klein_length_runs(family_name: str, pipe: Any, chunk: list) -> list:
    """The model reads the padding, so a shared call keeps every picture's single render only at one text length."""
    prompts = list(dict.fromkeys(job[0] for job in chunk))
    if family_name != KLEIN_FAMILY or len(prompts) < 2:
        return [chunk]
    tokenizer = getattr(pipe, "tokenizer", None)
    length = {p: klein_sequence_length(tokenizer, _texts(p)) for p in prompts}
    return [list(run) for _, run in itertools.groupby(chunk, key = lambda job: length[job[0]])]


def true_cfg_needs_empty_negative(cfg_kwarg: str, guidance: Any) -> bool:
    if cfg_kwarg != "true_cfg_scale":
        return False
    try:
        return float(guidance) > 1.0
    except (TypeError, ValueError):
        return False
