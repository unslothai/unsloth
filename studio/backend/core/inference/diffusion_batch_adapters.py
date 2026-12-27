# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Awaitable, Callable, Hashable, Optional, Sequence

BATCHED_FORWARD_ATTR = "batched_forward"
BATCH_ADAPTER_ATTR = "batch_adapter"


def _default_serial_names() -> frozenset:
    from .diffusion_anima import ANIMA_FAMILY_NAME
    from .diffusion_families import MINIMAX_H3_IMAGE_FAMILY_NAME, MOSS_IMAGE_FAMILY_NAME
    from .diffusion_flux3 import FLUX3_FAMILY_NAMES

    return frozenset(
        (
            *FLUX3_FAMILY_NAMES,
            ANIMA_FAMILY_NAME,
            MINIMAX_H3_IMAGE_FAMILY_NAME,
            MOSS_IMAGE_FAMILY_NAME,
        )
    )


def _moss_layer_major(family: Any, pipe: Any) -> bool:
    from .diffusion_families import MOSS_IMAGE_FAMILY_NAME
    if (
        getattr(family, "name", None) != MOSS_IMAGE_FAMILY_NAME
        or getattr(pipe, "transformer", None) is None
    ):
        return False
    try:
        from .diffusion_moss_image import coalesce_key
        return coalesce_key(pipe) is not None
    except Exception:  # noqa: BLE001 - an unreadable load renders alone
        return False


def _qwen21_denoiser(pipe: Any) -> bool:
    from .diffusion_qwenimage21 import _CLASS
    return type(getattr(pipe, "transformer", None)).__name__ == _CLASS


def _card_verdict_families() -> frozenset:
    from .diffusion_anima import ANIMA_FAMILY_NAME

    # Batch-shape GEMM tiling moves rows by IEEE noise: fuse only with a stored G2c PASS.
    return frozenset((ANIMA_FAMILY_NAME,))


def _card_measured(family: Any, pipe: Any) -> bool:
    if pipe is None or getattr(pipe, "transformer", None) is None:
        return False
    from .diffusion_batch_quality import family_card_ok
    return family_card_ok(getattr(family, "name", None), pipe)


def default_batched_forward(family: Any, pipe: Any = None) -> bool:
    if getattr(family, "layer_count", 0):
        return False  # the layered pipeline's per-prompt layer stride is only right for one input
    if getattr(family, "name", None) in _card_verdict_families():
        return _card_measured(family, pipe)
    if getattr(family, "name", None) in _default_serial_names():
        return _moss_layer_major(family, pipe)
    if pipe is not None and _qwen21_denoiser(pipe):
        return False  # lays out a batch from row 0, so it splits by text length and gains nothing
    return True


def admits_without_pipe(family: Any) -> bool:
    from .diffusion_families import MOSS_IMAGE_FAMILY_NAME
    if batched_forward(family):
        return True
    return getattr(family, BATCHED_FORWARD_ATTR, None) is None and (
        getattr(family, "name", None) == MOSS_IMAGE_FAMILY_NAME
        or getattr(family, "name", None) in _card_verdict_families()
    )


def batched_forward(family: Any, pipe: Any = None) -> bool:
    said = getattr(family, BATCHED_FORWARD_ATTR, None)
    if said is not None:
        return bool(said)
    return default_batched_forward(family, pipe)


class BatchAdapter:
    """prepare returns the key batch neighbours must share, or None to render alone."""

    name = "base"

    def prepare(self, family: Any, pipe: Any, prompt: str) -> Optional[tuple]:
        raise NotImplementedError

    def compatible(self, a: Optional[tuple], b: Optional[tuple]) -> bool:
        return a is not None and b is not None and a == b

    async def denoise_batched(
        self,
        run: Callable[..., Awaitable[dict]],
        prompts: list[str],
        seeds: list[int],
        owners: Optional[list[Hashable]] = None,
    ) -> dict:
        return await run(prompts, seeds, owners = owners)

    def split(
        self,
        result: dict,
        members: Sequence[Any],
        *,
        prefix: bool = False,
    ) -> list[dict]:
        from .image_request_batching import _split
        return _split(result, list(members), prefix = prefix)


class DefaultAdapter(BatchAdapter):
    name = "default"

    def prepare(self, family: Any, pipe: Any, prompt: str) -> Optional[tuple]:
        from .diffusion_prompt_weighting import has_prompt_syntax
        from .diffusion_text_length import FLUX_T5_FAMILIES, flux_t5_sequence_length

        name = getattr(family, "name", None)
        if name in FLUX_T5_FAMILIES:
            bucket = flux_t5_sequence_length(getattr(pipe, "tokenizer_2", None), [prompt])
            return None if bucket is None else ("t5 bucket", bucket)
        if getattr(family, "textual_inversion", None) is not None:
            # SD/SDXL chunk CLIP prompts per call: chunk counts and syntax must match.
            from .diffusion import _clip_chunk_counts
            chunks = _clip_chunk_counts(pipe, prompt)
            return None if chunks is None else ("clip", has_prompt_syntax(prompt), chunks)
        return ()


DEFAULT_ADAPTER = DefaultAdapter()


def adapter_for(family: Any, pipe: Any = None) -> Optional[BatchAdapter]:
    if not batched_forward(family, pipe):
        return None
    own = getattr(family, BATCH_ADAPTER_ATTR, None)
    return own if isinstance(own, BatchAdapter) else DEFAULT_ADAPTER


def key_tokenizes(family: Any) -> bool:
    """True means the caller of DefaultAdapter.prepare needs private tokenizer copies."""
    from .diffusion_text_length import FLUX_T5_FAMILIES
    return (
        getattr(family, "name", None) in FLUX_T5_FAMILIES
        or getattr(family, "textual_inversion", None) is not None
    )
