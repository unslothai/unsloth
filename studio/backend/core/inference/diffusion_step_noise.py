# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pass the call's generator to ``scheduler.step`` when the pipeline omits it (diffusers HiDreamImagePipeline +
FlowMatchLCMScheduler would otherwise draw per-step noise from the global RNG, ignoring the seed)."""

from __future__ import annotations

import inspect
import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional


def _generator_slot(step: Any) -> Optional[int]:
    """Positional index of ``generator`` in bound ``step``; None if absent."""
    try:
        params = list(inspect.signature(step).parameters.values())
    except (TypeError, ValueError):
        return None
    for index, param in enumerate(params):
        if param.name == "generator":
            return index
    return None


def _sample_rows(args: tuple, kwargs: dict) -> Optional[int]:
    sample = kwargs.get("sample", args[2] if len(args) > 2 else None)
    shape = getattr(sample, "shape", None)
    try:
        return int(shape[0]) if shape is not None and len(shape) else None
    except (TypeError, ValueError, IndexError):
        return None


@contextmanager
def seeded_scheduler_step(pipe: Any, generator: Any) -> Iterator[None]:
    """Fill a missing ``generator`` in ``scheduler.step`` for one call; a list is passed only if it has one per sample row."""
    scheduler = getattr(pipe, "scheduler", None)
    step = getattr(scheduler, "step", None)
    slot = _generator_slot(step) if callable(step) else None
    try:
        own = vars(scheduler)
    except TypeError:
        own = None
    if generator is None or slot is None or own is None:
        yield
        return
    if isinstance(generator, (list, tuple)) and len(generator) == 1:
        generator = generator[0]

    def step_with_generator(*args, **kwargs):
        if kwargs.get("generator") is None and len(args) <= slot:
            chosen = generator
            if isinstance(chosen, (list, tuple)):
                rows = _sample_rows(args, kwargs)
                chosen = list(chosen) if rows == len(chosen) else None
            if chosen is not None:
                kwargs["generator"] = chosen
        return step(*args, **kwargs)

    had_own = "step" in own
    previous = own.get("step")
    scheduler.step = step_with_generator
    try:
        yield
    finally:
        if had_own:
            scheduler.step = previous
        else:
            try:
                del scheduler.step
            except AttributeError:
                pass


# Stock edit pipelines that encode one source (and the inpaint masked source) once, sample its posterior with
# generator[0] and repeat that row: every later seed loses its own source draw and starts its noise one draw early.
_EDIT_ROW_SEED_PIPES = frozenset(
    {
        "QwenImageImg2ImgPipeline",
        "QwenImageInpaintPipeline",
        "FluxImg2ImgPipeline",
        "FluxInpaintPipeline",
        "ZImageImg2ImgPipeline",
        "ZImageInpaintPipeline",
    }
)
_EDIT_ROW_SEED_METHODS = (
    "__call__",
    "prepare_latents",
    "prepare_mask_latents",
    "_encode_vae_image",
)
_EDIT_ROW_SEED_DIFFUSERS = ("0.41.0", "0.42.1")
EDIT_ROW_SEEDS_ENV = "UNSLOTH_EDIT_ROW_SEEDS"


def _stock_edit_pipe(pipe: Any) -> bool:
    """True if ``pipe`` runs the pinned diffusers source preparation unchanged (Studio's from_pipe subclass included)."""
    import diffusers

    name = type(pipe).__name__
    stock = getattr(diffusers, name, None)
    if (
        name not in _EDIT_ROW_SEED_PIPES
        or diffusers.__version__ not in _EDIT_ROW_SEED_DIFFUSERS
        or not isinstance(stock, type)
        or not isinstance(pipe, stock)
    ):
        return False
    try:
        own = vars(pipe)
    except TypeError:
        return False
    for method in _EDIT_ROW_SEED_METHODS:
        if method in own or getattr(type(pipe), method, None) is not getattr(stock, method, None):
            return False
    return True


@contextmanager
def edit_row_seeds(pipe: Any, call: dict) -> Iterator[None]:
    """Give each output row of a one-source edit its own posterior draw, so every seed in a batch matches its solo render.

    The VAE still encodes each source once; only the posterior sample is taken once per generator, in solo order.
    """
    generators = call.get("generator")
    if (
        not isinstance(generators, list)
        or len(generators) < 2
        or call.get("num_images_per_prompt") != len(generators)
        or type(pipe).__name__ not in _EDIT_ROW_SEED_PIPES
        or os.environ.get(EDIT_ROW_SEEDS_ENV, "1").strip() == "0"
    ):
        yield
        return
    from PIL import Image

    vae = getattr(pipe, "vae", None)
    if vae is None or not isinstance(call.get("image"), Image.Image) or not _stock_edit_pipe(pipe):
        yield
        return
    try:
        own = vars(vae)
    except TypeError:
        yield
        return

    import torch

    encode = vae.encode
    had_own = "encode" in own

    def _all_rows(generator: Any) -> bool:
        # Qwen-Image and Z-Image pass generator[0] for a one-image source; FLUX.1 inpaint passes the whole list.
        if generator is generators[0] or generator is generators:
            return True
        return (
            isinstance(generator, list)
            and len(generator) == len(generators)
            and all(a is b for a, b in zip(generator, generators))
        )

    def encode_rows(*args: Any, **kwargs: Any) -> Any:
        result = encode(*args, **kwargs)
        posterior = getattr(result, "latent_dist", None)
        mean = getattr(posterior, "mean", None)
        if posterior is None or getattr(mean, "shape", (0,))[0] != 1:
            return result
        sample = posterior.sample

        def sample_rows(generator: Any = None) -> Any:
            if not _all_rows(generator):
                return sample(generator)
            return torch.cat([sample(g) for g in generators], dim = 0)

        posterior.sample = sample_rows
        return result

    vae.encode = encode_rows
    try:
        yield
    finally:
        if had_own:
            vae.encode = encode
        else:
            try:
                del vae.encode
            except AttributeError:
                pass
