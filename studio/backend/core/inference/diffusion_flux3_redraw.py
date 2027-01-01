# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Transform, Inpaint, Extend and Upscale for FLUX.3: diffusers' blocks draw only from noise and references."""

from __future__ import annotations

import contextvars
from typing import Any, Optional

from .diffusion_hires import RULE_FLOW, steps_run, upscale_schedule

DEFAULT_STRENGTH = {"img2img": 0.75, "inpaint": 0.8, "upscale": 0.35}

# The page fills the new area with the stretched border; the user's words describe the scene, not this.
EXTEND_TASK = (
    "Replace the streaks at the edges with a natural continuation of the scene, as if the camera had "
    "seen more of it. "
)

# One latent token is 16 x 16 pixels.
TOKEN = 16

_REDRAW = contextvars.ContextVar("unsloth_flux3_redraw", default = None)


def mask_tokens(mask: Any) -> Any:
    """(h, w) of 0 / 1: a token is redrawn when any pixel of it is marked, so thin strokes survive."""
    import numpy as np

    pixels = np.asarray(mask.convert("L"))
    marked = pixels >= 128
    if not marked.any():
        # A blur can push a small mark below half everywhere.
        marked = pixels > 0
    h, w = pixels.shape[0] // TOKEN, pixels.shape[1] // TOKEN
    cells = marked[: h * TOKEN, : w * TOKEN].reshape(h, TOKEN, w, TOKEN)
    return cells.any(axis = (1, 3)).astype(np.float32)


def extend_reference_size(width: int, height: int) -> tuple[int, int]:
    """Half the sides: at full size the model copies the stretched border more often, and takes twice as long."""
    return tuple(max(64, round(side / 2 / TOKEN) * TOKEN) for side in (width, height))


def reference_pixels(width: int, height: int, extending: bool) -> int:
    """What a redraw adds to the denoiser's sequence, for the memory guard."""
    w, h = extend_reference_size(width, height) if extending else (0, 0)
    return w * h


class Flux3Redraw:
    """One picture entering the model's own schedule partway; with a mask, the rest follows the picture."""

    def __init__(
        self,
        image: Any,
        *,
        strength: float,
        mask: Any = None,
        upscaling: bool = False,
        extending: bool = False,
        padding: Optional[int] = None,
    ) -> None:
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength must be between 0 and 1, got {strength:g}.")
        if mask is not None and mask.size != image.size:
            raise ValueError("The mask must have the size of the picture.")
        self.strength = strength
        self.upscaling, self.extending = bool(upscaling), bool(extending)
        self.whole, self.whole_mask, self.box = image, mask, None
        self.image, self.mask = image, mask
        if mask is not None and padding is not None:
            self._crop(int(padding))
        self.clean = self.noise = self.keep = None

    def reference(self) -> Any:
        """Extend also shows the model the canvas: without it the new sides do not meet the picture."""
        from PIL import Image

        if not self.extending:
            return None
        return self.image.resize(extend_reference_size(*self.image.size), Image.LANCZOS)

    def prompts(self, prompts: Any) -> list[str]:
        """Without the task, the model takes a stretched border that fits the words for the picture."""
        return [EXTEND_TASK + text for text in prompts] if self.extending else list(prompts)

    def _crop(self, padding: int) -> None:
        width, height = self.image.size
        proc = _image_processor()
        self.box = proc.get_crop_region(self.mask, width, height, pad = padding)
        self.image, self.mask = (
            proc.resize(part.crop(self.box), height, width, resize_mode = "fill")
            for part in (self.image, self.mask)
        )

    def finish(self, images: Any) -> Any:
        """Only masked: each render goes back into its box, in the colours of what surrounds the mark."""
        if self.box is None:
            return images
        from .diffusion_mask import redraw_in_box

        return [redraw_in_box(image, self.whole, self.whole_mask, self.box) for image in images]

    def sigmas(self, steps: int, shift: Optional[float]) -> list[float]:
        """The schedule of Create with the same steps, from the strength's own step on."""
        steps = max(1, int(steps))
        if self.upscaling:
            near = upscale_schedule(shift, steps, self.strength)
            if near is not None:
                return near
        count = max(1, steps_run(steps, self.strength, RULE_FLOW))
        return [(count - i) / steps for i in range(count)]

    def start(self, components: Any, state: Any, encode: Any) -> None:
        """After the schedule is set: the picture at the first step's noise level, in place of pure noise."""
        import torch

        latents = state.get("latents")
        self.noise = latents.float()
        clean = encode(components, self.image)
        self.clean = clean.flatten(2).transpose(1, 2).to(latents.device, torch.float32)
        if self.clean.shape[1:] != latents.shape[1:]:
            raise RuntimeError(
                f"the picture has {tuple(self.clean.shape)} latents, the render {tuple(latents.shape)}"
            )
        if self.mask is not None:
            keep = torch.from_numpy(1.0 - mask_tokens(self.mask))
            self.keep = keep.reshape(1, -1, 1).to(latents.device)
        sigma = float(components.scheduler.sigmas[0])
        state.set("latents", self._noised(sigma).to(latents.dtype))

    def _noised(self, sigma: float) -> Any:
        return self.noise * sigma + self.clean * (1.0 - sigma)

    def after_step(self, scheduler: Any, result: Any) -> Any:
        if self.keep is None:
            return result
        import torch

        latents = result[0] if isinstance(result, tuple) else result.prev_sample
        sigma = float(scheduler.sigmas[scheduler.step_index])
        kept = self._noised(sigma)
        blended = torch.lerp(latents.to(kept.dtype), kept, self.keep).to(latents.dtype)
        if isinstance(result, tuple):
            return (blended, *result[1:])
        result.prev_sample = blended
        return result


def _image_processor() -> Any:
    from diffusers.image_processor import VaeImageProcessor
    return VaeImageProcessor(vae_scale_factor = TOKEN)


def redraw_scope(redraw: Optional[Flux3Redraw]) -> Any:
    import contextlib

    @contextlib.contextmanager
    def _scope():
        token = _REDRAW.set(redraw)
        try:
            yield
        finally:
            _REDRAW.reset(token)

    return _scope()


def encode_picture(components: Any, image: Any) -> Any:
    """Runs the blocks' own encode step, so a reference of the same picture is encoded once."""
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    from .diffusion_flux3 import FLUX3_VAE_ENCODE_STEP

    step = components._blocks
    for name in FLUX3_VAE_ENCODE_STEP:
        step = step.sub_blocks[name]
    pixels, _ = components.image_processor.preprocess(image.convert("RGB"), resize_mode = "fill")
    state = PipelineState()
    state.set("condition_images", [pixels])
    step(components, state)
    return state.get("image_cond_latents")[0]


def _redrawing_schedule_step(stock: type) -> type:
    class _RedrawingSetTimestepsStep(stock):
        _unsloth_redraw = True

        def __call__(self, components: Any, state: Any) -> Any:
            redraw = _REDRAW.get()
            if redraw is None:
                return super().__call__(components, state)
            shift = getattr(components.scheduler.config, "shift", None)
            state.set("sigmas", redraw.sigmas(state.get("num_inference_steps"), shift))
            components, state = super().__call__(components, state)
            redraw.start(components, state, encode_picture)
            return components, state

    _RedrawingSetTimestepsStep.__name__ = stock.__name__
    _RedrawingSetTimestepsStep.__qualname__ = stock.__qualname__
    return _RedrawingSetTimestepsStep


def bridge_schedule(mp: Any) -> bool:
    """Both denoise graphs (with and without references) get the step that can start from a picture."""
    try:
        cores = mp._blocks.sub_blocks["denoise"].sub_blocks
        steps = [
            cores[name].sub_blocks["set_timesteps"] for name in ("image_conditioned", "text2image")
        ]
    except (AttributeError, KeyError, TypeError):
        return False
    for step in steps:
        if not getattr(step, "_unsloth_redraw", False):
            step.__class__ = _redrawing_schedule_step(type(step))
    return True
