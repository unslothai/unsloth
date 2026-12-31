# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations  # Unsloth patch: PEP 604 annotations must not evaluate on Python 3.9.

import inspect  # Unsloth patch: create_causal_mask keyword compat in the layerwise text-encoder fallback.
import math
from typing import Any, Callable

import PIL.Image
import torch
from transformers import AutoTokenizer, PreTrainedModel

from diffusers.image_processor import VaeImageProcessor
try:  # Unsloth patch: diffusers releases before 4.6 have no Ideogram46LoraLoaderMixin; LoRA loading is then unavailable.
    from diffusers.loaders import Ideogram46LoraLoaderMixin
except ImportError:  # pragma: no cover - depends on the installed diffusers
    class Ideogram46LoraLoaderMixin:
        pass
from diffusers.models.autoencoders import AutoencoderKLFlux2
from .transformer_ideogram4_6 import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
    Ideogram46Transformer2DModel,
)
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import (
    is_opencv_available,
    is_peft_available,
    is_transformers_version,
    logging,
    replace_example_docstring,
)
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from .pipeline_output import Ideogram46PipelineOutput
from .snapback import postprocess_with_snapback


# Unsloth patch: upstream raises ImportError below transformers 5.18 (no `tie_last_hidden_states`); older transformers
# take the layerwise fallback in `_get_text_encoder_hidden_states`, which taps the same pre-norm decoder outputs.
_TIE_LAST_HIDDEN_STATES = is_transformers_version(">=", "5.18.0")

if is_peft_available():
    from peft.tuners.tuners_utils import BaseTunerLayer


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# Hidden states of these Qwen3-VL decoder layers are concatenated to form the per-token
# text conditioning consumed by the Ideogram 4.6 dev transformer.
QWEN3_VL_ACTIVATION_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import Ideogram46Pipeline
        >>> from diffusers.utils import load_image

        >>> pipe = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", torch_dtype=torch.bfloat16)
        >>> pipe.to("cuda")

        >>> prompt = "A photo of a cat holding a sign that says hello world"
        >>> # The defaults are the recommended sampler settings (12 steps, `mu=1.25`, `std=2.25`, `alpha=0.25`).
        >>> image = pipe(prompt, height=2048, width=2048, generator=torch.Generator("cuda").manual_seed(0)).images[0]
        >>> image.save("ideogram4_6.png")

        >>> # Image-conditioned generation: pass one list of reference images per prompt.
        >>> reference = load_image(
        ...     "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
        ... )
        >>> image = pipe("Make the astronaut ride a horse", reference_images=[[reference]]).images[0]
        ```
"""


def _logit_normal_sigmas(
    num_inference_steps: int,
    mu: float,
    std: float = 1.0,
    logsnr_min: float = -15.0,
    logsnr_max: float = 18.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    r"""
    Build a length-`num_inference_steps` sigma schedule using the Ideogram 4.6 dev logit-normal flow-matching schedule.

    Sigmas are returned in `[0, 1]` in decreasing order (sigma close to 1 corresponds to pure noise, sigma close to 0
    to clean data), matching diffusers conventions.

    The Ideogram 4.6 dev schedule applies `sigma(s) = 1 - logit_normal_cdf_inverse(1 - s)` to `s = linspace(0, 1, N +
    1)` and keeps the first `N` entries; a terminal zero is appended downstream by the scheduler.
    """
    intervals = torch.linspace(0.0, 1.0, num_inference_steps + 1, dtype=torch.float64)
    # Apply the inverse CDF of a normal then push through the logistic to obtain a logit-normal CDF inverse.
    z = torch.special.ndtri(intervals)
    y = mu + std * z
    t = 1.0 - torch.special.expit(y)
    t_min = 1.0 / (1.0 + math.exp(0.5 * logsnr_max))
    t_max = 1.0 / (1.0 + math.exp(0.5 * logsnr_min))
    t = t.clamp(t_min, t_max)
    # Convert from model time (0 = noise, 1 = data) to diffusers sigma (1 = noise, 0 = data) and reverse.
    sigmas = (1.0 - t).flip(0)
    # Drop the trailing 0; FlowMatchEulerDiscreteScheduler.set_timesteps appends one back internally.
    sigmas = sigmas[:-1].to(dtype=torch.float32, device=device)
    return sigmas


def _resolution_aware_mu(
    height: int,
    width: int,
    base_mu: float,
    alpha: float,
    base_resolution: tuple[int, int] = (512, 512),
) -> float:
    """Shift the schedule mean by `alpha * log(num_pixels / base_pixels)`."""
    num_pixels = height * width
    base_pixels = base_resolution[0] * base_resolution[1]
    return base_mu + alpha * math.log(num_pixels / base_pixels)


def _expand_tensor_to_effective_batch(
    tensor: torch.Tensor,
    batch_size: int,
    num_per_prompt: int,
    tensor_name: str | None = None,
) -> torch.Tensor:
    """Replicate `tensor` along dim 0 from `batch_size` (or 1) to `batch_size * num_per_prompt`."""
    target_batch_size = batch_size * num_per_prompt

    if tensor.shape[0] == target_batch_size:
        return tensor

    if tensor.shape[0] == 1:
        repeat_by = target_batch_size
    elif tensor.shape[0] == batch_size:
        repeat_by = num_per_prompt
    else:
        tensor_name = f"`{tensor_name}`" if tensor_name is not None else "Tensor"
        raise ValueError(
            f"{tensor_name} batch size must be 1, `batch_size` ({batch_size}), or "
            f"`batch_size * num_*_per_prompt` ({target_batch_size}), but got {tensor.shape[0]}."
        )

    return torch.repeat_interleave(tensor, repeats=repeat_by, dim=0, output_size=tensor.shape[0] * repeat_by)


def _resize_to_output_size(
    image_processor: VaeImageProcessor, decoded: torch.Tensor, output_size: tuple[int, int]
) -> torch.Tensor:
    """Resize decoded images (in [-1, 1]) to `output_size` (width, height) the way Ideogram's reference code does: as
    8-bit PIL images, with PIL's bicubic filter."""
    images = image_processor.postprocess(decoded, output_type="pil")
    images = [image.resize(output_size, PIL.Image.Resampling.BICUBIC) for image in images]
    resized = image_processor.numpy_to_pt(image_processor.pil_to_numpy(images))
    return image_processor.normalize(resized).to(device=decoded.device, dtype=decoded.dtype)


def _get_text_encoder_hidden_states(
    text_encoder: PreTrainedModel,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pos_2d: torch.Tensor,
) -> list[torch.Tensor]:
    """Run the text encoder, returning the hidden states tapped at each activation layer."""
    if not _TIE_LAST_HIDDEN_STATES:  # Unsloth patch: see `_get_text_encoder_hidden_states_layerwise`.
        return _get_text_encoder_hidden_states_layerwise(text_encoder, token_ids, attention_mask, pos_2d)
    # The model was trained on the last decoder layer's output before the final norm, which `hidden_states` holds
    # only with `tie_last_hidden_states=False`; set it for this call only.
    config = text_encoder.language_model.config
    tie_last_hidden_states = getattr(config, "tie_last_hidden_states", None)
    config.tie_last_hidden_states = False
    try:
        outputs = text_encoder(
            input_ids=token_ids, attention_mask=attention_mask, position_ids=pos_2d, output_hidden_states=True
        )
    finally:
        config.tie_last_hidden_states = tie_last_hidden_states
    # hidden_states[0] is the embedding output, so layer i is at index i + 1.
    return [outputs.hidden_states[i + 1] for i in QWEN3_VL_ACTIVATION_LAYERS]


def _get_text_encoder_hidden_states_layerwise(
    text_encoder: PreTrainedModel,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pos_2d: torch.Tensor,
) -> list[torch.Tensor]:
    """Unsloth patch: the decoder layers run one by one (diffusers 0.42's Ideogram 4 text path), for transformers
    without `tie_last_hidden_states`, whose last `hidden_states` entry is the final-norm output. Taps the same pre-norm
    outputs of the same layers as the upstream call."""
    from transformers.masking_utils import create_causal_mask

    # enable_model_cpu_offload's hook onloads on forward(), which this path never calls: run its pre-forward here.
    try:
        from accelerate.hooks import CpuOffload
    except ImportError:
        CpuOffload = None
    hook = getattr(text_encoder, "_hf_hook", None)
    if CpuOffload is not None and isinstance(hook, CpuOffload):
        hook.pre_forward(text_encoder)

    language_model = text_encoder.language_model
    # A resident encoder on another card (multi-GPU placement routes only its forward()): compute there, return here.
    home = token_ids.device
    te_device = language_model.embed_tokens.weight.device
    if te_device.type not in ("cpu", "meta") and te_device != home:
        token_ids, attention_mask, pos_2d = (t.to(te_device) for t in (token_ids, attention_mask, pos_2d))
    inputs_embeds = language_model.embed_tokens(token_ids)
    position_ids_4d = pos_2d[None, ...].expand(4, pos_2d.shape[0], -1)
    text_position_ids = position_ids_4d[0]
    mrope_position_ids = position_ids_4d[1:]
    params = inspect.signature(create_causal_mask).parameters
    mask_kwargs = {
        "config": language_model.config,
        "attention_mask": attention_mask,
        "past_key_values": None,
        "position_ids": text_position_ids,
        ("inputs_embeds" if "inputs_embeds" in params else "input_embeds"): inputs_embeds,
    }
    if "cache_position" in params:
        mask_kwargs["cache_position"] = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
    causal_mask = create_causal_mask(**mask_kwargs)
    position_embeddings = language_model.rotary_emb(inputs_embeds, mrope_position_ids)

    taps = set(QWEN3_VL_ACTIVATION_LAYERS)
    deepest = max(QWEN3_VL_ACTIVATION_LAYERS)
    captured: dict[int, torch.Tensor] = {}
    hidden_states = inputs_embeds
    for layer_idx, decoder_layer in enumerate(language_model.layers):
        if layer_idx > deepest:
            break
        hidden_states = decoder_layer(
            hidden_states,
            attention_mask=causal_mask,
            position_ids=text_position_ids,
            past_key_values=None,
            position_embeddings=position_embeddings,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        if layer_idx in taps:
            captured[layer_idx] = hidden_states
    return [captured[i].to(home) for i in QWEN3_VL_ACTIVATION_LAYERS]


def _reference_position_ids(grids: list[tuple[int, int]], start_position: int) -> torch.Tensor:
    """(t, h, w) positions for reference tokens, anchored just past the text tokens.

    Reproduces Qwen-VL mRoPE over a `[vision_start, image tokens] * num_images` sequence: each reference's grid starts
    one position past the previous reference's block (the vision_start token consumes that one position), and the whole
    run is translated so the first reference lands on `start_position`.
    """
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
        next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start_position


class Ideogram46Pipeline(DiffusionPipeline, Ideogram46LoraLoaderMixin):
    r"""
    Text-to-image and image-to-image pipeline for Ideogram 4.6 dev.

    Ideogram 4.6 dev is a flow-matching model: by default it runs without classifier-free guidance, with a single
    `transformer` pass per step that consumes text-conditioned features alongside the image latents. On top of Ideogram
    4, the 4.6 transformer additionally conditions on VAE-encoded reference images (`reference_images`) packed into the
    sequence between the text tokens and the output-image tokens.

    Args:
        scheduler ([`FlowMatchEulerDiscreteScheduler`]):
            Flow-matching scheduler. The pipeline overrides the default sigma schedule with a resolution-aware
            logit-normal schedule.
        vae ([`AutoencoderKLFlux2`]):
            Variational auto-encoder used to decode latents back into images.
        text_encoder ([`PreTrainedModel`]):
            Multimodal text encoder. The pipeline consumes hidden states from a fixed set of intermediate decoder
            layers (see `QWEN3_VL_ACTIVATION_LAYERS`).
        tokenizer ([`AutoTokenizer`]):
            Tokenizer paired with `text_encoder`.
        transformer ([`Ideogram46Transformer2DModel`]):
            Flow-matching transformer.
        min_image_side (`int`, *optional*, defaults to 256):
            The shortest image side the model supports, for the output image and for each reference image.
        mu (`float`, *optional*, defaults to 1.25):
            Base mean of the logit-normal flow-matching schedule. The schedule mean is shifted by `alpha` times the log
            of the resolution ratio relative to 512x512.
        std (`float`, *optional*, defaults to 2.25):
            Standard deviation of the logit-normal flow-matching schedule.
        alpha (`float`, *optional*, defaults to 0.25):
            Strength of the resolution shift of the schedule mean (see `mu`).
        max_sequence_length (`int`, *optional*, defaults to 2048):
            Maximum number of text tokens per prompt; longer prompts raise an error.
    """

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    # Sizes the model supports, for the output image and for each reference image (the minimum side is a config).
    max_image_side = 8192
    max_image_pixels = 4096 * 4096
    max_aspect_ratio = 6.0
    _callback_tensor_inputs = ["latents"]

    def __init__(
        self,
        scheduler: FlowMatchEulerDiscreteScheduler,
        vae: AutoencoderKLFlux2,
        text_encoder: PreTrainedModel,
        tokenizer: AutoTokenizer,
        transformer: Ideogram46Transformer2DModel,
        min_image_side: int = 256,
        mu: float = 1.25,
        std: float = 2.25,
        alpha: float = 0.25,
        max_sequence_length: int = 2048,
    ) -> None:
        super().__init__()

        self.register_modules(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
        )
        self.register_to_config(
            min_image_side=min_image_side, mu=mu, std=std, alpha=alpha, max_sequence_length=max_sequence_length
        )

        self.vae_scale_factor = (
            2 ** (len(self.vae.config.block_out_channels) - 1) if getattr(self, "vae", None) is not None else 8
        )
        # Ideogram 4.6 dev patchifies the VAE output by a factor of 2 before feeding into the transformer. Reference
        # images are patchified by a coarser factor of 4 into fewer, wider latent tokens.
        self.patch_size = 2
        self.reference_patch_size = 4
        # Caps on the reference-image conditioning: total reference tokens per sample and pixels per reference image
        # (larger references are downscaled to fit).
        self.max_reference_tokens = 20480
        self.max_reference_pixels = 4096 * 4096
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * self.patch_size)

    @property
    def _ae_channels(self) -> int:
        return self.transformer.config.in_channels // self.patch_size**2

    @property
    def _reference_latent_dim(self) -> int:
        return self._ae_channels * self.reference_patch_size**2

    @property
    def _reference_pixels_per_side(self) -> int:
        """Pixels along one side covered by a single reference token."""
        return self.vae_scale_factor * self.reference_patch_size

    def _check_image_size(self, name: str, width: int, height: int) -> None:
        """Raise if a (width, height) is outside the sizes the model supports."""
        if (
            min(width, height) < self.config.min_image_side
            or max(width, height) > self.max_image_side
            or width * height > self.max_image_pixels
            or max(width, height) > self.max_aspect_ratio * min(width, height)
        ):
            raise ValueError(
                f"{name} is {width}x{height} (width x height), outside the sizes the model supports: each side from "
                f"{self.config.min_image_side} to {self.max_image_side} pixels, at most {self.max_image_pixels} pixels in "
                f"total and an aspect ratio of at most {self.max_aspect_ratio:g}:1."
            )

    def _snap_reference_size(self, size: tuple[int, int]) -> tuple[int, int]:
        """Snap a reference image's (width, height) to the reference token grid.

        Both sides become multiples of `vae_scale_factor * reference_patch_size`, covering at most
        `max_reference_pixels` in total.
        """
        pixels_per_side = self._reference_pixels_per_side
        width, height = size
        scale = min(1.0, (self.max_reference_pixels / float(width * height)) ** 0.5)
        new_width = max(pixels_per_side, int(width * scale) // pixels_per_side * pixels_per_side)
        new_height = max(pixels_per_side, int(height * scale) // pixels_per_side * pixels_per_side)
        return new_width, new_height

    def _encode_reference_image(
        self, image: PIL.Image.Image, device: torch.device
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Encode one reference image into packed reference-latent tokens plus its token grid."""
        image = image.convert("RGB")
        target_size = self._snap_reference_size(image.size)
        if target_size != image.size:
            logger.warning(
                f"Reference image {image.size} resized to {target_size}: sides must be multiples of "
                f"{self._reference_pixels_per_side} and cover at most max_reference_pixels={self.max_reference_pixels}."
            )
            image = image.resize(target_size, PIL.Image.Resampling.BICUBIC)

        pixel_values = self.image_processor.preprocess(image).to(device=device, dtype=self.vae.dtype)
        z = self.vae.encode(pixel_values).latent_dist.mode().to(torch.float32)

        # The VAE batch-norm statistics live on the packed-channel latent space (per (patch, patch, ae_channels)
        # slot), so undo the packing to tile them over the latent grid.
        ae_channels = self._ae_channels
        patch_size = self.patch_size
        bn_mean = self.vae.bn.running_mean.to(device=z.device, dtype=z.dtype)
        bn_std = torch.sqrt(self.vae.bn.running_var + self.vae.config.batch_norm_eps).to(
            device=z.device, dtype=z.dtype
        )
        shift = bn_mean.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
        scale = bn_std.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
        _, _, latent_h, latent_w = z.shape
        tiles = (1, latent_h // patch_size, latent_w // patch_size)
        z = (z - shift.repeat(tiles)) / scale.repeat(tiles)

        reference_patch_size = self.reference_patch_size
        grid_h = latent_h // reference_patch_size
        grid_w = latent_w // reference_patch_size
        z = z.view(1, ae_channels, grid_h, reference_patch_size, grid_w, reference_patch_size)
        # (patch row, patch col, channel) fastest-last, matching the packed output-image latent layout.
        z = z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, self._reference_latent_dim)
        return z, (grid_h, grid_w)

    def _encode_reference_images(
        self, images: list[PIL.Image.Image], device: torch.device
    ) -> tuple[torch.Tensor | None, list[tuple[int, int]]]:
        """Encode one sample's reference images into concatenated latent tokens plus their token grids."""
        if not images:
            return None, []

        # Checked from the snapped sizes, before paying for the VAE.
        pixels_per_side = self._reference_pixels_per_side
        sizes = [self._snap_reference_size(image.size) for image in images]
        for i, (image, (w, h)) in enumerate(zip(images, sizes)):
            original = f"{image.size[0]}x{image.size[1]}"
            self._check_image_size(f"Reference image {i} ({original} before resizing)", w, h)
        num_tokens = sum((w // pixels_per_side) * (h // pixels_per_side) for w, h in sizes)
        if num_tokens > self.max_reference_tokens:
            raise ValueError(
                f"{len(images)} reference image(s) need {num_tokens} tokens at sizes {sizes}, exceeding "
                f"max_reference_tokens={self.max_reference_tokens}."
            )

        latents = []
        grids = []
        for image in images:
            z, grid = self._encode_reference_image(image, device)
            latents.append(z)
            grids.append(grid)
        return torch.cat(latents, dim=0), grids

    @staticmethod
    def _prepare_ids(
        text_lengths: list[int],
        reference_grids: list[list[tuple[int, int]]],
        grid_h: int,
        grid_w: int,
        cond_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the packed `[left-pad][text][reference latents][image]` layout from the per-prompt text lengths,
        per-prompt reference token grids and the image grid.

        Returns `position_ids` (3-axis MRoPE), `segment_ids` (block-diagonal attention) and `indicator` (per-token
        text/reference/image/pad role).
        """
        batch_size = len(text_lengths)
        num_image_tokens = grid_h * grid_w
        total_seq_len = cond_len + num_image_tokens

        # Image position ids (t=0, h, w); offset keeps them disjoint from text and reference positions.
        h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        t_idx = torch.zeros_like(h_idx)
        image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

        position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)
        segment_ids = torch.full((batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
        indicator = torch.full((batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)

        for b, (num_text, grids) in enumerate(zip(text_lengths, reference_grids)):
            num_ref = sum(ref_h * ref_w for ref_h, ref_w in grids)

            # Layout: [pad][text tokens][reference latent tokens][image tokens]
            text_start = cond_len - num_text - num_ref
            ref_start = text_start + num_text

            text_pos = torch.arange(num_text)
            text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
            position_ids[b, text_start:ref_start] = text_pos_3d
            position_ids[b, cond_len:] = image_pos

            indicator[b, text_start:ref_start] = LLM_TOKEN_INDICATOR
            indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR

            if num_ref:
                # Reference positions continue right after this sample's text positions.
                position_ids[b, ref_start:cond_len] = _reference_position_ids(grids, start_position=num_text)
                indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR

            # Segment id 1 for the whole (text + references + image) sample; padding stays -1.
            segment_ids[b, text_start:] = 1

        return position_ids.to(device), segment_ids.to(device), indicator.to(device)

    def encode_prompt(
        self,
        prompt: str | list[str],
        reference_images: list[list[PIL.Image.Image]],
        grid_h: int,
        grid_w: int,
        max_sequence_length: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Prepare the conditioning for the packed text+reference+image sequence (one entry per prompt).

        Returns a flat tuple `(prompt_embeds, reference_latents, position_ids, segment_ids, indicator, cond_len)`,
        where `cond_len` is the length of the conditioning (text + reference) region of the packed sequence.
        """
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        batch_size = len(prompts)
        num_image_tokens = grid_h * grid_w

        # Encode each sample's reference images into packed latent tokens.
        encoded_references = [self._encode_reference_images(images, device) for images in reference_images]
        reference_lengths = [0 if latents is None else latents.shape[0] for latents, _ in encoded_references]
        reference_grids = [grids for _, grids in encoded_references]

        # Tokenize each chat-formatted prompt. For samples with reference images the reference tokens continue the
        # user turn, so the assistant generation prompt is only appended for text-only samples.
        tokenized = []
        for text_prompt, images in zip(prompts, reference_images):
            text = f"<|im_start|>user\n{text_prompt}<|im_end|>\n"
            if not images:
                text += "<|im_start|>assistant\n"
            toks = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            if toks.shape[0] > max_sequence_length:
                raise ValueError(
                    f"prompt has {toks.shape[0]} tokens, exceeds max_sequence_length={max_sequence_length}"
                )
            tokenized.append(toks)
        text_lengths = [int(toks.shape[0]) for toks in tokenized]

        # The conditioning region (text + reference tokens) is left-padded to a common length so samples with
        # differently sized references pack together.
        cond_len = max(num_text + num_ref for num_text, num_ref in zip(text_lengths, reference_lengths))

        # Left-pad the token ids to the longest prompt and feed only the text region to the encoder: the packed
        # reference and image tokens come after the text and the encoder is causal, so they never affect it.
        max_text_tokens = max(text_lengths)
        token_ids = torch.zeros(batch_size, max_text_tokens, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_text_tokens, dtype=torch.long)
        text_position_ids = torch.zeros(batch_size, max_text_tokens, dtype=torch.long)
        for b, toks in enumerate(tokenized):
            offset = max_text_tokens - text_lengths[b]
            token_ids[b, offset:] = toks
            attention_mask[b, offset:] = 1
            text_position_ids[b, offset:] = torch.arange(text_lengths[b])

        token_ids = token_ids.to(device)
        attention_mask = attention_mask.to(device)
        text_position_ids = text_position_ids.to(device)

        if is_peft_available() and any(
            isinstance(module, BaseTunerLayer) and not module.disable_adapters
            for module in self.text_encoder.modules()
        ):
            raise ValueError(
                "The text encoder has a LoRA switched on (e.g. the magic-prompt LoRA used for prompt upsampling); "
                "call `text_encoder.disable_adapters()` before encoding prompts for image generation."
            )
        # Concatenate the tapped activation-layer hidden states into per-token text features, zeroing padding.
        selected = _get_text_encoder_hidden_states(self.text_encoder, token_ids, attention_mask, text_position_ids)
        text_features = torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(batch_size, max_text_tokens, -1)
        text_features = (text_features * attention_mask.to(text_features.dtype).unsqueeze(-1)).to(torch.float32)

        position_ids, segment_ids, indicator = self._prepare_ids(
            text_lengths, reference_grids, grid_h, grid_w, cond_len, device
        )

        # Scatter the text features and reference latents into the packed sequence; image positions carry neither.
        total_seq_len = cond_len + num_image_tokens
        # Unsloth patch: no rows past the last text token; the transformer takes the shorter tensor.
        text_end = max(cond_len - num_ref for num_ref in reference_lengths)
        prompt_embeds = torch.zeros(
            batch_size, text_end, text_features.shape[-1], dtype=text_features.dtype, device=device
        )
        # A pipeline loaded without a transformer (the LoRA trainer's text-encoding pipeline) has no reference-latent
        # width; it also has no VAE, so it cannot have encoded any references to place here.
        reference_latent_dim = self._reference_latent_dim if self.transformer is not None else 0
        reference_latents = torch.zeros(
            batch_size, total_seq_len, reference_latent_dim, dtype=torch.float32, device=device
        )
        for b, (num_text, num_ref) in enumerate(zip(text_lengths, reference_lengths)):
            text_start = cond_len - num_text - num_ref
            prompt_embeds[b, text_start : text_start + num_text] = text_features[b, max_text_tokens - num_text :]
            if num_ref:
                reference_latents[b, cond_len - num_ref : cond_len] = encoded_references[b][0].to(device)

        return prompt_embeds, reference_latents, position_ids, segment_ids, indicator, cond_len

    def prepare_latents(
        self,
        batch_size: int,
        num_image_tokens: int,
        latent_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | list[torch.Generator] | None,
        latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = (batch_size, num_image_tokens, latent_dim)
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            if latents.shape != shape:
                raise ValueError(f"Unexpected latents shape, got {latents.shape}, expected {shape}")
            latents = latents.to(device=device, dtype=dtype)
        return latents

    @property
    def num_timesteps(self) -> int:
        return self._num_timesteps

    @property
    def attention_kwargs(self) -> dict[str, Any] | None:
        return self._attention_kwargs

    @property
    def interrupt(self) -> bool:
        return self._interrupt

    @property
    def guidance_scale(self) -> float:
        return self._guidance_scale

    def check_inputs(
        self,
        prompt,
        reference_images,
        height,
        width,
        snapback=False,
        callback_on_step_end_tensor_inputs=None,
    ):
        if prompt is None:
            raise ValueError("`prompt` must be provided.")
        if not isinstance(prompt, (str, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        batch_size = 1 if isinstance(prompt, str) else len(prompt)

        has_references = reference_images is not None and any(reference_images)
        if reference_images is not None:
            if len(reference_images) != batch_size:
                raise ValueError(
                    f"`reference_images` has {len(reference_images)} entries, expected one list per prompt "
                    f"({batch_size})."
                )
            for i, images in enumerate(reference_images):
                if not isinstance(images, list) or not all(isinstance(image, PIL.Image.Image) for image in images):
                    raise TypeError(f"`reference_images[{i}]` must be a list of PIL images (possibly empty).")

        if (height is None) != (width is None):
            raise ValueError("Pass both `height` and `width`, or neither.")
        if height is not None:
            if (
                height % (self.vae_scale_factor * self.patch_size) != 0
                or width % (self.vae_scale_factor * self.patch_size) != 0
            ):
                raise ValueError(
                    f"`height` ({height}) and `width` ({width}) must both be divisible by "
                    f"{self.vae_scale_factor * self.patch_size} (vae_scale_factor * patch_size)."
                )
            self._check_image_size("The output image", width, height)
        elif has_references:
            # The output takes the size of the first reference image, which every prompt must then share.
            if not all(reference_images):
                raise ValueError("`height` and `width` are required when some prompts have no reference images.")
            sizes = {images[0].size for images in reference_images}
            if len(sizes) > 1:
                raise ValueError(
                    "`height` and `width` are required when the prompts' first reference images differ in size: "
                    f"{sorted(sizes)}."
                )

        if snapback and has_references and not is_opencv_available():
            raise ImportError("Snapback needs `opencv-python`: install it, or pass `snapback=False`.")

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found "
                f"{[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: str | list[str] | None = None,
        reference_images: list[list[PIL.Image.Image]] | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 12,
        num_images_per_prompt: int = 1,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        negative_prompt: str = "",
        output_type: str = "pil",
        snapback: bool = True,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        callback_on_step_end: Callable[["Ideogram46Pipeline", int, int, dict[str, Any]], dict[str, Any]] | None = None,
        callback_on_step_end_tensor_inputs: list[str] = ["latents"],
    ) -> Ideogram46PipelineOutput | tuple:
        r"""
        Run text-to-image or reference-conditioned image generation.

        Args:
            prompt (`str` or `list[str]`):
                Prompt(s) to guide image generation.
            reference_images (`list[list[PIL.Image.Image]]`, *optional*):
                Reference images for image-conditioned generation: one list of PIL images per prompt (an empty list for
                prompts without references). Each reference is VAE-encoded and packed into the conditioning sequence
                between the text and output-image tokens. References are resized so both sides are multiples of
                `vae_scale_factor * reference_patch_size` and at most `max_reference_pixels` in total, and the packed
                reference tokens per prompt may not exceed `max_reference_tokens`. After resizing, each reference must
                have both sides between 256 and 8192 pixels and an aspect ratio of at most 6:1; smaller or more
                elongated references raise an error.
            height (`int`, *optional*):
                Output image height in pixels; must be a multiple of `vae_scale_factor * patch_size`. `height` and
                `width` must each be between 256 and 8192, cover at most 4096x4096 pixels in total and have an aspect
                ratio of at most 6:1. Pass both `height` and `width` or neither. With neither, the output is 2048x2048
                without reference images. With reference images it has the size of the first reference image, so an
                edit lines up with the image it edits: the image is generated at that size snapped to the reference
                token grid and then resized (not for `output_type="latent"`). This needs a reference image for every
                prompt, and their first reference images must share one size.
            width (`int`, *optional*):
                Output image width in pixels; must be a multiple of `vae_scale_factor * patch_size`.
            num_inference_steps (`int`, *optional*, defaults to 12):
                Number of flow-matching steps. The model is meant to be sampled in 12 steps and runs without
                classifier-free guidance, so each step is a single transformer pass. The schedule's `mu`, `std` and
                `alpha` are pipeline configs.
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                Number of images to generate per prompt.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Generator(s) used to make sampling deterministic.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noise of shape `(batch_size, num_image_tokens, latent_dim)`.
            guidance_scale (`float`, *optional*, defaults to 1.0):
                Classifier-free guidance scale. At 1.0 (the default) each step is a single conditional pass. Above 1.0
                each step adds a pass on `negative_prompt` and uses `v_neg + guidance_scale * (v - v_neg)`. The
                released model was not trained for guidance; this is for weights (e.g. a LoRA trained with caption
                dropout) that were. The `negative_prompt` pass has no reference images, so with `reference_images` it
                guides away from the unconditional (no text, no image) prediction.
            negative_prompt (`str`, *optional*, defaults to `""`):
                The prompt of the guidance's second pass, used for every image when `guidance_scale` > 1.
            output_type (`str`, *optional*, defaults to `"pil"`):
                One of `"pil"`, `"np"`, `"pt"`, or `"latent"`.
            snapback (`bool`, *optional*, defaults to `True`):
                When an output image has the size of its prompt's first reference image, restore the pixels the edit
                did not change from that reference. Needs `opencv-python`; without it, an edit with `snapback=True`
                raises before generating. Has no effect on text-to-image or on `output_type="latent"`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`~pipelines.ideogram4_6.Ideogram46PipelineOutput`].
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary passed along to the attention processor of the transformer. A `"scale"` entry
                scales the loaded LoRA weights (e.g. `{"scale": 0.7}`) when the PEFT backend is active.
            callback_on_step_end (`Callable`, *optional*):
                Callback invoked at the end of every denoising step.
            callback_on_step_end_tensor_inputs (`list[str]`, *optional*):
                Names of tensors to expose to the callback via `callback_kwargs`.

        Examples:

        Returns:
            [`~pipelines.ideogram4_6.Ideogram46PipelineOutput`] or `tuple`.
        """
        self.check_inputs(
            prompt=prompt,
            reference_images=reference_images,
            height=height,
            width=width,
            snapback=snapback,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
        )
        batch_size = 1 if isinstance(prompt, str) else len(prompt)
        if reference_images is None:
            reference_images = [[] for _ in range(batch_size)]
        else:
            reference_images = [list(images) for images in reference_images]

        output_size = None
        if height is None:
            if any(reference_images):
                output_size = reference_images[0][0].size
                width, height = self._snap_reference_size(output_size)
            else:
                height = width = 2048

        do_guidance = guidance_scale != 1.0

        device = self._execution_device
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._interrupt = False

        # 1. Image grid (drives both the packed layout and the latent shape).
        grid_h, grid_w = (
            height // (self.vae_scale_factor * self.patch_size),
            width // (self.vae_scale_factor * self.patch_size),
        )
        num_image_tokens = grid_h * grid_w

        # 2. Encode prompts and reference images into the packed conditioning (one entry per prompt).
        llm_features, reference_latents, position_ids, segment_ids, indicator, cond_len = self.encode_prompt(
            prompt=prompt,
            reference_images=reference_images,
            grid_h=grid_h,
            grid_w=grid_w,
            max_sequence_length=self.config.max_sequence_length,
            device=device,
        )

        # 3. Replicate the conditioning for num_images_per_prompt.
        llm_features = _expand_tensor_to_effective_batch(llm_features, batch_size, num_images_per_prompt)
        reference_latents = _expand_tensor_to_effective_batch(reference_latents, batch_size, num_images_per_prompt)
        position_ids = _expand_tensor_to_effective_batch(position_ids, batch_size, num_images_per_prompt)
        segment_ids = _expand_tensor_to_effective_batch(segment_ids, batch_size, num_images_per_prompt)
        indicator = _expand_tensor_to_effective_batch(indicator, batch_size, num_images_per_prompt)
        if do_guidance:
            # The negative prompt has its own conditioning length, so it runs as a separate pass, not batched.
            neg_features, neg_reference, neg_position_ids, neg_segment_ids, neg_indicator, neg_cond_len = (
                self.encode_prompt(
                    prompt=[negative_prompt] * batch_size,
                    reference_images=[[] for _ in range(batch_size)],
                    grid_h=grid_h,
                    grid_w=grid_w,
                    max_sequence_length=self.config.max_sequence_length,
                    device=device,
                )
            )
            neg_features, neg_reference, neg_position_ids, neg_segment_ids, neg_indicator = (
                _expand_tensor_to_effective_batch(x, batch_size, num_images_per_prompt).to(dtype)
                for x, dtype in (
                    (neg_features, self.transformer.dtype),
                    (neg_reference, self.transformer.dtype),
                    (neg_position_ids, neg_position_ids.dtype),
                    (neg_segment_ids, neg_segment_ids.dtype),
                    (neg_indicator, neg_indicator.dtype),
                )
            )

        # 4. Set up the resolution-aware logit-normal schedule on the scheduler.
        schedule_mu = _resolution_aware_mu(height=height, width=width, base_mu=self.config.mu, alpha=self.config.alpha)
        sigmas = _logit_normal_sigmas(num_inference_steps, schedule_mu, std=self.config.std, device=device)
        self.scheduler.set_timesteps(sigmas=sigmas.tolist(), device=device)
        timesteps = self.scheduler.timesteps
        self._num_timesteps = len(timesteps)

        # 5. Prepare latents in the packed (B, num_image_tokens, latent_dim) layout.
        latent_dim = self.transformer.config.in_channels
        latents = self.prepare_latents(
            batch_size=batch_size * num_images_per_prompt,
            num_image_tokens=num_image_tokens,
            latent_dim=latent_dim,
            dtype=torch.float32,
            device=device,
            generator=generator,
            latents=latents,
        )

        # 6. Padding for the conditioning (text + reference) region of the packed sequence (image latents are appended
        # after it).
        cond_z_padding = torch.zeros(
            batch_size * num_images_per_prompt,
            cond_len,
            latent_dim,
            dtype=torch.float32,
            device=device,
        )

        # The transformer runs in its loaded compute dtype; cast the (otherwise float32) conditioning to match.
        # `latents` stay float32 for scheduler precision and are cast per-step at the transformer call below.
        llm_features = llm_features.to(self.transformer.dtype)
        reference_latents = reference_latents.to(self.transformer.dtype)

        # 7. Denoising loop. The scheduler stores `num_train_timesteps`-scaled timesteps; convert back to model time.
        num_train_timesteps = self.scheduler.config.num_train_timesteps
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                # Map sigma-domain timestep to model time `t` in [0, 1] (0 = noise, 1 = clean data).
                t_model = 1.0 - (t.float() / num_train_timesteps)
                t_model = t_model.expand(batch_size * num_images_per_prompt).to(self.transformer.dtype)

                packed_latents = torch.cat([cond_z_padding, latents], dim=1).to(self.transformer.dtype)
                model_out = self.transformer(
                    hidden_states=packed_latents,
                    timestep=t_model,
                    encoder_hidden_states=llm_features,
                    reference_hidden_states=reference_latents,
                    position_ids=position_ids,
                    segment_ids=segment_ids,
                    indicator=indicator,
                    attention_kwargs=self.attention_kwargs,
                    return_dict=False,
                )[0]
                # The scheduler steps in float32 for precision; the transformer returns its compute dtype, so cast the
                # predicted velocity up here.
                v = model_out[:, cond_len:].to(torch.float32)
                if do_guidance:
                    neg_padding = latents.new_zeros(latents.shape[0], neg_cond_len, latent_dim)
                    neg_packed = torch.cat([neg_padding, latents], dim=1)
                    neg_out = self.transformer(
                        hidden_states=neg_packed.to(self.transformer.dtype),
                        timestep=t_model,
                        encoder_hidden_states=neg_features,
                        reference_hidden_states=neg_reference,
                        position_ids=neg_position_ids,
                        segment_ids=neg_segment_ids,
                        indicator=neg_indicator,
                        attention_kwargs=self.attention_kwargs,
                        return_dict=False,
                    )[0]
                    v_neg = neg_out[:, neg_cond_len:].to(torch.float32)
                    v = v_neg + self.guidance_scale * (v - v_neg)

                latents = self.scheduler.step(-v, t, latents, return_dict=False)[0]

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)

                progress_bar.update()

        # 8. Decode: unpatch the latents, denormalize with the VAE batch-norm stats, and decode through the VAE.
        if output_type == "latent":
            image = latents
        else:
            z = latents
            # VAE bn stores per-channel statistics on the packed-channel latent space (ae_channels * patch ** 2).
            bn_mean = self.vae.bn.running_mean.view(1, 1, -1).to(device=z.device, dtype=z.dtype)
            bn_std = torch.sqrt(self.vae.bn.running_var + self.vae.config.batch_norm_eps).view(1, 1, -1)
            bn_std = bn_std.to(device=z.device, dtype=z.dtype)
            z = z * bn_std + bn_mean

            patch = self.patch_size
            ae_channels = z.shape[-1] // (patch * patch)
            z = z.view(batch_size * num_images_per_prompt, grid_h, grid_w, patch, patch, ae_channels)
            z = z.permute(0, 5, 1, 3, 2, 4).contiguous()
            z = z.view(batch_size * num_images_per_prompt, ae_channels, grid_h * patch, grid_w * patch)

            decoded = self.vae.decode(z.to(self.vae.dtype), return_dict=False)[0].float()
            if output_size is not None and output_size != (width, height):
                decoded = _resize_to_output_size(self.image_processor, decoded, output_size)
            if snapback:
                image = postprocess_with_snapback(
                    self.image_processor, decoded, reference_images, num_images_per_prompt, output_type
                )
            else:
                image = self.image_processor.postprocess(decoded, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)
        return Ideogram46PipelineOutput(images=image)
