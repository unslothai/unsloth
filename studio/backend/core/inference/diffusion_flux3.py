# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 pipeline facade over Modular Diffusers blocks."""

from __future__ import annotations

import contextvars
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger

from . import diffusion_cond_blocks as cond_blocks
from .diffusion_flux3_redraw import Flux3Redraw, bridge_schedule, redraw_scope
from .stop_pacing import StopRequested, quiet_modular_stop

logger = get_logger(__name__)

FLUX3_KLEIN_FAMILY_NAME = "flux.3-klein"
FLUX3_KLEIN_BASE_FAMILY_NAME = "flux.3-klein-base"
FLUX3_FAMILY_NAMES = (FLUX3_KLEIN_FAMILY_NAME, FLUX3_KLEIN_BASE_FAMILY_NAME)

# Every FLUX.3 load needs this diffusers class; it is absent while diffusers support is unreleased.
FLUX3_TRANSFORMER_CLASS = "Flux3Transformer2DModel"
FLUX3_DISTILLED_BLOCKS = "Flux3DistilledAutoBlocks"
FLUX3_BASE_BLOCKS = "Flux3AutoBlocks"
# The tokenizer / processor files live in text_encoder/.
FLUX3_COMPONENTS = ("text_encoder", "transformer", "vae")
FLUX3_INDEX = "modular_model_index.json"
# Exactly the components a load reads; the manifest may also list a prompt upsampler that is never loaded.
FLUX3_COMPONENT_FOLDERS = {
    "text_encoder": ("text_encoder", "transformers", "Qwen3VLForConditionalGeneration"),
    "tokenizer": ("text_encoder", "transformers", "Qwen3VLProcessor"),
    "transformer": ("transformer", "diffusers", "Flux3Transformer2DModel"),
    "vae": ("vae", "diffusers", "AutoencoderKLFlux2"),
}


# Dropped: it needs a ~19 GB upsampler Studio never loads (huggingface/diffusers#15058).
FLUX3_PROMPT_UPSAMPLER_STEP = "prompt_upsampler"


# A diffusers build whose text helper takes other args keeps its own text step.
FLUX3_TEXT_STEP = "text_encoder"
_TEXT_HELPER = "_get_qwen3_vl_prompt_embeds"
_TEXT_HELPER_ARGS = frozenset(
    {
        "text_encoder",
        "tokenizer",
        "prompt",
        "device",
        "max_sequence_length",
        "pad_multiple",
        "hidden_states_layers",
    }
)
_TEXT_LAYERS_INPUT = "text_encoder_out_layers"


def _text_step(mp: Any) -> tuple[Any, Any]:
    import inspect

    sub_blocks = getattr(getattr(mp, "_blocks", None), "sub_blocks", None)
    step = sub_blocks.get(FLUX3_TEXT_STEP) if sub_blocks is not None else None
    helper = getattr(type(step), _TEXT_HELPER, None) if step is not None else None
    if not callable(helper):
        return None, None
    try:
        if not _TEXT_HELPER_ARGS <= set(inspect.signature(helper).parameters):
            return None, None
    except (TypeError, ValueError):
        return None, None
    return step, helper


class _Flux3RowsMismatch(Exception):
    """Batched text step did not match the rows: run them one by one."""


_ROW_TEXT = contextvars.ContextVar("unsloth_flux3_row_text", default = None)


class _RowText:
    """Text call 1 takes ``positive``, call 2 (unconditional branch) ``negative``."""

    __slots__ = ("positive", "negative", "encoded", "args", "calls", "references", "processed")

    def __init__(
        self,
        positive: list,
        negative: Optional[list],
        encoded: dict,
        args: tuple,
        references: Optional[list] = None,
    ) -> None:
        self.positive = positive
        self.negative = negative
        self.encoded = encoded
        self.args = args
        self.calls = 0
        # None: references shared by every row
        self.references = references
        self.processed = 0


def _row_text_embeds(owner: Any, rows: _RowText, a: dict) -> Any:
    import torch

    which = rows.calls
    rows.calls += 1
    if which == 0:
        prompts = rows.positive
        expected = prompts[0]
    elif which == 1 and rows.negative is not None:
        prompts = rows.negative
        expected = prompts[0] or ""
    else:
        raise _Flux3RowsMismatch(f"text step call {which + 1} has no rows")
    if a["prompt"] != expected:
        raise _Flux3RowsMismatch("the text step encoded a prompt that is not the batch's first row")
    args = (int(a["max_sequence_length"]), int(a["pad_multiple"]), tuple(a["hidden_states_layers"]))
    cache = rows.encoded if args == rows.args else {}
    distinct: dict = {}
    for prompt in prompts:
        key = prompt or ""
        if key not in distinct:
            embeds = cache.get(key)
            if embeds is None:
                embeds = owner.encode_prompt(
                    prompt = key,
                    max_sequence_length = args[0],
                    device = a["device"],
                    pad_multiple = args[1],
                    hidden_states_layers = args[2],
                )
            distinct[key] = embeds
    tensors = [distinct[prompt or ""] for prompt in prompts]
    if any(t.ndim != 3 or t.shape[0] != 1 or t.shape[1:] != tensors[0].shape[1:] for t in tensors):
        raise _Flux3RowsMismatch("rows encode to different text windows")
    return torch.cat(tensors, dim = 0)


def _text_defaults(step: Any, pad_multiple: Optional[int], hidden_states_layers: Any) -> tuple:
    if pad_multiple is None:
        pad_multiple = step.pad_multiple
    if hidden_states_layers is None:
        hidden_states_layers = next(
            (p.default for p in step.inputs if getattr(p, "name", None) == _TEXT_LAYERS_INPUT),
            None,
        )
        if hidden_states_layers is None:
            raise RuntimeError("this diffusers build's FLUX.3 text step names no default layers")
    return int(pad_multiple), tuple(hidden_states_layers)


def _bridge_text_step(pipe: Any, mp: Any) -> bool:
    """Bridge the text step only for this pipe's own encoder and tokenizer; foreign ones run the stock helper."""
    import inspect
    import weakref

    step, helper = _text_step(mp)
    if step is None:
        return False
    signature = inspect.signature(helper)
    owner_ref = weakref.ref(pipe)

    def bridged(*args: Any, **kwargs: Any) -> Any:
        owner = owner_ref()
        try:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
        except TypeError:
            return helper(*args, **kwargs)
        a = bound.arguments
        rows = _ROW_TEXT.get()
        if (
            owner is None
            or a["text_encoder"] is not getattr(owner, "text_encoder", None)
            or a["tokenizer"] is not getattr(owner, "tokenizer", None)
        ):
            if rows is not None:
                raise _Flux3RowsMismatch("a foreign text encoder cannot encode the batch's rows")
            return helper(*args, **kwargs)
        if rows is not None:
            return _row_text_embeds(owner, rows, a)
        return owner.encode_prompt(
            prompt = a["prompt"],
            max_sequence_length = a["max_sequence_length"],
            device = a["device"],
            pad_multiple = a["pad_multiple"],
            hidden_states_layers = a["hidden_states_layers"],
        )

    bridged._unsloth_row_bridge = True
    setattr(step, _TEXT_HELPER, bridged)
    return True


_FITTED = "_unsloth_fitted_reference"


def _preprocess_reference(own: Any, target: Any, image: Any, *args: Any, **kwargs: Any) -> Any:
    """diffusers shrinks each of several references under 1 MP: that would move a fitted one off the output's grid."""
    if kwargs.get("resize_mode") == "crop" and getattr(image, _FITTED, False):
        out = own(target, image, *args, **{**kwargs, "resize_mode": "fill"})
        return out[0], {"reference_crop": None}
    return own(target, image, *args, **kwargs)


def _bridge_reference_preprocess(mp: Any) -> bool:
    import weakref

    processor = getattr(mp, "image_processor", None)
    original = getattr(processor, "preprocess", None)
    if processor is None or not callable(original):
        return False
    if getattr(original, "_unsloth_row_bridge", False):
        return True
    processor_ref = weakref.ref(processor)
    own = type(processor).preprocess

    def bridged(image: Any, *args: Any, **kwargs: Any) -> Any:
        import torch

        rows = _ROW_TEXT.get()
        target = processor_ref()
        if rows is None or rows.references is None or target is None:
            return _preprocess_reference(own, target, image, *args, **kwargs)
        index = rows.processed
        rows.processed += 1
        if index >= len(rows.references[0]) or image is not rows.references[0][index]:
            raise _Flux3RowsMismatch(
                "the image step preprocessed a reference that is not the first row's"
            )
        outs = [
            _preprocess_reference(own, target, refs[index], *args, **kwargs)
            for refs in rows.references
        ]
        tensors = [out[0] for out in outs]
        if any(t.shape != tensors[0].shape for t in tensors) or any(
            o[1] != outs[0][1] for o in outs
        ):
            raise _Flux3RowsMismatch("rows' references preprocess to different canvases")
        return torch.cat(tensors, dim = 0), outs[0][1]

    bridged._unsloth_row_bridge = True
    processor.preprocess = bridged
    return True


REFERENCE_REUSE_ENV = "UNSLOTH_DIFFUSION_FLUX3_REFERENCE_REUSE"
FLUX3_VAE_ENCODE_STEP = ("vae_encoder", "image_conditioning", "encode")
_REFERENCE_LATENTS = contextvars.ContextVar("unsloth_flux3_reference_latents", default = None)
_REFERENCE_ENTRIES = 4
REFERENCE_STATS = {"hits": 0, "misses": 0, "bypassed": 0}


def reference_reuse_disabled() -> bool:
    import os
    return (os.environ.get(REFERENCE_REUSE_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


class _ReferenceLatents:
    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: list = []

    def get(self, key: tuple, images: list) -> Optional[list]:
        import torch
        for k, pixels, latents in self.entries:
            if (
                k == key
                and len(pixels) == len(images)
                and all(
                    p.shape == i.shape
                    and p.dtype == i.dtype
                    and p.device == i.device
                    and torch.equal(p, i)
                    for p, i in zip(pixels, images)
                )
            ):
                return latents
        return None

    def put(self, key: tuple, images: list, latents: list) -> None:
        self.entries.append(
            (
                key,
                [image.detach().clone() for image in images],
                [latent.detach().clone() for latent in latents],
            )
        )
        del self.entries[:-_REFERENCE_ENTRIES]


def open_reference_scope() -> Any:
    if _REFERENCE_LATENTS.get() is not None or reference_reuse_disabled():
        return None
    return _REFERENCE_LATENTS.set(_ReferenceLatents())


def close_reference_scope(token: Any) -> None:
    if token is not None:
        _REFERENCE_LATENTS.reset(token)


def flux3_reference_scope():
    import contextlib

    @contextlib.contextmanager
    def _scope():
        token = open_reference_scope()
        try:
            yield
        finally:
            close_reference_scope(token)

    return _scope()


def _reference_vae_key(components: Any) -> Optional[tuple]:
    """What the encode's output depends on besides the pixels; None when unreadable (never reused)."""
    import torch

    from .diffusion_reference_cache import _vae_key

    vae = getattr(components, "vae", None)
    if vae is None:
        return None
    try:
        device = torch.device(components._execution_device)
        key = _vae_key(vae, torch.empty(0, device = device), None)
    except Exception:  # noqa: BLE001
        return None
    if key is None:
        return None
    return (key, str(device), str(getattr(vae, "dtype", None)))


def _reusing_encode_step(stock: type) -> type:
    class _ReusingVaeEncoderStep(stock):
        _unsloth_reference_reuse = True

        def __call__(self, components: Any, state: Any) -> Any:
            import torch

            cache = _REFERENCE_LATENTS.get()
            if cache is None or reference_reuse_disabled():
                return super().__call__(components, state)
            images = state.get("condition_images")
            key = _reference_vae_key(components)
            if (
                key is None
                or not isinstance(images, (list, tuple))
                or not images
                or not all(isinstance(image, torch.Tensor) for image in images)
            ):
                REFERENCE_STATS["bypassed"] += 1
                return super().__call__(components, state)
            hit = cache.get(key, list(images))
            if hit is not None:
                REFERENCE_STATS["hits"] += 1
                block_state = self.get_block_state(state)
                with torch.no_grad():
                    block_state.image_cond_latents = [latent.clone() for latent in hit]
                self.set_block_state(state, block_state)
                return components, state
            REFERENCE_STATS["misses"] += 1
            components, state = super().__call__(components, state)
            latents = state.get("image_cond_latents")
            if isinstance(latents, list) and all(isinstance(t, torch.Tensor) for t in latents):
                cache.put(key, list(images), latents)
            return components, state

    _ReusingVaeEncoderStep.__name__ = stock.__name__
    _ReusingVaeEncoderStep.__qualname__ = stock.__qualname__
    return _ReusingVaeEncoderStep


def _bridge_reference_encode(mp: Any) -> bool:
    """Bridge only a deterministic encode (posterior mode, no generator); anything else stays stock."""
    import inspect

    step = getattr(mp, "_blocks", None)
    for name in FLUX3_VAE_ENCODE_STEP:
        sub_blocks = getattr(step, "sub_blocks", None)
        step = sub_blocks.get(name) if sub_blocks is not None else None
        if step is None:
            return False
    if getattr(step, "_unsloth_reference_reuse", False):
        return True
    stock = type(step)
    try:
        inputs = {param.name for param in step.inputs}
        outputs = {param.name for param in step.intermediate_outputs}
        source = inspect.getsource(inspect.unwrap(stock.__call__))
    except Exception:  # noqa: BLE001
        return False
    if (
        inputs != {"condition_images"}
        or outputs != {"image_cond_latents"}
        or "latent_dist.mode()" not in source
        or "generator" in source
        or ".sample(" in source
    ):
        return False
    step.__class__ = _reusing_encode_step(stock)
    return True


def flux3_blocks(blocks_class_name: str) -> Any:
    import diffusers

    blocks = getattr(diffusers, blocks_class_name)()
    sub_blocks = getattr(blocks, "sub_blocks", None)
    if sub_blocks is not None and FLUX3_PROMPT_UPSAMPLER_STEP in sub_blocks:
        sub_blocks.pop(FLUX3_PROMPT_UPSAMPLER_STEP)
    return blocks


# BFL's ``alpha`` (src/flux3/pipeline.py); diffusers 0.42.1's block graph still uses 6.93.
FLUX3_REFERENCE_SHIFT = 16.0


def flux3_reference_scheduler(scheduler: Any) -> Any:
    """``scheduler`` at BFL's reference shift; unchanged if already there or without a static ``shift``."""
    config = getattr(scheduler, "config", None)
    try:
        current = config.get("shift") if config is not None else None
        if current is None or float(current) == FLUX3_REFERENCE_SHIFT:
            return scheduler
        if config.get("use_dynamic_shifting", False):
            return scheduler
    except (AttributeError, TypeError, ValueError):
        return scheduler
    return type(scheduler).from_config(config, shift = FLUX3_REFERENCE_SHIFT)


def is_flux3_family(fam: Any) -> bool:
    return getattr(fam, "name", None) in FLUX3_FAMILY_NAMES


def flux3_available() -> bool:
    try:
        import diffusers
        return all(
            hasattr(diffusers, name)
            for name in (FLUX3_TRANSFORMER_CLASS, FLUX3_DISTILLED_BLOCKS, FLUX3_BASE_BLOCKS)
        )
    except Exception:  # noqa: BLE001 -- unimportable diffusers cannot build it either
        return False


def _live_cache_dir() -> str:
    from utils.hf_cache_settings import active_hf_hub_cache
    return active_hf_hub_cache()


def _read_index(
    repo_id: str,
    hf_token: Optional[str],
    local_files_only: bool,
    revision: Optional[str] = None,
) -> dict:
    try:
        root = Path(repo_id).expanduser()
        if root.is_dir():
            path = root / FLUX3_INDEX
            if not path.is_file():
                raise FileNotFoundError(f"{FLUX3_INDEX} not found in local model dir {repo_id}")
            payload = json.loads(path.read_text(encoding = "utf-8-sig"))
            return payload if isinstance(payload, dict) else {}
    except OSError:
        pass
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id,
        FLUX3_INDEX,
        token = hf_token or None,
        local_files_only = local_files_only,
        cache_dir = _live_cache_dir(),
        **({"revision": revision} if revision else {}),
    )
    payload = json.loads(Path(path).read_text(encoding = "utf-8-sig"))
    return payload if isinstance(payload, dict) else {}


FLUX3_FAMILY_BLOCKS = {
    FLUX3_KLEIN_FAMILY_NAME: FLUX3_DISTILLED_BLOCKS,
    FLUX3_KLEIN_BASE_FAMILY_NAME: FLUX3_BASE_BLOCKS,
}
_BLOCKS_FAMILY = {blocks: family for family, blocks in FLUX3_FAMILY_BLOCKS.items()}
# Either ``_class_name`` or ``_blocks_class_name`` identifies the variant.
_PIPELINE_FAMILY = {
    "Flux3DistilledModularPipeline": FLUX3_KLEIN_FAMILY_NAME,
    "Flux3ModularPipeline": FLUX3_KLEIN_BASE_FAMILY_NAME,
}


def flux3_index_family(index: Optional[dict]) -> Optional[str]:
    if not isinstance(index, dict):
        return None
    blocks = index.get("_blocks_class_name")
    if isinstance(blocks, str) and blocks in _BLOCKS_FAMILY:
        return _BLOCKS_FAMILY[blocks]
    name = index.get("_class_name")
    return _PIPELINE_FAMILY.get(name) if isinstance(name, str) else None


def flux3_family_blocks_mismatch(
    family_name: Optional[str], declared: Optional[str], source: str
) -> Optional[str]:
    """Why ``source`` cannot load as ``family_name``; ``declared`` is a family or block class name."""
    declared = _BLOCKS_FAMILY.get(declared, declared) if declared else None
    if (
        family_name not in FLUX3_FAMILY_BLOCKS
        or declared not in FLUX3_FAMILY_BLOCKS
        or declared == family_name
    ):
        return None
    what = "distilled FLUX.3 Klein" if declared == FLUX3_KLEIN_FAMILY_NAME else "FLUX.3 Klein base"
    return (
        f"'{source}' is the {what} pipeline, but it was loaded as {family_name}. Load it with family {declared} "
        "(or leave the family on auto)."
    )


def flux3_blocks_class(index: dict, transformer: Any = None) -> str:
    """The loaded denoiser decides first, whatever repo gave the companions; else the index names it."""
    flow_map = None
    if transformer is not None:
        if hasattr(transformer, "target_timestep_embedder"):
            flow_map = getattr(transformer, "target_timestep_embedder") is not None
        else:
            flow_map = getattr(getattr(transformer, "config", None), "flow_map", None)
    if flow_map is not None:
        return FLUX3_DISTILLED_BLOCKS if flow_map else FLUX3_BASE_BLOCKS
    named = index.get("_blocks_class_name") if isinstance(index, dict) else None
    if named in (FLUX3_DISTILLED_BLOCKS, FLUX3_BASE_BLOCKS):
        return named
    return FLUX3_DISTILLED_BLOCKS


@dataclass
class Flux3PipelineOutput:
    images: list


class _Flux3Interrupted(Exception):
    """Raised out of the denoise loop when the step callback set ``_interrupt``."""


# ComfyUI ``ReferenceMultiLatent`` and BFL's multi-reference area; diffusers alone allows larger.
REFERENCE_AREA = 1024 * 1024


def resize_reference(image: Any) -> Any:
    """ComfyUI's rounding: ``round(side * sqrt(area / (w * h)))``, Lanczos."""
    import math

    from PIL import Image

    width, height = image.size
    scale = math.sqrt(REFERENCE_AREA / float(max(1, width * height)))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if size == (width, height):
        return image
    return image.resize(size, Image.LANCZOS)


# Token grid: 8 px VAE x 2x2 packing.
REFERENCE_GRID = 16


def crop_reference_to_grid(image: Any) -> Any:
    """The blocks' single-reference step would reflect-pad off-grid sides, shifting the token grid."""
    width, height = image.size
    keep_w = width // REFERENCE_GRID * REFERENCE_GRID or width
    keep_h = height // REFERENCE_GRID * REFERENCE_GRID or height
    if (keep_w, keep_h) == (width, height):
        return image
    left, top = (width - keep_w) // 2, (height - keep_h) // 2
    return image.crop((left, top, left + keep_w, top + keep_h))


def prepare_reference(image: Any) -> Any:
    return crop_reference_to_grid(resize_reference(image))


REFERENCE_MATCH_ENV = "UNSLOTH_DIFFUSION_FLUX3_REFERENCE_MATCH"


def reference_match_disabled() -> bool:
    import os
    return (os.environ.get(REFERENCE_MATCH_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def reference_matches(source: tuple, width: Optional[int], height: Optional[int]) -> bool:
    from .diffusion_conditioning import off_by_rounding

    if not width or not height or not all(source) or reference_match_disabled():
        return False
    if width % REFERENCE_GRID or height % REFERENCE_GRID:
        return False
    return off_by_rounding(source, int(width), int(height), REFERENCE_GRID)


def match_reference(image: Any, width: Optional[int], height: Optional[int]) -> Any:
    """Fits a reference of the output's shape onto its grid, as BFL and diffusers size the output from it."""
    from PIL import Image

    if not reference_matches(image.size, width, height):
        return prepare_reference(image)
    source_w, source_h = image.size
    width, height = int(width), int(height)
    if (source_w, source_h) == (width, height):
        image = image.copy()
    else:
        fit = max(width / source_w, height / source_h)
        size = (max(width, round(source_w * fit)), max(height, round(source_h * fit)))
        left, top = (size[0] - width) // 2, (size[1] - height) // 2
        image = image.resize(size, Image.LANCZOS).crop((left, top, left + width, top + height))
    setattr(image, _FITTED, True)
    return image


def prepare_references(images: list, width: Optional[int], height: Optional[int]) -> list:
    return [
        match_reference(image, width, height) if index == 0 else prepare_reference(image)
        for index, image in enumerate(images)
    ]


def reference_noise(seed: int, height: int, width: int):
    """BFL draws (h * w, 128) row-major on a CPU generator and rounds to bf16; the layout must match its seeds."""
    import torch

    h, w = height // 16, width // 16
    tokens = torch.randn((h * w, 128), generator = torch.Generator().manual_seed(int(seed)))
    return tokens.to(torch.bfloat16).reshape(h, w, 128).permute(2, 0, 1)[None].contiguous()


def _generator_seed(generator: Any) -> Optional[int]:
    initial_seed = getattr(generator, "initial_seed", None)
    if not callable(initial_seed):
        return None
    try:
        return int(initial_seed())
    except Exception:  # noqa: BLE001 -- a generator without a readable seed keeps diffusers' draw
        return None


_PIPELINE_CLASS: Optional[type] = None


def flux3_pipeline_class() -> type:
    """Built on first use so importing this module never imports diffusers."""
    global _PIPELINE_CLASS
    if _PIPELINE_CLASS is None:
        from diffusers import DiffusionPipeline

        # The FLUX.3 LoRA loader acts on self.transformer, the same module the blocks run.
        try:
            from diffusers.loaders import Flux3LoraLoaderMixin as lora
        except ImportError:
            lora = None
        bases = (
            (_Flux3KleinPipelineMixin,)
            + ((lora,) if lora is not None else ())
            + (DiffusionPipeline,)
        )
        _PIPELINE_CLASS = type("Flux3KleinPipeline", bases, {})
    return _PIPELINE_CLASS


def _guider_runs_both(mp: Any) -> bool:
    """A guidance interval answers False: mixed steps would change the CUDA graph key."""
    guider = getattr(mp, "guider", None)
    if guider is None or int(getattr(guider, "num_conditions", 1)) <= 1:
        return False
    config = getattr(guider, "config", None)
    try:
        start = float(getattr(config, "start", 0.0) or 0.0)
        stop = float(
            getattr(config, "stop", 1.0) if getattr(config, "stop", None) is not None else 1.0
        )
    except (TypeError, ValueError):
        return False
    return start <= 0.0 and stop >= 1.0


def _reset_guider_step(mp: Any) -> None:
    """diffusers keeps the last call's step, which could make the next text step skip the negative embeddings."""
    guider = getattr(mp, "guider", None)
    if guider is None:
        return
    guider._step = 0
    guider._num_inference_steps = None
    guider._timestep = None


class _Flux3KleinPipelineMixin:
    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _optional_components: list = []
    _callback_tensor_inputs = ["latents"]

    def __init__(
        self,
        transformer,
        vae,
        text_encoder,
        tokenizer,
        scheduler,
        blocks_class_name: str = FLUX3_DISTILLED_BLOCKS,
    ):
        super().__init__()
        self.register_modules(
            transformer = transformer,
            vae = vae,
            text_encoder = text_encoder,
            tokenizer = tokenizer,
            scheduler = scheduler,
        )
        self.register_to_config(blocks_class_name = blocks_class_name)
        self._modular = None
        self._interrupt = False

    @property
    def is_distilled(self) -> bool:
        return self.config.blocks_class_name == FLUX3_DISTILLED_BLOCKS

    @property
    def interrupt(self) -> bool:
        return self._interrupt

    def modular_pipeline(self):
        import diffusers

        if self._modular is None:
            quiet_modular_stop(_Flux3Interrupted)
            self._modular = flux3_blocks(self.config.blocks_class_name).init_pipeline()
            _bridge_text_step(self, self._modular)
            _bridge_reference_preprocess(self._modular)
            _bridge_reference_encode(self._modular)
            bridge_schedule(self._modular)
        mp = self._modular
        updates = {}
        for name in ("transformer", "vae", "text_encoder", "tokenizer", "scheduler"):
            current = getattr(self, name, None)
            if current is not None and getattr(mp, name, None) is not current:
                updates[name] = current
        if updates:
            mp.update_components(**updates)
        return mp

    def encode_prompt(
        self,
        prompt: str,
        max_sequence_length: int = 8192,
        device: Any = None,
        pad_multiple: Optional[int] = None,
        hidden_states_layers: Any = None,
    ):
        """``None`` takes the text step's defaults."""
        import torch

        step, helper = _text_step(self.modular_pipeline())
        if step is None:
            raise RuntimeError("this diffusers build's FLUX.3 text step has no known prompt helper")
        pad_multiple, layers = _text_defaults(step, pad_multiple, hidden_states_layers)
        from .diffusion_te_select import run_selected

        def call() -> Any:
            return helper(
                text_encoder = self.text_encoder,
                tokenizer = self.tokenizer,
                prompt = prompt,
                device = device,
                max_sequence_length = int(max_sequence_length),
                pad_multiple = int(pad_multiple),
                hidden_states_layers = layers,
            )

        with torch.no_grad():
            return run_selected(self.text_encoder, layers, call)

    def _set_guidance(
        self,
        mp,
        guidance_scale: Optional[float],
        guidance_stop: Optional[float] = None,
    ) -> None:
        """``guidance_stop`` < 1 drops the unconditional branch for the steps from that fraction on."""
        from .diffusion_cfg_batch import set_guided_step_probe

        guider = getattr(mp, "guider", None)
        stop = 1.0 if guidance_stop is None else float(guidance_stop)
        # CFG batching: the steps past the stop run one branch by design, not a missed second branch
        set_guided_step_probe(
            self,
            None if guider is None or stop >= 1.0 else (lambda: mp.guider.num_conditions > 1),
        )
        if guider is None:
            return
        current = getattr(guider.config, "guidance_scale", None)
        # No scale keeps the guider's own, but never an interval a previous Fast CFG render left on it.
        scale = guidance_scale if guidance_scale is not None else current
        if scale is not None and (
            current is None
            or float(current) != float(scale)
            or float(getattr(guider.config, "stop", 1.0)) != stop
        ):
            from diffusers import ClassifierFreeGuidance
            mp.update_components(
                guider = ClassifierFreeGuidance(guidance_scale = float(scale), stop = stop)
            )
        _reset_guider_step(mp)

    def __call__(
        self,
        prompt = None,
        image = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 16,
        guidance_scale: Optional[float] = None,
        negative_prompt: Optional[str] = None,
        num_images_per_prompt: int = 1,
        generator = None,
        latents = None,
        max_sequence_length: int = 8192,
        output_type: str = "pil",
        return_dict: bool = True,
        callback_on_step_end: Optional[Callable] = None,
        callback_on_step_end_tensor_inputs = ("latents",),
        guidance_stop: Optional[float] = None,
        row_images: Optional[list] = None,
        strength: Optional[float] = None,
        mask_image = None,
        padding_mask_crop: Optional[int] = None,
        upscaling: bool = False,
        extending: bool = False,
    ):
        """``row_images``: per-image references, instead of shared ``image``. With ``strength``, ``image`` is
        the picture to redraw (inside ``mask_image``, when given), not a reference."""
        self._interrupt = False
        mp = self.modular_pipeline()
        redraw = None
        if strength is not None:
            redraw = Flux3Redraw(
                image,
                strength = strength,
                mask = mask_image,
                upscaling = upscaling,
                extending = extending,
                padding = padding_mask_crop,
            )
            if not bridge_schedule(mp):
                raise RuntimeError(
                    "this diffusers build's FLUX.3 blocks cannot start from a picture"
                )
            image = redraw.reference()
            width, height = redraw.image.size
        if row_images is not None and image is not None:
            raise ValueError(
                "Pass either image (shared references) or row_images (per image), not both."
            )
        if guidance_stop is not None and not 0.0 < float(guidance_stop) <= 1.0:
            raise ValueError("guidance_stop must be in (0, 1].")
        self._set_guidance(mp, guidance_scale, None if self.is_distilled else guidance_stop)

        prompts = prompt if isinstance(prompt, (list, tuple)) else [prompt]
        if any(not isinstance(p, str) for p in prompts):
            raise ValueError("FLUX.3 takes a text prompt (str) per image.")
        if redraw is not None:
            prompts = redraw.prompts(prompts)
        generators = generator if isinstance(generator, (list, tuple)) else None
        negatives = list(negative_prompt) if isinstance(negative_prompt, (list, tuple)) else None
        if len(prompts) > 1 or generators is not None:
            count = max(len(prompts), len(generators or ()))
            if len(prompts) == 1:
                prompts = prompts * count
            if generators is not None and len(generators) != count:
                raise ValueError(
                    f"Got {len(generators)} generators for {count} images; pass one per image."
                )
            if negatives is not None and len(negatives) not in (1, count):
                raise ValueError(
                    f"Got {len(negatives)} negative prompts for {count} images; pass one, or one per image."
                )
            calls = [
                (prompts[i], generators[i] if generators is not None else generator, 1)
                for i in range(count)
            ]
        else:
            calls = [(prompts[0], generator, int(num_images_per_prompt or 1))]
        if row_images is not None and (
            len(row_images) != len(calls) or any(per != 1 for _, _, per in calls)
        ):
            raise ValueError(
                f"Got {len(row_images)} per-image references for {len(calls)} images; pass one entry per image."
            )
        row_refs = (
            [
                prepare_references(
                    list(refs) if isinstance(refs, (list, tuple)) else [refs], width, height
                )
                for refs in row_images
            ]
            if row_images is not None
            else None
        )

        def call_kwargs(call_index: int) -> dict:
            one_prompt, one_generator, per_prompt = calls[call_index]
            kwargs: dict[str, Any] = {
                "prompt": one_prompt,
                "num_inference_steps": int(num_inference_steps),
                "num_images_per_prompt": per_prompt,
                "max_sequence_length": int(max_sequence_length),
                "output_type": output_type,
            }
            if one_generator is not None:
                kwargs["generator"] = one_generator
            if image is not None:
                refs = list(image) if isinstance(image, (list, tuple)) else [image]
                if redraw is None:
                    refs = prepare_references(refs, width, height)
                kwargs["image"] = refs if len(refs) > 1 else refs[0]
            elif row_refs is not None and row_refs[call_index]:
                refs = row_refs[call_index]
                kwargs["image"] = refs if len(refs) > 1 else refs[0]
            if height is not None:
                kwargs["height"] = int(height)
            if width is not None:
                kwargs["width"] = int(width)
            if latents is not None:
                kwargs["latents"] = latents
            elif per_prompt == 1 and height is not None and width is not None:
                seed = _generator_seed(one_generator)
                if seed is not None:
                    kwargs["latents"] = reference_noise(seed, int(height), int(width))
            if negative_prompt is not None and not self.is_distilled:
                # A per-image list pairs entry i with call i (the blocks take one prompt per call).
                kwargs["negative_prompt"] = row_negative(call_index)
            return kwargs

        def row_negative(call_index: int) -> Any:
            if negatives is None:
                return negative_prompt
            return negatives[call_index if len(negatives) > 1 else 0]

        def run_modular(
            kwargs: dict,
            first: bool,
            rows: Optional[_RowText] = None,
        ) -> Any:
            transformer = getattr(self, "transformer", None)
            if not self.is_distilled:
                cond_blocks.begin_render(transformer, guided = lambda: _guider_runs_both(mp))
            else:
                cond_blocks.seed_klein_prefetch(transformer, kwargs.get("image") is not None)
            token = _ROW_TEXT.set(rows) if rows is not None else None
            try:
                _reset_guider_step(mp)
                from .diffusion_multigpu import flux3_split_room
                with (
                    flux3_split_room(self, int(num_inference_steps), kwargs),
                    self._step_hooks(
                        mp,
                        callback_on_step_end,
                        num_inference_steps = int(num_inference_steps),
                        first_call = first,
                        redraw = redraw,
                    ),
                    redraw_scope(redraw),
                ):
                    return mp(**kwargs, output = "images")
            finally:
                if token is not None:
                    _ROW_TEXT.reset(token)
                cond_blocks.end_render(transformer)

        def run_rows(group: list, first: bool) -> list:
            kwargs = call_kwargs(group[0])
            kwargs["num_images_per_prompt"] = 1
            row_generators = [calls[i][1] for i in group]
            if any(g is not None for g in row_generators):
                kwargs["generator"] = row_generators
            if height is not None and width is not None:
                kwargs["latents"] = torch.cat(
                    [
                        reference_noise(_generator_seed(calls[i][1]), int(height), int(width))
                        for i in group
                    ],
                    dim = 0,
                )
            negative_rows = None
            if not self.is_distilled:
                negative_rows = [row_negative(i) for i in group]
            rows = _RowText(
                [calls[i][0] for i in group],
                negative_rows,
                encoded,
                text_args,
                [row_refs[i] for i in group] if row_refs is not None else None,
            )
            out = run_modular(kwargs, first, rows)
            if isinstance(out, list):
                if len(out) != len(group):
                    raise RuntimeError(
                        f"a batched FLUX.3 call returned {len(out)} images for {len(group)} rows"
                    )
                return out
            if getattr(out, "shape", None) is None or int(out.shape[0]) != len(group):
                raise RuntimeError("a batched FLUX.3 call returned an unexpected output")
            return [out[i : i + 1] for i in range(len(group))]

        import torch

        groups, encoded, text_args = self._row_groups(
            mp,
            calls,
            height = height,
            width = width,
            latents = latents,
            max_sequence_length = int(max_sequence_length),
            negative = (lambda i: row_negative(i) or "") if not self.is_distilled else None,
            seeded_noise = generators is not None,
            references = (
                [tuple(ref.size for ref in refs) for refs in row_refs]
                if row_refs is not None
                else None
            ),
        )
        from .diffusion_step_skip import rewind_static_step_skip

        images: list = []
        trajectories = [0]

        def next_trajectory() -> None:
            # The engine resets the skip schedule once per chunk; each modular call here is its own trajectory.
            if trajectories[0]:
                rewind_static_step_skip(self)
            trajectories[0] += 1

        reference_scope = open_reference_scope()
        try:
            by_row: dict = {}
            for group_index, group in enumerate(groups):
                first = group_index == 0
                if len(group) > 1:
                    try:
                        next_trajectory()
                        for i, img in zip(group, run_rows(group, first)):
                            by_row[i] = [img]
                        continue
                    except _Flux3RowsMismatch as exc:
                        logger.info("FLUX.3 rows render one by one: %s", exc)
                for i in group:
                    next_trajectory()
                    out = run_modular(call_kwargs(i), first and i == group[0])
                    by_row[i] = out if isinstance(out, list) else [out]
            for i in range(len(calls)):
                images.extend(by_row[i])
        except _Flux3Interrupted:
            images = []
        finally:
            close_reference_scope(reference_scope)
        if redraw is not None:
            images = redraw.finish(images)
        if not return_dict:
            return (images,)
        return Flux3PipelineOutput(images = images)

    def _row_groups(
        self,
        mp: Any,
        calls: list,
        *,
        height: Optional[int],
        width: Optional[int],
        latents: Any,
        max_sequence_length: int,
        negative: Optional[Callable[[int], str]],
        seeded_noise: bool,
        references: Optional[list] = None,
    ) -> tuple:
        """Grouped rows share a text window (the transformer attends to padding); if rows could couple, all run alone."""
        alone = ([[i] for i in range(len(calls))], {}, None)
        if len(calls) < 2 or latents is not None or batch_rows_disabled():
            return alone
        if references is not None and not row_refs_batch_enabled():
            return alone
        if any(per_prompt != 1 for _, _, per_prompt in calls):
            return alone
        if not seeded_noise or any(_generator_seed(g) is None for _, g, _ in calls):
            return alone
        step, _helper = _text_step(mp)
        if step is None or not getattr(
            step.__dict__.get(_TEXT_HELPER), "_unsloth_row_bridge", False
        ):
            return alone
        if _per_call_scaled(getattr(self, "transformer", None)) is not None:
            return alone
        try:
            pad, layers = _text_defaults(step, None, None)
            device = mp._execution_device
            text_args = (int(max_sequence_length), pad, layers)
            encoded: dict = {}
            texts = [prompt for prompt, _, _ in calls]
            if negative is not None and getattr(mp, "requires_unconditional_embeds", False):
                # negatives too, so a later group never reloads the encoder
                texts += [negative(i) for i in range(len(calls))]
            for prompt in texts:
                if prompt not in encoded:
                    encoded[prompt] = self.encode_prompt(
                        prompt = prompt,
                        max_sequence_length = int(max_sequence_length),
                        device = device,
                        pad_multiple = pad,
                        hidden_states_layers = layers,
                    )
        except Exception as exc:  # noqa: BLE001 -- the per-row calls encode (and report) on their own
            logger.info("FLUX.3 rows render one by one (encode: %s)", exc)
            return alone
        keyed: dict = {}
        for i, (prompt, _, _) in enumerate(calls):
            embeds = encoded[prompt]
            key = (
                tuple(embeds.shape[1:]),
                None if negative is None else negative(i),
                None if references is None else references[i],
            )
            keyed.setdefault(key, []).append(i)
        return list(keyed.values()), encoded, text_args

    def _step_hooks(
        self,
        mp,
        callback: Optional[Callable],
        *,
        num_inference_steps: int,
        first_call: bool,
        redraw: Any = None,
    ):
        """Opens the progress bar at the first denoiser forward: the denoise-phase hook watches it."""
        import contextlib

        pipe = self

        @contextlib.contextmanager
        def _hooks():
            scheduler = mp.scheduler
            had_own_step = "step" in scheduler.__dict__
            original_step = scheduler.step
            counter = {"i": 0}

            def _step(*args, **kwargs):
                result = original_step(*args, **kwargs)
                if redraw is not None:
                    result = redraw.after_step(scheduler, result)
                i = counter["i"]
                counter["i"] += 1
                if callback is not None:
                    latents = result[0] if isinstance(result, tuple) else result.prev_sample
                    timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
                    callback(pipe, i, timestep, {"latents": latents})
                if pipe._interrupt:
                    raise _Flux3Interrupted()
                return result

            handle = None
            transformer = getattr(mp, "transformer", None)
            if (
                first_call
                and transformer is not None
                and hasattr(transformer, "register_forward_pre_hook")
            ):
                fired = {"done": False}

                def _pre_hook(_module, _args):
                    if not fired["done"]:
                        fired["done"] = True
                        try:
                            bar = pipe.progress_bar(total = num_inference_steps)
                            close = getattr(bar, "close", None)
                            if callable(close):
                                close()
                        except StopRequested:
                            raise
                        except Exception:  # noqa: BLE001 -- a phase label must never fail a render
                            pass

                handle = transformer.register_forward_pre_hook(_pre_hook)
            scheduler.step = _step
            try:
                yield
            finally:
                if had_own_step:
                    scheduler.step = original_step
                else:
                    try:
                        del scheduler.step
                    except AttributeError:
                        pass
                if handle is not None:
                    handle.remove()

        return _hooks()


BATCH_ROWS_ENV = "UNSLOTH_DIFFUSION_FLUX3_BATCH"


def flux3_row_key(
    pipe: Any,
    prompt: str,
    max_sequence_length: int = 8192,
) -> Optional[tuple]:
    """A row's batch key: its padded chat-templated text window, or None if unmeasurable."""
    import math
    try:
        step, _helper = _text_step(pipe.modular_pipeline())
        processor = getattr(pipe, "tokenizer", None)
        if step is None or processor is None:
            return None
        pad = int(step.pad_multiple)
        text = processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize = False, add_generation_prompt = True
        )
        real = len(
            processor.tokenizer(text, truncation = True, max_length = int(max_sequence_length))[
                "input_ids"
            ]
        )
        return (_WINDOW_TAG, min(math.ceil(real / pad) * pad, int(max_sequence_length)))
    except Exception:  # noqa: BLE001 - unmeasurable: no key
        return None


def batch_rows_disabled() -> bool:
    import os
    return (os.environ.get(BATCH_ROWS_ENV) or "").strip().lower() in ("0", "off", "false", "no")


# "0" renders each concurrent request alone on a two-card distilled Klein load.
COALESCE_PAIRS_ENV = "UNSLOTH_DIFFUSION_FLUX3_COALESCE_PAIRS"
_WINDOW_TAG = "flux3 window"


def coalesce_pairs_disabled() -> bool:
    import os
    return (os.environ.get(COALESCE_PAIRS_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def is_window_key(prompt_key: Any) -> bool:
    """A call with this key must run as a plain prompts list."""
    return isinstance(prompt_key, tuple) and len(prompt_key) == 2 and prompt_key[0] == _WINDOW_TAG


# Per-row references render one by one until GPU-proven neighbour-independent; "1" batches them.
ROW_REFS_BATCH_ENV = "UNSLOTH_DIFFUSION_FLUX3_ROW_REFS_BATCH"


def row_refs_batch_enabled() -> bool:
    import os
    return (os.environ.get(ROW_REFS_BATCH_ENV) or "").strip().lower() in ("1", "on", "true", "yes")


def _per_call_scaled(module: Any) -> Optional[str]:
    """The denoiser's first layer whose activation scale comes from the whole call, or None."""
    if module is None or not hasattr(module, "named_modules"):
        return None
    cached = module.__dict__.get("_unsloth_per_call_scaled")
    if cached is None:
        from .diffusion_cfg_batch import per_call_scaled
        try:
            cached = (per_call_scaled(module),)
        except Exception:  # noqa: BLE001 - unreadable: rows render apart rather than batch blind
            cached = ("unreadable layers",)
        module.__dict__["_unsloth_per_call_scaled"] = cached
    return cached[0]


HALF_STORAGE_ENV = "UNSLOTH_DIFFUSION_FLUX3_HALF_STORAGE"


def half_storage_disabled() -> bool:
    """``UNSLOTH_DIFFUSION_FLUX3_HALF_STORAGE=0``: a float16 load widens every component on the host."""
    import os
    return (os.environ.get(HALF_STORAGE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def flux3_storage_dtype(target: Any, dtype: Any) -> Any:
    """For a CUDA fp32/fp16 load: mmap the stored bf16 and cast per op (exact); else None."""
    from .diffusion_manual_cast import manual_cast_disabled

    if manual_cast_disabled() or getattr(target, "device", None) != "cuda":
        return None
    try:
        import torch
    except Exception:  # noqa: BLE001 - no torch, no load
        return None
    if dtype is torch.float32:
        return torch.bfloat16
    if dtype is torch.float16 and not half_storage_disabled():
        return torch.bfloat16
    return None


def storage_saves_memory(storage_dtype: Any, dtype: Any) -> bool:
    try:
        import torch
        return (
            torch.empty(0, dtype = dtype).element_size()
            > torch.empty(0, dtype = storage_dtype).element_size()
        )
    except Exception:  # noqa: BLE001 - not dtypes: no claim
        return False


def transformer_storage_dtype(
    storage_dtype: Any, dtype: Any, transformer_storage: Optional[bool]
) -> Any:
    """Transformer load dtype: storage when True, or (None) only when it saves memory."""
    if storage_dtype is None or transformer_storage is False:
        return None
    if transformer_storage or storage_saves_memory(storage_dtype, dtype):
        return storage_dtype
    return None


# "0": always widen a dense fp16 transformer on the host; conversion peaks at ~1.6x the stored size.
DENSE_STORAGE_ENV = "UNSLOTH_DIFFUSION_FLUX3_DENSE_STORAGE"
_WIDEN_PEAK = 1.6
_FLOAT_KEYS = frozenset({"bfloat16", "float16", "float32", "f8_e4m3", "f8_e5m2"})


def dense_storage_disabled() -> bool:
    import os
    return (os.environ.get(DENSE_STORAGE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _stored_float_mib(files: list) -> int:
    from .diffusion_small_host import _safetensors_bytes_by_dtype

    total = 0
    for f in files:
        for dtype, nbytes in (_safetensors_bytes_by_dtype(f) or {}).items():
            if dtype in _FLOAT_KEYS:
                total += int(nbytes)
    return total >> 20


def widened_transformer_exceeds_host(
    repo_id: str,
    hf_token: Optional[str],
    local_files_only: bool,
    revision: Optional[str] = None,
) -> Optional[str]:
    """Reason a widened transformer load would not fit host RAM, else None (unreadable sizes keep widening)."""
    if dense_storage_disabled():
        return None
    from .diffusion_small_host import host_ram_check_disabled, host_ram_mib, host_reserve_mib

    if host_ram_check_disabled():
        return None
    total, available = host_ram_mib()
    if total is None or available is None:
        return None
    files = _component_files(repo_id, "transformer", hf_token, local_files_only, revision = revision)
    stored = _stored_float_mib(files) if files else 0
    if stored <= 0:
        return None
    need = int(stored * _WIDEN_PEAK) + host_reserve_mib(total)
    if need <= available:
        return None
    return f"a widened load needs ~{need} MiB of host RAM ({stored} MiB stored), {available} MiB available"


def transformer_load_storage(
    storage_dtype: Any,
    dtype: Any,
    transformer_storage: Optional[bool],
    repo_id: str,
    hf_token: Optional[str],
    local_files_only: bool,
    revision: Optional[str] = None,
) -> Any:
    """By default, a same-width transformer reads as stored when widening would not fit in host memory."""
    picked = transformer_storage_dtype(storage_dtype, dtype, transformer_storage)
    if picked is not None or transformer_storage is not None or storage_dtype is None:
        return picked
    why = widened_transformer_exceeds_host(repo_id, hf_token, local_files_only, revision = revision)
    if why is None:
        return None
    logger.info("diffusion.flux3: transformer reads as stored: %s", why)
    return storage_dtype


def _component_files(
    repo_id: str,
    subfolder: str,
    hf_token: Optional[str],
    local_files_only: bool,
    revision: Optional[str] = None,
) -> list[Path]:
    from .diffusion_small_host import _weight_files

    root = Path(str(repo_id)).expanduser()
    if root.is_dir():
        sub = root / subfolder
        return _weight_files(sub) if sub.is_dir() else []
    from huggingface_hub import hf_hub_download

    kwargs: dict[str, Any] = {
        "token": hf_token or None,
        "local_files_only": local_files_only,
        "cache_dir": _live_cache_dir(),
    }
    if revision:
        kwargs["revision"] = revision
    stem = "model" if subfolder.startswith("text_encoder") else "diffusion_pytorch_model"
    try:
        index = Path(
            hf_hub_download(repo_id, f"{subfolder}/{stem}.safetensors.index.json", **kwargs)
        )
        shards = sorted(
            set(json.loads(index.read_text(encoding = "utf-8")).get("weight_map", {}).values())
        )
        return [Path(hf_hub_download(repo_id, f"{subfolder}/{s}", **kwargs)) for s in shards]
    except Exception:  # noqa: BLE001 - unsharded, or unreachable: try the single file
        pass
    try:
        return [Path(hf_hub_download(repo_id, f"{subfolder}/{stem}.safetensors", **kwargs))]
    except Exception:  # noqa: BLE001 - no claim: the caller keeps the widened load
        return []


def _stored_as(
    repo_id: str,
    subfolder: str,
    storage_dtype: Any,
    hf_token: Optional[str],
    local_files_only: bool,
    revision: Optional[str] = None,
) -> bool:
    """True when every float tensor of ``subfolder`` is stored as ``storage_dtype`` (lossless load)."""
    from .diffusion_small_host import _safetensors_bytes_by_dtype

    want = str(storage_dtype).replace("torch.", "")
    files = _component_files(repo_id, subfolder, hf_token, local_files_only, revision = revision)
    if not files:
        return False
    seen = False
    for f in files:
        sizes = _safetensors_bytes_by_dtype(f)
        if not sizes:
            return False
        for dtype in sizes:
            if dtype in ("i64", "i32", "i16", "i8", "u8", "bool"):
                continue
            if dtype != want:
                return False
            seen = True
    return seen


def _manual_cast_load(
    loader: Callable[[Any], Any],
    *,
    name: str,
    repo_id: str,
    dtype: Any,
    storage_dtype: Any,
    hf_token: Optional[str],
    local_files_only: bool,
    revision: Optional[str] = None,
) -> Any:
    """Load at ``storage_dtype`` with per-op upcast to ``dtype`` if stored exactly so; else the widened load."""
    if storage_dtype is None or not _stored_as(
        repo_id, name, storage_dtype, hf_token, local_files_only, revision = revision
    ):
        if storage_dtype is not None:
            logger.info(
                "diffusion.flux3: %s loads widened to %s (its stored weights are not all %s)",
                name,
                dtype,
                storage_dtype,
            )
        return loader(dtype)
    from .diffusion_manual_cast import apply_manual_cast_

    module = loader(storage_dtype)
    kept = apply_manual_cast_(module, dtype)
    logger.info(
        "diffusion.flux3: %s keeps %.2f GiB of %s weights as stored and computes in %s (manual cast)",
        name,
        kept / (1 << 30),
        str(storage_dtype).replace("torch.", ""),
        str(dtype).replace("torch.", ""),
    )
    return module


def _pin_compute_dtype(transformer: Any, dtype: Any) -> None:
    """A GGUF FLUX.3 otherwise reports uint8, its packed weight dtype, and the denoise block casts latents to it."""
    try:
        import torch

        if getattr(transformer, "dtype", None) in (None, dtype) or not isinstance(
            transformer, torch.nn.Module
        ):
            return
        if getattr(transformer, "dtype").is_floating_point:
            return
        transformer.register_buffer(
            "_unsloth_compute_dtype", torch.empty(0, dtype = dtype), persistent = False
        )
    except Exception as exc:  # noqa: BLE001 -- the denoise raises its own clear error if this did not take
        logger.warning("diffusion.flux3: could not pin the GGUF compute dtype (%s)", exc)


def load_flux3_pipeline(
    repo_id: str,
    dtype,
    hf_token: Optional[str] = None,
    transformer = None,
    text_encoder = None,
    local_files_only: bool = False,
    check_cancelled: Optional[Callable[[], None]] = None,
    family_name: Optional[str] = None,
    storage_dtype: Any = None,
    transformer_storage: Optional[bool] = None,
    with_transformer: bool = True,
) -> Any:
    """Returns it on CPU (caller places it); transformer_storage=None casts per op only if dtype is wider than storage."""
    check_cancelled = check_cancelled or (lambda: None)
    check_cancelled()
    if not flux3_available():
        from .diffusion_families import assert_pipeline_class_available
        assert_pipeline_class_available(FLUX3_TRANSFORMER_CLASS, FLUX3_KLEIN_FAMILY_NAME)
        raise RuntimeError("FLUX.3 needs a diffusers build with the FLUX.3 modular blocks.")
    import diffusers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    # A Hub 429 / offline answer in transformers' Mistral regex probe must not fail a cached tokenizer load.
    from .tokenizer_hub_probe import install as _guard_tokenizer_hub_probe

    _guard_tokenizer_hub_probe()

    token = hf_token or None
    common: dict[str, Any] = {"local_files_only": local_files_only, "cache_dir": _live_cache_dir()}
    if token:
        common["token"] = token
    from . import diffusion_hub_snapshot as snap

    components = {
        "loader": "flux3",
        "text_encoder": text_encoder is None,
        "transformer": transformer is None and with_transformer,
        "dtype": str(dtype),
        "storage_dtype": str(storage_dtype),
        "transformer_storage": transformer_storage,
    }
    # Every read below pins this commit, so a concurrent download cannot mix in another commit's files.
    commit = (
        None
        if local_files_only
        else snap.current_snapshot(
            repo_id, components, token = token, cache_dir = common["cache_dir"], logger = logger
        )
    )
    cached = commit is not None

    def cache_first(load: Callable[[bool], Any], *, name: str) -> Any:
        return snap.cache_first(
            load,
            cached = cached,
            name = name,
            logger = logger,
            on_fallback = lambda: snap.forget(repo_id, components, cache_dir = common["cache_dir"]),
        )

    def _kw(local: bool) -> dict[str, Any]:
        kw = dict(common, local_files_only = local_files_only or local)
        if commit:
            kw["revision"] = commit
        return kw

    index = cache_first(
        lambda local: _read_index(repo_id, token, local_files_only or local, revision = commit),
        name = FLUX3_INDEX,
    )
    check_cancelled()
    tokenizer = cache_first(
        lambda local: AutoProcessor.from_pretrained(
            repo_id, subfolder = "text_encoder", **_kw(local)
        ),
        name = "the processor",
    )
    check_cancelled()
    from .diffusion_te_vision import drop_enabled, drop_vision_tower, vision_tower_skipped

    # No FLUX.3 mode hands the encoder pixels: references go through the VAE.
    drop_vision = drop_enabled()

    def _te_load(load_dtype: Any, local: bool) -> Any:
        with vision_tower_skipped(drop_vision):
            return Qwen3VLForConditionalGeneration.from_pretrained(
                repo_id, subfolder = "text_encoder", dtype = load_dtype, **_kw(local)
            )

    if text_encoder is None:
        text_encoder = cache_first(
            lambda local: _manual_cast_load(
                lambda load_dtype: _te_load(load_dtype, local),
                name = "text_encoder",
                repo_id = repo_id,
                dtype = dtype,
                storage_dtype = storage_dtype,
                hf_token = token,
                local_files_only = local_files_only or local,
                revision = commit,
            ),
            name = "the text encoder",
        )
        text_encoder.eval()
        check_cancelled()
    if drop_vision and drop_vision_tower(text_encoder):
        logger.info("diffusion.flux3: the text encoder's unused vision tower is not loaded")
    if transformer is None and with_transformer:

        def _transformer(local: bool) -> Any:
            transformer_storage_at = transformer_load_storage(
                storage_dtype,
                dtype,
                transformer_storage,
                repo_id,
                token,
                local_files_only or local,
                revision = commit,
            )
            return _manual_cast_load(
                lambda load_dtype: diffusers.Flux3Transformer2DModel.from_pretrained(
                    repo_id, subfolder = "transformer", torch_dtype = load_dtype, **_kw(local)
                ),
                name = "transformer",
                repo_id = repo_id,
                dtype = dtype,
                storage_dtype = transformer_storage_at,
                hf_token = token,
                local_files_only = local_files_only or local,
                revision = commit,
            )

        transformer = cache_first(_transformer, name = "the transformer")
        check_cancelled()
    vae = cache_first(
        lambda local: diffusers.AutoencoderKLFlux2.from_pretrained(
            repo_id, subfolder = "vae", torch_dtype = dtype, **_kw(local)
        ),
        name = "the VAE",
    )
    check_cancelled()
    if not cached and not local_files_only:
        # This load revalidated every file it read: the next one may read them from the cache.
        snap.note_validated(repo_id, components, token = token, cache_dir = common["cache_dir"])
    _pin_compute_dtype(transformer, dtype)
    blocks = flux3_blocks_class(index, transformer)
    reason = flux3_family_blocks_mismatch(family_name, blocks, repo_id)
    if reason is not None:
        raise ValueError(reason)
    # Before the speed layer: a whole-step CUDA graph binds the class forward when it is built.
    if transformer is not None:
        cond_blocks.prepare(transformer)
    # The repos ship no scheduler; use the block graph's at BFL's reference shift.
    scheduler = flux3_reference_scheduler(flux3_blocks(blocks).init_pipeline().scheduler)
    return flux3_pipeline_class()(
        transformer = transformer,
        vae = vae,
        text_encoder = text_encoder,
        tokenizer = tokenizer,
        scheduler = scheduler,
        blocks_class_name = blocks,
    )
