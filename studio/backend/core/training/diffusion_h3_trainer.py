# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Joint video + audio LoRA training for MiniMax-H3.

MiniMax-H3 is rectified flow like every family in ``diffusion_dit_trainer``, but three things put it
outside that trainer's ``_FamilySpec`` seams, so it gets its own loop here and shares
``diffusion_train_common`` (config, events, stop, trust gate, publishing, EMA, the 8-bit optimizer)
with everything else:
1. **One packed sequence, two modalities.** H3 runs a single block stack over one 1-D sequence
holding ``[text | audio | video]`` rows with full self-attention. There is no cross-attention, no
per-modality block weights and no ``isolate_modalities`` escape hatch, so a LoRA on the
attention/MLP projections is applied to the audio rows as well as the video ones, and the audio rows
are keys and values for every video row. Audio therefore cannot be excluded from the adapter, and
the only honest objective is the model's own: regress BOTH velocities. That is why the dataset unit
is a clip with sound (``diffusion_h3_clips``) and why there is no still-image milestone here.

2. **Two coupled schedules.** Video is noised through an exponential shift of 12.0 and audio through
3.0. At inference both are indexed by the same step, so the pair ``(sigma_video, sigma_audio)``
traverses one curve; training draws ONE base ``u`` and pushes it through both shifts, which
reproduces that curve exactly, where drawing the two independently would train pairs the sampler
never visits. ``MiniMaxH3Scheduler`` is also not a ``FlowMatchEulerDiscreteScheduler`` (reversed
velocity sign, ``t = 1 - sigma`` in [0, 1], a different sigma grid), so the shared trainer's sigma
table does not apply.

3. **It is modular-only.** There is no ``MiniMaxH3Pipeline``; the integration is a
``ModularPipeline`` plus blocks. The trainer never builds one: the two layout builders it needs are
``@staticmethod``s, and the components load individually, which fits the phased load better than the
``transformer = None`` trick.

Velocity sign: H3 predicts a DATA-ward velocity (``x0 = x_t + sigma * v``), i.e. the target is
``latents - noise``, the negation of the convention in ``diffusion_dit_trainer``.

Memory: the Qwen3-VL-32B conditioner is 63 GiB on disk, so captions are encoded once up front and it
is freed before the VAEs encode and long before the 66 GB transformer loads.
"""

from __future__ import annotations

import gc
import random
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from core.training.diffusion_h3_clips import (
    H3_AUDIO_CHANNELS,
    H3_AUDIO_LATENT_CHANNELS,
    H3_AUDIO_TAG,
    H3_AUDIO_SAMPLING_RATE,
    H3_CANVAS_MULTIPLE,
    H3_FPS,
    H3_FRAMES_PER_CHUNK,
    H3_LATENTS_PER_CHUNK,
    H3_PIXEL_MEAN,
    H3_PIXEL_STD,
    H3_SPATIAL_COMPRESSION,
    H3_TEXT_TAG,
    H3_TRAIN_NUM_FRAMES,
    H3_VIDEO_LATENT_CHANNELS,
    H3_VIDEO_TAG,
    decode_clip,
    discover_clip_caption_pairs,
    display_rotation_degrees,
    h3_audio_latent_count,
    h3_packed_sequence_length,
    h3_train_canvas,
    h3_video_latent_frames,
    open_clip,
)
from core.training.diffusion_gc_budget import (
    OUT_OF_MEMORY,
    BudgetedSteps,
    enable_budgeted_checkpointing,
)
from core.training.diffusion_train_common import (
    DEFAULT_LORA_FILENAME,
    DEFAULT_LORA_TARGETS,
    DiffusionLoraConfig,
    EventCb,
    MODULAR_BASE_FAMILIES,
    PermutationBatchSampler,
    StopCb,
    _apply_perf_flags,
    _assert_trusted_base_model,
    _emit,
    _publish_to_lora_catalog,
    training_fetch_repo,
    _latent_cache_forced,
    _latent_cache_over_budget,
    _restore_perf_flags,
    enable_diffusion_gradient_checkpointing,
    reset_training_peak_memory,
    training_peak_memory_gb,
    h3_train_unsupported_reason,
    flow_bf16_trainable,
    native_bf16_supported_xpu,
    resolve_train_device,
    resolve_train_steps,
    train_recipe_overrides,
)
from core.training.diffusion_train_extras import (
    LoRAEMA,
    accumulate_loss,
    loss_value,
    save_ema_adapter,
)

# adaln_proj inputs have 2-3 rows, so an adapter there learns noise; the projections stay fp32.
# A REGEX, not a list: PEFT suffix-matches lists and would also adapt token_refiner.
_H3_TARGET_LEAVES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
_H3_TARGETS = (
    r"transformer_blocks\.\d+\.(?:"
    + "|".join(leaf.replace(".", r"\.") for leaf in _H3_TARGET_LEAVES)
    + ")"
)

# Params4bit reports uint8 and the model casts activations to weight.dtype, breaking rms_norm.
_H3_NF4_SKIP_MODULES = ("context_embedder", "adaln_proj", "norm_out")

# The exponential sigma shifts of the two schedules, from the released scheduler configs.
_H3_VIDEO_SHIFT = 12.0
_H3_AUDIO_SHIFT = 3.0

# The last Qwen3-VL layer is post-norm and is not what the released weights were trained against.
_H3_TEXT_ENCODER_LAYER = 50

# Naming the components is what keeps the 66 GB transformer off the device while the 63 GiB conditioner is on it.
_H3_TEXT_COMPONENTS = ("text_encoder", "tokenizer", "processor")
# fp32: both carry modules diffusers refuses to cast, so a later .to(float32) is partial.
_H3_VAE_COMPONENTS = ("vae", "audio_vae")
_H3_CONDITIONING_COMPONENTS = _H3_TEXT_COMPONENTS + _H3_VAE_COMPONENTS


def _shifted_sigma(u: float, shift: float) -> float:
    """The exponential shift both H3 schedules apply: ``s*u / (1 + (s - 1) * u)``."""
    return shift * u / (1.0 + (shift - 1.0) * u)


def _assert_component_grid(pipe: Any) -> None:
    """A wrong layout constant misaligns the sequence silently, so check it against the loaded VAEs."""
    vae = getattr(pipe, "vae", None)
    audio_vae = getattr(pipe, "audio_vae", None)
    actual = {}
    if vae is not None:
        actual["spatial compression"] = (vae.spatial_compression_ratio, H3_SPATIAL_COMPRESSION)
        actual["VAE frames per chunk"] = (vae.config.clip_length, H3_FRAMES_PER_CHUNK)
        actual["VAE latents per chunk"] = (vae.tokens_chunk_size, H3_LATENTS_PER_CHUNK)
        actual["video latent channels"] = (vae.config.latent_channels, H3_VIDEO_LATENT_CHANNELS)
    if audio_vae is not None:
        actual["audio latent channels"] = (
            audio_vae.config.latent_channels,
            H3_AUDIO_LATENT_CHANNELS,
        )
        actual["audio sampling rate"] = (audio_vae.config.sampling_rate, 32000)
    mismatched = [f"{k}: checkpoint {a}, trainer {b}" for k, (a, b) in actual.items() if a != b]
    if mismatched:
        raise ValueError(
            "This MiniMax-H3 checkpoint does not match the grid the trainer builds its packed "
            "sequence on (" + "; ".join(mismatched) + ")."
        )


def _load_conditioners(
    cfg,
    device,
    *,
    text = True,
    vaes = True,
    pipe = None,
):
    """Loads only the named halves (text, vaes), not the transformer; omit workflow=, which prunes
    the block graph and cannot be undone; pipe adds to a pipeline an earlier call opened."""
    import torch

    from core.inference.diffusion import hub_cache_dir

    # Pin the cache dir: diffusers falls back to an import-time hub default, and this subprocess lacks the cache wrapper, so components get re-downloaded.
    cache_dir = hub_cache_dir()
    if pipe is None:
        from diffusers import ModularPipeline
        pipe = ModularPipeline.from_pretrained(
            cfg.base_model, token = cfg.hf_token, cache_dir = cache_dir
        )
    from core.inference.diffusion_component_fetch import load_components_strict

    # load_components swallows per-component failures (a missing token, a full disk); the strict call raises them.
    auth = {"token": cfg.hf_token} if cfg.hf_token else {}
    if text:
        load_components_strict(
            pipe,
            names = [n for n in _H3_TEXT_COMPONENTS if n != "text_encoder"],
            torch_dtype = torch.bfloat16,
            cache_dir = cache_dir,
            **auth,
        )
        te_config = _read_layers_config(pipe, cache_dir, auth)
        load_components_strict(
            pipe,
            names = ["text_encoder"],
            torch_dtype = torch.bfloat16,
            cache_dir = cache_dir,
            **({"config": te_config} if te_config is not None else {}),
            **auth,
        )
        if te_config is not None:
            _finish_read_layers(pipe.text_encoder)
        # Moved before the VAEs load, so the host never holds both; the VAEs move after it is freed (_train_h3).
        pipe.text_encoder.to(device)
    if vaes:
        load_components_strict(
            pipe,
            names = list(_H3_VAE_COMPONENTS),
            torch_dtype = torch.float32,
            cache_dir = cache_dir,
            **auth,
        )
        _drop_vae_decoders(pipe)
        _assert_component_grid(pipe)
    return pipe


def _read_layers_config(pipe, cache_dir, auth) -> Any:
    """The conditioner config cut to the _H3_TEXT_ENCODER_LAYER layers hidden_states[50] reads, so layers 50-63
    are never loaded. None (load it whole) when the config cannot be read or is not deeper than the read layer."""
    try:
        import transformers

        spec = pipe._component_specs["text_encoder"]
        repo = spec.pretrained_model_name_or_path
        if not repo:
            return None
        config = transformers.AutoConfig.from_pretrained(
            repo,
            subfolder = spec.subfolder or "",
            revision = spec.revision,
            cache_dir = cache_dir,
            **auth,
        )
        text_config = getattr(config, "text_config", config)
        if int(text_config.num_hidden_layers) <= _H3_TEXT_ENCODER_LAYER:
            # _encode_prompt names the mismatch.
            return None
        text_config.num_hidden_layers = _H3_TEXT_ENCODER_LAYER
        return config
    except Exception:  # noqa: BLE001 -- the whole conditioner still encodes identically
        return None


def _finish_read_layers(encoder) -> None:
    """Pass-through 51st slot keeps hidden_states[50] raw; norm and lm_head go before the move."""
    import torch

    from core.inference.video_minimax_h3_te import _terminator_layer_class

    language_model = encoder.model.language_model
    if len(language_model.layers) != _H3_TEXT_ENCODER_LAYER:
        raise ValueError(
            f"Expected {_H3_TEXT_ENCODER_LAYER} conditioner layers, loaded {len(language_model.layers)}."
        )
    language_model.layers.append(_terminator_layer_class()())
    encoder.config.text_config.num_hidden_layers = _H3_TEXT_ENCODER_LAYER + 1
    language_model.norm = torch.nn.Identity()
    encoder.lm_head = torch.nn.Identity()


# The halves of each VAE the cache build never runs: it only encodes.
_H3_VAE_DECODE_ONLY = {
    "vae": ("decoder", "post_quant_conv"),
    "audio_vae": ("decoder", "dec_in_proj"),
}


def _drop_vae_decoders(pipe) -> None:
    """Training never decodes, so the decoders (about 2.4B of the video VAE's 2.6B params) never reach the device."""
    for attr, children in _H3_VAE_DECODE_ONLY.items():
        module = getattr(pipe, attr, None)
        if not hasattr(module, "_modules"):
            continue
        for child in children:
            if child in module._modules:
                setattr(module, child, None)


def _encode_prompt(pipe, caption: str, device) -> Any:
    """Calls text_encoder.model directly: H3 reads hidden_states[50] and never needs the LM head."""
    import torch

    token_ids = pipe.tokenizer(caption, add_special_tokens = False)["input_ids"]
    if not token_ids:
        raise ValueError(
            "A MiniMax-H3 caption cannot be empty: the packed sequence needs text rows."
        )
    input_ids = torch.tensor([token_ids], dtype = torch.long, device = device)
    mm_token_type_ids = torch.tensor(
        pipe.processor.create_mm_token_type_ids([token_ids]), dtype = torch.long, device = device
    )
    encoder = pipe.text_encoder
    num_layers = encoder.config.text_config.num_hidden_layers
    if num_layers <= _H3_TEXT_ENCODER_LAYER:
        raise ValueError(
            f"MiniMax-H3 conditions on hidden_states[{_H3_TEXT_ENCODER_LAYER}] of its Qwen3-VL "
            f"conditioner, which needs more than {_H3_TEXT_ENCODER_LAYER} decoder layers; this "
            f"one has {num_layers}."
        )
    kwargs = dict(
        input_ids = input_ids,
        attention_mask = torch.ones_like(input_ids),
        mm_token_type_ids = mm_token_type_ids,
        use_cache = False,
    )
    with torch.no_grad():
        hidden = _early_exit_hidden_state(encoder, _H3_TEXT_ENCODER_LAYER, kwargs)
        if hidden is None:
            out = encoder.model(**kwargs, output_hidden_states = True)
            hidden = out.hidden_states[_H3_TEXT_ENCODER_LAYER]
    # The conditioner runs in bf16; keeping its dtype halves the host bytes and is exact after the cast back.
    return hidden.to("cpu")


class _HiddenStateReached(Exception):
    """Raised by the capture hook to stop the encoder once the read layer has run."""


def _early_exit_hidden_state(encoder, layer: int, kwargs: dict) -> Any:
    """hidden_states[layer] is the raw output of decoder layer layer-1 (0 is embeddings), so capture
    and stop there; text-only, so no deepstack rows; None (full encoder) on any surprise."""
    import torch

    text_model = getattr(getattr(encoder, "model", None), "language_model", None)
    layers = getattr(text_model, "layers", None)
    if not isinstance(layers, torch.nn.ModuleList) or not 0 < layer < len(layers):
        return None
    captured: list = []

    def _capture(_module, _args, output):
        captured.append(output[0] if isinstance(output, (tuple, list)) else output)
        raise _HiddenStateReached

    handle = layers[layer - 1].register_forward_hook(_capture)
    try:
        encoder.model(**kwargs, output_hidden_states = False)
    except _HiddenStateReached:
        pass
    finally:
        handle.remove()
    if len(captured) != 1 or not isinstance(captured[0], torch.Tensor):
        return None
    return captured[0]


def _encode_video_stats(vae, frames, device) -> tuple[Any, Any]:
    """Caches the affine (A, B) pair, not a sample, so each step draws fresh noise; no float16 rounding, which would only drop signal."""
    import torch

    pixels = torch.from_numpy(frames).to(device)
    # (F, H, W, 3) uint8 -> (1, 3, F, H, W) float32
    pixels = pixels.permute(3, 0, 1, 2).unsqueeze(0).to(torch.float32).div_(255.0)
    pixel_mean = torch.tensor(H3_PIXEL_MEAN, device = device).view(1, -1, 1, 1, 1)
    pixel_std = torch.tensor(H3_PIXEL_STD, device = device).view(1, -1, 1, 1, 1)
    pixels = (pixels - pixel_mean) / pixel_std
    with torch.no_grad():
        posterior = vae.encode(pixels, return_dict = False)[0]
    latents_mean = torch.tensor(vae.config.latents_mean, device = device).view(1, -1, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device = device).view(1, -1, 1, 1, 1)
    return (
        ((posterior.mean - latents_mean) / latents_std).float().cpu(),
        (posterior.std / latents_std).float().cpu(),
    )


def _encode_audio_latents(audio_vae, waveform, device) -> Any:
    """Audio VAE is mono, so stereo channels go as two batch items; H3 uses the posterior mean, so the target is deterministic and no affine pair is cached."""
    import torch

    samples = torch.from_numpy(waveform).to(device).unsqueeze(1)
    with torch.no_grad():
        posterior = audio_vae.encode(samples, return_dict = False)[0]
    latents = posterior.mode()
    mean = torch.tensor(audio_vae.config.latents_mean, device = device).view(1, -1, 1)
    std = torch.tensor(audio_vae.config.latents_std, device = device).view(1, -1, 1)
    return ((latents - mean) / std).float().cpu()


def _load_transformer(cfg, device, base_precision):
    """Load the denoiser alone, in the resolved precision. See ``_H3_NF4_SKIP_MODULES``."""
    import torch
    from diffusers import MiniMaxH3Transformer3DModel

    from core.inference.diffusion import hub_cache_dir

    # Pin like the conditioners: the 145 GB denoiser is the costly half to load unpinned.
    cache_dir = hub_cache_dir()
    if base_precision == "nf4":
        from diffusers import BitsAndBytesConfig as DiffusersBnb
        quant = DiffusersBnb(
            load_in_4bit = True,
            bnb_4bit_quant_type = "nf4",
            bnb_4bit_compute_dtype = torch.bfloat16,
            bnb_4bit_use_double_quant = True,
            llm_int8_skip_modules = list(_H3_NF4_SKIP_MODULES),
        )
        return MiniMaxH3Transformer3DModel.from_pretrained(
            cfg.base_model,
            subfolder = "transformer",
            quantization_config = quant,
            device_map = {"": device},
            torch_dtype = torch.bfloat16,
            token = cfg.hf_token,
            cache_dir = cache_dir,
        )
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        cfg.base_model,
        subfolder = "transformer",
        torch_dtype = torch.bfloat16,
        token = cfg.hf_token,
        cache_dir = cache_dir,
    )
    # int8 stays on the host: _int8_quantize_base streams it onto the device one Linear at a time.
    return transformer if base_precision == "int8" else transformer.to(device)


def _patchify(latents, patch: tuple[int, int, int]):
    """``(1, C, F, H, W)`` video latents -> the transformer's rows, frame-major then row-major."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents
    return patchify_video_latents(latents, patch)


def _build_layout(
    num_text_tokens: int,
    latent_frames: int,
    latent_h: int,
    latent_w: int,
    num_audio_latents: int,
    patch: tuple[int, int, int],
    device,
):
    """Uses the pipeline's own staticmethod, since row order and rotary grid are a checkpoint contract."""
    import torch
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

    text_token_tags = torch.full((num_text_tokens,), H3_TEXT_TAG, dtype = torch.long)
    (
        position_ids,
        token_tags,
        video_indices,
        audio_indices,
        text_indices,
        n_cond_video,
        n_cond_audio,
    ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_token_tags,
        latent_frames,
        latent_h,
        latent_w,
        num_audio_latents,
        patch,
        H3_AUDIO_CHANNELS,
        H3_AUDIO_TAG,
        H3_VIDEO_TAG,
        (),  # the trainer trains the t2va layout: no keyframe conditioning rows
    )
    return {
        "position_ids": position_ids.to(device),
        "token_tags": token_tags.to(device),
        "video_indices": video_indices.to(device),
        "audio_indices": audio_indices.to(device),
        "text_indices": text_indices.to(device),
        "num_condition_video_rows": n_cond_video,
        "num_condition_audio_rows": n_cond_audio,
    }


def _row_timesteps(layout, num_text_tokens: int, t_video: float, t_audio: float, device):
    """Uses the pipeline's own staticmethod, since one forward serves rows at different noise levels."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

    timestep, timestep_indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
        layout["video_indices"],
        layout["audio_indices"],
        layout["num_condition_video_rows"],
        layout["num_condition_audio_rows"],
        num_text_tokens,
        t_video,
        t_audio,
        # No conditioning rows in this layout; keep a phantom value out of torch.unique.
        t_video,
        t_audio,
    )
    return timestep.to(device), timestep_indices.to(device)


def _save_lora(
    out_dir: str,
    layers: dict,
    adapter_config: Optional[dict] = None,
) -> None:
    """adapter_config goes in the metadata, else the loader sets lora_alpha = r, changing its scale."""
    import json

    from safetensors.torch import save_file

    Path(out_dir).mkdir(parents = True, exist_ok = True)
    state = {f"transformer.{k}": v.to("cpu").contiguous() for k, v in layers.items()}
    metadata = {"format": "pt"}
    if adapter_config:
        packed = {
            f"transformer.{key}": list(value) if isinstance(value, set) else value
            for key, value in adapter_config.items()
        }
        metadata["lora_adapter_metadata"] = json.dumps(packed, indent = 2, sort_keys = True)
    save_file(state, str(Path(out_dir) / DEFAULT_LORA_FILENAME), metadata = metadata)


def run_h3_lora_training(
    config: DiffusionLoraConfig,
    *,
    on_event: Optional[EventCb] = None,
    should_stop: Optional[StopCb] = None,
) -> str:
    """Train a MiniMax-H3 joint video + audio LoRA from a clip dataset and export it."""
    cfg = config.normalized()
    if cfg.resolved_family != "minimax-h3":
        raise ValueError(f"This trainer is for minimax-h3, not {cfg.resolved_family!r}.")
    # Also checked in the preflight of the start route, which runs before GPU models are evicted; repeated so a direct call is refused too.
    reason = h3_train_unsupported_reason(cfg)
    if reason:
        raise ValueError(reason)
    # Normalised, not refused: the defaults do not match the clip loop and would 422 every request.
    cfg = replace(cfg, **train_recipe_overrides(cfg))

    import torch

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    save_on_stop = True

    def _check_stop() -> bool:
        nonlocal save_on_stop
        if should_stop is None:
            return False
        sig = should_stop()
        if not sig:
            return False
        if isinstance(sig, dict) and sig.get("save") is False:
            save_on_stop = False
        return True

    device = resolve_train_device()
    if device == "cuda" and not flow_bf16_trainable():
        raise ValueError(
            "This trainer requires a bfloat16-capable GPU (Ampere or newer); "
            "this CUDA device does not support bf16."
        )
    if device == "xpu" and not native_bf16_supported_xpu():
        raise ValueError(
            "This trainer requires a bfloat16-capable GPU; this XPU device does not "
            "support bf16 natively."
        )
    weight_dtype = torch.bfloat16 if device in ("cuda", "xpu") else torch.float32

    # A local MiniMax-H3 pipeline carries modular_model_index.json, not model_index.json.
    _assert_trusted_base_model(
        cfg.base_model,
        allow_modular = (cfg.resolved_family or "").strip().lower() in MODULAR_BASE_FAMILIES,
    )
    pairs = discover_clip_caption_pairs(
        cfg.data_dir, instance_prompt = cfg.instance_prompt, caption_column = cfg.caption_column
    )
    cfg = replace(cfg, train_steps = resolve_train_steps(cfg, len(pairs)), num_epochs = 0)
    _emit(
        on_event, "model_load_started", num_images = len(pairs), fetch_repo = training_fetch_repo(cfg)
    )
    if _check_stop():
        out_dir = Path(cfg.output_dir).expanduser()
        _emit(
            on_event, "complete", output_dir = str(out_dir), lora_path = None, stopped = True, steps_run = 0
        )
        return str(out_dir)

    perf_snap = _apply_perf_flags(cfg, device)
    try:
        return _train_h3(
            cfg, pairs, rng, device, weight_dtype, on_event, _check_stop, lambda: save_on_stop
        )
    finally:
        _restore_perf_flags(perf_snap)


# Bump when what a clip entry holds (or how it is encoded) changes.
_H3_CLIP_CACHE_VERSION = "2"


def _open_h3_cache(cfg, on_event):
    """The persistent conditioning cache for this run, or None (switched off, or unusable: never fatal)."""
    from core.training.diffusion_train_extras import (
        PersistentConditioningCache,
        compact_cache_namespace,
        effective_cond_cache_dir,
        source_revision,
    )

    root = effective_cond_cache_dir(getattr(cfg, "cond_cache_dir", None))
    if not root:
        return None
    try:
        # The conditioner, both VAEs and the tokenizer all come from the base pipeline, so its revision covers them.
        namespace = compact_cache_namespace(
            cfg.resolved_family, cfg.base_model, source_revision(cfg.base_model)
        )
        return PersistentConditioningCache(
            root,
            namespace,
            cfg.resolution,
            text_encoder = f"qwen3vl-hs{_H3_TEXT_ENCODER_LAYER}",
        )
    except Exception as exc:  # noqa: BLE001 -- the cache is an optimisation, never fatal
        _emit(on_event, "warning", message = f"conditioning cache disabled: {exc}")
        return None


def _pixel_aspect_key(path) -> tuple[str, ...]:
    """Empty for square pixels, so those entries stay valid; others were cached squeezed before the correction."""
    import av

    from core.inference.video_frames import pixel_aspect

    try:
        with open_clip(av, path) as container:
            aspect = pixel_aspect(container.streams.video[0])
    except Exception:  # noqa: BLE001 -- decode_clip raises the real error
        return ()
    return () if aspect == 1.0 else (f"par{aspect:.4f}",)


def _hdr_key(path) -> tuple[str, ...]:
    """Empty for SDR clips, so their cache entries stay valid; HDR clips were cached before the conversion."""
    import av

    from core.inference.video_color import hdr_transfer

    try:
        with open_clip(av, path) as container:
            next(
                container.decode(video = 0), None
            )  # some HEVC clips carry the HLG tag only in the frame data
            transfer = hdr_transfer(container.streams.video[0])
    except Exception:  # noqa: BLE001 -- decode_clip raises the real error
        return ()
    return (f"sdr{transfer}",) if transfer else ()


def _h3_clip_key(pcache, path, width, height, num_frames, num_audio_latents) -> Optional[str]:
    """Covers canvas, frames, fps, audio layout, pixel aspect and clip bytes; None if uncached or unreadable."""
    if pcache is None:
        return None
    try:
        return pcache.entry_key(
            "h3clip",
            _H3_CLIP_CACHE_VERSION,
            str(path),
            f"{width}x{height}",
            f"f{num_frames}",
            f"fps{H3_FPS}",
            f"sr{H3_AUDIO_SAMPLING_RATE}",
            f"ch{H3_AUDIO_CHANNELS}",
            f"a{num_audio_latents}",
            *_pixel_aspect_key(path),
            *_hdr_key(path),
        )
    except OSError:
        # decode_clip raises the real error for an unreadable clip.
        return None


def _cache_get(pcache, key):
    if pcache is None or key is None:
        return None
    try:
        return pcache.get(key)
    except Exception:  # noqa: BLE001 -- an unreadable entry is a miss
        return None


def _cache_put(pcache, key, tensors) -> None:
    if pcache is None or key is None:
        return
    try:
        pcache.put(key, tensors)
    except Exception:  # noqa: BLE001 -- disk-full etc.: the run still trains
        pass


def _check_h3_cache_budget(entry, n_clips: int, width: int, height: int) -> None:
    """Both VAEs are freed before the transformer loads, so an over-budget cache cannot fall back."""
    if _latent_cache_forced():
        return
    from core.training import diffusion_train_common as _train_common

    per_clip = int(sum(t.numel() * t.element_size() for t in entry))
    if _latent_cache_over_budget(per_clip, n_clips):
        budget = _train_common._LATENT_CACHE_BUDGET_BYTES
        raise ValueError(
            f"{n_clips} clips at {width}x{height} need about "
            f"{per_clip * n_clips / 1024**3:.1f} GiB of host memory for the "
            f"MiniMax-H3 latent cache, over the {budget / 1024**3:.0f} GiB budget. Train "
            f"on fewer clips or at a lower resolution, or set "
            f"UNSLOTH_DIFFUSION_FORCE_LATENT_CACHE=1 to cache them anyway."
        )


def _prepare_h3_conditioning(
    cfg,
    clip_paths,
    captions,
    device,
    on_event,
    _check_stop,
    *,
    width: int,
    height: int,
    num_frames: int,
    num_audio_latents: int,
):
    """Returns (caption_embeds, per-clip (video_a, video_b, audio)) or None on stop; warm cache
    skips conditioner/VAE loads, misses written back; RNG-isolated so warm and cold runs match."""
    import torch

    from core.training.diffusion_samples import isolated_sampling

    to_encode = sorted(set(captions))
    pcache = _open_h3_cache(cfg, on_event)
    caption_embeds: dict = {}
    clip_entries: dict = {}
    if pcache is not None:
        for cap in to_encode:
            hit = _cache_get(pcache, pcache.text_key(cap))
            if hit is not None:
                caption_embeds[cap] = hit[0]
        for i, path in enumerate(clip_paths):
            key = _h3_clip_key(pcache, path, width, height, num_frames, num_audio_latents)
            hit = _cache_get(pcache, key)
            if hit is not None:
                if not clip_entries:
                    # Every clip shares one canvas, so the first hit sizes the cache: refuse before holding the rest.
                    _check_h3_cache_budget(hit, len(clip_paths), width, height)
                clip_entries[i] = tuple(hit)
    warm = len(caption_embeds) == len(to_encode) and len(clip_entries) == len(clip_paths)

    if warm:
        _emit(
            on_event, "preparing", stage = "encode_prompts", done = len(to_encode), total = len(to_encode)
        )
        cache = [clip_entries[i] for i in range(len(clip_paths))]
        _check_h3_cache_budget(cache[0], len(clip_paths), width, height)
        _emit(
            on_event,
            "preparing",
            stage = "cache_latents",
            done = len(clip_paths),
            total = len(clip_paths),
        )
        return caption_embeds, cache

    # Phase 1: conditioning. The 63 GiB Qwen3-VL conditioner is resident here and nowhere else, and only when a
    # caption missed: a clip-only edit loads the VAE encoders alone, a caption-only edit the conditioner alone.
    text_loaded = len(caption_embeds) < len(to_encode)
    vaes_loaded = len(clip_entries) < len(clip_paths)
    with isolated_sampling(device, False):
        pipe = _load_conditioners(cfg, device, text = text_loaded, vaes = vaes_loaded)
        # A load can move the revision; what was served under the old namespace is dropped.
        if pcache is not None:
            fresh = _open_h3_cache(cfg, on_event)
            if fresh is not None and fresh.family != pcache.family:
                pcache = fresh
                caption_embeds.clear()
                clip_entries.clear()
                for cap in to_encode:
                    hit = _cache_get(pcache, pcache.text_key(cap))
                    if hit is not None:
                        caption_embeds[cap] = hit[0]
        for cap in to_encode:
            if cap not in caption_embeds:
                if not text_loaded:
                    # Only a namespace the load moved to can miss a caption the first lookup served.
                    pipe = _load_conditioners(cfg, device, text = True, vaes = False, pipe = pipe)
                    text_loaded = True
                caption_embeds[cap] = _encode_prompt(pipe, cap, device)
                if pcache is not None:
                    _cache_put(pcache, pcache.text_key(cap), (caption_embeds[cap],))
    caption_embeds = {cap: caption_embeds[cap] for cap in to_encode}
    _emit(on_event, "preparing", stage = "encode_prompts", done = len(to_encode), total = len(to_encode))
    pipe.text_encoder = None
    if getattr(pipe, "processor", None) is not None:
        pipe.processor = None
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "xpu":
        torch.xpu.empty_cache()
    for attr in _H3_VAE_COMPONENTS:
        module = getattr(pipe, attr, None)
        if module is not None:
            module.to(device)

    # Phase 2: clip latents.
    cache: list[tuple[Any, Any, Any]] = []
    for i, path in enumerate(clip_paths):
        key = _h3_clip_key(pcache, path, width, height, num_frames, num_audio_latents)
        entry = clip_entries.get(i)
        if entry is None:
            # A namespace the load moved to may already hold this clip.
            hit = _cache_get(pcache, key)
            entry = tuple(hit) if hit is not None else None
        if entry is None and not vaes_loaded:
            # The VAEs were skipped (every clip hit) until a namespace the load moved to missed one.
            with isolated_sampling(device, False):
                pipe = _load_conditioners(cfg, device, text = False, vaes = True, pipe = pipe)
            vaes_loaded = True
            for attr in _H3_VAE_COMPONENTS:
                module = getattr(pipe, attr, None)
                if module is not None:
                    module.to(device)
        if entry is None:
            frames, waveform = decode_clip(
                path,
                num_frames = num_frames,
                width = width,
                height = height,
                # Latents are cached from the opening window, so longer sources train only their first seconds.
                on_note = lambda message: _emit(on_event, "warning", message = message),
            )
            with isolated_sampling(device, False):
                video_a, video_b = _encode_video_stats(pipe.vae, frames, device)
                audio = _encode_audio_latents(pipe.audio_vae, waveform, device)
            if audio.shape[-1] != num_audio_latents:
                raise ValueError(
                    f"{Path(path).name} encoded to {audio.shape[-1]} audio latents, but the packed "
                    f"layout reserves {num_audio_latents} rows per channel."
                )
            entry = (video_a, video_b, audio)
            _cache_put(pcache, key, entry)
        if i == 0:
            _check_h3_cache_budget(entry, len(clip_paths), width, height)
        cache.append(entry)
        _emit(on_event, "preparing", stage = "cache_latents", done = i + 1, total = len(clip_paths))
        if _check_stop():
            return None
    del pipe
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "xpu":
        torch.xpu.empty_cache()
    return caption_embeds, cache


def _compile_h3_transformer(transformer, cfg, device, on_event, base_precision) -> bool:
    """int8 stays eager: this base is torchao weight-only (cannot trace); ``_should_compile`` answers for DiT's W8A8."""
    if base_precision == "int8":
        return False
    from core.training.diffusion_dit_trainer import _maybe_compile_transformer

    return _maybe_compile_transformer(
        transformer, cfg, base_precision == "nf4", device, on_event, base_precision
    )


def _train_h3(cfg, pairs, rng, device, weight_dtype, on_event, _check_stop, _save_on_stop):
    import torch
    import torch.nn.functional as F
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import cast_training_params
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    from core.training.diffusion_dit_trainer import (
        _compile_engagement_warning,
        _dynamo_compile_counters,
        _int8_quantize_base,
        _make_optimizer,
    )

    out_dir = Path(cfg.output_dir).expanduser()
    clip_paths = [p for p, _ in pairs]
    captions = [c for _, c in pairs]
    num_frames = H3_TRAIN_NUM_FRAMES
    latent_frames = h3_video_latent_frames(num_frames)
    num_audio_latents = h3_audio_latent_count(num_frames)

    # Phases 1-2 use the persistent cache if warm; canvas from first clip, rest cover-cropped.
    width, height = _dataset_canvas(clip_paths[0], cfg.resolution)
    latent_h, latent_w = height // H3_SPATIAL_COMPRESSION, width // H3_SPATIAL_COMPRESSION
    prepared = _prepare_h3_conditioning(
        cfg,
        clip_paths,
        captions,
        device,
        on_event,
        _check_stop,
        width = width,
        height = height,
        num_frames = num_frames,
        num_audio_latents = num_audio_latents,
    )
    if prepared is None:
        _emit(
            on_event,
            "complete",
            output_dir = str(out_dir),
            lora_path = None,
            stopped = True,
            steps_run = 0,
        )
        return str(out_dir)
    caption_embeds, cache = prepared

    # Phase 3: the denoiser.
    base_precision = cfg.base_precision if cfg.base_precision != "auto" else "nf4"
    if base_precision in ("fp8", "mxfp8"):
        raise ValueError(
            "MiniMax-H3 has no fp8 training path: its packed sequence mixes three modalities "
            "through one set of linears, so the activation range is not the per-family range "
            "the fp8 filter was measured against. Use nf4, int8 or bf16."
        )
    _emit(on_event, "model_load_started", fetch_repo = training_fetch_repo(cfg))
    transformer = _load_transformer(cfg, device, base_precision)
    transformer.requires_grad_(False)
    # DEFAULT_LORA_TARGETS here means "unset", so the family's own regex wins.
    targets: Any = (
        _H3_TARGETS
        if tuple(cfg.lora_target_modules) == DEFAULT_LORA_TARGETS
        else list(cfg.lora_target_modules)
    )
    transformer.add_adapter(
        LoraConfig(
            r = cfg.lora_rank,
            lora_alpha = cfg.lora_alpha,
            lora_dropout = cfg.lora_dropout,
            init_lora_weights = "gaussian",
            target_modules = targets,
        )
    )
    gc_budget = None
    if cfg.gradient_checkpointing:
        # Keeps as many blocks' activations as the card has room for after step 1; None = every block checkpointed.
        gc_budget = enable_budgeted_checkpointing(transformer, device)
        if gc_budget is None:
            enable_diffusion_gradient_checkpointing(transformer)
    cast_training_params(transformer, dtype = torch.float32)
    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    if not lora_params:
        raise ValueError(
            f"No LoRA target matched the MiniMax-H3 transformer for {targets!r}; the adapter "
            f"would train nothing."
        )
    if base_precision == "int8":
        # WITH the family: it excludes adaln_proj (runs at M = 1) and supplies the pad list.
        _int8_quantize_base(transformer, cfg.resolved_family, device = device)
        lora_params = [p for p in transformer.parameters() if p.requires_grad]

    ema = LoRAEMA(transformer, decay = cfg.ema_decay) if getattr(cfg, "ema_decay", 0.0) else None
    compiled = _compile_h3_transformer(transformer, cfg, device, on_event, base_precision)
    optimizer = _make_optimizer(lora_params, cfg.learning_rate)
    lr_sched = get_scheduler(
        cfg.lr_scheduler,
        optimizer = optimizer,
        num_warmup_steps = cfg.lr_warmup_steps,
        num_training_steps = cfg.train_steps,
    )
    video_shift = (
        float(cfg.flow_shift) if isinstance(cfg.flow_shift, (int, float)) else _H3_VIDEO_SHIFT
    )
    _emit(
        on_event,
        "model_load_completed",
        compiled = compiled,
        base_precision = base_precision,
        sequence_length = h3_packed_sequence_length(
            max(e.shape[1] for e in caption_embeds.values()), num_frames, height, width
        ),
    )

    transformer.train()
    patch = tuple(transformer.config.patch_size)
    from core.inference.host_pinning import host_pinning_allowed

    if device == "cuda" and host_pinning_allowed():

        def _pin_or_keep(t):
            try:
                return t.contiguous().pin_memory()
            except RuntimeError:
                return t

        cache = [tuple(_pin_or_keep(t) for t in entry) for entry in cache]
        caption_embeds = {cap: _pin_or_keep(t) for cap, t in caption_embeds.items()}
    # Packed layout depends only on caption length (fixed canvas).
    layouts: dict[int, tuple[dict, dict]] = {}
    index_sampler = PermutationBatchSampler(len(clip_paths), rng)
    autocast = (
        torch.autocast(device_type = device, dtype = torch.bfloat16)
        if device in ("cuda", "xpu")
        else nullcontext()
    )
    stopped = False
    running_loss = 0.0
    peak_gb = 0.0
    t_start = time.time()
    t_steady = None
    done = 0
    reset_training_peak_memory(device)
    budget_steps = BudgetedSteps(
        gc_budget,
        device,
        optimizer,
        warn = lambda message: _emit(on_event, "warning", message = message),
    )

    def _forward_backward(
        video_rows, audio_rows, embeds, timestep, timestep_indices, num_text, targets
    ):
        # The layout is looked up, not recorded: its device tensors are shared by every step.
        layout = layouts[num_text][1]
        target_video, target_audio = targets
        with autocast:
            pred_video, pred_audio = transformer(
                hidden_states = video_rows[None],
                audio_hidden_states = audio_rows[None],
                encoder_hidden_states = embeds,
                timestep = timestep,
                timestep_indices = timestep_indices,
                token_tags = layout["token_tags"],
                position_ids = layout["position_ids"],
                video_indices = layout["video_indices"],
                audio_indices = layout["audio_indices"],
                text_indices = layout["text_indices"],
                return_dict = False,
            )
            loss_video = F.mse_loss(pred_video[0].float(), target_video.float())
            loss_audio = F.mse_loss(pred_audio[0].float(), target_audio.float())
            # Unweighted: both streams share every adapted matrix.
            loss = loss_video + loss_audio
        (loss / cfg.gradient_accumulation_steps).backward()
        return loss, loss_video, loss_audio

    compile_watch = _dynamo_compile_counters() if compiled else None
    for opt_step in range(cfg.train_steps):
        optimizer.zero_grad(set_to_none = True)
        step_acc = video_acc = audio_acc = None
        budget_steps.start_step()
        for _ in range(cfg.gradient_accumulation_steps):
            index = index_sampler.next_batch(1)[0]
            video_a, video_b, audio_latents = cache[index]
            video_a = video_a.to(device, non_blocking = True)
            video_b = video_b.to(device, non_blocking = True)
            # A fresh posterior draw per step, exactly like encoding in the loop would give.
            clean_video = video_a + video_b * torch.randn_like(video_a)
            clean_audio = audio_latents.to(device, non_blocking = True)

            # ONE base u through BOTH shifts: the (video, audio) sigma pair the sampler visits.
            u = rng.random()
            sigma_video = _shifted_sigma(u, video_shift)
            sigma_audio = _shifted_sigma(u, _H3_AUDIO_SHIFT)

            noise_video = torch.randn_like(clean_video)
            noise_audio = torch.randn_like(clean_audio)
            noisy_video = (1.0 - sigma_video) * clean_video + sigma_video * noise_video
            noisy_audio = (1.0 - sigma_audio) * clean_audio + sigma_audio * noise_audio

            video_rows = _patchify(noisy_video, patch)
            audio_rows = noisy_audio.permute(0, 2, 1).reshape(-1, H3_AUDIO_LATENT_CHANNELS)
            # DATA-ward velocity: x0 = x_t + sigma * v, so the target is latents - noise.
            target_video = _patchify(clean_video - noise_video, patch)
            target_audio = (
                (clean_audio - noise_audio).permute(0, 2, 1).reshape(-1, H3_AUDIO_LATENT_CHANNELS)
            )

            embeds = caption_embeds[captions[index]].to(device, non_blocking = True).to(weight_dtype)
            num_text_tokens = embeds.shape[1]
            if num_text_tokens not in layouts:
                host_layout = _build_layout(
                    num_text_tokens,
                    latent_frames,
                    latent_h,
                    latent_w,
                    num_audio_latents,
                    patch,
                    "cpu",
                )
                layouts[num_text_tokens] = (
                    host_layout,
                    {
                        k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in host_layout.items()
                    },
                )
            host_layout, layout = layouts[num_text_tokens]
            timestep, timestep_indices = _row_timesteps(
                host_layout, num_text_tokens, 1.0 - sigma_video, 1.0 - sigma_audio, "cpu"
            )
            timestep = timestep.to(device, non_blocking = True)
            timestep_indices = timestep_indices.to(device, non_blocking = True)
            ga = cfg.gradient_accumulation_steps
            out = budget_steps.forward_backward(
                _forward_backward,
                (
                    video_rows,
                    audio_rows,
                    embeds,
                    timestep,
                    timestep_indices,
                    num_text_tokens,
                    (target_video, target_audio),
                ),
            )
            if out is OUT_OF_MEMORY:
                # Drop every device reference to the micro-batch first, so the rerun has a clean step's memory.
                out = video_rows = audio_rows = embeds = timestep = timestep_indices = None
                target_video = target_audio = clean_video = clean_audio = None
                noise_video = noise_audio = noisy_video = noisy_audio = video_a = video_b = None
                step_acc = video_acc = audio_acc = None
                outs = budget_steps.rerun(_forward_backward)
            else:
                outs = [out]
            for loss, loss_video, loss_audio in outs:
                step_acc = accumulate_loss(step_acc, loss, ga)
                video_acc = accumulate_loss(video_acc, loss_video, ga)
                audio_acc = accumulate_loss(audio_acc, loss_audio, ga)
            outs = out = None

        grad_norm = None
        if cfg.max_grad_norm and cfg.max_grad_norm > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, cfg.max_grad_norm))
        step_loss = loss_value(step_acc)
        step_video = loss_value(video_acc)
        step_audio = loss_value(audio_acc)
        budget_steps.before_update()
        optimizer.step()
        lr_sched.step()
        budget_steps.after_update()
        if ema is not None:
            ema.update(transformer)

        running_loss += step_loss
        done = opt_step + 1
        now = time.time()
        if done == 1:
            t_steady = now
        if compile_watch is not None:
            reason = _compile_engagement_warning(compile_watch, _dynamo_compile_counters())
            if reason:
                _emit(on_event, "warning", message = reason)
                compile_watch = None
        if done % cfg.log_every == 0 or done == cfg.train_steps:
            peak_gb = training_peak_memory_gb(device)
            per_step = cfg.gradient_accumulation_steps
            if t_steady is not None and done > 1:
                sps = round((done - 1) * per_step / max(now - t_steady, 1e-6), 3)
            else:
                sps = round(done * per_step / max(now - t_start, 1e-6), 3)
            _emit(
                on_event,
                "progress",
                step = done,
                total_steps = cfg.train_steps,
                loss = round(step_loss, 5),
                avg_loss = round(running_loss / done, 5),
                video_loss = round(step_video, 5),
                audio_loss = round(step_audio, 5),
                learning_rate = lr_sched.get_last_lr()[0],
                grad_norm = round(grad_norm, 5) if grad_norm is not None else None,
                samples_per_second = sps,
                peak_memory_gb = peak_gb or None,
            )
        if _check_stop():
            stopped = True
            break

    lora_path: Optional[str] = None
    ema_path: Optional[str] = None
    catalog_path: Optional[str] = None
    if not (stopped and not _save_on_stop()):
        layers = get_peft_model_state_dict(transformer)
        # Save the trained config so alpha survives the round trip; 'default' is the add_adapter name.
        adapter_config = dict(transformer.peft_config["default"].to_dict())
        _save_lora(str(out_dir), layers, adapter_config)
        lora_path = str(out_dir / DEFAULT_LORA_FILENAME)
        # The Video load's ``loras`` resolve through this catalog, family-gated by the sidecar written here.
        catalog_path = _publish_to_lora_catalog(lora_path, cfg, done)
        if ema is not None and ema.updates > 0:
            try:
                ema_dir = save_ema_adapter(
                    ema,
                    transformer,
                    lambda _pipe, d, l: _save_lora(d, l, adapter_config),
                    str(out_dir),
                )
                ema_path = str(Path(ema_dir) / DEFAULT_LORA_FILENAME)
            except Exception as exc:  # noqa: BLE001 -- the primary adapter is already saved
                _emit(on_event, "warning", message = f"EMA adapter save failed: {exc}")
    _emit(
        on_event,
        "complete",
        output_dir = str(out_dir),
        lora_path = lora_path,
        ema_path = ema_path,
        catalog_path = catalog_path,
        family = cfg.resolved_family,
        base_model = cfg.base_model,
        stopped = stopped,
        steps_run = done if cfg.train_steps else 0,
        wall_seconds = round(time.time() - t_start, 1),
    )
    return str(out_dir)


def _dataset_canvas(clip_path: str, short_edge: int) -> tuple[int, int]:
    """The one canvas the run trains on, from the first clip's DISPLAYED aspect ratio."""
    import av

    from core.inference.video_frames import pixel_aspect

    with open_clip(av, clip_path) as container:
        stream = container.streams.video[0]
        source_w = stream.codec_context.width * pixel_aspect(stream)
        source_h = int(stream.codec_context.height)
        # A rotated clip's coded size differs from its displayed size; the matrix travels per frame.
        theta = 0
        try:
            frame = next(container.decode(video = 0), None)
            if frame is not None:
                theta = display_rotation_degrees(frame, stream)
        except Exception:  # noqa: BLE001 -- an undecodable first frame is decode_clip's error to raise
            theta = 0
    if theta in (90, 270):
        source_w, source_h = source_h, source_w
    return h3_train_canvas(source_w, source_h, short_edge = short_edge)
