# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Flow-matching LoRA training for the rectified-flow DiT families.

Image: FLUX.1-dev, FLUX.2 (dev + Klein), FLUX.3 Klein, Qwen-Image, Qwen-Image-2.1, Z-Image, Krea 2. Video: LTX-2 and
Wan2.2-TI2V-5B (from a still-image dataset; see the ``_LTX2_TARGETS`` and ``_WAN_TARGETS`` blocks for what a video family adds).

These are rectified-flow transformers, not the SDXL U-Net, so they share only the plumbing in
``diffusion_train_common`` (config, dataset discovery, events, stop, publishing). The training math
here is flow matching: sample a sigma with the logit-normal density used by the diffusers dreambooth
scripts, form ``noisy = (1 - sigma) * latents + sigma * noise``, predict the velocity, and regress
it onto ``target = noise - latents``. The per-family differences (latent normalisation + packing,
the transformer forward signature, embedding collation, and the LoRA save entrypoint) live in small
``_FamilySpec`` objects; the loop itself is family-agnostic. Verified against diffusers 0.38.0.

Memory: the text encoder(s) are the largest module (T5-XXL ~9 GB for FLUX, Qwen2.5-VL ~7 GB for
Qwen-Image, Qwen3 for Z-Image), so captions are encoded ONCE up front and the encoders are freed
before the loop. VAE latents are likewise precomputed into a small CPU cache (``cache_latents``) and
the VAE freed: the cache stores the posterior's affine parameters (mean/std folded through the
family's latent normalisation), so every step still draws a fresh VAE sample --
distribution-identical to encoding in the loop, without keeping the VAE resident or paying a
per-step encode. The transformer trains as a QLoRA (nf4) adapter by default with gradient
checkpointing and fused AdamW, so only the (small) LoRA params + optimizer state and the frozen
4-bit base sit in VRAM during the loop.
"""

from __future__ import annotations

import gc
import math
import os
import random
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from core.training.diffusion_block_swap import (
    block_swap_error,
    block_swap_explicit_off,
    block_swap_request,
    swap_lowp_mode,
    compile_swapped_blocks,
    install_dit_block_swap,
    int8_w8a8_for_run,
    reset_block_swaps,
    rocm_w8a8_train_opt_in,
)
from core.training.diffusion_gc_budget import (
    StepReplay,
    enable_budgeted_checkpointing,
    is_out_of_memory,
    plan_from_device,
    step_down_message,
)
from core.training.diffusion_load_progress import report_model_load_progress
from core._torchao_stub import is_stubbed, torch_is_rocm
from core.training.diffusion_train_common import (
    AUTO_FLOW_SHIFT_FAMILIES,
    DEFAULT_LORA_FILENAME,
    DEFAULT_LORA_TARGETS,
    DiffusionLoraConfig,
    EventCb,
    LATENT_CACHE_OVER_BUDGET,
    MODULAR_BASE_FAMILIES,
    StopCb,
    enable_diffusion_gradient_checkpointing,
    TrainingPeakMemory,
    resume_steps_left,
    make_lora_optimizer,
    recorded_optimizer_class,
    _apply_perf_flags,
    _assert_trusted_base_model,
    _emit,
    training_fetch_repo,
    _latent_cache_forced,
    _latent_cache_over_budget,
    _plan_cache_variants,
    _publish_to_lora_catalog,
    _restore_perf_flags,
    bucket_groups,
    discover_image_caption_pairs,
    dit_fp16_dense_reason,
    dit_fp16_compile_ok,
    dit_fp16_fallback,
    has_functional_torchao,
    flow_bf16_trainable,
    native_bf16_supported_xpu,
    PermutationBatchSampler,
    plan_image_canvases,
    repo_is_prequantized,
    resolve_bucketing,
    resolve_train_device,
    resolve_train_steps,
    restore_resume_state,
    write_resume_checkpoint,
)
from core.training.diffusion_checkpoint import (
    clear_own_checkpoints,
    discard_preexisting_checkpoints,
    retire_own_checkpoints,
    resumed_into_this_dir,
    snapshot_checkpoints,
    identity_for_config,
    with_cache_mode,
    with_int8_kernel,
    with_resolved_base_precision,
    with_world_size,
    with_resolved_dit,
    with_resolved_revision,
    preflight_resume,
    recorded_base_precision,
)
from core.training.diffusion_samples import (
    discard_samples,
    euler_flow_sample,
    isolated_sampling,
    plan_samples,
    run_sample_round,
)
from core.training.diffusion_dit_fp16 import MAX_CONSECUTIVE_SKIPS as FP16_MAX_CONSECUTIVE_SKIPS
from core.training.diffusion_train_extras import (
    BucketBatchSampler,
    LoRAEMA,
    accumulate_loss,
    cover_resize_dims,
    loss_value,
    oriented_image_size,
    PersistentConditioningCache,
    save_ema_adapter,
)

# FLUX / Qwen double-stream blocks also carry added-kv projections; Z-Image is single-stream.
_FLUX_TARGETS = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
)
_QWEN_TARGETS = _FLUX_TARGETS
# Attention + SwiGLU (DiffSynth-Studio's Z-Image recipe); old attention-only runs keep theirs on resume.
_ZIMAGE_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3")
# Krea 2 authors' defaults (attn + SwiGLU + projector + embedders); long runs: attention only.
_KREA2_TARGETS = (
    "img_in",
    "final_layer.linear",
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "to_gate",
    "ff.up",
    "ff.down",
    "text_fusion.projector",
    "txt_in.linear_1",
    "txt_in.linear_2",
    "time_embed.linear_1",
    "time_embed.linear_2",
    "time_mod_proj",
)


def _select_lora_targets(
    cfg_targets: tuple[str, ...], spec_targets: tuple[str, ...]
) -> tuple[str, ...]:
    """The generic DEFAULT_LORA_TARGETS means unset, so the family's targets apply; other tuples win."""
    if tuple(cfg_targets) == DEFAULT_LORA_TARGETS:
        return tuple(spec_targets)
    return tuple(cfg_targets)


@dataclass
class _FamilySpec:
    """Everything the shared loop needs that differs by family."""

    family: str
    lora_targets: tuple[str, ...]
    # bf16 only (Z-Image overflows fp16 and its RoPE/embedder run in fp32).
    force_bf16: bool
    # A family covering several sizes (flux.2-klein 4B/9B) must use _dense_bf16_gb.
    dense_bf16_gb: float
    # Phased load: the transformer never coexists with the text encoders + VAE.
    load_conditioners: Callable[..., tuple[Any, Any]]
    load_transformer: Callable[..., Any]
    # Encode a list of captions -> a per-caption tuple of CPU tensors (the family's embeds).
    encode_prompts: Callable[..., list[tuple]]
    # Encode a pixel tensor [B,3,H,W] in [-1,1] -> latents (family-normalised, on device).
    encode_latents: Callable[..., Any]
    # (A, B) posterior params so a per-step sample is A + B * randn; B is None if deterministic.
    encode_latent_stats: Callable[..., tuple]
    # pad_to pins a fixed text length for variable-length embeds (compile).
    collate: Callable[..., tuple]
    # Returns model_pred aligned with target = noise - latents.
    forward: Callable[..., Any]
    # Save the LoRA in diffusers format via the family pipeline's save_lora_weights.
    save: Callable[..., None]
    # (vae, h, w) -> (latent shape, packed seq len for the shift), and latents -> pixels. None = no sampling path.
    latent_shape: Optional[Callable[..., tuple]] = None
    decode_latents: Optional[Callable[..., Any]] = None
    sample_forward_kwargs: Optional[dict] = None
    # cfg -> FlowMatchEuler scheduler. None = load scheduler/ (only valid if it IS FlowMatchEuler; Wan ships UniPC).
    training_scheduler: Optional[Callable[..., Any]] = None
    conditioning_key: Optional[Callable[..., str]] = None
    # Cached caption -> True when an older version may have stored it cut short; such captions have their own key.
    text_maybe_cut: Optional[Callable[[tuple], bool]] = None
    dit_source: Optional[Callable[..., tuple]] = None
    # Saver takes ``adapter_metadata``; without it diffusers' loader assumes lora_alpha == rank.
    save_takes_metadata: bool = False
    # (scheduler config, cfg) -> the dynamic-shift mu the "auto" sigma table uses; None pins max_shift.
    training_mu: Optional[Callable[..., Optional[float]]] = None
    # Timestep density scheme; "none" (uniform) where the reference trainer draws u uniformly (FLUX.3).
    timestep_density: str = "logit_normal"
    # Runs after add_adapter (so LoRA init draws stay unchanged) and before quantization, block swap and the optimizer.
    after_adapter: Optional[Callable[..., Any]] = None
    # cfg -> the VAE ``load_conditioners`` returns, on its own. None: the text encoders load even when every text is cached.
    # MOSS stays None: loading its encoder draws random numbers, so skipping it would change the run.
    load_vae: Optional[Callable[..., Any]] = None


def _gather_sigmas(sigma_table, indices, device, dtype, n_dim):
    """Gathers by index, so sigma_table must stay aligned with the timesteps the indices were drawn from."""
    sigma = sigma_table[indices].to(device = device, non_blocking = True).to(dtype = dtype).flatten()
    while sigma.ndim < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def _unshifted_sigmas(scheduler):
    """Uniform u before any init-time static shift, as ``FlowMatchEulerDiscreteScheduler.__init__`` builds it."""
    import numpy as np
    import torch

    sc = scheduler.config
    if getattr(sc, "use_dynamic_shifting", False) or float(getattr(sc, "shift", 1.0) or 1.0) == 1.0:
        return scheduler.sigmas
    n = int(sc.num_train_timesteps)
    u = torch.from_numpy(np.linspace(1, n, n, dtype = np.float32)[::-1].copy()) / n
    return u.to(scheduler.sigmas.dtype)


def _training_sigma_table(
    scheduler,
    flow_shift,
    mu = None,
):
    """None: the scheduler's own sigmas. "auto": the inference distribution, which dynamic-shifting
    schedulers never bake into ``sigmas`` (Qwen pins mu = max_shift = log 3; ``mu`` overrides that pin with
    the family's resolution-dependent value). A number: the effective shift s*u/(1+(s-1)*u) on unshifted u
    (musubi/kohya); applying it on top of a baked-in shift is WRONG."""
    sigmas = scheduler.sigmas
    if flow_shift is None:
        return sigmas
    if flow_shift == "auto":
        sc = scheduler.config
        if not getattr(sc, "use_dynamic_shifting", False):
            return sigmas  # static-shift family: its init already baked the shift in
        if mu is None:
            mu = float(getattr(sc, "max_shift", None) or math.log(3.0))
        shifted = scheduler.time_shift(mu, 1.0, sigmas)
        if getattr(sc, "shift_terminal", None):
            # Stretch must see the full descending table, never a batch.
            shifted = scheduler.stretch_shift_to_terminal(shifted)
        return shifted
    s = float(flow_shift)
    u = _unshifted_sigmas(scheduler)
    if s == 1.0:
        return u
    return s * u / (1.0 + (s - 1.0) * u)


def _bell_loss_weights(num_train_timesteps):
    """bsmntw-style bell loss-weight table over the training schedule: a Gaussian bell centered
    mid-schedule, floored at 0 and normalized to mean 1 (so the expected loss scale is
    unchanged). Indexed by round(sigma * num_train_timesteps)."""
    import torch

    steps = num_train_timesteps
    t = torch.arange(steps, dtype = torch.float32)
    w = torch.exp(-2.0 * ((t - steps / 2) / steps) ** 2)
    w = w - w.min()
    return w * (steps / w.sum())


def _sample_timesteps(
    scheduler,
    batch_size,
    device,
    density = "logit_normal",
):
    """Density timestep sampling; returns (timesteps, indices) into the scheduler's schedule."""
    from diffusers.training_utils import compute_density_for_timestep_sampling

    u = compute_density_for_timestep_sampling(
        weighting_scheme = density,
        batch_size = batch_size,
        logit_mean = 0.0,
        logit_std = 1.0,
        mode_scale = 1.29,
    )
    num_train = scheduler.config.num_train_timesteps
    indices = (u * num_train).long().clamp(0, num_train - 1)
    # Gather on host then one async copy; device-table indexing with host indices blocks.
    timesteps = scheduler.timesteps[indices].to(device, non_blocking = True)
    return timesteps, indices


def _empty_device_cache(device) -> None:
    import torch
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "xpu":
        torch.xpu.empty_cache()


def _encoders_to_device(pipe, device) -> None:
    """A QLoRA load leaves text encoders on CPU, so move them; a 4-bit encoder already placed is skipped. Encoders
    that do not fit in free VRAM stream their layers through the card instead (diffusion_te_stream)."""
    from core.training.diffusion_te_stream import STREAMER_ATTR, place_text_encoders

    place_text_encoders(pipe, device)
    for attr in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        enc = getattr(pipe, attr, None)
        if enc is None or getattr(enc, STREAMER_ATTR, None) is not None:
            continue
        try:
            enc.to(device)
        except (ValueError, RuntimeError, NotImplementedError):
            pass


def _bnb_4bit_config():
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    import torch
    return DiffusersBnb(
        load_in_4bit = True,
        bnb_4bit_quant_type = "nf4",
        bnb_4bit_compute_dtype = torch.bfloat16,
        # Double quant re-quantizes absmax scales to 8-bit, saving ~0.4 bits/param at no fidelity cost.
        bnb_4bit_use_double_quant = True,
    )


# Alias kept for callers; the heuristic moved to diffusion_train_common for config validation.
_repo_is_prequantized = repo_is_prequantized


def _load_quantized_transformer(
    transformer_cls,
    cfg,
    device,
    subfolder = "transformer",
):
    """Load ``cfg.base_model``'s transformer subfolder as a trainable nf4 QLoRA module."""
    import torch
    return transformer_cls.from_pretrained(
        cfg.base_model,
        subfolder = subfolder,
        quantization_config = _bnb_4bit_config(),
        device_map = {"": device},
        torch_dtype = torch.bfloat16,
        token = cfg.hf_token,
    )


def _load_pipe_without_transformer(pipe_cls, cfg, device):
    """Load a pipeline for conditioning only: ``transformer = None`` skips the multi-GB denoiser
    entirely (the documented diffusers pattern), leaving just the text encoders + tokenizers +
    VAE + scheduler. The transformer loads later, after these are freed."""
    import torch

    pipe = pipe_cls.from_pretrained(
        cfg.base_model,
        transformer = None,
        torch_dtype = torch.bfloat16,
        token = cfg.hf_token,
    )
    # Stays on host until the text encoders are freed (never resident beside them).
    pipe.vae.to(dtype = torch.float32)
    return pipe, pipe.vae


def _load_vae(
    cfg,
    dtype = "bfloat16",
    live_cache = False,
):
    """The VAE alone, bit for bit the one ``load_conditioners`` returns: read at ``dtype``, then fp32.
    ``live_cache``: for the families whose loader follows a cache-folder change."""
    import torch
    from diffusers import AutoModel

    kwargs = {}
    if live_cache:
        from utils.hf_cache_settings import active_hf_hub_cache
        kwargs["cache_dir"] = active_hf_hub_cache()
    vae = AutoModel.from_pretrained(
        cfg.base_model,
        subfolder = "vae",
        torch_dtype = getattr(torch, dtype),
        token = cfg.hf_token,
        **kwargs,
    )
    return vae.to(dtype = torch.float32)


def _load_dit_transformer(
    transformer_cls,
    cfg,
    device,
    base_precision,
    subfolder = "transformer",
):
    """Load the transformer alone in the resolved ``base_precision``. nf4: a prequant (bnb-4bit)
    repo carries its quantization config and loads 4-bit as-is, while a dense base is quantized
    to nf4 on the fly; the memory floor. bf16 / fp8 / mxfp8: the dense transformer, converted AFTER the LoRA
    attaches (fp8 stores its frozen linears in e4m3, about half the bf16 weight memory; mxfp8 keeps bf16 storage).
    int8: the dense transformer quantized in place to torchao weight-only int8 (the
    PEFT-attachable scheme), roughly halving the bf16 weight footprint."""
    import torch

    if base_precision == "nf4":
        if not repo_is_prequantized(cfg.base_model):
            return _load_quantized_transformer(transformer_cls, cfg, device, subfolder)
        transformer = transformer_cls.from_pretrained(
            cfg.base_model,
            subfolder = subfolder,
            torch_dtype = torch.bfloat16,
            token = cfg.hf_token,
        )
        # A prequant load is already device-placed by bitsandbytes.
        if not getattr(transformer, "is_loaded_in_4bit", False):
            transformer = transformer.to(device)
        return transformer

    if base_precision == "fp8":
        transformer = _load_fp8_prequant_transformer(transformer_cls, cfg, device)
        if transformer is not None:
            return transformer

    # int8 quantizes AFTER the LoRA attaches: quantizing first makes peft dispatch TorchaoLoraLinear, whose peft-0.18
    # constructor rejects the torchao-0.16 config API (peft 0.19+ accepts it; the order works for both).
    transformer = transformer_cls.from_pretrained(
        cfg.base_model,
        subfolder = subfolder,
        torch_dtype = torch.bfloat16,
        token = cfg.hf_token,
    )
    # int8 / fp8 stay on host: their conversions stream Linears to device so the bf16 base is never whole in VRAM.
    return transformer if base_precision in ("int8", "fp8") else transformer.to(device)


def _load_fp8_prequant_transformer(transformer_cls, cfg, device):
    """Hosted fp8 denoiser as fp8 base (skips bf16 download); None if unmapped or load fails."""
    import logging

    from core.training.diffusion_fp8_prequant import load_fp8_transformer, resolve_fp8_checkpoint

    log = logging.getLogger(__name__)
    path = resolve_fp8_checkpoint(
        getattr(cfg, "resolved_family", None), cfg.base_model, cfg.hf_token, logger = log
    )
    if path is None:
        return None
    try:
        transformer = load_fp8_transformer(
            transformer_cls, cfg.base_model, path, device, hf_token = cfg.hf_token
        )
    except Exception as exc:  # noqa: BLE001 -- the dense path still works
        log.warning("fp8 prequant: %s did not load (%s); loading bf16", path, exc)
        gc.collect()
        return None
    transformer._studio_fp8_prequant_path = path
    log.info("fp8 base loaded from the pre-quantized checkpoint %s", path)
    return transformer


def _int8_quantize_base(
    transformer,
    family: Optional[str] = None,
    device = None,
) -> None:
    """Passing family keeps training and inference on one exclusion list, else the first forward raises. With device,
    a host-resident base moves to it one module at a time as it quantizes (peak = int8 base + one bf16 Linear)."""
    from core.inference.diffusion_transformer_quant import (
        _quiet_config,
        exclude_tokens_for_scheme,
        make_filter_fn,
    )
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    # Int8WeightOnlyConfig defaults to set_inductor_config=True, process-wide, and the trainer compiles next.
    quantize_(
        transformer,
        _quiet_config(Int8WeightOnlyConfig),
        filter_fn = make_filter_fn(
            512, exclude_name_tokens = exclude_tokens_for_scheme("int8", family, baked = True)
        ),
        **({} if device is None else {"device": device}),
    )
    # No small-M padding: it guards torch._int_mm (W8A8 only) and refuses weight-only Linears (broke minimax-h3 load).
    if device is not None:
        # quantize_ moves every module it visits; this catches anything outside its walk (root params / buffers).
        transformer.to(device)
        gc.collect()
        _empty_device_cache(device)


INT8_TRAIN_ENV = "UNSLOTH_DIFFUSION_INT8_TRAIN"


def _int8_w8a8(cfg = None) -> bool:
    """int8 trains on the frozen W8A8 base (``diffusion_frozen_int8``): it traces, so the run compiles, where torchao
    weight-only int8 runs eager (L4, Qwen-Image-2.1 512 px: 0.57 vs 1.25 s/step, bf16 0.87).
    UNSLOTH_DIFFUSION_INT8_TRAIN=weight-only keeps the torchao base. Unset, a resume continues the int8 kernel its
    bundle trained on; an int8 bundle without the record trained weight-only (block swap shares this decision)."""
    return int8_w8a8_for_run(cfg)


def _apply_int8_w8a8(
    transformer,
    on_event,
    family: Optional[str] = None,
    device = None,
) -> bool:
    """Frozen W8A8 int8 base after add_adapter, streamed onto ``device``; False (caller keeps torchao) on failure."""
    import torch

    from core.training.diffusion_frozen_int8 import FrozenInt8Linear, convert_frozen_int8

    try:
        dev = torch.device(device) if device is not None else next(transformer.parameters()).device
        if dev.type == "cuda":
            # int8 probe on the operands' card; failure falls back before any layer is touched.
            decline = _int8_gemm_decline(dev)
            if decline:
                raise RuntimeError(decline)
            if not _int8_mm_probe_ok(dev):
                raise RuntimeError("torch._int_mm does not run on this GPU")
        names = {fqn for fqn, _ in _lowp_targets(transformer, _fp8_module_filter, family)}
        done, failed = convert_frozen_int8(transformer, names, device = device)
        if not done:
            raise RuntimeError("no eligible linear layers")
        if device is not None:
            transformer.to(device)
        gc.collect()
        _empty_device_cache(dev.type)
        _emit(
            on_event,
            "warning",
            message = f"int8 W8A8: {done} frozen linears ({failed} kept)",
        )
        return True
    except Exception as exc:  # noqa: BLE001 -- no int8 GEMM here: fall back to the torchao weight-only base
        if any(isinstance(m, FrozenInt8Linear) for m in transformer.modules()):
            # Partial int8 conversion must raise: a mixed base would pass as weight-only int8.
            raise ValueError(
                f"int8 W8A8 failed after converting part of the base ({exc}); "
                "use base_precision='nf4' or 'auto'."
            ) from exc
        _emit(on_event, "warning", message = f"int8 W8A8 unavailable, using weight-only int8: {exc}")
        return False


def _build_int8_base(
    transformer,
    on_event,
    cfg,
    device = None,
    fp16_amp: bool = False,
) -> bool:
    """True if W8A8, False if torchao weight-only. fp16 and ROCm raise instead (Windows-ROCm quantize_ is a no-op)."""
    if _int8_w8a8(cfg) and _apply_int8_w8a8(
        transformer, on_event, cfg.resolved_family, device = device
    ):
        return True
    if fp16_amp:
        raise ValueError(
            "int8 W8A8 could not be built on this GPU; use base_precision='nf4' or 'auto'."
        )
    if torch_is_rocm():
        raise ValueError(
            "int8 W8A8 could not be built on this ROCm GPU (int8 GEMM probe failed or no eligible linear layers), "
            "and torchao weight-only int8 is not supported on ROCm; use base_precision='nf4', 'bf16', or 'auto'."
        )
    _int8_quantize_base(transformer, cfg.resolved_family, device = device)
    return False


# Small-M linears stay bf16 (casts outweigh GEMM); final_layer is Krea 2's output projection.
_LOWP_EXTRA_EXCLUDE_TOKENS = ("final_layer",)


def _lowp_exclude_tokens(family: Optional[str] = None) -> tuple[str, ...]:
    from core.inference.diffusion_transformer_quant import exclude_tokens_for_scheme
    return tuple(exclude_tokens_for_scheme("int8", family, baked = True)) + _LOWP_EXTRA_EXCLUDE_TOKENS


def _lowp_module_filter(
    mod,
    fqn: str,
    align: int,
    exclude_tokens: tuple[str, ...] = (),
) -> bool:
    import torch.nn as nn

    if not isinstance(mod, nn.Linear):
        return False
    if "lora_" in fqn:
        return False
    if fqn.endswith("proj_out") or ".proj_out." in fqn:
        return False
    name = fqn.lower()
    if any(tok in name for tok in exclude_tokens):
        return False
    return mod.in_features % align == 0 and mod.out_features % align == 0


def _fp8_module_filter(
    mod,
    fqn: str,
    exclude_tokens: tuple[str, ...] = (),
) -> bool:
    """Dims divisible by 16 (the diffusers FLUX2 reference filter)."""
    return _lowp_module_filter(mod, fqn, 16, exclude_tokens)


def _in_repeated_blocks(transformer, module_filter):
    """Restrict the filter to the regionally compiled ``_repeated_blocks`` (if any)."""
    names = set(getattr(transformer, "_repeated_blocks", None) or ())
    prefixes = tuple(
        f"{fqn}." for fqn, mod in transformer.named_modules() if mod.__class__.__name__ in names
    )
    if not prefixes:
        return module_filter
    return lambda mod, fqn: fqn.startswith(prefixes) and module_filter(mod, fqn)


def _lowp_targets(transformer, base_filter, family: Optional[str]) -> list:
    tokens = _lowp_exclude_tokens(family)
    keep = _in_repeated_blocks(transformer, lambda mod, fqn: base_filter(mod, fqn, tokens))
    return [
        (fqn, mod)
        for fqn, mod in transformer.named_modules()
        if not getattr(mod, "_studio_lowp", None) and keep(mod, fqn)
    ]


def _require_lowp_modules(transformer, mode: str) -> bool:
    """Raises when nothing converted (FLUX.1 / LTX-2 on torchao 0.17, all biased), so bf16 is recorded."""
    if not any(getattr(mod, "_studio_lowp", None) == mode for mod in transformer.modules()):
        raise RuntimeError("no eligible linear layers")
    return True


def _convert_fp8(
    transformer,
    family: Optional[str] = None,
    device = None,
) -> bool:
    """Frozen base linears to weight-cached fp8 (``diffusion_frozen_fp8``): rowwise float scales, as DiT activation
    outliers (Z-Image ~2.7e6) crush a tensorwise one. With ``device``, host Linears are quantized on it one at a time."""
    from core.training.diffusion_frozen_fp8 import convert_frozen_fp8

    _, failed = convert_frozen_fp8(
        transformer,
        {fqn for fqn, _ in _lowp_targets(transformer, _fp8_module_filter, family)},
        device = device,
    )
    transformer._studio_fp8_failed = failed
    return _require_lowp_modules(transformer, "fp8")


def _probe_lowp(
    convert,
    transformer,
    device = None,
) -> None:
    """Tiny fwd+bwd probe on 48 unaligned rows; an unverified arch falls back to bf16 at load."""
    import torch
    import torch.nn as nn

    if device is not None:
        device = torch.device(device)
    else:
        try:
            device = next(transformer.parameters()).device
        except StopIteration:
            return
    if device.type != "cuda":
        return

    class _Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.ff = nn.Linear(64, 64, bias = False)

        def forward(self, x):
            return self.ff(x)

    # Forked RNG: the probe's init + randn run after the seed and would shift the noise / timestep draws vs bf16.
    with torch.random.fork_rng(devices = [device]):
        probe = _Probe().to(device = device, dtype = torch.bfloat16).requires_grad_(False)
        convert(probe)
        x = torch.randn(1, 48, 64, device = device, requires_grad = True)
        with torch.autocast("cuda", dtype = torch.bfloat16):
            y = probe(x)
        y.float().sum().backward()
        torch.cuda.synchronize(device)
    if not (torch.isfinite(y).all() and torch.isfinite(x.grad).all()):
        raise RuntimeError("probe GEMM returned non-finite values")


def _lowp_swap_spec(
    transformer, mode: Optional[str], family: Optional[str], device
) -> Optional[dict]:
    """Lowp spec for install_dit_block_swap; no fallback: a failed GEMM probe refuses the run."""
    if mode is None:
        return None
    import torch

    if mode == "fp8":
        from core.training.diffusion_fp8_prequant import dequantize_placeholders
        from core.training.diffusion_frozen_fp8 import convert_frozen_fp8 as convert

        probe = lambda: _probe_lowp(_convert_fp8, None, device)  # noqa: E731
        finish = dequantize_placeholders
    else:
        from core.training.diffusion_frozen_int8 import convert_frozen_int8 as convert
        def probe():
            decline = _int8_gemm_decline(device)
            if decline:
                raise RuntimeError(decline)
            a = torch.ones((32, 32), dtype = torch.int8, device = _concrete_device(device))
            torch._int_mm(a, a.t())

        finish = None
    try:
        probe()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"block_swap with base_precision={'fp8' if mode == 'fp8' else 'int8'}: this GPU's {mode} GEMM probe "
            f"failed ({exc}). Use base_precision='bf16' with block_swap."
        ) from exc
    targets = {fqn for fqn, _ in _lowp_targets(transformer, _fp8_module_filter, family)}

    def _convert(model, names, dev):
        done, failed = convert(model, names, device = dev)
        return done, failed

    return {"mode": mode, "targets": targets, "convert": _convert, "finish": finish}


class Fp8FallbackDoesNotFit(RuntimeError):
    """The fp8 conversion failed and the rest of the base, still on the host in bf16, does not fit the card."""


# Headroom the bf16 fallback must leave on the card beyond the host-resident weights (activations, optimizer).
_FP8_FALLBACK_MARGIN = 1.15
_FP8_FALLBACK_RESERVE = 1 << 30


def _host_bytes(module) -> int:
    return sum(
        t.numel() * t.element_size()
        for t in (*module.parameters(), *module.buffers())
        if t.device.type == "cpu"
    )


def _bf16_fallback_fits(transformer, device) -> bool:
    """Whether moving the host-resident rest of the base onto ``device`` leaves headroom to train; unknown: yes."""
    try:
        import torch
        if torch.device(device).type != "cuda":
            return True
        free = torch.cuda.mem_get_info(torch.device(device))[0]
    except Exception:  # noqa: BLE001
        return True
    return _host_bytes(transformer) * _FP8_FALLBACK_MARGIN + _FP8_FALLBACK_RESERVE <= free


def _apply_fp8_training(
    transformer,
    on_event,
    family: Optional[str] = None,
    device = None,
) -> bool:
    """fp8 compute + storage for the frozen base, after add_adapter. Never fatal: falls back to bf16. With ``device``
    a host-resident base is quantized onto it Linear by Linear (peak: the fp8 base plus one bf16 Linear), then the
    rest (norms, embedders, excluded Linears, the adapter) follows."""
    from core.training.diffusion_fp8_prequant import dequantize_placeholders
    try:
        _probe_lowp(_convert_fp8, transformer, device)
        converted = _convert_fp8(transformer, family, device)
        # A prequant base's fp8 layers the conversion did not take stay bf16, as on the dense path.
        dequantize_placeholders(transformer)
        failed = getattr(transformer, "_studio_fp8_failed", 0)
        if failed:
            _emit(
                on_event,
                "warning",
                message = f"fp8: {failed} layer(s) could not be converted and stay bf16.",
            )
        import torch

        if device is not None:
            transformer.to(device)
            gc.collect()
        kind = next(transformer.parameters()).device.type
        if kind == "cuda":
            torch.cuda.empty_cache()
        elif kind == "xpu":
            torch.xpu.empty_cache()
        return converted
    except Exception as exc:  # noqa: BLE001 -- fp8 is an optimisation, never fatal
        dequantize_placeholders(transformer)
        if device is not None:
            if not _bf16_fallback_fits(transformer, device):
                # The host-first load fits where the bf16 base never did; the caller reloads nf4 instead.
                raise Fp8FallbackDoesNotFit(str(exc)) from exc
        if any(getattr(m, "_studio_lowp", None) == "fp8" for m in transformer.modules()):
            # Failed partway (an OOM between or inside layers): the caller would record this mixed base as bf16.
            raise ValueError(
                f"fp8 failed after converting part of the base ({exc}); use base_precision='nf4' or 'auto'."
            ) from exc
        if device is not None:
            transformer.to(device)
        _emit(on_event, "warning", message = f"fp8 training unavailable, using bf16 compute: {exc}")
        return False


def _mx_module_filter(
    mod,
    fqn: str,
    exclude_tokens: tuple[str, ...] = (),
) -> bool:
    """32-wide MX blocks and a bf16 weight (the MX casts assert it)."""
    import torch
    return _lowp_module_filter(mod, fqn, 32, exclude_tokens) and mod.weight.dtype == torch.bfloat16


def _mxfp8_training_config():
    """RCEIL MX config: torchao 0.14-0.16 ``MXLinearConfig``, else 0.17+ with hp wgrad: torchao computes grad_weight
    even for a frozen weight, and its dim1 cast asserts tokens % 32 == 0 (the gradient is discarded anyway)."""
    try:
        from torchao.prototype.mx_formats import MXLinearConfig
        return MXLinearConfig.from_recipe_name("mxfp8_cublas_rceil")
    except ImportError:
        from torchao.prototype.moe_training.config import (
            MXFP8TrainingOpConfig,
            MXFP8TrainingRecipe,
        )
        return MXFP8TrainingOpConfig.from_recipe(MXFP8TrainingRecipe.MXFP8_RCEIL_WGRAD_WITH_HP)


def _mx_linear_class():
    try:
        from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear
        return MXFP8Linear
    except ImportError:
        return None


_ROW_PADDED_MX: dict = {}


def _row_padded_mx_linear(base_cls):
    """torchao <= 0.16 MXLinear has no hp wgrad and asserts tokens % 32 == 0: pad zero rows, slice off
    (MX scales are per block along the feature dim, so real rows are unchanged)."""
    cls = _ROW_PADDED_MX.get(base_cls)
    if cls is None:
        import torch.nn.functional as F
        def forward(self, x):
            shape = x.shape
            rows = x.reshape(-1, shape[-1])
            m = rows.shape[0]
            y = base_cls.forward(self, F.pad(rows, (0, 0, 0, (-m) % 32)))[:m]
            return y.reshape(*shape[:-1], y.shape[-1])

        cls = _ROW_PADDED_MX[base_cls] = type(
            f"RowPadded{base_cls.__name__}", (base_cls,), {"forward": forward}
        )
    return cls


def _autocast_mx_input(module, args):
    import torch

    x = args[0] if args else None
    if (
        isinstance(x, torch.Tensor)
        and x.dtype == torch.float32
        and x.is_cuda
        and torch.is_autocast_enabled("cuda")
    ):
        return (x.to(torch.get_autocast_dtype("cuda")), *args[1:])
    return None


def _convert_mxfp8(transformer, family: Optional[str] = None) -> bool:
    import torch.nn as nn

    config = _mxfp8_training_config()
    targets = [
        (fqn, mod)
        for fqn, mod in _lowp_targets(transformer, _mx_module_filter, family)
        if type(mod) is nn.Linear
    ]
    if not hasattr(config, "wgrad_with_hp"):
        from torchao.quantization import quantize_

        names = {fqn for fqn, _ in targets}
        quantize_(transformer, config, filter_fn = lambda mod, fqn: fqn in names)
        for _, mod in targets:
            mod.__class__ = _row_padded_mx_linear(mod.__class__)
    else:
        linear_cls = _mx_linear_class()
        if linear_cls is not None:
            for _, mod in targets:
                mod.__class__ = linear_cls
                mod.kernel_preference = config.kernel_preference
                mod.scale_calculation_mode = config.scale_calculation_mode
                mod.wgrad_with_hp = config.wgrad_with_hp
        else:
            from torchao.quantization import quantize_

            targets = [(fqn, mod) for fqn, mod in targets if mod.bias is None]
            names = {fqn for fqn, _ in targets}
            quantize_(transformer, config, filter_fn = lambda mod, fqn: fqn in names)
        # The MX linear asserts bf16 input above autocast (fp32 LayerNorm output into FLUX.2 ff.linear_in raised).
        for _, mod in targets:
            mod.register_forward_pre_hook(_autocast_mx_input)
    for _, mod in targets:
        mod._studio_lowp = "mxfp8"
    return _require_lowp_modules(transformer, "mxfp8")


def _apply_mxfp8_training(
    transformer,
    on_event,
    family: Optional[str] = None,
) -> bool:
    """Best-effort, never fatal; runs after add_adapter; torchao 0.18+ uses MXFP8Linear (bias
    dropped, pytorch/ao issue 4846); 0.17 keeps biased linears bf16."""
    try:
        _probe_lowp(_convert_mxfp8, transformer)
        return _convert_mxfp8(transformer, family)
    except Exception as exc:  # noqa: BLE001 -- mxfp8 is an optimisation, never fatal
        _emit(on_event, "warning", message = f"mxfp8 training unavailable, using bf16 compute: {exc}")
        return False


AUTO_FP8_ENV = "UNSLOTH_DIT_AUTO_FP8"
# Free VRAM (x the dense bf16 size) above which Auto trains a streamed frozen fp8 base instead of nf4.
AUTO_FP8_MIN_FREE_RATIO = 0.9
# Where Auto's fp8 pick departs from the plain bands, from L4 runs at 512 px (150 steps, 3 seeds, held-out denoising
# MSE on a bf16 base inside the bf16 seed spread for all three). Above 1.5x, fp8 replaces compiled bf16 only where it
# measured faster: z-image 1.45x on L4 and 1.32x on RTX PRO 6000, flux.2-klein 1.32x. wan2.2-ti2v-5b packs a 512 px
# frame into 256 tokens, where fp8's activation quantisation costs more than it saves (0.78x of bf16), so its
# 1.15x-1.5x band keeps the bf16 block swap / int8 pick.
_AUTO_FP8_OVER_BF16 = frozenset({"z-image", "flux.2-klein"})
# Families whose fp8 base was measured below 1.5x (held-out loss inside bf16 seed spread); others keep int8 / nf4.
_AUTO_FP8_MEASURED = frozenset({"z-image", "flux.2-klein", "wan2.2-ti2v-5b"})
_AUTO_FP8_NOT_OVER_SWAP = frozenset({"wan2.2-ti2v-5b"})


def _auto_fp8_enabled() -> bool:
    return os.environ.get(AUTO_FP8_ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def _auto_run_compiles(cfg) -> bool:
    """Whether the run will take the regional compile (Triton present, compile not switched off)."""
    if (getattr(cfg, "compile_transformer", None) or "auto").strip().lower() == "off":
        return False
    try:
        import importlib.util
        return importlib.util.find_spec("triton") is not None
    except Exception:  # noqa: BLE001 -- unknown: assume eager
        return False


def _auto_fp8_family_ok(spec, base_model) -> bool:
    """Auto never picks fp8 for a family whose explicit fp8 training is refused (qwen-image, moss-image)."""
    family = getattr(spec, "family", None)
    if not family:
        return False
    try:
        from core.inference.diffusion_transformer_quant import _family_train_denied
        return not _family_train_denied(family, "fp8", base_model)
    except Exception:  # noqa: BLE001 -- unknown: keep the previous picks
        return False


def _auto_fp8_run_ok(cfg) -> bool:
    """No Auto fp8 with block swap (streams bf16 only) or resume of a base trained without it."""
    from core.training.diffusion_block_swap import block_swap_request

    if block_swap_request(cfg) is not None:
        return False
    if getattr(cfg, "resume_from_checkpoint", None):
        found, recorded = recorded_base_precision(cfg.resume_from_checkpoint)
        if found and recorded != "fp8":
            return False
    return True


_FP8_PROBE_OK: dict[str, bool] = {}


def _auto_fp8_probe_ok(device) -> bool:
    """Run the fp8 GEMM probe before Auto picks fp8, so a card where it fails gets the nf4 / int8 pick at decision
    time instead of a bf16 fallback that may not fit. Cached per device."""
    key = str(device)
    if key not in _FP8_PROBE_OK:
        try:
            _probe_lowp(_convert_fp8, None, device)
            _FP8_PROBE_OK[key] = True
        except Exception as exc:  # noqa: BLE001
            import logging
            logging.getLogger(__name__).warning(
                "auto base precision: fp8 probe failed (%s); fp8 is not picked", exc
            )
            _FP8_PROBE_OK[key] = False
    return _FP8_PROBE_OK[key]


def _pick_auto_precision(
    prequant,
    device,
    free_gb,
    dense_gb,
    capability,
    has_fp8,
    has_torchao = True,
    family: Optional[str] = None,
    compiled: bool = True,
    fp8_host_ok: bool = True,
) -> str:
    """Pure policy for base_precision="auto": nf4 for a prequant base or no CUDA; else the fastest
    dense mode whose weights + headroom (activations, optimizer, cache) fit the free VRAM at
    decision time. ``has_fp8`` is the caller's NVIDIA frozen-fp8 check; fp8 is only picked on sm89+.
    - free > 1.5x dense: compiled bf16, or the frozen fp8 base for the families in _AUTO_FP8_OVER_BF16 when the run
      compiles (``compiled``: the gain was measured compiled against compiled).
    - 1.15x-1.5x: the frozen fp8 base for the families in _AUTO_FP8_MEASURED (about 2x eager int8 and 1.8x the bf16 block swap Auto picked here before, at
      the same held-out loss), else int8, else nf4 without torchao (``_int8_quantize_base`` has no fallback).
    - AUTO_FP8_MIN_FREE_RATIO-1.15x (_AUTO_FP8_MEASURED families): the fp8 base streams onto the card Linear by Linear (never whole in bf16), so it
      fits where only nf4 did; nf4 trained a worse adapter (held-out MSE above the bare base on Z-Image) 1.75x slower.
      That fp8 load holds the dense bf16 base in host RAM first, where the nf4 load it replaces streams to the card,
      so it also needs ``fp8_host_ok`` (the caller's _auto_swap_host_ram_ok check); without it the band keeps nf4.
    Every fp8 pick needs ``compiled``: eager fp8 lost to the eager picks it would replace (L4, Z-Image 512 px: 1.41
    s/step vs bf16 + block swap 1.25-1.36 at 1.33x, 1.69-1.70 vs nf4 1.30-1.34 at 0.93x), so an eager run keeps them.
    UNSLOTH_DIT_AUTO_FP8=0 restores the int8 / nf4 picks."""
    if prequant or device != "cuda" or not free_gb or not dense_gb:
        return "nf4"
    fp8 = has_fp8 and capability is not None and tuple(capability) >= (8, 9)
    fam = str(family or "").strip().lower()
    if free_gb > dense_gb * 1.5:
        return "fp8" if fp8 and compiled and fam in _AUTO_FP8_OVER_BF16 else "bf16"
    if free_gb > dense_gb * 1.15:
        if fp8 and compiled and fam in _AUTO_FP8_MEASURED and fam not in _AUTO_FP8_NOT_OVER_SWAP:
            return "fp8"
        return "int8" if has_torchao else "nf4"
    if (
        fp8
        and compiled
        and fp8_host_ok
        and fam in _AUTO_FP8_MEASURED
        and free_gb > dense_gb * AUTO_FP8_MIN_FREE_RATIO
    ):
        return "fp8"
    return "nf4"


AUTO_BLOCK_SWAP_ENV = "UNSLOTH_DIT_AUTO_BLOCK_SWAP"


# The swapped base loads dense on the host: its bf16 size, load-time overhead (measured ~1.25x peak), and headroom.
_AUTO_SWAP_HOST_FACTOR = 1.3
_AUTO_SWAP_HOST_RESERVE = 4 << 30


def _auto_swap_host_ram_ok(spec, cfg) -> bool:
    """Host RAM (cgroup-aware) must fit dense bf16 base; unreadable means no, int8 needs less."""
    try:
        from core.inference.diffusion_prequant_cache import _host_memory_bytes
        _total, avail = _host_memory_bytes()
        dense = _dense_bf16_gb(spec, getattr(cfg, "base_model", "") or "")
    except Exception:  # noqa: BLE001
        return False
    if avail is None:
        return False
    return avail >= dense * (1 << 30) * _AUTO_SWAP_HOST_FACTOR + _AUTO_SWAP_HOST_RESERVE


def _auto_block_swap_wanted(
    cfg,
    base_precision: str,
    device: str,
    spec = None,
) -> bool:
    """auto picked int8 (the dense base fits with little headroom): bf16 + block swap instead on a discrete NVIDIA
    card, unless int8 trains the compiled W8A8 base. The swap beat eager weight-only int8 (L4, 512 px: FLUX.2-klein
    9B bf16 1.62 s/step vs int8 2.35; FLUX.1-dev with 21 of 57 blocks swapped 1.83 vs int8 2.83, both at bf16 loss);
    compiled W8A8 beats the swap. UNSLOTH_DIT_AUTO_BLOCK_SWAP=0 keeps int8."""
    if (
        getattr(cfg, "base_precision", "") or ""
    ).strip().lower() != "auto" or base_precision != "int8":
        return False
    if _auto_int8_w8a8_compiled(cfg, device, spec):
        return False
    if os.environ.get(AUTO_BLOCK_SWAP_ENV, "1").strip().lower() in ("0", "off", "false", "no"):
        return False
    if (
        device != "cuda"
        or not cfg.gradient_checkpointing
        or torch_is_rocm()
        or _device_is_integrated(device)
    ):
        return False
    if spec is not None and not _auto_swap_host_ram_ok(spec, cfg):
        return False
    try:
        import importlib.util
        return importlib.util.find_spec("unsloth_zoo.block_swap") is not None
    except Exception:  # noqa: BLE001 -- zoo missing or refusing to import: keep int8
        return False


_INT8_MM_PROBE_OK: dict[str, bool] = {}


def _concrete_device(device):
    """``device`` with its index filled in ("cuda" -> the current CUDA device), so a probe and its cache key name
    the card the operands live on."""
    import torch

    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _int8_gemm_decline(device) -> Optional[str]:
    """Why the W8A8 base must not run on ``device``: no int8 tensor cores (below sm75, or a GTX 16xx, sm75 without
    them, where an int8 GEMM falls off the tensor-core path). None when it may; never raises."""
    try:
        import torch

        from core.inference.diffusion_vae_finite import lacks_tensor_cores

        dev = _concrete_device(device)
        if dev.type != "cuda":
            return None
        name = torch.cuda.get_device_name(dev)
        cap = tuple(torch.cuda.get_device_capability(dev))
    except Exception:  # noqa: BLE001 -- unknown card: the GEMM probe decides
        return None
    if cap < (7, 5) or lacks_tensor_cores(name, cap):
        return f"int8 W8A8 needs int8 tensor cores, which {name} (sm{cap[0]}{cap[1]}) does not have"
    return None


def _int8_mm_probe_ok(device) -> bool:
    """Whether torch._int_mm runs on ``device`` (the card the W8A8 operands live on); cached per card, never
    raises. A card without int8 tensor cores answers False without running it."""
    try:
        dev = _concrete_device(device)
    except Exception:  # noqa: BLE001
        return False
    key = str(dev)
    if key not in _INT8_MM_PROBE_OK:
        ok = False
        if _int8_gemm_decline(dev) is None:
            import torch
            try:
                a = torch.ones((32, 32), dtype = torch.int8, device = dev)
                ok = bool(torch._int_mm(a, a.t())[0, 0].item() == 32)
            except torch.cuda.OutOfMemoryError:
                # A full card says nothing about the GEMM: answer no for now, never cache it.
                return False
            except Exception:  # noqa: BLE001 -- no int8 GEMM: the run would fall back to weight-only
                ok = False
        _INT8_MM_PROBE_OK[key] = ok
    return _INT8_MM_PROBE_OK[key]


# Families whose W8A8 base was measured compiled (regional compile engaged, graphs > 0) and faster than the bf16
# block swap Auto picks otherwise, at a held-out loss inside the bf16 seed spread (Colab L4 / A100 / G4, 512 px).
_AUTO_W8A8_MEASURED = frozenset({"qwen-image-2.1", "flux.2-klein", "z-image"})


def _auto_int8_w8a8_compiled(
    cfg,
    device,
    spec = None,
) -> bool:
    """Auto's int8 pick will train the compiled W8A8 base (not the eager weight-only one the block swap replaced):
    a measured family, the compile helper's own gates (_should_compile for int8, a compile toolchain) say it
    compiles, and the int8 GEMM runs on the card. Anything else keeps main's choice."""
    family = (
        str(getattr(spec, "family", None) or getattr(cfg, "resolved_family", "") or "")
        .strip()
        .lower()
    )
    return (
        device == "cuda"
        and family in _AUTO_W8A8_MEASURED
        and not torch_is_rocm()
        and _should_compile(cfg, False, device, "int8")
        and _auto_run_compiles(cfg)
        and _compile_toolchain_missing() is None
        and _int8_mm_probe_ok(device)
    )


def _device_is_integrated(device) -> bool:
    try:
        from core.inference.host_pinning import device_is_integrated
        return device_is_integrated(device)
    except Exception:  # noqa: BLE001 -- unclassifiable: discrete
        return False


def _checkpoint_mode(swapping: bool):
    """Block swap needs every block checkpointed (an unchecked swapped block holds its streamed weights until
    backward), so it overrides UNSLOTH_DIFFUSION_GC_MODE=partial; otherwise the configured mode."""
    return "plain" if swapping else None


def _block_swap_tokens(spec, cfg) -> int:
    """Sequence length the block-swap reserve is sized for: 16 px per image token plus a 512-token prompt."""
    _ = spec
    side = max(1, int(cfg.resolution) // 16)
    return side * side + 512


def _long_caption_tokens(spec, caption_embeds) -> int:
    """Tokens of the longest caption past the 512 that ``_block_swap_tokens`` counts."""
    if getattr(spec, "text_maybe_cut", None) is None:
        return 0
    return max([0, *(int(emb[0].shape[0]) - 512 for emb in caption_embeds.values())])


def _dense_bf16_gb(spec, base_model: str) -> float:
    """Per-base overrides only, never the family table: flux.2-klein 9B is 2.3x its 4B default. Never raises, so a sizing lookup cannot fail a run."""
    try:
        from core.inference.diffusion_auto_policy import base_repo_bf16_components_gb
        components = base_repo_bf16_components_gb(base_model)
        if components:
            return float(components[0])
    except Exception:  # noqa: BLE001 -- table miss / import failure -> the family number
        pass
    return float(spec.dense_bf16_gb)


def _resolve_base_precision(cfg, spec, device) -> str:
    """Explicit dense modes are re-checked against the live device, since they are CUDA-only."""
    mode = (cfg.base_precision or "nf4").strip().lower()
    if mode != "auto":
        if mode in ("bf16", "int8", "fp8", "mxfp8") and device != "cuda":
            raise ValueError(
                f"base_precision={mode!r} needs a CUDA GPU; this host has none. "
                f"Use base_precision='nf4' or 'auto'."
            )
        # Mirror the pre-eviction ROCm guard inside the trainer child.
        rocm_w8a8 = torch_is_rocm() and rocm_w8a8_train_opt_in(mode, cfg)
        if mode in ("int8", "fp8", "mxfp8") and torch_is_rocm() and not rocm_w8a8:
            raise ValueError(
                f"base_precision={mode!r} is a torchao NVIDIA tensor-core path (int8 sm_80+, fp8 "
                "sm_89+, mxfp8 sm_100+) and this is a ROCm/AMD GPU. Use base_precision='nf4', "
                "'bf16', or 'auto'."
            )
        # int8 has no runtime fallback, so gate on a FUNCTIONAL torchao, not find_spec, which the Windows-ROCm stub satisfies.
        if mode == "int8" and not rocm_w8a8 and not has_functional_torchao():
            raise ValueError(
                "base_precision='int8' needs a functional torchao install; this host's "
                "torchao is missing or the non-functional Windows-ROCm stub. Use "
                "base_precision='nf4', 'bf16', or 'auto'."
            )
        # The stub fakes float8 and mx_formats success, so runs would silently train bf16; key on the stub, not has_functional_torchao(), which probes int8.
        if mode in ("fp8", "mxfp8") and is_stubbed("torchao"):
            raise ValueError(
                f"base_precision={mode!r} is not available on this host: torchao is the "
                "non-functional Windows-ROCm stub. Use base_precision='nf4', 'bf16', or 'auto'."
            )
        # mxfp8 needs sm100+ (fails after dense load); fp8 needs sm89+ (fails mid-training).
        if mode == "fp8" and device == "cuda":
            try:
                import torch
                fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
            except Exception:  # noqa: BLE001 -- probe failure -> treat as unsupported, fail fast
                fp8_ok = False
            if not fp8_ok:
                raise ValueError(
                    "base_precision='fp8' needs an Ada, Hopper or Blackwell (sm89+) GPU; this GPU is "
                    "older. Use base_precision='bf16', 'int8', 'nf4', or 'auto'."
                )
        if mode == "mxfp8" and device == "cuda":
            try:
                import torch
                blackwell = torch.cuda.get_device_capability() >= (10, 0)
            except Exception:  # noqa: BLE001 -- probe failure -> treat as unsupported, fail fast
                blackwell = False
            if not blackwell:
                raise ValueError(
                    "base_precision='mxfp8' needs a Blackwell (sm100+) GPU; this GPU is older. "
                    "Use base_precision='bf16', 'int8', 'nf4', or 'auto'."
                )
        return mode
    # auto may resolve to dense modes only under bf16 compute; otherwise stay on nf4.
    if getattr(cfg, "mixed_precision", "bf16") != "bf16":
        return "nf4"
    prequant = repo_is_prequantized(cfg.base_model)
    free_gb = None
    capability = None
    has_fp8 = False
    # Auto must not select a torchao mode on ROCm.
    has_torchao = has_functional_torchao() and not torch_is_rocm()
    if device == "cuda":
        try:
            import torch

            # Windows ROCm over-reports free VRAM, which would pick a dense precision the card cannot hold.
            from utils.hardware import trusted_mem_get_info

            free_gb = trusted_mem_get_info()[0] / 1e9
            capability = torch.cuda.get_device_capability()
            # fp8 base needs torch._scaled_mm on NVIDIA sm89+ (ROCm reports gfx caps that are not);
            # never picks fp8 below sm89 or for eager runs; cheap gates first, probe last.
            has_fp8 = (
                tuple(capability) >= (8, 9)
                and _auto_run_compiles(cfg)
                and hasattr(torch, "float8_e4m3fn")
                and hasattr(torch, "_scaled_mm")
                and not torch_is_rocm()
                and not is_stubbed("torchao")
                and _auto_fp8_enabled()
                and _auto_fp8_family_ok(spec, cfg.base_model)
                and _auto_fp8_run_ok(cfg)
                and _auto_fp8_probe_ok(device)
            )
        except Exception:  # noqa: BLE001 -- probe failure -> the safe mode
            pass
    dense_gb = _dense_bf16_gb(spec, cfg.base_model)
    # Below 1.15x the fp8 base replaces nf4, whose load streams to the card; fp8 loads the bf16 base on the host.
    fp8_host_ok = True
    if has_fp8 and free_gb and dense_gb and free_gb <= dense_gb * 1.15:
        fp8_host_ok = _auto_swap_host_ram_ok(spec, cfg)
    return _pick_auto_precision(
        prequant,
        device,
        free_gb,
        dense_gb,
        capability,
        has_fp8,
        has_torchao,
        getattr(spec, "family", None),
        _auto_run_compiles(cfg),
        fp8_host_ok,
    )


def _flux_load_conditioners(cfg, device, weight_dtype):
    from diffusers import FluxPipeline
    return _load_pipe_without_transformer(FluxPipeline, cfg, device)


def _flux_load_transformer(cfg, device, weight_dtype, base_precision):
    from diffusers import FluxTransformer2DModel
    return _load_dit_transformer(FluxTransformer2DModel, cfg, device, base_precision)


def _flux_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            pe, pooled, text_ids = pipe.encode_prompt(
                prompt = cap,
                prompt_2 = cap,
                device = device,
                num_images_per_prompt = 1,
                max_sequence_length = 512,
            )
            out.append((pe.cpu(), pooled.cpu(), text_ids.cpu()))
    return out


def _flux_encode_latents(vae, pixel_values):
    import torch

    with torch.no_grad():
        lat = vae.encode(pixel_values.to(torch.float32)).latent_dist.sample()
    lat = (lat - vae.config.shift_factor) * vae.config.scaling_factor
    return lat


def _flux_encode_latent_stats(vae, pixel_values):
    import torch

    with torch.no_grad():
        dist = vae.encode(pixel_values.to(torch.float32)).latent_dist
    scale = vae.config.scaling_factor
    return (dist.mean - vae.config.shift_factor) * scale, dist.std * scale


def _flux_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    import torch

    # FLUX embeds are fixed-length, so a plain cat batches them; text_ids are shared across prompts.
    pe = _to_device_cat([e[0] for e in entries], device).to(dtype = weight_dtype)
    pooled = _to_device_cat([e[1] for e in entries], device).to(dtype = weight_dtype)
    text_ids = entries[0][2].to(device = device, non_blocking = True).to(dtype = torch.float32)
    return (pe, pooled, text_ids)


# Per-run cache of step-invariant FLUX conditioning tensors; cleared at run start.
_FLUX_STATIC: dict[tuple, tuple] = {}


def _flux_static_inputs(
    bsz,
    h,
    w,
    device,
    guidance_value = 1.0,
):
    import torch
    from diffusers import FluxPipeline

    key = (bsz, h, w, str(device), float(guidance_value))
    hit = _FLUX_STATIC.get(key)
    if hit is None:
        # Position ids drive RoPE and are indices, so keep them float32.
        img_ids = FluxPipeline._prepare_latent_image_ids(bsz, h // 2, w // 2, device, torch.float32)
        guidance = torch.full((bsz,), float(guidance_value), device = device, dtype = torch.float32)
        hit = _FLUX_STATIC[key] = (img_ids, guidance)
    return hit


def _flux_forward(
    transformer,
    noisy,
    timesteps,
    sigmas,
    embeds_batch,
    cfg,
    device,
    weight_dtype,
    guidance = 1.0,
):
    from diffusers import FluxPipeline

    pe, pooled, text_ids = embeds_batch
    bsz, c, h, w = noisy.shape
    packed = FluxPipeline._pack_latents(noisy, bsz, c, h, w)
    # Training feeds guidance 1.0 (diffusers dreambooth convention); sampling feeds the inference 3.5.
    img_ids, guidance = _flux_static_inputs(bsz, h, w, device, guidance)
    model_pred = transformer(
        hidden_states = packed,
        timestep = timesteps / 1000,
        guidance = guidance,
        pooled_projections = pooled,
        encoder_hidden_states = pe,
        txt_ids = text_ids,
        img_ids = img_ids,
        return_dict = False,
    )[0]
    return FluxPipeline._unpack_latents(model_pred, h * 8, w * 8, 8)


def _save_transformer_lora(
    save,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
) -> None:
    # Without the adapter metadata diffusers' loader assumes lora_alpha == rank.
    import inspect

    kwargs = {}
    if (
        adapter_metadata
        and "transformer_lora_adapter_metadata" in inspect.signature(save).parameters
    ):
        kwargs["transformer_lora_adapter_metadata"] = dict(adapter_metadata)
    save(
        save_directory = out_dir,
        transformer_lora_layers = transformer_lora_layers,
        weight_name = DEFAULT_LORA_FILENAME,
        **kwargs,
    )


def _flux_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers import FluxPipeline
    _save_transformer_lora(
        FluxPipeline.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _qwen_load_conditioners(cfg, device, weight_dtype):
    from diffusers import QwenImagePipeline
    return _load_pipe_without_transformer(QwenImagePipeline, cfg, device)


def _qwen_load_transformer(cfg, device, weight_dtype, base_precision):
    # Prequant default loads 4-bit nf4 as-is; dense modes need the 20B Qwen/Qwen-Image base.
    from diffusers import QwenImageTransformer2DModel
    return _load_dit_transformer(QwenImageTransformer2DModel, cfg, device, base_precision)


def _qwen_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            pe, mask = pipe.encode_prompt(
                prompt = cap,
                device = device,
                num_images_per_prompt = 1,
                max_sequence_length = 1024,
            )
            out.append((pe.cpu(), mask.cpu() if mask is not None else None))
    return out


def _qwen_latent_affine(vae, ref):
    import torch

    z = vae.config.z_dim
    mean = torch.tensor(vae.config.latents_mean, device = ref.device, dtype = ref.dtype)
    std = torch.tensor(vae.config.latents_std, device = ref.device, dtype = ref.dtype)
    return mean.view(1, z, 1, 1, 1), std.view(1, z, 1, 1, 1)


def _qwen_encode_latents(vae, pixel_values):
    import torch

    # AutoencoderKLQwenImage is a 3D (video) VAE: add a temporal dim.
    px = pixel_values.to(torch.float32).unsqueeze(2)
    with torch.no_grad():
        lat = vae.encode(px).latent_dist.sample()
    mean, std = _qwen_latent_affine(vae, lat)
    return (lat - mean) / std


def _qwen_encode_latent_stats(vae, pixel_values):
    import torch

    px = pixel_values.to(torch.float32).unsqueeze(2)
    with torch.no_grad():
        dist = vae.encode(px).latent_dist
    mean, std = _qwen_latent_affine(vae, dist.mean)
    return (dist.mean - mean) / std, dist.std / std


def _qwen_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    import torch
    import torch.nn.functional as F

    # Qwen embeds vary in length: pad to batch max or a pinned pad_to bucket, with the mask padded alike.
    seqs = [e[0].shape[1] for e in entries]
    target = max(pad_to or 0, max(seqs))
    pes, masks = [], []
    # Pad/cat on device: a host pad/cat is pageable and its copy blocks.
    for pe, mask in entries:
        s = pe.shape[1]
        pe = pe.to(device, non_blocking = True)
        if mask is None:
            mask = torch.ones((1, s), dtype = torch.int64, device = pe.device)
        else:
            mask = mask.to(device, non_blocking = True)
        if s < target:
            pe = F.pad(pe, (0, 0, 0, target - s))
            mask = F.pad(mask, (0, target - s))
        pes.append(pe)
        masks.append(mask)
    pe_b = (pes[0] if len(pes) == 1 else torch.cat(pes)).to(dtype = weight_dtype)
    mask_b = masks[0] if len(masks) == 1 else torch.cat(masks)
    # A single unpadded sample keeps the legacy None mask, avoiding a behaviour change for existing single-image runs.
    if len(entries) == 1 and entries[0][1] is None and target == seqs[0]:
        mask_b = None
    return (pe_b, mask_b)


def _qwen_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    from diffusers import QwenImagePipeline

    pe, mask = embeds_batch
    bsz, c, f, h, w = noisy.shape
    packed = QwenImagePipeline._pack_latents(noisy, bsz, c, h, w)
    # Each entry is a LIST of one tuple: the transformer indexes sample[0] / sample[1:].
    img_shapes = [[(1, h // 2, w // 2)]] * bsz
    pred = transformer(
        hidden_states = packed,
        encoder_hidden_states = pe,
        encoder_hidden_states_mask = mask,
        timestep = timesteps / 1000,
        img_shapes = img_shapes,
        return_dict = False,
    )[0]
    return QwenImagePipeline._unpack_latents(pred, h * 8, w * 8, 8)


def _qwen_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers import QwenImagePipeline
    _save_transformer_lora(
        QwenImagePipeline.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _zimage_load_conditioners(cfg, device, weight_dtype):
    from diffusers import ZImagePipeline, ZImageTransformer2DModel

    pipe, vae = _load_pipe_without_transformer(ZImagePipeline, cfg, device)
    # The transformer loads after the encoders are freed; its text length limit is needed now.
    config = ZImageTransformer2DModel.load_config(
        cfg.base_model, subfolder = "transformer", token = cfg.hf_token
    )
    pipe._unsloth_text_positions = (config.get("axes_lens") or (0,))[0]
    return pipe, vae


def _zimage_load_transformer(cfg, device, weight_dtype, base_precision):
    # Prequant default loads 4-bit as-is under nf4; the dense modes use the bf16 Tongyi-MAI base. Z-Image is bf16 only
    # (its RoPE/embedder run fp32; fp16 overflows).
    from diffusers import ZImageTransformer2DModel
    return _load_dit_transformer(ZImageTransformer2DModel, cfg, device, base_precision)


def _zimage_maybe_cut(entry) -> bool:
    """A cached caption that fills the 512-token window: older versions stored a longer caption cut there."""
    from core.inference.diffusion_text_length import ZIMAGE_DEFAULT_TOKENS, zimage_long_prompts
    return zimage_long_prompts() and entry[0].shape[0] >= ZIMAGE_DEFAULT_TOKENS


def _zimage_encode_prompts(pipe, captions, device):
    import torch

    from core.inference.diffusion_text_length import ZIMAGE_DEFAULT_TOKENS, zimage_sequence_length

    tokenizer = getattr(pipe, "tokenizer", None)
    positions = getattr(pipe, "_unsloth_text_positions", 0)

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            pe, _neg = pipe.encode_prompt(
                prompt = cap,
                device = device,
                do_classifier_free_guidance = False,
                max_sequence_length = zimage_sequence_length(tokenizer, [cap], positions)
                or ZIMAGE_DEFAULT_TOKENS,
            )
            # pe is a list of one variable-length [seq, 2560] tensor per prompt.
            emb = pe[0] if isinstance(pe, (list, tuple)) else pe
            out.append((emb.cpu(),))
    return out


def _zimage_encode_latents(vae, pixel_values):
    import torch
    with torch.no_grad():
        lat = vae.encode(pixel_values.to(torch.float32)).latent_dist.mode()
    return (lat - vae.config.shift_factor) * vae.config.scaling_factor


def _zimage_encode_latent_stats(vae, pixel_values):
    # Z-Image trains from the posterior mode, so B is None and the loop skips the per-step draw.
    return _zimage_encode_latents(vae, pixel_values), None


def _zimage_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    caps = [e[0].to(device = device, non_blocking = True).to(dtype = weight_dtype) for e in entries]
    return (caps,)


def _zimage_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    import torch

    (caps,) = embeds_batch
    # Timestep convention is REVERSED ((1000 - t) / 1000) and the prediction is NEGATED.
    x_list = list(noisy.unsqueeze(2).unbind(dim = 0))
    t_norm = (1000 - timesteps) / 1000
    out = transformer(x_list, t_norm, list(caps), return_dict = False)[0]
    return -torch.stack(out, dim = 0).squeeze(2)


def _zimage_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers import ZImagePipeline
    _save_transformer_lora(
        ZImagePipeline.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _krea2_load_conditioners(cfg, device, weight_dtype):
    # The krea repo ships transformers-5.x configs the pinned 4.x cannot parse (diffusion_krea2.py).
    import torch
    from core.inference.diffusion_krea2 import load_krea2_pipeline

    pipe = load_krea2_pipeline(
        cfg.base_model, torch.bfloat16, hf_token = cfg.hf_token, with_transformer = False
    )
    # Host until the text encoders are freed, as _load_pipe_without_transformer.
    pipe.vae.to(dtype = torch.float32)
    return pipe, pipe.vae


def _krea2_load_transformer(cfg, device, weight_dtype, base_precision):
    # No prequant repo yet, so nf4 quantizes the 12B transformer on the fly.
    from diffusers import Krea2Transformer2DModel
    return _load_dit_transformer(Krea2Transformer2DModel, cfg, device, base_precision)


def _krea2_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            # Kept padded to 512 for older builds sharing the text cache; _krea2_collate trims.
            pe, mask = pipe.encode_prompt(
                prompt = cap,
                device = device,
                num_images_per_prompt = 1,
                max_sequence_length = 512,
            )
            out.append((pe.cpu(), mask.cpu()))
    return out


def _krea2_text_rows(pe, mask):
    """Returns valid rows as (pe [1, L, layers, D], all-true mask [1, L]); dropping padding is exact
    since padded rows are only masked keys; cuts 512 - L rows per step."""
    import torch

    if mask is None:
        return pe, torch.ones(pe.shape[:2], dtype = torch.bool)
    keep = mask[0].to(device = pe.device, dtype = torch.bool)
    if bool(keep.all()) or not bool(keep.any()):
        return pe, mask.to(torch.bool)
    pe = pe[:, keep]
    return pe, torch.ones(pe.shape[:2], dtype = torch.bool, device = pe.device)


# Krea 2 uses the Qwen-Image VAE normalisation (latents_mean/latents_std), so encoding is shared.
_krea2_encode_latents = _qwen_encode_latents
_krea2_encode_latent_stats = _qwen_encode_latent_stats


def _compiled_text_pad_to(family, compiled, caption_embeds, batch_size):
    """Fixed text length for compiled Qwen-Image / Krea 2, or None. Krea 2 pins only at batch > 1: at batch 1
    rows stay unmasked (one flash-eligible graph), while pinning flips the mask None/tensor (an extra graph)."""
    if not compiled or not caption_embeds:
        return None
    if family == "qwen-image":
        return max(e[0].shape[1] for e in caption_embeds.values())
    if family == "krea-2" and int(batch_size or 1) > 1:
        return max(_krea2_text_rows(*e)[0].shape[1] for e in caption_embeds.values())
    return None


def _krea2_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    import torch
    import torch.nn.functional as F

    # Valid rows (old caches pad to 512); re-pad to longest or pad_to; no mask if unpadded.
    rows = [_krea2_text_rows(pe, mask) for pe, mask in entries]
    target = max(pad_to or 0, max(pe.shape[1] for pe, _ in rows))
    # Decided on the host (the rows come from host-pinned embeds): a device .all() would sync every step.
    padded = any(pe.shape[1] < target or not bool(mask.all()) for pe, mask in rows)
    pes, masks = [], []
    for pe, mask in rows:
        n = pe.shape[1]
        pe = pe.to(device, non_blocking = True)
        mask = mask.to(device = device, dtype = torch.bool, non_blocking = True)
        if n < target:
            pe = F.pad(pe, (0, 0, 0, 0, 0, target - n))
            mask = F.pad(mask, (0, target - n), value = False)
        pes.append(pe)
        masks.append(mask)
    pe_b = (pes[0] if len(pes) == 1 else torch.cat(pes)).to(dtype = weight_dtype)
    mask_b = masks[0] if len(masks) == 1 else torch.cat(masks)
    return (pe_b, mask_b if padded else None)


def _krea2_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    from diffusers import Krea2Pipeline

    pe, mask = embeds_batch
    # Krea2Pipeline._pack_latents is an instance method, so packing is inlined.
    bsz, c, _f, h, w = noisy.shape
    packed = noisy.reshape(bsz, c, h // 2, 2, w // 2, 2)
    packed = packed.permute(0, 2, 4, 1, 3, 5).reshape(bsz, (h // 2) * (w // 2), c * 4)
    # Text tokens sit at the rotary origin, so one shared position grid serves the batch.
    position_ids = Krea2Pipeline.prepare_position_ids(pe.shape[1], h // 2, w // 2, device)
    pred = transformer(
        hidden_states = packed,
        encoder_hidden_states = pe,
        timestep = timesteps / 1000,
        position_ids = position_ids,
        encoder_attention_mask = mask,
        return_dict = False,
    )[0]
    pred = pred.view(bsz, h // 2, w // 2, c, 2, 2)
    pred = pred.permute(0, 3, 1, 4, 2, 5)
    return pred.reshape(bsz, c, 1, h, w)


def _krea2_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers import Krea2Pipeline
    _save_transformer_lora(
        Krea2Pipeline.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


# Qwen-Image-2.1 (7B block-causal DiT, Qwen3-VL-8B encoder, RGBA VAE at 16x): every helper below mirrors
# QwenImage21Pipeline's text-to-image path (diffusers 0.41), so training sees exactly what inference feeds the DiT.
# Attention q/k/v/out and the SwiGLU of the 32 blocks; the shared modulation, txt_in, img_in and proj_out stay frozen.
_QWEN21_TARGETS = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "img_mlp.proj",
    "img_mlp.gate_layer",
    "img_mlp.out",
)
# Each img_mask slot stands for a 2x2 group of latent tokens (transformer_qwenimage21._IMG_TOKENS_PER_SLOT).
_QWEN21_TOKENS_PER_SLOT = 4


def _qwen21_pipeline_cls():
    from diffusers import QwenImage21Pipeline
    return QwenImage21Pipeline


def _qwen21_load_conditioners(cfg, device, weight_dtype):
    pipe, vae = _load_pipe_without_transformer(_qwen21_pipeline_cls(), cfg, device)
    _trim_caption_encoder(pipe, "qwen-image-2.1")
    return pipe, vae


def _trim_caption_encoder(pipe, family) -> None:
    """Caption embeds are bit-identical: only hidden_states[-1] is read, so the untied lm_head
    (Qwen3-VL-8B, 1.2 GB bf16) is dropped before the card; UNSLOTH_TE_KEEP_LM_HEAD=1 keeps it."""
    import logging

    from core.inference.diffusion_text_encoder_trim import trim_text_encoder

    log = logging.getLogger(__name__)
    try:
        result = trim_text_encoder(getattr(pipe, "text_encoder", None), family = family)
    except Exception as exc:  # noqa: BLE001 -- the full encoder still encodes identically
        log.warning("Kept the %s text encoder lm_head (%s)", family, exc)
        return
    if result.get("lm_head") == "dropped" and result.get("params"):
        log.info(
            "Dropped the %s text encoder lm_head for caption caching (%.2f GB)",
            family,
            result["params"] * 2 / 1e9,
        )


def _qwen21_load_transformer(cfg, device, weight_dtype, base_precision):
    # No bnb prequant repo: nf4 quantizes the bf16 transformer on load; fp8 seeds from unsloth/Qwen-Image-2.1-FP8.
    from diffusers import QwenImage21Transformer2DModel
    return _load_dit_transformer(QwenImage21Transformer2DModel, cfg, device, base_precision)


def _qwen21_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            # One prompt per call: no padding, so the stored embeds are exactly the valid tokens inference sees.
            pe, mask, _image_pad = pipe.encode_prompt(
                prompt = cap, device = device, num_images_per_prompt = 1
            )
            if mask is not None:
                pe = pe[:, : int(mask[0].sum())]
            out.append((pe.cpu(),))
    return out


def _qwen21_pixels(pixel_values):
    """[B,3,H,W] in [-1,1] -> the VAE's [B,4,1,H,W] RGBA input; an opaque image's alpha is 1.0, as the
    pipeline's preprocess of an RGB-converted-to-RGBA condition image gives."""
    import torch

    px = pixel_values.to(torch.float32)
    alpha = torch.ones_like(px[:, :1])
    return torch.cat([px, alpha], dim = 1).unsqueeze(2)


def _qwen21_encode_latents(vae, pixel_values):
    import torch

    with torch.no_grad():
        lat = vae.encode(_qwen21_pixels(pixel_values)).latent_dist.sample()
    mean, std = _qwen_latent_affine(vae, lat)
    return (lat - mean) / std


def _qwen21_encode_latent_stats(vae, pixel_values):
    import torch

    with torch.no_grad():
        dist = vae.encode(_qwen21_pixels(pixel_values)).latent_dist
    mean, std = _qwen_latent_affine(vae, dist.mean)
    return (dist.mean - mean) / std, dist.std / std


def _qwen21_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    # Kept per sample: the image's rotary index starts at the text length, so padding would move its positions.
    return ([e[0].to(device = device, non_blocking = True).to(dtype = weight_dtype) for e in entries],)


def _qwen21_call(transformer, packed, timestep, pe, h, w):
    import torch

    bsz, text_len = pe.shape[0], pe.shape[1]
    target_tokens = h * w
    # False at text positions, True at the target's slots, exactly the pipeline's append_target_slots.
    img_mask = torch.cat(
        [
            torch.zeros((bsz, text_len), dtype = torch.bool, device = pe.device),
            torch.ones(
                (bsz, target_tokens // _QWEN21_TOKENS_PER_SLOT),
                dtype = torch.bool,
                device = pe.device,
            ),
        ],
        dim = 1,
    )
    out = transformer(
        hidden_states = packed,
        timestep = timestep,
        encoder_hidden_states = pe,
        encoder_hidden_states_mask = None,
        img_shapes = [[(1, h, w)]] * bsz,
        img_mask = img_mask,
        return_dict = False,
    )[0]
    return out[:, -target_tokens:]


def _qwen21_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    import torch

    (pes,) = embeds_batch
    bsz, c, _f, h, w = noisy.shape
    QwenImage21Pipeline = _qwen21_pipeline_cls()
    packed = QwenImage21Pipeline._pack_latents(noisy, bsz, c, h, w)
    timestep = timesteps / 1000
    lengths = [int(pe.shape[1]) for pe in pes]
    if len(set(lengths)) == 1:
        pe = pes[0] if bsz == 1 else torch.cat(pes)
        pred = _qwen21_call(transformer, packed, timestep, pe, h, w)
    else:
        # The transformer reads one shared sequence layout per call, so mixed caption lengths run one group each.
        order, parts = [], []
        for length in sorted(set(lengths)):
            idx = [i for i, n in enumerate(lengths) if n == length]
            sel = torch.tensor(idx, device = packed.device)
            pe = torch.cat([pes[i] for i in idx])
            parts.append(_qwen21_call(transformer, packed[sel], timestep[sel], pe, h, w))
            order.extend(idx)
        inverse = torch.argsort(torch.tensor(order, device = packed.device))
        pred = torch.cat(parts)[inverse]
    # The inverse of _pack_latents ([B, C, h*w] -> [B, h*w, C]), back to the [B, C, 1, h, w] target layout.
    return pred.transpose(1, 2).reshape(bsz, pred.shape[-1], 1, h, w)


def _qwen21_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    _save_transformer_lora(
        _qwen21_pipeline_cls().save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _qwen21_vae_factor(vae) -> int:
    # 16 on the released VAE; read from config so a smaller test VAE keeps a consistent grid.
    return int(getattr(vae.config, "scale_factor_spatial", None) or 16)


def _qwen21_latent_shape(vae, height, width):
    f = _qwen21_vae_factor(vae)
    h, w = height // f, width // f
    # The pipeline's calculate_shift reads latents.shape[1], the unpatched h * w token count.
    return (1, vae.config.z_dim, 1, h, w), h * w


def _qwen21_decode_latents(vae, latents):
    mean, std = _qwen_latent_affine(vae, latents)
    return vae.decode((latents * std + mean).to(vae.dtype)).sample[:, :3, 0]


def _qwen21_training_mu(scheduler_config, cfg) -> Optional[float]:
    """The mu QwenImage21Pipeline passes set_timesteps for an image at the training resolution (calculate_shift on
    its h * w token count), so the training sigmas follow the inference schedule at that size."""
    sc = scheduler_config
    if not getattr(sc, "use_dynamic_shifting", False):
        return None
    res = int(getattr(cfg, "resolution", 1024) or 1024)
    seq = (res // 16) * (res // 16)
    base_len = float(sc.get("base_image_seq_len", 256))
    max_len = float(sc.get("max_image_seq_len", 4096))
    base_shift = float(sc.get("base_shift", 0.5))
    max_shift = float(sc.get("max_shift", 1.15))
    m = (max_shift - base_shift) / (max_len - base_len)
    return seq * m + (base_shift - m * base_len)


# FLUX.2 latents train patchified and batch-norm-normalised, from the posterior MODE.
_FLUX2_COMMON_TARGETS = (
    # Double-stream blocks: separate q/k/v plus the ModuleList out proj.
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
    # Single-stream blocks use one fused qkv+mlp input projection.
    "to_qkv_mlp_proj",
)
# A bare "to_out" also matches the double-stream ModuleList, which PEFT cannot wrap.
_FLUX2_KLEIN_TARGETS = _FLUX2_COMMON_TARGETS + tuple(
    f"single_transformer_blocks.{i}.attn.to_out" for i in range(24)
)
_FLUX2_DEV_TARGETS = _FLUX2_COMMON_TARGETS + tuple(
    f"single_transformer_blocks.{i}.attn.to_out" for i in range(48)
)
# Train dev with guidance 3.5 as the references do; Klein applies it only if guidance_embeds is set.
_FLUX2_TRAIN_GUIDANCE = 3.5


def _flux2_load_conditioners(cfg, device, weight_dtype):
    from diffusers import Flux2Pipeline
    return _load_pipe_without_transformer(Flux2Pipeline, cfg, device)


def _flux2_klein_load_conditioners(cfg, device, weight_dtype):
    from diffusers import Flux2KleinPipeline
    return _load_pipe_without_transformer(Flux2KleinPipeline, cfg, device)


def _flux2_load_transformer(cfg, device, weight_dtype, base_precision):
    from diffusers import Flux2Transformer2DModel
    return _load_dit_transformer(Flux2Transformer2DModel, cfg, device, base_precision)


def _flux2_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            # Embeds are fixed-length (max_sequence_length); text_ids are per-caption [1, txt_len, 4].
            pe, text_ids = pipe.encode_prompt(
                prompt = cap,
                device = device,
                num_images_per_prompt = 1,
                max_sequence_length = 512,
            )
            out.append((pe.cpu(), text_ids.cpu()))
    return out


def _flux2_encode_latents(vae, pixel_values):
    import torch
    from diffusers import Flux2Pipeline

    with torch.no_grad():
        lat = vae.encode(pixel_values.to(torch.float32)).latent_dist.mode()
    lat = Flux2Pipeline._patchify_latents(lat)
    # The FLUX.2 VAE normalises latents with its BatchNorm running stats, not shift/scaling_factor.
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat)
    return (lat - mean) / std


def _flux2_encode_latent_stats(vae, pixel_values):
    # FLUX.2 caches the posterior mode, so B is None and the loop skips the per-step sampling draw.
    return _flux2_encode_latents(vae, pixel_values), None


def _flux2_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    import torch

    # text_ids are PER-SAMPLE (unlike FLUX.1's shared grid).
    pe = _to_device_cat([e[0] for e in entries], device).to(dtype = weight_dtype)
    text_ids = _to_device_cat([e[1] for e in entries], device).to(dtype = torch.float32)
    return (pe, text_ids)


# The ids derive only from the latent shape, so rebuilding them every step is allocator churn.
_FLUX2_STATIC: dict[tuple, Any] = {}


def _flux2_static_img_ids(latents, device):
    from diffusers import Flux2Pipeline

    key = (latents.shape[0], latents.shape[-2], latents.shape[-1], str(device))
    hit = _FLUX2_STATIC.get(key)
    if hit is None:
        hit = _FLUX2_STATIC[key] = Flux2Pipeline._prepare_latent_ids(latents).to(device = device)
    return hit


def _flux2_forward(
    transformer,
    noisy,
    timesteps,
    sigmas,
    embeds_batch,
    cfg,
    device,
    weight_dtype,
    guidance_value = None,
):
    import torch
    from diffusers import Flux2Pipeline

    pe, text_ids = embeds_batch
    # noisy is already patchified, so packing is just the pipeline's [B,C,H,W] to [B,H*W,C] flatten.
    packed = Flux2Pipeline._pack_latents(noisy)
    img_ids = _flux2_static_img_ids(noisy, device)
    guidance = None
    if getattr(transformer.config, "guidance_embeds", False):
        guidance = torch.full(
            (noisy.shape[0],),
            _FLUX2_TRAIN_GUIDANCE if guidance_value is None else guidance_value,
            device = device,
            dtype = torch.float32,
        )
    pred = transformer(
        hidden_states = packed,
        timestep = timesteps / 1000,
        guidance = guidance,
        encoder_hidden_states = pe,
        txt_ids = text_ids,
        img_ids = img_ids,
        return_dict = False,
    )[0]
    pred = pred[:, : packed.size(1)]
    # diffusers 0.39 stacks the unpacked samples; other builds return a list.
    unpacked = Flux2Pipeline._unpack_latents_with_ids(pred, img_ids)
    if isinstance(unpacked, (list, tuple)):
        unpacked = torch.stack(unpacked)
    return unpacked


def _flux2_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers import Flux2Pipeline
    _save_transformer_lora(
        Flux2Pipeline.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _flux2_klein_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers import Flux2KleinPipeline
    _save_transformer_lora(
        Flux2KleinPipeline.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


# FLUX.3 Klein mirrors Flux3AutoBlocks t2i (diffusers 0.42, modular only): undistilled base, target
# noise - latents, u uniform through 6.93 shift; suffixes match image_cond, unused in t2i.
_FLUX3_TARGETS = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ff.linear_in",
    "ff.linear_out",
)
# Flux3PrepareLatentsStep's image_rope_scale on the image H / W ids.
_FLUX3_IMAGE_ROPE_SCALE = 0.5
# Dense under nf4 as diffusion_families._FLUX3_QUANT_KEEP; bitsandbytes matches "<name>." so full names.
_FLUX3_NF4_KEEP = (
    "early_stream_modulations",
    "single_stream_modulations",
    "timestep_embedder",
    "target_timestep_embedder",
    "norm_out",
    "txt_mode_blocks",
    "context_embedder",
)


def _flux3_load_conditioners(cfg, device, weight_dtype):
    import torch
    from core.inference.diffusion_flux3 import (
        FLUX3_KLEIN_BASE_FAMILY_NAME,
        load_flux3_pipeline,
    )

    pipe = load_flux3_pipeline(
        cfg.base_model,
        torch.bfloat16,
        hf_token = cfg.hf_token,
        family_name = FLUX3_KLEIN_BASE_FAMILY_NAME,
        with_transformer = False,
    )
    # Host until the text encoder is freed, as _load_pipe_without_transformer.
    pipe.vae.to(dtype = torch.float32)
    return pipe, pipe.vae


def _flux3_nf4_config():
    cfg = _bnb_4bit_config()
    cfg.llm_int8_skip_modules = list(_FLUX3_NF4_KEEP)
    return cfg


def _flux3_load_transformer(cfg, device, weight_dtype, base_precision):
    import torch
    from diffusers import Flux3Transformer2DModel

    if base_precision == "nf4" and not repo_is_prequantized(cfg.base_model):
        transformer = Flux3Transformer2DModel.from_pretrained(
            cfg.base_model,
            subfolder = "transformer",
            quantization_config = _flux3_nf4_config(),
            device_map = {"": device},
            torch_dtype = torch.bfloat16,
            token = cfg.hf_token,
        )
    else:
        transformer = _load_dit_transformer(Flux3Transformer2DModel, cfg, device, base_precision)
    if getattr(transformer.config, "flow_map", False):
        raise ValueError(
            f"{cfg.base_model} is the step-distilled FLUX.3 Klein, which cannot be trained. Train on "
            "black-forest-labs/flux-3-image-klein-base; the adapter also runs on FLUX.3 Klein."
        )
    return transformer


# Text-to-image training never passes image_cond_hidden_states, so the image_cond stream never runs; =1 keeps it.
FLUX3_TRAIN_IMAGE_COND_ENV = "UNSLOTH_FLUX3_TRAIN_IMAGE_COND"
_FLUX3_IMAGE_COND_DICTS = (
    "x_embedders",
    "early_stream_modulations",
    "single_stream_modulations",
    "mode_blocks",
)


def _flux3_keeps_image_cond() -> bool:
    return (os.environ.get(FLUX3_TRAIN_IMAGE_COND_ENV) or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _resume_bundle_keeps(cfg, marker: str) -> bool:
    """True when a resumed bundle may hold ``marker`` params (recorded, unknown or unreadable); its state needs them."""
    path = getattr(cfg, "resume_from_checkpoint", None) if cfg is not None else None
    if not path:
        return False
    try:
        from core.training.diffusion_checkpoint import (
            checkpoint_step,
            iter_valid_checkpoints,
            read_checkpoint,
            resolve_resume_dir,
        )

        root = resolve_resume_dir(path)
        explicit = read_checkpoint(root) if checkpoint_step(root) >= 0 else None
        manifests = (
            [explicit] if explicit is not None else [m for _p, m in iter_valid_checkpoints(root)]
        )
    except Exception:  # noqa: BLE001
        return True
    for manifest in manifests:
        names = manifest.get("optimizer_param_names") if isinstance(manifest, dict) else None
        if not isinstance(names, list) or not names or any(marker in str(n) for n in names):
            return True
    return False


def _flux3_drop_image_cond(transformer, cfg = None) -> int:
    import torch

    if _flux3_keeps_image_cond() or _resume_bundle_keeps(cfg, ".image_cond."):
        return 0

    class RemovedImageCond(torch.nn.Module):
        def _refuse(self, *args, **kwargs):
            raise RuntimeError(
                "FLUX.3 text-to-image training dropped the reference-image (image_cond) stream; set "
                f"{FLUX3_TRAIN_IMAGE_COND_ENV}=1 to keep it"
            )

        forward = _refuse
        __iter__ = _refuse

    dropped = 0
    for dict_name in _FLUX3_IMAGE_COND_DICTS:
        modules = getattr(transformer, dict_name, None)
        if modules is None or "image_cond" not in modules:
            continue
        mod = modules["image_cond"]
        if type(mod).__name__ == "RemovedImageCond":
            continue
        dropped += sum(p.numel() for p in mod.parameters())
        modules["image_cond"] = RemovedImageCond()
    if dropped:
        # Pin target_modules to the kept layers: state_dict loaders ignore exclude_modules and warn about it.
        adapted = {n for n, m in transformer.named_modules() if hasattr(m, "lora_A")}
        for config in (getattr(transformer, "peft_config", None) or {}).values():
            config.target_modules = set(adapted)
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        import logging

        logging.getLogger(__name__).info(
            "flux.3: text-to-image training, %.2fB image_cond parameters dropped (%s=1 keeps them)",
            dropped / 1e9,
            FLUX3_TRAIN_IMAGE_COND_ENV,
        )
    transformer._unsloth_image_cond_dropped = dropped
    return dropped


def _flux3_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            # Same encode_prompt as inference: padding to a multiple of 80 is attended, so it must match.
            pe = pipe.encode_prompt(prompt = cap, device = device)
            out.append((pe.cpu(),))
    return out


# The FLUX.2 VAE, patchified 2x2 and batch-norm normalised from the posterior mode (Flux3VaeEncoderStep).
_flux3_encode_latents = _flux2_encode_latents
_flux3_encode_latent_stats = _flux2_encode_latent_stats


def _flux3_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    # Per sample: padding would add attended tokens.
    return ([e[0].to(device = device, non_blocking = True).to(dtype = weight_dtype) for e in entries],)


def _flux3_ids(rows, cols, l_coord, rope_scale, device):
    """(rows * cols, 4) position ids (t, h, w, l) as Flux3PrepareLatentsStep / Flux3TextRoPEInputsStep build them."""
    import torch

    ids = torch.cartesian_prod(torch.arange(1), torch.arange(rows), torch.arange(cols), l_coord).to(
        dtype = torch.float32
    )
    ids[:, 1:3] = ids[:, 1:3] * rope_scale
    return ids.to(device)


_FLUX3_STATIC: dict[tuple, Any] = {}


def _flux3_img_ids(h, w, device):
    import torch

    key = ("img", h, w, str(device))
    hit = _FLUX3_STATIC.get(key)
    if hit is None:
        hit = _FLUX3_STATIC[key] = _flux3_ids(
            h, w, torch.tensor([0]), _FLUX3_IMAGE_ROPE_SCALE, device
        )
    return hit


def _flux3_txt_ids(length, device):
    import torch

    key = ("txt", length, str(device))
    hit = _FLUX3_STATIC.get(key)
    if hit is None:
        # Text advances along l only, unscaled.
        hit = _FLUX3_STATIC[key] = _flux3_ids(1, 1, torch.arange(length), 1.0, device)
    return hit


def _flux3_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    import torch

    (pes,) = embeds_batch
    bsz, c, h, w = noisy.shape
    # Flux3PrepareLatentsStep's packing: (B, C, h, w) -> (B, h * w, C).
    packed = noisy.flatten(2).transpose(1, 2)
    img_ids = _flux3_img_ids(h, w, packed.device)
    # Flux3LoopDenoiser: the flow timestep in [0, 1]; the transformer puts the text tokens at 0 itself.
    timestep = timesteps / 1000

    def call(rows, t, pe):
        return transformer(
            hidden_states = rows,
            encoder_hidden_states = pe,
            timestep = t,
            img_ids = img_ids,
            txt_ids = _flux3_txt_ids(int(pe.shape[1]), packed.device),
            return_dict = False,
        )[0]

    lengths = [int(pe.shape[1]) for pe in pes]
    if len(set(lengths)) == 1:
        pred = call(packed, timestep, pes[0] if bsz == 1 else torch.cat(pes))
    else:
        # txt_ids are shared by the batch, so each window length runs as its own call.
        order, parts = [], []
        for length in sorted(set(lengths)):
            idx = [i for i, n in enumerate(lengths) if n == length]
            sel = torch.tensor(idx, device = packed.device)
            parts.append(call(packed[sel], timestep[sel], torch.cat([pes[i] for i in idx])))
            order.extend(idx)
        inverse = torch.argsort(torch.tensor(order, device = packed.device))
        pred = torch.cat(parts)[inverse]
    # Flux3UnpackLatentsStep: (B, h * w, C) -> (B, C, h, w).
    return pred.reshape(bsz, h, w, pred.shape[-1]).permute(0, 3, 1, 2)


def _flux3_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    from diffusers.loaders import Flux3LoraLoaderMixin
    _save_transformer_lora(
        Flux3LoraLoaderMixin.save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _flux3_training_scheduler(cfg):
    """Static shift 6.93 (diffusers' dreambooth recipe); inference and previews use FLUX3_REFERENCE_SHIFT."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    from core.inference.diffusion_flux3 import FLUX3_BASE_BLOCKS, flux3_blocks

    shipped = flux3_blocks(FLUX3_BASE_BLOCKS).init_pipeline().scheduler
    return FlowMatchEulerDiscreteScheduler.from_config(shipped.config)


# Same names as published MOSS LoRAs (Angais/MOSS-Image-PixelArt-16x16), so adapters are interchangeable.
_MOSS_TARGETS = (
    "proj.q",
    "proj.k",
    "proj.v",
    "proj.o",
    "proj.ffn_up_gate",
    "proj.ffn_down",
)
# Dense under nf4: _MOSS_IMAGE_QUANT_KEEP plus latent in / out; bitsandbytes matches "<name>." so names are whole.
_MOSS_NF4_KEEP = (
    "text_embedder",
    "time_embedding",
    "shared_block_modulation",
    "video_head_modulation",
    "video_embedder",
    "final_linear_video",
)


def _moss_load_conditioners(cfg, device, weight_dtype):
    import torch
    from core.inference.diffusion_moss_image import load_moss_image_pipeline

    pipe = load_moss_image_pipeline(
        cfg.base_model, torch.bfloat16, hf_token = cfg.hf_token, with_transformer = False
    )
    return pipe, pipe.vae


def _moss_nf4_config():
    cfg = _bnb_4bit_config()
    cfg.llm_int8_skip_modules = list(_MOSS_NF4_KEEP)
    return cfg


def _moss_load_transformer(cfg, device, weight_dtype, base_precision):
    import torch
    from core.inference.diffusion_moss_image import MOSSImageTransformer

    if base_precision == "nf4" and not repo_is_prequantized(cfg.base_model):
        return MOSSImageTransformer.from_pretrained(
            cfg.base_model,
            subfolder = "transformer",
            quantization_config = _moss_nf4_config(),
            device_map = {"": device},
            torch_dtype = torch.bfloat16,
            token = cfg.hf_token,
        )
    return _load_dit_transformer(MOSSImageTransformer, cfg, device, base_precision)


def _moss_encode_prompts(pipe, captions, device):
    _encoders_to_device(pipe, device)
    out = []
    for cap in captions:
        embeds, _mask = pipe.encode_prompt(cap, device = device)
        out.append((embeds[0].cpu(),))
    return out


def _moss_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    """Right-padded ``(embeds, mask)``; mask is None for equal lengths (no host sync in the forward)."""
    import torch

    rows = [e[0].to(device = device, non_blocking = True).to(dtype = weight_dtype) for e in entries]
    lengths = [int(r.shape[0]) for r in rows]
    if len(set(lengths)) == 1:
        return (torch.stack(rows), None)
    embeds = torch.nn.utils.rnn.pad_sequence(rows, batch_first = True)
    mask = (
        torch.arange(embeds.shape[1], device = embeds.device)[None]
        < torch.tensor(lengths, device = embeds.device)[:, None]
    )
    return (embeds, mask)


def _moss_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    embeds, mask = embeds_batch
    # Timestep is sigma * 1000, as MOSSImagePipeline passes it.
    kwargs = {} if mask is None else {"encoder_attention_mask": mask}
    return transformer(noisy, timesteps, encoder_hidden_states = embeds, return_dict = False, **kwargs)[
        0
    ]


# Patchified 2x2 and batch-norm normalised, the inverse of MOSSImagePipeline.vae_decode.
_moss_encode_latents = _flux2_encode_latents
_moss_encode_latent_stats = _flux2_encode_latent_stats


def _moss_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    """``transformer.*`` keys plus adapter metadata, as MOSSImagePipeline.load_lora_weights reads."""
    from diffusers.loaders import QwenImageLoraLoaderMixin
    _save_transformer_lora(
        QwenImageLoraLoaderMixin.save_lora_weights,
        out_dir,
        transformer_lora_layers,
        adapter_metadata,
    )


def _moss_training_scheduler(cfg):
    """Shift 5 baked into the sigmas: MOSSImageScheduler's table is unshifted, so training from it draws shift-1 noise."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    conf = FlowMatchEulerDiscreteScheduler.load_config(
        cfg.base_model, subfolder = "scheduler", token = cfg.hf_token
    )
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps = int(conf.get("num_train_timesteps") or 1000),
        shift = float(conf.get("shift") or 5.0),
    )


# Targets fully qualified: a bare to_q would also match audio and cross-modality attention, so keep audio out of the LoRA targets and the loss.
_LTX2_TARGETS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
)

# Rotary time is SECONDS: 24 fps lands a still on a clip's first frame; Lightricks use fps=1.0.
_LTX2_TRAIN_FPS = 24.0


def _ltx2_pipeline_cls():
    """``diffusers.LTX2Pipeline``, importable on the pinned transformers (see ltx2_import_compat)."""
    from core.inference.ltx2_import_compat import ensure_ltx2_pipelines_importable

    ensure_ltx2_pipelines_importable()
    from diffusers import LTX2Pipeline

    return LTX2Pipeline


def _ltx2_load_conditioners(cfg, device, weight_dtype):
    LTX2Pipeline = _ltx2_pipeline_cls()

    pipe, vae = _load_pipe_without_transformer(LTX2Pipeline, cfg, device)
    # The connectors are not a text_encoder attribute, so _encoders_to_device never reaches them.
    if getattr(pipe, "connectors", None) is not None:
        pipe.connectors.to(device)
    return pipe, vae


# Per-block audio-side submodules of LTX2VideoTransformerBlock. _ltx2_forward always trains with
# isolate_modalities=True, which skips the a2v / v2a cross attentions outright and leaves the audio stream feeding
# nothing but the discarded audio prediction, so on a video-only run these weights never touch the video prediction,
# the loss or a LoRA gradient (the LoRA targets are video-only: ".attn1.to_q" does not match "audio_attn1.to_q").
_LTX2_AUDIO_BLOCK_MODULES = ("audio_attn1", "audio_attn2", "audio_ff")
_LTX2_CROSS_MODAL_BLOCK_MODULES = ("audio_to_video_attn", "video_to_audio_attn")
LTX2_TRAIN_AUDIO_STREAM_ENV = "UNSLOTH_LTX2_TRAIN_AUDIO_STREAM"


def _ltx2_keeps_audio_stream() -> bool:
    return (os.environ.get(LTX2_TRAIN_AUDIO_STREAM_ENV) or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _ltx2_inert_modules():
    import torch

    class InertAudioStream(torch.nn.Module):
        """Stands in for an audio-stream submodule on a video-only run: returns zeros shaped like its input, so the
        placeholder audio stream passes through unchanged and costs no weights."""

        def forward(self, hidden_states, *args, **kwargs):
            return torch.zeros_like(hidden_states)

    class RemovedCrossModal(torch.nn.Module):
        """Stands in for the a2v / v2a cross attention, which isolate_modalities=True never calls."""

        def forward(self, *args, **kwargs):
            raise RuntimeError(
                "LTX-2 video-only training removed the audio/video cross attention; it runs only with "
                "isolate_modalities=True"
            )

    return InertAudioStream, RemovedCrossModal


def _ltx2_drop_audio_stream(transformer) -> int:
    """Replace every block's audio-stream and cross-modal submodules with weightless stand-ins, before any
    quantization, LoRA attach or block swap sees them. Returns the parameter count removed (0 = nothing done).
    The video prediction and every LoRA gradient are bitwise unchanged; UNSLOTH_LTX2_TRAIN_AUDIO_STREAM=1 keeps them."""
    if _ltx2_keeps_audio_stream():
        return 0
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None:
        return 0
    inert, removed = _ltx2_inert_modules()
    dropped = 0
    for block in blocks:
        for names, stub in (
            (_LTX2_AUDIO_BLOCK_MODULES, inert),
            (_LTX2_CROSS_MODAL_BLOCK_MODULES, removed),
        ):
            for name in names:
                mod = getattr(block, name, None)
                if mod is None or not hasattr(mod, "parameters"):
                    continue
                dropped += sum(p.numel() for p in mod.parameters())
                setattr(block, name, stub())
    if dropped:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
        except Exception:  # noqa: BLE001 -- freeing is best effort
            pass
        import logging

        logging.getLogger(__name__).info(
            "ltx-2: video-only training, %.2fB audio-stream parameters dropped (%s=1 keeps them)",
            dropped / 1e9,
            LTX2_TRAIN_AUDIO_STREAM_ENV,
        )
    transformer._unsloth_audio_stream_dropped = dropped
    return dropped


def _ltx2_load_transformer(cfg, device, weight_dtype, base_precision):
    from diffusers import LTX2VideoTransformer3DModel

    transformer = _load_dit_transformer(LTX2VideoTransformer3DModel, cfg, device, base_precision)
    _ltx2_drop_audio_stream(transformer)
    return transformer


def _ltx2_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    # Gemma3 hidden states are stacked per layer; only the connector output reaches the transformer.
    out = []
    with torch.no_grad():
        for cap in captions:
            pe, mask, _neg, _neg_mask = pipe.encode_prompt(
                prompt = cap,
                do_classifier_free_guidance = False,
                num_videos_per_prompt = 1,
                max_sequence_length = 1024,
                device = device,
            )
            # Read AFTER encode_prompt, which sets padding_side="left"; the connector mask depends on it.
            padding_side = getattr(getattr(pipe, "tokenizer", None), "padding_side", "left")
            video_emb, audio_emb, conn_mask = pipe.connectors(pe, mask, padding_side = padding_side)
            out.append((video_emb.cpu(), audio_emb.cpu(), conn_mask.cpu()))
    return out


def _ltx2_latent_affine(vae, ref):
    mean = vae.latents_mean.to(device = ref.device, dtype = ref.dtype).view(1, -1, 1, 1, 1)
    std = vae.latents_std.to(device = ref.device, dtype = ref.dtype).view(1, -1, 1, 1, 1)
    # scaling_factor is 1.0 on the shipped checkpoint but is applied for fidelity to _normalize_latents.
    return mean, std / float(vae.config.scaling_factor or 1.0)


def _ltx2_encode_latents(vae, pixel_values):
    import torch

    # Stills are 1-frame clips; a 512px still encodes to [B,128,1,16,16] at 32x spatial, 8x temporal.
    px = pixel_values.to(torch.float32).unsqueeze(2)
    with torch.no_grad():
        lat = vae.encode(px).latent_dist.sample()
    mean, std = _ltx2_latent_affine(vae, lat)
    return (lat - mean) / std


def _ltx2_encode_latent_stats(vae, pixel_values):
    import torch

    px = pixel_values.to(torch.float32).unsqueeze(2)
    with torch.no_grad():
        dist = vae.encode(px).latent_dist
    mean, std = _ltx2_latent_affine(vae, dist.mean)
    return (dist.mean - mean) / std, dist.std / std


def _ltx2_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    # Connector embeds are fixed at [1, 1024, 3840] via max_sequence_length, so pad_to is moot.
    video = _to_device_cat([e[0] for e in entries], device).to(dtype = weight_dtype)
    audio = _to_device_cat([e[1] for e in entries], device).to(dtype = weight_dtype)
    mask = _to_device_cat([e[2] for e in entries], device)
    return (video, audio, mask)


def _ltx2_audio_token_count(config, num_pixel_frames: int, fps: float) -> int:
    """Audio token count is read from the transformer config, so no audio VAE is needed; floored at one token since the transformer always indexes audio."""
    per_second = (
        float(config.audio_sampling_rate)
        / float(config.audio_hop_length)
        / float(config.audio_scale_factor)
    )
    return max(1, round((num_pixel_frames / float(fps)) * per_second))


def _ltx2_pack(latents, conf):
    """[B,C,F,H,W] -> [B, F*H*W, C] via the pipeline's own patchifier."""
    LTX2Pipeline = _ltx2_pipeline_cls()
    return LTX2Pipeline._pack_latents(latents, conf.patch_size, conf.patch_size_t)


def _ltx2_unpack(pred, f, h, w, conf):
    """The inverse of ``_ltx2_pack``, back to the 5-D shape ``target = noise - latents`` has."""
    LTX2Pipeline = _ltx2_pipeline_cls()
    return LTX2Pipeline._unpack_latents(pred, f, h, w, conf.patch_size, conf.patch_size_t)


def _ltx2_audio_state(sigmas, bsz, audio_len, channels, device, dtype):
    """Still images have no audio: the placeholder follows a zero clean latent's flow state; it exists only because forward requires the argument."""
    import torch

    noise = torch.randn((bsz, audio_len, channels), device = device, dtype = dtype)
    # sigmas arrives broadcast to the 5-D video latent; the audio stream is 3-D.
    return sigmas.reshape(bsz, 1, 1) * noise


def _ltx2_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    video_emb, audio_emb, mask = embeds_batch
    bsz, _c, f, h, w = noisy.shape
    conf = transformer.config
    packed = _ltx2_pack(noisy, conf)

    # vae_scale_factors is (temporal, height, width), so [0] is the 8x temporal compression.
    num_pixel_frames = (f - 1) * int(conf.vae_scale_factors[0]) + 1
    audio_len = _ltx2_audio_token_count(conf, num_pixel_frames, _LTX2_TRAIN_FPS)
    audio_noisy = _ltx2_audio_state(
        sigmas, bsz, audio_len, conf.audio_in_channels, packed.device, packed.dtype
    )

    pred, _audio_pred = transformer(
        hidden_states = packed,
        audio_hidden_states = audio_noisy,
        encoder_hidden_states = video_emb,
        audio_encoder_hidden_states = audio_emb,
        # LTX-2 conditions on the UNSCALED timestep, unlike FLUX / Qwen's timestep / 1000.
        timestep = timesteps,
        sigma = timesteps,
        encoder_attention_mask = mask,
        audio_encoder_attention_mask = mask,
        num_frames = f,
        height = h,
        width = w,
        fps = _LTX2_TRAIN_FPS,
        audio_num_frames = audio_len,
        # Keep the placeholder audio stream from perturbing the video prediction.
        isolate_modalities = True,
        return_dict = False,
    )
    return _ltx2_unpack(pred, f, h, w, conf)


def _ltx2_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    _save_transformer_lora(
        _ltx2_pipeline_cls().save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


LTX25_TRAIN_DIT_ENV = "UNSLOTH_LTX25_TRAIN_DIT"
_LTX25_DEV_SUBFOLDER = "transformer_full"
_LTX25_DISTILLED_SUBFOLDER = "transformer"
_LTX25_CONDITIONING_COMPONENTS = ("scheduler", "vae", "audio_vae", "vocoder", "connectors")


def _ltx25_trains_dev() -> bool:
    return (os.environ.get(LTX25_TRAIN_DIT_ENV) or "").strip().lower() not in ("distilled", "0")


# (base, token) -> (repo, subfolder); scheduler and DiT load must agree.
_LTX25_DIT_SOURCES: dict = {}


def _ltx25_has_dev_dit(repo: str, token) -> bool:
    local = Path(repo).expanduser()
    if local.is_dir():
        return (local / _LTX25_DEV_SUBFOLDER / "config.json").is_file()
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, f"{_LTX25_DEV_SUBFOLDER}/config.json", token = token)
        return True
    except Exception:  # noqa: BLE001 -- absent, gated without access, or offline: no dev DiT here
        return False


def _ltx25_dit_source(cfg) -> tuple[str, str]:
    """The unsloth mirror ships only the distilled DiT: dev comes from the upstream pack if readable, else distilled."""
    base = str(cfg.base_model)
    token = getattr(cfg, "hf_token", None)
    if not _ltx25_trains_dev():
        return base, _LTX25_DISTILLED_SUBFOLDER
    key = (base, token)
    if key not in _LTX25_DIT_SOURCES:
        from core.inference.diffusion_families import canonical_base

        candidates = [base] + [c for c in (canonical_base(base),) if c and c != base]
        repo = next((c for c in candidates if _ltx25_has_dev_dit(c, token)), None)
        if repo is None:
            import logging
            logging.getLogger(__name__).warning(
                "ltx-2.5: no readable dev DiT (%s); training against the distilled DiT of %s",
                " or ".join(f"{c}/{_LTX25_DEV_SUBFOLDER}" for c in candidates),
                base,
            )
        _LTX25_DIT_SOURCES[key] = (
            (repo, _LTX25_DEV_SUBFOLDER) if repo else (base, _LTX25_DISTILLED_SUBFOLDER)
        )
    return _LTX25_DIT_SOURCES[key]


def _ltx25_dit_subfolder(cfg) -> str:
    return _ltx25_dit_source(cfg)[1]


def _with_base(cfg, base: str):
    import dataclasses
    import types

    if dataclasses.is_dataclass(cfg):
        return dataclasses.replace(cfg, base_model = base)
    return types.SimpleNamespace(**{**vars(cfg), "base_model": base})


def ltx25_conditioning_files(names) -> list[str]:
    """Conditioning files only (connectors/ ships sharded and whole; keep the indexed set)."""
    from core.inference.video_ltx25 import ltx25_pack_files

    names = list(names)
    files = [(n, 0) for n in names]
    keep = [
        n
        for n, _ in ltx25_pack_files(files)
        if n.split("/", 1)[0] in _LTX25_CONDITIONING_COMPONENTS
    ]
    return ["model_index.json", *keep] if "model_index.json" in set(names) else keep


def _ltx25_conditioning_source(cfg) -> str:
    """Hub packs are staged down to the conditioning files (skips ~90 GB)."""
    base = str(cfg.base_model)
    if Path(base).expanduser().is_dir():
        return base
    from huggingface_hub import HfApi, snapshot_download

    try:
        info = HfApi().model_info(base, token = cfg.hf_token)
        patterns = ltx25_conditioning_files(s.rfilename for s in (info.siblings or []))
        revision = getattr(info, "sha", None)
    except Exception:  # noqa: BLE001 -- offline / listing refused: every file of the components, from the cache
        patterns = ["model_index.json", *(f"{c}/*" for c in _LTX25_CONDITIONING_COMPONENTS)]
        revision = None
    return snapshot_download(
        base,
        allow_patterns = patterns,
        token = cfg.hf_token,
        **({"revision": revision} if revision else {}),
    )


def _ltx25_te_quant(cfg):
    """The encoder precision the worker loads: ``"int8"`` or None (bf16), as the Video page resolves it."""
    from core.inference.video_ltx25 import ltx25_resolve_te_request, ltx25_te_quant_scheme
    return ltx25_te_quant_scheme(ltx25_resolve_te_request(None, str(cfg.base_model)))


def _ltx25_conditioning_key(cfg) -> str:
    """Encoder key: int8 and bf16 Gemma 4 captions differ; hosted int8 is not at-load quant. Captions encoded with
    a leading ``<bos>`` (the worker's default) never reuse entries cached without it."""
    from core.inference.video_ltx25 import (
        LTX25_TE_HOSTED_FILE,
        LTX25_TE_HOSTED_FORMAT,
        LTX25_TE_HOSTED_REPO,
        ltx25_te_prequant_sources,
    )
    from core.inference.video_ltx25_te_worker import _bos_enabled
    from core.training.diffusion_train_extras import source_revision

    bos = "-bos" if _bos_enabled() else ""
    te_quant = _ltx25_te_quant(cfg)
    if te_quant is None:
        return f"te-bf16-pack{bos}"
    if ltx25_te_prequant_sources(te_quant, str(cfg.base_model)):
        return (
            f"te-{te_quant}-{LTX25_TE_HOSTED_REPO}-{LTX25_TE_HOSTED_FILE}-{LTX25_TE_HOSTED_FORMAT}-"
            f"{source_revision(LTX25_TE_HOSTED_REPO)}{bos}"
        )
    return f"te-{te_quant}-at-load-pack{bos}"


def _ltx25_start_encoder(cfg, device):
    from core.inference.diffusion import hub_cache_dir
    from core.inference.video_ltx25 import start_text_encoder

    base = str(cfg.base_model)
    te_quant = _ltx25_te_quant(cfg)
    worker_device = "cpu" if device not in ("cuda", "xpu") else f"{device}:{_current_index(device)}"
    return start_text_encoder(
        repo = base,
        hf_token = cfg.hf_token,
        cache_dir = hub_cache_dir(),
        local_files_only = False,
        device = worker_device,
        dtype = "bfloat16",
        resident = _ltx25_worker_resident(worker_device, te_quant),
        te_quant = te_quant,
        base_repo = base,
    )


def _ltx25_worker_resident(worker_device: str, te_quant) -> bool:
    """Gemma 4 stays resident only if it fits beside connectors; no OOM fallback for residents."""
    kind = str(worker_device).split(":", 1)[0]
    if kind not in ("cuda", "xpu"):
        return False
    import torch

    from core.inference.video_ltx25 import LTX25_TE_BF16_GB, LTX25_TE_INT8_GB
    from core.inference.video_ltx25_te_worker import ENCODE_MARGIN_MIB, WORKER_CONTEXT_MIB

    try:
        free, _total = getattr(torch, kind).mem_get_info(torch.device(worker_device))
    except Exception:  # noqa: BLE001 -- unreadable: let the worker judge each encode
        return False
    weights_mib = int((LTX25_TE_INT8_GB if te_quant else LTX25_TE_BF16_GB) * 1e9) >> 20
    return (int(free) >> 20) >= weights_mib + ENCODE_MARGIN_MIB + WORKER_CONTEXT_MIB


def _current_index(device) -> int:
    import torch
    module = getattr(torch, device, None)
    try:
        return int(module.current_device())
    except Exception:  # noqa: BLE001 -- no accelerator module: the first card
        return 0


def _ltx25_load_conditioners(cfg, device, weight_dtype):
    import torch

    from core.inference.video_ltx25 import LTX25_NONE_COMPONENTS, install_remote_encode_prompt

    LTX2Pipeline = _ltx2_pipeline_cls()
    pipe = LTX2Pipeline.from_pretrained(
        _ltx25_conditioning_source(cfg),
        transformer = None,
        **{name: None for name in LTX25_NONE_COMPONENTS},
        torch_dtype = torch.bfloat16,
        token = cfg.hf_token,
    )
    pipe.vae.to(dtype = torch.float32)
    pipe.connectors.to(device)
    install_remote_encode_prompt(pipe, _ltx25_start_encoder(cfg, device))
    return pipe, pipe.vae


def _ltx25_load_transformer(cfg, device, weight_dtype, base_precision):
    import logging

    from diffusers import LTX2VideoTransformer3DModel

    repo, subfolder = _ltx25_dit_source(cfg)
    logging.getLogger(__name__).info("ltx-2.5: training against the %s DiT of %s", subfolder, repo)
    transformer = _load_dit_transformer(
        LTX2VideoTransformer3DModel,
        _with_base(cfg, repo),
        device,
        base_precision,
        subfolder = subfolder,
    )
    _ltx2_drop_audio_stream(transformer)
    return transformer


def _ltx25_training_scheduler(cfg):
    """The pack's scheduler is the distilled DiT's (unshifted); the dev DiT uses LTX-2's dynamic shift."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    from core.inference.video_ltx25 import LTX25_DEV_SCHEDULER_OVERRIDES

    shipped = FlowMatchEulerDiscreteScheduler.from_pretrained(
        cfg.base_model, subfolder = "scheduler", token = cfg.hf_token
    )
    if _ltx25_dit_subfolder(cfg) != _LTX25_DEV_SUBFOLDER:
        return shipped
    return FlowMatchEulerDiscreteScheduler.from_config(
        shipped.config, **LTX25_DEV_SCHEDULER_OVERRIDES
    )


# Wan2.2-TI2V-5B, trained from stills (a 1-frame clip is a valid T2V sample). Targets match DiffSynth-Studio /
# musubi-tuner; bare "to_q" is safe (single stream), add_k/v_proj exist only on I2V-14B.
_WAN_TARGETS = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
)
_WAN_MAX_SEQUENCE_LENGTH = 512


def _wan_pipeline_cls():
    from diffusers import WanPipeline
    return WanPipeline


def _wan_load_conditioners(cfg, device, weight_dtype):
    """UMT5 + tokenizer + VAE. VAE loads fp32 directly; the shared bf16-then-fp32 cast would round it through bf16."""
    import torch
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(
        cfg.base_model, subfolder = "vae", torch_dtype = torch.float32, token = cfg.hf_token
    )
    pipe = _wan_pipeline_cls().from_pretrained(
        cfg.base_model,
        transformer = None,
        vae = vae,
        torch_dtype = torch.bfloat16,
        token = cfg.hf_token,
    )
    # VAE stays on host; the shared loop moves it only after UMT5-XXL (11.4 GB) is freed.
    return pipe, pipe.vae


def _wan_load_transformer(cfg, device, weight_dtype, base_precision):
    from diffusers import WanTransformer3DModel
    return _load_dit_transformer(WanTransformer3DModel, cfg, device, base_precision)


def _wan_trim_padding(embeds):
    """Drop trailing zero-pad rows; lossless since ``_wan_collate`` re-pads."""
    nonzero = embeds[0].abs().amax(dim = -1) > 0
    idx = nonzero.nonzero()
    keep = int(idx.max()) + 1 if idx.numel() else 1
    return embeds[:, :keep].contiguous()


def _wan_encode_prompts(pipe, captions, device):
    import torch

    _encoders_to_device(pipe, device)
    out = []
    with torch.no_grad():
        for cap in captions:
            pe, _neg = pipe.encode_prompt(
                prompt = cap,
                do_classifier_free_guidance = False,
                num_videos_per_prompt = 1,
                max_sequence_length = _WAN_MAX_SEQUENCE_LENGTH,
                device = device,
            )
            out.append((_wan_trim_padding(pe).cpu(),))
    return out


def _wan_latent_affine(vae, ref):
    """Per-channel (mean, std); training latent is ``(z - mean) / std``."""
    import torch

    z = int(vae.config.z_dim)
    mean = torch.tensor(vae.config.latents_mean, device = ref.device, dtype = ref.dtype).view(
        1, z, 1, 1, 1
    )
    std = torch.tensor(vae.config.latents_std, device = ref.device, dtype = ref.dtype).view(
        1, z, 1, 1, 1
    )
    return mean, std


def _wan_pixels(vae, pixel_values):
    return pixel_values.to(dtype = next(vae.parameters()).dtype).unsqueeze(2)


def _wan_encode_latents(vae, pixel_values):
    import torch

    with torch.no_grad():
        lat = vae.encode(_wan_pixels(vae, pixel_values)).latent_dist.sample()
    mean, std = _wan_latent_affine(vae, lat)
    return (lat - mean) / std


def _wan_encode_latent_stats(vae, pixel_values):
    import torch

    with torch.no_grad():
        dist = vae.encode(_wan_pixels(vae, pixel_values)).latent_dist
    mean, std = _wan_latent_affine(vae, dist.mean)
    return (dist.mean - mean) / std, dist.std / std


def _wan_collate(
    entries,
    device,
    weight_dtype,
    pad_to = None,
):
    import torch
    import torch.nn.functional as F

    # Zero-pad as _get_t5_prompt_embeds does, on the DEVICE: host-side pad/cat stalled steps ~100 ms.
    length = max(_WAN_MAX_SEQUENCE_LENGTH, *(e[0].shape[1] for e in entries))
    padded = [
        F.pad(
            e[0].to(device = device, dtype = weight_dtype, non_blocking = True),
            (0, 0, 0, length - e[0].shape[1]),
        )
        for e in entries
    ]
    return (padded[0] if len(padded) == 1 else torch.cat(padded),)


def _wan_forward(transformer, noisy, timesteps, sigmas, embeds_batch, cfg, device, weight_dtype):
    (prompt_embeds,) = embeds_batch
    # [B] timestep == the pipeline's per-token expand_timesteps form for T2V.
    return transformer(
        hidden_states = noisy,
        timestep = timesteps.to(device = noisy.device).reshape(-1),
        encoder_hidden_states = prompt_embeds,
        return_dict = False,
    )[0]


def _wan_save(
    pipe_cls,
    out_dir,
    transformer_lora_layers,
    adapter_metadata = None,
):
    _save_transformer_lora(
        _wan_pipeline_cls().save_lora_weights, out_dir, transformer_lora_layers, adapter_metadata
    )


def _lora_adapter_metadata(transformer) -> Optional[dict]:
    try:
        return transformer.peft_config["default"].to_dict()
    except Exception:  # noqa: BLE001 -- metadata is best-effort; the weights still save
        return None


def _adapter_saver(spec, transformer):
    if not spec.save_takes_metadata:
        return spec.save
    import functools
    return functools.partial(spec.save, adapter_metadata = _lora_adapter_metadata(transformer))


def _wan_training_scheduler(cfg):
    """Wan's flow_shift in FlowMatchEuler (UniPC sigmas match); UniPC config silently drops it."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    conf = FlowMatchEulerDiscreteScheduler.load_config(
        cfg.base_model, subfolder = "scheduler", token = cfg.hf_token
    )
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps = int(conf.get("num_train_timesteps", 1000)),
        shift = float(conf.get("flow_shift") or 1.0),
    )


def _vae8_latent_shape(vae, height, width):
    return (1, vae.config.latent_channels, height // 8, width // 8), (height // 16) * (width // 16)


def _flux_decode_latents(vae, latents):
    lat = latents / vae.config.scaling_factor + vae.config.shift_factor
    return vae.decode(lat.to(vae.dtype)).sample


def _qwen_latent_shape(vae, height, width):
    return (1, vae.config.z_dim, 1, height // 8, width // 8), (height // 16) * (width // 16)


def _qwen_decode_latents(vae, latents):
    mean, std = _qwen_latent_affine(vae, latents)
    return vae.decode((latents * std + mean).to(vae.dtype)).sample[:, :, 0]


def _flux2_latent_shape(vae, height, width):
    return (1, vae.config.latent_channels * 4, height // 16, width // 16), (height // 16) * (
        width // 16
    )


def _flux2_decode_latents(vae, latents):
    import torch
    from diffusers import Flux2Pipeline

    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(latents)
    lat = Flux2Pipeline._unpatchify_latents(latents * std + mean)
    return vae.decode(lat.to(vae.dtype)).sample


_SPECS: dict[str, _FamilySpec] = {
    "flux.1": _FamilySpec(
        family = "flux.1",
        lora_targets = _FLUX_TARGETS,
        force_bf16 = False,
        dense_bf16_gb = 23.8,
        load_conditioners = _flux_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _flux_load_transformer,
        encode_prompts = _flux_encode_prompts,
        encode_latents = _flux_encode_latents,
        encode_latent_stats = _flux_encode_latent_stats,
        collate = _flux_collate,
        forward = _flux_forward,
        save = _flux_save,
        save_takes_metadata = True,
        latent_shape = _vae8_latent_shape,
        decode_latents = _flux_decode_latents,
        sample_forward_kwargs = {"guidance": 3.5},
    ),
    "qwen-image": _FamilySpec(
        family = "qwen-image",
        lora_targets = _QWEN_TARGETS,
        force_bf16 = True,
        dense_bf16_gb = 41.0,
        load_conditioners = _qwen_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _qwen_load_transformer,
        encode_prompts = _qwen_encode_prompts,
        encode_latents = _qwen_encode_latents,
        encode_latent_stats = _qwen_encode_latent_stats,
        collate = _qwen_collate,
        forward = _qwen_forward,
        save = _qwen_save,
        save_takes_metadata = True,
        latent_shape = _qwen_latent_shape,
        decode_latents = _qwen_decode_latents,
    ),
    "z-image": _FamilySpec(
        family = "z-image",
        lora_targets = _ZIMAGE_TARGETS,
        force_bf16 = True,
        dense_bf16_gb = 12.3,
        load_conditioners = _zimage_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _zimage_load_transformer,
        encode_prompts = _zimage_encode_prompts,
        text_maybe_cut = _zimage_maybe_cut,
        encode_latents = _zimage_encode_latents,
        encode_latent_stats = _zimage_encode_latent_stats,
        collate = _zimage_collate,
        forward = _zimage_forward,
        save = _zimage_save,
        save_takes_metadata = True,
        latent_shape = _vae8_latent_shape,
        decode_latents = _flux_decode_latents,
    ),
    "krea-2": _FamilySpec(
        family = "krea-2",
        lora_targets = _KREA2_TARGETS,
        force_bf16 = True,
        dense_bf16_gb = 26.3,
        load_conditioners = _krea2_load_conditioners,
        load_vae = partial(_load_vae, live_cache = True),
        load_transformer = _krea2_load_transformer,
        encode_prompts = _krea2_encode_prompts,
        encode_latents = _krea2_encode_latents,
        encode_latent_stats = _krea2_encode_latent_stats,
        collate = _krea2_collate,
        forward = _krea2_forward,
        save = _krea2_save,
        save_takes_metadata = True,
        latent_shape = _qwen_latent_shape,
        decode_latents = _qwen_decode_latents,
    ),
    "qwen-image-2.1": _FamilySpec(
        family = "qwen-image-2.1",
        lora_targets = _QWEN21_TARGETS,
        force_bf16 = True,
        # 7B DiT at 14.2 GB bf16; the Qwen3-VL-8B encoder (17.5 GB) is freed before it loads.
        dense_bf16_gb = 14.3,
        load_conditioners = _qwen21_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _qwen21_load_transformer,
        encode_prompts = _qwen21_encode_prompts,
        encode_latents = _qwen21_encode_latents,
        encode_latent_stats = _qwen21_encode_latent_stats,
        collate = _qwen21_collate,
        forward = _qwen21_forward,
        save = _qwen21_save,
        latent_shape = _qwen21_latent_shape,
        decode_latents = _qwen21_decode_latents,
        save_takes_metadata = True,
        training_mu = _qwen21_training_mu,
    ),
    "flux.2-klein": _FamilySpec(
        family = "flux.2-klein",
        lora_targets = _FLUX2_KLEIN_TARGETS,
        # The upstream references train in bf16; fp16 is unvalidated on the FLUX.2 stack.
        force_bf16 = True,
        dense_bf16_gb = 8.1,
        load_conditioners = _flux2_klein_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _flux2_load_transformer,
        encode_prompts = _flux2_encode_prompts,
        encode_latents = _flux2_encode_latents,
        encode_latent_stats = _flux2_encode_latent_stats,
        collate = _flux2_collate,
        forward = _flux2_forward,
        save = _flux2_klein_save,
        save_takes_metadata = True,
        latent_shape = _flux2_latent_shape,
        decode_latents = _flux2_decode_latents,
    ),
    "flux.3-klein-base": _FamilySpec(
        family = "flux.3-klein-base",
        lora_targets = _FLUX3_TARGETS,
        # FLUX.3 renders black in fp16.
        force_bf16 = True,
        dense_bf16_gb = 11.1,
        load_conditioners = _flux3_load_conditioners,
        load_vae = partial(_load_vae, live_cache = True),
        load_transformer = _flux3_load_transformer,
        encode_prompts = _flux3_encode_prompts,
        encode_latents = _flux3_encode_latents,
        encode_latent_stats = _flux3_encode_latent_stats,
        collate = _flux3_collate,
        forward = _flux3_forward,
        save = _flux3_save,
        latent_shape = _flux2_latent_shape,
        decode_latents = _flux2_decode_latents,
        training_scheduler = _flux3_training_scheduler,
        save_takes_metadata = True,
        timestep_density = "none",
        after_adapter = _flux3_drop_image_cond,
    ),
    "moss-image": _FamilySpec(
        family = "moss-image",
        lora_targets = _MOSS_TARGETS,
        # ComfyUI runs MOSS-Image in bf16 / fp32 only: its residual stream overflows fp16.
        force_bf16 = True,
        dense_bf16_gb = 10.2,
        load_conditioners = _moss_load_conditioners,
        load_transformer = _moss_load_transformer,
        encode_prompts = _moss_encode_prompts,
        encode_latents = _moss_encode_latents,
        encode_latent_stats = _moss_encode_latent_stats,
        collate = _moss_collate,
        forward = _moss_forward,
        save = _moss_save,
        latent_shape = _flux2_latent_shape,
        decode_latents = _flux2_decode_latents,
        training_scheduler = _moss_training_scheduler,
        save_takes_metadata = True,
    ),
    "flux.2-dev": _FamilySpec(
        family = "flux.2-dev",
        lora_targets = _FLUX2_DEV_TARGETS,
        force_bf16 = True,
        # Mistral conditioners (~46 GB bf16) load, encode and free before the 32B DiT lands on device.
        dense_bf16_gb = 64.5,
        load_conditioners = _flux2_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _flux2_load_transformer,
        encode_prompts = _flux2_encode_prompts,
        encode_latents = _flux2_encode_latents,
        encode_latent_stats = _flux2_encode_latent_stats,
        collate = _flux2_collate,
        forward = _flux2_forward,
        save = _flux2_save,
        save_takes_metadata = True,
        latent_shape = _flux2_latent_shape,
        decode_latents = _flux2_decode_latents,
        # Flux2Pipeline's default guidance_scale, which Studio's FLUX.2-dev inference also uses.
        sample_forward_kwargs = {"guidance_value": 4.0},
    ),
    "ltx-2": _FamilySpec(
        family = "ltx-2",
        lora_targets = _LTX2_TARGETS,
        force_bf16 = True,
        # Gemma3-12B conditioners load, encode and free before the 19B DiT (37.76 GB bf16) lands on device.
        dense_bf16_gb = 37.8,
        load_conditioners = _ltx2_load_conditioners,
        load_vae = _load_vae,
        load_transformer = _ltx2_load_transformer,
        encode_prompts = _ltx2_encode_prompts,
        encode_latents = _ltx2_encode_latents,
        encode_latent_stats = _ltx2_encode_latent_stats,
        collate = _ltx2_collate,
        forward = _ltx2_forward,
        save = _ltx2_save,
        save_takes_metadata = True,
    ),
    "ltx-2.5": _FamilySpec(
        family = "ltx-2.5",
        lora_targets = _LTX2_TARGETS,
        force_bf16 = True,
        dense_bf16_gb = 42.0,
        load_conditioners = _ltx25_load_conditioners,
        load_vae = lambda cfg: _load_vae(_with_base(cfg, _ltx25_conditioning_source(cfg))),
        load_transformer = _ltx25_load_transformer,
        encode_prompts = _ltx2_encode_prompts,
        encode_latents = _ltx2_encode_latents,
        encode_latent_stats = _ltx2_encode_latent_stats,
        collate = _ltx2_collate,
        forward = _ltx2_forward,
        save = _ltx2_save,
        save_takes_metadata = True,
        training_scheduler = _ltx25_training_scheduler,
        dit_source = _ltx25_dit_source,
        conditioning_key = _ltx25_conditioning_key,
    ),
    "wan2.2-ti2v-5b": _FamilySpec(
        family = "wan2.2-ti2v-5b",
        lora_targets = _WAN_TARGETS,
        force_bf16 = True,
        dense_bf16_gb = 10.0,
        load_conditioners = _wan_load_conditioners,
        load_vae = partial(_load_vae, dtype = "float32"),
        load_transformer = _wan_load_transformer,
        encode_prompts = _wan_encode_prompts,
        encode_latents = _wan_encode_latents,
        encode_latent_stats = _wan_encode_latent_stats,
        collate = _wan_collate,
        forward = _wan_forward,
        save = _wan_save,
        training_scheduler = _wan_training_scheduler,
        save_takes_metadata = True,
    ),
}


# HF repos gated by license acceptance; training needs a token whose account accepted it. Checked by name, no network, so a missing token fails fast.
_GATED_TRAIN_REPOS = frozenset({"black-forest-labs/flux.1-dev", "black-forest-labs/flux.2-dev"})


def _assert_gated_access(base_model: str, hf_token: Optional[str]) -> None:
    """Raise a clear error before loading a gated base without a token."""
    from core.inference.diffusion_families import _is_local_path

    name = str(base_model or "").strip().lower()
    # A local clone named like the vendor repo is weights on disk, not a Hub fetch.
    if _is_local_path(base_model):
        return
    if name in _GATED_TRAIN_REPOS and not (hf_token and str(hf_token).strip()):
        raise ValueError(
            f"'{base_model}' is a gated Hugging Face repo. Accept its license on the Hub "
            f"and add your HF token in Unsloth settings before training from it."
        )


def _canvas(resolution):
    """(w, h) of the training canvas: a bucket tuple, or the legacy square ``resolution``."""
    if isinstance(resolution, (tuple, list)):
        return int(resolution[0]), int(resolution[1])
    return int(resolution), int(resolution)


def _open_resized(path, resolution):
    """EXIF-orient, cover-resize as SDXL (square: legacy short side); returns image, (rw, rh)."""
    from PIL import Image, ImageOps

    from core.inference.mcp_images import flattened_rgb

    img = flattened_rgb(ImageOps.exif_transpose(Image.open(path)), background = (255, 255, 255))
    rw, rh = cover_resize_dims(*img.size, *_canvas(resolution))
    return img.resize((rw, rh), Image.LANCZOS), rw, rh


def _to_unit_tensor(img):
    import numpy as np
    import torch

    arr = np.asarray(img, dtype = np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def _load_pixel_tensor(path, resolution, center_crop, random_flip, rng):
    """Image to [3,H,W] in [-1,1], SDXL loader geometry; DiT families take no SDXL time-ids."""
    from PIL import Image

    cw, ch = _canvas(resolution)
    img, rw, rh = _open_resized(path, resolution)
    if center_crop:
        left, top = (rw - cw) // 2, (rh - ch) // 2
    else:
        left = rng.randint(0, max(0, rw - cw))
        top = rng.randint(0, max(0, rh - ch))
    img = img.crop((left, top, left + cw, top + ch))
    if random_flip and rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return _to_unit_tensor(img)


def _precision_agreement_warning(own, agreed, picks) -> Optional[str]:
    """Ranks share the tightest card's base; warn when own pick differs, naming all GPU picks."""
    if not picks or len(set(picks)) == 1:
        return None
    per_rank = ", ".join(f"GPU {i}: {p}" for i, p in enumerate(picks))
    if own == agreed:
        return f"multi-GPU: the cards resolved different base precisions ({per_rank}); every GPU trains {agreed}."
    return (
        f"multi-GPU: this GPU resolved base_precision {own}, but another card has less free memory, so every GPU "
        f"trains {agreed} ({per_rank}). Free the other card for {own}."
    )


def _skip_pixel_draws(path, resolution, center_crop, random_flip, rng):
    """Advance ``rng`` exactly as ``_load_pixel_tensor`` would, from the image header alone: a data-parallel rank
    skips decoding the images outside its slice and every rank's stream stays in step."""
    if center_crop and not random_flip:
        return
    cw, ch = _canvas(resolution)
    if not center_crop:
        rw, rh = cover_resize_dims(*oriented_image_size(path), cw, ch)
        rng.randint(0, max(0, rw - cw))
        rng.randint(0, max(0, rh - ch))
    if random_flip:
        rng.random()


@contextmanager
def _rank_private_rng(device, seed):
    """Run the block on a private generator seeded ``seed``; the shared stream every rank draws from is left as it was."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda":
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices = [index]), torch.cuda.device(index):
            torch.cuda.manual_seed(seed)
            yield
    else:
        with torch.random.fork_rng(devices = []):
            torch.manual_seed(seed)
            yield


def _load_pixel_tensor_planned(
    path,
    resolution,
    center_crop,
    u_left,
    u_top,
    flip,
    resized = None,
):
    """Deterministic pixel-crop variant for the latent cache: crop offsets are unit fractions over the randint range; center_crop matches the uncached path.
    ``resized`` is a prior ``_open_resized`` result, reused across variants."""
    from PIL import Image

    cw, ch = _canvas(resolution)
    img, rw, rh = resized if resized is not None else _open_resized(path, resolution)
    if center_crop:
        left, top = (rw - cw) // 2, (rh - ch) // 2
    else:
        left = min(int(u_left * (rw - cw + 1)), max(0, rw - cw))
        top = min(int(u_top * (rh - ch + 1)), max(0, rh - ch))
    img = img.crop((left, top, left + cw, top + ch))
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return _to_unit_tensor(img)


def _build_latent_cache(
    spec,
    vae,
    image_paths,
    cfg,
    device,
    weight_dtype,
    on_event,
    check_stop,
    pcache = None,
    plan = None,
    canvases = None,
):
    """Precompute the latent cache: stats stay fp32, only the sample is cast to weight_dtype; returns None if a stop request interrupts the build."""

    if plan is None:
        plan = _plan_cache_variants(
            len(image_paths), cfg.cache_variants, cfg.center_crop, cfg.random_flip, cfg.seed
        )

    from core.inference.host_pinning import host_pinning_allowed

    pin = device == "cuda" and host_pinning_allowed()

    def _hold(t):
        if t is None:
            return None
        import torch

        t = t.to(torch.float32).cpu()
        if pin:
            try:
                t = t.pin_memory()
            except RuntimeError:
                pass
        return t

    cache: list[list[tuple]] = []
    total = len(image_paths)
    total_variants = sum(len(v) for v in plan)
    forced = _latent_cache_forced()
    gated = False
    for i, path in enumerate(image_paths):
        variants = []
        resized = None
        digest = pcache.content_hash(path) if pcache is not None and plan[i] else None
        for u_left, u_top, flip in plan[i]:
            canvas = cfg.resolution if canvases is None else canvases[i]
            key = (
                pcache.latent_key(
                    path,
                    (u_left, u_top, flip),
                    None if canvases is None else canvas,
                    content_hash = digest,
                )
                if pcache is not None
                else None
            )
            entry = pcache.get(key) if key is not None else None
            if entry is not None:
                a, b = entry
            else:
                if resized is None:
                    resized = _open_resized(path, canvas)
                px = (
                    _load_pixel_tensor_planned(
                        path, canvas, cfg.center_crop, u_left, u_top, flip, resized = resized
                    )
                    .unsqueeze(0)
                    .to(device)
                )
                a, b = spec.encode_latent_stats(vae, px)
                if key is not None:
                    try:
                        pcache.put(key, (a, b))
                    except Exception:  # noqa: BLE001 -- disk-full etc.: the run still trains
                        pass
            a, b = _hold(a), _hold(b)
            if not forced and not gated:
                # Size-gate the cache off the first REAL variant: the cache can exhaust pinned RAM.
                per_variant = a.numel() * a.element_size()
                if b is not None:
                    per_variant += b.numel() * b.element_size()
                if _latent_cache_over_budget(per_variant, total_variants):
                    _emit(
                        on_event,
                        "warning",
                        message = (
                            "Latent cache disabled: estimated "
                            f"{per_variant * total_variants / 1024 ** 3:.1f} GiB over the "
                            "budget; encoding latents per step instead. Set "
                            "UNSLOTH_DIFFUSION_FORCE_LATENT_CACHE=1 to keep it."
                        ),
                    )
                    return LATENT_CACHE_OVER_BUDGET
                gated = True
            variants.append((a, b))
        cache.append(variants)
        if (i + 1) % 4 == 0 or i + 1 == total:
            _emit(on_event, "preparing", stage = "cache_latents", done = i + 1, total = total)
        if check_stop():
            return None
    return cache


def _caption_key(spec, pcache, cap, entry) -> str:
    """Where ``entry`` is stored: a caption an older version would have cut gets a key of its own."""
    maybe_cut = getattr(spec, "text_maybe_cut", None)
    whole = maybe_cut is not None and maybe_cut(entry)
    return pcache.text_key(cap) + ("_whole" if whole else "")


def _cached_caption(spec, pcache, cap):
    entry = pcache.get(pcache.text_key(cap))
    maybe_cut = getattr(spec, "text_maybe_cut", None)
    if maybe_cut is None or (entry is not None and not maybe_cut(entry)):
        return entry
    whole = pcache.get(pcache.text_key(cap) + "_whole")
    # Never with long prompts switched off: maybe_cut is False for every entry then.
    return whole if whole is not None and maybe_cut(whole) else None


def _encode_prompts_cached(spec, pipe, to_encode, device, pcache):
    """Encode captions, serving hits from the persistent cache and writing misses back; result aligned with to_encode, and no cache means plain encode_prompts."""
    if pcache is None:
        return spec.encode_prompts(pipe, to_encode, device)
    hits: dict = {}
    misses = []
    for cap in to_encode:
        entry = _cached_caption(spec, pcache, cap)
        if entry is None:
            misses.append(cap)
        else:
            hits[cap] = entry
    if misses:
        for cap, emb in zip(misses, spec.encode_prompts(pipe, misses, device)):
            hits[cap] = emb
            try:
                pcache.put(_caption_key(spec, pcache, cap, emb), emb)
            except Exception:  # noqa: BLE001 -- disk-full etc.: the run still trains
                pass
    return [hits[cap] for cap in to_encode]


def _rekey_conditioning_cache(pcache, reopen):
    """Reopen once conditioners are on disk, before encoding: the pre-download revision is
    'unresolved', and a fetch can move refs/main, so other revisions' entries are not served."""
    if pcache is None:
        return None
    try:
        fresh = reopen()
    except Exception:  # noqa: BLE001 -- keep the cache this run already uses
        return pcache
    if (fresh.family, getattr(fresh, "text_encoder", "")) == (
        pcache.family,
        getattr(pcache, "text_encoder", ""),
    ):
        return pcache
    return fresh


def _encode_prompts_after_load(spec, pipe, texts, device, pcache, reopen):
    """(cache, embeddings) for a cold load: re-key first, then read and write under the loaded weights' namespace."""
    pcache = _rekey_conditioning_cache(pcache, reopen)
    return pcache, _encode_prompts_cached(spec, pipe, texts, device, pcache)


def _load_conditioning(
    spec,
    cfg,
    device,
    weight_dtype,
    texts,
    pcache,
    reopen = None,
):
    """(pipe, vae, None), or (None, vae, embeddings) when every text is cached: the text encoders, the bulk of the
    load, then stay on disk. ``reopen``: the cache is re-keyed after the load, so the texts must still be cached."""
    load_vae = getattr(spec, "load_vae", None)
    if load_vae is not None and pcache is not None:
        embeds = []
        for text in texts:
            entry = _cached_caption(spec, pcache, text)
            if entry is None:
                break
            embeds.append(entry)
        else:
            try:
                vae = load_vae(cfg)
                if reopen is None or _rekey_conditioning_cache(pcache, reopen) is pcache:
                    return None, vae, embeds
            except Exception:  # noqa: BLE001 -- the full load below raises its own error if the base is broken
                pass
            vae = embeds = None
    return (*spec.load_conditioners(cfg, device, weight_dtype), None)


def _load_warm_conditioning(
    pcache,
    image_paths,
    plan,
    to_encode,
    device,
    canvases = None,
    spec = None,
):
    """Full hit: (caption_embeds, latent_cache), else (None, None); VAE/encoders never load."""
    embeds = []
    for cap in to_encode:
        entry = _cached_caption(spec, pcache, cap)
        if entry is None:
            return None, None
        embeds.append(entry)

    from core.inference.host_pinning import host_pinning_allowed

    pin = device == "cuda" and host_pinning_allowed()

    def _hold(t):
        if t is None:
            return None
        import torch  # noqa: F401 -- pin_memory needs torch initialised

        t = t.contiguous()
        if pin:
            try:
                t = t.pin_memory()
            except RuntimeError:
                pass
        return t

    forced = _latent_cache_forced()
    total_variants = sum(len(v) for v in plan)
    gated = False
    cache: list[list[tuple]] = []
    for i, path in enumerate(image_paths):
        variants = []
        digest = pcache.content_hash(path) if plan[i] else None
        for variant in plan[i]:
            entry = pcache.get(
                pcache.latent_key(
                    path,
                    variant,
                    None if canvases is None else canvases[i],
                    content_hash = digest,
                )
            )
            if entry is None:
                return None, None
            a, b = entry
            if not forced and not gated:
                per_variant = a.numel() * a.element_size()
                if b is not None:
                    per_variant += b.numel() * b.element_size()
                if _latent_cache_over_budget(per_variant, total_variants):
                    return None, None
                gated = True
            variants.append((_hold(a), _hold(b)))
        cache.append(variants)
    return {cap: emb for cap, emb in zip(to_encode, embeds)}, cache


def _sample_cached_latents(cache, idxs, variant_rng, device, weight_dtype):
    """Draws fresh noise per step in fp32, as an in-loop latent_dist.sample() does; cast after."""
    import torch

    parts_a, parts_b = [], []
    for i in idxs:
        variants = cache[i]
        a, b = variants[variant_rng.randrange(len(variants))] if len(variants) > 1 else variants[0]
        parts_a.append(a)
        parts_b.append(b)
    lat_a = _to_device_cat(parts_a, device)
    if parts_b[0] is None:
        return lat_a.to(dtype = weight_dtype)
    lat_b = _to_device_cat(parts_b, device)
    return (lat_a + lat_b * torch.randn_like(lat_a)).to(dtype = weight_dtype)


def _to_device_cat(parts, device):
    """Copy pinned parts, then cat on ``device``: a host cat yields pageable memory and a sync copy."""
    import torch

    moved = [p.to(device, non_blocking = True) for p in parts]
    return moved[0] if len(moved) == 1 else torch.cat(moved)


# Pinned (page-locked) host memory is not swappable, so a huge caption set stays pageable; the copies stay async.
_CAPTION_PIN_BUDGET_BYTES = 1024**3


def _pin_caption_embeds(caption_embeds: dict, device) -> dict:
    import torch

    from core.inference.host_pinning import host_pinning_allowed

    if device != "cuda" or not caption_embeds or not host_pinning_allowed():
        return caption_embeds
    tensors = [t for entry in caption_embeds.values() for t in entry if isinstance(t, torch.Tensor)]
    if any(t.device.type != "cpu" for t in tensors):
        return caption_embeds
    if sum(t.numel() * t.element_size() for t in tensors) > _CAPTION_PIN_BUDGET_BYTES:
        return caption_embeds

    def _pin(t):
        if not isinstance(t, torch.Tensor):
            return t
        try:
            return t.contiguous().pin_memory()
        except RuntimeError:
            return t

    return {cap: type(entry)(_pin(t) for t in entry) for cap, entry in caption_embeds.items()}


def _should_compile(
    cfg,
    base_is_bnb,
    device,
    base_precision = "nf4",
    steps_left = None,
) -> bool:
    mode = (cfg.compile_transformer or "auto").strip().lower()
    if device != "cuda" or mode == "off":
        return False
    # torch.compile cannot trace the torchao int8 subclass in training, so weight-only int8 runs eager; W8A8 traces.
    if base_precision == "int8":
        return _int8_w8a8(cfg) and mode != "off"
    if mode == "on":
        return True
    if base_precision == "nf4":
        steps = cfg.train_steps if steps_left is None else steps_left
        return steps >= NF4_COMPILE_MIN_STEPS and _nf4_compile_supported()
    return base_precision in ("bf16", "fp8", "mxfp8")


# Lowest stack where bnb 4-bit ops are torch custom ops (0 graph breaks, loss matches eager); ROCm unmeasured, stays eager.
NF4_COMPILE_MIN_TORCH = "2.10"
NF4_COMPILE_MIN_BNB = "0.46.1"
# The nf4 compile only pays back after a few hundred steps, so a short run stays eager.
NF4_COMPILE_MIN_STEPS = 200


def _nf4_compile_supported() -> bool:
    try:
        import importlib.metadata

        import torch
        from packaging.version import Version

        if torch_is_rocm():
            return False
        if Version(torch.__version__) < Version(NF4_COMPILE_MIN_TORCH):
            return False
        return Version(importlib.metadata.version("bitsandbytes")) >= Version(NF4_COMPILE_MIN_BNB)
    except Exception:  # noqa: BLE001 -- unknown versions keep the historical eager path
        return False


def _guard_vae_attention(vae) -> int:
    """Routes VAE single-head attention like inference (diffusion_vae_attn_chunked): on Windows ROCm
    and some Linux gfx11 wheels a kernel returns garbage at head dim 512. Returns patched module count; never raises."""
    try:
        from core.inference.diffusion_vae_attn_chunked import install
        return install(vae)
    except Exception:  # noqa: BLE001 -- stock attention on any failure
        return 0


def _compile_toolchain_missing() -> Optional[str]:
    """Why torch.compile cannot build its kernels here, else None. Windows ROCm only: inductor resolves its host C++
    compiler (``CXX``, else ``cl``) when a compiled training graph carries a CPU kernel, and a stock Windows install has
    none, so the first training step raised "Compiler: cl is not found" past dynamo's suppress_errors and the run died
    (gfx1151 Windows 11, FLUX.2 klein and FLUX.3 Klein bf16; ``auto`` picks bf16 there). Asks torch's own lookup.
    Windows CUDA is left alone: unmeasured there, and a gate must not turn off a compile that may have been running."""
    import sys

    if sys.platform != "win32" or not torch_is_rocm():
        return None
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler
    except Exception:  # noqa: BLE001 -- no inductor to ask: leave the decision to the compile itself
        return None
    try:
        get_cpp_compiler()
    except Exception as exc:  # noqa: BLE001 -- torch raises RuntimeError("Compiler: cl is not found.")
        return (
            f"torch.compile is off for this run: it needs a C++ compiler on Windows ({str(exc).strip()}). "
            "Training continues eager; install Visual Studio Build Tools (C++ workload) to enable it."
        )
    return None


def _maybe_compile_transformer(
    transformer,
    cfg,
    base_is_bnb,
    device,
    on_event,
    base_precision = "nf4",
    steps_left = None,
    block_swap = False,
) -> bool:
    """Regionally compile the transformer blocks (diffusers compile_repeated_blocks) after the LoRA
    is attached. Never fatal: a wrap failure falls back to eager with a warning event, and
    dynamo's suppress_errors keeps a frame that fails to COMPILE at the first step running eager
    instead of raising mid-run."""
    if not _should_compile(cfg, base_is_bnb, device, base_precision, steps_left):
        if base_precision in ("fp8", "mxfp8"):
            _emit(
                on_event,
                "warning",
                message = (
                    f"{base_precision} training without torch.compile is slow; "
                    f"enable compile for the speedup."
                ),
            )
        return False
    missing = _compile_toolchain_missing()
    if missing:
        _emit(on_event, "warning", message = missing)
        return False
    import torch

    fn = getattr(transformer, "compile_repeated_blocks", None)
    if not callable(fn):
        _emit(
            on_event, "warning", message = "torch.compile unavailable for this model; running eager."
        )
        return False
    try:
        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if dynamo_cfg is not None:
            # Z-Image has ~11 distinct block shapes, over dynamo's default recompile limit of 8.
            for attr in ("recompile_limit", "cache_size_limit"):
                if hasattr(dynamo_cfg, attr):
                    setattr(dynamo_cfg, attr, max(getattr(dynamo_cfg, attr) or 0, 64))
            if hasattr(dynamo_cfg, "suppress_errors"):
                dynamo_cfg.suppress_errors = True
        # dynamic=True matches the inference speed layer: on torch 2.10 / B200 the dynamic=False specialisation failed
        # with CUBLAS_STATUS_EXECUTION_FAILED.
        try:
            # torch 2.12 / 2.13 inductor CantSplit in the dynamic joint-stream cat backward (FLUX.1 fp8); probe-gated.
            from core.inference.diffusion_inductor_backports import install as _install_backports
            _install_backports()
        except Exception:  # noqa: BLE001 -- the backport is best-effort
            pass
        # A caption whose token count is a multiple of 8 recompiled every block mid-run (Qwen-Image-2.1's text mask).
        from core.training.diffusion_sdpa_align import install_sdpa_align_without_guard

        install_sdpa_align_without_guard()
        compile_kwargs = {"fullgraph": not base_is_bnb, "dynamic": True}
        _pin_reduction_choices(compile_kwargs)
        if block_swap:
            # The swap hooks sit in each block's _call_impl: compile forward so they stay outside the graph.
            return compile_swapped_blocks(transformer, **compile_kwargs) > 0
        fn(**compile_kwargs)
        return True
    except Exception as exc:  # noqa: BLE001 -- optimisation only, never fatal
        _emit(on_event, "warning", message = f"torch.compile disabled (eager fallback): {exc}")
        return False


def _pin_reduction_choices(compile_kwargs: dict) -> None:
    """Same-seed runs in fresh processes otherwise train different bits: inductor times near-tied reduction configs
    and R0_BLOCK sizes per process (warm cache included), so the compiled forward differs. Pins one of each, as the
    inference compile does; UNSLOTH_DIFFUSION_DYNAMIC_SCALE_RBLOCK=1 keeps inductor's per-process pick. The rblock
    knob is process-global and restored with the other perf flags on exit."""
    try:
        from core.inference import diffusion_compile_config as compile_config
        from core.inference.diffusion_speed import pin_reduction_configs

        if not compile_config.reduction_blocks_pinned():
            return
        compile_config.set_knob("torch._inductor.config", "dynamic_scale_rblock", False)
        pin_reduction_configs(compile_kwargs)
    except Exception:  # noqa: BLE001 -- reproducibility pin only, never fatal
        pass


def _dynamo_compile_counters() -> Optional[tuple[int, int, int]]:
    """(graph breaks, failed frames, unique graphs), or None."""
    try:
        from torch._dynamo.utils import counters
        frames = counters["frames"]
        return (
            sum(counters["graph_break"].values()),
            frames["total"] - frames["ok"],
            counters["stats"]["unique_graphs"],
        )
    except Exception:  # noqa: BLE001 -- diagnostics only
        return None


def _compile_engagement_warning(before, after) -> Optional[str]:
    """Why compiled blocks run eager since ``before`` (suppress_errors hides failures), else None."""
    if before is None or after is None:
        return None
    breaks, failed, graphs = (a - b for a, b in zip(after, before))
    if breaks > 0 or failed > 0:
        return (
            f"torch.compile did not fully engage ({breaks} graph break(s), {failed} frame(s) "
            f"fell back to eager): training continues, slower than compiled."
        )
    if graphs <= 0:
        return "torch.compile produced no graphs: the transformer blocks are running eager."
    return None


def _install_rocm_tunableop(device) -> bool:
    if device != "cuda" or not torch_is_rocm():
        return False
    import logging
    try:
        from core.inference import diffusion_rocm_tunableop as rocm_tunableop
        return bool(rocm_tunableop.install_for_training(None, logging.getLogger(__name__)))
    except Exception as exc:  # noqa: BLE001 - keep torch's default GEMM pick
        logging.getLogger(__name__).warning("rocm tunableop: %s", exc)
        return False


def _release_rocm_tunableop() -> None:
    try:
        from core.inference import diffusion_rocm_tunableop as rocm_tunableop
        rocm_tunableop.release_training()
    except Exception:  # noqa: BLE001
        pass


def run_dit_lora_training(
    config: DiffusionLoraConfig,
    *,
    on_event: Optional[EventCb] = None,
    should_stop: Optional[StopCb] = None,
) -> str:
    """Train a flow-matching DiT LoRA (FLUX.1 / FLUX.2 / FLUX.3 Klein / Qwen-Image / Qwen-Image-2.1 / Z-Image / Krea 2 /
    LTX-2 / Wan2.2-TI2V-5B) and export it. Resumable: ``cfg.resume_from_checkpoint`` restores the adapter, optimizer moments,
    LR position, EMA shadow, sampler cycle and RNG streams from a ``checkpoint-<N>`` bundle, and
    the loop runs steps N+1..train_steps (the TARGET TOTAL). A stop-and-save and every
    ``cfg.save_steps`` interval write such a bundle."""
    cfg = resolve_bucketing(config.normalized())
    spec = _SPECS.get(cfg.resolved_family)
    if spec is None:
        raise ValueError(f"No DiT trainer for family {cfg.resolved_family!r}")

    # DiT families need bf16, so fp16 is refused, not upgraded; validated before heavy imports so a host without diffusers still sees the real error.
    if cfg.mixed_precision == "fp16" and spec.force_bf16:
        raise ValueError(
            f"{spec.family} LoRA training requires bf16: fp16 overflows its fp32 RoPE / "
            f"embedder internals. Set mixed precision to bf16."
        )

    import torch

    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    _FLUX_STATIC.clear()
    _FLUX3_STATIC.clear()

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
    fp16_amp = device == "cuda" and dit_fp16_fallback(spec.family)
    # is_bf16_supported() counts emulation on CUDA and XPU, so gate on NATIVE bf16.
    if device == "cuda" and not fp16_amp and not flow_bf16_trainable():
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
    if fp16_amp:
        # Residual stream stays fp32; only autocast matmuls run fp16.
        weight_dtype = torch.float32
        mode = (cfg.base_precision or "nf4").strip().lower()
        if mode not in ("nf4", "auto") and not (mode == "int8" and _int8_w8a8(cfg)):
            raise ValueError(dit_fp16_dense_reason(mode))
        if mode == "int8":
            # An fp16 card trains int8 only as W8A8; decline before anything loads where it cannot run.
            decline = _int8_gemm_decline(device)
            if decline:
                raise ValueError(f"{decline}; use base_precision='nf4' or 'auto'.")

    # A local FLUX.3 pipeline is modular (modular_model_index.json, no model_index.json).
    _assert_trusted_base_model(
        cfg.base_model, allow_modular = cfg.resolved_family in MODULAR_BASE_FAMILIES
    )
    # Check the fetched repo: the canonical id would raise for a gated base redirected to its mirror.
    _assert_gated_access(cfg.fetch_base_model or cfg.base_model, cfg.hf_token)
    pairs = discover_image_caption_pairs(
        cfg.data_dir, instance_prompt = cfg.instance_prompt, caption_column = cfg.caption_column
    )
    # num_gpus > 1: plan the world (after its fallbacks) before resolving epochs, since every micro-step draws
    # train_batch_size images per rank. A started rank already received the resolved step count (num_epochs = 0).
    from core.training import diffusion_ddp

    ddp = diffusion_ddp.current()
    world, world_why = 1, None
    if ddp is None and int(getattr(cfg, "num_gpus", 1) or 1) > 1:
        world, world_why = diffusion_ddp.plan_world(cfg, device)
    # Resolve num_epochs to train_steps now the size is known; rebind cfg so all reads agree.
    cfg = replace(
        cfg,
        train_steps = resolve_train_steps(
            replace(cfg, train_batch_size = max(1, cfg.train_batch_size) * max(1, world)),
            len(pairs),
            [p for p, _ in pairs],
        ),
        num_epochs = 0,
    )
    # Validate resume before the multi-GB load; use resolved LoRA targets, not config default.
    identity = identity_for_config(
        cfg,
        dataset_pairs = pairs,
        resolved_targets = _select_lora_targets(cfg.lora_target_modules, spec.lora_targets),
    )
    identity = with_world_size(identity, ddp.world if ddp is not None else world)
    if cfg.resume_from_checkpoint:
        preflight_resume(
            cfg.resume_from_checkpoint, identity = identity, target_steps = cfg.train_steps
        )
    _emit(
        on_event,
        "model_load_started",
        stage = "conditioning",
        num_images = len(pairs),
        fetch_repo = training_fetch_repo(cfg),
    )
    if _check_stop():
        out_dir = Path(cfg.output_dir).expanduser()
        _emit(
            on_event,
            "complete",
            output_dir = str(out_dir),
            lora_path = None,
            stopped = True,
            steps_run = 0,
            # A stop with save=false is a DISCARD however early it lands; otherwise the resume fallback offers the source bundle back as if the attempt were still live.
            discarded = not save_on_stop,
        )
        return str(out_dir)

    # num_gpus > 1: this process is rank 0 of a data-parallel run (diffusion_ddp); a started rank finds its context.
    launched = None
    if ddp is None and int(getattr(cfg, "num_gpus", 1) or 1) > 1:
        if world_why:
            _emit(on_event, "warning", message = world_why)
        if world > 1:
            launched = ddp = diffusion_ddp.launch(
                cfg,
                world,
                on_failure = lambda msg: _emit(on_event, "error", message = msg, error = msg),
            )
    # Restore TF32 / cudnn.benchmark on exit, so in-process callers see no lasting change.
    perf_snap = _apply_perf_flags(cfg, device)
    tunableop = _install_rocm_tunableop(device)
    failed = True
    try:
        out = _train_dit(
            cfg,
            spec,
            pairs,
            rng,
            device,
            weight_dtype,
            on_event,
            _check_stop,
            lambda: save_on_stop,
            identity,
            fp16_amp = fp16_amp,
            **({"ddp": ddp} if ddp is not None else {}),
        )
        failed = False
        return out
    finally:
        _restore_perf_flags(perf_snap)
        # The SDPA alignment wrapper (installed by the compile) lives only as long as this run.
        from core.training.diffusion_sdpa_align import uninstall_sdpa_align_without_guard

        uninstall_sdpa_align_without_guard()
        if tunableop:
            _release_rocm_tunableop()
        if launched is not None:
            launched.close(failed = failed)


def _train_dit(
    cfg,
    spec,
    pairs,
    rng,
    device,
    weight_dtype,
    on_event,
    _check_stop,
    _save_on_stop,
    identity,
    fp16_amp = False,
    ddp = None,
):
    """The body of ``run_dit_lora_training``, split out so the backend perf flags are
    snapshot/restored around it in exactly one place. ``ddp``: this rank's diffusion_ddp context (None = one device)."""
    import torch
    import torch.nn.functional as F
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import cast_training_params
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    # diffusers honours no env var for its bars and is only imported from here.
    try:
        from loggers.config import quiet_third_party_progress_bars
        quiet_third_party_progress_bars()
    except Exception:  # noqa: BLE001 - never let log tidying stop a training run
        pass

    use_lora_targets = _select_lora_targets(cfg.lora_target_modules, spec.lora_targets)
    out_dir = Path(cfg.output_dir).expanduser()
    # Fetch from the byte-identical public mirror chosen in normalization; cfg.base_model stays canonical for the sidecar, completion event and resume identity.
    fetch_cfg = replace(cfg, base_model = cfg.fetch_base_model or cfg.base_model)

    # When every latent variant AND caption embedding is cached, the encoders never load.
    image_paths = [p for p, _ in pairs]
    captions = [c for _, c in pairs]
    uniq = sorted(set(captions))
    # CFG dropout needs the empty-prompt embedding precomputed before the encoders are freed.
    cfg_dropout = float(getattr(cfg, "cfg_dropout", 0.0) or 0.0)
    to_encode = uniq + ([""] if cfg_dropout > 0 and "" not in uniq else [])
    # Own dict: caption_embeds sizes the qwen compile pad bucket, which a long preview prompt must not grow.
    sample_plan = plan_samples(cfg, spec.family, captions) if spec.decode_latents else None
    if ddp is not None and not ddp.is_main:
        # Previews are rank 0's; the conditioning is read warm once rank 0 has written it and loaded its base.
        sample_plan = None
        ddp.wait_for("conditioning")
    sample_texts = sample_plan.encode_texts if sample_plan is not None else []
    sample_embeds: dict = {}
    # Kept past a failed round (which drops sample_plan) so a discard still removes what was written.
    sample_owner = sample_plan
    use_cache = cfg.cache_latents and os.environ.get(
        "UNSLOTH_DIFFUSION_NO_LATENT_CACHE", ""
    ) not in ("1", "true")

    from .diffusion_train_extras import effective_cond_cache_dir  # noqa: PLC0415

    # Unset = the default directory (on unless UNSLOTH_DIFFUSION_TRAIN_COND_CACHE=0); "off" = none.
    pcache_dir = effective_cond_cache_dir(getattr(cfg, "cond_cache_dir", None))

    def _open_pcache():
        # Namespace on the CHECKPOINT: keys carry only content, so caches would cross models.
        from .diffusion_train_extras import source_revision  # noqa: PLC0415

        namespace = f"{spec.family}_{cfg.base_model}_{source_revision(fetch_cfg.base_model)}"
        conditioning_key = getattr(spec, "conditioning_key", None)
        encoder = conditioning_key(fetch_cfg) if conditioning_key else ""
        return PersistentConditioningCache(
            pcache_dir,
            namespace,
            cfg.resolution,
            **({"text_encoder": encoder} if encoder else {}),
        )

    pcache = None
    if pcache_dir:
        try:
            pcache = _open_pcache()
        except Exception as exc:  # noqa: BLE001 -- the cache is an optimisation, never fatal
            _emit(on_event, "warning", message = f"conditioning cache disabled: {exc}")
    # Seeded crop/flip plan: stable cache keys across runs, so the warm check precedes loads.
    canvases, crop_room = plan_image_canvases(cfg, image_paths)
    plan = _plan_cache_variants(
        len(image_paths),
        cfg.cache_variants,
        cfg.center_crop,
        cfg.random_flip,
        cfg.seed,
        crop_room = crop_room,
    )

    pipe = None
    vae = None
    caption_embeds = None
    # Over the host-memory budget: keep the VAE and encode in-loop.
    latent_cache = None
    if pcache is not None and use_cache:
        caption_embeds, latent_cache = _load_warm_conditioning(
            pcache, image_paths, plan, to_encode, device, canvases, spec
        )
        if caption_embeds is not None:
            _emit(
                on_event,
                "preparing",
                stage = "cache_latents",
                done = len(image_paths),
                total = len(image_paths),
            )
    if caption_embeds is not None and sample_texts:
        # Previews need VAE and own embeddings; RNG-isolated, must not move training streams.
        _emit(
            on_event,
            "model_load_started",
            stage = "conditioning",
            fetch_repo = training_fetch_repo(cfg),
        )
        with isolated_sampling(device, False):
            with report_model_load_progress(on_event):
                pipe, vae, encoded = _load_conditioning(
                    spec, fetch_cfg, device, weight_dtype, sample_texts, pcache
                )
            _guard_vae_attention(vae)
            if encoded is None:
                encoded = _encode_prompts_cached(spec, pipe, sample_texts, device, pcache)
        sample_embeds = dict(zip(sample_texts, encoded))
        _free_text_encoders(pipe)
    if caption_embeds is None:
        latent_cache = None
        extra = [t for t in sample_texts if t not in to_encode]
        with report_model_load_progress(on_event):
            pipe, vae, encoded = _load_conditioning(
                spec, fetch_cfg, device, weight_dtype, to_encode + extra, pcache, _open_pcache
            )
        if encoded is None:
            pcache, encoded = _encode_prompts_after_load(
                spec, pipe, to_encode + extra, device, pcache, _open_pcache
            )
        caption_embeds = {cap: emb for cap, emb in zip(to_encode, encoded)}
        all_embeds = dict(zip(to_encode + extra, encoded))
        sample_embeds = {t: all_embeds[t] for t in sample_texts}
        _free_text_encoders(pipe)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "xpu":
            torch.xpu.empty_cache()
        if vae is not None:
            vae.to(device)
            _guard_vae_attention(vae)

        # The cache keeps the posterior affine parameters, so per-step sampling noise is preserved.
        if use_cache:
            latent_cache = _build_latent_cache(
                spec,
                vae,
                image_paths,
                cfg,
                device,
                weight_dtype,
                on_event,
                _check_stop,
                pcache = pcache,
                plan = plan,
                canvases = canvases,
            )
            if latent_cache is LATENT_CACHE_OVER_BUDGET:
                # Over the host-memory budget: keep the VAE and encode in-loop.
                latent_cache = None
            elif latent_cache is None:
                _emit(
                    on_event,
                    "complete",
                    output_dir = str(out_dir),
                    lora_path = None,
                    stopped = True,
                    steps_run = 0,
                    # A discard is a discard however early the stop lands.
                    discarded = not _save_on_stop(),
                )
                return str(out_dir)
    # VAE parked on the host between rounds when the latent cache would have freed it: training VRAM unchanged.
    sample_vae = vae if sample_plan is not None else None
    if sample_vae is not None and latent_cache is not None:
        sample_vae.to("cpu")
    if latent_cache is not None and vae is not None:
        try:
            pipe.vae = None
        except Exception:  # noqa: BLE001 -- a pipeline without a settable vae keeps it
            pass
        del vae
        vae = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "xpu":
            torch.xpu.empty_cache()
    # Variant picks use their own stream so the training loop index/noise draws stay seed-deterministic.
    variant_rng = random.Random(cfg.seed + 1)
    caption_embeds = _pin_caption_embeds(caption_embeds, device)

    if ddp is not None:
        ddp.release("conditioning")
    # Transformer loads last, at resolved precision: nf4 by default, 'auto' picks from free VRAM.
    if fp16_amp:
        # The W8A8 int8 base computes in the autocast dtype, so the fp16 path can take it too.
        w8a8_fp16 = (cfg.base_precision or "").strip().lower() == "int8" and _int8_w8a8(cfg)
        base_precision = "int8" if w8a8_fp16 else "nf4"
    else:
        base_precision = _resolve_base_precision(cfg, spec, device)
    if ddp is not None:
        own = base_precision
        base_precision = ddp.agree_precision(base_precision)
        message = _precision_agreement_warning(
            own, base_precision, getattr(ddp, "precision_picks", None)
        )
        if message and ddp.is_main:
            _emit(on_event, "warning", message = message)
        ddp.wait_for("transformer")
    swap_request = block_swap_request(cfg)
    # auto's int8 band: bf16 with as many blocks swapped as needed (often none) trains faster at bf16 accuracy.
    auto_swap = (
        swap_request is None
        and ddp is None
        and not block_swap_explicit_off(cfg)
        and _auto_block_swap_wanted(cfg, base_precision, device, spec)
    )
    if auto_swap:
        base_precision, swap_request = "bf16", "auto"
    _emit(
        on_event,
        "model_load_started",
        stage = "quantizing"
        if base_precision == "nf4" and not repo_is_prequantized(fetch_cfg.base_model)
        else "transformer",
        fetch_repo = training_fetch_repo(cfg),
    )
    swap_error = block_swap_error(
        swap_request,
        base_precision,
        device,
        cfg.gradient_checkpointing,
        integrated = bool(swap_request) and _device_is_integrated(device),
        cfg = cfg,
    )
    if swap_request and fp16_amp:
        swap_error = "block_swap needs a GPU with bf16: this one trains the fp16 fallback. Turn block_swap off."
    if swap_error:
        raise ValueError(swap_error)
    # A swapped fp8 / W8A8 base converts inside install_dit_block_swap; the conversions below are skipped.
    lowp_swap = swap_lowp_mode(base_precision, cfg) if swap_request else None
    with report_model_load_progress(on_event):
        transformer = spec.load_transformer(
            fetch_cfg, "cpu" if swap_request else device, weight_dtype, base_precision
        )
    if ddp is not None:
        ddp.release("transformer")
    base_is_bnb = base_precision == "nf4"
    fp16_report = None
    if fp16_amp:
        from core.training.diffusion_dit_fp16 import install_fp32_islands, prepare_fp16_base

        # The W8A8 int8 base is still bf16 on the host here: cast what remains after it lands on the device.
        fp16_report = {} if base_precision == "int8" else prepare_fp16_base(transformer)

    transformer.requires_grad_(False)

    def _lora_config():
        # Fresh per attach: PEFT rewrites a config's target_modules in place.
        return LoraConfig(
            r = cfg.lora_rank,
            lora_alpha = cfg.lora_alpha,
            lora_dropout = cfg.lora_dropout,
            init_lora_weights = "gaussian",
            target_modules = list(use_lora_targets),
        )

    transformer.add_adapter(_lora_config())
    if spec.after_adapter is not None:
        spec.after_adapter(transformer, cfg)
    scaled_mm_calls0 = 0
    if fp16_amp:
        from core.training.diffusion_dit_fp16 import scaled_mm_stats

        # After the adapter, so the island wraps the PEFT layer.
        fp16_report["fp32_islands"] = len(
            install_fp32_islands(transformer, spec.family, device, report = fp16_report)
        )
        scaled_mm_calls0 = scaled_mm_stats()["calls"]
    swapping = False
    if swap_request:
        try:
            swap_info = install_dit_block_swap(
                transformer,
                device,
                swap_request,
                tokens = _block_swap_tokens(spec, cfg) + _long_caption_tokens(spec, caption_embeds),
                batch = cfg.train_batch_size,
                lowp = _lowp_swap_spec(transformer, lowp_swap, cfg.resolved_family, device),
            )
        except ValueError as exc:
            if not auto_swap:
                raise
            # The host copy is intact, so auto falls back to the int8 it would have picked.
            base_precision = "int8"
            _emit(
                on_event, "warning", message = f"block_swap unavailable, training int8 instead: {exc}"
            )
        else:
            swapping = swap_info["swapped_blocks"] > 0
            _emit(
                on_event,
                "block_swap",
                **{
                    k: swap_info[k]
                    for k in ("swapped_blocks", "total_blocks", "host_gib", "pinned_gib")
                },
            )
            _emit(
                on_event,
                "warning",
                message = (
                    f"block_swap: {swap_info['swapped_blocks']} of {swap_info['total_blocks']} blocks stream from "
                    f"{swap_info['host_gib']} GiB of host RAM ({swap_info['pinned_gib']} GiB pinned)."
                ),
            )
    gc_budget = None
    if cfg.gradient_checkpointing:
        # Keeps as many blocks' activations as the card has room for after step 1; None = every block checkpointed.
        # With block swap the swapped blocks stay checkpointed and only resident blocks are planned.
        gc_budget = enable_budgeted_checkpointing(transformer, device)
        if gc_budget is None:
            enable_diffusion_gradient_checkpointing(transformer, mode = _checkpoint_mode(swapping))
    cast_training_params(transformer, dtype = torch.float32)
    lora_params = [p for p in transformer.parameters() if p.requires_grad]

    # Convert AFTER the LoRA attaches so the adapter modules stay high precision.
    w8a8_on = lowp_swap == "int8_w8a8" or (
        base_precision == "int8"
        and _build_int8_base(transformer, on_event, cfg, device = device, fp16_amp = fp16_amp)
    )
    if fp16_amp and w8a8_on:
        fp16_report.update(prepare_fp16_base(transformer))
    if base_precision == "int8":
        # Re-collect: the move to device must not leave the optimizer holding host tensors.
        lora_params = [p for p in transformer.parameters() if p.requires_grad]
    if base_precision == "fp8" and lowp_swap != "fp8":
        reload_nf4 = None
        try:
            if not _apply_fp8_training(transformer, on_event, cfg.resolved_family, device = device):
                base_precision = "bf16"
        except Fp8FallbackDoesNotFit as exc:
            reload_nf4 = str(exc)
        if reload_nf4 is not None:
            # Below the bf16 fit the base only trains quantized: reload it as nf4 (no fp8 here, and no block swap
            # either: Auto never picks fp8 with one), with the same adapter and checkpointing. Outside the handler,
            # so the exception's traceback no longer holds the conversion frame's reference to the old base.
            _emit(
                on_event,
                "warning",
                message = f"fp8 training unavailable ({reload_nf4}); the bf16 base does not fit, training nf4 instead.",
            )
            transformer = None
            lora_params = None
            gc.collect()
            _empty_device_cache(device)
            with report_model_load_progress(on_event):
                transformer = spec.load_transformer(fetch_cfg, device, weight_dtype, "nf4")
            base_precision, base_is_bnb = "nf4", True
            transformer.requires_grad_(False)
            transformer.add_adapter(_lora_config())
            if spec.after_adapter is not None:
                spec.after_adapter(transformer, cfg)
            gc_budget = None
            if cfg.gradient_checkpointing:
                gc_budget = enable_budgeted_checkpointing(transformer, device)
                if gc_budget is None:
                    enable_diffusion_gradient_checkpointing(
                        transformer, mode = _checkpoint_mode(False)
                    )
            cast_training_params(transformer, dtype = torch.float32)
        # Re-collect: a host-resident fp8 load just moved, so the optimizer must not hold host tensors.
        lora_params = [p for p in transformer.parameters() if p.requires_grad]
    if base_precision == "mxfp8" and not _apply_mxfp8_training(
        transformer, on_event, cfg.resolved_family
    ):
        base_precision = "bf16"
    if ddp is not None:
        from core.training.diffusion_ddp import lowp_layers_digest

        # The conversion fallbacks above ran per rank: refuse on every rank if they left different bases.
        ddp.check_effective_precision(
            "int8_w8a8" if base_precision == "int8" and w8a8_on else base_precision,
            layers = lowp_layers_digest(transformer),
        )
        # Same seed, so already equal; the broadcast makes the replicas identical whatever the load consumed.
        ddp.broadcast_params(lora_params)

    # LoRA EMA shadows ONLY the trainable adapter params; initialised after the precision conversions so it tracks the final fp32 objects.
    ema = LoRAEMA(transformer, decay = cfg.ema_decay) if getattr(cfg, "ema_decay", 0.0) else None

    # fp16 compile measured only on the nf4 base (T4, FLUX.2 klein); the fp16 W8A8 int8 base stays eager.
    fp16_compile = fp16_amp and base_precision == "nf4" and dit_fp16_compile_ok(spec.family)
    if fp16_amp and not fp16_compile:
        _warn_fp16_compile_declined(cfg, on_event)
    compiled = (
        False
        # The torchao weight-only int8 fallback cannot trace in training, whatever the W8A8 setting asked for.
        if (fp16_amp and not fp16_compile) or (base_precision == "int8" and not w8a8_on)
        else _maybe_compile_transformer(
            transformer,
            cfg,
            base_is_bnb,
            device,
            on_event,
            base_precision,
            resume_steps_left(cfg, identity),
            block_swap = swapping,
        )
    )
    qwen_pad_to = _compiled_text_pad_to(spec.family, compiled, caption_embeds, cfg.train_batch_size)

    optimizer = _make_optimizer(
        lora_params, cfg.learning_rate, recorded_optimizer_class(cfg, identity)
    )
    if spec.training_scheduler is not None:
        scheduler = spec.training_scheduler(fetch_cfg)
    else:
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            fetch_cfg.base_model, subfolder = "scheduler", token = cfg.hf_token
        )
    # getattr defaults keep an un-normalized config on the historical behaviour.
    flow_shift = getattr(cfg, "flow_shift", None)
    if flow_shift is None and spec.family in AUTO_FLOW_SHIFT_FAMILIES:
        flow_shift = "auto"
    training_mu = (
        spec.training_mu(scheduler.config, cfg)
        if flow_shift == "auto" and spec.training_mu is not None
        else None
    )
    sigma_table = _training_sigma_table(scheduler, flow_shift, training_mu)
    shift_active = sigma_table is not scheduler.sigmas
    num_train_ts = scheduler.config.num_train_timesteps
    bell_weights = (
        _bell_loss_weights(num_train_ts).to(device)
        if str(getattr(cfg, "weighting_scheme", "none") or "none") == "bell"
        else None
    )
    # Warmup/decay count optimizer steps; scaling by accumulation would stretch warmup.
    lr_sched = get_scheduler(
        cfg.lr_scheduler,
        optimizer = optimizer,
        num_warmup_steps = cfg.lr_warmup_steps,
        num_training_steps = cfg.train_steps,
    )

    scaler = torch.amp.GradScaler("cuda", enabled = fp16_amp)
    from core.training.diffusion_lora_fast import (
        Nf4DequantCache,
        attach_training_hooks,
        bucket_activation_scale,
        cache_vram_handler,
        set_vram_request_handler,
        fast_lora_enabled,
        fast_lora_lowp_layers,
        fast_lora_stats,
        install_fast_lora,
        mark_lora_updated,
        uninstall_fast_lora,
    )

    # Eager only: a compiled graph already fuses PEFT's casts. The dequant cache needs CUDA's free-memory probe.
    dequant_cache = None
    fast_lora_layers = 0
    # LoRA linears on the fast path over a frozen W8A8 int8 / fp8 base (UNSLOTH_DIFFUSION_FAST_LORA_LOWP=0: none).
    fast_lora_lowp = {}
    fast_lora_hooks = ()
    if not compiled and device in ("cuda", "xpu") and fast_lora_enabled():
        int8_cache = base_precision == "int8" and not w8a8_on
        if _dequant_cache_wanted(base_is_bnb, device, fp16_amp, int8_base = int8_cache):
            dequant_cache = Nf4DequantCache()
        fast_lora_layers = install_fast_lora(transformer, dequant_cache, int8 = int8_cache)
        fast_lora_lowp = fast_lora_lowp_layers(transformer)
        if fast_lora_layers:
            # After each optimizer step: recast the bf16 masters; after step 1: size the dequant cache.
            fast_lora_hooks = attach_training_hooks(
                optimizer,
                dequant_cache,
                bucket_activation_scale(canvases),
                # With a gc budget, _plan_after_first_step reports the plan.
                None
                if gc_budget is not None
                else (lambda stats: _emit(on_event, "dequant_cache_planned", **stats)),
                lambda kind, stats: _emit(on_event, kind, **stats),
            )
            if dequant_cache is not None:
                # Studio asks for this room back before another model loads on the card (lend_vram).
                set_vram_request_handler(cache_vram_handler(dequant_cache))
        else:
            dequant_cache = None

    _emit(
        on_event,
        "model_load_completed",
        compiled = compiled,
        base_precision = base_precision,
        fast_lora_layers = fast_lora_layers,
        fast_lora_lowp_layers = sum(fast_lora_lowp.values()),
        **(_fp16_load_fields(fp16_report) if fp16_amp else {}),
    )
    # Read the commit after the base is on disk: an earlier identity says unresolved, so resume cannot detect a moved repo. Record the repo actually fetched.
    identity = with_resolved_revision(identity, fetch_cfg.base_model)
    # See the SDXL trainer: the cache path the loop actually took, not the one requested.
    identity = with_cache_mode(identity, latent_cache is not None)
    # base_precision is resolved now (auto, or fp8/mxfp8 fallback to bf16); without this the bundle records a base it never trained on.
    identity = with_resolved_base_precision(identity, base_precision)
    if base_precision == "int8":
        identity = with_int8_kernel(identity, w8a8_on)
    if getattr(spec, "dit_source", None) is not None:
        identity = with_resolved_dit(identity, *spec.dit_source(fetch_cfg))

    transformer.train()
    n_images = len(image_paths)
    batch_size = cfg.train_batch_size
    # Permutation cycles cover all images in short runs; buckets stack latents into one shape.
    index_sampler = (
        PermutationBatchSampler(n_images, rng)
        if canvases is None
        else BucketBatchSampler(bucket_groups(canvases), rng)
    )

    # Restores all run state before the loop so training resumes at resumed + 1; None for fresh runs.
    rng_streams = {"loop": rng, "variant": variant_rng}
    restored = restore_resume_state(
        cfg,
        model = transformer,
        optimizer = optimizer,
        lr_scheduler = lr_sched,
        identity = identity,
        on_event = on_event,
        ema = ema,
        sampler = index_sampler,
        rng_streams = rng_streams,
    )
    resumed = restored.step if restored is not None else 0
    skipped_steps = (
        _restore_scaler(restored.progress, scaler) if fp16_amp and restored is not None else 0
    )
    # Resuming from A into reused dir B: the bundles of B are foreign, and the first save must clear them or a higher-numbered one outranks this run.
    resumed_here = bool(resumed) and resumed_into_this_dir(cfg, out_dir)
    # The bundles already here when this run started, so a discard removes only what this run wrote.
    preexisting_checkpoints = snapshot_checkpoints(out_dir)
    if restored is not None:
        was = restored.progress.get("resolved_base_precision")
        if was and was != base_precision:
            # Not fatal, since only the numerics of the frozen base change; base_precision auto picks from free VRAM, so this can happen silently.
            _emit(
                on_event,
                "warning",
                message = (
                    f"Resuming a checkpoint trained with a {was} base in {base_precision}; "
                    f"set base_precision explicitly to keep them identical."
                ),
            )

    stopped = False
    # Carried over so avg_loss stays an average over the whole run, not just since the resume.
    running_loss = restored.running_loss if restored is not None else 0.0
    peak_gb = 0.0
    t_start = time.time()
    t_steady = None
    t_rate = t_start
    # Starts at the resumed step so a no-op resume still reports the real step.
    done = resumed

    def _save_checkpoint(step: int) -> None:
        # write_resume_checkpoint emits its own saved/failed events, so a crash after a save stays resumable.
        _written, _error = write_resume_checkpoint(
            cfg,
            step = step,
            model = transformer,
            optimizer = optimizer,
            lr_scheduler = lr_sched,
            identity = identity,
            on_event = on_event,
            ema = ema,
            sampler = index_sampler,
            rng_streams = rng_streams,
            # The identity records the REQUESTED mode, which cannot tell nf4 from bf16 under "auto".
            progress = _resume_progress(
                {"running_loss": running_loss, "resolved_base_precision": base_precision},
                scaler,
                skipped_steps,
                fp16_amp,
            ),
            # NOT discard_existing: a cancelled retrain would destroy the run being retrained.
            discard_existing = False,
            # A branched resume must not prune the higher-numbered checkpoints it did not write.
            preexisting = preexisting_checkpoints,
        )

    # Reconciles the fp32 LoRA params with the bnb 4-bit base matmuls.
    autocast = (
        torch.autocast(device_type = device, dtype = torch.float16 if fp16_amp else torch.bfloat16)
        if device in ("cuda", "xpu")
        else nullcontext()
    )

    def _render_dit(index, prompt):
        shape, seq_len = spec.latent_shape(
            sample_vae, sample_plan.resolution, sample_plan.resolution
        )
        extra = spec.sample_forward_kwargs or {}

        def velocity(x, t, sig, embeds):
            with autocast:
                return spec.forward(
                    transformer, x, t, sig, embeds, cfg, device, weight_dtype, **extra
                )

        cond = spec.collate([sample_embeds[prompt]], device, weight_dtype)
        uncond = (
            spec.collate([sample_embeds[""]], device, weight_dtype)
            if sample_plan.uses_cfg
            else None
        )
        latents = euler_flow_sample(
            plan = sample_plan,
            index = index,
            latent_shape = shape,
            image_seq_len = seq_len,
            family = spec.family,
            scheduler_config = scheduler.config,
            velocity = velocity,
            cond = cond,
            uncond = uncond,
            device = device,
            weight_dtype = weight_dtype,
            stop_requested = _stop_during_sample,
        )
        return spec.decode_latents(sample_vae, latents.to(next(sample_vae.parameters()).device))

    # The stop poll drains the request, so one seen mid-round is latched here for the loop to act on.
    stop_latched = False

    def _stop_during_sample() -> bool:
        nonlocal stop_latched
        if not stop_latched and _check_stop():
            stop_latched = True
        return stop_latched

    # Set below once the budget is known; a preview before then has no copies to drop.
    fp8_backward = None

    def _sample(step: int) -> None:
        nonlocal sample_plan, t_rate, t_steady
        if sample_plan is None:
            return
        t_round = time.time()
        parked = next(sample_vae.parameters()).device.type == "cpu"
        if dequant_cache is not None:
            # The preview needs the room; the following steps refill the cache.
            dequant_cache.suspend()
        if fp8_backward is not None:
            # Same for the fp8 backward copies (a preview runs no backward; the next one refills them).
            fp8_backward.clear(keep_budget = True)
        try:
            with isolated_sampling(device, compiled):
                transformer.eval()
                if parked:
                    sample_vae.to(device)
                run_sample_round(
                    sample_plan, step, _render_dit, on_event, _emit, _stop_during_sample
                )
        except Exception as exc:  # noqa: BLE001 -- previews are diagnostics, never a reason to lose the run
            _emit(on_event, "warning", message = f"Sample images disabled after an error: {exc}")
            sample_plan = None
        finally:
            transformer.train()
            if dequant_cache is not None:
                dequant_cache.resume()
            if fast_lora_layers:
                # A preview may swap EMA weights in and out of the LoRA masters.
                mark_lora_updated()
            if parked:
                sample_vae.to("cpu")
                if device == "cuda":
                    torch.cuda.empty_cache()
                elif device == "xpu":
                    torch.xpu.empty_cache()
            spent = time.time() - t_round
            t_rate += spent
            if t_steady is not None:
                t_steady += spent

    if sample_plan is not None and resumed < cfg.train_steps:
        _sample(resumed)

    def _forward_backward(latents, noise, timesteps, sigmas, noisy, embeds):
        with autocast:
            model_pred = spec.forward(
                transformer, noisy, timesteps, sigmas, embeds, cfg, device, weight_dtype
            )
            target = noise - latents
            if bell_weights is None:
                loss = F.mse_loss(model_pred.float(), target.float(), reduction = "mean")
            else:
                per = F.mse_loss(model_pred.float(), target.float(), reduction = "none")
                w_idx = (sigmas.flatten().float() * num_train_ts).long().clamp(0, num_train_ts - 1)
                w = bell_weights[w_idx].view(-1, *([1] * (per.ndim - 1)))
                loss = (per * w).mean()
        if fp16_amp:
            scaler.scale(loss / cfg.gradient_accumulation_steps).backward()
        else:
            (loss / cfg.gradient_accumulation_steps).backward()
        return loss

    def _retry_fully_checkpointed():
        # Partial gradients of the failed micro-step are already accumulated, so the whole step reruns from its inputs.
        # Each out-of-memory error halves the kept blocks; with none left every block is checkpointed.
        while True:
            gc_budget.step_down()
            if fp8_backward is not None:
                fp8_backward.clear()
            if dequant_cache is not None:
                dequant_cache.reserve(
                    gc_budget.kept_bytes if gc_budget.keep and not gc_budget.disabled else 0,
                    from_plan = True,
                )
            optimizer.zero_grad(set_to_none = True)
            if swapping:
                reset_block_swaps(transformer)
            gc.collect()
            _empty_device_cache(device)
            # Restart the peak: step 1's cache plan reads it, and the failed peak would plan the cache to nothing.
            train_peak.pause()
            train_peak.resume()
            _emit(on_event, "warning", message = step_down_message(gc_budget))
            try:
                losses = replay.replay(_forward_backward)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not gc_budget.can_retry or not is_out_of_memory(exc):
                    raise
                continue
            break
        acc = None
        for loss in losses:
            acc = accumulate_loss(acc, loss, cfg.gradient_accumulation_steps)
        if not gc_budget.can_retry:
            replay.clear()
        return acc

    # Host copies of the step's inputs and RNG states, only while a budgeted step could still need a rerun.
    replay = StepReplay(device) if gc_budget is not None else None
    fp8_backward = None
    if (base_precision == "fp8" or w8a8_on) and gc_budget is not None:
        from core.training.diffusion_frozen_fp8 import fp8_backward_vram_handler

        if base_precision == "fp8":
            from core.training.diffusion_frozen_fp8 import BACKWARD_WEIGHTS
        else:  # the W8A8 int8 base keeps its column-major weights the same way, in its own module-keyed cache
            from core.training.diffusion_frozen_int8 import BACKWARD_WEIGHTS
        fp8_backward = BACKWARD_WEIGHTS
        fp8_backward.clear()
        fp8_backward.active = fp8_backward.enabled()
        if dequant_cache is None:
            set_vram_request_handler(
                fp8_backward_vram_handler(fp8_backward, room = gc_budget.spare_bytes_now)
            )
    train_peak = TrainingPeakMemory(device)
    compile_watch = _dynamo_compile_counters() if compiled else None
    consecutive_skips = 0
    # Data parallel: every rank draws the global batch from the same streams and trains its own slice.
    draw_size = batch_size * (ddp.world if ddp is not None else 1)
    if ddp is not None:
        # A stop seen during the opening preview (rank 0 only) must end every rank together.
        stop_latched = ddp.any_flag(stop_latched)
        # A resume restored each card's generator from rank 0's save; the noise stream must continue from rank 0's.
        ddp.sync_rng()
    # while, not range: an fp16 overflow step applies no update and is not counted.
    opt_step = resumed
    while opt_step < cfg.train_steps:
        if stop_latched:
            stopped = True
            break
        optimizer.zero_grad(set_to_none = True)
        step_acc = None
        if replay is not None:
            replay.clear()
        for _ in range(cfg.gradient_accumulation_steps):
            idxs = index_sampler.next_batch(draw_size)
            if canvases is not None:
                idxs = idxs[1]
            if latent_cache is not None:
                latents = _sample_cached_latents(
                    latent_cache, idxs, variant_rng, device, weight_dtype
                )
                if ddp is not None:
                    latents = latents[ddp.batch_slice(batch_size)]
            else:
                # Only this rank encodes its slice; others advance the shared crop/flip stream.
                own = (
                    range(len(idxs))
                    if ddp is None
                    else range(len(idxs))[ddp.batch_slice(batch_size)]
                )
                px = []
                for j, i in enumerate(idxs):
                    load = _load_pixel_tensor if j in own else _skip_pixel_draws
                    px.append(
                        load(
                            image_paths[i],
                            cfg.resolution if canvases is None else canvases[i],
                            cfg.center_crop,
                            cfg.random_flip,
                            rng,
                        )
                    )
                px = torch.stack([px[j] for j in own]).to(device)
                if ddp is None:
                    latents = spec.encode_latents(vae, px).to(weight_dtype)
                else:
                    # The posterior sample draws a rank-private stream, so the shared one (noise, timesteps) stays in
                    # step across ranks and no two ranks reuse one posterior draw.
                    with _rank_private_rng(device, rng.getrandbits(62) + ddp.rank):
                        latents = spec.encode_latents(vae, px).to(weight_dtype)

            # Noise and timesteps are drawn for the whole global batch (1 GPU: the batch), then sliced to this rank.
            noise = torch.randn(
                (draw_size, *latents.shape[1:]), dtype = latents.dtype, device = latents.device
            )
            timesteps, t_indices = _sample_timesteps(
                scheduler, draw_size, device, spec.timestep_density
            )
            sigmas = _gather_sigmas(sigma_table, t_indices, device, weight_dtype, latents.ndim)
            if shift_active:
                # timestep = sigma * num_train_timesteps, gathered in fp32 so bf16 rounding never skews it.
                timesteps = (
                    sigma_table[t_indices]
                    .to(device = device, non_blocking = True)
                    .to(dtype = torch.float32)
                    .flatten()
                    * num_train_ts
                )
            picked = [
                caption_embeds[""]
                if cfg_dropout > 0 and rng.random() < cfg_dropout
                else caption_embeds[captions[i]]
                for i in idxs
            ]
            if ddp is not None:
                mine = ddp.batch_slice(batch_size)
                noise, timesteps, sigmas = (t[mine] for t in (noise, timesteps, sigmas))
                picked = picked[mine]
            noisy = (1.0 - sigmas) * latents + sigmas * noise
            embeds = spec.collate(
                picked,
                device,
                weight_dtype,
                pad_to = qwen_pad_to,
            )
            inputs = (latents, noise, timesteps, sigmas, noisy, embeds)
            if gc_budget is not None and not gc_budget.planned and canvases is not None:
                # Bucketed runs: the plan is measured on this step's canvas and scaled to the largest bucket.
                gc_budget.note_canvas(max(canvases[i][0] * canvases[i][1] for i in idxs))
            if replay is not None and gc_budget.records_inputs:
                replay.record(inputs)
            oom = False
            try:
                loss = _forward_backward(*inputs)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if replay is None or not gc_budget.can_retry or not is_out_of_memory(exc):
                    raise
                oom = True
            if oom:
                # Outside the except block so the failed graph dies with its traceback; drop every device reference
                # to the step's micro-batches so the host-copy rerun has a clean step's memory.
                inputs = latents = noise = timesteps = t_indices = sigmas = noisy = embeds = None
                px = loss = step_acc = None
                step_acc = _retry_fully_checkpointed()
            else:
                step_acc = accumulate_loss(step_acc, loss, cfg.gradient_accumulation_steps)

        if ddp is not None:
            # Before unscale / clip: every rank then sees the same averaged (still loss-scaled) gradients.
            step_acc = ddp.all_reduce_grads(lora_params, step_acc)
        if fp16_amp:
            scaler.unscale_(optimizer)
        grad_norm = None
        if cfg.max_grad_norm and cfg.max_grad_norm > 0:
            # Pre-clip norm: the UI's health signal.
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, cfg.max_grad_norm))
        step_loss = loss_value(step_acc)
        plan_now = gc_budget is not None and not gc_budget.planned
        if plan_now:
            fb_peak = torch.cuda.max_memory_allocated()
            alloc_before_step = torch.cuda.memory_allocated()
        if not _optimizer_update(optimizer, lr_sched, scaler, fp16_amp):
            # Skipped update: LR schedule, EMA, step counter and checkpointing budget must not advance.
            skipped_steps += 1
            consecutive_skips += 1
            if consecutive_skips >= FP16_MAX_CONSECUTIVE_SKIPS:
                raise RuntimeError(_fp16_overflow_message(spec, consecutive_skips, step_loss))
            stop_skip = _check_stop()
            if ddp is not None:
                stop_skip = ddp.any_flag(stop_skip)
            if stop_skip:
                stopped = True
                break
            continue
        consecutive_skips = 0
        if plan_now:
            _plan_after_first_step(
                gc_budget,
                dequant_cache,
                fb_peak,
                alloc_before_step,
                max(c[0] * c[1] for c in canvases) if canvases is not None else None,
                lambda stats: _emit(on_event, "dequant_cache_planned", **stats),
            )
            if fp8_backward is not None:
                # What kept activations leave of the plan's room holds column-major fp8 weights for grad_x.
                fp8_backward.plan(gc_budget.spare_bytes)
        if ema is not None:
            ema.update(transformer)

        running_loss += step_loss
        done = opt_step + 1
        opt_step = done
        now = time.time()
        # Rates count only the steps THIS process ran, so a resumed run does not divide by steps it never executed.
        ran_here = done - resumed
        if ran_here == 1:
            # Step 1 pays the one-time costs (cudnn autotune, compile warmup), so the reported rate starts after it.
            t_steady = now
        if compile_watch is not None:
            reason = _compile_engagement_warning(compile_watch, _dynamo_compile_counters())
            if reason:
                _emit(on_event, "warning", message = reason)
                compile_watch = None
        if done % cfg.log_every == 0 or done == cfg.train_steps:
            peak_gb = train_peak.gb()
            per_step = draw_size * cfg.gradient_accumulation_steps
            if t_steady is not None and ran_here > 1:
                sps = round((ran_here - 1) * per_step / max(now - t_steady, 1e-6), 3)
            else:
                sps = round(ran_here * per_step / max(now - t_rate, 1e-6), 3)
            extra_progress = (
                {"grad_scale": scaler.get_scale(), "skipped_steps": skipped_steps}
                if fp16_amp
                else {}
            )
            _emit(
                on_event,
                "progress",
                step = done,
                total_steps = cfg.train_steps,
                loss = round(step_loss, 5),
                avg_loss = round(running_loss / done, 5),
                learning_rate = lr_sched.get_last_lr()[0],
                grad_norm = round(grad_norm, 5) if grad_norm is not None else None,
                samples_per_second = sps,
                peak_memory_gb = peak_gb or None,
                **extra_progress,
            )
        stop_now = _check_stop()
        if not stop_now and sample_plan is not None and sample_plan.due(done, cfg.train_steps):
            train_peak.pause()
            _sample(done)
            train_peak.resume()
            stop_now = stop_latched
        if ddp is not None:
            stop_now = ddp.any_flag(stop_now)
        # Skipped on the final and stop steps (the stop path saves there); under DDP only rank 0
        # saves, its RNG state being every rank's, and resume re-syncs it via ddp.sync_rng().
        if (
            not stop_now
            and (ddp is None or ddp.is_main)
            and cfg.save_steps
            and done % cfg.save_steps == 0
            and done < cfg.train_steps
        ):
            _save_checkpoint(done)
        if stop_now:
            stopped = True
            break

    if fp8_backward is not None:
        import logging

        logging.getLogger(__name__).info("frozen backward weights: %s", fp8_backward.stats())
        if dequant_cache is None:
            set_vram_request_handler(None)
        fp8_backward.clear()
        fp8_backward.active = False
    # Layers installed next to the scaled-GEMM forwards actually taken: an install the forward never reaches shows 0.
    fp16_stats = _fp16_run_stats(fp16_report, scaled_mm_calls0) if fp16_amp else {}
    if fp16_stats:
        import logging
        logging.getLogger(__name__).info("fp16 scaled GEMM: %s", fp16_stats)
        if not fast_lora_layers:
            _emit(on_event, "fp16_stats", **fp16_stats)
    if fast_lora_layers:
        stats = {**fast_lora_stats(), **fp16_stats}
        if fast_lora_lowp:
            stats["fast_lora_lowp_layers"] = sum(fast_lora_lowp.values())
            stats["fast_lora_lowp_by_kind"] = dict(fast_lora_lowp)
        if dequant_cache is not None:
            stats["dequant"] = dequant_cache.stats()
            set_vram_request_handler(None)
            dequant_cache.release()
        _emit(on_event, "fast_lora_stats", **stats)
        for handle in fast_lora_hooks:
            handle.remove()
        # Saving and any later reuse of this transformer see PEFT's own modules again.
        uninstall_fast_lora(transformer)

    ddp_report = None
    if ddp is not None:
        # Every rank leaves the loop at the same step; the checksum proves the replicas never drifted apart.
        rows = ddp.gather(
            {
                "rank": ddp.rank,
                "steps": done,
                "peak_gib": train_peak.gb() or None,
                "max_alloc_gib": round(torch.cuda.max_memory_allocated() / (1 << 30), 3)
                if device == "cuda"
                else None,
                "lora_checksum": ddp.params_checksum(lora_params),
            }
        )
        ddp.finished = True
        if not ddp.is_main:
            return str(out_dir)
        ddp_report = {
            **ddp.stats(),
            "ranks": rows,
            "params_in_sync": len({r["lora_checksum"] for r in rows}) == 1,
        }

    lora_path: Optional[str] = None
    catalog_path: Optional[str] = None
    ema_path: Optional[str] = None
    if not (stopped and not _save_on_stop()):
        out_dir.mkdir(parents = True, exist_ok = True)
        # Write the bundle BEFORE the adapter export: if that export fails, the run still comes back.
        if stopped and done > 0:
            _save_checkpoint(done)
        layers = get_peft_model_state_dict(transformer)
        save_adapter = _adapter_saver(spec, transformer)
        save_adapter(pipe, str(out_dir), layers)
        lora_path = str(out_dir / DEFAULT_LORA_FILENAME)
        # ``done`` (the step reached), not cfg.train_steps: a stop at 11/500 must not advertise 500.
        catalog_path = _publish_to_lora_catalog(lora_path, cfg, done)
        if ema is not None and ema.updates > 0:
            try:
                # Report the adapter FILE, like lora_path, so a caller can load it directly.
                ema_dir = save_ema_adapter(ema, transformer, save_adapter, str(out_dir))
                ema_path = str(Path(ema_dir) / DEFAULT_LORA_FILENAME)
            except Exception as exc:  # noqa: BLE001 -- the primary adapter is already saved
                _emit(on_event, "warning", message = f"EMA adapter save failed: {exc}")
        if not stopped:
            # A completed run must not leave its own checkpoint for a later resume to roll back to.
            try:
                retire_own_checkpoints(
                    out_dir,
                    preexisting_checkpoints,
                    resumed_here = resumed_here,
                    keep_completed = cfg.save_total_limit == 0,
                )
            except OSError as exc:
                # The adapter is already saved; a failed archive move must not fail the run.
                _emit(on_event, "warning", message = f"Could not archive checkpoints: {exc}")
        elif not resumed_here:
            # A partial save on a fresh retrain is a LOWER step than leftovers, which would outrank it.
            discard_preexisting_checkpoints(out_dir, preexisting_checkpoints)
    else:
        # Otherwise a discard leaves unresumable optimizer bundles with no delete path in the UI.
        clear_own_checkpoints(out_dir, preexisting_checkpoints)
        discard_samples(sample_owner)
        try:
            out_dir.rmdir()
        except OSError:
            # Not ours to remove if anything else is in it (a previous run's adapter).
            pass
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
        resumed_from_step = resumed or None,
        **({"mixed_precision": "fp16", "skipped_steps": skipped_steps} if fp16_amp else {}),
        **({"multi_gpu": ddp_report} if ddp_report is not None else {}),
        # Stop without saving discards the run, so its periodic checkpoints must not keep offering a resume.
        discarded = bool(stopped and not _save_on_stop()),
    )
    return str(out_dir)


def _plan_after_first_step(
    gc_budget,
    dequant_cache,
    fb_peak,
    alloc_before_step,
    max_canvas_area = None,
    on_cache_planned = None,
) -> None:
    """Kept activations save more per byte, so they plan first; the cache takes its share of the room left."""
    _plan_gc_budget(
        gc_budget,
        fb_peak,
        alloc_before_step,
        max_canvas_area,
        held_bytes = dequant_cache.budget
        if dequant_cache is not None and dequant_cache.pinned
        else 0,
    )
    if dequant_cache is None:
        return
    dequant_cache.reserve(gc_budget.kept_bytes if gc_budget.keep else 0, from_plan = True)
    if on_cache_planned is not None:
        on_cache_planned(dequant_cache.stats())


FP16_COMPILE_DECLINED = (
    "torch.compile is not used on this GPU's fp16 path (GPUs without bf16) for this model; "
    "compile_transformer='on' is ignored and this run trains eager."
)


def _fp16_load_fields(fp16_report) -> dict:
    """``model_load_completed`` fields of the fp16 path: islands, nf4 linears, scaled-GEMM layers installed."""
    if fp16_report is None:
        return {}
    return {
        "mixed_precision": "fp16",
        "fp16_islands": fp16_report["fp32_islands"],
        "fp16_linear4bit": fp16_report["linear4bit_fp16"],
        "fp16_scaled_mm": fp16_report.get("fp16_scaled_mm", 0),
    }


def _fp16_run_stats(fp16_report, calls_at_start: int) -> dict:
    """End-of-run fp16 stats: scaled-GEMM layers installed and the scaled-GEMM forwards this run actually took."""
    if fp16_report is None:
        return {}
    from core.training.diffusion_dit_fp16 import scaled_mm_stats

    return {
        "fp16_scaled_mm": fp16_report.get("fp16_scaled_mm", 0),
        "fp16_scaled_mm_calls": scaled_mm_stats()["calls"] - calls_at_start,
    }


def _warn_fp16_compile_declined(cfg, on_event) -> bool:
    """An explicit compile request on the fp16 path runs eager: say so (log + warning event), never raise."""
    if str(getattr(cfg, "compile_transformer", None) or "auto").strip().lower() != "on":
        return False
    import logging

    logging.getLogger(__name__).warning(FP16_COMPILE_DECLINED)
    _emit(on_event, "warning", message = FP16_COMPILE_DECLINED)
    return True


def _dequant_cache_wanted(
    base_is_bnb,
    device,
    fp16_amp,
    int8_base = False,
) -> bool:
    """nf4/int8 dequant cache: on for CUDA/ROCm, off on fp16 (it and the checkpoint budget OOMed a
    16 GB T4); int8 runs eager; the cache is its only relief from torchao's per-call cast."""
    from core.training.diffusion_gc_budget import rocm_windows_discrete
    from core.training.diffusion_lora_fast import dequant_cache_enabled, int8_dequant_cache_enabled

    # Off on a discrete Windows ROCm card until measured (rocm_windows_discrete); UNSLOTH_DIFFUSION_DEQUANT_CACHE=1 opts in.
    opted_in = os.environ.get("UNSLOTH_DIFFUSION_DEQUANT_CACHE", "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )
    return (
        (base_is_bnb or (int8_base and int8_dequant_cache_enabled()))
        and device == "cuda"
        and not fp16_amp
        and dequant_cache_enabled()
        and (opted_in or not rocm_windows_discrete(device))
    )


def _optimizer_update(optimizer, lr_sched, scaler, fp16_amp) -> bool:
    """One optimizer update; False when the fp16 GradScaler skipped it (the LR schedule then does not tick)."""
    if not fp16_amp:
        optimizer.step()
        lr_sched.step()
        return True
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < scale_before:
        return False
    lr_sched.step()
    return True


def _resume_progress(progress: dict, scaler, skipped_steps: int, fp16_amp: bool) -> dict:
    """fp16 adds loss-scaler state and skip count; bf16 unchanged."""
    if not fp16_amp:
        return progress
    return {**progress, "grad_scaler": scaler.state_dict(), "skipped_steps": int(skipped_steps)}


def _restore_scaler(progress: dict, scaler) -> int:
    """Restore the backed-off scale (2**16 would overflow again); returns the skipped-step count."""
    state = (progress or {}).get("grad_scaler")
    if isinstance(state, dict) and state:
        scaler.load_state_dict(state)
    try:
        return int((progress or {}).get("skipped_steps") or 0)
    except (TypeError, ValueError):
        return 0


def _fp16_overflow_message(spec, skips, step_loss) -> str:
    return (
        f"{spec.family} fp16 training skipped {skips} steps in a row on non-finite gradients (last loss "
        f"{step_loss!r}): loss scaling cannot fix an overflow in the forward itself. Train this family on a "
        "bf16-capable GPU."
    )


def _plan_gc_budget(
    gc_budget,
    fb_peak,
    alloc_before_step,
    max_canvas_area = None,
    held_bytes = 0,
) -> None:
    """After the first step: keep as many blocks' activations as free memory less ``held_bytes`` allows. Never raises."""
    plan_from_device(gc_budget, fb_peak, alloc_before_step, max_canvas_area, held_bytes)


def _make_optimizer(
    params,
    lr,
    resume_optimizer_class = None,
):
    return make_lora_optimizer(params, lr, resume_optimizer_class)


def _free_text_encoders(pipe) -> None:
    """Frees conditioning modules once embeddings are precomputed, so they do not sit in VRAM."""
    from core.training.diffusion_te_stream import release_text_encoders

    release_text_encoders(pipe)
    if getattr(pipe, "_unsloth_ltx25_encoder", None) is not None:
        from core.inference.video_ltx25 import close_encoder
        close_encoder(pipe)
        pipe._unsloth_ltx25_encoder = None
    # A modular facade (FLUX.3) keeps the encoder alive in its block graph's pipeline; drop it (rebuilds on use).
    if getattr(pipe, "_modular", None) is not None:
        pipe._modular = None
    for attr in (
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
        "tokenizer",
        "tokenizer_2",
        "tokenizer_3",
        "connectors",
        "audio_vae",
        "vocoder",
    ):
        if getattr(pipe, attr, None) is not None:
            try:
                setattr(pipe, attr, None)
            except Exception:  # noqa: BLE001
                pass
