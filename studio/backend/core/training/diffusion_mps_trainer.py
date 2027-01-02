# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import gc
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from core.training.diffusion_train_common import (
    DEFAULT_LORA_FILENAME,
    DiffusionLoraConfig,
    EventCb,
    StopCb,
    _emit,
    _plan_cache_variants,
    _publish_to_lora_catalog,
    discover_image_caption_pairs,
    plan_image_canvases,
    resolve_bucketing,
    restore_resume_state,
    training_fetch_repo,
    write_resume_checkpoint,
)

# Krea 2 needs ~26.3 GB bf16 resident (_SPECS["krea-2"].dense_bf16_gb) plus
# activations at 512px batch 1 with grad checkpointing + latent caching.
_MPS_RAM_FLOOR_BYTES = 30 * 1024**3
# The fp32 fallback doubles the resident base; only a 64 GB machine offers it.
_MPS_FP32_RAM_FLOOR_BYTES = 64 * 1024**3
# Watermark cap basis: base weights + headroom, so exhaustion raises instead of swapping.
_MPS_RECOMMENDED_BYTES = 30 * 1024**3
_QUANT_BASE_PRECISIONS = ("nf4", "int8", "fp8", "mxfp8")


def run_krea2_mps_lora_training(
    config: DiffusionLoraConfig,
    *,
    on_event: Optional[EventCb] = None,
    should_stop: Optional[StopCb] = None,
) -> str:
    cfg = resolve_bucketing(config.normalized())
    if str(getattr(cfg, "resolved_family", "") or "") != "krea-2":
        raise ValueError("The MPS trainer only supports the krea-2 family.")
    if str(cfg.mixed_precision or "").lower() == "fp16":
        raise ValueError(
            "Krea 2 LoRA training requires bf16: fp16 overflows its fp32 RoPE / "
            "embedder internals. Set mixed precision to bf16."
        )
    if not cfg.cache_latents:
        # The VAE is freed before training; on-the-fly encoding would need it resident.
        raise ValueError(
            "The MPS trainer requires cache_latents (the VAE is freed before training)."
        )
    base_precision = str(cfg.base_precision or "auto").strip().lower()
    if base_precision in _QUANT_BASE_PRECISIONS:
        raise ValueError(
            f"base_precision={base_precision!r} needs an NVIDIA/AMD/Intel GPU with "
            "bitsandbytes or torchao; Apple Silicon trains a dense bf16 (or fp32) base."
        )
    if int(getattr(cfg, "num_gpus", 1) or 1) > 1:
        _emit(
            on_event,
            "warning",
            message = "num_gpus is ignored on Apple Silicon: Krea 2 trains on one MPS device.",
        )

    import torch

    from core.training.training import is_apple_silicon_training_platform

    if not is_apple_silicon_training_platform() or not torch.backends.mps.is_available():
        raise ValueError("The MPS trainer needs an Apple Silicon Mac with a working MPS backend.")

    # The watermark env var is read when the MPS backend initialises, so cap it
    # before the bf16 probe runs its first kernel.
    from core.inference.diffusion_device import (
        MPS_HIGH_WATERMARK_ENV,
        _mps_supports_bfloat16,
        _total_ram_bytes,
        mps_high_watermark_ratio,
    )

    total_ram = _total_ram_bytes()
    ratio = mps_high_watermark_ratio(_MPS_RECOMMENDED_BYTES, total_ram)
    if ratio is not None:
        os.environ.setdefault(MPS_HIGH_WATERMARK_ENV, str(ratio))

    bf16_ok = _mps_supports_bfloat16(torch)
    weight_dtype = torch.bfloat16 if bf16_ok else torch.float32
    if not bf16_ok:
        if total_ram and total_ram < _MPS_FP32_RAM_FLOOR_BYTES:
            raise ValueError(
                "This Mac's MPS backend does not support bfloat16, and the fp32 fallback "
                f"needs {_MPS_FP32_RAM_FLOOR_BYTES // 2**30} GB of RAM "
                f"({total_ram // 2**30 if total_ram else '?'} GB detected)."
            )
        _emit(
            on_event,
            "warning",
            message = (
                "MPS bfloat16 probe failed; training in fp32 instead. Expect roughly "
                "double the memory use and slower steps."
            ),
        )
    elif total_ram and total_ram < _MPS_RAM_FLOOR_BYTES:
        raise ValueError(
            f"Krea 2 LoRA training needs about {_MPS_RAM_FLOOR_BYTES // 2**30} GB of RAM "
            f"(bf16 base weights plus activations); this Mac has "
            f"{total_ram // 2**30} GB."
        )

    device = "mps"
    torch.manual_seed(int(cfg.seed))
    # Explicit streams (the DiT trainer's "loop"/"variant" pair): the resume contract
    # requires them in every bundle, and restore_rng_state continues them on resume.
    loop_rng = random.Random(int(cfg.seed))
    variant_rng = random.Random(int(cfg.seed) + 1)
    rng_streams = {"loop": loop_rng, "variant": variant_rng}
    # The batch stream is a pure function of (seed, step) - _epoch_batches - so there
    # is no in-flight order to save; the checkpoint contract still wants a sampler.
    index_sampler = _DeterministicBatchStream()

    # Reused from the DiT trainer: small, device-agnostic Krea 2 helpers.
    from core.training.diffusion_dit_trainer import (
        _KREA2_TARGETS,
        _bell_loss_weights,
        _krea2_collate,
        _krea2_encode_latents,
        _krea2_encode_prompts,
        _krea2_forward,
        _krea2_load_conditioners,
        _save_transformer_lora,
        _select_lora_targets,
    )

    pairs = discover_image_caption_pairs(
        cfg.data_dir,
        instance_prompt = cfg.instance_prompt,
        caption_column = cfg.caption_column,
    )
    targets = _select_lora_targets(cfg.lora_target_modules, _KREA2_TARGETS)

    fetch_repo = training_fetch_repo(cfg) or cfg.base_model
    from core.training.diffusion_checkpoint import (
        clear_own_checkpoints,
        identity_for_config,
        preflight_resume,
        retire_own_checkpoints,
        resumed_into_this_dir,
        snapshot_checkpoints,
        with_cache_mode,
        with_resolved_base_precision,
        with_resolved_revision,
    )

    identity = identity_for_config(cfg, dataset_pairs = pairs, resolved_targets = targets)
    identity = with_resolved_revision(identity, fetch_repo)
    identity = with_cache_mode(identity, bool(cfg.cache_latents))
    identity = with_resolved_base_precision(identity, "bf16" if bf16_ok else "fp32")
    if cfg.resume_from_checkpoint:
        # Validate the resume bundle before the multi-GB load.
        preflight_resume(
            cfg.resume_from_checkpoint, identity = identity, target_steps = cfg.train_steps
        )

    _emit(
        on_event,
        "model_load_started",
        stage = "conditioning",
        num_images = len(pairs),
        fetch_repo = fetch_repo,
    )
    t_start = time.time()
    pipe, vae = _krea2_load_conditioners(replace(cfg, base_model = fetch_repo), device, weight_dtype)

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

    if _check_stop():
        out_dir = Path(cfg.output_dir).expanduser()
        _emit(
            on_event,
            "complete",
            output_dir = str(out_dir),
            lora_path = None,
            family = "krea-2",
            base_model = cfg.base_model,
            stopped = True,
            steps_run = 0,
            wall_seconds = round(time.time() - t_start, 1),
            # A stop without save is a discard, or the resume fallback would offer the source bundle.
            discarded = not save_on_stop,
        )
        return str(out_dir)

    # Text-encoder precompute: encode every caption once, then free the TE.
    captions = [cap for _, cap in pairs]
    unique = list(dict.fromkeys(captions))
    to_encode = unique + ([""] if float(cfg.cfg_dropout or 0.0) > 0 else [])
    _emit(on_event, "preparing", stage = "encode_prompts", done = 0, total = len(to_encode))
    encoded = _krea2_encode_prompts(pipe, to_encode, device)
    embed_by_caption = dict(zip(unique, encoded[: len(unique)]))
    empty_embeds = encoded[len(unique)] if len(encoded) > len(unique) else None
    _emit(on_event, "preparing", stage = "encode_prompts", done = len(to_encode), total = len(to_encode))
    # The TE is the second-largest resident; drop it before the transformer loads.
    pipe.text_encoder = None
    gc.collect()
    torch.mps.empty_cache()

    # Latent caching: VAE-encode the dataset once, then free the VAE.
    paths = [p for p, _ in pairs]
    canvases, room = plan_image_canvases(cfg, paths)
    variants_plan = _plan_cache_variants(
        len(paths),
        int(cfg.cache_variants or 1),
        bool(cfg.center_crop),
        bool(cfg.random_flip),
        int(cfg.seed),
        room,
    )
    latents_cache: Optional[list[list[Any]]] = None
    if cfg.cache_latents:
        _emit(on_event, "preparing", stage = "cache_latents", done = 0, total = len(paths))
        vae.to(device = device, dtype = torch.float32)
        latents_cache = []
        for i, path in enumerate(paths):
            row = []
            for u_left, u_top, flip in variants_plan[i]:
                px = _variant_pixels(
                    path, canvases[i] if canvases else None, cfg.resolution, u_left, u_top, flip
                )
                # Keep the full 5D (B, C, F, H, W) shape: _krea2_forward unpacks 5 dims
                # (the Qwen VAE is 3D/video). squeeze(0) would drop the frame axis -> 4D.
                row.append(_krea2_encode_latents(vae, px.to(device))[0].cpu())
            latents_cache.append(row)
            _emit(on_event, "preparing", stage = "cache_latents", done = i + 1, total = len(paths))
        vae.to("cpu")
        del vae
        gc.collect()
        torch.mps.empty_cache()

    # Transformer + LoRA.
    _emit(
        on_event,
        "model_load_started",
        stage = "transformer",
        num_images = len(paths),
        fetch_repo = fetch_repo,
    )
    from diffusers import Krea2Transformer2DModel

    transformer = Krea2Transformer2DModel.from_pretrained(
        fetch_repo,
        subfolder = "transformer",
        torch_dtype = weight_dtype,
        token = cfg.hf_token or None,
    )
    transformer.to(device = device)
    transformer.requires_grad_(False)
    if cfg.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    from peft import LoraConfig

    transformer.add_adapter(
        LoraConfig(
            r = int(cfg.lora_rank),
            lora_alpha = int(cfg.lora_alpha or cfg.lora_rank),
            lora_dropout = float(cfg.lora_dropout or 0.0),
            init_lora_weights = "gaussian",
            target_modules = list(targets),
        )
    )

    lora_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr = float(cfg.learning_rate))
    lr_scheduler = _build_lr_scheduler(optimizer, cfg)

    resumed = restore_resume_state(
        cfg,
        model = transformer,
        optimizer = optimizer,
        lr_scheduler = lr_scheduler,
        identity = identity,
        on_event = on_event,
        sampler = index_sampler,
        rng_streams = rng_streams,
    )
    done = int(resumed.step) if resumed is not None else 0
    # The complete event reports where the resume started, matching the DiT trainer.
    resumed_from = done if resumed is not None else None

    out_dir = Path(cfg.output_dir).expanduser()
    resumed_here = bool(resumed) and resumed_into_this_dir(cfg, out_dir)
    preexisting_checkpoints = snapshot_checkpoints(out_dir)

    # Training loop: flow-matching loss, batch 1..N per bucket.
    import copy as _copy

    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.training_utils import compute_density_for_timestep_sampling

    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        fetch_repo, subfolder = "scheduler"
    )
    sched_copy = _copy.deepcopy(noise_scheduler)
    sigma_table = sched_copy.sigmas.to(device)
    timestep_table = sched_copy.timesteps.to(device)
    num_train_timesteps = int(sched_copy.config.num_train_timesteps)
    weighting_scheme = str(cfg.weighting_scheme or "none").strip().lower()
    bell_weights = (
        _bell_loss_weights(num_train_timesteps).to(device) if weighting_scheme == "bell" else None
    )

    groups: dict[tuple[int, int], list[int]] = {}
    if canvases:
        for i, canvas in enumerate(canvases):
            groups.setdefault(canvas, []).append(i)
    else:
        groups[(cfg.resolution, cfg.resolution)] = list(range(len(paths)))

    def _epoch_batches(epoch: int) -> list[list[int]]:
        rng = random.Random(int(cfg.seed) + epoch)
        batches = []
        for indices in groups.values():
            order = list(indices)
            rng.shuffle(order)
            for i in range(0, len(order), int(cfg.train_batch_size)):
                batches.append(order[i : i + int(cfg.train_batch_size)])
        return batches

    # A resume fast-forwards the deterministic batch stream; cached latents make this cheap.
    cap = int(cfg.train_steps or 0)
    if cap <= 0:
        raise ValueError("train_steps must be a positive number on the MPS trainer.")
    accum = max(1, int(cfg.gradient_accumulation_steps))
    # The resume lands inside the epoch the run reached: whole epochs are replayed
    # from the deterministic stream, so only the remainder within that epoch is skipped.
    batches_per_epoch = max(1, len(_epoch_batches(0)))
    epoch = (done * accum) // batches_per_epoch
    micro_skipped = (done * accum) % batches_per_epoch
    running_loss = 0.0
    last_loss = 0.0
    step_loss = 0.0
    grad_norm: Optional[float] = None
    t_rate = time.time()
    ran_here = 0
    micro = 0
    stopped = False

    while done < cap and not stopped:
        batches = _epoch_batches(epoch)
        for batch in batches:
            if micro_skipped > 0:
                micro_skipped -= 1
                continue
            # The cap can land mid-epoch: never train past train_steps.
            if stopped or done >= cap:
                break
            embeds_entries = []
            latent_parts = []
            for i in batch:
                cap_text = pairs[i][1]
                if empty_embeds is not None and loop_rng.random() < float(cfg.cfg_dropout or 0.0):
                    embeds_entries.append(empty_embeds)
                else:
                    embeds_entries.append(embed_by_caption[cap_text])
                if latents_cache is not None:
                    row = latents_cache[i]
                    latent_parts.append(row[variant_rng.randrange(len(row))])
                else:
                    latent_parts.append(None)
            if any(p is None for p in latent_parts):
                # No latent cache: encode on the fly (VAE was freed only when caching).
                raise ValueError(
                    "cache_latents is required on MPS: the VAE is freed before training."
                )
            # Stack, don't concat: each row is already (C, F, H, W) without a batch dim.
            latents = torch.stack(latent_parts).to(device = device, dtype = weight_dtype)
            noise = torch.randn_like(latents)
            # Logit-normal draws (mean 0, std 1), matching the CUDA DiT trainer's krea-2
            # spec default; uniform draws over-focus on the sigma extremes.
            u = compute_density_for_timestep_sampling(
                weighting_scheme = "logit_normal",
                batch_size = latents.shape[0],
                logit_mean = 0.0,
                logit_std = 1.0,
                mode_scale = 1.29,
            )
            indices = (u * num_train_timesteps).long().clamp(max = num_train_timesteps - 1)
            timesteps = timestep_table[indices.to(device)]
            sigmas = sigma_table[
                [(timestep_table == t).nonzero()[0].item() for t in timesteps]
            ].flatten()
            while sigmas.ndim < latents.ndim:
                sigmas = sigmas.unsqueeze(-1)
            sigmas = sigmas.to(dtype = latents.dtype)
            noisy = (1.0 - sigmas) * latents + sigmas * noise
            embeds = _krea2_collate(embeds_entries, device, weight_dtype)
            pred = _krea2_forward(
                transformer, noisy, timesteps, sigmas, embeds, cfg, device, weight_dtype
            )
            target = noise - latents
            residual = (pred.float() - target.float()) ** 2
            if bell_weights is None:
                loss = residual.mean()
            else:
                # Bell weights are indexed by round(sigma * num_train_timesteps), like the DiT trainer.
                w_idx = sigmas.mean(dim = tuple(range(1, sigmas.ndim))) * num_train_timesteps
                w_idx = w_idx.round().long().clamp(0, num_train_timesteps - 1)
                w = bell_weights[w_idx].view(-1, *([1] * (residual.ndim - 1)))
                loss = (w * residual.reshape(residual.shape[0], -1)).mean()
            (loss / accum).backward()
            last_loss += loss.detach().item() / accum
            micro += 1
            if micro == accum:
                if cfg.max_grad_norm:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(lora_params, float(cfg.max_grad_norm))
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none = True)
                done += 1
                ran_here += 1
                step_loss = last_loss
                running_loss += last_loss
                last_loss = 0.0
                micro = 0
                if done % int(cfg.log_every or 1) == 0 or done == cap:
                    now = time.time()
                    sps = round(ran_here / max(now - t_rate, 1e-6), 3) if ran_here else None
                    t_rate = now
                    _emit(
                        on_event,
                        "progress",
                        step = done,
                        total_steps = cap,
                        loss = round(step_loss, 5),
                        avg_loss = round(running_loss / max(done, 1), 5),
                        learning_rate = lr_scheduler.get_last_lr()[0],
                        grad_norm = round(grad_norm, 5) if grad_norm is not None else None,
                        samples_per_second = sps,
                        peak_memory_gb = round(torch.mps.current_allocated_memory() / 2**30, 3)
                        or None,
                    )
                if int(cfg.save_steps or 0) and done % int(cfg.save_steps) == 0:
                    write_resume_checkpoint(
                        cfg,
                        step = done,
                        model = transformer,
                        optimizer = optimizer,
                        lr_scheduler = lr_scheduler,
                        identity = identity,
                        on_event = on_event,
                        sampler = index_sampler,
                        rng_streams = rng_streams,
                    )
                stopped = _check_stop()
        epoch += 1

    # Export.
    from peft import get_peft_model_state_dict

    discard = stopped and not save_on_stop
    lora_path: Optional[str] = None
    catalog_path: Optional[str] = None
    if not discard:
        out_dir.mkdir(parents = True, exist_ok = True)
        if stopped and done > 0:
            write_resume_checkpoint(
                cfg,
                step = done,
                model = transformer,
                optimizer = optimizer,
                lr_scheduler = lr_scheduler,
                identity = identity,
                on_event = on_event,
                sampler = index_sampler,
                rng_streams = rng_streams,
            )
        from diffusers import Krea2Pipeline

        layers = get_peft_model_state_dict(transformer)
        # Parity with the DiT trainer's export: the peft config rides along as safetensors
        # metadata, so loaders restore r/alpha/targets exactly (and without it the diffusers
        # loader would assume lora_alpha == rank).
        _save_transformer_lora(
            Krea2Pipeline.save_lora_weights,
            str(out_dir),
            layers,
            transformer.peft_config["default"].to_dict(),
        )
        lora_path = str(out_dir / DEFAULT_LORA_FILENAME)
        catalog_path = _publish_to_lora_catalog(lora_path, cfg, done)
        if not stopped:
            try:
                retire_own_checkpoints(
                    out_dir,
                    preexisting_checkpoints,
                    resumed_here = resumed_here,
                    keep_completed = int(cfg.save_total_limit or 0) == 0,
                )
            except OSError as exc:
                _emit(on_event, "warning", message = f"Could not archive checkpoints: {exc}")
    else:
        clear_own_checkpoints(out_dir, preexisting_checkpoints)

    _emit(
        on_event,
        "complete",
        output_dir = str(out_dir),
        lora_path = lora_path,
        catalog_path = catalog_path,
        family = "krea-2",
        base_model = cfg.base_model,
        stopped = stopped,
        steps_run = done,
        wall_seconds = round(time.time() - t_start, 1),
        resumed_from_step = resumed_from,
        discarded = discard,
    )
    return str(out_dir)


class _DeterministicBatchStream:
    """Stands in for the DiT trainer's sampler: the batch order is reproducible from (seed, step), so any readable state loads."""

    def state_dict(self) -> dict:
        # Non-empty: save_checkpoint drops an empty dict, and the resume contract
        # requires a recorded sampler position.
        return {"stream": "seed-and-step", "deterministic": True}

    def load_state_dict(self, state: Any) -> bool:
        # A different dataset never reaches here: the resume identity covers pairs.
        return True


def _variant_pixels(
    path: str,
    canvas: Optional[tuple[int, int]],
    resolution: int,
    u_left: float,
    u_top: float,
    flip: bool,
):
    """One frozen crop/flip variant as a (1, 3, H, W) tensor in [-1, 1]."""
    import torch
    from PIL import Image, ImageOps

    from core.training.diffusion_train_extras import cover_resize_dims

    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    bw, bh = canvas if canvas else (resolution, resolution)
    rw, rh = cover_resize_dims(img.width, img.height, bw, bh)
    img = img.resize((rw, rh), Image.LANCZOS)
    x0 = int(round(u_left * (rw - bw)))
    y0 = int(round(u_top * (rh - bh)))
    img = img.crop((x0, y0, x0 + bw, y0 + bh))
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    import numpy as np

    arr = np.asarray(img, dtype = np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _build_lr_scheduler(optimizer: Any, cfg: DiffusionLoraConfig):
    """LambdaLR only: write_resume_checkpoint's restore path re-applies LambdaLR schedules."""
    import torch

    name = str(cfg.lr_scheduler or "constant").strip().lower()
    total = max(1, int(cfg.train_steps))
    warm = max(0, int(cfg.lr_warmup_steps or 0))

    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    if name == "constant_with_warmup":

        def _warm(step: int) -> float:
            return (step + 1) / warm if warm and step < warm else 1.0

        return torch.optim.lr_scheduler.LambdaLR(optimizer, _warm)
    if name == "linear":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1.0 - s / total))
    if name == "cosine":
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: 0.5 * (1.0 + math.cos(math.pi * min(s, total) / total))
        )
    raise ValueError(
        f"lr_scheduler={cfg.lr_scheduler!r} is not supported on MPS; use constant, "
        "constant_with_warmup, linear or cosine."
    )
