# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Chooses padded or padding-free batches when padding_free is unset."""

import logging
import math
import os
import random
import sys

__all__ = [
    "padding_choice_mode",
    "estimate_microbatch_tokens",
    "choose_padding",
    "choose_padding_without_flash",
    "packed_blocks_repay_without_flash",
    "decide_auto_padding_free",
]

logger = logging.getLogger(__name__)

_EFFICIENCY = (
    0.5  # fraction of the datasheet peak a LoRA step reaches when GPU bound (A100 measured 0.5)
)
_MAX_PADDED_GPU_S = 0.10  # padded micro batch GPU estimate below which the host dominates
# Measured on torch 2.14.1; unlisted capabilities keep padding-free.
_MAX_PADDED_GPU_S_BY_CAPABILITY = {
    (7, 5): 0.10,
    (8, 0): 0.10,
    (8, 9): 0.10,
    (12, 0): 0.06,
}
_SAVED_S_PER_MICROBATCH = 0.04  # host time block compile saved per micro batch where it won
_EXTRA_COMPILE_S_16BIT = 25.0
_EXTRA_COMPILE_S_4BIT = 100.0
_REPAY_FACTOR = 2.0
# PyTorch for Windows has no flash attention, so padding-free rows run uncompiled blocks there. Micro batches from
# which padded rows end a run sooner, 1.5x the worst measured cell.
_NO_FLASH_MIN_MICROBATCHES = 500
_NO_FLASH_CAPABILITIES = ((8, 6), (8, 9), (12, 0))  # RTX 3060, 4060 Ti, 5090
_NO_FLASH_MAX_BATCH = 2
_NO_FLASH_MAX_PADDING = 1.5  # padded tokens per real token: at 1.76 an RTX 3060 already lost
_NO_FLASH_MAX_TOKENS = 512  # padded tokens per micro batch, the longest measured
# Compiled padding-free rows there: batches of 4 or more repaid the compile within 143 micro batches, smaller ones
# within 934. The longest row measured, a batch of 8, had about 2800 tokens.
_NO_FLASH_MIN_MICROBATCHES_PACKED = {1: 1400, 4: 400}  # from this batch size on
_NO_FLASH_MAX_PACKED_TOKENS = 3072
_SAMPLE_ROWS = 512
_SIM_BATCHES = 256


def padding_choice_mode():
    mode = os.environ.get("UNSLOTH_PADDING_CHOICE", "auto").strip().lower()
    if mode in ("padding_free", "padding-free", "packed", "0", "off", "false", "no"):
        return "padding_free"
    if mode in ("padded", "pad", "block_compile"):
        return "padded"
    return "auto"


def estimate_microbatch_tokens(
    lengths,
    batch_size,
    max_length = None,
    seed = 0,
):
    lengths = [int(x) for x in lengths if x is not None and int(x) > 0]
    if not lengths or batch_size < 1:
        return None
    if max_length:
        lengths = [min(x, int(max_length)) for x in lengths]
    rng = random.Random(seed)
    real = padded = pairs = 0
    for _ in range(_SIM_BATCHES):
        batch = [lengths[rng.randrange(len(lengths))] for _ in range(batch_size)]
        longest = max(batch)
        real += sum(batch)
        padded += batch_size * longest
        pairs += batch_size * longest * (longest + 1) / 2
    n = _SIM_BATCHES
    return real / n, padded / n, pairs / n


def choose_padding(
    linear_flops_per_token,
    attention_flops_per_pair,
    padded_tokens,
    padded_pairs,
    peak_tflops,
    total_microbatches = None,
    load_in_4bit = False,
    capability = None,
):
    """capability is the CUDA (major, minor); None applies the default threshold."""
    if not peak_tflops or peak_tflops <= 0 or not linear_flops_per_token or not padded_tokens:
        return True, "no estimate", None
    max_gpu_s = _MAX_PADDED_GPU_S
    if capability is not None:
        capability = tuple(int(x) for x in capability)
        max_gpu_s = _MAX_PADDED_GPU_S_BY_CAPABILITY.get(capability)
        if max_gpu_s is None:
            return True, f"sm{capability[0]}{capability[1]} not measured", None
    flops = linear_flops_per_token * padded_tokens + (attention_flops_per_pair or 0) * (
        padded_pairs or 0
    )
    gpu_s = flops / (peak_tflops * 1e12 * _EFFICIENCY)
    if gpu_s >= max_gpu_s:
        return True, f"GPU bound (padded micro batch ~{gpu_s * 1e3:.0f} ms of GPU work)", gpu_s
    extra = _EXTRA_COMPILE_S_4BIT if load_in_4bit else _EXTRA_COMPILE_S_16BIT
    needed = math.ceil(_REPAY_FACTOR * extra / _SAVED_S_PER_MICROBATCH)
    if total_microbatches is None or total_microbatches < needed:
        return (
            True,
            f"run too short to repay the block compile ({total_microbatches} < {needed} micro batches)",
            gpu_s,
        )
    return False, f"host bound (padded micro batch ~{gpu_s * 1e3:.0f} ms of GPU work)", gpu_s


def choose_padding_without_flash(
    batch_size,
    real_tokens,
    padded_tokens,
    total_microbatches = None,
    capability = None,
):
    """choose_padding for native Windows on NVIDIA."""
    if tuple(capability or ()) not in _NO_FLASH_CAPABILITIES:
        return True, "Windows: this GPU is not measured"
    if (
        batch_size > _NO_FLASH_MAX_BATCH
        or padded_tokens > _NO_FLASH_MAX_TOKENS
        or padded_tokens > _NO_FLASH_MAX_PADDING * real_tokens
    ):
        return (
            True,
            f"Windows: padding costs too much ({padded_tokens:.0f} for {real_tokens:.0f} tokens)",
        )
    if total_microbatches is None or total_microbatches < _NO_FLASH_MIN_MICROBATCHES:
        return True, f"Windows: run too short to repay the block compile ({total_microbatches})"
    return False, "no flash attention on Windows"


def _is_sft_trainer(trainer):
    """SFTTrainer as TRL or Unsloth names it, or a user's subclass. Not TRL's own trainers built on it (GKD, GOLD)."""
    for cls in type(trainer).__mro__:
        if cls.__module__.startswith(("trl.", "Unsloth")):
            return cls.__name__.lstrip("_").removeprefix("Unsloth") == "SFTTrainer"
    return False


def _on_several_cards(model):
    """Unsloth sets n_gpu to 1, so a model split by its device map shows only in its weights."""
    return len({p.device for p in model.parameters() if p.device.type == "cuda"}) > 1


def _room_for_padded_rows(model, device):
    """Padded rows take more memory, and a full card on Windows spills into slow shared memory instead of stopping."""
    import torch
    try:
        from ..models._block_compile import _AUTO_FREE_FRACTION, _AUTO_FREE_GB
        from ..models._utils import usable_cuda_bytes

        margin = max(
            _AUTO_FREE_GB * 2**30, _AUTO_FREE_FRACTION * torch.cuda.mem_get_info(device)[1]
        )
        # Gradients and two optimizer states come with the first step.
        trained = 3 * sum(
            p.numel() * p.element_size() for p in model.parameters() if p.requires_grad
        )
        return usable_cuda_bytes(device) >= torch.cuda.memory_allocated(device) + trained + margin
    except Exception:
        return False


def packed_blocks_repay_without_flash(trainer):
    """True: the steps left in this run repay compiling its padding-free rows on native Windows."""
    import torch

    if (
        sys.platform != "win32"
        or getattr(torch.version, "hip", None)
        or not torch.cuda.is_available()
        or torch.backends.cuda.is_flash_attention_available()
        or int(os.environ.get("WORLD_SIZE", "1") or 1) > 1
        or getattr(trainer.args, "n_gpu", 1) > 1
    ):
        return False
    args, state = trainer.args, trainer.state
    batch = args.per_device_train_batch_size
    needed = _NO_FLASH_MIN_MICROBATCHES_PACKED[4 if batch >= 4 else 1]
    left = (state.max_steps - state.global_step) * args.gradient_accumulation_steps
    config = getattr(trainer.model, "config", None)
    return (
        left >= needed
        and not getattr(args, "packing", False)  # not measured
        and _is_sft_trainer(trainer)  # the one measured
        and config is not None
        and not _is_moe(config)
        and not _on_several_cards(trainer.model)
        and torch.cuda.get_device_capability() in _NO_FLASH_CAPABILITIES
    )


def _sample_indices(
    n,
    k = _SAMPLE_ROWS,
    seed = 0,
):
    if n <= k:
        return list(range(n))
    return sorted(random.Random(seed).sample(range(n), k))


def _tokenizer_of(processing_class):
    tok = getattr(processing_class, "tokenizer", None) or processing_class
    return tok if callable(tok) else None


def _row_texts(rows, columns, config, formatting_func, tok):
    """One string per row as SFTTrainer would build it, or None when the format is not known."""
    if formatting_func is not None:
        out = []
        for row in rows:
            text = formatting_func(row)
            if isinstance(text, (list, tuple)):
                text = text[0] if text else ""
            if not isinstance(text, str):
                return None
            out.append(text)
        return out
    field = getattr(config, "dataset_text_field", None) or "text"
    if field in columns:
        texts = [row[field] for row in rows]
        return texts if all(isinstance(t, str) for t in texts) else None
    chat = getattr(tok, "apply_chat_template", None)
    if "messages" in columns or "conversations" in columns:
        key = "messages" if "messages" in columns else "conversations"
        if chat is None or getattr(tok, "chat_template", None) is None:
            return None
        return [chat(row[key], tokenize = False) for row in rows]
    if "prompt" in columns and "completion" in columns:
        out = []
        for row in rows:
            p, c = row["prompt"], row["completion"]
            if isinstance(p, str) and isinstance(c, str):
                out.append(p + c)
            elif isinstance(p, list) and isinstance(c, list) and chat is not None:
                out.append(chat(p + c, tokenize = False))
            else:
                return None
        return out
    return None


def _sample_lengths(dataset, config, processing_class, formatting_func):
    if dataset is None or isinstance(dataset, dict):
        return None
    try:
        n = len(dataset)
    except Exception:
        return None  # IterableDataset: no cheap sample
    if n == 0:
        return None
    columns = list(getattr(dataset, "column_names", None) or [])
    idx = _sample_indices(n)
    if "input_ids" in columns and formatting_func is None:
        return [len(x) for x in dataset.select(idx)["input_ids"]]
    tok = _tokenizer_of(processing_class)
    if tok is None:
        return None
    rows = dataset.select(idx)
    rows = [rows[i] for i in range(len(rows))]
    texts = _row_texts(rows, columns, config, formatting_func, tok)
    if not texts:
        return None
    return [len(x) for x in tok(texts, add_special_tokens = False)["input_ids"]]


def _block_compile_installed(model):
    try:
        from ..models._block_compile import _MARK, _OFF, _enabled
    except Exception:
        return False
    if not _enabled():
        return False
    for module in model.modules():
        if (
            getattr(type(module).forward, _MARK, False)
            and module.__dict__.get("_unsloth_block_mode", None) != _OFF
        ):
            return True
    return False


def _is_moe(config):
    config = getattr(config, "get_text_config", lambda: config)()
    for key in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        if (getattr(config, key, None) or 0) > 1:
            return True
    return False


def _is_4bit(model):
    if getattr(model, "is_loaded_in_4bit", False):
        return True
    return any(type(m).__name__ == "Linear4bit" for m in model.modules())


def _total_microbatches(config, n_rows):
    bs = int(getattr(config, "per_device_train_batch_size", 1) or 1)
    ga = int(getattr(config, "gradient_accumulation_steps", 1) or 1)
    max_steps = getattr(config, "max_steps", -1)
    if max_steps is not None and max_steps > 0:
        return int(max_steps) * ga
    epochs = float(getattr(config, "num_train_epochs", 1) or 1)
    if not n_rows:
        return None
    return int(epochs * math.ceil(n_rows / bs))


def _effective_max_length(model, config):
    """Mirrors the max_length precedence of the generated SFTTrainer init (unsloth/models/rl.py)."""
    given = getattr(config, "max_length", None)
    default = None
    try:
        import dataclasses
        for field in dataclasses.fields(type(config)):
            if field.name == "max_length":
                default = field.default
    except Exception:
        pass
    explicit = given if (given or 0) > 0 and given != default else None
    model_length = getattr(model, "max_seq_length", None)
    if model_length:
        return min(int(model_length), int(explicit)) if explicit else int(model_length)
    return given


def decide_auto_padding_free(
    model,
    config,
    train_dataset,
    processing_class,
    formatting_func = None,
):
    """True = padding-free (old default), False = padded batches. Never raises."""
    mode = padding_choice_mode()
    if mode == "padding_free":
        return True, "UNSLOTH_PADDING_CHOICE=padding_free"
    if mode == "padded":
        return False, "UNSLOTH_PADDING_CHOICE=padded"
    try:
        return _decide(model, config, train_dataset, processing_class, formatting_func)
    except Exception as exc:  # the old default on any surprise
        logger.info(f"Unsloth: padding choice skipped ({exc}).")
        return True, f"padding choice skipped ({type(exc).__name__})"


def _decide(model, config, train_dataset, processing_class, formatting_func):
    import torch

    if model is None or isinstance(model, str) or not hasattr(model, "modules"):
        return True, "model not loaded"
    # ROCm needs its own check: torch.cuda.is_available() is True there.
    if getattr(torch.version, "hip", None):
        return True, "ROCm / HIP device (not measured)"
    if not torch.cuda.is_available() or not getattr(torch.version, "cuda", None):
        return True, "not an NVIDIA CUDA device"
    windows = sys.platform == "win32"
    if windows and torch.backends.cuda.is_flash_attention_available():
        return True, "Windows (not measured)"
    if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
        return True, "distributed run"
    model_config = getattr(model, "config", None)
    if model_config is None or _is_moe(model_config):
        return True, "MoE or unknown config"
    if not _block_compile_installed(model):
        return True, "per-block compile not installed"
    bs = int(getattr(config, "per_device_train_batch_size", 1) or 1)
    lengths = _sample_lengths(train_dataset, config, processing_class, formatting_func)
    if not lengths:
        return True, "dataset lengths unknown"
    est = estimate_microbatch_tokens(lengths, bs, _effective_max_length(model, config))
    if est is None:
        return True, "dataset lengths unknown"
    real_tokens, padded_tokens, padded_pairs = est
    try:
        n_rows = len(train_dataset)
    except Exception:
        n_rows = None
    total_microbatches = _total_microbatches(config, n_rows)
    device = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
    capability = torch.cuda.get_device_capability(device)
    if windows:
        if _on_several_cards(model):
            return True, "Windows: model on several GPUs"
        use_pf, reason = choose_padding_without_flash(
            bs, real_tokens, padded_tokens, total_microbatches, capability
        )
        if not use_pf and not _room_for_padded_rows(model, device):
            return True, "Windows: little or unknown free GPU memory"
        return use_pf, reason
    from .mfu import count_attention_flops_per_pair, count_linear_flops_per_token, get_peak_tflops

    linear, _ = count_linear_flops_per_token(model, gradient_checkpointing = True)
    attention = count_attention_flops_per_pair(model_config, gradient_checkpointing = True)
    dtype = torch.bfloat16 if getattr(config, "bf16", False) else torch.float16
    peak = get_peak_tflops(device, dtype)
    use_pf, reason, _ = choose_padding(
        linear,
        attention,
        padded_tokens,
        padded_pairs,
        peak,
        total_microbatches = total_microbatches,
        load_in_4bit = _is_4bit(model),
        capability = capability,
    )
    return use_pf, reason
