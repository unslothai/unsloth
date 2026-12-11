# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""generate() on a model with offload_layers disk-tier layers: every decode token reads each of them from the drive.
Before a generate, as many as fit move into the card memory the generate does not need (sized from the KV cache of
the request and the working set measured on earlier generates of that shape); they go back to disk when training
resumes (for_training, or the trainer's model.train()). An out-of-memory error after a promotion puts them back and
retries the generate without it, once, then leaves promotion off. UNSLOTH_DECODE_PROMOTE = 0 turns it off."""

import functools
import os
import time

import torch

__all__ = ["generate_with_decode_promote", "demote_for_training"]

# A generate that cannot fit beside promoted layers turns promotion off for the rest of the process.
_DISABLED = [False]
# Promoting costs about one token's reads of the moved layers: shorter generates keep them on disk.
_MIN_NEW_TOKENS = 4
# Working set floor before a generate of this shape was measured, and the margin on top of every estimate.
_FLOOR_BYTES = 5 << 28
_MARGIN = 1.10
# Per decode step only the memory left after each forward is seen: the forward's own peak sits above it.
_STEP_PEAK = 1.25
_WS = "_unsloth_decode_working_set"
_PROMOTED = "_unsloth_decode_promoted"


def _enabled():
    return not _DISABLED[0] and os.environ.get(
        "UNSLOTH_DECODE_PROMOTE", "1"
    ).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _swapper(model):
    """The model's block swap when it can promote reversibly and has layers on disk, else None."""
    swapper = getattr(model, "_unsloth_block_swap", None)
    if (
        swapper is None
        or getattr(swapper, "_disk_tier", None) is None
        or not hasattr(swapper, "demote_vram_promotions")
    ):
        return None
    # Layers an earlier generate moved keep the swap eligible: a larger generate may need them back on disk.
    if not swapper.__dict__.get("_vram_demotable") and not any(
        getattr(b, "disk", None) is not None for b in getattr(swapper, "blocks", ())
    ):
        return None
    return swapper


def _input_ids(args, kwargs):
    for value in (args[0] if args else None, kwargs.get("input_ids"), kwargs.get("inputs")):
        if isinstance(value, torch.Tensor) and value.dim() >= 2:
            return value
    return None


def _on_cuda(tensor):
    return tensor.is_cuda


def _max_new_tokens(model, kwargs, prompt_len):
    config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    n = kwargs.get("max_new_tokens", getattr(config, "max_new_tokens", None))
    if n is None:
        total = kwargs.get("max_length", getattr(config, "max_length", None))
        n = None if total is None else total - prompt_len
    return None if n is None else int(n)


def _rows(model, kwargs, batch):
    config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    beams = kwargs.get("num_beams", getattr(config, "num_beams", 1)) or 1
    returns = kwargs.get("num_return_sequences", getattr(config, "num_return_sequences", 1)) or 1
    return batch * max(int(beams), int(returns))


def _bucket(n):
    """Prompt lengths in powers of two: shapes in one bucket share a measured working set."""
    return 1 << max(0, int(n) - 1).bit_length()


def _kv_bytes(model, rows, tokens):
    """KV cache bytes of a generate: full attention layers grow with every token, sliding ones up to their window,
    linear attention ones keep a fixed state (inside the measured working set)."""
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", None) or config
    if config is None:
        return 0
    layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    heads = int(
        getattr(config, "num_key_value_heads", None)
        or getattr(config, "num_attention_heads", 0)
        or 0
    )
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None and heads:
        head_dim = int(getattr(config, "hidden_size", 0) or 0) // max(
            1, int(getattr(config, "num_attention_heads", heads) or heads)
        )
    types = list(getattr(config, "layer_types", None) or ["full_attention"] * layers)
    window = int(getattr(config, "sliding_window", None) or tokens)
    per_token = 2 * heads * int(head_dim or 0) * 2
    total = 0
    for kind in types[:layers] if layers else types:
        if "linear" in kind or "mamba" in kind:
            continue
        total += per_token * (min(window, tokens) if "sliding" in kind else tokens)
    return total * rows


def _working_set(model, key):
    """Bytes a generate of this (rows, prompt bucket) shape needed on top of what it found allocated: measured, or
    scaled linearly in rows x length from the nearest shape measured, else the floor."""
    table = model.__dict__.get(_WS) or {}
    if key in table:
        # Never below the floor: forward-end samples miss peaks inside a forward (expert and staging temporaries).
        return max(_FLOOR_BYTES, table[key])
    if not table:
        return _FLOOR_BYTES
    rows, length = key
    near = min(table, key = lambda k: abs(k[0] * k[1] - rows * length))
    scaled = table[near] * (rows * length) / max(1, near[0] * near[1])
    return max(_FLOOR_BYTES, int(scaled))


def _promote(model, swapper, device, need):
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    if free < need and swapper.__dict__.get("_vram_demotable"):
        # An earlier generate's layers leave this one too little room: back to disk first.
        demote_for_training(model)
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
    budget = free - need
    if budget <= 0:
        return 0, 0, 0.0
    start = time.perf_counter()
    moved, nbytes = swapper.promote_disk_to_vram({device: budget}, reversible = True)
    torch.cuda.synchronize(device)
    return moved, nbytes, time.perf_counter() - start


def demote_for_training(model):
    """Put back on disk what a generate promoted (for_training, the trainer's model.train()). Cheap when nothing is."""
    swapper = getattr(model, "_unsloth_block_swap", None)
    demote = getattr(swapper, "demote_vram_promotions", None)
    if demote is None or not swapper.__dict__.get("_vram_demotable"):
        return 0, 0
    model.__dict__.pop(_PROMOTED, None)
    return demote()


def _demote_on_train(model):
    """The next model.train() (a trainer resuming) demotes: a flag on the model plus a check in its class's train()
    (installed once per class), so eval-mode train(False) calls and other models pass through."""
    cls = type(model)
    if not getattr(cls.train, "_unsloth_decode_demote", False):
        original = cls.train

        @functools.wraps(original)
        def train(self, mode = True):
            if mode and self.__dict__.pop(_PROMOTED, False):
                demote_for_training(self)
            return original(self, mode)

        train._unsloth_decode_demote = True
        cls.train = train
    model.__dict__[_PROMOTED] = True


def _checkpointing_mode():
    from ._utils import generation_checkpointing_mode
    return generation_checkpointing_mode


def _replayable(kwargs):
    from ._generic_decode_graphs import replayable
    return replayable(kwargs)


def _rng_state(device):
    """Host + card RNG, so a retry samples as the failed attempt started (as the decode graphs' eager redo does)."""
    try:
        cuda = torch.cuda.get_rng_state(device)
    except Exception:
        cuda = None
    return torch.get_rng_state(), cuda, device


def _set_rng_state(saved):
    host, cuda, device = saved
    torch.set_rng_state(host)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


def _training_state(model):
    """What a generate's own restore puts back on success (training mode, checkpointing, module modes): a generate
    that raises skips it, so the out-of-memory retry starts from it instead of the inference state left behind."""
    mode = _checkpointing_mode()
    training = getattr(model, "training", False) is True
    checkpointing = mode(model)
    if training and not checkpointing:
        checkpointing = mode(model, refresh = True)
    if not training and not checkpointing:
        return None
    return checkpointing, None if training else [(m, m.training) for m in model.modules()]


def generate_with_decode_promote(generate, for_training = None):
    """Wrap an Unsloth generate (keeps its name): no-op without disk-tier layers or with the kill switch.
    `for_training(model, use_gradient_checkpointing = ...)`: restores the training state before an out-of-memory
    retry, for a generate that does not restore it when it raises."""

    @functools.wraps(generate)
    def promoting(self, *args, **kwargs):
        swapper = _swapper(self) if torch.cuda.is_available() else None
        if swapper is None:
            return generate(self, *args, **kwargs)
        ids = _input_ids(args, kwargs) if _enabled() else None
        batch = prompt_len = new_tokens = None
        if ids is not None and _on_cuda(ids):
            batch, prompt_len = int(ids.shape[0]), int(ids.shape[-1])
            new_tokens = _max_new_tokens(self, kwargs, prompt_len)
        if new_tokens is None or new_tokens < _MIN_NEW_TOKENS:
            # Not sized or recovered here: layers an earlier generate kept go back to disk first.
            demote_for_training(self)
            return generate(self, *args, **kwargs)
        rows = _rows(self, kwargs, batch)
        key = (rows, _bucket(prompt_len))
        device = ids.device
        kv = _kv_bytes(self, rows, prompt_len + new_tokens)
        need = int((_working_set(self, key) + kv) * _MARGIN)
        moved, nbytes, seconds = _promote(self, swapper, device, need)
        if moved:
            _demote_on_train(self)
            still = sum(getattr(b, "disk", None) is not None for b in swapper.blocks)
            print(
                f"Unsloth: generate moved {moved} disk layers ({nbytes / 2**30:.2f} GiB, {seconds:.1f}s) into spare "
                f"GPU memory, keeping {need / 2**30:.2f} GiB free for the generate ({still} stay on disk); they go "
                "back to disk when training resumes. UNSLOTH_DECODE_PROMOTE = 0 turns this off."
            )
        base = torch.cuda.memory_allocated(device)
        peak = [base]
        # The allocator's high-water mark catches peaks inside a forward, but only when this call sets a new one.
        prior_peak = torch.cuda.max_memory_allocated(device)

        def record(module, inputs, output):
            peak[0] = max(peak[0], torch.cuda.memory_allocated(device))

        state = (
            _training_state(self)
            if for_training is not None and swapper.__dict__.get("_vram_demotable")
            else None
        )
        rng = _rng_state(device) if swapper.__dict__.get("_vram_demotable") else None
        hook = self.register_forward_hook(record)
        out_of_memory = False
        try:
            output = generate(self, *args, **kwargs)
        except torch.OutOfMemoryError:
            if not swapper.__dict__.get("_vram_demotable"):
                raise
            if not _replayable(kwargs):
                # A streamer, caller cache or stateful processor holds the failed attempt's tokens: no retry.
                demote_for_training(self)
                _DISABLED[0] = True
                raise
            out_of_memory = True
        finally:
            hook.remove()
        if out_of_memory:
            # Outside the handler: its traceback holds the failed call's frames (cache, activations).
            demote_for_training(self)
            torch.cuda.empty_cache()
            _DISABLED[0] = True
            if state is not None:
                checkpointing, modes = state
                for_training(self, use_gradient_checkpointing = checkpointing)
                for m, mode in modes or ():
                    m.training = mode
            print(
                "Unsloth: generate ran out of memory beside disk layers moved into GPU memory: they are back on disk "
                "and the generate runs again without them; generate leaves offload_layers disk layers on disk from "
                "here on."
            )
            if rng is not None:
                _set_rng_state(rng)
            return generate(self, *args, **kwargs)
        # The working set without the KV cache (estimated separately per request).
        high = torch.cuda.max_memory_allocated(device)
        if high > prior_peak:
            peak[0] = max(peak[0], high)
        table = self.__dict__.setdefault(_WS, {})
        table[key] = max(table.get(key, 0), int((peak[0] - base) * _STEP_PEAK) - kv, 0)
        return output

    return promoting
