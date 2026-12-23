# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import os
import time

import torch

__all__ = ["generate_with_decode_promote", "demote_for_training"]

# Set by an out-of-memory generate after a promotion: promotion stays off for the process.
_DISABLED = [False]
# Promoting costs about one token's reads of the moved layers: shorter generates keep them on disk.
_MIN_NEW_TOKENS = 4
# Working-set floor and the safety margin, applied to every estimate.
_FLOOR_BYTES = 5 << 28
_MARGIN = 1.10
# Samples are taken after each forward; the forward's own peak sits above them.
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
    swapper = getattr(model, "_unsloth_block_swap", None)
    if (
        swapper is None
        or getattr(swapper, "_disk_tier", None) is None
        or not hasattr(swapper, "demote_vram_promotions")
    ):
        return None
    # Keep the swap eligible while promoted layers can still be demoted.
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
    return 1 << max(0, int(n) - 1).bit_length()


def _config_attr(
    config,
    name,
    default = None,
):
    try:
        return getattr(config, name, default)
    except Exception:  # a per-layer attribute read from a heterogeneous config (Gemma 4 head_dim)
        return default


def _kv_bytes(model, rows, tokens):
    """KV bytes: every attention layer counts the full length, sliding ones too (the fast decode buffers keep it all)."""
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", None) or config
    if config is None:
        return 0
    layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    per_layer = _config_attr(config, "per_layer_config")

    def per_token(
        layer,
        kv_heads = None,
        head_dim = None,
    ):
        heads = int(
            kv_heads
            or _config_attr(layer, "num_key_value_heads")
            or _config_attr(layer, "num_attention_heads", 0)
            or 0
        )
        head_dim = head_dim or _config_attr(layer, "head_dim")
        if head_dim is None and heads:
            head_dim = int(_config_attr(layer, "hidden_size", 0) or 0) // max(
                1, int(_config_attr(layer, "num_attention_heads", heads) or heads)
            )
        return 2 * heads * int(head_dim or 0) * 2

    shared = full = None
    if per_layer is None:
        shared = per_token(config)
        # Gemma 4 before per_layer_config: full-attention layers keep their own head_dim / kv heads.
        full = per_token(
            config,
            _config_attr(config, "num_global_key_value_heads"),
            _config_attr(config, "global_head_dim"),
        )
    types = list(getattr(config, "layer_types", None) or ["full_attention"] * layers)
    total = 0
    for index, kind in enumerate(types[:layers] if layers else types):
        if "linear" in kind or "mamba" in kind:
            continue
        if shared is None:
            try:
                layer = per_layer[index]
            except Exception:
                layer = config
            total += per_token(layer) * tokens
        else:
            total += (full if kind == "full_attention" else shared) * tokens
    return total * rows


def _working_set(model, key):
    table = model.__dict__.get(_WS) or {}
    if key in table:
        # Measurements are floored too: forward-end samples miss peaks inside a forward.
        return max(_FLOOR_BYTES, table[key])
    if not table:
        return _FLOOR_BYTES
    rows, length = key
    near = min(table, key = lambda k: abs(k[0] * k[1] - rows * length))
    scaled = table[near] * (rows * length) / max(1, near[0] * near[1])
    return max(_FLOOR_BYTES, int(scaled))


def _usable_bytes(model, device):
    """What this process may still allocate on `device`, held under the load's max_memory and memory fraction."""
    from unsloth.models._utils import _offload_free_bytes
    return _offload_free_bytes(model, [device])[device]


def _promote(model, swapper, device, need):
    torch.cuda.empty_cache()
    free = _usable_bytes(model, device)
    if free < need and swapper.__dict__.get("_vram_demotable"):
        demote_for_training(model)
        torch.cuda.empty_cache()
        free = _usable_bytes(model, device)
    budget = free - need
    if budget <= 0:
        return 0, 0, 0.0
    start = time.perf_counter()
    moved, nbytes = swapper.promote_disk_to_vram({device: budget}, reversible = True)
    torch.cuda.synchronize(device)
    return moved, nbytes, time.perf_counter() - start


def demote_for_training(model):
    swapper = getattr(model, "_unsloth_block_swap", None)
    demote = getattr(swapper, "demote_vram_promotions", None)
    if demote is None or not swapper.__dict__.get("_vram_demotable"):
        return 0, 0
    model.__dict__.pop(_PROMOTED, None)
    return demote()


def _demote_on_train(model):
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
    """The training state a successful generate restores; a raising one skips that, so the retry restores this first."""
    mode = _checkpointing_mode()
    training = getattr(model, "training", False) is True
    checkpointing = mode(model)
    if training and not checkpointing:
        checkpointing = mode(model, refresh = True)
    if not training and not checkpointing:
        return None
    return checkpointing, None if training else [(m, m.training) for m in model.modules()]


def _runs_on_host(model):
    """Every weight is on the CPU and stays there: device_map = "cpu", or a load too large for the GPU.
    Offloaded layers and FSDP shards wait there too, but run on the GPU."""
    if getattr(model, "_unsloth_block_swap", None) is not None:
        return False
    param = None
    for param in model.parameters():
        if (
            param.device.type != "cpu"
            or hasattr(param, "to_local")
            or type(param).__name__ == "FlatParameter"
        ):
            return False
    return param is not None


def _generate_on_host(model, generate, args, kwargs):
    """The inputs follow the model (notebooks send them to "cuda"), and autocast is the CPU's: the GPU's
    casts nothing here, so 32-bit LoRA weights would meet 16-bit hidden states."""

    def move(value):
        if isinstance(value, torch.Tensor) or (hasattr(value, "items") and hasattr(value, "to")):
            return value.to("cpu")
        return value

    from unsloth_zoo.hf_utils import dtype_from_config
    from unsloth_zoo.utils import _get_dtype

    dtype = _get_dtype(dtype_from_config(model.config))
    with torch.autocast("cpu", dtype = dtype, enabled = dtype in (torch.float16, torch.bfloat16)):
        return generate(
            model, *[move(x) for x in args], **{key: move(x) for key, x in kwargs.items()}
        )


def generate_with_decode_promote(generate, for_training = None):
    """Wrap an Unsloth generate (keeps its name); `for_training` restores training state before an out-of-memory retry."""

    @functools.wraps(generate)
    def promoting(self, *args, **kwargs):
        swapper = _swapper(self) if torch.cuda.is_available() else None
        if swapper is None:
            if torch.cuda.is_available() and _runs_on_host(self):
                return _generate_on_host(self, generate, args, kwargs)
            return generate(self, *args, **kwargs)
        ids = _input_ids(args, kwargs) if _enabled() else None
        batch = prompt_len = new_tokens = None
        if ids is not None and _on_cuda(ids):
            batch, prompt_len = int(ids.shape[0]), int(ids.shape[-1])
            new_tokens = _max_new_tokens(self, kwargs, prompt_len)
        if new_tokens is None or new_tokens < _MIN_NEW_TOKENS:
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
        # The allocator's high-water mark counts for this call only if it set a new one.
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
            # Outside the handler: its traceback keeps the failed call's frames alive.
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
        high = torch.cuda.max_memory_allocated(device)
        if high > prior_peak:
            peak[0] = max(peak[0], high)
        table = self.__dict__.setdefault(_WS, {})
        table[key] = max(table.get(key, 0), int((peak[0] - base) * _STEP_PEAK) - kv, 0)
        return output

    return promoting
