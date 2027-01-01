# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""With layers in host RAM, a step's micro-batches run as one batch; rows, steps, logs and callbacks stay the same."""

import contextlib
import functools
import gc
import os
import statistics
import sys
import time
import traceback
from collections.abc import Mapping

import torch

__all__ = ["patch_merged_accumulation", "merge_micro_batches"]

_ENV = "UNSLOTH_OFFLOAD_MERGE_MICRO_BATCHES"
_STATE = "_unsloth_merged_accumulation"
_PROMOTION_KEEP = "_unsloth_host_promotion_keep"
_MEASURED_PLAN = "_unsloth_measured_promotion"
_MOVED = "_unsloth_moved_for_a_larger_batch"
_FIT_MARGIN = 1024**3
_FIT_MARGIN_SHARE = 16
_LEAST_ROOM = 640 * 1024**2
_LEAST_SPARE = 256 * 1024**2
_SAME_ROOM = 512 * 1024**2
# Each micro-batch a join saves is worth up to this many padding tokens: a round of copies costs more.
_PAD_TOKENS = 1024
_TIMED = 2
_FASTER = 0.98
# Going back compiles the model a second time (7 to 49 s in small models): too much for a run with fewer steps left.
_CONTROL_MIN_STEPS = 50
# Layer-major windows copy the layers once per step, but their kernels took a third longer than two joined batches' (NemoChonk,
# RTX 3090): they can only win where the link copies layers for at least this share of a step.
_WINDOW_LINK = 0.75
# Steps without a window before the joined batches come back: two of the windows' probe, one each to learn random draws and compile.
_WINDOW_STEPS = 4
# More layers go to RAM for a larger batch only if a step then copies at least this much less.
_FEWER_COPIES = 0.03
_MOVED_STEPS = 4
_OFF = ("0", "false", "no", "off")
_ROW_KEYS = {"input_ids": 0, "labels": -100, "attention_mask": 0, "token_type_ids": 0}
_ROUTER_LOSS = "load_balancing_loss_func"
_DOC_KEYS = ("packed_seq_lengths", "cu_seq_lens_q", "cu_seq_lens_k", "seq_idx")


class NotMergeable(ValueError):
    pass


def enabled():
    return os.environ.get(_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _document_lengths(sample):
    lengths = sample.get("packed_seq_lengths")
    if lengths is not None:
        host = getattr(lengths, "_unsloth_lengths_tuple", None)
        return [int(x) for x in (host if host is not None else lengths.reshape(-1).tolist())]
    bounds = sample["cu_seq_lens_q"].reshape(-1).tolist()
    return [b - a for a, b in zip(bounds, bounds[1:]) if b > a]


def _restarts(sample):
    """TRL 0.22 flattens rows beside an all-ones mask; flash attention finds their starts in position_ids, in one-row batches only."""
    if sample["input_ids"].shape[0] != 1:
        return False
    seen = sample["attention_mask"] != 0 if "attention_mask" in sample else None
    starts = sample["position_ids"][:, 1:] == 0
    return bool((starts if seen is None else starts & seen[:, 1:] & seen[:, :-1]).any())


def _check(samples):
    first = samples[0]
    keys = set(first) if isinstance(first, Mapping) else set()
    if not {"input_ids", "labels"} <= keys:
        raise NotMergeable("micro-batches without input_ids and labels")
    for sample in samples:
        if not isinstance(sample, Mapping) or set(sample) != keys:
            raise NotMergeable("micro-batches with different fields")
        ids = sample["input_ids"]
        if not isinstance(ids, torch.Tensor) or ids.dim() != 2:
            raise NotMergeable("input_ids that are not rows of tokens")
        for key, value in sample.items():
            if key in _ROW_KEYS or key == "position_ids" or key == "seq_idx":
                if not isinstance(value, torch.Tensor) or value.shape != ids.shape:
                    raise NotMergeable(f"{key} of another shape than input_ids")
            elif key in _DOC_KEYS:
                if not isinstance(value, torch.Tensor):
                    raise NotMergeable(f"an unknown {key}")
            elif key in ("max_length_q", "max_length_k"):
                pass
            elif isinstance(value, torch.Tensor) or value is not first[key] and value != first[key]:
                raise NotMergeable(f"the field {key}")
    flat = any(k in keys for k in _DOC_KEYS)
    if flat:
        if not ({"packed_seq_lengths", "cu_seq_lens_q"} & keys) or "position_ids" not in keys:
            raise NotMergeable("packed rows without document lengths")
        if any(s["input_ids"].shape[0] != 1 for s in samples):
            raise NotMergeable("packed batches of several rows")
    elif "attention_mask" not in keys and "position_ids" in keys:
        # Older TRL flattens rows this way: their lengths are only in position_ids.
        raise NotMergeable("packed rows without document lengths")
    elif "attention_mask" not in keys and len({s["input_ids"].shape[1] for s in samples}) > 1:
        raise NotMergeable("rows of different lengths without an attention_mask")
    elif "position_ids" in keys and any(_restarts(s) for s in samples):
        raise NotMergeable("packed rows without document lengths")
    return flat


def merge_micro_batches(samples, pad_token_id = 0):
    flat = _check(samples)
    first = samples[0]
    if len(samples) == 1:
        return first
    out = dict(first) if type(first) is dict else type(first)(dict(first))
    if not flat:
        longest = max(s["input_ids"].shape[1] for s in samples)
        pads = {**_ROW_KEYS, "position_ids": 0, "input_ids": pad_token_id}
        for key, pad in pads.items():
            if key in first:
                out[key] = torch.cat(
                    [
                        torch.nn.functional.pad(s[key], (0, longest - s[key].shape[1]), value = pad)
                        for s in samples
                    ]
                )
        return out
    lengths = [_document_lengths(s) for s in samples]
    for sample, own in zip(samples, lengths):
        if sum(own) != sample["input_ids"].shape[1]:
            raise NotMergeable("packed rows whose document lengths do not cover the row")
    for key in ("input_ids", "labels", "attention_mask", "token_type_ids", "position_ids"):
        if key in first:
            out[key] = torch.cat([s[key] for s in samples], dim = 1)
    starts, at = [], 0
    for s in samples:
        starts.append(at)
        at += s["input_ids"].shape[1]
    out["labels"][:, starts] = -100
    every = [n for own in lengths for n in own]
    if "packed_seq_lengths" in first:
        like = first["packed_seq_lengths"]
        joined = torch.cat([s["packed_seq_lengths"].reshape(-1) for s in samples])
        if like.device.type != "cpu":
            joined._unsloth_lengths_tuple = tuple(every)
        out["packed_seq_lengths"] = joined
    if "cu_seq_lens_q" in first:
        like = first["cu_seq_lens_q"]
        bounds = [0]
        for n in every:
            bounds.append(bounds[-1] + n)
        # Padded to a multiple of 16 with empty documents when TRL's list was: a compiled model sees few shapes.
        bounds += bounds[-1:] * (-len(bounds) % 16 if like.numel() % 16 == 0 else 0)
        both = torch.tensor(bounds, dtype = like.dtype).to(like.device, non_blocking = True)
        for key in ("cu_seq_lens_q", "cu_seq_lens_k"):
            if key in first:
                out[key] = both
    for key in ("max_length_q", "max_length_k"):
        if key in first:
            most = max(every)
            like = first[key]
            out[key] = like.new_full(like.shape, most) if isinstance(like, torch.Tensor) else most
    if "seq_idx" in first:
        parts, before = [], 0
        for s, own in zip(samples, lengths):
            parts.append(s["seq_idx"] + before)
            before += len(own)
        out["seq_idx"] = torch.cat(parts, dim = 1)
    return out


def _tokens(sample):
    return int(sample["input_ids"].numel())


def _padding(samples):
    if any(k in samples[0] for k in _DOC_KEYS):
        return 0
    rows = sum(s["input_ids"].shape[0] for s in samples)
    return rows * max(s["input_ids"].shape[1] for s in samples) - sum(_tokens(s) for s in samples)


def _sizes(n):
    return sorted({-(-n // parts) for parts in range(1, n)} - {1}, reverse = True)


def _groups(samples, size):
    out, i = [], 0
    while i < len(samples):
        n = max(1, min(size, len(samples) - i))
        while n > 1 and _padding(samples[i : i + n]) > _PAD_TOKENS * (n - 1):
            n -= 1
        out.append(samples[i : i + n])
        i += n
    return out


def _router_loss_on(trainer, model, samples):
    from . import _layer_major_ga as ga
    return bool(
        ga._requests_router_logits(trainer, samples)
        or getattr(ga._text_config(model), "output_router_logits", False)
    )


def _router_loss_scope(model):
    try:
        from ..context_parallel import _forward_functions, _forward_globals
        from .moe_router_aux import _router_loss_owner, _takes_standard_arguments
        from .pp_native import _forward_aux_scaler

        owner = _router_loss_owner(model)
        scope = _forward_globals(owner) if owner is not None else None
        if scope is None or not _takes_standard_arguments(scope[_ROUTER_LOSS]):
            return None
        scaler = _forward_aux_scaler(owner)
        if scaler is not None:
            return (scope, scaler.__globals__) if _weighs_by_tokens(scaler) else None
        # A weight this module cannot read (another Zoo) must not meet a sum it does not expect.
        for fn in _forward_functions(owner):
            for name in fn.__code__.co_names + fn.__code__.co_freevars:
                if "aux" in name and callable(fn.__globals__.get(name)):
                    return None
            if any("aux" in name for name in fn.__code__.co_freevars):
                return None
        return scope, None
    except Exception:
        return None


def _weighs_by_tokens(scaler):
    scope = getattr(scaler, "__globals__", None) or {}
    count = scope.get("_local_count")
    if not callable(count):
        return False
    scope["_local_count"] = lambda *args, **kwargs: torch.tensor(3.0)
    try:
        got = scaler(torch.tensor(2.0), torch.ones(1, 4, dtype = torch.long), None, {}, 8)
        return isinstance(got, torch.Tensor) and float(got) == 0.75
    except Exception:
        return False
    finally:
        scope["_local_count"] = count


def _tokens_per_micro_batch(count, group, parts, calls):
    """The scaler multiplies the summed router loss by one token count: the one that weighs every part by its own."""

    def _local_count(labels, attention_mask, loss_kwargs, model):
        if not parts or calls:
            raise NotMergeable("a second loss term weighed by tokens")
        calls.append(1)
        total = sum(parts[0])
        dtype = torch.promote_types(total.dtype, torch.float32)
        own = [
            count(s["labels"], s.get("attention_mask"), dict(s), model).to(
                device = total.device, dtype = dtype
            )
            for s in group
        ]
        weighed = sum(part.to(dtype) * n for part, n in zip(parts[0], own))
        return torch.where(total == 0, sum(own), weighed / total.to(dtype))

    return _local_count


@contextlib.contextmanager
def _joined_router_loss(found, group):
    scope, weights = found
    parts, weighed = [], []
    original = scope[_ROUTER_LOSS]
    scope[_ROUTER_LOSS] = _router_loss_per_micro_batch(original, group, parts)
    if weights is not None:
        count = weights["_local_count"]
        weights["_local_count"] = _tokens_per_micro_batch(count, group, parts, weighed)
    try:
        yield
    finally:
        scope[_ROUTER_LOSS] = original
        if weights is not None:
            weights["_local_count"] = count
    if len(parts) != 1 or len(weighed) != (weights is not None):
        raise NotMergeable("a router loss this model computes elsewhere")


def _router_loss_per_micro_batch(original, group, parts_out):
    """The router loss multiplies two means over the batch: only the sum over the micro-batches is the same loss."""
    from .moe_router_aux import packed_real_prefix

    rows = [s["input_ids"].shape[0] for s in group]
    tokens = [_tokens(s) for s in group]

    @functools.wraps(original)
    def load_balancing_loss_func(
        gate_logits,
        num_experts = None,
        top_k = 2,
        attention_mask = None,
    ):
        if not isinstance(gate_logits, tuple) or not gate_logits:
            raise NotMergeable("router logits in an unknown form")
        gates = tuple(g.reshape(-1, g.shape[-1]) for g in gate_logits)
        if attention_mask is None:
            gates, parts = (
                packed_real_prefix(gate_logits if gate_logits[0].dim() == 2 else gates),
                tokens,
            )
        elif (
            isinstance(attention_mask, torch.Tensor)
            and attention_mask.dim() == 2
            and attention_mask.shape[0] == sum(rows)
        ):
            parts = [n * attention_mask.shape[1] for n in rows]
            attention_mask = attention_mask.reshape(-1)
        else:
            raise NotMergeable("a router loss with an unknown attention mask")
        if any(g.shape[0] != sum(parts) for g in gates):
            raise NotMergeable("router logits that do not match the micro-batches")
        losses, at = [], 0
        for n, own in zip(parts, rows):
            mask = None if attention_mask is None else attention_mask[at : at + n].view(own, -1)
            losses.append(original(tuple(g[at : at + n] for g in gates), num_experts, top_k, mask))
            at += n
        parts_out.append(losses)
        return sum(losses)

    return load_balancing_loss_func


def _blocker(trainer, model, samples, items):
    from . import _layer_major_ga as ga

    args = trainer.args
    if ga._world_size() > 1 or getattr(args, "n_gpu", 1) > 1:
        return "training on several GPUs"
    kind = str(getattr(getattr(trainer, "accelerator", None), "distributed_type", "NO"))
    if not kind.endswith("NO"):
        return f"accelerate distributed type {kind}"
    if not ga._trainer_ok(trainer):
        return f"{type(trainer).__name__} overrides training_step or compute_loss"
    name = ga._instance_overrides(trainer)
    if name is not None:
        return f"an instance-level {name} wrapper"
    if getattr(trainer, "compute_loss_func", None) is not None:
        return "a custom compute_loss_func"
    if getattr(trainer, "label_smoother", None) is not None:
        return "label smoothing"
    if getattr(args, "loss_type", None) not in (None, "nll"):
        return f"loss_type = {args.loss_type}"
    if items is None or not getattr(trainer, "model_accepts_loss_kwargs", False):
        return "a loss that is not summed over the step's tokens"
    if "_unsloth_token_budget_splits" in trainer.__dict__:
        return "UNSLOTH_TOKEN_BUDGET"
    if getattr(args, "torch_compile", False):
        return "torch_compile over the whole model"
    optim = str(getattr(args, "optim", "")).lower()
    if (
        "lomo" in optim
        or "layerwise" in optim
        or getattr(trainer, "_unsloth_updates_in_backward", False)
        or ga._optimizer_train_hook(trainer)
    ):
        return "this optimizer acts on every micro-batch"
    if ga._random_draws_expected(trainer, model) is not None:
        return ga._random_draws_expected(trainer, model)
    config = ga._text_config(model)
    if _router_loss_on(trainer, model, samples) and _router_loss_scope(model) is None:
        return "a router loss"
    # The z-loss is a mean over the batch, not a sum over its tokens.
    for key in ("router_jitter_noise", "jitter_noise", "z_loss_coefficient", "z_loss_coef"):
        if getattr(config, key, 0):
            return f"{key} = {getattr(config, key)}"
    if any(ga._has_visual_inputs(s) for s in samples):
        return "images or video"
    found = ga._untrusted_forward_hooks(model) or _backward_hooks(model)
    if found is not None:
        return found
    return _substep_callback(trainer)


def _backward_hooks(model):
    from torch.nn.modules import module as nn_module

    if nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks:
        return "global module backward hooks"
    for name, module in model.named_modules():
        if module._backward_hooks or module._backward_pre_hooks:
            return f"a backward hook on {name or 'the model'}"
    for name, p in model.named_parameters():
        if p.requires_grad and (
            getattr(p, "_backward_hooks", None) or getattr(p, "_post_accumulate_grad_hooks", None)
        ):
            return f"a gradient hook on {name}"
    return None


def _substep_callback(trainer):
    from transformers import TrainerCallback

    base = TrainerCallback.on_substep_end
    for callback in getattr(getattr(trainer, "callback_handler", None), "callbacks", ()):
        fn = getattr(callback, "on_substep_end", base)
        if getattr(fn, "__func__", fn) is not base:
            return f"{type(callback).__name__}.on_substep_end"
    return None


def _usable(model, layers):
    from ._utils import _layer_devices, _offload_free_bytes
    return _offload_free_bytes(model, _layer_devices(layers))


def _step_bytes(trainer, model, count):
    from . import _utils as u

    _, rows, seq_len, optim = u._trainer_batch(trainer)
    seq_len = seq_len or getattr(model, "max_seq_length", None) or 2048
    known = u._known_row_tokens(trainer, rows, seq_len)
    return u._training_reserve_bytes(
        model,
        seq_len if known is None else known[0],
        batch_size = rows * count,
        optim = optim,
        args = trainer.args,
        options = u._trainer_optim_options(trainer),
        step_only = True,
    )[0]


def _fitting_size(trainer, model, layers, n):
    free = _usable(model, layers)
    if not free:
        return max(_sizes(n), default = 0), 0
    short = 0
    for size in _sizes(n):
        short = _short(free, _step_bytes(trainer, model, size))
        if short <= 0:
            return size, 0
    return 0, short


def _short(free, need):
    return max(
        need + max(_FIT_MARGIN, (left + _held(device)) // _FIT_MARGIN_SHARE) - left
        for device, left in free.items()
    )


def _move_layers_for_a_larger_batch(state, trainer, model, layers, swapper, n, size):
    from . import _utils as u
    from ._int8_lora_offload import (
        LayersLeftInRam,
        codes_in,
        grow_swap,
        more_layers,
        without_codes,
    )

    if (
        getattr(model, "_unsloth_offload_layers_auto", None) is None
        and getattr(model, "_unsloth_offload_layers_optim", None) is None
    ) or not hasattr(swapper, "more_layers"):
        return False
    if os.environ.get("UNSLOTH_OFFLOAD_HOST_TO_VRAM", "1").strip().lower() in _OFF:
        return False
    free, held = _usable(model, layers), swapper.host_bytes()
    least, best = held * (-(-n // size) if size else n) * (1 - _FEWER_COPIES), None
    budget = u.host_offload_budget_bytes() if u.host_offload_budget_bytes is not None else None
    with u._gguf_planner_view(model):
        for larger in _sizes(n):
            if larger <= size or not free:
                break
            short = _short(free, _step_bytes(trainer, model, larger))
            target = min(free.values()) + short + _LEAST_ROOM
            picks, room = more_layers(swapper, layers, target, free)
            if not picks or min(room.values()) < target:
                continue
            more = u._auto_offload_host_bytes(layers, picks)
            copied = (held + more) * -(-n // larger)
            if copied < least and (budget is None or more <= budget):
                gained = sum(room[device] - left for device, left in free.items())
                least, best = copied, (larger, picks, more, max(0, more - gained))
    if best is None:
        return False
    larger, picks, more, pool = best
    int8, codes = _int8_bases(layers, picks), codes_in(layers, picks)
    try:
        if hasattr(swapper, "unlift"):
            swapper.unlift()
        u._drop_layer_int8(layers, picks)
        with without_codes(model, layers, picks, getattr(swapper, "device", None)):
            moved = grow_swap(swapper, layers, picks)
    except LayersLeftInRam:
        raise  # the next forward would stop with a mix of devices
    except Exception as error:
        _say(
            f"offload_layers = 'auto' kept its layers on the GPU ({type(error).__name__}: {error})."
        )
        moved = []
    if not moved:
        _int8_again(model, int8)
        return False
    state["moved"] = True
    swapper.__dict__[_MOVED] = dict(
        layers = list(moved),
        free = min(free.values()) + _optimizer_bytes(trainer),
        kept = [i for i in moved if layers[i].__dict__.get("_unsloth_skip_checkpoint")],
        int8 = int8,
        codes = codes,
        held = held,
        more = more,
        pool = pool,
        size = size,
        steps = 0,
        now = 0,
        before = 0,
    )
    for i in moved:
        # A swapped layer must recompute in backward, else its weights stay on the card.
        layers[i].__dict__.pop("_unsloth_skip_checkpoint", None)
    from ._qat_lora_merged_experts import place_masters_for_offload

    place_masters_for_offload(model)
    _say(
        f"offload_layers = 'auto' moved {len(moved)} more layers ({more / 2**30:.2f} GiB) to RAM, which makes room for "
        f"{larger} micro-batches as one batch: {len(swapper.indices)} of {len(layers)} layers are there now."
    )
    return True


def _int8_bases(layers, picks):
    try:
        from .gguf_packed import _modules_and_shards
    except ImportError:
        return []
    return [
        m
        for i in picks
        for m in _modules_and_shards(layers[i])
        if m.__dict__.get("_unsloth_gguf_int8_ok") is True
    ]


def _int8_again(model, bases):
    if not bases:
        return
    try:
        from .gguf_packed import prepare_gguf_int8
        for base in bases:
            # Blocks still in RAM: False makes prepare_gguf_int8 bring them back.
            if "_unsloth_gguf_packed_home" not in base.__dict__:
                base.__dict__.pop("_unsloth_gguf_int8_ok", None)
        prepare_gguf_int8(model)
    except Exception as error:
        _say(f"offload_layers left {len(bases)} weights without their int8 form ({error}).")


def _optimizer_bytes(trainer):
    states = getattr(getattr(trainer, "optimizer", None), "state", None) or {}
    return sum(
        t.nbytes
        for values in states.values()
        if isinstance(values, dict)
        for t in values.values()
        if torch.is_tensor(t) and t.is_cuda
    )


def _as_free_as_before(trainer, state, moved):
    """With the moved layers on the GPU, is as much memory free as before the move, apart from the optimizer's state?"""
    free = min(_usable(trainer.model, state["layers"]).values()) + _optimizer_bytes(trainer)
    return free - (moved["more"] - moved["pool"]) >= moved["free"] - _SAME_ROOM


def _skip_checkpoint_again(model, layers, moved, back):
    planner = getattr(model, "_unsloth_auto_skip", None)
    for i in set(moved.get("kept", ())).intersection(back):
        # A planner that chose again since the move would never take back a mark it does not know.
        if planner is None or i in (planner.kept or ()):
            layers[i].__dict__["_unsloth_skip_checkpoint"] = True


def _shrink(model, swapper, layers, moved):
    codes = moved.get("codes")
    if not codes:
        back = swapper.shrink(layers, moved["layers"])
        _skip_checkpoint_again(model, layers, moved, back)
        return back
    from ._int8_lora_offload import codes_again

    # One by one: the GPU has no room for all of their 16-bit weights at once.
    back = []
    for i in list(moved["layers"]):
        if not swapper.shrink(layers, [i]):
            break
        codes_again(model, [c for c in codes if c[0] == i])
        _skip_checkpoint_again(model, layers, moved, [i])
        moved["layers"].remove(i)
        back.append(i)
    if moved["layers"]:
        return False
    moved["layers"] = back
    return back


def _out_of_the_swap_again(trainer, state, moved):
    """The run goes on as if no layer had moved, if the memory that was free before the move is free again."""
    swapper, layers = state["swapper"], state["layers"]
    # A second run: its plan already counted on the room they left.
    if "moved" not in state or not hasattr(swapper, "shrink"):
        return False
    try:
        # An evaluation that generates may have left the layers, or a cache of their experts, on the GPU.
        swapper.unlift()
        if swapper.__dict__.get("_host_promoted"):
            swapper.demote_host_promotions()
            swapper.__dict__.pop("_unsloth_host_promoted_now", None)
        _empty_cache()
        if not _as_free_as_before(trainer, state, moved):
            return False
        if not _shrink(trainer.model, swapper, layers, moved):
            return False
    except Exception as error:
        _say(f"offload_layers keeps {len(moved['layers'])} more layers in its swap ({error}).")
        return False
    _int8_again(trainer.model, moved["int8"])
    plan = swapper.__dict__.get(_MEASURED_PLAN)
    if plan is None:
        # Nothing measures later: the next step estimates again how many layers the memory still holds.
        swapper.__dict__.pop("_unsloth_host_promotion_run", None)
    else:
        # The next two steps show how many layers the memory still holds, as they do in a run that never moved any.
        plan.update(done = False, after = None, seen = 0)
        for device in _cards(state):
            torch.cuda.reset_peak_memory_stats(device)
    _say(
        f"offload_layers = 'auto' moved {len(moved['layers'])} layers back to the GPU: it no longer runs the larger batch. "
        f"{len(swapper.indices)} of {len(layers)} layers stay in RAM."
    )
    return True


def _moved_layers_back(trainer, state):
    swapper = state.get("swapper")
    moved = None if swapper is None else swapper.__dict__.pop(_MOVED, None)
    if moved is None:
        return
    if _out_of_the_swap_again(trainer, state, moved):
        return
    _empty_cache()
    try:
        # As many as the memory free now holds beside a step, whose optimizer state may be there already.
        usable = _usable(trainer.model, state["layers"])
        spare = min(usable.values()) - _step_bytes(trainer, trainer.model, max(1, state["size"]))
        spare += _optimizer_bytes(trainer)
        if "moved" not in state:
            # The plan of a second run already counted on the room they left.
            spare -= _FIT_MARGIN
        blocks, room = dict(zip(swapper.indices, swapper.blocks)), {}
        for i in moved["layers"]:
            for device, nbytes in blocks[i].sizes.items():
                room[device] = room.get(device, 0) + nbytes
        back = getattr(swapper, "_host_vram_promoted_bytes", 0) + moved["pool"]
        kept = list(swapper.__dict__.get("_host_promoted") or ())
        room = {device: int(min(n - back, spare)) for device, n in room.items()}
        swapper.promote_host_to_vram({device: n for device, n in room.items() if n > 0})
        # An evaluation sends promoted layers to RAM for its own room. The plan counted these on the GPU then too.
        swapper.__dict__["_host_promoted"] = kept
    except Exception as error:
        _say(f"offload_layers kept its host RAM layers in host RAM ({error}).")


def _moved_for_nothing(state):
    moved = state["swapper"].__dict__.get(_MOVED)
    return moved is not None and (
        state["size"] <= moved["size"]
        or (moved["steps"] >= _MOVED_STEPS and moved["now"] >= moved["before"])
    )


def _size_before_the_move(state, failed):
    moved = state["swapper"].__dict__.get(_MOVED)
    if moved is None or "moved" not in state or not 0 < moved["size"] < failed:
        return 0
    state["size"] = moved["size"]
    state["timing"].update(on = True, merged = [], apart = [], controls = 0)
    return state["size"]


def _room_for_the_smaller_batch(trainer, state):
    plan, joined = state.get("planned", (None, 1))
    if plan is not None:
        plan["tokens"] = plan["tokens"] // joined * state["size"]
        plan.update(done = False, after = None, seen = 0)
        state["planned"] = (plan, state["size"])
        for device in _cards(state):
            torch.cuda.reset_peak_memory_stats(device)
    _own_room_again(state)
    _keep_room_at_first_step(trainer, state)


def _packed(model, layers):
    """Only packed weights gain from joining: for 16-bit ones the layer-major windows save the same copies bit for bit, with less memory."""
    if getattr(model, "_unsloth_gguf_packed", False):
        return True
    return any(
        t.dtype in (torch.uint8, torch.int8) for t in (*layers.parameters(), *layers.buffers())
    )


def _held(device):
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else 0


def _say(message):
    try:
        print(f"Unsloth: {message}")
    except Exception:
        pass


def _start(trainer, samples, items):
    from . import _layer_major_ga as ga

    state = {"size": 0, "said": False, "step": None, "peak": 0, "timing": None}
    trainer.__dict__[_STATE] = state
    n = max(int(getattr(trainer.args, "gradient_accumulation_steps", 1) or 1), len(samples))
    model = trainer.model
    if model is None:
        return state
    layers, swapper = ga._block_swap_layers(model)
    if swapper is None or not getattr(swapper, "indices", None):
        return state
    # Known in a run that joins nothing too: layers an earlier run moved return.
    state.update(swapper = swapper, layers = layers)
    if n < 2 or not enabled() or not _packed(model, layers):
        return state
    why = _blocker(trainer, model, samples, items)
    if why is None:
        try:
            _check(samples)
        except NotMergeable as error:
            why = str(error)
    if why is not None:
        _say(f"offload_layers keeps the {n} micro-batches of each step apart: {why}.")
        return state
    size, short = _fitting_size(trainer, model, layers, n)
    if size < n and _move_layers_for_a_larger_batch(
        state, trainer, model, layers, swapper, n, size
    ):
        size, short = _fitting_size(trainer, model, layers, n)
    if not size:
        _say(
            f"offload_layers keeps the {n} micro-batches of each step apart: two of them as one batch need "
            f"{short / 2**30:.2f} GiB more GPU memory."
        )
        return state
    peak = dict.fromkeys(_usable(model, layers), _step_bytes(trainer, model, 1))
    state["windows"] = ga.fewer_windows_than(max(2, -(-n // size)), trainer, samples, peak)
    state.update(size = size, n = n, layers = layers, swapper = swapper, ran = 0, without = 0, links = [])
    pad = getattr(getattr(trainer, "processing_class", None), "pad_token_id", None)
    pad = getattr(getattr(model, "config", None), "pad_token_id", None) if pad is None else pad
    state["pad"] = pad if isinstance(pad, int) else 0
    # Layers go back to the card by the second step's measured need, grown to the longest batch: that is this one.
    plan = swapper.__dict__.get(_MEASURED_PLAN)
    if isinstance(plan, dict) and isinstance(plan.get("tokens"), int) and not plan.get("done"):
        plan["tokens"] *= size
        state["planned"] = (plan, size)
    _keep_room_at_first_step(trainer, state)
    state["timing"] = {"on": True, "merged": [], "apart": [], "controls": 0}
    return state


def _left_to_windows(trainer, state):
    """The link sets the pace of several joined batches: layer-major windows take the steps until they stop or prove slower."""
    from . import _layer_major_ga as ga

    if not state["windows"] or len(state["links"]) < _TIMED:
        return False
    ran = trainer.__dict__.get("_unsloth_layer_major_ran", 0)
    state["without"] = 0 if ran > state["ran"] else state["without"] + 1
    state["ran"] = ran
    seconds = trainer.__dict__.get("_unsloth_layer_major_timing", {}).get("win", [])
    slower = len(seconds) > _TIMED and statistics.median(seconds) > state["joined"]
    if slower or ga.windows_refused(trainer) or state["without"] > _WINDOW_STEPS:
        state["windows"] = False
        # Its trial timed steps apart: joined ones would look like a gain of the kept outputs.
        _kept_outputs_again()
    return state["windows"]


def _look_at_link(state, step, seconds):
    """After two timed steps as several batches: are fewer copies worth the windows' slower kernels?"""
    copy = _copy_ms(state)
    busy = 0.0 if copy is None or step["copy"] is None else (copy - step["copy"]) / 1000
    state["links"].append((busy / seconds, seconds))
    if len(state["links"]) == _TIMED:
        state["windows"] = statistics.median(b for b, _ in state["links"]) > _WINDOW_LINK
        # The faster one: a disturbed step must not make slower windows look fast for the rest of the run.
        state["joined"] = min(s for _, s in state["links"])


def _keep_room_at_first_step(trainer, state):
    """The first step keeps the larger batch's extra memory free of the layers that go back to the card."""
    keep = state["swapper"].__dict__.get(_PROMOTION_KEEP)
    if keep is not None:
        model = trainer.model
        extra = _step_bytes(trainer, model, state["size"]) - _step_bytes(trainer, model, 1)
        state["keep"] = keep
        state["swapper"].__dict__[_PROMOTION_KEEP] = keep + max(0, extra)


def _own_room_again(state):
    keep = state.pop("keep", None)
    if keep is not None and _PROMOTION_KEEP in state["swapper"].__dict__:
        state["swapper"].__dict__[_PROMOTION_KEEP] = keep


def _forget(trainer):
    _own_room_again(trainer.__dict__.pop(_STATE, None) or {})


def _calls_per_step(trainer):
    state = trainer.__dict__.get(_STATE)
    if not state or not state["size"] or state.get("windows") and len(state["links"]) >= _TIMED:
        return None
    return -(-state["n"] // state["size"])


def _clean(model):
    return all(p.grad is None for p in model.parameters() if p.requires_grad)


def _counters(trainer):
    import copy
    return {
        k: copy.deepcopy(trainer.__dict__[k])
        for k in ("_metrics", "_total_train_tokens")
        if k in trainer.__dict__
    }


def _layers_back_for_apart(trainer, state):
    """Measured after the larger batch: host layers return to the card as far as its need leaves room."""
    plan, size = state.pop("planned", (None, 1))
    _empty_cache()
    with contextlib.suppress(Exception):
        _pinned_memory_again()
    if plan is None:
        return
    plan["tokens"] //= size
    if not plan.get("done"):
        return
    try:
        from . import _utils as u

        model, swapper = trainer.model, state["swapper"]
        less = _step_bytes(trainer, model, size) - _step_bytes(trainer, model, 1)
        budgets = {}
        for device, left in _usable(model, state["layers"]).items():
            held = torch.cuda.memory_allocated(device)
            need = max(
                torch.cuda.max_memory_allocated(device) - held - less,
                _step_bytes(trainer, model, 1),
            )
            margin = max(
                u._MEASURED_PROMOTION_MARGIN, (held + left) // u._MEASURED_PROMOTION_MARGIN_SHARE
            )
            if left - need - margin > 0:
                budgets[device] = left - need - margin
        if budgets and swapper.promote_host_to_vram(budgets)[0]:
            swapper.__dict__["_unsloth_host_promoted_now"] = True
            u._demote_host_layers_before_eval(trainer)
    except Exception as error:
        _say(f"offload_layers kept its host RAM layers in host RAM ({error}).")


def _plan_step(trainer, samples, items):
    state = trainer.__dict__.get(_STATE)
    if state is None:
        state = _start(trainer, samples, items)
    state["step"], swapper = None, state.get("swapper")
    if state["size"] and _moved_for_nothing(state):
        state["size"] = min(state["size"], swapper.__dict__[_MOVED]["size"])
        _moved_layers_back(trainer, state)
        if state["size"]:
            _room_for_the_smaller_batch(trainer, state)
    if not state["size"]:
        _own_room_again(state)
        _moved_layers_back(trainer, state)
    if not state["size"] and "planned" in state:
        _layers_back_for_apart(trainer, state)
    if not state["size"] or len(samples) < 2:
        return
    control = getattr(trainer, "control", None)
    if getattr(control, "should_epoch_stop", False) or getattr(
        control, "should_training_stop", False
    ):
        return
    groups = [[s] for s in samples]
    if _substep_callback(trainer) is None and _clean(trainer.model):
        with contextlib.suppress(NotMergeable):
            _check(samples)
            groups = _groups(samples, state["size"])
    moved = swapper.__dict__.get(_MOVED)
    if moved is not None:
        moved["steps"] += 1
        moved["now"] += len(groups) * (moved["held"] + moved["more"])
        moved["before"] += len(_groups(samples, max(1, moved["size"]))) * moved["held"]
    if all(len(g) == 1 for g in groups):
        return
    if len(groups) > 1 and _left_to_windows(trainer, state):
        return
    control = _control_step(trainer, state)
    if control:
        groups = [[s] for s in samples]
    state["step"] = {
        "samples": samples,
        "groups": groups,
        "at": 0,
        "loss": None,
        "returned": [],
        "control": control,
        "counters": _counters(trainer),
        "t": None,
    }
    # The step is taken here: layer-major windows would run the same micro-batches again.
    trainer.__dict__.pop("_unsloth_layer_major_batch", None)


def _group_at(step, at):
    for group in step["groups"]:
        if at < len(group):
            return group, at
        at -= len(group)
    return None, 0


def _int8_rows(samples):
    """How many int8 row limits (_MIN_ROWS) a joined product must reach: int8 only where every micro-batch alone would use it."""
    try:
        from ..kernels import int8_lora
    except Exception:
        return 1
    least = int8_lora._MIN_ROWS
    counts = [_tokens(s) for s in samples]
    if min(counts) < least <= max(counts):
        return max(1, 2**40 // max(1, least))
    return len(samples)


def _turn_off(state, what, error):
    state["size"] = 0
    state.pop("next", None)
    if state.get("timing"):
        state["timing"]["on"] = False
    _say(
        f"offload_layers runs the micro-batches of each step apart from here on ({what}: {type(error).__name__}: {error})."
    )


def _guarded(state, what, fn, *args):
    try:
        fn(*args)
        return True
    except Exception as error:
        _turn_off(state, what, error)
        return False


def _kept_outputs_again():
    from . import _utils as u
    kept = u._dequant_cache._KEPT
    if kept is not None:
        kept.reset_kept_outputs()


def _apart_again(trainer, state, step, model):
    for p in model.parameters():
        if p.requires_grad:
            p.grad = None

    def peaks():
        # The room for more layers on the GPU is measured by the peak: it must be the user's own batch's.
        if "planned" in state and not state["planned"][0].get("done"):
            for device in _cards(state):
                torch.cuda.reset_peak_memory_stats(device)

    clean_up = (
        getattr(state["swapper"], "reset", None),
        _kept_outputs_again,
        _checkpoint_buffers_again if step.get("full") else None,
        _pinned_memory_again if step.get("full") else None,
        _empty_cache,
        peaks,
    )
    for clean in clean_up:
        if clean is not None:
            try:
                clean()
            except Exception:
                pass
    trainer.__dict__.update(step["counters"])
    trainer.__dict__.pop("_unsloth_last_micro_step", None)


def _pinned_memory_again():
    """torch keeps the joined batch's page-locked copies of layer inputs, but the smaller batches ask for other sizes."""
    saved = sys.modules.get("unsloth_zoo.saved_attention")
    if saved is not None:
        saved.release_saved_attention_host_pool()
    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        # A block whose copy still runs would stay.
        torch.cuda.synchronize()
        empty()


def _checkpoint_buffers_again():
    """They never shrink from the joined batch by themselves, and a failed forward leaves its layers counted."""
    checkpoints = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    if checkpoints is None or not (checkpoints.CURRENT_GC_INDEX or checkpoints._CPU_SLOT_TOP):
        return
    if not _a_graph_needs_the_buffers(checkpoints):
        checkpoints.reset_unsloth_gradient_checkpointing_buffers()


def _a_graph_needs_the_buffers(checkpoints):
    """The inputs of a graph that is still alive, such as an outer training's, must stay: a reset gives it wrong gradients."""
    gc.collect()
    return checkpoints._CPU_SLOT_TOP != len(checkpoints._FREE_CPU_SLOTS) or any(
        checkpoints._graph_retained(graph) for graph in checkpoints._SLOT_HOLDERS.values()
    )


def _run_group(trainer, inner, model, group, state, items, args, kwargs):
    from ..kernels import int8_lora

    merged = merge_micro_batches(group, state["pad"])
    found = _router_loss_scope(model) if _router_loss_on(trainer, model, group) else None
    router = contextlib.nullcontext() if found is None else _joined_router_loss(found, group)
    before, int8_lora.JOINED[0] = int8_lora.JOINED[0], _int8_rows(group)
    state["joining"] = True
    try:
        with router:
            loss = inner(trainer, model, merged, items, *args, **kwargs)
    finally:
        int8_lora.JOINED[0] = before
        state["joining"] = False
    if found is not None:
        _spread_router_metric(trainer, len(group))
    earlier = trainer.__dict__.get("_unsloth_earlier_micro_batches")
    if earlier is not None:
        # After an out of memory they run again apart: same loss and gradients, without the joined batch's settings.
        earlier[1][-1:] = [((model, sample, items, *args), kwargs) for sample in group]
    return loss


def runs_joined(trainer):
    return bool((trainer.__dict__.get(_STATE) or {}).get("joining"))


def _spread_router_metric(trainer, n):
    metrics = getattr(trainer, "_metrics", None)
    values = metrics["train"].get("aux_loss") if metrics else None
    if values:
        values[-1:] = [values[-1] / n] * n


def _step(trainer, inner, model, inputs, items, args, kwargs):
    from ..out_of_memory import out_of_memory_errors

    state = trainer.__dict__.get(_STATE)
    step = state["step"] if state else None
    if step is None:
        return inner(trainer, model, inputs, items, *args, **kwargs)
    at, samples = step["at"], step["samples"]
    group, inside = _group_at(step, at)
    if group is None or samples[at] is not inputs:
        state["step"] = None
        if inside:
            return _start_again(
                trainer, inner, model, step, state, at, inputs, items, args, kwargs,
                "offload_layers got another micro-batch than the one it had joined",
            )  # fmt: skip
        return inner(trainer, model, inputs, items, *args, **kwargs)
    step["at"] = at + 1
    if step["at"] == len(samples):
        state["step"] = None
    if inside:
        loss = step["loss"].new_zeros(())
    else:
        if at == 0 and not _guarded(state, "timing", _time_begin, state, step):
            state["step"] = None
            return inner(trainer, model, inputs, items, *args, **kwargs)
        if len(group) == 1:
            loss = inner(trainer, model, inputs, items, *args, **kwargs)
        else:
            try:
                peaks = _peaks(state)
                loss, why = (
                    _run_group(trainer, inner, model, group, state, items, args, kwargs),
                    None,
                )
            except Exception as error:
                step["full"] = isinstance(error, out_of_memory_errors())
                # The user's own error comes again below, from the user's own micro-batch.
                why = (
                    f"offload_layers ran out of GPU memory with {len(group)} micro-batches as one batch"
                    if step["full"]
                    else f"offload_layers cannot run these micro-batches as one batch ({type(error).__name__}: {error})"
                )
                # The frames hold the failed batch's tensors.
                traceback.clear_frames(error.__traceback__)
            if why is not None:
                return _start_again(
                    trainer, inner, model, step, state, at, inputs, items, args, kwargs, why
                )
            _guarded(state, "free memory", _look_at_room, state, peaks)
        step["loss"] = loss
        step["returned"].append(loss)
    if step["at"] == len(samples):
        _guarded(state, "timing", _time_end, trainer, state, step)
    return loss


def _start_again(trainer, inner, model, step, state, at, inputs, items, args, kwargs, why):
    failed, state["step"], state["size"] = state["size"], None, 0
    smaller = _size_before_the_move(state, failed) if step.get("full") else 0
    _apart_again(trainer, state, step, model)
    _say(
        f"{why}: this step starts again with your own batch size and accumulation, "
        + (
            f"the next ones with {smaller} micro-batches as one batch."
            if smaller
            else "which stay for the rest of the run."
        )
    )
    # The trainer already added the joined losses to its sum: the last one returned makes up the difference.
    again = [
        inner(trainer, model, sample, items, *args, **kwargs) for sample in step["samples"][:at]
    ]
    loss = inner(trainer, model, inputs, items, *args, **kwargs)
    return loss + sum(again) - sum(step["returned"]) if again else loss


def _cards(state):
    devices = state.get("devices")
    if devices is None:
        found = {p.device for p in state["layers"].parameters() if p.device.type == "cuda"}
        devices = state["devices"] = sorted(found, key = str)
    return devices


def _retries(device):
    return torch.cuda.memory_stats(device).get("num_alloc_retries", 0)


def _peaks(state):
    return {d: (torch.cuda.max_memory_allocated(d), _retries(d)) for d in _cards(state)}


def _empty_cache():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _look_at_room(state, before):
    from .._graph_pool import idle_reserved_bytes
    from ._utils import usable_cuda_bytes

    room, full = None, False
    for device, (old, retries) in before.items():
        held, usable = torch.cuda.memory_allocated(device), usable_cuda_bytes(device)
        peak = torch.cuda.max_memory_allocated(device)
        if peak > old:
            left = held + usable - peak
            room = left if room is None else min(room, left)
        spare = usable - idle_reserved_bytes(device, torch.cuda.memory_reserved(device), held)
        full = full or _retries(device) > retries or spare < _LEAST_SPARE
    if not full and (room is None or room >= _LEAST_ROOM):
        return
    smaller = [s for s in _sizes(state["n"]) if s < state["size"]]
    state["next"] = smaller[0] if smaller else 0
    _say(
        f"offload_layers nearly fills the GPU memory with {state['size']} micro-batches as one batch: "
        + (
            f"{state['next']} from the next step on."
            if smaller
            else "they stay apart from the next step on."
        )
    )


def _compile_epoch():
    from ._layer_major_ga import compile_epoch
    return compile_epoch() if compile_epoch is not None else None


def _copy_ms(state):
    try:
        from ._layer_major_ga import swap_totals
        return (swap_totals(state["swapper"]) or {}).get("copy_ms")
    except Exception:
        return None


def _sync(state):
    for device in _cards(state):
        torch.cuda.synchronize(device)


def _control_step(trainer, state):
    timing = state["timing"]
    if not timing["on"] or len(timing["merged"]) < _TIMED:
        return False
    if timing["controls"] == 0:
        left = getattr(trainer.state, "max_steps", 0) - getattr(trainer.state, "global_step", 0)
        if left < _CONTROL_MIN_STEPS:
            timing["on"] = False
            return False
    timing["controls"] += 1
    return True


def _time_begin(state, step):
    if state["timing"]["on"]:
        _sync(state)
        step["t"], step["epoch"], step["copy"] = (
            time.perf_counter(),
            _compile_epoch(),
            _copy_ms(state),
        )


def _time_end(trainer, state, step):
    if "next" in state:
        state["size"] = state.pop("next")
        _empty_cache()
        state["timing"].update(merged = [], apart = [], controls = 0)
        return
    timing = state["timing"]
    if step["t"] is None or not timing["on"]:
        return
    _sync(state)
    seconds = time.perf_counter() - step["t"]
    count, passes = len(step["samples"]), len(step["groups"])
    if count < state["n"]:
        return
    if _compile_epoch() != step["epoch"]:
        if timing["controls"] > _TIMED + 2:
            timing["on"] = False
        return
    tokens = sum(_tokens(s) for s in step["samples"])
    if step["control"]:
        timing["apart"].append(seconds / tokens)
        if len(timing["apart"]) < _TIMED:
            return
        timing["on"] = False
        merged, apart = statistics.median(timing["merged"]), statistics.median(timing["apart"])
        if merged > apart * _FASTER:
            failed, state["size"] = state["size"], 0
            smaller = _size_before_the_move(state, failed)
            how = f"in batches of {smaller}" if smaller else "apart"
            _say(
                f"offload_layers runs the micro-batches of each step {how} from here on: one batch was not 2% faster "
                f"({merged * tokens:.2f} against {apart * tokens:.2f} s per step)."
            )
        return
    if passes > 1 and state.get("windows"):
        _look_at_link(state, step, seconds)
        if state["windows"]:
            return
    copy = _copy_ms(state)
    if copy is not None and step["copy"] is not None:
        # Apart, every micro-batch copies the layers again: the link alone would take this long.
        if seconds <= (copy - step["copy"]) / 1000 / passes * count * _FASTER:
            timing["on"] = False
            return
    timing["merged"].append(seconds / tokens)


def _announce(state):
    if state["said"] or state["step"] is None:
        return
    state["said"] = True
    n, passes = state["n"], -(-state["n"] // state["size"])
    _say(
        f"offload_layers runs the {n} micro-batches of each step as {passes} batch{'es' if passes > 1 else ''}, so the "
        f"layers in RAM are copied {passes} time{'s' if passes > 1 else ''} per step instead of {n}. Rows, loss and "
        f"steps stay the same. {_ENV}=0 turns it off."
    )


def patch_merged_accumulation(Trainer):
    if getattr(Trainer.training_step, "_unsloth_merged_accumulation", False):
        return
    get_batch_samples = Trainer.get_batch_samples
    training_step = Trainer.training_step
    train = Trainer.train

    @functools.wraps(train)
    def _train(self, *args, **kwargs):
        _forget(self)
        try:
            return train(self, *args, **kwargs)
        finally:
            _forget(self)

    @functools.wraps(get_batch_samples)
    def _get_batch_samples(self, *args, **kwargs):
        out = get_batch_samples(self, *args, **kwargs)
        try:
            samples, items = out
            if isinstance(samples, list) and samples:
                _plan_step(self, samples, items)
                _announce(self.__dict__[_STATE])
        except Exception as error:
            state = self.__dict__.setdefault(_STATE, {"size": 0, "step": None, "said": True})
            state.update(size = 0, step = None)
            _say(
                f"offload_layers keeps this run's micro-batches apart ({type(error).__name__}: {error})."
            )
        return out

    @functools.wraps(training_step)
    def _training_step(
        self,
        model,
        inputs,
        num_items_in_batch = None,
        *args,
        **kwargs,
    ):
        if self.__dict__.get(_STATE) is None:
            return training_step(self, model, inputs, num_items_in_batch, *args, **kwargs)
        return _step(self, training_step, model, inputs, num_items_in_batch, args, kwargs)

    _get_batch_samples._unsloth_merged_accumulation = True
    _training_step._unsloth_merged_accumulation = True
    Trainer.get_batch_samples = _get_batch_samples
    Trainer.training_step = _training_step
    Trainer.train = _train
