# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Drop finished rows from the decode batch of a graphed generate() call.

transformers keeps every row in the batch until the last one stops: a finished row only has its next token
replaced by the pad id, yet it still reads its weights share and its whole KV every step. In RL rollouts
(GRPO / RLOO without vLLM) completion lengths spread widely, so most decode work late in a call is spent on
finished rows. Once the live rows fit in a smaller multiple of 8, the StaticCache rows of the live ones are
gathered to the front of the same tensors and the layers are pointed at that prefix view, so every later
step runs the model on the live rows only. Each compact batch size is a decode graph key of its own
(_generic_decode_graphs), on the same cache memory, so the graphs stay valid across calls.

transformers' own loop is unchanged: its tensors stay full size, the step's batch inputs are gathered to the
live rows and the logits are scattered back (finished rows get zeros, which transformers overwrites with the
pad id). Which rows are finished is read from the stopping criteria themselves, so sampling consumes the
same random numbers and every live row sees exactly its own logits. Only plain text decoders over full
attention StaticCache layers take part; anything else (beams, returned scores or cache, VLMs, sliding or
linear layers) decodes as before. UNSLOTH_DECODE_COMPACT_ROWS=0 turns it off."""

import collections
import os
import weakref

import torch

from ._cache_kwarg import get_cache_kwarg

__all__ = ["enabled", "RowCompactor", "STATS"]

STEP = 8
# A batch of STEP rows or fewer has no smaller bucket to drop to.
MIN_ROWS = 2 * STEP
# Decode steps between two compactions: rows finishing in a burst give one drop (one new graph), not a
# capture per step.
MIN_GAP = 16
STATS = collections.Counter()
# Decode step inputs a plain text decoder takes; any other tensor input (images, rope state) refuses.
_TEXT_INPUTS = frozenset(
    (
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache_position",
        "past_key_values",
        "cache",
        "use_cache",
        "logits_to_keep",
        "num_logits_to_keep",
        "return_dict",
        "output_attentions",
        "output_hidden_states",
        "token_type_ids",
    )
)
# Generation settings whose outputs or search would see the compacted rows.
_REFUSED_GENERATION = (
    ("num_beams", 1),
    ("num_beam_groups", 1),
    ("output_scores", False),
    ("output_logits", False),
    ("output_attentions", False),
    ("output_hidden_states", False),
    ("return_dict_in_generate", False),
    ("synced_gpus", False),
    ("assistant_model", None),
    ("prompt_lookup_num_tokens", None),
)


def enabled():
    return os.environ.get("UNSLOTH_DECODE_COMPACT_ROWS", "1") != "0"


def bucket(rows):
    """Smallest multiple of STEP holding `rows`."""
    return max(STEP, -(-int(rows) // STEP) * STEP)


def _static_layer_types():
    types = []
    try:
        from transformers.cache_utils import StaticLayer
        types.append(StaticLayer)
    except Exception:
        pass
    try:
        from . import _kv_cache as KV
        if KV.GrowableLayer is not None:
            types.append(KV.GrowableLayer)
    except Exception:
        pass
    return tuple(types)


def _setting(kwargs, generation_config, name, default):
    if name in kwargs:
        return kwargs[name]
    return getattr(generation_config, name, default)


def call_refusal(model, kwargs):
    """Why this generate() call cannot drop rows, or None."""
    if not enabled():
        return "disabled"
    config = getattr(model, "config", None)
    if getattr(config, "is_encoder_decoder", False):
        return "encoder-decoder"
    if hasattr(config, "vision_config") or hasattr(config, "audio_config"):
        return "multimodal"
    if kwargs.get("streamer") is not None:
        return "streamer"
    generation_config = kwargs.get("generation_config") or getattr(model, "generation_config", None)
    for name, default in _REFUSED_GENERATION:
        value = _setting(kwargs, generation_config, name, default)
        if value is not None and value is not default and value != default:
            return name
    for module in model.modules():
        # Per-row rope state kept on the model (Qwen2-VL style) would not follow the compaction.
        if getattr(module, "rope_deltas", None) is not None:
            return "rope state"
    return None


class _Rows:
    """The compacted rows of one call: `rows[i]` is the original row in compact slot i."""

    def __init__(self, batch, device):
        self.batch = batch
        self.rows = torch.arange(batch, device = device)
        self.count = batch


class RowCompactor:
    """One generate() call. `install()` before transformers builds its stopping criteria; `step(kwargs)`
    in the model forward returns the live-row inputs (or None for the full batch); `expand(output)`
    scatters the step's logits back; `finish()` gives the layers their full tensors back."""

    def __init__(self, model, kwargs):
        self.model = model
        self.refusal = call_refusal(model, kwargs)
        self.done = None
        self.state = None
        self.cache = None
        self.restorable = True
        self.compactions = 0
        self.steps = 0
        self.last = None
        # On CUDA the live-row count is read without a host sync: (pinned host copy, its event).
        self._pending = None
        self._previous = None
        self.tail = None

    # Finished rows, from transformers' own stopping criteria.

    def install(self):
        if self.refusal is not None:
            STATS[f"refused: {self.refusal}"] += 1
            return self
        model = self.model
        original = getattr(model, "_get_stopping_criteria", None)
        if original is None:
            self.refusal = "no stopping criteria hook"
            STATS[f"refused: {self.refusal}"] += 1
            return self
        recording = _recording_class()
        if recording is None:
            self.refusal = "no stopping criteria hook"
            return self
        # Weak: no cycle keeps this call's cache tensors alive until a gc pass.
        owner = weakref.ref(self)

        def get_stopping_criteria(*args, **kwargs):
            criteria = original(*args, **kwargs)
            compactor = owner()
            if compactor is None:
                return criteria
            # transformers pads finished rows only when a criterion carries eos_token_id; without one
            # (stop strings or custom criteria and no EOS) finished rows keep sampling real tokens.
            if not any(hasattr(c, "eos_token_id") for c in criteria):
                compactor.refusal = "finished rows not padded"
                STATS[f"refused: {compactor.refusal}"] += 1
                return criteria
            return recording(criteria, owner)

        self._previous = model.__dict__.get("_get_stopping_criteria", _MISSING)
        model._get_stopping_criteria = get_stopping_criteria
        from ._rollout_tail_cut import hf_tail_cut_for_call

        self.tail = hf_tail_cut_for_call()
        return self

    def _record(self, is_done):
        if not isinstance(is_done, torch.Tensor) or is_done.dim() != 1:
            self.refusal = "stopping criteria shape"
            return
        if self.done is None:
            self.done = is_done.clone()
        elif self.done.shape == is_done.shape:
            self.done |= is_done
        else:
            self.refusal = "stopping criteria shape"

    def _tail_cut(self, input_ids, is_done):
        if self.tail is None or self.done is None or self.done.shape != is_done.shape:
            return is_done
        cut = self.tail.check(input_ids, self.done)
        if cut is None:
            return is_done
        STATS["tail cut rows"] += int(cut.sum())
        self.done |= cut
        return is_done | cut.to(is_done.device)

    # Per step.

    def _first_step(self, kwargs, batch):
        """Checks the first decode step; returns a refusal or None."""
        if batch < MIN_ROWS:
            return "small batch"
        for name, value in kwargs.items():
            if name in _TEXT_INPUTS or value is None or isinstance(value, (bool, int, float, str)):
                continue
            return f"input {name}"
        cache = get_cache_kwarg(kwargs)
        layers = getattr(cache, "layers", None)
        allowed = _static_layer_types()
        if not layers or not allowed:
            return "no static cache"
        for layer in layers:
            if type(layer) not in allowed or not getattr(layer, "is_initialized", False):
                return "not full-attention static layers"
            for name in ("keys", "values"):
                tensor = getattr(layer, name, None)
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.dim() != 4
                    or tensor.shape[0] != batch
                ):
                    return "cache layout"
        if getattr(cache, "cross_attention_cache", None) is not None:
            return "cross attention"
        self.cache = cache
        return None

    def step(self, kwargs):
        if self.refusal is not None or self.done is None:
            return None
        ids = kwargs.get("input_ids")
        if not isinstance(ids, torch.Tensor) or ids.dim() != 2 or ids.shape[1] != 1:
            return None
        batch = int(ids.shape[0])
        if self.state is None:
            reason = self._first_step(kwargs, batch)
            if reason is not None:
                self.refusal = reason
                STATS[f"refused: {reason}"] += 1
                return None
            self.state = _Rows(batch, ids.device)
            STATS["calls"] += 1
        state = self.state
        if batch != state.batch or get_cache_kwarg(kwargs) is not self.cache:
            if state.count != state.batch:
                raise RuntimeError(
                    "Unsloth: the decode batch or cache changed after rows were compacted."
                )
            self.refusal = "batch changed"
            return None
        self.steps += 1
        if self.last is None or self.steps - self.last >= MIN_GAP:
            live = self._live_rows()
            target = bucket(live) if live is not None else state.count
            if live is not None and live > 0 and target < state.count:
                self._compact(target)
                self.last = self.steps
        if state.count == state.batch:
            return None
        return self._inputs(kwargs)

    def _live_rows(self):
        """Live rows of the call, or None when not known yet. On CUDA a blocking read every step would
        stall the host until the GPU drains, even in calls that never compact; instead the count is
        copied to pinned memory asynchronously and read once its event has completed (a step or so
        later). Rows only ever finish, so a late count is an upper bound and compacting to it keeps
        every live row."""
        done = self.done
        if done.device.type != "cuda":
            return int((~done).sum())
        live = None
        if self._pending is None:
            self._pending = (torch.empty(1, dtype = torch.int64, pin_memory = True), torch.cuda.Event())
        else:
            host, ready = self._pending
            if not ready.query():
                return None
            live = int(host[0])
        host, ready = self._pending
        stream = torch.cuda.current_stream(done.device)
        host.copy_((~done).sum().reshape(1), non_blocking = True)
        ready.record(stream)
        return live

    def _inputs(self, kwargs):
        rows, batch = self.state.rows, self.state.batch
        out = {}
        for name, value in kwargs.items():
            out[name] = _take(value, rows, batch)
        return out

    def _compact(self, target):
        state = self.state
        slot_live = ~self.done.index_select(0, state.rows)
        live = torch.nonzero(slot_live).flatten()
        filler = torch.nonzero(~slot_live).flatten()[: max(target - live.numel(), 0)]
        select, _ = torch.sort(torch.cat((live, filler)))
        written = _written(self.cache)
        for layer in self.cache.layers:
            for name in ("keys", "values"):
                current = getattr(layer, name)
                # Compact rows are a prefix view of the full tensor; only the view holds it, so a growth
                # (new tensors of the compact size) frees it layer by layer as transformers' own would.
                base = _full_of(current, state.batch)
                length = current.shape[2] if written is None else min(written, current.shape[2])
                picked = current[:, :, :length].index_select(0, select.to(current.device))
                base[:target, :, :length].copy_(picked)
                setattr(layer, name, base[:target])
            if hasattr(layer, "max_batch_size"):
                layer.max_batch_size = target
        state.rows = state.rows.index_select(0, select)
        state.count = target
        self.compactions += 1
        STATS["compactions"] += 1

    def expand(self, output):
        """Scatter the live rows' step outputs back to the full batch."""
        state = self.state
        logits = getattr(output, "logits", None)
        if not isinstance(logits, torch.Tensor) or logits.shape[0] != state.count:
            raise RuntimeError("Unsloth: decode row compaction got an unexpected model output.")
        full = logits.new_zeros((state.batch,) + tuple(logits.shape[1:]))
        full.index_copy_(0, state.rows.to(logits.device), logits)
        output.logits = full
        return output

    def finish(self, keep = False):
        """Gives the layers their full-batch tensors back. A cache that grew while compacted only has the
        compact rows: with `keep`, it gets new full-batch tensors of its grown size (the next call resets
        a kept cache anyway), else it stays compact and must not be kept (`restorable` is False)."""
        if self._previous is not None:
            if self._previous is _MISSING:
                self.model.__dict__.pop("_get_stopping_criteria", None)
            else:
                self.model._get_stopping_criteria = self._previous
            self._previous = None
        if self.state is None or self.state.count == self.state.batch:
            self._release()
            return
        batch = self.state.batch
        for layer in self.cache.layers:
            for current in (layer.keys, layer.values):
                if _full_of(current, batch).shape[0] != batch:
                    # Grown while compacted: only the compact rows exist now.
                    self.restorable = False
        if not self.restorable:
            STATS["grown while compacted"] += 1
            if keep:
                try:
                    self._regrow()
                except torch.cuda.OutOfMemoryError:
                    # The cache is then dropped (restorable stays False), not kept half rebuilt.
                    self.restorable = False
                    STATS["regrow out of memory"] += 1
        else:
            for layer in self.cache.layers:
                layer.keys = _full_of(layer.keys, batch)
                layer.values = _full_of(layer.values, batch)
                for tensor in (layer.keys, layer.values):
                    try:
                        # As transformers' StaticLayer marks the tensors it allocates.
                        torch._dynamo.mark_static_address(tensor)
                    except Exception:
                        pass
                if hasattr(layer, "max_batch_size"):
                    layer.max_batch_size = batch
        self.state.count = self.state.batch
        self._release()

    def _release(self):
        # The call is over: hold no tensors of it (the cache, the finished rows).
        self.cache = None
        self.done = None
        self._pending = None
        if self.state is not None:
            self.state.rows = None

    def _regrow(self):
        batch = self.state.batch
        self.restorable = False
        for layer in self.cache.layers:
            for name in ("keys", "values"):
                current = getattr(layer, name)
                shape = (batch,) + tuple(current.shape[1:])
                dtype, device = current.dtype, current.device
                # Free the compact rows first: the peak stays one full-batch cache.
                setattr(layer, name, None)
                del current
                fresh = torch.zeros(shape, dtype = dtype, device = device)
                torch._dynamo.mark_static_address(fresh)
                setattr(layer, name, fresh)
            if hasattr(layer, "max_batch_size"):
                layer.max_batch_size = batch
        # New tensors: graphs key the cache on its growth epoch, so a bump makes them re-capture.
        groups = {
            id(g): g
            for g in (getattr(layer, "group", None) for layer in self.cache.layers)
            if g is not None
        }
        for group in groups.values():
            group.epoch += 1
        self.restorable = True


_MISSING = object()
_RECORDING = []


def _recording_class():
    """A StoppingCriteriaList that also reports each step's finished rows to its compactor (weakly held)."""
    if not _RECORDING:
        try:
            from transformers.generation.stopping_criteria import StoppingCriteriaList
        except Exception:
            return None

        class _Recording(StoppingCriteriaList):
            def __init__(self, criteria, owner):
                super().__init__(criteria)
                self._unsloth_owner = owner

            def __call__(self, input_ids, scores, **kwargs):
                is_done = super().__call__(input_ids, scores, **kwargs)
                compactor = self._unsloth_owner()
                if compactor is not None:
                    compactor._record(is_done)
                    is_done = compactor._tail_cut(input_ids, is_done)
                return is_done

        _RECORDING.append(_Recording)
    return _RECORDING[0]


def _full_of(tensor, batch):
    """`batch` rows over the storage a compact prefix view was cut from, else the tensor itself (it grew
    while compacted, so only the compact rows exist). Read from the storage, not `_base`: views of
    inference tensors carry no base."""
    rows = int(tensor.shape[0])
    if rows == batch or tensor.storage_offset() != 0 or not tensor.is_contiguous():
        return tensor
    if tensor.untyped_storage().nbytes() < batch * tensor.stride(0) * tensor.element_size():
        return tensor
    return tensor.as_strided((batch,) + tuple(tensor.shape[1:]), tensor.stride(), 0)


def _written(cache):
    """Filled slots of a growable cache (host counter), or None for a plain StaticCache (copy all)."""
    try:
        from . import _kv_cache as KV
        if KV.is_growable(cache):
            return int(KV.written(cache))
    except Exception:
        pass
    return None


def _take(value, rows, batch):
    if isinstance(value, torch.Tensor):
        if value.dim() >= 1 and value.shape[0] == batch:
            return value.index_select(0, rows.to(value.device))
        return value
    if isinstance(value, dict):
        return {k: _take(v, rows, batch) for k, v in value.items()}
    return value
