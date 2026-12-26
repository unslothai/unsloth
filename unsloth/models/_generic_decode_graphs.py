# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CUDA-graph decode for any FastModel model generating over a transformers StaticCache.

Each one-token decode step of `unsloth_base_fast_generate` replays a CUDAGraph of the model's own step,
with tensor arguments copied into static buffers. Only where `_decode_graphs.enabled()`, on NVIDIA CUDA,
over static attention layers that index the cache on the device. Per graph key: the first step runs
eagerly, then is captured; the first replay must match the eager step bitwise; a host sync, host-state
change or mismatch refuses the key. The step runs in the eager step's exact state (argument inference-ness
and strides, ambient autocast + cache flag, compiled regions as eager runs them): Dynamo guards on all of
these and another compiled variant rounds differently. Plain generate() runs inside generate_scope(), so
graphs are on by default there (plan() decides per call: short calls, low free memory and unsupported
calls decode eagerly; an out-of-memory graphed call is redone once eagerly). After an inference-mode call
the graph and its StaticCache are kept for the next call of the same batch (keep()); training (unless
UNSLOTH_DECODE_GRAPHS_KEEP_FOR_TRAINING=1), a returned or caller-owned cache, and parameter / adapter / quant
changes drop them. UNSLOTH_DECODE_GENERIC_GRAPHS=0
disables; _VALIDATE_ALL=1 checks every replay (debug); batches over UNSLOTH_DECODE_GENERIC_GRAPH_MAX_BSZ
(64) decode eagerly; UNSLOTH_DECODE_GENERIC_GRAPHS_KEEP=0 drops graphs at the end of every call;
UNSLOTH_DECODE_SLIDING_RING=0 keeps transformers' rolling full sliding window (see _ring_update)."""

import collections
import types
import collections.abc
import contextlib
import warnings
import copy
import functools
import inspect
import threading
import os
import sys
import traceback
import weakref

import torch

from .._module_walk import walk_modules
from . import _decode_graphs as G
from . import _kv_cache as KV
from ._cache_kwarg import get_cache_kwarg, output_cache

__all__ = [
    "wanted",
    "plan",
    "would_replay",
    "ineligible",
    "begin",
    "end",
    "decode_step",
    "release",
    "stats",
    "keepable",
    "kept_cache",
    "redo_eagerly",
]

_ATTR = "_unsloth_generic_decode_graphs"
# Host length counters of static cache layers (4.57 sliding: cumulative_length; 5.x: cumulative_length_int).
# cumulative_length_linear: linear-attention layers (5.27+), a device counter Qwen4 reads as get_seq_length().
_COUNTERS = ("cumulative_length", "cumulative_length_int", "cumulative_length_linear")
_MAX_ARG_BYTES = 16 * 1024 * 1024
_CONSTANTS = (bool, int, float, str, torch.dtype, torch.device)
_MAX_KEYS = 4096
# Graphs only remove launch overhead (T4 1B 4-bit: 4-7x at bsz 1); 64 covers RL rollouts (8-64 rows).
MAX_BSZ = int(os.environ.get("UNSLOTH_DECODE_GENERIC_GRAPH_MAX_BSZ", "64"))
# Graph pool and static buffers need free memory; below that the call decodes eagerly.
_FREE_MARGIN_BYTES = 256 * 1024 * 1024
# A kept cache longer than this many times the call's own length is not reused (attention reads every slot).
_KEEP_MAX_RATIO = 2
# Back-to-back captures without replay (key changes each step) go eager; healthy is at most 2.
_MAX_UNREPLAYED_CAPTURES = 4
PLANS = collections.Counter()
EAGER_REDOS = 0
_OOM_WARNED = False

try:
    from torch.nn.attention.flex_attention import BlockMask as _BlockMask
except Exception:
    _BlockMask = None


class _Refuse(Exception):
    pass


class _Cuda:
    """The CUDA calls this path makes (tests swap in a host stand-in)."""

    device_type = "cuda"

    @staticmethod
    def available():
        # NVIDIA CUDA only: HIP replay is not verified against the eager step.
        return torch.version.hip is None and torch.cuda.is_available()

    @staticmethod
    def current_device():
        return torch.cuda.current_device()

    @staticmethod
    def free_bytes(device):
        return G._free_bytes(device)

    @staticmethod
    def device(index):
        return torch.cuda.device(index)

    @staticmethod
    def capturing():
        return torch.cuda.is_current_stream_capturing()

    @staticmethod
    def pool():
        return torch.cuda.graph_pool_handle()

    @staticmethod
    def new_stream():
        return _claimed_stream(None)

    @staticmethod
    def stream(stream):
        return torch.cuda.stream(stream)

    @staticmethod
    def current_stream():
        return torch.cuda.current_stream()

    @staticmethod
    def device_stream(index):
        return torch.cuda.current_stream(index)

    @staticmethod
    def multidevice_supported():
        return True

    @staticmethod
    def mempool():
        # One graph pool per other card, shared by that card's segments (captured and replayed in order).
        return torch.cuda.graph_pool_handle()

    @staticmethod
    def side_stream(index):
        return _claimed_stream(index)

    @staticmethod
    @contextlib.contextmanager
    def on_streams(streams):
        """The other cards' current streams set to `streams` ({index: stream}), restored after."""
        before = {d: torch.cuda.current_stream(d) for d in streams}
        here = torch.cuda.current_device()
        try:
            for d, stream in streams.items():
                stream.wait_stream(before[d])
                with torch.cuda.device(d):
                    torch.cuda.set_stream(stream)
            yield
        finally:
            for d, stream in before.items():
                stream.wait_stream(streams[d])
                with torch.cuda.device(d):
                    torch.cuda.set_stream(stream)
            torch.cuda.set_device(here)

    @staticmethod
    def card_of(value):
        """The card index a tensor lives on, or None (host tensors)."""
        if not value.is_cuda:
            return None
        return value.device.index if value.device.index is not None else torch.cuda.current_device()

    @staticmethod
    def index_of(device):
        """The card index a send_to_device target names (int, "cuda:1", torch.device), or None."""
        if isinstance(device, int):
            return device
        try:
            device = torch.device(device)
        except Exception:
            return None
        if device.type != "cuda":
            return None
        return device.index if device.index is not None else torch.cuda.current_device()

    @staticmethod
    def card_device(index):
        return torch.device("cuda", index)

    @staticmethod
    def new_graph():
        return torch.cuda.CUDAGraph()

    @staticmethod
    def begin_on(graph, pool, index):
        """Capture on card `index`'s current stream (its side stream, made current by on_streams)."""
        torch.cuda.set_device(index)
        G._begin(graph, pool)

    @staticmethod
    def reset_rng_capture(indices):
        """After a failed capture: clear the CUDA RNG's capturing flag on every card the capture may
        have begun on (see _decode_graphs._reset_rng_capture_flag)."""
        for index in indices:
            G._reset_rng_capture_flag(torch.device("cuda", index))

    @staticmethod
    def end_on(graph):
        with warnings.catch_warnings():
            # A segment with no kernels (the tail after the last hand-off) is an empty, valid graph.
            warnings.simplefilter("ignore")
            G._end(graph)

    @staticmethod
    def record(
        pool,
        fn,
        cache,
        others = None,
        mempools = None,
    ):
        """One graph per card run; hand-offs between cards run eagerly between segment replays;
        cross-card copy in capture needs peer access (refused on PCIe T4s)"""
        if others:
            here = torch.cuda.current_device()
            pools = dict(mempools)
            pools[here] = pool
            try:
                return _SegmentRecorder(_BACKEND, pools, here).run(fn)
            finally:
                torch.cuda.set_device(here)
        graph = torch.cuda.CUDAGraph()
        G._begin(graph, pool)
        try:
            out = fn()
        except BaseException:
            # End the invalidated capture, but report what broke it, not the capture_end error.
            if torch.cuda.is_current_stream_capturing():
                try:
                    G._end(graph)
                except Exception:
                    pass
            raise
        G._end(graph)
        return graph, out


class _Segments:
    """One decode step of a model split over cards: ("graph", graph, card) parts replayed on their card's
    current stream, and ("copy", dst, src) hand-offs (accelerate's moves at a block boundary) run eagerly
    between them into the static buffers the next segment reads. Same order as the capture."""

    def __init__(self):
        self.parts = []

    def replay(self):
        for kind, a, b in self.parts:
            if kind == "graph":
                with _BACKEND.device(b):
                    a.replay()
            elif kind == "call":
                a()
            else:
                # Eager cross-card copy: PyTorch orders it after src's stream and before dst's.
                a.copy_(b)


def _record_between_fills(pool, fn, experts):
    """One graph per stretch between two layers' expert copies (offload_layers, unsloth_zoo.offloaded_experts): which
    experts a layer needs is known on the host only, so that copy runs eagerly between the replays."""
    segments, card, opened = _Segments(), _BACKEND.current_device(), []

    def begin():
        opened.append(_BACKEND.new_graph())
        _BACKEND.begin_on(opened[-1], pool, card)

    def end():
        graph = opened.pop()
        _BACKEND.end_on(graph)
        segments.parts.append(("graph", graph, card))

    def cut(fill):
        end()
        fill()
        segments.parts.append(("call", fill, None))
        begin()

    experts.cut = cut
    try:
        begin()
        out = fn()
        end()
    except BaseException:
        # End the invalidated capture, but report what broke it, not the capture_end error.
        if opened and _BACKEND.capturing():
            try:
                _BACKEND.end_on(opened.pop())
            except Exception:
                pass
        raise
    finally:
        experts.cut = None
    return segments, out


_RECORDING = threading.Lock()


class _SegmentRecorder:
    """Captures fn() as per-card segments. accelerate's AlignDevicesHook pre_forward / post_forward move
    tensors through accelerate.hooks.send_to_device; while recording, that name points at self.send:
    the first move of a tensor to another card ends the open segment, copies eagerly into a buffer kept
    for replay (recorded as a hand-off), and the next segment starts on the target card when the hook
    returns. A tensor already moved to that card in this step reuses its buffer (no new cut), so a
    layer-invariant input (rotary cos / sin, masks) crosses once."""

    def __init__(self, backend, pools, first):
        self.backend = backend
        self.pools = pools
        self.segments = _Segments()
        self.graph = None
        self.card = first
        self.pending = None
        self.moved = {}
        self.original = None
        # Cards begun (attempted too): a failed recording resets the RNG flag only on them.
        self.begun = []

    def begin(self, card):
        self.graph = self.backend.new_graph()
        self.card = card
        if card not in self.begun:
            self.begun.append(card)
        self.backend.begin_on(self.graph, self.pools[card], card)

    def end(self):
        if self.graph is not None:
            graph, self.graph = self.graph, None
            self.backend.end_on(graph)
            self.segments.parts.append(("graph", graph, self.card))

    def resume(self):
        if self.pending is not None and self.graph is None:
            card, self.pending = self.pending, None
            self.begin(card)

    def _move(self, value, card, target, skip_keys):
        if isinstance(value, torch.Tensor):
            if self.backend.card_of(value) in (None, card):
                return value
            key = (id(value), card)
            hit = self.moved.get(key)
            if hit is not None:
                return hit[1]
            self.end()
            dst = value.to(target)
            self.moved[key] = (value, dst)
            self.segments.parts.append(("copy", dst, value))
            self.pending = card
            return dst
        if (
            _BlockMask is not None
            and isinstance(value, _BlockMask)
            and "_unsloth_graph_closure" in value.__dict__
        ):
            # Graph BlockMask: fields and mask_mod tensors cross by eager hand-off (BlockMask.to
            # would strand them on this card); a cross-card copy inside capture is refused
            key = (id(value), card)
            hit = self.moved.get(key)
            if hit is None:
                hit = self.moved[key] = (
                    value,
                    _block_mask_moved(value, lambda t: self._move(t, card, target, skip_keys)),
                )
            return hit[1]
        if hasattr(value, "to"):
            # Not a tensor but movable (BatchEncoding, ...): accelerate's own move, as eager. A real
            # cross-card copy in it fails the capture, which refuses the key.
            return self.original(value, target, skip_keys = skip_keys)
        if isinstance(value, (tuple, list)):
            from accelerate.utils.operations import honor_type
            return honor_type(value, (self._move(v, card, target, skip_keys) for v in value))
        if isinstance(value, collections.abc.Mapping):
            skip = [skip_keys] if isinstance(skip_keys, str) else (skip_keys or [])
            return type(value)(
                {
                    k: v if k in skip else self._move(v, card, target, skip_keys)
                    for k, v in value.items()
                }
            )
        return value

    def send(
        self,
        original,
        tensor,
        device,
        non_blocking = False,
        skip_keys = None,
    ):
        card = self.backend.index_of(device)
        if card is None:
            return original(tensor, device, non_blocking = non_blocking, skip_keys = skip_keys)
        return self._move(tensor, card, self.backend.card_device(card), skip_keys)

    def run(self, fn):
        # accelerate hooks are process-global; overlapping recordings clobber each other.
        with _RECORDING:
            return self._run(fn)

    def _run(self, fn):
        import accelerate.hooks as hooks

        original_send = hooks.send_to_device
        cls = hooks.AlignDevicesHook
        original_pre, original_post = cls.pre_forward, cls.post_forward
        recorder = self

        def pre_forward(hook, module, *args, **kwargs):
            out = original_pre(hook, module, *args, **kwargs)
            recorder.resume()
            return out

        def post_forward(hook, module, output):
            out = original_post(hook, module, output)
            recorder.resume()
            return out

        self.original = original_send
        hooks.send_to_device = functools.partial(self.send, original_send)
        cls.pre_forward, cls.post_forward = pre_forward, post_forward
        try:
            self.begin(self.card)
            out = fn()
            self.resume()
            self.end()
        except BaseException as error:
            if self.graph is not None:
                try:
                    self.backend.end_on(self.graph)
                except Exception:
                    pass
                self.graph = None
            try:
                error._unsloth_capture_cards = tuple(self.begun)
            except Exception:
                pass
            raise
        finally:
            hooks.send_to_device = original_send
            cls.pre_forward, cls.post_forward = original_pre, original_post
        return self.segments, out


_BACKEND = _Cuda


def _static_layer_types():
    try:
        from transformers import cache_utils
    except Exception:
        return (), ()
    from ._kv_cache import GrowableLayer

    full = tuple(
        t
        for t in (
            getattr(cache_utils, "StaticLayer", None),
            GrowableLayer,
            getattr(cache_utils, "StaticCompressedLayer", None),
        )
        if isinstance(t, type)
    )
    sliding = tuple(
        t
        for t in (
            getattr(cache_utils, name, None)
            for name in ("StaticSlidingWindowLayer", "SlidingWindowLayer", "ChunkedSlidingLayer")
        )
        if isinstance(t, type)
    )
    return full, sliding


_FULL_LAYERS, _SLIDING_LAYERS = _static_layer_types()
_COMPRESSED_LAYER = next((t for t in _FULL_LAYERS if t.__name__ == "StaticCompressedLayer"), None)


def _slot_ring_types():
    """transformers' own ring buffer windows (device counter, position p in slot p % window): a one-token step runs
    the same device work whether the window is filling, full or wrapping, and rerunning it rewrites the same slot."""
    out = []
    for cls in _SLIDING_LAYERS:
        try:
            names = cls.__init__.__code__.co_names
            source = inspect.getsource(cls.__dict__["update"])
        except Exception:
            continue
        if "slots" in names and "self.cumulative_length.add_(" in source and ".roll(" not in source:
            out.append(cls)
    return tuple(out)


_SLOT_RING_LAYERS = _slot_ring_types()


def _linear_layer_types():
    # Exact types: LinearAttentionAndFullAttentionLayer has a dynamic KV part.
    try:
        from transformers import cache_utils
    except Exception:
        return ()
    return tuple(
        t for t in (getattr(cache_utils, "LinearAttentionLayer", None),) if isinstance(t, type)
    )


_LINEAR_LAYERS = _linear_layer_types()


def _dummy_layer_types():
    # transformers 5.x: a layer that holds no cache (Gemma 3n's shared-KV consumers read their producer's rows).
    try:
        from transformers import cache_utils
    except Exception:
        return ()
    return tuple(t for t in (getattr(cache_utils, "DummyLayer", None),) if isinstance(t, type))


_DUMMY_LAYERS = _dummy_layer_types()


def _linear_states(layer):
    """Fixed-shape conv + recurrent states, updated in place, so a replay addresses them like KV rows."""
    out = []
    for name in ("conv_states", "recurrent_states"):
        states = getattr(layer, name, None)
        if isinstance(states, torch.Tensor):
            out.append(states)
        elif isinstance(states, dict):
            out.extend(states[i] for i in sorted(states) if isinstance(states[i], torch.Tensor))
        elif isinstance(states, (list, tuple)):
            out.extend(t for t in states if isinstance(t, torch.Tensor))
    return out


def _compressed_states(layer):
    """Compressed streams + tails at fixed addresses; tails advance per step (not idempotent)."""
    out = []
    for name in ("compressed_states", "compression_tails"):
        streams = layer.__dict__.get(name)
        if isinstance(streams, dict):
            out.extend(streams[k] for k in sorted(streams) if isinstance(streams[k], torch.Tensor))
    return out


def _attention_layers(cache):
    return [
        layer
        for layer in cache.layers
        if type(layer) not in _LINEAR_LAYERS and type(layer) not in _DUMMY_LAYERS
    ]


def wanted(model):
    """Whether this generate() call routes its decode steps through decode_step()."""
    if torch.compiler.is_compiling():
        return False
    if os.environ.get("UNSLOTH_DECODE_GENERIC_GRAPHS", "1") == "0" or not G.enabled():
        return False
    if not _BACKEND.available():  # NVIDIA CUDA only (the backend refuses HIP)
        return False
    if not _FULL_LAYERS:
        return False
    device = getattr(model, "device", None)
    if getattr(device, "type", None) != _BACKEND.device_type:
        return False
    if (
        G.ENABLED is None
        and os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS", "") != "1"
        and G._fma_gguf_experts(model)
    ):
        return False
    return _plain_forward(model)


class _Shape:
    """Stands in for decoder_input_ids where only the shape is read."""

    def __init__(self, shape):
        self.shape = shape


_ENCODER_INPUTS = ("input_ids", "inputs", "inputs_embeds", "input_features", "input_values")


def _encoder_decoder(model):
    return bool(getattr(getattr(model, "config", None), "is_encoder_decoder", False))


def _decoder_prompt(kwargs):
    """Decoder prompt length of an encoder-decoder call: its decoder_input_ids, else the start token."""
    ids = kwargs.get("decoder_input_ids")
    if isinstance(ids, torch.Tensor) and ids.dim() >= 2:
        return int(ids.shape[1])
    return 1


def _plan_len(model, args, kwargs):
    """Prompt + new tokens this call can reach (0 if unknown); encoder input is not counted."""
    try:
        from .llama import _generation_plan_len
        if _encoder_decoder(model):
            decoder = {k: v for k, v in kwargs.items() if k not in _ENCODER_INPUTS}
            decoder["input_ids"] = _Shape((1, _decoder_prompt(kwargs)))
            return int(_generation_plan_len(model, (), decoder) or 0)
        return int(_generation_plan_len(model, args, kwargs) or 0)
    except Exception:
        return 0


def plan(model, args, kwargs, input_ids):
    """Picks graph or eager once per generate() call, on by default; eager when graphs are unwanted
    (wanted()), batch is over MAX_BSZ, too few steps to repay a capture (unless a kept graph
    replays), or too little free memory for the graph pool; a kept graph or cache this call
    cannot reuse is dropped."""
    state = model.__dict__.get(_ATTR)
    if not wanted(model):
        if state is not None:
            state.clear()
        PLANS["not wanted"] += 1
        return "eager"
    try:
        if _encoder_decoder(model):
            prompt = _decoder_prompt(kwargs)
        else:
            prompt = int(input_ids.shape[1]) if input_ids.dim() >= 2 else 0
        bsz = G.decode_batch(
            int(input_ids.shape[0]), kwargs, getattr(model, "generation_config", None)
        )
    except Exception:
        PLANS["unknown shape"] += 1
        return "eager"
    max_len = _plan_len(model, args, kwargs)
    kept = (
        state is not None
        and state.kept is not None
        and state.kept_bsz == bsz
        and bool(state.graphs)
    )
    if kept and max_len:
        # transformers sizes the cache prompt + new tokens - 1 (the last token is never written back).
        length = _kept_len(state)
        # transformers 5.x grows every later call's cache to the longest one so far (_previous_max_cache_length):
        # this call gets a cache of that size whether or not the kept one is reused, so compare against it.
        need = max_len - 1
        previous = getattr(model, "_previous_max_cache_length", -1)
        if type(previous) is int:
            need = max(need, previous)
        if KV.is_growable(state.kept):
            length = KV.capacity(state.kept)
            kept = length is not None and length <= _bucket_budget(max_len - 1, need)
        else:
            kept = length is not None and need <= length <= _KEEP_MAX_RATIO * max(need, 1)
    if state is not None and state.kept is not None and not kept:
        state.clear()
    if bsz > MAX_BSZ:
        PLANS["batch over max"] += 1
        return "eager"
    if max_len:
        left = max_len - prompt - 1
        # Step 1 is eager + capture, step 2 a validated replay: fewer steps cannot win back a capture.
        if left < 2 or (left < G.CAPTURE_MIN_STEPS and not kept):
            PLANS["short call"] += 1
            return "eager"
    if not kept:
        try:
            # A model split over cards needs room for its graph pool on every card it runs on.
            devices = [input_ids.device] + [
                torch.device(_BACKEND.device_type, d)
                for d in sorted(set((getattr(model, "hf_device_map", None) or {}).values()))
                if type(d) is int and d != input_ids.device.index
            ]
            free = min(_BACKEND.free_bytes(d) for d in devices)
        except Exception:
            free = None
        if free is not None and free < _FREE_MARGIN_BYTES:
            PLANS["low free memory"] += 1
            return "eager"
    PLANS["graph kept" if kept else "graph"] += 1
    return "graph"


def would_replay(model, args, kwargs, input_ids):
    """Whether plan() would pick graphs once the call decodes over a static cache; keeps no state, drops nothing."""
    if not wanted(model):
        return False
    try:
        prompt = _decoder_prompt(kwargs) if _encoder_decoder(model) else int(input_ids.shape[1])
        rows = G.decode_batch(
            int(input_ids.shape[0]), kwargs, getattr(model, "generation_config", None)
        )
    except Exception:
        return False
    max_len = _plan_len(model, args, kwargs)
    return rows <= MAX_BSZ and bool(max_len) and max_len - prompt - 1 >= G.CAPTURE_MIN_STEPS


def ineligible(model):
    """Dynamic cache or compiled decode runs eager and drops any kept graph."""
    state = model.__dict__.get(_ATTR)
    if state is not None and state.kept is not None:
        state.clear()
    PLANS["ineligible"] += 1
    return "eager"


def replayable(kwargs):
    """A failed graphed call can be redone eagerly only when no caller object holds its partial state."""
    return not (
        kwargs.get("streamer", None) is not None
        or get_cache_kwarg(kwargs) is not None
        or not all(
            getattr(c, "_unsloth_restartable", False)
            for c in (kwargs.get("stopping_criteria", None) or ())
        )
        or kwargs.get("logits_processor", None)
    )


def rng_state(device):
    """Host + this CUDA device's RNG state, so an eager redo samples as the failed attempt started."""
    try:
        cuda = torch.cuda.get_rng_state(device) if getattr(device, "type", None) == "cuda" else None
    except Exception:
        cuda = None
    return torch.get_rng_state(), cuda, device


def set_rng_state(saved):
    host, cuda, device = saved
    torch.set_rng_state(host)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


def redoable(model, kwargs, graphed):
    """An out-of-memory call is redone eagerly when graphed, or eager with int8 GGUF LoRA codes kept to free."""
    return replayable(kwargs) and (graphed or G._holds_gguf_int8_codes(model))


def redo_eagerly(model, graphed = True):
    """After an out-of-memory call: free graphs, kept cache, int8 GGUF LoRA codes and allocator blocks."""
    global EAGER_REDOS, _OOM_WARNED
    release(model)
    model.__dict__.pop("_unsloth_generic_call_cache", None)
    try:
        from .gguf_packed import drop_gguf_int8_codes
        drop_gguf_int8_codes(model, force = True)
    except ImportError:
        pass
    try:
        G._empty_cache()
    except Exception:
        pass
    EAGER_REDOS += 1
    if graphed and not _OOM_WARNED:
        _OOM_WARNED = True
        import warnings
        warnings.warn(
            "Unsloth: generate() ran out of GPU memory with CUDA-graph decode; freed the decode graphs "
            "and decoded this call eagerly (UNSLOTH_DECODE_CUDA_GRAPHS=0 always decodes eagerly).",
            stacklevel = 3,
        )


def _plain_forward(model):
    """No instance forward; the class forward bound on the instance, bare or under functools.wraps
    wrappers (accelerate's mixed-precision autocast / fp32-output wrappers, which eager decode runs too);
    Unsloth's GRPO hidden-states wrapper, which passes straight through while generating; or accelerate's
    device hook of a model on one device (a bitsandbytes model placed on a card other than cuda:0 gets
    one): its input / output moves are no-ops there, and the eager step runs the same hook. Offloading
    hooks and device maps over several devices stay eager."""
    forward = model.__dict__.get("forward")
    if forward is None:
        return True
    if isinstance(forward, functools.partial) and "_hf_hook" in model.__dict__:
        # accelerate's add_hook_to_module: forward = partial(new_forward, model), original in _old_forward.
        if not (forward.args and forward.args[0] is model and not forward.keywords):
            return False
        if not _single_device_hook(model):
            return False
        old = model.__dict__.get("_old_forward")
        return old is not None and _plain_bound(model, old)
    if hasattr(model, "_hf_hook"):
        return False
    return _plain_bound(model, forward)


def _plain_bound(model, forward):
    func = getattr(forward, "__func__", forward)
    if getattr(func, "_unsloth_grpo_hidden_states_forward_wrapped", False):
        return True
    if getattr(forward, "__self__", None) is not model:
        return False
    target = getattr(type(model), "forward", None)
    for _ in range(4):
        if func is target:
            return True
        func = getattr(func, "__wrapped__", None)
        if func is None:
            return False
    return False


def _single_device_hook(model):
    """AlignDevicesHook(s) moving tensors to the model's device; no offload or weights map."""
    try:
        from accelerate.hooks import AlignDevicesHook, SequentialHook
    except Exception:
        return False
    hook = model.__dict__.get("_hf_hook")
    hooks = list(hook.hooks) if isinstance(hook, SequentialHook) else [hook]
    device = getattr(model, "device", None)
    for h in hooks:
        if type(h) is not AlignDevicesHook:
            return False
        if h.offload or getattr(h, "offload_buffers", False) or h.weights_map is not None:
            return False
        target = h.execution_device
        if target is None:
            continue
        try:
            # accelerate names GPUs by index; torch.device(int) raises on a CPU-only torch.
            if type(target) is int:
                target = torch.device(_BACKEND.device_type, target)
            target = torch.device(target)
        except Exception:
            return False
        if not isinstance(device, torch.device) or target.type != device.type:
            return False
        same = (target.index if target.index is not None else 0) == (
            device.index if device.index is not None else 0
        )
        if not same and not _split_entry_card(model, target):
            return False
    return True


def _split_entry_card(model, target):
    """Inputs go to the first block's card, not necessarily model.device; each card is its own."""
    if not _multidevice_enabled():
        return False
    devices = _param_devices(model)
    return len(devices) > 1 and _device_index(target) in {
        _device_index(d) for d in devices if d.type == target.type
    }


def _claimed_stream(index):
    """A capture stream no live graph holds, claimed for as long as the stream object lives."""
    claim = G.StreamClaim()
    stream = G.capture_stream(claim, index)
    stream._unsloth_claim = claim
    return stream


class _Entry:
    __slots__ = ("graph", "leaves", "outputs", "validated", "claim")

    def __init__(
        self,
        graph,
        leaves,
        outputs,
        validated,
        claim = None,
    ):
        self.graph = graph
        self.leaves = leaves
        self.outputs = outputs
        self.validated = validated
        # Its capture streams (their claims): dropping this graph frees only their cuBLAS workspaces.
        self.claim = claim


class _State:
    def __init__(self):
        self.graphs = collections.OrderedDict()
        self.pool = None
        self.others = ()
        self.experts = None
        self.mempools = {}
        self.side = {}
        self.fp_reason = None
        self.stream = None
        self.fingerprint = None
        self.optimizer_steps = -1
        self.recheck = True
        self.cache_sig = None
        # Keys refused for the process (host sync in capture, host state, validation mismatch).
        self.refused = {}
        # Non-OOM capture failures repeat per key: unlike `refused`, they outlive invalidate().
        self.capture_failed = {}
        self.call_eager = None
        self.validated = set()
        self.moved = None
        self.key_captures = collections.Counter()
        self.step = 0
        self.forwards = 0
        self.capture_errors = []
        self.check = _new_check()
        self.captures = 0
        self.replays = 0
        self.validations = 0
        self.eager_steps = 0
        self.refusals = collections.Counter()
        # keep(): the StaticCache the kept graphs address, its batch, and the training-forward hook.
        self.kept = None
        self.kept_bsz = None
        # The max_cache_len the kept cache was built for (5.x), else None (its full layers' length is used).
        self.kept_len = None
        self.hook = None
        self.owner = None
        # K._OPTIMIZER_STEPS when training last took the decode memory back (G.keep_for_training).
        self.released_at = None
        self.kept_calls = 0
        self.active = False
        self.unreplayed = 0
        self.call_stop = None
        self.ring_layers = []
        self.ring_mask_ok = True

    def clear(self):
        self.graphs.clear()
        self.cache_sig = None
        # A pool whose graphs are all freed is released by the allocator: never reuse its handle.
        self.pool = None
        self.mempools = {}
        self.drop_kept()

    def invalidate(self):
        """Weights / adapters / quant state changed: graphs and every per-key decision go."""
        self.clear()
        self.fingerprint = None
        self.validated.clear()
        self.refused.clear()

    def drop_kept(self):
        """Forget the kept cache (and free it when the model still holds it for the next call)."""
        kept, self.kept, self.kept_bsz, self.kept_len = self.kept, None, None, None
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        owner = self.owner() if self.owner is not None else None
        # Inside a call the cache is that call's (transformers holds it): only forget it.
        if (
            not self.active
            and kept is not None
            and owner is not None
            and owner.__dict__.get("_cache") is kept
        ):
            del owner.__dict__["_cache"]


def _state(model):
    state = model.__dict__.get(_ATTR)
    if state is None:
        state = model.__dict__[_ATTR] = _State()
        state.owner = weakref.ref(model)
    return state


def begin(
    model,
    caller_mask = None,
    attentions = False,
):
    """Start of a generate() call: the first graph step re-checks the fingerprint. Ring windows need
    `caller_mask` (generate()'s attention_mask) None or 2D, and no returned attention weights (their key
    axis would be in ring slot order)."""
    state = _state(model)
    state.recheck = True
    state.forwards = 0
    state.moved = None
    state.key_captures.clear()
    state.step = 0
    state.check = _new_check()
    state.active = True
    state.unreplayed = 0
    state.call_stop = None
    state.call_eager = None
    _unrotate_layers(state)
    state.ring_mask_ok = not attentions and (
        caller_mask is None or (isinstance(caller_mask, torch.Tensor) and caller_mask.dim() == 2)
    )
    _ring_scope(True)
    if state.hook is not None:
        # Only needed between calls: no per-step hook while this call decodes.
        state.hook.remove()
        state.hook = None
    if len(state.refused) + len(state.validated) > _MAX_KEYS:
        state.refused.clear()
        state.validated.clear()
    if len(state.capture_failed) > _MAX_KEYS:
        state.capture_failed.clear()


def end(model, keep = False):
    """Frees graphs and cache unless keep; kept for the same batch's next call until training."""
    state = model.__dict__.get(_ATTR)
    if state is None:
        return
    state.active = False
    try:
        _unrotate_layers(state)
    finally:
        _ring_scope(False)
    cache = model.__dict__.pop("_unsloth_generic_call_cache", None)
    length = model.__dict__.pop("_unsloth_generic_call_len", None)
    if (
        not keep
        or not state.graphs
        or cache is None
        or state.cache_sig is None
        or state.cache_sig[0] != id(cache)
        or _holds_compressed_streams(cache)
    ):
        state.clear()
        return
    state.kept, state.kept_bsz, state.kept_len = cache, _cache_batch(cache), length
    state.kept_calls += 1
    if state.hook is None:
        state.hook = model.register_forward_pre_hook(_release_if_training)


def _holds_compressed_streams(cache):
    """Qwen4's indexer streams: a kept cache's prefill takes the allocated-stream branch, which recompiles the
    compiled attention (seconds) on the next call; capturing again costs a few ms per call instead."""
    try:
        layers = _self_attention_cache(cache).layers
    except Exception:
        return False
    return any(_compressed_states(layer) for layer in layers)


def _release_if_training(module, args):
    # Training can resume without for_training() (sampling in a trainer callback): free the kept graph and cache.
    # Not while Dynamo traces a compiled training forward (removing this hook there is a graph break, an error
    # under fullgraph): the next generate() re-checks the fingerprint, and for_training() releases as before.
    if torch.compiler.is_compiling():
        return
    if module.training and torch.is_grad_enabled():
        if not G.release_for_training(module):
            # Kept for training (G.keep_for_training): decided once, not per training forward.
            state = module.__dict__.get(_ATTR)
            if state is not None and state.hook is not None:
                state.hook.remove()
                state.hook = None


def _cache_batch(cache):
    """Rows of a StaticCache (4.x: max_batch_size; 5.x layers only carry their tensors)."""
    try:
        for layer in cache.layers:
            tensors = (
                [getattr(layer, "keys", None)]
                if type(layer) not in _LINEAR_LAYERS
                else _linear_states(layer)
            )
            for t in tensors:
                if isinstance(t, torch.Tensor) and t.dim() >= 1:
                    return int(t.shape[0])
    except Exception:
        pass
    try:
        return int(cache.max_batch_size)
    except Exception:
        return None


def _kept_len(state):
    # Sliding layers are capped at their window, so only the length the cache was built for says what it holds.
    return state.kept_len if state.kept_len is not None else _cache_len(state.kept)


def _cache_len(cache):
    """Slots of a StaticCache's full layers (sliding layers are shorter; 5.x has no cache-level length)."""
    try:
        return max(int(layer.max_cache_len) for layer in _attention_layers(cache))
    except Exception:
        return None


def kept_cache(model):
    state = model.__dict__.get(_ATTR)
    return state.kept if state is not None else None


def keepable(model, kwargs, output):
    """Whether this inference-mode call's graphs and StaticCache may stay for the next call: not when the
    caller passed or got back the cache (a later call would overwrite it), nor in training mode."""
    if os.environ.get("UNSLOTH_DECODE_GENERIC_GRAPHS_KEEP", "1") == "0":
        return False
    if getattr(model, "training", False) or get_cache_kwarg(kwargs) is not None:
        return False
    if output_cache(output) is not None:
        return False
    # The next call re-encodes into a new cross-attention cache (reuse_kept_cache never hands one back).
    if _encoder_decoder(model):
        return False
    return True


def release(model):
    for module in model.modules():
        state = module.__dict__.get(_ATTR)
        if state is not None:
            state.invalidate()


def _bucket_budget(need, limit):
    # 2x the need, never below the smallest fresh-cache bucket, else short calls re-capture.
    return max(_KEEP_MAX_RATIO * max(need, 1), KV.bucket(max(need, 1), max(limit, need, 1)))


def _kept_compatible(
    state,
    batch_size,
    max_cache_len,
    offloading,
    need = None,
):
    kept = state.kept
    if kept is None:
        return False
    if KV.is_growable(kept):
        length = KV.capacity(kept)
        # A growable bucket is judged against this call's need, not transformers' longest-ever limit.
        need = max_cache_len if need is None else need
        fits = (
            length is not None
            and length <= _bucket_budget(int(need), int(max_cache_len))
            and not KV.short_layers(kept, max_cache_len)
        )
    else:
        length = _kept_len(state)
        fits = length is not None and max_cache_len <= length <= _KEEP_MAX_RATIO * max(
            int(max_cache_len), 1
        )
    return (
        fits
        and state.kept_bsz == batch_size
        and bool(getattr(kept, "offloading", False)) == bool(offloading)
    )


def _reserve_step(
    cache,
    input_ids,
    bound,
    call = None,
):
    """Grows a growable cache to fit this step; call counts cache tokens not in input_ids."""
    call = {} if call is None else call
    # Dim 1 is the sequence: CSM's input_ids are (batch, frames, codebooks), shape[-1] the 33 codebooks.
    total = (
        input_ids.shape[1] if isinstance(input_ids, torch.Tensor) and input_ids.dim() >= 2 else 0
    )
    embeds = bound.get("inputs_embeds")
    q = bound.get("next_sequence_length")
    if type(q) is not int:
        position = bound.get("cache_position")
        q = (
            int(position.shape[0])
            if isinstance(position, torch.Tensor) and position.dim() == 1
            else None
        )
    written = KV.written(cache)
    if q is None and written == 0:
        q = total
    if "prefix" not in call:
        prefix = 0
        if isinstance(embeds, torch.Tensor) and embeds.dim() >= 3 and total == 0:
            total = q = prefix = embeds.shape[1]
        elif written > 0 and q is not None and q == total:
            # A cache passed back with only the new tokens: its prefix stays in the cache, not in input_ids.
            prefix = written
            total += prefix
        call["prefix"] = prefix
    elif total > 0:
        total += call["prefix"]
    mask = bound.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.dim() == 2 and total > 0:
        total = max(total, mask.shape[-1])
    if total <= 0 or q is None or q > total:
        KV.reserve(cache, max(total, written + 1))
        return
    KV.reserve(cache, total, written = total - q)


class reuse_kept_cache:
    """One graphed generate() call: transformers builds this call's StaticCache, unless a compatible kept
    one exists, which is reset and handed back (same tensors, so the kept graphs replay). 5.x builds a new
    cache per call in _prepare_static_cache; 4.x reuses model._cache, which _clear_generation_caches keeps
    while it is the kept cache. The cache the call ends up with is recorded for end(keep=True)."""

    def __init__(self, model):
        self.model = model
        self.prepare = None
        self.get_cache = None
        self.prepare_inputs = None
        self.prepare_inputs_saved = None
        self.prepare_signature = None
        self.reserve_call = {}

    def _prepare_inputs(self, input_ids, *args, **kwargs):
        # Grow eagerly before the (possibly compiled) mask is built; re-sync host counters from generate's lengths.
        try:
            bound = self.prepare_signature.bind_partial(input_ids, *args, **kwargs).arguments
        except (TypeError, ValueError, AttributeError):
            bound = dict(kwargs)
        extra = bound.get("kwargs")
        if isinstance(extra, dict):
            bound = {**extra, **bound}
        cache = get_cache_kwarg(bound)
        if KV.is_growable(cache):
            _reserve_step(cache, input_ids, bound, self.reserve_call)
        return self.prepare_inputs(input_ids, *args, **kwargs)

    def _prepare(self, *args, **kwargs):
        model = self.model
        state = _state(model)
        names = ("cache_implementation", "batch_size", "max_cache_len")
        values = dict(zip(names, args))
        values.update({k: v for k, v in kwargs.items() if k in names})
        cache_implementation = values.get("cache_implementation", "static")
        batch_size, max_cache_len = values.get("batch_size"), values.get("max_cache_len")
        prefill_chunk = kwargs.get("prefill_chunk_size", args[3] if len(args) > 3 else None)
        effective = max_cache_len
        previous = getattr(model, "_previous_max_cache_length", -1)
        if type(effective) is int and type(previous) is int:
            effective = max(effective, previous)
        if (
            type(batch_size) is int
            and type(effective) is int
            and prefill_chunk is None
            and not getattr(model.config, "is_encoder_decoder", False)
            and _kept_compatible(
                state,
                batch_size,
                effective,
                "offloaded" in str(cache_implementation),
                need = max_cache_len,
            )
        ):
            cache = state.kept
            cache.reset()
            KV.raise_limit(cache, effective)
            PLANS["reused kept cache"] += 1
        else:
            if state.kept is not None:
                state.clear()
            cache = self.prepare(*args, **kwargs)
            if (
                KV.enabled()
                and not getattr(model.config, "is_encoder_decoder", False)
                and KV.supports(model)
            ):
                KV.make_growable(cache)
        model.__dict__["_unsloth_generic_call_cache"] = cache
        if type(effective) is int:
            model.__dict__["_unsloth_generic_call_len"] = (
                effective if cache is not state.kept else _kept_len(state)
            )
        return cache

    def _get_cache(self, cache_implementation, batch_size, max_cache_len, *args, **kwargs):
        # transformers 4.x reuses model._cache unless too short, so a kept growable cache gets this call's limit first.
        model = self.model
        kept = model.__dict__.get("_cache")
        if (
            KV.is_growable(kept)
            and type(max_cache_len) is int
            and not KV.short_layers(kept, max_cache_len)
        ):
            # Sliding layers too short: keep the old limit so transformers builds a new cache.
            KV.raise_limit(kept, max_cache_len)
        cache = self.get_cache(cache_implementation, batch_size, max_cache_len, *args, **kwargs)
        if (
            cache is not kept
            and not getattr(model.config, "is_encoder_decoder", False)
            and KV.supports(model)
        ):
            KV.make_growable(cache)
        return cache

    def __enter__(self):
        model = self.model
        self.reserve_call = {}
        self.get_cache = None
        self.prepare_inputs = None
        self.prepare_inputs_saved = None
        prepare = getattr(model, "prepare_inputs_for_generation", None)
        if KV.enabled() and prepare is not None:
            self.prepare_inputs = prepare
            self.prepare_inputs_saved = (
                "prepare_inputs_for_generation" in model.__dict__,
                model.__dict__.get("prepare_inputs_for_generation"),
            )
            try:
                self.prepare_signature = inspect.signature(prepare)
            except (TypeError, ValueError):
                self.prepare_signature = None
            hook = self._prepare_inputs
            # wraps(): generate and Unsloth read the signature (inspect follows __wrapped__).
            model.prepare_inputs_for_generation = functools.wraps(prepare)(
                lambda *args, **kwargs: hook(*args, **kwargs)
            )
        if "_prepare_static_cache" in model.__dict__ or not hasattr(model, "_prepare_static_cache"):
            # 4.x (or a wrapper owns the hook): the call's cache is model._cache, read in end().
            self.prepare = None
            if (
                KV.enabled()
                and "_prepare_static_cache" not in model.__dict__
                and "_get_cache" not in model.__dict__
                and hasattr(model, "_get_cache")
            ):
                self.get_cache = model._get_cache
                model._get_cache = self._get_cache
            return self
        self.prepare = model._prepare_static_cache
        model._prepare_static_cache = self._prepare
        return self

    def __exit__(self, *exc):
        model = self.model
        if self.prepare_inputs is not None:
            had, previous = self.prepare_inputs_saved
            if had:
                model.__dict__["prepare_inputs_for_generation"] = previous
            else:
                model.__dict__.pop("prepare_inputs_for_generation", None)
            self.prepare_inputs = self.prepare_inputs_saved = None
        if self.get_cache is not None:
            del model._get_cache
            self.get_cache = None
        if self.prepare is not None:
            del model._prepare_static_cache
        elif "_unsloth_generic_call_cache" not in model.__dict__:
            cache = model.__dict__.get("_cache")
            if cache is not None:
                model.__dict__["_unsloth_generic_call_cache"] = cache
        return False


def stats(model):
    state = getattr(model, "__dict__", {}).get(_ATTR)
    if state is None:
        return {}
    return {
        "captures": state.captures,
        "replays": state.replays,
        "validations": state.validations,
        "eager_steps": state.eager_steps,
        "graphs": len(state.graphs),
        "refusals": dict(state.refusals),
        "refused_keys": len(state.refused),
        "max_captures_per_key": max(state.key_captures.values(), default = 0),
        "capture_errors": list(state.capture_errors),
        "check": dict(state.check),
        "other_devices": list(state.others),
    }


def _new_check():
    return {
        "steps": 0,
        "mismatches": 0,
        "first_mismatch_step": None,
        "max_abs_diff": 0.0,
        "max_kl": 0.0,
        "top1_disagree": 0,
    }


def _validate_all():
    return os.environ.get("UNSLOTH_DECODE_GENERIC_GRAPHS_VALIDATE_ALL", "0") == "1"


def _record_check(state, eager, replay, equal):
    """Accumulates how far the replay's first output (logits) is from the eager step's."""
    check = state.check
    check["steps"] += 1
    if not equal:
        check["mismatches"] += 1
        if check["first_mismatch_step"] is None:
            check["first_mismatch_step"] = state.step
    xs, ys = _tensors(eager, []), _tensors(replay, [])
    if not xs or not ys or not xs[0].is_floating_point() or xs[0].shape != ys[0].shape:
        return
    x, y = xs[0].float(), ys[0].float()
    check["max_abs_diff"] = max(check["max_abs_diff"], float((x - y).abs().max()))
    if x.dim() >= 2:
        p, q = torch.log_softmax(x, -1), torch.log_softmax(y, -1)
        kl = (p.exp() * (p - q)).sum(-1).max()
        check["max_kl"] = max(check["max_kl"], float(kl))
        check["top1_disagree"] += int((x.argmax(-1) != y.argmax(-1)).sum())


def _where(error):
    """file:line of the innermost frame outside torch that raised `error`."""
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if f"{os.sep}torch{os.sep}" not in frame.filename:
            return f"{os.path.basename(frame.filename)}:{frame.lineno} {frame.name}"
    return None


def _refusal(state, reason):
    state.refusals[reason] += 1
    state.eager_steps += 1
    return None


def _self_attention_cache(cache):
    """The cache a decode step writes: an encoder-decoder's self-attention half; cross-attention is read-only."""
    inner = getattr(cache, "self_attention_cache", None)
    if inner is not None and getattr(cache, "cross_attention_cache", None) is not None:
        return inner
    return cache


def _cross_attention_layers(cache):
    if _self_attention_cache(cache) is cache:
        return ()
    return tuple(getattr(cache.cross_attention_cache, "layers", None) or ())


def _cross_reason(cache):
    """None when an encoder-decoder cache's cross-attention half is a filled StaticCache on CUDA."""
    from transformers import StaticCache

    cross = cache.cross_attention_cache
    if not isinstance(cross, StaticCache):
        return f"cross-attention cache {type(cross).__name__}"
    layers = getattr(cross, "layers", None)
    updated = getattr(cache, "is_updated", None)
    # Each cross-attention layer reads is_updated on the host: all True after prefill, so no step writes it.
    if (
        not layers
        or type(updated) is not dict
        or len(updated) != len(layers)
        or not all(updated.values())
    ):
        return "cross-attention cache not filled"
    for layer in layers:
        keys = getattr(layer, "keys", None)
        if not getattr(layer, "is_initialized", False) or not isinstance(keys, torch.Tensor):
            return "uninitialized cross-attention layer"
        if keys.device.type != _BACKEND.device_type:
            return "cache not on CUDA"
    return None


def _cache_reason(cache):
    """None when every layer of `cache` is a static attention layer this path can replay."""
    if cache is None:
        return "no cache"
    try:
        from transformers import StaticCache
    except Exception:
        return "no StaticCache"
    if _self_attention_cache(cache) is not cache:
        reason = _cross_reason(cache)
        if reason is not None:
            return reason
        cache = _self_attention_cache(cache)
    if not isinstance(cache, StaticCache):
        return f"cache {type(cache).__name__}"
    if getattr(cache, "offloading", False):
        return "offloaded cache"
    layers = getattr(cache, "layers", None)
    if not layers:
        return "legacy cache"
    for layer in layers:
        kind = type(layer)
        if kind in _DUMMY_LAYERS:
            continue
        if kind in _LINEAR_LAYERS:
            reason = _linear_reason(layer)
            if reason is not None:
                return reason
            continue
        # Exact types: 5.x linear-attention / indexed layers subclass StaticLayer.
        if kind not in _FULL_LAYERS and kind not in _SLIDING_LAYERS:
            return f"layer {kind.__name__}"
        if getattr(layer, "record_past", False):
            return "compressed layer recording its past"
        keys = getattr(layer, "keys", None)
        if not getattr(layer, "is_initialized", False) or not isinstance(keys, torch.Tensor):
            return "uninitialized layer"
        if keys.device.type != _BACKEND.device_type:
            return "cache not on CUDA"
    return None


def _linear_reason(layer):
    # A layer recording its past (speculative decoding) grows conv states: not graphable.
    if getattr(layer, "record_past", False):
        return "linear layer recording its past"
    flags = getattr(layer, "has_previous_state", None)
    # Dict per state index (5.17+), else one bool plus is_*_initialized flags.
    if isinstance(flags, dict):
        # Only slots in use (unused stay False forever); a conv slot must have had its prefill.
        conv = getattr(layer, "is_conv_states_initialized", None)
        rec = getattr(layer, "is_recurrent_states_initialized", None)
        if isinstance(conv, dict) and isinstance(rec, dict):
            used = [i for i in flags if conv.get(i) or rec.get(i)]
            ready = bool(used) and all(flags[i] for i in used if conv.get(i))
        else:
            ready = bool(flags) and all(flags.values())
    else:
        ready = flags is True and all(
            getattr(layer, name, True)
            for name in ("is_conv_states_initialized", "is_recurrent_states_initialized")
        )
    states = _linear_states(layer)
    if not ready or not states:
        return "uninitialized layer"
    for t in states:
        if t.device.type != _BACKEND.device_type:
            return "cache not on CUDA"
    return None


def _host_counter(layer):
    for name in ("cumulative_length_int", "cumulative_length"):
        value = layer.__dict__.get(name)
        if type(value) is int:
            return value
    return None


def _window_reason(cache, q_len):
    # Filling a sliding window switches branch mid-call (eager); before and after, every one-token
    # step runs the same device work; _window_state keys each layer's branch for replay
    for layer in cache.layers:
        if type(layer) in _SLIDING_LAYERS:
            if type(layer) in _SLOT_RING_LAYERS:
                if q_len != 1:
                    return "sliding ring takes one token"
                continue
            count = _host_counter(layer)
            if count is None:
                return "sliding layer without host counter"
            if count < layer.max_cache_len < count + q_len:
                return "sliding window filling"
    return None


def _window_fills(cache, q_len):
    """Fills a sliding window: never capture it, it records the rolling branch after warm-up."""
    for layer in cache.layers:
        if type(layer) in _SLIDING_LAYERS:
            count = _host_counter(layer)
            if count is not None and count < layer.max_cache_len <= count + q_len:
                return True
    return False


def _window_state(cache):
    """Per sliding layer: "slots" (transformers' ring), "ring" (_ring_update), True if full (rolls), False while filling."""
    return tuple(
        "slots"
        if type(layer) in _SLOT_RING_LAYERS
        else "ring"
        if _ring_on(layer, _host_counter(layer))
        else _host_counter(layer) >= layer.max_cache_len
        for layer in cache.layers
        if type(layer) in _SLIDING_LAYERS
    )


# transformers 5.x rolls a full static sliding window by one slot per one-token step and indexes the last slot
# with `torch.tensor([-1], device=...)`: a host-to-device copy a CUDA graph capture refuses. While a step is
# warmed up and recorded, that branch runs the same ops on an index tensor made outside the capture.
_ROLL_INDEX = {}


def _roll_index(device):
    index = _ROLL_INDEX.get(device)
    if index is None:
        if _BACKEND.capturing():
            return None
        with G._no_inference_tensors():
            index = _ROLL_INDEX[device] = torch.tensor([-1], dtype = int, device = device)
    return index


def _rolling_update_classes():
    """(class, host counter) of the static sliding layers (5.x StaticSlidingWindowLayer, 4.57 SlidingWindowLayer)
    whose one-token full-window update builds its roll index on the host."""
    try:
        import inspect
        from transformers import cache_utils
    except Exception:
        return ()
    out = []
    for cls in _SLIDING_LAYERS:
        try:
            source = inspect.getsource(cls.__dict__["update"])
        except Exception:
            continue
        counter = next(
            (c for c in ("cumulative_length_int", "cumulative_length") if f"self.{c} +=" in source),
            None,
        )
        needed = ("roll(-1, dims=-2)", "torch.tensor([-1], dtype=int", "self.keys.copy_(new_keys)")
        if counter is not None and all(n in source for n in needed):
            out.append((cls, counter))
    return tuple(out)


_ROLLING_CLASSES = []


def _graphable_update(original, counter):
    def update(self, key_states, value_states, *args, **kwargs):
        count = self.__dict__.get(counter)
        if (
            getattr(self, "is_initialized", False)
            and key_states.shape[-2] == 1
            and type(count) is int
            and count >= self.max_cache_len
        ):
            index = _roll_index(self.keys.device)
            if index is not None:
                # transformers' one-token full-window branch, op for op.
                self.__dict__[counter] = count + 1
                new_keys = self.keys.roll(-1, dims = -2)
                new_values = self.values.roll(-1, dims = -2)
                new_keys[:, :, index] = key_states
                new_values[:, :, index] = value_states
                self.keys.copy_(new_keys)
                self.values.copy_(new_values)
                return self.keys, self.values
        return original(self, key_states, value_states, *args, **kwargs)

    update._unsloth_graphable_roll = True
    return update


def _rolling_classes():
    if not _ROLLING_CLASSES:
        _ROLLING_CLASSES.append(_rolling_update_classes())
    return _ROLLING_CLASSES[0]


@contextlib.contextmanager
def _graphable_rolls():
    patched = []
    try:
        for cls, counter in _rolling_classes():
            original = cls.__dict__.get("update")
            if original is None or getattr(original, "_unsloth_graphable_roll", False):
                continue
            cls.update = _graphable_update(original, counter)
            patched.append((cls, original))
        yield
    finally:
        for cls, original in reversed(patched):
            cls.update = original


# A full static sliding window as a ring: a one-token step writes over the oldest slot at a device index (O(1)
# rows) instead of transformers' full-window roll + copy back. Order-free: keys are cached after RoPE and, from
# _RING_FROM = prompt length + window on, the mask admits every slot (prompt padding is the only masked position).
# Not for chunked attention. Other steps and end() restore position order, so readers see an ordered cache.
_RING_FROM = "_unsloth_ring_from"
_RING = "_unsloth_ring"
_RING_LOCK = threading.Lock()
_RING_PATCHED = []
_RING_USERS = [0]


def _ring_wanted():
    return os.environ.get("UNSLOTH_DECODE_SLIDING_RING", "1") != "0"


def _ring_on(layer, count):
    start = layer.__dict__.get(_RING_FROM)
    return type(start) is int and type(count) is int and count >= start


def _unrotate(layer):
    """Back to position order (slot 0 oldest), ring index 0; device ops only."""
    ring = layer.__dict__.get(_RING)
    if not isinstance(ring, torch.Tensor):
        return
    for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
        if isinstance(t, torch.Tensor) and t.dim() == 4:
            size = t.shape[-2]
            order = torch.remainder(torch.arange(size, device = t.device) + ring, size)
            t.copy_(t.index_select(-2, order))
    ring.zero_()


def _unrotate_layers(state):
    layers, state.ring_layers = state.ring_layers, []
    if not layers:
        return
    # end() runs after generate()'s inference mode exits; its cache tensors are inference tensors.
    with torch.inference_mode():
        for layer in layers:
            start = layer.__dict__.pop(_RING_FROM, None)
            layer.__dict__.pop("update", None)
            count = _host_counter(layer)
            # No ring write ran (short or early-stopped call): slots already in order, index 0.
            if type(start) is int and type(count) is int and count <= start:
                continue
            _unrotate(layer)


def _ring_starts(cache):
    for layer in cache.layers:
        count = _host_counter(layer) if type(layer) in _SLIDING_LAYERS else None
        if type(count) is int and not _ring_on(layer, count) and _ring_on(layer, count + 1):
            return True
    return False


def _class_update(self, *args, **kwargs):
    return type(self).update(self, *args, **kwargs)


def _ring_update(original, counter):
    graphable = _graphable_update(original, counter)

    def update(self, key_states, value_states, *args, **kwargs):
        count = self.__dict__.get(counter)
        ring = self.__dict__.get(_RING)
        if isinstance(ring, torch.Tensor) and _ring_on(self, count):
            if key_states.shape[-2] == 1 and getattr(self, "is_initialized", False):
                self.__dict__[counter] = count + 1
                self.keys.index_copy_(2, ring, key_states)
                self.values.index_copy_(2, ring, value_states)
                ring.add_(1).remainder_(self.max_cache_len)
                return self.keys, self.values
            _unrotate(self)
        return graphable(self, key_states, value_states, *args, **kwargs)

    update._unsloth_graphable_roll = True
    update._unsloth_ring = True
    return update


def _settle_zoo_static_classes():
    """zoo's fused gpt-oss cache writer never decides while a graph wrapper is patched in: let it decide first."""
    fused = sys.modules.get("unsloth_zoo.gpt_oss_decode_fused")
    if fused is None or getattr(fused, "_STATIC_CLASSES", ()) is not None:
        return
    try:
        fused._static_classes()
    except Exception:
        pass


def _ring_scope(enter):
    """Rolling sliding classes take _ring_update while any generate() is in its graph scope."""
    with _RING_LOCK:
        if enter:
            _RING_USERS[0] += 1
            if _RING_USERS[0] > 1 or not _ring_wanted():
                return
            _settle_zoo_static_classes()
            for cls, counter in _rolling_classes():
                original = cls.__dict__.get("update")
                if original is None or getattr(original, "_unsloth_graphable_roll", False):
                    continue
                cls.update = _ring_update(original, counter)
                _RING_PATCHED.append((cls, original))
            return
        _RING_USERS[0] = max(_RING_USERS[0] - 1, 0)
        if _RING_USERS[0] == 0:
            while _RING_PATCHED:
                cls, original = _RING_PATCHED.pop()
                cls.update = original


def _ring_model_ok(model):
    config = getattr(model, "config", None)
    if config is None:
        return False
    try:
        config = config.get_text_config()
    except Exception:
        pass
    if getattr(config, "attention_chunk_size", None) is not None:
        return False
    return "chunked_attention" not in (getattr(config, "layer_types", None) or ())


def _enable_ring(state, model, cache):
    """First decode step of a call: rolling sliding layers become rings past prompt + window."""
    if not _RING_PATCHED or not state.ring_mask_ok or not _ring_model_ok(model):
        return
    patched = {cls for cls, _ in _RING_PATCHED}
    for layer in cache.layers:
        if type(layer) not in patched or not getattr(layer, "is_initialized", False):
            continue
        count = _host_counter(layer)
        keys = getattr(layer, "keys", None)
        if count is None or not isinstance(keys, torch.Tensor) or keys.dim() != 4:
            continue
        ring = layer.__dict__.get(_RING)
        if not isinstance(ring, torch.Tensor) or ring.device != keys.device:
            with G._no_inference_tensors():
                ring = layer.__dict__[_RING] = torch.zeros(1, dtype = torch.long, device = keys.device)
        layer.__dict__[_RING_FROM] = count + layer.max_cache_len
        # An instance `update` makes fused one-token cache writers that bypass it (zoo gpt-oss
        # static_cache_update) step aside, so every write goes through _ring_update.
        layer.__dict__["update"] = types.MethodType(_class_update, layer)
        state.ring_layers.append(layer)


def _host_state(cache):
    """Non-tensor scalar attributes of the cache and its layers."""
    out = []
    for owner in (cache, *cache.layers):
        out.append({k: v for k, v in owner.__dict__.items() if v is None or type(v) in _CONSTANTS})
    return out


def _host_state_reason(before, after, q_len):
    for b, a in zip(before, after):
        for name in set(b) | set(a):
            if b.get(name) == a.get(name):
                continue
            if name in _COUNTERS and type(b.get(name)) is int and a.get(name) == b[name] + q_len:
                continue
            return f"cache host state {name}"
    return None


def _snapshot(cache, rows = True):
    """Length counters, sliding-window roll undo (not idempotent); rows=False: counters only."""
    host, device = [], []
    rolling = None
    for layer in cache.layers:
        for name in _COUNTERS:
            value = layer.__dict__.get(name)
            if type(value) is int:
                host.append((layer, name, value))
            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                device.append((value, value.clone(), False))
        if rows and type(layer) in _LINEAR_LAYERS:
            # Restore conv + recurrent states too, or the eager step after an undone replay advances them twice.
            for t in _linear_states(layer):
                device.append((t, t.clone(), False))
            continue
        if rows:
            for t in _compressed_states(layer):
                device.append((t, t.clone(), False))
        if rows and type(layer) in _SLIDING_LAYERS:
            count = _host_counter(layer)
            if count is not None and count >= layer.max_cache_len:
                if rolling is None:
                    rolling = {cls for cls, _ in _rolling_classes()}
                # A transformers rolling layer's one-token step drops slot 0 and shifts the rest down by one:
                # keeping slot 0 undoes it with one layer's temporary, not a copy of every window held at once.
                rolls = type(layer) in rolling
                ring = layer.__dict__.get(_RING)
                if isinstance(ring, torch.Tensor) and _ring_on(layer, count):
                    saved = ring.clone()
                    for t in (layer.keys, layer.values):
                        device.append((t, (saved, t.index_select(-2, saved)), "ring"))
                    device.append((ring, saved, False))
                    continue
                for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                    if isinstance(t, torch.Tensor):
                        one = rolls and t.dim() == 4
                        device.append((t, t[..., :1, :].clone() if one else t.clone(), one))
    return host, device


def _restore(snapshot):
    host, device = snapshot
    for layer, name, value in host:
        layer.__dict__[name] = value
    for live, saved, rolled in device:
        if rolled == "ring":
            live.index_copy_(-2, saved[0], saved[1])
        elif rolled:
            live.copy_(torch.cat((saved, live[..., :-1, :]), dim = -2))
        else:
            live.copy_(saved)


def _advance(cache, q_len):
    # The replay advanced the device counters; the host ones are advanced here, as the eager update.
    for layer in cache.layers:
        for name in _COUNTERS:
            value = layer.__dict__.get(name)
            if type(value) is int:
                layer.__dict__[name] = value + q_len


def _spec(value, leaves, cache):
    """Hashable structure of a forward argument; its tensors appended to `leaves` in order."""
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            raise _Refuse("tensor argument requires grad")
        if value.device.type != _BACKEND.device_type:
            raise _Refuse(f"tensor argument on {value.device}")
        if value.numel() * value.element_size() > _MAX_ARG_BYTES:
            raise _Refuse("large tensor argument")
        leaves.append(value)
        # Inference-ness: compiled regions (create_causal_mask) guard on the dispatch key set.
        return (
            "T",
            tuple(value.shape),
            value.stride(),
            value.dtype,
            value.device,
            value.is_inference(),
        )
    if value is cache:
        return ("C",)
    if value is None or type(value) in _CONSTANTS:
        return ("V", value)
    if type(value) in (tuple, list):
        return (type(value).__name__, tuple(_spec(v, leaves, cache) for v in value))
    if type(value) is dict and all(type(k) is str for k in value):
        return ("D", tuple((k, _spec(v, leaves, cache)) for k, v in value.items()))
    if _BlockMask is not None and isinstance(value, _BlockMask):
        return _block_mask_spec(value, leaves, cache)
    if _is_model_output(value):
        # Whisper's encoder_outputs: rebuilt as the same ModelOutput class over static buffers (_build).
        return ("M", type(value), tuple((k, _spec(v, leaves, cache)) for k, v in value.items()))
    raise _Refuse(f"argument {type(value).__name__}")


def _is_model_output(value):
    try:
        from transformers.utils import ModelOutput
    except Exception:
        return False
    return isinstance(value, ModelOutput) and all(type(k) is str for k in value.keys())


# BlockMask graph contract. A flex BlockMask argument replays only when its builder publishes
#     block_mask._unsloth_graph_closure = (tensors, rebuild)
# `tensors`: a tuple of every tensor its mask_mod reads (offsets, padding rows, ...), fixed shapes from
# step to step; `rebuild(tensors)`: a mask_mod of the same code reading the given tensors instead. The
# graph keeps static copies of the BlockMask's tensor fields and of `tensors`, refills them each step and
# captures flex over a BlockMask built from them (mask_mod = rebuild(static copies)). Key: BLOCK_SIZE,
# seq_lengths, the field layout, mask_mod's code and the closure tensors' layout. Any other BlockMask
# (a mask_mod closing over tensors the graph cannot see) is refused: "argument BlockMask".
_BLOCK_MASK_SKIP = ("mask_mod", "_unsloth_graph_closure", "_unsloth_on_device")


def _block_mask_fields(value):
    return sorted((k, v) for k, v in vars(value).items() if k not in _BLOCK_MASK_SKIP)


def _block_mask_spec(value, leaves, cache):
    contract = value.__dict__.get("_unsloth_graph_closure")
    if (
        type(contract) is not tuple
        or len(contract) != 2
        or type(contract[0]) is not tuple
        or not all(isinstance(t, torch.Tensor) for t in contract[0])
        or not callable(contract[1])
    ):
        raise _Refuse("argument BlockMask")
    fields = []
    for name, field in _block_mask_fields(value):
        if field is None or isinstance(field, torch.Tensor) or type(field) in _CONSTANTS:
            fields.append((name, _spec(field, leaves, cache)))
        elif type(field) is tuple and all(type(x) in _CONSTANTS for x in field):
            fields.append((name, ("V", field)))
        else:
            raise _Refuse("argument BlockMask")
    code = getattr(value.mask_mod, "__code__", None)
    if code is None:
        raise _Refuse("argument BlockMask")
    closure = tuple(_spec(t, leaves, cache) for t in contract[0])
    return ("BM", tuple(fields), code, closure)


def _build(value, buffers, cache):
    """`value` with its tensors replaced by the next static buffers (same order as _spec)."""
    if isinstance(value, torch.Tensor):
        return next(buffers)
    if type(value) in (tuple, list):
        return type(value)(_build(v, buffers, cache) for v in value)
    if type(value) is dict:
        return {k: _build(v, buffers, cache) for k, v in value.items()}
    if _is_model_output(value):
        return type(value)(**{k: _build(v, buffers, cache) for k, v in value.items()})
    if _BlockMask is not None and isinstance(value, _BlockMask):
        built = copy.copy(value)
        for name, field in _block_mask_fields(value):
            if isinstance(field, torch.Tensor):
                setattr(built, name, next(buffers))
        tensors, rebuild = value.__dict__["_unsloth_graph_closure"]
        static = tuple(next(buffers) for _ in tensors)
        built.mask_mod = rebuild(static)
        built._unsloth_graph_closure = (static, rebuild)
        # The builder's per-device rebuild reads its own tensors, not these static copies: replaced by one
        # over the static copies, so an accelerate hook moving the mask to another card of a split model
        # (BlockMask.to leaves mask_mod's tensors behind) hands that card's layers a mask_mod on their card.
        built._unsloth_on_device = functools.partial(_block_mask_on_device, built)
        return built
    return value


def _block_mask_moved(value, move):
    """Returns a BlockMask with tensors on the target card, or value itself if nothing moved."""
    fields = [
        (name, field, move(field))
        for name, field in _block_mask_fields(value)
        if isinstance(field, torch.Tensor)
    ]
    tensors, rebuild = value.__dict__["_unsloth_graph_closure"]
    moved_tensors = tuple(move(t) for t in tensors)
    if all(a is b for _, a, b in fields) and all(a is b for a, b in zip(tensors, moved_tensors)):
        return value
    moved = copy.copy(value)
    for name, _, field in fields:
        setattr(moved, name, field)
    moved.mask_mod = rebuild(moved_tensors)
    moved._unsloth_graph_closure = (moved_tensors, rebuild)
    moved._unsloth_on_device = functools.partial(_block_mask_on_device, moved)
    return moved


def _block_mask_on_device(value, device):
    """Eager (warm-up) move of a graph BlockMask: fresh copies of the current static values, never cached."""
    device = torch.device(device)
    return _block_mask_moved(value, lambda t: t.to(device))


def _map_outputs(value, fn):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, collections.OrderedDict) and hasattr(value, "to_tuple"):
        return type(value)(**{k: _map_outputs(v, fn) for k, v in value.items()})
    if type(value) in (tuple, list):
        return type(value)(_map_outputs(v, fn) for v in value)
    if type(value) is dict:
        return {k: _map_outputs(v, fn) for k, v in value.items()}
    return value


def _tensors(value, out):
    _map_outputs(value, lambda t: out.append(t) or t)
    return out


def _outputs_equal(a, b):
    xs, ys = _tensors(a, []), _tensors(b, [])
    if len(xs) != len(ys):
        return False
    for x, y in zip(xs, ys):
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        if not torch.equal(x, y):
            same_nan = torch.isnan(x) & torch.isnan(y) if x.is_floating_point() else None
            if same_nan is None or not torch.equal(
                torch.where(same_nan, 0, x), torch.where(same_nan, 0, y)
            ):
                return False
    return True


def _multidevice_enabled():
    return os.environ.get("UNSLOTH_DECODE_MULTIDEVICE_GRAPHS", "1") != "0"


def _hooks_align_only(model):
    """Every accelerate hook must be an offload-free AlignDevicesHook, else the model stays eager."""
    hooked = [m.__dict__["_hf_hook"] for m in model.modules() if "_hf_hook" in m.__dict__]
    if not hooked:
        return True
    try:
        from accelerate.hooks import AlignDevicesHook, SequentialHook
    except Exception:
        return False
    for hook in hooked:
        hooks = list(hook.hooks) if isinstance(hook, SequentialHook) else [hook]
        for h in hooks:
            if type(h) is not AlignDevicesHook:
                return False
            if h.offload or getattr(h, "offload_buffers", False) or h.weights_map is not None:
                return False
            target = h.execution_device
            if target is not None:
                try:
                    target = torch.device(target)
                except Exception:
                    return False
                if target.type != _BACKEND.device_type:
                    return False
    return True


def _int8_host_masters(model):
    """id(weight) -> (wq, ws) data_ptrs of int8-decoded bases whose 16-bit master stays on the host."""
    from ..kernels import utils as K

    if not getattr(K, "_INT8_DECODE", False):
        return {}
    ids = G._int8_decode_masters(model, K)
    if not ids:
        return {}
    out = {}
    for module in model.modules():
        weight = module.__dict__.get("_parameters", {}).get("weight")
        if weight is not None and id(weight) in ids and weight.device.type == "cpu":
            state = module.__dict__["_unsloth_fp8_lora"]
            out[id(weight)] = (state.wq.data_ptr(), state.ws.data_ptr())
    return out


def _param_devices(model):
    # An input embedding offloaded to the host is looked up outside the graph: its device does not count.
    host = _offloaded_input_embedding(model)
    exempt = {id(p) for p in host.parameters()} if host is not None else set()
    exempt.update(_int8_host_masters(model))
    # So are host n-gram (Qwen4 PLE) and per-layer (Gemma 3n / 4) tables: their rows are looked up before the replay.
    exempt.update(_host_ngram_weights(model))
    exempt.update(id(p) for table in _host_tables(model) for p in table.parameters())
    return {p.device for p in model.parameters() if id(p) not in exempt}


def _device_index(device):
    return device.index if device.index is not None else _BACKEND.current_device()


def _multidevice_reason(model, devices):
    """None when a model split over several cards may be graphed as one multi-card graph."""
    if not _multidevice_enabled():
        return "multi-device (UNSLOTH_DECODE_MULTIDEVICE_GRAPHS=0)"
    if not _BACKEND.multidevice_supported():
        return "multi-device capture needs a newer torch"
    if not _hooks_align_only(model):
        return "multi-device with offload or non-align hooks"
    return None


def _refreshed_lora_casts(module):
    """A 4-bit LoRA layer's step reads 16-bit copies of its adapters (kernels.utils._fast_lora_weights), not the
    parameters: brings them up to date in place and returns their addresses."""
    from ..kernels import utils as K

    out = []
    lora_A, lora_B = (module._modules.get(name) for name in ("lora_A", "lora_B"))
    if type(lora_A) is not torch.nn.ModuleDict or type(lora_B) is not torch.nn.ModuleDict:
        return out
    for name, part in lora_A.items():
        A = getattr(part, "weight", None)
        cast = getattr(A, "_fast_lora", None)
        if cast is not None and name in lora_B:
            A, B = K._fast_lora_weights(A, lora_B[name].weight, cast[1].dtype)
            out.append((A.data_ptr(), B.data_ptr()))
    return out


def _fingerprint(model, state = None):
    """Keys graphs by parameter address, dtype, shape, quant state and adapter state; None for
    non-CUDA, offload or other hooks; state gets the other cards and refusal"""
    items = []
    host = _offloaded_input_embedding(model)
    # Its weights stay fingerprinted, by identity too (a swapped table re-captures); only their device is exempt.
    exempt = {id(p) for p in host.parameters()} if host is not None else set()
    exempt = exempt | _host_ngram_weights(model)
    exempt = exempt | {id(p) for table in _host_tables(model) for p in table.parameters()}
    # A frozen table has no parameters, on the card too: a rebound one re-captures.
    for module in _ngram_modules(model):
        if _is_frozen_table(module.ngram_embedding):
            items.append(id(module.ngram_embedding.frozen_table_store))
    masters = _int8_host_masters(model)
    for p in model.parameters():
        if id(p) in exempt:
            items.append(id(p))
        # Address, not version: a graph reads the live tensor, so an in-place update (optimizer step) replays.
        items.append((p.data_ptr(), p.dtype, tuple(p.shape)))
        codes = masters.get(id(p)) if masters else None
        if codes is not None:
            items.append(codes)
    devices = _param_devices(model)
    if not devices or any(d.type != _BACKEND.device_type for d in devices):
        if state is not None:
            state.fp_reason = "not one CUDA device / adapters"
        return None
    others = ()
    if len(devices) > 1:
        reason = _multidevice_reason(model, devices)
        if reason is not None:
            if state is not None:
                state.fp_reason = reason
            return None
        here = _BACKEND.current_device()
        others = tuple(sorted({_device_index(d) for d in devices} - {here}))
    if state is not None:
        state.others = others
        state.fp_reason = None
    items.append(("devices", tuple(sorted(str(d) for d in devices))))
    for b in model.buffers():
        items.append((b.data_ptr(), b.dtype, tuple(b.shape)))
    for module in walk_modules(model):
        # A LoRA layer's scale is a Python float the captured kernels baked in; PEFT's set_scale / scale_layer
        # change it without touching a parameter.
        scaling = module.__dict__.get("scaling")
        if type(scaling) is dict and scaling:
            items.append((id(module), tuple(sorted((str(k), v) for k, v in scaling.items()))))
            items.extend(_refreshed_lora_casts(module))
        for name in ("_unsloth_fp8_lora", "_unsloth_gguf_int8_codes"):
            codes = module.__dict__.get(name)
            if codes is not None:
                items.append(G._quant_ident(codes))
        # Packed bases decode on every .weight read; their bytes are keyed above via model.parameters().
        base = module
        while "base_layer" in base._modules:
            base = base._modules["base_layer"]
        if getattr(type(base), "_unsloth_mxfp4_packed_linear", False):
            continue
        weight = getattr(module, "weight", None)
        quant_state = getattr(weight, "quant_state", None)
        if quant_state is not None:
            items.append((id(quant_state), G._quant_ident(quant_state)))
    adapters = G._adapter_state(model)
    if adapters is None:
        if state is not None:
            state.fp_reason = "not one CUDA device / adapters"
        return None
    items.extend(adapters)
    items.append(G.WEIGHTS_EPOCH)
    from ._decode_promote import cached_experts

    # Its stacks can come back at the same addresses, but a kept graph copies through the reader it was captured with.
    items.append(getattr(cached_experts(model), "serial", None))
    return tuple(items)


# Forward derives positions from `cache_position[0] == 0` (host sync) without position_ids (4.x Qwen3-VL).
_MROPE_MODEL_TYPES = ("qwen3_vl", "qwen3_vl_moe")

# Type ids a trainer passes to generate() (TRL's GRPO: mm_token_type_ids / token_type_ids) reach every decode
# step at full length, a new graph key per step. Gemma 3 / 4 read them only to build masks, skipped when the
# masks come prebuilt (a dict per layer type), so with prebuilt masks the step gets the last q_len columns.
_TYPE_ID_ARGS = ("token_type_ids", "mm_token_type_ids")


def _step_type_ids(kwargs, q_len):
    if not isinstance(kwargs.get("attention_mask"), dict):
        return kwargs
    out = None
    for name in _TYPE_ID_ARGS:
        value = kwargs.get(name)
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[-1] > q_len:
            if out is None:
                out = dict(kwargs)
            # As transformers slices them: a contiguous copy (a view's row stride would still grow every step).
            out[name] = value[..., -q_len:].clone(memory_format = torch.contiguous_format)
    return kwargs if out is None else out


def _mrope_positions(model, kwargs):
    """Decode position_ids the forward would derive, computed outside the graph; else as is."""
    if kwargs.get("position_ids") is not None:
        return kwargs
    if getattr(getattr(model, "config", None), "model_type", None) not in _MROPE_MODEL_TYPES:
        return kwargs
    inner = getattr(model, "model", None)
    deltas = getattr(inner, "rope_deltas", None)
    cache_position = kwargs.get("cache_position")
    ids = kwargs.get("input_ids")
    if ids is None:
        ids = kwargs.get("inputs_embeds")
    if not isinstance(deltas, torch.Tensor) or not isinstance(cache_position, torch.Tensor):
        return kwargs
    batch_size, seq_length = ids.shape[0], ids.shape[1]
    if deltas.shape[0] == 0 or batch_size % deltas.shape[0] != 0:
        return kwargs
    delta = (cache_position[0] + deltas).to(ids.device)
    position_ids = torch.arange(seq_length, device = ids.device)
    position_ids = position_ids.view(1, -1).expand(batch_size, -1)
    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim = 0)
    position_ids = position_ids.add(delta)
    position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    return {**kwargs, "position_ids": position_ids}


# Placeholder ids zeroed by boolean index sync the host, so their embeddings run outside the graph.
_PLACEHOLDER_EMBED_MODEL_TYPES = {
    "muse_glimmer": ("image_token_id", "video_token_id"),
    "muse_spark": ("image_token_id", "video_token_id", "audio_token_id"),
    "kimi_k25": ("image_token_id", "video_token_id"),
}


def _placeholder_embeds(model, kwargs):
    """input_ids replaced by inputs_embeds for a one-token text decode step; else unchanged."""
    config = getattr(model, "config", None)
    names = _PLACEHOLDER_EMBED_MODEL_TYPES.get(getattr(config, "model_type", None))
    ids = kwargs.get("input_ids")
    if (
        names is None
        or not isinstance(ids, torch.Tensor)
        or kwargs.get("inputs_embeds") is not None
    ):
        return kwargs
    if any(
        kwargs.get(k) is not None
        for k in kwargs
        if k.startswith(("pixel_values", "mm_encoder", "input_features"))
    ):
        return kwargs
    tokens = [getattr(config, name, None) for name in names]
    embed = getattr(model, "get_input_embeddings", None)
    if any(type(t) is not int for t in tokens) or embed is None:
        return kwargs
    mask = ids == tokens[0]
    for token in tokens[1:]:
        mask = mask | (ids == token)
    # As the forward's own lookup runs (no autograd under generate), on the decoder's card: an offloaded or
    # hooked embedding may hand back a host tensor or one that tracks its trainable weight.
    with torch.no_grad():
        embeds = embed()(ids.masked_fill(mask, 0))
    embeds = embeds.detach()
    if embeds.device != ids.device:
        embeds = embeds.to(ids.device)
    return {**kwargs, "input_ids": None, "inputs_embeds": embeds}


def _offloaded_input_embedding(model):
    """The input embedding Unsloth's `offload_embedding` keeps in host RAM (its hooks move the ids there and the
    looked-up rows back to the decoder's card), or None. Not when the output head shares a weight with it."""
    get = getattr(model, "get_input_embeddings", None)
    try:
        module = get() if get is not None else None
    except Exception:
        return None
    if not isinstance(module, torch.nn.Module) or not getattr(
        module, "_unsloth_offload_hooks_installed", False
    ):
        return None
    params = list(module.parameters())
    if not params or all(p.device.type == _BACKEND.device_type for p in params):
        return None
    get_out = getattr(model, "get_output_embeddings", None)
    try:
        out = get_out() if get_out is not None else None
    except Exception:
        return None
    if isinstance(out, torch.nn.Module):
        shared = {id(p) for p in params}
        if any(id(p) in shared for p in out.parameters()):
            return None
    return module


def _is_host_param(param):
    return param.device.type == "cpu" and _BACKEND.device_type != "cpu"


# The n-gram state slot of a Qwen4 PLE layer's linear-attention cache layer (transformers' NGramEmbedding).
_NGRAM_STATE = 2
_NGRAM_ROWS = "_unsloth_host_ngram_rows"


_NGRAM_MODULES = "_unsloth_ngram_modules"


def _ngram_modules(model):
    """Qwen4 PLE n-gram embeddings; the module scan runs once per model."""
    found = model.__dict__.get(_NGRAM_MODULES)
    if found is None:
        found = []
        for module in model.modules():
            table = module.__dict__.get("_modules", {}).get("ngram_embedding")
            if (
                (isinstance(table, torch.nn.Embedding) or _is_frozen_table(table))
                and type(getattr(module, "layer_idx", None)) is int
                and type(getattr(module, "context_len", None)) is int
            ):
                found.append(module)
        model.__dict__[_NGRAM_MODULES] = found
    return found


def _host_ngram_modules(model):
    """Those whose table stays in host RAM (transformers' `_no_placement_params`): the forward looks the rows up
    on the host and copies them back, which a graph cannot record. Read per call: model.to() may move a table."""
    return [m for m in _ngram_modules(model) if _on_host(m.ngram_embedding)]


def _is_frozen_table(module):
    """unsloth_zoo's parameter-free table (UnslothFrozenTableEmbedding): a GGUF's or a large checkpoint's n-gram rows,
    read from the mapped file on the host."""
    return getattr(module, "frozen_table_store", None) is not None


def _on_host(table):
    if not _is_frozen_table(table):
        return _is_host_param(table.weight)
    card = torch.device(_BACKEND.device_type, _BACKEND.current_device() or 0)
    return not table.frozen_table_store.resident_on(card)


def _host_ngram_weights(model):
    # A frozen table's `weight` is a new meta tensor per read, not a parameter.
    tables = [m.ngram_embedding for m in _host_ngram_modules(model)]
    return {id(table.weight) for table in tables if not _is_frozen_table(table)}


_TABLE_OWNERS = "_unsloth_per_layer_table_owners"


def _host_tables(model):
    if os.environ.get("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS", "1") == "0":
        return []
    owners = model.__dict__.get(_TABLE_OWNERS)
    if owners is None:
        owners = [
            module
            for module in model.modules()
            if isinstance(module._modules.get("embed_tokens_per_layer"), torch.nn.Module)
        ]
        model.__dict__[_TABLE_OWNERS] = owners
    tables = [owner.embed_tokens_per_layer for owner in owners]
    return [
        table
        for table in tables
        if getattr(table, "_unsloth_offload_hooks_installed", False)
        and all(p.device.type != _BACKEND.device_type for p in table.parameters())
    ]


def _table_ids(model, ids):
    """Ids Gemma's per-layer lookup reads: pad for a media placeholder (Gemma 4), 0 when out of range (Gemma 3n)."""
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    if str(getattr(config, "model_type", "")).startswith("gemma3n"):
        size = text.vocab_size_per_layer_input
        return torch.where((ids >= 0) & (ids < size), ids, torch.zeros_like(ids))
    if text is not config:
        for name in ("image_token_id", "video_token_id", "audio_token_id"):
            token = getattr(config, name, None)
            if type(token) is int:
                ids = torch.where(ids == token, text.pad_token_id, ids)
    return ids


class _NgramContext:
    """A cache stand-in for one n-gram lookup: returns the stored context, writes nothing."""

    def __init__(self, context):
        self.context = context

    def get_conv_state(
        self,
        layer_idx,
        state_idx = 0,
    ):
        return self.context

    def update_conv_state(self, *args, **kwargs):
        return None


def _host_ngram_rows(modules, ids, cache):
    """Each host n-gram module's output for this decode step, computed outside the graph from the cached
    context (read only; the step itself updates it), or None when a context is not there yet."""
    rows = []
    with torch.no_grad():
        for module in modules:
            try:
                context = cache.get_conv_state(module.layer_idx, state_idx = _NGRAM_STATE)
            except Exception:
                return None
            if not isinstance(context, torch.Tensor):
                return None
            rows.append(module(ids, _NgramContext(context.clone())).detach())
    return tuple(rows)


def _static_ngram_forward(module, rows):
    def forward(
        input_ids,
        cache = None,
        **kwargs,
    ):
        # Recorded: only the n-gram context update, as the forward does it on a decode step; the rows are
        # this step's static copy, refilled before every replay.
        if cache is None or cache.get_conv_state(module.layer_idx, state_idx = _NGRAM_STATE) is None:
            raise RuntimeError("Unsloth: n-gram context missing in a recorded decode step")
        cache.update_conv_state(
            input_ids.long(),
            module.layer_idx,
            state_idx = _NGRAM_STATE,
            conv_kernel_size = module.context_len,
        )
        return rows

    return forward


def _ngram_forward(forward, modules):
    """forward taking the host n-gram rows as an extra keyword, read instead of the host lookup (the recorded
    step); its .eager (warm-up, validation, fallback) drops them and looks the rows up as the forward does."""

    def eager(**kwargs):
        kwargs.pop(_NGRAM_ROWS, None)
        return forward(**kwargs)

    def run(**kwargs):
        rows = kwargs.pop(_NGRAM_ROWS)
        saved = [module.__dict__.get("forward", _NgramContext) for module in modules]
        for module, row in zip(modules, rows):
            module.__dict__["forward"] = _static_ngram_forward(module, row)
        try:
            return forward(**kwargs)
        finally:
            for module, old in zip(modules, saved):
                if old is _NgramContext:
                    module.__dict__.pop("forward", None)
                else:
                    module.__dict__["forward"] = old

    run.eager = eager
    return run


def _eager(forward):
    """The step's eager forward (forward itself unless _ngram_forward wrapped it)."""
    return getattr(forward, "eager", forward)


def _host_embeds(model, kwargs):
    """kwargs with input_ids replaced by the offloaded input embedding's rows, looked up outside the graph (a host
    lookup and copy cannot be captured) exactly as the forward would look them up; unchanged otherwise."""
    ids = kwargs.get("input_ids")
    if not isinstance(ids, torch.Tensor) or kwargs.get("inputs_embeds") is not None:
        return kwargs
    tables = _host_tables(model)
    if tables:
        with torch.no_grad():
            rows = [table(_table_ids(model, ids)).detach().to(ids.device) for table in tables]
        kwargs = {**kwargs, **{f"{_TABLE_ROWS}{i}": row for i, row in enumerate(rows)}}
    module = _offloaded_input_embedding(model)
    if module is None:
        return kwargs
    # Gemma 4 reads the pad row for a placeholder token here too; other models read the token's own row.
    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    with torch.no_grad():
        embeds = module(_table_ids(model, ids) if model_type.startswith("gemma4") else ids)
    embeds = embeds.detach()
    if embeds.device != ids.device:
        embeds = embeds.to(ids.device)
    if _reads_input_ids(model):
        # Qwen4 PLE and Gemma's per-layer table read input_ids: keep them and pass the rows as _EMBED_ROWS.
        return {**kwargs, _EMBED_ROWS: embeds}
    return {**kwargs, "input_ids": None, "inputs_embeds": embeds}


_EMBED_ROWS = "_unsloth_host_embed_rows"
_TABLE_ROWS = "_unsloth_host_table_rows_"


def _reads_input_ids(model):
    config = getattr(model, "config", None)
    for cfg in (config, getattr(config, "text_config", None)):
        if getattr(cfg, "ple_layer_ids", None) or getattr(cfg, "hidden_size_per_layer_input", None):
            return True
    return False


def _embed_forward(
    forward,
    module,
    name = _EMBED_ROWS,
):
    inner_eager = _eager(forward)

    def eager(**kwargs):
        kwargs.pop(name, None)
        return inner_eager(**kwargs)

    def run(**kwargs):
        rows = kwargs.pop(name)
        state = module.__dict__
        saved = state.get("forward", _NgramContext)
        hooks = (module._forward_pre_hooks, module._forward_hooks)
        state["forward"] = lambda *args, **kw: rows
        module._forward_pre_hooks = collections.OrderedDict()
        module._forward_hooks = collections.OrderedDict()
        try:
            return forward(**kwargs)
        finally:
            module._forward_pre_hooks, module._forward_hooks = hooks
            if saved is _NgramContext:
                state.pop("forward", None)
            else:
                state["forward"] = saved

    run.eager = eager
    return run


def decode_step(
    model,
    forward,
    kwargs,
    eager_regions = None,
):
    """The outputs of one decode step run through a CUDA graph (captured on first use), or None for
    the caller's eager step. `forward` is the model's real forward; `eager_regions` an optional
    context manager (zoo `unsloth_eager_decode`) every graph-path step runs inside."""
    if torch.compiler.is_compiling() or torch.is_grad_enabled():
        return None
    if _BACKEND.capturing():
        return None
    state = _state(model)
    state.forwards += 1
    if state.forwards == 1:
        # The first forward is the prefill, even for a one-token prompt (Qwen3-VL sets rope_deltas there).
        return None
    ids = _step_ids(kwargs)
    if (
        not isinstance(ids, torch.Tensor)
        or ids.dim() < 2
        or ids.shape[1] != 1
        or ids.device.type != _BACKEND.device_type
    ):
        return None
    state.step += 1
    if state.call_eager is not None:
        return _refusal(state, state.call_eager)
    if ids.shape[0] > MAX_BSZ:
        return _refusal(state, "batch over max")
    full_cache = get_cache_kwarg(kwargs)
    reason = _cache_reason(full_cache)
    cache = _self_attention_cache(full_cache)
    cross = _cross_attention_layers(full_cache)
    if state.step == 1 and reason is None and cache is not None:
        _enable_ring(state, model, cache)
    if reason is None:
        reason = _window_reason(cache, 1)
    if reason is None and KV.needs_growth(cache, 1):
        # A growth inside this step would move tensors: run eager, the next step captures.
        reason = "kv cache grows"
    if reason is not None:
        return _refusal(state, reason)
    device = getattr(model, "device", None)
    if (
        isinstance(device, torch.device)
        and device.type == ids.device.type
        and device.index is not None
        and ids.device.index is not None
        and device.index != ids.device.index
    ):
        return _refusal(state, "inputs on another device")
    index = ids.device.index
    if index is not None and index != _BACKEND.current_device():
        with _BACKEND.device(index):
            return decode_step(model, forward, kwargs, eager_regions)

    from ._decode_promote import cached_experts, streams_layers

    experts = state.experts = cached_experts(model)
    if experts is None and streams_layers(model):
        # A recording cannot hold the copies: do not try, and do not ask again in this call.
        state.call_eager = "offload_layers streams layers from host RAM in this step"
        return _refusal(state, state.call_eager)
    if experts is not None and not hasattr(experts, "cut"):
        return _refusal(state, "this unsloth_zoo cannot cut a graph where it copies experts")
    if experts is not None and experts.many(int(ids.shape[0])):
        return _refusal(state, "offload_layers streams whole expert stacks in this step")

    from ..kernels import utils as K

    if state.recheck or state.optimizer_steps != K._OPTIMIZER_STEPS:
        fingerprint = _fingerprint(model, state)
        if fingerprint is None:
            state.invalidate()
            state.recheck = False
            state.optimizer_steps = K._OPTIMIZER_STEPS
            return _refusal(state, state.fp_reason or "not one CUDA device / adapters")
        if fingerprint != state.fingerprint:
            state.invalidate()
            state.fingerprint = fingerprint
        state.recheck = False
        state.optimizer_steps = K._OPTIMIZER_STEPS
    elif state.fingerprint is None:
        return _refusal(state, state.fp_reason or "not one CUDA device / adapters")
    if experts is not None and state.others:  # known from the fingerprint
        return _refusal(state, "offload_layers copies experts on several cards")

    kwargs = _host_embeds(
        model,
        _placeholder_embeds(model, _mrope_positions(model, _step_type_ids(kwargs, ids.shape[1]))),
    )
    leaves = []
    spec = []
    for name, value in kwargs.items():
        try:
            spec.append((name, _spec(value, leaves, full_cache)))
        except _Refuse as error:
            return _refusal(state, f"{error} ({name})")
    spec = tuple(spec)
    if not torch.is_inference_mode_enabled() and any(leaf.is_inference() for leaf in leaves):
        # Their static buffers could not be refilled outside inference mode.
        return _refusal(state, "inference tensor outside inference mode")
    layout = tuple(
        (type(layer).__name__,)
        if type(layer) in _DUMMY_LAYERS
        else (type(layer).__name__, tuple((tuple(t.shape), t.dtype) for t in _linear_states(layer)))
        if type(layer) in _LINEAR_LAYERS
        else (
            type(layer).__name__,
            layer.capacity if type(layer) is KV.GrowableLayer else layer.max_cache_len,
            tuple(layer.keys.shape),
            layer.keys.dtype,
        )
        + (
            tuple((tuple(t.shape), t.dtype) for t in _compressed_states(layer))
            if type(layer) is _COMPRESSED_LAYER
            else ()
        )
        for layer in cache.layers
    ) + tuple(
        ("cross", layer.max_cache_len, tuple(layer.keys.shape), layer.keys.dtype) for layer in cross
    )
    # Ambient autocast incl. cache flag (Dynamo guards on it); cached casts outlive end() in generate().
    autocast = (G._autocast_state(), torch.is_autocast_cache_enabled())
    key = (
        spec,
        layout,
        _window_state(cache),
        autocast,
        torch.is_inference_mode_enabled(),
        eager_regions is not None,
    )
    refused = state.refused.get(key)
    failed = state.capture_failed.get(key)
    if failed is not None:
        state.call_eager = failed
        return _refusal(state, failed)
    if refused is not None:
        return _refusal(state, refused)
    # Graphs address this cache's tensors: a new cache re-captures; one reordered in place stays eager.
    cache_sig = (id(full_cache), KV.epoch(cache)) + tuple(
        tuple(t.data_ptr() for t in _linear_states(layer))
        if type(layer) in _LINEAR_LAYERS
        else (layer.keys.data_ptr(), layer.values.data_ptr())
        + (
            tuple(t.data_ptr() for t in _compressed_states(layer))
            if type(layer) is _COMPRESSED_LAYER
            else ()
        )
        for layer in (*cache.layers, *cross)
        if type(layer) not in _DUMMY_LAYERS
    )
    if cache_sig != state.cache_sig:
        moved = state.cache_sig is not None and state.cache_sig[:2] == cache_sig[:2]
        state.clear()
        if moved or state.moved == id(cache):
            state.moved = id(cache)
            return _refusal(state, "cache moved")
        state.cache_sig = cache_sig
    ngram = _host_ngram_modules(model)
    if ngram:
        # After the key checks: a refused step looks nothing up twice. The rows follow from input_ids, the
        # cached context and the table, all keyed already; they go last, after every other leaf. The PLE
        # layers read input_ids, and validation checks the rows against the forward's own lookup.
        ngram_ids = kwargs.get("input_ids")
        rows = (
            _host_ngram_rows(ngram, ngram_ids, full_cache)
            if isinstance(ngram_ids, torch.Tensor)
            else None
        )
        if rows is None:
            return _refusal(state, "host n-gram table without input ids or context")
        try:
            _spec(rows, leaves, full_cache)
        except _Refuse as error:
            return _refusal(state, f"{error} (host n-gram rows)")
        kwargs = {**kwargs, _NGRAM_ROWS: rows}
        forward = _ngram_forward(forward, ngram)
    if _EMBED_ROWS in kwargs:
        forward = _embed_forward(forward, _offloaded_input_embedding(model))
    if f"{_TABLE_ROWS}0" in kwargs:
        for i, table in enumerate(_host_tables(model)):
            forward = _embed_forward(forward, table, f"{_TABLE_ROWS}{i}")
    regions = eager_regions() if eager_regions is not None else contextlib.nullcontext()
    with regions:
        entry = state.graphs.get(key)
        if entry is None:
            if state.call_stop is None and state.unreplayed >= _MAX_UNREPLAYED_CAPTURES:
                state.call_stop = "graph key changes every step"
                sig = state.cache_sig
                state.clear()
                state.cache_sig = sig
            if state.call_stop is not None:
                return _refusal(state, state.call_stop)
            if _window_fills(cache, 1):
                # A filling-key graph already captured replays this step correctly; a new one would not.
                return _refusal(state, "sliding window fills in this step")
            if _ring_starts(cache):
                # Warm-up advances the counter, so the recording would run the ring branch under the rolling key.
                return _refusal(state, "sliding window becomes a ring in this step")
            if KV.fills_bucket(cache, 1):
                # A graph first captured on the bucket-filling step could never replay (the next step grows).
                return _refusal(state, "kv cache fills its bucket")
            return _capture(state, key, forward, kwargs, leaves, full_cache)
        for buffer, leaf in zip(entry.leaves, leaves):
            buffer.copy_(_compact(leaf))
        if not entry.validated or _validate_all():
            return _validate(state, key, entry, forward, kwargs, full_cache)
        _replay(state, entry)
        _advance(cache, 1)
        state.replays += 1
        state.unreplayed = 0
        return _map_outputs(entry.outputs, torch.Tensor.clone)


def _step_ids(kwargs):
    """The one-token input of a decode step: input_ids / inputs_embeds, or an encoder-decoder's decoder_input_ids."""
    for name in ("input_ids", "inputs_embeds", "decoder_input_ids", "decoder_inputs_embeds"):
        ids = kwargs.get(name)
        if ids is not None:
            return ids
    return None


def _replay(state, entry):
    """Replays from this card's current stream. A split model's segments run on their own cards'
    current streams: every card's stream waits on the others before (the eager work of the step
    before) and after (outputs and cache rows are read on any of them)."""
    if not state.others:
        entry.graph.replay()
        return
    streams = [_BACKEND.current_stream()] + [_BACKEND.device_stream(d) for d in state.others]
    for a in streams:
        for b in streams:
            if a is not b:
                a.wait_stream(b)
    entry.graph.replay()
    for a in streams:
        for b in streams:
            if a is not b:
                a.wait_stream(b)


def _compact(leaf):
    """`leaf` without its broadcast (stride 0) dimensions: one row of each."""
    if 0 not in leaf.stride():
        return leaf
    return leaf[tuple(slice(0, 1) if st == 0 else slice(None) for st in leaf.stride())]


def _empty_strided_like(leaf):
    # empty_like makes a non-dense view (a sliced mask) dense: keep eager's strides exactly.
    return torch.empty_strided(leaf.shape, leaf.stride(), dtype = leaf.dtype, device = leaf.device)


def _buffer_like(leaf):
    if leaf.is_inference():
        with torch.inference_mode():
            return _empty_strided_like(leaf)
    with G._no_inference_tensors():
        return _empty_strided_like(leaf)


def _capture_cards(error):
    """Cards a failed capture began on: split recorder's names minus unreached; else this one."""
    try:
        cards = getattr(error, "_unsloth_capture_cards", None)
        return tuple(cards) if cards is not None else (_BACKEND.current_device(),)
    except Exception:
        return ()


def _reset_rng_capture(cards):
    """After a failed capture: capture_begin marks the RNG as capturing and only a clean capture_end
    clears it, so a capture that died in between leaves every later random op (sampling, dropout, vLLM's
    sampler) raising "Offset increment outside graph capture encountered unexpectedly". The reset is
    itself a tiny capture: it holds the recording lock, so no split-model recording on another thread
    overlaps it."""
    if not cards:
        return
    try:
        with _RECORDING:
            _BACKEND.reset_rng_capture(tuple(cards))
    except Exception:
        pass


def _capture(state, key, forward, kwargs, leaves, cache):
    """Runs this step eagerly (warm-up, its outputs are returned), then captures it."""
    if len(state.graphs) >= G.MAX_GRAPHS:
        sig = state.cache_sig
        state.clear()
        state.cache_sig = sig
    try:
        if state.stream is not None and state.stream.device.index != _BACKEND.current_device():
            state.pool = None
        if state.pool is None:
            state.pool = _BACKEND.pool()
            state.mempools = {}
        for d in state.others:
            if d not in state.mempools:
                state.mempools[d] = _BACKEND.mempool()
        # Streams per graph (G.capture_stream).
        side = state.side = {d: _BACKEND.side_stream(d) for d in state.others}
        stream = state.stream = _BACKEND.new_stream()
        # Static buffers match their argument (dtype, strides, inference-ness): same compiled variants as eager.
        buffers = [_buffer_like(_compact(leaf)) for leaf in leaves]
        for buffer, leaf in zip(buffers, leaves):
            buffer.copy_(_compact(leaf))
        it = iter([buffer.expand(leaf.shape) for buffer, leaf in zip(buffers, leaves)])
        static_kwargs = {k: _build(v, it, cache) for k, v in kwargs.items()}
    except Exception as error:
        if isinstance(error, torch.cuda.OutOfMemoryError):
            # Transient: drop this call's graphs and decode eagerly; not refused, since the next call may fit.
            reason = "capture setup failed: out of memory"
            sig = state.cache_sig
            state.clear()
            state.cache_sig = sig
            state.call_stop = reason
        else:
            reason = f"capture setup failed: {type(error).__name__}"
            state.pool = None
            state.refused[key] = reason
        state.refusals[reason] += 1
        setup_failed = True
    else:
        setup_failed = False
    if setup_failed:
        # Outside the handler: the error's traceback holds the static buffers until the handler exits.
        buffers = static_kwargs = it = None
        return _eager(forward)(**kwargs)
    cache = _self_attention_cache(cache)
    before = _host_state(cache)
    stream.wait_stream(_BACKEND.current_stream())
    graph = None
    oom_cards = None
    try:
        # Other cards warm up on side streams too, so cuBLAS workspaces exist before capture.
        with (
            _BACKEND.stream(stream),
            _BACKEND.on_streams(side) if side else contextlib.nullcontext(),
            _graphable_rolls(),
        ):
            outputs = _eager(forward)(**static_kwargs)
            stream.synchronize()
            reason = _host_state_reason(before, _host_state(cache), 1)
            if reason is not None:
                state.refused[key] = reason
                state.refusals[reason] += 1
                return outputs
            after = _snapshot(cache, rows = False)
            graph = False
            try:
                # A growable cache never grows inside a capture (its host counter is past the step here).
                with KV.frozen():
                    if state.experts is not None:
                        graph, static_outputs = _record_between_fills(
                            state.pool, lambda: forward(**static_kwargs), state.experts
                        )
                    elif side:
                        graph, static_outputs = _BACKEND.record(
                            state.pool,
                            lambda: forward(**static_kwargs),
                            cache,
                            side,
                            state.mempools,
                        )
                    else:
                        graph, static_outputs = _BACKEND.record(
                            state.pool, lambda: forward(**static_kwargs), cache
                        )
            finally:
                # Capturing ran the Python update again: put the host counters back.
                _restore((after[0], []))
    except Exception as error:
        if graph is None:
            raise
        if isinstance(error, torch.cuda.OutOfMemoryError):
            # OOM: free the call's graphs, decode eagerly; not refused (the next call may fit).
            reason = "capture failed: out of memory"
            if len(state.capture_errors) < 4:
                state.capture_errors.append((reason, _where(error)))
            sig = state.cache_sig
            state.clear()
            state.cache_sig = sig
            state.call_stop = reason
            state.refusals[reason] += 1
            # The RNG reset allocates: it runs below, once the call's graphs are freed and the error (whose
            # traceback holds the failed graph and its pool) is gone, so it does not hit the same OOM.
            oom_cards = _capture_cards(error)
        else:
            message = " ".join(str(error).split())[:200]
            reason = f"capture failed: {type(error).__name__}: {message}"
            if len(state.capture_errors) < 4:
                state.capture_errors.append((reason, _where(error)))
            state.pool = None
            state.refused[key] = reason
            state.capture_failed[key] = reason
            state.call_eager = reason
            state.refusals[reason] += 1
            _reset_rng_capture(_capture_cards(error))
            if os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS_STRICT", "0") == "1":
                raise
            return outputs
    finally:
        # Also after a failed capture: the eager steps must not race the side stream.
        _BACKEND.current_stream().wait_stream(stream)
    if oom_cards is not None:
        _reset_rng_capture(oom_cards)
        return outputs
    state.graphs[key] = _Entry(
        graph, buffers, static_outputs, key in state.validated, (stream, side)
    )
    state.captures += 1
    state.unreplayed += 1
    state.key_captures[hash(key)] += 1
    return outputs


def _validate(state, key, entry, forward, kwargs, cache):
    """First replay of a key must match eager bitwise or the key is refused; eager runs last."""
    state.validations += 1
    start = _snapshot(_self_attention_cache(cache))
    _replay(state, entry)
    _restore(start)
    eager = _eager(forward)(**kwargs)
    equal = _outputs_equal(eager, entry.outputs)
    _record_check(state, eager, entry.outputs, equal)
    if equal or entry.validated:
        # VALIDATE_ALL only records: generation stays on the eager tokens, so steps share a prefix.
        entry.validated = True
        state.validated.add(key)
        state.replays += 1
        state.unreplayed = 0
        return eager
    reason = "validation mismatch"
    state.refused[key] = reason
    state.refusals[reason] += 1
    state.graphs.pop(key, None)
    if os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS_STRICT", "0") == "1":
        raise RuntimeError("Unsloth: decode CUDA graph replay differs from the eager step")
    return eager
