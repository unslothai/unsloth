# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CUDA-graph decode; UNSLOTH_DECODE_CUDA_GRAPHS=1 forces, =0 disables; unset, on for every
Unsloth generate() on NVIDIA CUDA outside native Windows for the model types below.

UNSLOTH_DECODE_CUDA_GRAPHS_FULL=1 also captures the attention cores: each step is then ONE graph that
attends over a fixed span of cache rows (the next power of two >= the KV length, at least BUCKET, at
most the cache) with a device-side keep mask, so no eager launch is left between the layers. Rows past
the true length are masked to -inf, so the result matches the eager step up to the summation order of
the softmax / PV reductions (not bit for bit); one graph is captured per (batch size, span). Only
batch 1 by default (UNSLOTH_DECODE_FULL_GRAPH_MAX_BSZ): larger batches keep the segmented capture.

Graphs read weights and LoRA decode casts by address, so an optimizer step (in place) does not re-capture.
UNSLOTH_DECODE_GRAPHS_KEEP_FOR_TRAINING: whether graphs and their buffers stay through a training step:
auto (default) when that fits the memory a measured training step left free (FastModel graphs never), 1 always, 0 never."""

import contextlib
import math
import os
import sys
import threading
import weakref

import torch

try:
    from .._module_walk import walk_modules
except ImportError:  # loaded by its path, without the package

    def walk_modules(model):
        return list(model.modules())


# Test override: True/False force graphs on/off; None follows the env var and RL/Studio scopes.
ENABLED = None
# Whole-step graphs (attention captured too, over a power-of-two span of cache rows).
FULL = os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS_FULL", "0") == "1"
# Larger batches stay segmented (bit-exact); batched whole-step 9-15% slower on T4: GPU bound.
FULL_MAX_BSZ = int(os.environ.get("UNSLOTH_DECODE_FULL_GRAPH_MAX_BSZ", "1"))
# Padded batches: attention runs inside the graph too, in a kernel that reads the cache length and the padding on the
# GPU (kernels/decode_attention.py), so one graph fits every length. 0: masked from Python, once per layer and token.
PADDED_GRAPH = os.environ.get("UNSLOTH_DECODE_PADDED_GRAPH", "1") != "0"
# KV-cache rows are allocated in multiples of this with graphs on.
BUCKET = 256
# Rows the Llama-family decode path adds to the KV cache past the prompt, and grows it by.
KV_CACHE_INCREMENT = 512
# T4 Qwen3-0.6B: 3-6 new tokens ran 5-58% slower graphed, 8 tokens 1.25x faster.
CAPTURE_MIN_STEPS = int(os.environ.get("UNSLOTH_DECODE_GRAPH_CAPTURE_MIN_STEPS", "6"))
# Captured steps (one per batch size / autocast state) kept per model.
MAX_GRAPHS = int(os.environ.get("UNSLOTH_DECODE_GRAPH_MAX", "8"))
# Whole-step graphs keep one graph per span too (log2(cache / BUCKET) + 1 per batch size).
MAX_FULL_GRAPHS = int(os.environ.get("UNSLOTH_DECODE_FULL_GRAPH_MAX", "16"))

__all__ = [
    "ENABLED",
    "enabled",
    "rl_generation",
    "rl_generating",
    "studio_generation",
    "generate_scope",
    "eager_scope",
    "graphable",
    "can_replay",
    "short_call",
    "kept_graph",
    "plan_call",
    "record_need",
    "decode_batch",
    "decode_batch_used",
    "EAGER_UNFIT",
    "generate_with_fallback",
    "keep_only",
    "release_if_training",
    "EAGER_REDOS",
    "static",
    "alloc_decode_buffers",
    "decode_step",
    "invalidate",
    "release",
    "release_for_training",
    "register_attention",
    "start_generation",
    "end_generation",
]

# Per-thread statics (static()) of the step being captured; other threads never read them.
_TLS = threading.local()
# Bumped whenever a persistent decode buffer is (re)allocated or resized.
BUFFER_EPOCH = 0
# Bumped per generate() call and per prefill: the next graph step revalidates the fingerprint.
GENERATION_EPOCH = 0
# prompt + max_new_tokens of the running generate() call, 0 when unknown.
MAX_LEN_HINT = 0
# 1: size the graph KV cache for prompt + max_new_tokens up front (early stops still hold it all).
PREALLOC = os.environ.get("UNSLOTH_DECODE_GRAPH_PREALLOC", "0") == "1"
_SUPPORTED_ATTENTION = set()
# Tested families only (Qwen2 / Mistral reuse the Llama decode path, biases / sliding window included).
_SUPPORTED_MODEL_TYPES = {"llama", "qwen2", "qwen3", "mistral"}
_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def enabled():
    """Whether a decode step / prefill on this thread runs (and sizes its buffers) for graph replay."""
    if getattr(_TLS, "eager", 0):
        return False
    if ENABLED is not None:
        return bool(ENABLED)
    if torch.compiler.is_compiling():
        # Traced code never replays graphs (decode_step bails too); keep the trace free of env / TLS reads.
        return False
    flag = os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS", "")
    if flag == "1":
        return True
    if flag == "0":
        return False
    return _DEFAULT_OK and getattr(_TLS, "rl_depth", 0) > 0


def _default_ok():
    # RL default is NVIDIA CUDA and the ROCm cards where a one-launch decode linear is on (measured
    # token-equal and faster); others unverified (=1 still forces); XPU, MPS, CPU never use graphs.
    try:
        if not torch.cuda.is_available():
            return False
        if torch.version.hip is None:
            return True
        return _rocm_default_ok()
    except Exception:
        return False


def _rocm_default_ok():
    # One card is enough: a Ryzen's own graphics is often visible too. default_covers() checks the model's cards.
    return any(_rocm_16bit_ok(i) or _rocm_nf4_ok(i) for i in range(torch.cuda.device_count()))


def _rocm_nf4_ok(index):
    try:
        from ..kernels import nf4_lora_rows_hip
        return nf4_lora_rows_hip.runs_on(index)
    except Exception:
        return False


def _rocm_gguf_ok(index):
    try:
        from ..kernels import gguf_lora_rows_hip
        return gguf_lora_rows_hip.runs_on(index)
    except Exception:
        return False


def _rocm_16bit_ok(index):
    if os.environ.get("UNSLOTH_ROCM_SKINNY_LINEAR", "1") == "0":
        return False
    try:
        from ..kernels import rocm_skinny_linear
        return rocm_skinny_linear.skinny_linear_supported(torch.device("cuda", index))
    except Exception:
        return False


_DEFAULT_OK = _default_ok()
_MEASURED_WEIGHTS = "_unsloth_decode_graph_measured_weights"


def _triton_fma_below_sm80():
    """Triton 3.3+ lowers tl.dot below sm80 to CUDA-core FMA; 3.2 (torch 2.6) still emits mma.sync on sm75."""
    try:
        import triton
        major, minor = (int(x) for x in triton.__version__.split(".")[:2])
    except Exception:
        return True
    return (major, minor) >= (3, 3)


def _fma_gguf_experts(model):
    """Packed GGUF experts on a GPU below sm80 with Triton 3.3+: captured, every grouped call takes the FMA tile
    kernel (no host read of routed counts), far slower than eager dequant + GEMM. Rescanned per call (placement moves)."""
    devices = set()
    # unsloth_zoo's UNSLOTH_GGUF_PRE_SM80_FUSED=1 sends eager decode to the same fused grouped kernel too.
    fused = os.environ.get("UNSLOTH_GGUF_PRE_SM80_FUSED", "0").strip().lower()
    if fused not in ("0", "false", "no", "off"):
        return False
    try:
        if not _triton_fma_below_sm80() or not any(
            torch.cuda.get_device_capability(i)[0] < 8 for i in range(torch.cuda.device_count())
        ):
            return False
        for param in model.parameters():
            if (
                getattr(param, "packed_format", None) == "gguf"
                and param.dim() == 3
                and param.is_cuda
            ):
                devices.add(param.device)
        return any(torch.cuda.get_device_capability(device)[0] < 8 for device in devices)
    except Exception:
        return False


def default_covers(model):
    """Whether graph decode chosen by the unset default was measured for this model. On ROCm that is a model whose
    projections run as one launch each: 16-bit weights (rocm_skinny_linear), NF4 weights with LoRA, where a few layers
    may be 16-bit (nf4_lora_rows_hip), or packed GGUF ones without expert stacks (gguf_lora_rows_hip); and one with FP8
    weights and no expert stacks. The rest decodes eagerly there unless UNSLOTH_DECODE_CUDA_GRAPHS=1.
    On NVIDIA CUDA a packed GGUF MoE below sm80 decodes eagerly too (_fma_gguf_experts)."""
    if ENABLED is not None:
        return True
    if os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS", "") == "1":
        return True
    if torch.version.hip is None:
        return not _fma_gguf_experts(model)
    d = getattr(model, "__dict__", None)
    if d is None:
        return True
    first = next(_projections(model), None)
    kind, cards = d.get(_MEASURED_WEIGHTS) or (None, ())
    if kind is None or (first is not None and _card(first) not in (None, *cards)):
        kind, cards = d[_MEASURED_WEIGHTS] = (
            _projection_kind(model),
            {_card(m) for m in _projections(model)} - {None},
        )
    ok = {
        "16bit": _rocm_16bit_ok,
        "nf4": _rocm_nf4_ok,
        "gguf": _rocm_gguf_ok,
        "fp8": _rocm_gguf_ok,
    }.get(kind)
    if ok is None or (kind == "nf4" and not hasattr(first, "base_layer")):
        return False
    return bool(cards) and all(ok(index) for index in cards)


def _card(proj):
    """Index of the card a projection's weight is on, None for a weight in RAM (it runs on one of the other's cards)."""
    while hasattr(proj, "base_layer"):
        proj = proj.base_layer
    weight = next(proj.parameters(recurse = False), None)  # not .weight: packed layers compute that
    return weight.device.index if weight is not None and weight.device.type == "cuda" else None


def _projections(model):
    return (m for name, m in model.named_modules() if name.rsplit(".", 1)[-1] in _PROJ_NAMES)


def _projection_kind(model):
    """ "16bit": all projections hold plain 16-bit weights, "nf4": bitsandbytes NF4 ones too, "gguf": all are packed GGUF
    ones of a type with a one-launch kernel on Radeon, "fp8": all are FP8 (both without expert stacks), "other":
    anything else."""
    kinds = {_weight_kind(base) for base in _projections(model)} or {"16bit"}
    if kinds == {"16bit", "nf4"}:
        return "nf4"
    # Captured, packed experts take another grouped kernel than eagerly: not measured on Radeon.
    if kinds == {"gguf"} and any(
        getattr(p, "packed_format", None) == "gguf" and p.dim() == 3 for p in model.parameters()
    ):
        return "other"
    if kinds == {"fp8"} and any(p.dim() == 3 for p in model.parameters()):
        return "other"
    return kinds.pop() if len(kinds) == 1 else "other"


def _weight_kind(base):
    while hasattr(base, "base_layer"):
        base = base.base_layer
    # Packed / computed `weight` decodes the whole matrix per read into a plain 16-bit tensor: classify by class.
    if getattr(type(base), "_unsloth_gguf_packed_linear", False):
        from ..kernels.gguf_lora_rows_hip import TYPES
        return "gguf" if base.ggml_type in TYPES and base.input_permutation is None else "other"
    if getattr(type(base), "_unsloth_mxfp4_packed_linear", False) or isinstance(
        getattr(type(base), "weight", None), property
    ):
        return "other"
    weight = getattr(base, "weight", None)
    state = getattr(weight, "quant_state", None)
    if state is not None and getattr(state, "quant_type", None) == "nf4":
        return "nf4"
    plain = type(weight) in (torch.Tensor, torch.nn.Parameter) and state is None
    if plain and weight.dtype is torch.float8_e4m3fn:
        return "fp8"
    return "16bit" if plain and weight.dtype in (torch.float16, torch.bfloat16) else "other"


class rl_generation:
    """Scope of an RL trainer's generate() call (per thread): graphs default on inside it."""

    __slots__ = ()

    def __enter__(self):
        _TLS.rl_depth = getattr(_TLS, "rl_depth", 0) + 1
        if type(self) is rl_generation:
            _TLS.rollout_depth = getattr(_TLS, "rollout_depth", 0) + 1
            if not _ROLLOUT_STOP_CHECK["tried"]:
                install_rollout_stop_check()
        return self

    def __exit__(self, *exc):
        _TLS.rl_depth -= 1
        if type(self) is rl_generation:
            _TLS.rollout_depth -= 1
        return False


def rl_generating():
    """Whether this thread is in an RL trainer's generate() (rl_generation), not Studio scopes."""
    return getattr(_TLS, "rollout_depth", 0) > 0


# transformers >= 5.17 can read the "every sequence finished?" flag one step late (DeferredStopCheck) so the
# host never waits on the device between decode steps, but enables it only on MPS (5.26+: also a compiled CUDA
# forward). RL rollouts on CUDA are device bound (graph replays), and the per-token read stalls the launch
# queue: L4 Qwen3-1.7B GRPO, 8 x 512 tokens, generate 9.80-9.85 -> 9.66-9.70 s (0.6B: -2.5%). The tokens returned are the
# same; when every row stops on EOS one extra step runs (pad tokens, one more sampler draw) and is undone.
# UNSLOTH_ROLLOUT_DEFERRED_STOP=0 keeps transformers' own choice.
_ROLLOUT_STOP_CHECK = {"tried": False, "installed": False, "deferred": 0}


def _rollout_deferred_stop_enabled():
    return os.environ.get("UNSLOTH_ROLLOUT_DEFERRED_STOP", "1") != "0"


def install_rollout_stop_check():
    """Lets DeferredStopCheck defer on CUDA inside rl_generation(); a no-op without it (transformers < 5.17)."""
    _ROLLOUT_STOP_CHECK["tried"] = True
    try:
        import inspect
        from transformers.generation import utils as generation_utils
    except Exception:
        return False
    cls = getattr(generation_utils, "DeferredStopCheck", None)
    original = getattr(cls, "is_supported", None) if cls is not None else None
    if original is None or not isinstance(
        inspect.getattr_static(cls, "is_supported"), staticmethod
    ):
        return False
    if getattr(original, "_unsloth_rollout_stop_check", False):
        _ROLLOUT_STOP_CHECK["installed"] = True
        return True
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return False
    if not {"device", "cache", "cache_is_returned", "is_assistant"} <= set(signature.parameters):
        return False
    # 5.26+ already defers a compiled CUDA forward: answer as that, so its cache rules (no linear attention or
    # compressed layers in a returned cache) apply unchanged.
    has_compiled = "is_compiled" in signature.parameters

    def is_supported(*args, **kwargs):
        if original(*args, **kwargs):
            return True
        if not rl_generating() or not _rollout_deferred_stop_enabled():
            return False
        try:
            bound = signature.bind(*args, **kwargs).arguments
        except TypeError:
            return False
        device = bound.get("device")
        cache = bound.get("cache")
        # A returned cache must roll back the extra step: the fast decode path's tuple cannot (transformers raises on it).
        if (
            cache is not None
            and bound.get("cache_is_returned", False)
            and not getattr(cache, "is_croppable", False)
        ):
            return False
        if has_compiled:
            if getattr(device, "type", None) != "cuda" or bound.get("is_compiled", False):
                return False
            bound["is_compiled"] = True
            if not original(**bound):
                return False
            _ROLLOUT_STOP_CHECK["deferred"] += 1
            return True
        if getattr(device, "type", None) != "cuda" or bound.get("is_assistant", False):
            return False
        _ROLLOUT_STOP_CHECK["deferred"] += 1
        return True

    is_supported._unsloth_rollout_stop_check = True
    is_supported.__wrapped__ = original
    cls.is_supported = staticmethod(is_supported)
    _ROLLOUT_STOP_CHECK["installed"] = True
    return True


# Native Windows CUDA capture is unverified: Studio default off there (=1 still forces).
_STUDIO_DEFAULT_OK = sys.platform != "win32"


class studio_generation(rl_generation):
    """Per-thread scope for Studio's chat generate(): graphs default on, freed on unload (release())."""

    __slots__ = ("_entered",)

    def __enter__(self):
        self._entered = _STUDIO_DEFAULT_OK
        return super().__enter__() if self._entered else self

    def __exit__(self, *exc):
        return super().__exit__(*exc) if self._entered else False


class generate_scope(studio_generation):
    """Per-thread scope of plain model.generate(): graphs default on, as in Studio."""

    __slots__ = ()


class eager_scope:
    """Per-thread: force eager decode (the OOM redo in generate())."""

    __slots__ = ()

    def __enter__(self):
        _TLS.eager = getattr(_TLS, "eager", 0) + 1
        return self

    def __exit__(self, *exc):
        _TLS.eager -= 1
        return False


class plan_scope:
    """Per-thread: the decode plan ("graph" / "eager") Unsloth's generate() chose for the call it runs."""

    __slots__ = ("plan", "_saved", "stage_prefill", "_call")

    def __init__(
        self,
        plan,
        stage_prefill = False,
    ):
        self.plan = plan
        self.stage_prefill = stage_prefill

    def __enter__(self):
        self._saved = getattr(_TLS, "plan", None), getattr(_TLS, "stage_prefill", False)
        _TLS.plan, _TLS.stage_prefill = self.plan, self.stage_prefill
        # What the host has read of this generate() call's inputs: position_bound(), full_mask().
        self._call, _TLS.call = getattr(_TLS, "call", None), {}
        return self

    def __exit__(self, *exc):
        _TLS.plan, _TLS.stage_prefill = self._saved
        _TLS.call = self._call
        return False


def _known(name, model, tensor, single, step, read):
    """What a generate() call read of its inputs, carried forward while rows grow one token per step: a read per token
    makes Python wait for the GPU. None (reads again) on any other step, and outside generate()."""
    call = getattr(_TLS, "call", None)
    if call is None:
        return None
    # Per model: an assistant model can run inside this call.
    key, rows, width = (name, id(model)), tensor.shape[0], tensor.shape[-1]
    seen = call.get(key)
    if single and seen is not None and seen[0] == rows and 0 <= width - seen[1] <= 1:
        value = seen[2] + step * (width - seen[1])
        call[key] = rows, width, value
        return value
    call[key] = rows, width, read()
    return None


def position_bound(model, position_ids, single):
    """One past the largest last position of a generate() step (single: of one token)."""
    return _known(
        "positions", model, position_ids, single, 1, lambda: int(position_ids[..., -1].max()) + 1
    )


def full_mask(model, attention_mask, single):
    """Whether a generate() step's 2D mask has no padding: new tokens only add ones."""
    full = _known(
        "full", model, attention_mask, single, 0, lambda: int((attention_mask == 1).all())
    )
    return None if full is None else bool(full)


def step_positions(position_ids):
    """One past the largest position of a decode step, read on the host unless generate() knows it."""
    end = getattr(position_ids, "_unsloth_position_end", None)
    return int(position_ids.max()) + 1 if end is None else end


def step_sdpa_mask(
    attention_mask,
    input_shape,
    inputs_embeds,
    past_length,
    sliding_window = None,
):
    """_prepare_4d_causal_attention_mask_for_sdpa of a decode step, without its host read where full_mask() knows."""
    from . import _attn_mask_compat as compat

    full = getattr(attention_mask, "_unsloth_full", None)
    length = input_shape[-1] + past_length
    if full is None or input_shape[-1] != 1:
        return compat._prepare_4d_causal_attention_mask_for_sdpa(
            attention_mask, input_shape, inputs_embeds, past_length, sliding_window = sliding_window
        )
    if full and (sliding_window is None or length < sliding_window):
        return None
    dtype = inputs_embeds.dtype
    converter = compat.AttentionMaskConverter(is_causal = True, sliding_window = sliding_window)
    mask = converter.to_4d(attention_mask, 1, dtype = dtype, key_value_length = length)
    if mask.device.type in ("cuda", "xpu"):
        mask = converter._unmask_unattended(mask, min_dtype = torch.finfo(dtype).min)
    return mask


def call_plan():
    """Graph or eager for this thread's generate(), None outside it; policies read this, not enabled()."""
    if torch.compiler.is_compiling():
        return None
    if getattr(_TLS, "eager", 0):
        return "eager"
    return getattr(_TLS, "plan", None)


# Bumped by code that rewrites weights in place without a version bump (the 16-bit LoRA fold writes
# W.data): every captured decode graph is fingerprinted with it, so none outlives such a rewrite.
WEIGHTS_EPOCH = 0


def weights_changed():
    global WEIGHTS_EPOCH
    WEIGHTS_EPOCH += 1


def workspaces_cleared():
    """The cuBLAS workspaces were freed: captured steps used them, so every graph re-captures."""
    global BUFFER_EPOCH, WEIGHTS_EPOCH
    BUFFER_EPOCH += 1
    WEIGHTS_EPOCH += 1


def _watch_cublas_workspaces():
    # Inductor's CUDA graph trees (block CUDA graphs in training, mode="reduce-overhead") free the cuBLAS
    # workspaces around every recording; a kept decode graph would then write memory training reuses.
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is None or getattr(clear, "_unsloth_decode_graphs", False):
        return

    def cleared(*args, **kwargs):
        workspaces_cleared()
        return clear(*args, **kwargs)

    cleared._unsloth_decode_graphs = True
    try:
        torch._C._cuda_clearCublasWorkspaces = cleared
    except Exception:
        pass


_watch_cublas_workspaces()


# torch >= 2.12: destroying a graph frees its capture stream's cuBLAS workspaces (CUDAGraph::reset), which a
# captured step reads by address. Live steps never share a stream, else dropping one breaks the other's replay.
class StreamClaim:
    """A captured step's capture stream ids (ids, not streams: a stream may hold its claim without a cycle)."""

    __slots__ = ("ids", "__weakref__")

    def __init__(self):
        self.ids = []


_CLAIMS = weakref.WeakSet()
_CLAIM_LOCK = threading.Lock()
# torch's stream pools: 32 per priority, round robin.
_STREAM_POOL_TRIES = 64


# Per device, the streams captured on so far, as torch.cuda.Stream arguments (not objects: a stream may hold its claim).
_CAPTURED_ON = {}


def capture_stream(claim, device = None):
    """A stream no other live claim holds, if possible one whose graph is gone: torch keeps the BLAS workspaces of
    every stream used once (8 MB on NVIDIA, 32 MB and more on ROCm), so a new stream per capture adds up.
    New ones: high priority first (torch.cuda.graph() uses the default pool)."""
    index = torch.cuda._utils._get_device_index(device, optional = True)
    with _CLAIM_LOCK:
        used = {i for other in list(_CLAIMS) for i in other.ids}
        known = _CAPTURED_ON.setdefault(index, {})
        for pointer, arguments in known.items():
            if pointer not in used:
                claim.ids.append(pointer)
                _CLAIMS.add(claim)
                return torch.cuda.Stream(**arguments)
        for priority in (-1, 0):
            for _ in range(_STREAM_POOL_TRIES):
                stream = torch.cuda.Stream(device = index, priority = priority)
                if stream.cuda_stream not in used:
                    known[stream.cuda_stream] = {
                        name: getattr(stream, name)
                        for name in ("stream_id", "device_index", "device_type")
                    }
                    claim.ids.append(stream.cuda_stream)
                    _CLAIMS.add(claim)
                    return stream
    raise RuntimeError("Unsloth: every pooled CUDA stream is held by a live decode graph")


# Need = CALIB_WORK x (KV + prefill work) + CALIB_GRAPH_KV x KV. Calibrated on Qwen3-4B QLoRA bs16 x 2048,
# T4: eager peaked 1.14x the estimate; graph capture OOMed at ~12 GiB free (~0.26 x KV extra).
CALIB_WORK = float(os.environ.get("UNSLOTH_DECODE_GRAPH_CALIB_WORK", "1.15"))
CALIB_GRAPH_KV = float(os.environ.get("UNSLOTH_DECODE_GRAPH_CALIB_KV", "0.30"))
# A shape's largest measured footprint x this raises (never lowers) the estimate.
MEASURED_MARGIN = 1.05
EAGER_UNFIT = 0
NEEDS = "_unsloth_decode_needs"


def _call_bytes(
    config,
    bsz,
    prompt,
    dtype,
    increment,
    max_len = 0,
):
    """(cache rows, KV bytes, prefill work bytes), sized like alloc_decode_buffers."""
    try:
        layers = int(config.num_hidden_layers)
        hidden = int(config.hidden_size)
        heads = int(config.num_attention_heads)
        kv_heads = int(getattr(config, "num_key_value_heads", None) or heads)
        head_dim = int(getattr(config, "head_dim", None) or hidden // heads)
        inter = int(getattr(config, "intermediate_size", None) or 4 * hidden)
        vocab = int(getattr(config, "vocab_size", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return None, None, None
    size = torch.empty((), dtype = dtype).element_size()
    rows = _round_up(max(prompt + increment + 1, max_len + 1), BUCKET)
    kv = layers * rows * 2 * bsz * kv_heads * head_dim * size
    tokens = bsz * prompt
    work = tokens * (4 * hidden + 3 * inter + 2 * heads * head_dim) * size + bsz * vocab * 4
    return rows, kv, work


def _allocator(device):
    try:
        stats = torch.cuda.memory_stats_as_nested_dict(device)
        return (
            stats["allocated_bytes"]["all"]["current"],
            stats["reserved_bytes"]["all"]["current"],
            stats["allocated_bytes"]["all"]["peak"],
        )
    except (KeyError, TypeError):
        return (
            torch.cuda.memory_allocated(device),
            torch.cuda.memory_reserved(device),
            torch.cuda.max_memory_allocated(device),
        )


def _free_bytes(device):
    free, _ = torch.cuda.mem_get_info(device)
    allocated, reserved, _ = _allocator(device)
    return free + reserved - allocated


def _empty_cache():
    torch.cuda.empty_cache()


def _alloc_stats(device):
    # Peak is never reset: other code may rely on max_memory_allocated.
    allocated, _, peak = _allocator(device)
    return allocated, peak


def _shape_key(bsz, prompt, max_len):
    # Includes the prompt bucket: a longer prompt has a larger prefill.
    return (bsz, _round_up(prompt + 1, BUCKET), _round_up(max(prompt, max_len) + 1, BUCKET))


def _kept_buffers(model, key, rows):
    """(any buffers kept, bytes of a kept cache for `key` with >= rows); no buffer reference outlives release()."""
    kept, reused = False, 0
    for m in walk_modules(model):
        store = m.__dict__.get("_unsloth_graph_buffers")
        if not store:
            continue
        kept = True
        bufs = store.get(key)
        if bufs is not None and bufs[0].shape[0] >= rows:
            vmm = _vmm_buffer(bufs[0])
            if vmm is None or vmm.awake:  # a sleeping cache must be mapped again: no reuse credit
                reused += bufs[0].numel() * bufs[0].element_size()
    return kept, reused


def can_replay(max_len, prompt):
    """The first decode step is always eager, so <= 2 new tokens never replay; 0 (unknown) may."""
    return not max_len or max_len - prompt > 2


def kept_graph(model, bsz):
    return any(key[0] == bsz for state in _states(model) for key in state.graphs)


def short_call(model, max_len, prompt, bsz):
    """Too short to win back a capture unless a graph of its batch is kept: decode eagerly."""
    if not max_len:
        return False
    left = max_len - prompt - 1
    return left < 2 or (left < CAPTURE_MIN_STEPS and not kept_graph(model, bsz))


def graphable(model):
    """Other model types always decode eagerly, so planning them only costs."""
    return getattr(getattr(model, "config", None), "model_type", None) in _SUPPORTED_MODEL_TYPES


def plan_call(
    model,
    input_ids,
    dtype,
    increment,
    max_len = 0,
    bsz = None,
    eager = False,
    lifted = False,
):
    """Returns (graph, token) or (eager, None); kept graphs are freed first if the call would not
    fit; a too-big call runs eagerly up front, not via OOM redo; eager only makes room"""
    global EAGER_UNFIT
    device = getattr(input_ids, "device", None)
    if (
        not graphable(model)
        or not hasattr(input_ids, "shape")
        or len(input_ids.shape) < 2
        or getattr(device, "type", None) != "cuda"
    ):
        return "graph", None
    bsz, prompt = int(bsz or input_ids.shape[0]), int(input_ids.shape[1])
    if lifted and max_len:
        # offload_layers: a cache that outgrows its first buffers takes the layers' memory (before_cache_growth).
        max_len = min(max_len, prompt + increment)
    rows, kv, work = _call_bytes(model.config, bsz, prompt, dtype, increment, max_len)
    if rows is None:
        return "graph", None
    key = _shape_key(bsz, prompt, max_len)
    measured = model.__dict__.get(NEEDS, {}).get(key)
    # A measurement can only raise the estimate; it includes a reused cache, so reuse is subtracted once.
    estimate = CALIB_WORK * (kv + work) + CALIB_GRAPH_KV * kv
    full = estimate if measured is None else max(estimate, MEASURED_MARGIN * measured)
    kept, reused = _kept_buffers(model, (bsz, dtype, device), rows)
    if eager:
        # Eager decode uses fresh buffers: no graph extra, no kept-cache credit.
        full, reused = CALIB_WORK * (kv + work), 0
    # Cap credit at this call's KV: a larger kept cache cannot also cover prefill.
    reused = min(reused, kv)
    need = full - reused
    free = _free_bytes(device)
    if free < need and (kept or any(state.graphs for state in _states(model))):
        release(model)
        _empty_cache()
        free = _free_bytes(device)
        reused = 0
        need = full
    if eager:
        return "eager", None
    if free < need:
        EAGER_UNFIT += 1
        return "eager", None
    return "graph", (key, device, *_alloc_stats(device), reused)


def record_need(model, token):
    """Store the largest graphed footprint per shape (peak delta + reused kept cache). The peak is never
    reset, so a call that did not raise it is skipped."""
    if token is None:
        return
    key, device, start, peak_before, reused = token
    peak = _alloc_stats(device)[1]
    if peak > peak_before:
        needs = model.__dict__.setdefault(NEEDS, {})
        needs[key] = max(needs.get(key, 0), peak - start + reused)


def decode_batch(
    bsz,
    kwargs,
    generation_config = None,
):
    """Batch size generate() decodes at: prompts x num_beams, else x num_return_sequences; kwargs win."""
    config = kwargs.get("generation_config", None) or generation_config

    def get(name):
        value = kwargs.get(name, None)
        if value is None:
            value = getattr(config, name, None)
        try:
            return max(1, int(value or 1))
        except (TypeError, ValueError):
            return 1

    beams = get("num_beams")
    return bsz * (beams if beams > 1 else get("num_return_sequences"))


def decode_batch_used(model):
    for module in model.modules():
        d = module.__dict__
        store = d.get("_unsloth_graph_buffers")
        paged = d.get("paged_attention")
        if store and paged is not None:
            for key, bufs in store.items():
                if bufs[0] is paged:
                    return key[0]
    return None


_OOM_WARNED = False
EAGER_REDOS = 0
HELD = "_unsloth_decode_held"
KEEP_CASTS = "_unsloth_decode_keep_casts"


def generate_with_fallback(
    model,
    generate,
    graphs,
    args,
    kwargs,
    fold = None,
):
    """On a graph-mode OOM, free graphs and redo once eagerly; caller streamer / past_key_values /
    stopping_criteria / logits_processor may hold failed-attempt state, so those re-raise.
    fold(retry): the LoRA fold scope of one attempt, exited (weights restored) before the redo."""
    global _OOM_WARNED, EAGER_REDOS

    def attempt(retry):
        with fold(retry) if fold is not None else contextlib.nullcontext():
            return generate(*args, **kwargs)

    try:
        return attempt(False)
    except torch.cuda.OutOfMemoryError:
        graphed = graphs and graphable(model)
        if (
            # Eager: redone only to free int8 GGUF LoRA codes a training-time generate() or rollout kept.
            not (graphed or _holds_gguf_int8_codes(model))
            or kwargs.get("streamer", None) is not None
            or kwargs.get("past_key_values", None) is not None
            # transformers 5.24 spells the caller cache cache=.
            or kwargs.get("cache", None) is not None
            or not all(
                getattr(c, "_unsloth_restartable", False)
                for c in (kwargs.get("stopping_criteria", None) or ())
            )
            or kwargs.get("logits_processor", None)
        ):
            raise
    if graphed and not _OOM_WARNED:
        _OOM_WARNED = True
        import warnings
        warnings.warn(
            "Unsloth: generate() ran out of GPU memory with CUDA-graph decode; freed the decode graphs "
            "and buffers and decoded this call eagerly (UNSLOTH_DECODE_CUDA_GRAPHS=0 always decodes eagerly).",
            stacklevel = 3,
        )
    release_for_training(model, force = True)
    try:
        # Int8 GGUF LoRA codes kept through a training-time generate() go too; for_training prepares them again.
        from .gguf_packed import drop_gguf_int8_codes
        drop_gguf_int8_codes(model, force = True)
    except ImportError:
        pass
    _empty_cache()
    EAGER_REDOS += 1
    with eager_scope():
        return attempt(True)


def _holds_gguf_int8_codes(model):
    try:
        from .gguf_packed import holds_gguf_int8_codes
    except ImportError:
        return False
    return holds_gguf_int8_codes(model)


def keep_only(model, bsz = None):
    used = decode_batch_used(model)
    if used is not None:
        bsz = used
    if bsz is None:
        return False
    dropped = False
    for module in walk_modules(model):
        store = module.__dict__.get("_unsloth_graph_buffers")
        if store:
            for key in [k for k in store if k[0] != bsz]:
                bufs = store.pop(key)
                dropped = True
                if module.__dict__.get("paged_attention") is bufs[0]:
                    for name in _BUFFER_NAMES:
                        module.__dict__.pop(name, None)
        state = module.__dict__.get("_unsloth_decode_graphs")
        if state is not None:
            for key in [k for k in state.graphs if k[0] != bsz]:
                del state.graphs[key]
                dropped = True
            if not state.graphs:
                state.pool = None
    return dropped


def release_if_training(model):
    """Run from the training forward: training can resume without for_training() (e.g. sampling in a
    trainer callback), so this is the only place guaranteed to free kept graphs (unless kept_for_training)."""
    if model.__dict__.pop(HELD, False):
        return release_for_training(model)
    return False


def static():
    """The _StepStatics of a graph-mode step running on this thread, else None (eager)."""
    if torch.compiler.is_compiling():
        return None
    return getattr(_TLS, "statics", None)


def register_attention(fn):
    """Marks a decode attention function as reading static() (device slot, eager core split)."""
    _SUPPORTED_ATTENTION.add(fn)
    return fn


def _round_up(n, m):
    return -(-n // m) * m


def decode_cache_rows(
    prompt,
    new_tokens,
    increment = KV_CACHE_INCREMENT,
):
    """Upper bound on the KV-cache rows per layer that alloc_decode_buffers / resize_decode_buffers hold
    for one call of `prompt` + `new_tokens`: the first allocation (increment + prompt + 1, however few
    tokens are generated), grown by `increment` until the last token fits, rounded up to the graph
    BUCKET, plus one more increment for the growth step (resize_ holds the old and new cache at once)."""
    prompt, new_tokens, increment = int(prompt), max(0, int(new_tokens)), int(increment)
    rows = increment + prompt + 1
    need = prompt + new_tokens + 1
    if need > rows:
        rows += _round_up(need - rows, increment)
    return _round_up(rows, BUCKET) + increment


class _StepStatics:
    """What a graph-mode step reads instead of host state: the device cache slot, the RoPE table
    length, and (per replayed step) the true KV length + mask for the eager attention cores.
    attention(fn) is the split point: eager it runs fn, capturing it closes the current segment."""

    __slots__ = (
        "rope_len",
        "slot",
        "kv_len",
        "mask",
        "attention",
        "span",
        "keep",
        "drop",
        "embeds",
    )

    def __init__(
        self,
        rope_len,
        slot,
        span = None,
        keep = None,
        drop = None,
        embeds = None,
    ):
        self.rope_len = rope_len
        self.slot = slot
        self.kv_len = None
        self.mask = None
        self.attention = _run_now
        # Whole-step cache rows read; bool keep [bsz, 1, 1, rows] refilled before every replay.
        self.span = span
        self.keep = keep
        # ~keep, so the graph does not invert it once per layer; None: kernels/decode_attention.py attends.
        self.drop = drop
        self.embeds = embeds


def _run_now(fn):
    return fn()


def _no_inference_tensors():
    # Persistent buffers outlive the generate() inference_mode; inference tensors could not be
    # written by a later decode run under no_grad only.
    import contextlib

    if not torch.is_inference_mode_enabled():
        return contextlib.nullcontext()
    stack = contextlib.ExitStack()
    stack.enter_context(torch.inference_mode(False))
    stack.enter_context(torch.no_grad())
    return stack


def _stage_prefill_kv(attn, kv):
    """Write a layer's prefill KV into its warm decode buffer and return views of it; else return kv."""
    if not getattr(_TLS, "stage_prefill", False):
        return kv
    store = getattr(attn, "_unsloth_graph_buffers", None)
    if not store or not isinstance(kv, tuple) or len(kv) != 2:
        return kv
    k, v = kv
    if not (isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        return kv
    if k.ndim != 4 or v.shape != k.shape or v.device != k.device or v.dtype != k.dtype:
        return kv
    bsz, heads, length, width = k.shape
    bufs = store.get((bsz, k.dtype, k.device))
    if bufs is None:
        return kv
    paged = bufs[0]
    need = max(length + KV_CACHE_INCREMENT + 1, MAX_LEN_HINT + 1 if PREALLOC else 0)
    if paged.shape[0] < _round_up(need, BUCKET) or paged.shape[1:] != (2, bsz, heads, width):
        return kv
    vmm = _vmm_buffer(paged)
    if vmm is not None and not vmm.awake:
        return kv
    keys = paged[:length, 0].permute(1, 2, 0, 3)
    values = paged[:length, 1].permute(1, 2, 0, 3)
    return keys.copy_(k), values.copy_(v)


def alloc_decode_buffers(
    attn, K1, V1, bsz, n_heads, n_kv_heads, head_dim, hidden_size, dtype, device, increment
):
    """The decode buffers the first decode step allocates. Eager (graphs off) is unchanged; with
    graphs on they persist per (bsz, dtype, device) and are sized for the whole generate() call."""
    global BUFFER_EPOCH, GENERATION_EPOCH
    seq_len = K1.shape[-2]
    attention_size = n_heads * head_dim
    config = getattr(attn, "config", None)
    if not enabled() or getattr(config, "model_type", None) not in _SUPPORTED_MODEL_TYPES:
        attn.paged_attention = torch.empty(
            (increment + seq_len + 1, 2, bsz, n_kv_heads, head_dim),
            dtype = dtype,
            device = device,
        )
        attn.paged_attention_K = attn.paged_attention[:, 0]
        attn.paged_attention_V = attn.paged_attention[:, 1]
        attn.paged_attention_K[:seq_len] = K1.permute(2, 0, 1, 3)
        attn.paged_attention_V[:seq_len] = V1.permute(2, 0, 1, 3)
        attn.temp_QA = torch.empty((2, bsz, 1, attention_size), dtype = dtype, device = device)
        attn.temp_KV = torch.empty((2, bsz, 1, n_kv_heads * head_dim), dtype = dtype, device = device)
        attn.RH_Q = torch.empty((bsz, n_heads, 1, head_dim), dtype = dtype, device = device)
        # Mistral Nemo 12b has weird dimensions.
        if attention_size != hidden_size:
            attn.temp_O = torch.empty((bsz, 1, hidden_size), dtype = dtype, device = device)
        else:
            attn.temp_O = attn.temp_QA[1][:, :, :hidden_size]
        # Row stride kept a multiple of 8 so the grouped decode bmm stays on the fast cuBLAS path.
        attn.attention = torch.empty(
            (bsz, n_heads, 1, increment + seq_len + (-seq_len) % 8),
            dtype = dtype,
            device = device,
        )
    else:
        rows = _round_up(max(increment + seq_len + 1, MAX_LEN_HINT + 1), BUCKET)
        if not PREALLOC:
            # Start at the eager size; resize_decode_buffers grows it.
            rows = min(rows, _round_up(increment + seq_len + 1, BUCKET))
        store = attn.__dict__.get("_unsloth_graph_buffers")
        if store is None:
            store = attn._unsloth_graph_buffers = {}
        key = (bsz, dtype, device)
        bufs = store.get(key)
        if bufs is None or bufs[0].shape[0] < rows:
            # Evict before allocating so old and new caches are never both held (peak memory).
            if bufs is not None or len(store) >= 2:
                store.clear()
                for name in _BUFFER_NAMES:
                    attn.__dict__.pop(name, None)
                bufs = None
                BUFFER_EPOCH += 1
            with _no_inference_tensors():
                # Zeroed: graphs read every row; masked V*0 is NaN for uninitialised NaN/inf.
                paged = _vmm_zeros((rows, 2, bsz, n_kv_heads, head_dim), dtype, device)
                if paged is None:
                    paged = torch.zeros(
                        (rows, 2, bsz, n_kv_heads, head_dim), dtype = dtype, device = device
                    )
                temp_QA = torch.empty((2, bsz, 1, attention_size), dtype = dtype, device = device)
                temp_KV = torch.empty(
                    (2, bsz, 1, n_kv_heads * head_dim), dtype = dtype, device = device
                )
                RH_Q = torch.empty((bsz, n_heads, 1, head_dim), dtype = dtype, device = device)
                if attention_size != hidden_size:
                    temp_O = torch.empty((bsz, 1, hidden_size), dtype = dtype, device = device)
                else:
                    temp_O = temp_QA[1][:, :, :hidden_size]
                scores = torch.empty((bsz, n_heads, 1, rows), dtype = dtype, device = device)
            bufs = store[key] = (paged, temp_QA, temp_KV, RH_Q, temp_O, scores)
        elif not _vmm_wake(bufs[0]) and FULL:
            # Zero rows a whole-step graph reads past seq_len (NaN * 0 = NaN) unless just woken
            bufs[0][seq_len:].zero_()
        paged, temp_QA, temp_KV, RH_Q, temp_O, scores = bufs
        # New sequence re-checks fingerprint (adapters toggled/merged, also outside generate())
        GENERATION_EPOCH += 1
        attn.paged_attention = paged
        attn.paged_attention_K = paged[:, 0]
        attn.paged_attention_V = paged[:, 1]
        # A staged prefill (_stage_prefill_kv) already wrote the prefix in place: skip the self copy.
        for dst, src in (
            (attn.paged_attention_K[:seq_len], K1),
            (attn.paged_attention_V[:seq_len], V1),
        ):
            src = src.permute(2, 0, 1, 3)
            if not (
                src.data_ptr() == dst.data_ptr()
                and src.shape == dst.shape
                and src.stride() == dst.stride()
            ):
                dst.copy_(src)
        attn.temp_QA, attn.temp_KV, attn.RH_Q, attn.temp_O, attn.attention = (
            temp_QA,
            temp_KV,
            RH_Q,
            temp_O,
            scores,
        )
    attn.scalar = 1.0 / math.sqrt(head_dim)  # as the eager code always computed it
    attn.half_head_dim = head_dim // 2


def _grown_rows(rows, increment):
    # Each growth re-captures: double, capped at the hint, so O(log n) re-captures.
    grown = max(rows + increment, 2 * rows)
    if MAX_LEN_HINT + 1 > rows:
        grown = min(grown, MAX_LEN_HINT + 1)
    return _round_up(grown, BUCKET)


def cache_growth(attn):
    """(rows now, rows after the next resize_decode_buffers, bytes per row) of `attn`'s KV cache, or None without one."""
    paged = attn.__dict__.get("paged_attention")
    if paged is None:
        return None
    rows = paged.shape[0]
    store = attn.__dict__.get("_unsloth_graph_buffers") or {}
    graph_backed = any(bufs[0] is paged for bufs in store.values())
    grown = _grown_rows(rows, KV_CACHE_INCREMENT) if graph_backed else rows + KV_CACHE_INCREMENT
    return rows, grown, paged[0].numel() * paged.element_size()


def kept_cache_rows(attn, bsz):
    """KV cache rows a new call of this batch size finds already allocated (kept graphs)."""
    store = attn.__dict__.get("_unsloth_graph_buffers") or {}
    return max((bufs[0].shape[0] for key, bufs in store.items() if key[0] == bsz), default = 0)


def grow_layer_cache(attn, past_key_values, index):
    """The next growth of one layer's KV cache ahead of its step, into new buffers: running out of memory changes
    nothing. The step's views of the old cache move along, or its memory would stay until the last layer has grown."""
    _, _, bsz, n_kv_heads, head_dim = attn.paged_attention.shape
    seq_len = past_key_values[index][0].shape[-2]
    resize_decode_buffers(
        attn, KV_CACHE_INCREMENT, bsz, attn.attention.shape[1], n_kv_heads, head_dim, in_place = False,
    )  # fmt: skip
    if isinstance(past_key_values, list):
        past_key_values[index] = tuple(
            kv[:seq_len].permute(1, 2, 0, 3)
            for kv in (attn.paged_attention_K, attn.paged_attention_V)
        )


def drop_graphs(model):
    """Frees the captured steps ahead of a cache growth, which would drop them anyway; the buffers stay."""
    for state in _states(model):
        state.clear()


def resize_decode_buffers(
    attn,
    increment,
    bsz,
    n_heads,
    n_kv_heads,
    head_dim,
    in_place = True,
):
    """The eager growth of the KV cache by `increment` rows (new rows zeroed with graphs on)."""
    global BUFFER_EPOCH
    rows = attn.paged_attention.shape[0]
    store = attn.__dict__.get("_unsloth_graph_buffers") or {}
    graph_backed = any(bufs[0] is attn.paged_attention for bufs in store.values())
    if graph_backed:
        increment = _grown_rows(rows, increment) - rows
    old = attn.paged_attention
    scores = (bsz, n_heads, 1, attn.attention.shape[-1] + increment)
    if in_place and _vmm_buffer(old) is None:
        old.resize_((rows + increment, 2, bsz, n_kv_heads, head_dim))
        attn.attention.resize_(scores)
    else:
        # A VMM range cannot resize_: a new cache (new addresses, as resize_ gives), the rows copied over.
        shape = (rows + increment, 2, bsz, n_kv_heads, head_dim)
        with _no_inference_tensors():
            grown = _vmm_zeros(shape, old.dtype, old.device) if graph_backed else None
            if grown is None:
                grown = torch.zeros(shape, dtype = old.dtype, device = old.device)
            scores = torch.empty(scores, dtype = attn.attention.dtype, device = old.device)
        grown[:rows].copy_(old)
        for key, bufs in list(store.items()):
            if bufs[0] is old:
                store[key] = (grown, *bufs[1:-1], scores)
        attn.paged_attention, attn.attention = grown, scores
    attn.paged_attention_K = attn.paged_attention[:, 0]
    attn.paged_attention_V = attn.paged_attention[:, 1]
    if graph_backed:
        attn.paged_attention[rows:].zero_()
        BUFFER_EPOCH += 1


def _vmm_module():
    try:
        from . import _decode_vmm
    except ImportError:
        return None
    return _decode_vmm


def _vmm_zeros(shape, dtype, device):
    """Graph-mode KV cache on CUDA virtual memory (sleeps through training), else None."""
    V = _vmm_module()
    return None if V is None else V.zeros(shape, dtype, device)


def _vmm_buffer(tensor):
    V = _vmm_module()
    return None if V is None else V.buffer_of(tensor)


def _vmm_wake(tensor):
    V = _vmm_module()
    return False if V is None else V.wake(tensor)


def _sleep_buffers(model, modules = None):
    """Unmaps the pages of every VMM KV cache the kept graphs read (addresses stay). False, sleeping none, if
    a caller still views one of them."""
    V = _vmm_module()
    if V is None:
        return True
    caches = [
        bufs[0]
        for module in modules or walk_modules(model)
        for bufs in (module.__dict__.get("_unsloth_graph_buffers") or {}).values()
        if V.buffer_of(bufs[0]) is not None
    ]
    if any(V.in_use(t) for t in caches):
        return False
    for t in caches:
        V.sleep(t)
    return True


def start_generation(max_len):
    global GENERATION_EPOCH, MAX_LEN_HINT
    GENERATION_EPOCH += 1
    MAX_LEN_HINT = max(0, int(max_len or 0))


def worth_capturing(kv_len):
    """CAPTURE_MIN_STEPS steps left at kv_len; unknown length (0): yes."""
    if MAX_LEN_HINT <= 0:
        return True
    return MAX_LEN_HINT - kv_len + 1 >= CAPTURE_MIN_STEPS


def end_generation():
    global MAX_LEN_HINT
    MAX_LEN_HINT = 0


class _ModelGraphs:
    def __init__(self):
        self.graphs = {}
        self.statics = {}
        self.pool = None
        self.stream = None
        self.fingerprint = None
        self.generation_epoch = -1
        self.optimizer_steps = -1
        self.buffer_epoch = -1
        self.disabled = None
        self.ineligible_epoch = None
        self.rope_len = None
        self.captures = 0
        self.replays = 0
        self.eager_steps = 0
        self.short_skips = 0
        # K._OPTIMIZER_STEPS when training last took the decode memory back (keep_for_training).
        self.released_at = None
        self.host_embedding = None
        # Padded batches: why their graph is off, and (generate() call, buffer, length) of the padding on the GPU.
        self.padded_off = None
        self.padding = None

    def clear(self):
        self.graphs.clear()
        self.fingerprint = None
        # A pool whose graphs are all freed is released by the allocator: never reuse its handle.
        self.pool = None


def _state(model):
    state = model.__dict__.get("_unsloth_decode_graphs")
    if state is None:
        state = model.__dict__["_unsloth_decode_graphs"] = _ModelGraphs()
    return state


_BUFFER_NAMES = (
    "paged_attention",
    "paged_attention_K",
    "paged_attention_V",
    "temp_QA",
    "temp_KV",
    "RH_Q",
    "temp_O",
    "attention",
)


def _states(model):
    # The state lives on the CausalLM the decode forward runs on, under any PEFT wrapper.
    for module in model.modules():
        state = module.__dict__.get("_unsloth_decode_graphs")
        if state is not None:
            yield state


def invalidate(model):
    """Drops captured steps (they re-capture on the next decode); buffers stay."""
    global BUFFER_EPOCH
    for state in _states(model):
        state.clear()
        state.disabled = None
    for module in model.modules():
        generic = module.__dict__.get("_unsloth_generic_decode_graphs")
        if generic is not None:
            generic.invalidate()
    BUFFER_EPOCH += 1


def release(model, modules = None):
    global BUFFER_EPOCH
    found = False
    for module in modules or walk_modules(model):
        d = module.__dict__
        d.pop(HELD, None)
        d.pop(KEEP_CASTS, None)
        state = d.get("_unsloth_decode_graphs")
        if state is not None:
            found = True
            state.clear()
            state.statics.clear()
            # Decided against the buffers / pool just dropped: the next decode re-checks.
            state.disabled = None
        generic = d.get("_unsloth_generic_decode_graphs")
        if generic is not None:
            generic.invalidate()
        if "_unsloth_graph_buffers" in d:
            found = True
            del d["_unsloth_graph_buffers"]
            for name in _BUFFER_NAMES:
                d.pop(name, None)
    if found:
        BUFFER_EPOCH += 1


def release_for_training(model, force = False):
    """Frees KV memory for training; graphs stay if keep_for_training() allows (unless force), but
    the eager decode buffers always go; returns whether graphs were released"""
    modules = walk_modules(
        model
    )  # one list for all questions below: for_training() asks them in every GRPO step
    keep = not force and keep_for_training(model, modules)
    if not keep:
        steps = _optimizer_steps()
        for state in _all_states(model, modules):
            # The next training step runs without the decode memory: its peak is what auto mode weighs.
            state.released_at = steps
        release(model, modules)
    for module in modules:
        d = module.__dict__
        if "paged_attention" in d:
            # Buffers live in the store; the training forward sees the module as after a release (same compiled block).
            for name in _BUFFER_NAMES:
                d.pop(name, None)
    if keep and not _sleep_buffers(model, modules):
        # A caller still views a VMM cache (e.g. returned past_key_values): release as before.
        release(model, modules)
        keep = False
    model.__dict__[KEEP_CASTS] = keep
    return not keep


# 0 never, 1 always, auto (default) only after a training step ran without them and peak plus their
# bytes fit KEEP_FREE_FRACTION of free memory
KEEP_FREE_FRACTION = float(os.environ.get("UNSLOTH_DECODE_GRAPHS_KEEP_FREE_FRACTION", "0.5"))
KEEP_DECISIONS = {"kept": 0, "released": 0}


# Graphs kept while KV caches sleep need resident temporaries under this fraction of the card.
KEEP_RESIDUAL_FRACTION = float(os.environ.get("UNSLOTH_DECODE_GRAPHS_KEEP_RESIDUAL", "0.01"))


def _sleepable(model, modules = None):
    return any(
        _vmm_buffer(bufs[0]) is not None
        for module in modules or walk_modules(model)
        for bufs in (module.__dict__.get("_unsloth_graph_buffers") or {}).values()
    )


def _total_bytes(device):
    return torch.cuda.get_device_properties(device).total_memory


def _optimizer_steps():
    try:
        from ..kernels import utils as K
    except ImportError:
        return None
    return K._OPTIMIZER_STEPS


def _all_states(model, modules = None):
    for module in modules or walk_modules(model):
        d = module.__dict__
        for name in ("_unsloth_decode_graphs", "_unsloth_generic_decode_graphs"):
            state = d.get(name)
            if state is not None:
                yield state


def _held(model, modules = None):
    """(bytes, device) of what kept graphs address: graph decode buffers and kept StaticCaches."""
    total, device, seen = 0, None, set()

    def add(t):
        nonlocal total, device
        if isinstance(t, torch.Tensor) and t.is_cuda:
            key = (t.untyped_storage().data_ptr(), t.device)
            if key not in seen:
                seen.add(key)
                total += t.untyped_storage().nbytes()
                device = t.device

    for module in modules or walk_modules(model):
        d = module.__dict__
        for bufs in (d.get("_unsloth_graph_buffers") or {}).values():
            for t in bufs:
                if _vmm_buffer(t) is None:
                    add(t)
                elif t.is_cuda:
                    device = t.device  # VMM caches sleep through training: not held
        generic = d.get("_unsloth_generic_decode_graphs")
        kept = getattr(generic, "kept", None)
        for layer in getattr(kept, "layers", ()) or ():
            for value in vars(layer).values():
                add(value)
    return total, device


def keep_for_training(model, modules = None):
    """Whether captured decode graphs (and the buffers they read) may stay through the next training step."""
    mode = os.environ.get("UNSLOTH_DECODE_GRAPHS_KEEP_FOR_TRAINING", "auto")
    if mode == "0":
        return False
    modules = modules or walk_modules(model)
    if not any(getattr(state, "graphs", None) for state in _all_states(model, modules)):
        return False
    try:
        held, device = _held(model, modules)
        if device is None:
            return False
        if mode == "1":
            KEEP_DECISIONS["kept"] += 1
            return True
        if not any(
            getattr(m.__dict__.get("_unsloth_decode_graphs"), "graphs", None) for m in modules
        ):
            # FastModel graphs: keeping the StaticCache through the step costs memory, re-capturing costs nothing measurable.
            KEEP_DECISIONS["released"] += 1
            return False
        if _sleepable(model, modules) and held <= KEEP_RESIDUAL_FRACTION * _total_bytes(device):
            # The KV caches sleep (pages back to training); what stays is small: keep from the first round.
            KEEP_DECISIONS["kept"] += 1
            return True
        steps = _optimizer_steps()
        released = [getattr(state, "released_at", None) for state in _all_states(model, modules)]
        if steps is None or not any(r is not None and steps > r for r in released):
            KEEP_DECISIONS["released"] += 1
            return False
        allocated, _, peak = _allocator(device)
        # Training needs (peak - allocated + held) beyond what is allocated now (it last ran without them).
        fits = peak - allocated + held <= KEEP_FREE_FRACTION * _free_bytes(device)
    except Exception:
        fits = False
    KEEP_DECISIONS["kept" if fits else "released"] += 1
    return fits


def _ident(t):
    """What a captured step bakes in about a tensor: its address, dtype and shape (not its values)."""
    if t is None or not isinstance(t, torch.Tensor):
        return None
    return (t.data_ptr(), t.dtype, tuple(t.shape))


# Values of a quant state that hold no tensor (torch.Size: numbers).
_NO_TENSORS = frozenset((type(None), bool, int, float, str, torch.dtype, torch.device, torch.Size))


def _held_idents(value, depth, found):
    if isinstance(value, torch.Tensor):
        found.append(_ident(value))
        return
    if not depth:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            if type(item) not in _NO_TENSORS:
                _held_idents(item, depth - 1, found)
    elif not isinstance(value, (type, torch.nn.Module)):
        for name, item in getattr(value, "__dict__", {}).items():
            # Underscored: our own launch plans and keys, rebuilt without the weight moving.
            if type(item) not in _NO_TENSORS and not name.startswith("_"):
                _held_idents(item, depth - 1, found)


def _quant_ident(state):
    """The address of every tensor a weight's quant state holds: scales, codebooks, the second level of a double
    quantized weight, int8 / fp8 codes. A weight that is rebuilt between rollouts (a tensor parallel replica) can
    land on its old address while one of these does not. A state without tensors: its identity."""
    found = []
    _held_idents(state, 3, found)
    return tuple(found) or id(state)


def _host_embedding(model):
    """Host-RAM input embedding, or None. Graphs cannot record its lookup; _fill_embeds runs it before each replay."""
    received = getattr(model, "_unsloth_stage_input", None)
    if received is not None:
        return received  # a pipeline stage after the first (pp_driver): the hidden states the stage before sent
    if os.environ.get("UNSLOTH_DECODE_HOST_EMBEDDING_GRAPHS", "1") == "0":
        return None
    from ._generic_decode_graphs import _offloaded_input_embedding

    return _offloaded_input_embedding(model)


def _fill_embeds(state, s, input_ids):
    rows = state.host_embedding(input_ids).detach()
    embeds = s.get("embeds")
    if embeds is None or embeds.shape != rows.shape or embeds.dtype != rows.dtype:
        if embeds is not None:
            # Graphs captured against the old buffer would read freed memory.
            state.graphs.clear()
            state.pool = None
        with _no_inference_tensors():
            embeds = s["embeds"] = torch.empty(
                rows.shape, dtype = rows.dtype, device = input_ids.device
            )
    embeds.copy_(rows)


def _fingerprint(
    model,
    layers,
    rope_len,
    refresh = False,
):
    """What a captured step baked in; None if not graphable. refresh updates LoRA decode casts."""
    from ..kernels import utils as K

    items = []
    devices = set()
    # The captured step never reads an int8-decoded host master; the codes' addresses are fingerprinted below.
    host_masters = _int8_decode_masters(model, K) if K._INT8_DECODE else ()
    host = _host_embedding(model)
    host_rows = {id(p) for p in host.parameters()} if host is not None else ()
    for p in model.parameters():
        if id(p) in host_rows:
            items.append("host embedding")
            continue
        if p.device.type == "cpu" and id(p) in host_masters:
            items.append((p.data_ptr(), p.dtype, p.shape))
            continue
        devices.add(p.device)
        items.append((p.data_ptr(), p.dtype, p.shape))
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        return None
    compute_dtype = None
    seen_rope = set()
    for layer in layers:
        attn = layer.self_attn
        for owner in (attn, getattr(layer, "mlp", None)):
            for name in _PROJ_NAMES:
                proj = getattr(owner, name, None)
                if proj is None:
                    continue
                if (
                    K._has_non_lora_adapter(proj)
                    or K._has_multiple_active_adapters(proj)
                    or K._has_active_dora_adapter(proj)
                    or K._has_active_lora_bias(proj)
                    or K._has_packed_qweight(proj)
                ):
                    return None
                W, W_quant, A, B, S, bias = K.get_lora_parameters_bias(proj)
                cast = getattr(A, "_fast_lora", None) if A is not None else None
                if refresh and cast is not None:
                    K._fast_lora_weights(A, B, cast[1].dtype)
                    cast = getattr(A, "_fast_lora", None)
                items.append(
                    (
                        W.data_ptr(),
                        _quant_ident(W_quant),
                        _ident(A),
                        _ident(B),
                        S,
                        bias.data_ptr() if bias is not None else None,
                        None if cast is None else (cast[1].data_ptr(), cast[2].data_ptr()),
                    )
                )
                if id(W) in host_masters:
                    items.append((W_quant.wq.data_ptr(), W_quant.ws.data_ptr()))
        rope = getattr(attn, "rotary_emb", None)
        if rope is not None and id(rope) not in seen_rope:
            seen_rope.add(id(rope))
            index = next(iter(devices)).index or 0
            cos, sin = rope.get_cached(rope_len, index)
            items.append((cos.data_ptr(), sin.data_ptr(), cos.shape[0]))
    # Every adapter-aware module outside the projections too (embeddings, lm_head, modules_to_save):
    # their enabled / active / merged state picks the branch a captured step baked in.
    adapters = _adapter_state(model)
    if adapters is None:
        return None
    items.extend(adapters)
    # Graphs read weights by address; no version counter; in-place edits replay after refresh.
    items.append(WEIGHTS_EPOCH)
    return tuple(items)


def _int8_decode_masters(model, K):
    out = set()
    for module in model.modules():
        state = module.__dict__.get("_unsloth_fp8_lora")
        if (
            type(state) is K._Int8LoRABaseState
            and state.offloaded
            and state.wq is not None
            and state.wq.is_cuda
            and K._int8_decode_mod.device_supported(state.wq.device)
        ):
            out.add(id(module.weight))
    return out


def _adapter_state(model):
    items = []
    for module in walk_modules(model):
        if hasattr(module, "disable_adapters") or hasattr(module, "active_adapter"):
            try:
                active = (
                    module.active_adapters
                    if hasattr(module, "active_adapters")
                    else module.active_adapter
                )
                items.append(
                    (
                        id(module),
                        getattr(module, "disable_adapters", None),
                        tuple(active) if isinstance(active, (list, tuple)) else active,
                        getattr(module, "merged", None),
                    )
                )
            except Exception:
                return None
    return items


def _eligible(model, layers):
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) not in _SUPPORTED_MODEL_TYPES:
        return "model type"
    swap = getattr(layers, "_unsloth_block_swap", None)
    # `lifted`: every offloaded layer is in GPU memory for this generate (_decode_promote).
    if swap is not None and getattr(swap, "lifted", False) is not True:
        return "block swap"
    # Accelerate-offloaded weights are onloaded per forward at fresh addresses; a replay would read freed ones.
    if any("_unsloth_accelerate_onload" in m.__dict__ for m in (model, *layers)):
        return "accelerate offload"
    return None


def _full_span(
    model,
    kv_len,
    cap,
    bsz = 1,
):
    """The cache rows a whole-step graph attends over, or None for the segmented capture."""
    if not FULL or bsz > FULL_MAX_BSZ:
        return None
    sliding_window = getattr(model.config, "sliding_window", None)
    if sliding_window is not None and cap > sliding_window:
        # The segmented path slices the window off eagerly; a span would read rows outside it.
        return None
    return min(cap, max(BUCKET, 1 << (kv_len - 1).bit_length()))


def _fill_keep(state, s, mask, bsz, kv_len, cap, device):
    """Writes this step's keep mask (true KV rows, padding applied) into the static buffer."""
    keep = s.get("keep")
    if keep is None or keep.shape[0] != bsz or keep.shape[-1] != cap:
        with _no_inference_tensors():
            keep = torch.zeros((bsz, 1, 1, cap), dtype = torch.bool, device = device)
            drop = torch.ones((bsz, 1, 1, cap), dtype = torch.bool, device = device)
        if s.get("keep") is not None:
            # Graphs captured against the old buffers would read freed memory.
            state.clear()
        s["keep"], s["drop"] = keep, drop
    drop = s["drop"]
    keep[..., kv_len:] = False
    if mask is None:
        keep[..., :kv_len] = True
    else:
        keep[..., :kv_len] = mask[..., -kv_len:]
    torch.logical_not(keep, out = drop)
    return keep


def _padded_step(state, model, paged, attention_mask, kv_len):
    """Whether this is a step of a padded batch inside generate() whose attention can run inside the graph."""
    rows, _, bsz, n_kv_heads, head_dim = paged.shape
    if not PADDED_GRAPH or bsz == 1 or state.padded_off is not None:
        return False
    # full_mask() has looked at this call's mask: new tokens only add ones.
    if getattr(attention_mask, "_unsloth_full", None) is not False or attention_mask.shape != (
        bsz,
        kv_len,
    ):
        return False
    sliding_window = getattr(model.config, "sliding_window", None)
    if sliding_window is not None and rows > sliding_window:
        return False
    from ..kernels.decode_attention import supported

    return supported(paged.device, model.config.num_attention_heads, n_kv_heads, head_dim)


def _padding_on_gpu(state, s, attention_mask, bsz, kv_len, cap, device):
    """The static bool buffer [bsz, cap] of the cache rows to attend to. Rows past the length are True but not read, so
    one write per generate() call is enough: every new token is attended to."""
    keep = s.get("attend")
    if keep is None or keep.shape != (bsz, cap):
        if keep is not None:
            # Graphs captured against the old buffer would read freed memory.
            state.clear()
        with _no_inference_tensors():
            keep = s["attend"] = torch.ones((bsz, cap), dtype = torch.bool, device = device)
        state.padding = None
    call = getattr(_TLS, "call", None)
    last = state.padding
    if (
        last is None or call is None or last[0] is not call or last[1] is not keep
        or last[2] + 1 != kv_len
    ):  # fmt: skip
        keep[:, :kv_len] = attention_mask != 0
        keep[:, kv_len:] = True
    state.padding = (call, keep, kv_len)


def _static_inputs(state, bsz, device, dtype, hidden_size):
    key = (bsz, device)
    s = state.statics.get(key)
    if s is None:
        with _no_inference_tensors():
            s = {
                "ids": torch.zeros((bsz, 1), dtype = torch.long, device = device),
                "pos": torch.zeros((bsz, 1), dtype = torch.long, device = device),
                "slot": torch.zeros((1,), dtype = torch.long, device = device),
            }
        state.statics[key] = s
    like = s.get("like")
    if like is None or like.dtype != dtype:
        # dtype / device stand-in for the hidden states the mask builder reads.
        s["like"] = torch.empty((bsz, 1, hidden_size), dtype = dtype, device = device)
    return s


class _Step:
    """One captured decode step: graph segments, and the eager attention cores between them."""

    __slots__ = ("segments", "cores", "logits", "statics", "claim")

    def __init__(self, statics):
        self.segments = []
        self.cores = []
        self.logits = None
        self.statics = statics
        self.claim = StreamClaim()

    def replay(self):
        segments, cores = self.segments, self.cores
        for i in range(len(cores)):
            segments[i].replay()
            cores[i]()
        segments[-1].replay()


def _run_step(model, fast_forward_inference, logits_fn, s, st, past_key_values):
    _TLS.statics = st
    try:
        outputs = fast_forward_inference(
            model,
            s["ids"],
            past_key_values,
            position_ids = s["pos"],
            attention_mask = None,
        )
        return logits_fn(model, outputs[0])
    finally:
        _TLS.statics = None


def decode_step(
    model,
    fast_forward_inference,
    logits_fn,
    mask_fn,
    input_ids,
    past_key_values,
    position_ids,
    attention_mask,
):
    """Replays (capturing on first use) the decode step; returns (logits, past_key_values) or None
    for the eager path."""
    if torch.is_grad_enabled() or not input_ids.is_cuda:
        return None
    if (
        getattr(fast_forward_inference, "_unsloth_graph_attention", None)
        not in _SUPPORTED_ATTENTION
    ):
        return None
    if position_ids is None or os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
        return None
    if position_ids.numel() != input_ids.shape[0] and position_ids.shape[-1] == 1:
        # Shared / broadcast positions take a different eager RoPE path.
        return None
    if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
        return None
    index = input_ids.device.index
    if index is not None and index != torch.cuda.current_device():
        # Capture on the model's GPU, else the capture fails and decode stays eager.
        with torch.cuda.device(index):
            return decode_step(
                model, fast_forward_inference, logits_fn, mask_fn, input_ids, past_key_values,
                position_ids, attention_mask,
            )  # fmt: skip
    state = _state(model)
    if state.disabled is not None:
        return None
    layers = model.model.layers
    attn0 = layers[0].self_attn
    paged = attn0.__dict__.get("paged_attention")
    bsz = input_ids.shape[0]
    store = attn0.__dict__.get("_unsloth_graph_buffers") or {}
    if (
        paged is None
        or not any(bufs[0] is paged for bufs in store.values())
        or paged.shape[2] != bsz
        or input_ids.shape[1] != 1
    ):
        # First decode after prefill (allocates the cache), or a cache this path did not size.
        state.eager_steps += 1
        return None
    seq_len = past_key_values[0][0].shape[-2]
    kv_len = seq_len + 1
    cap = paged.shape[0]
    if kv_len >= cap:
        # The eager step grows the cache (new addresses: the next step re-captures).
        state.eager_steps += 1
        return None

    from ..kernels import utils as K

    # RoPE rows are sized for captured steps (fingerprinted); positions past them run eagerly.
    rope_len = max(state.rope_len or 0, cap + 1)
    # LongRoPE reads its long table once a position passes original: capture the short one only.
    rope_len = min(
        rope_len,
        getattr(getattr(attn0, "rotary_emb", None), "original_max_position_embeddings", rope_len),
    )
    bound = getattr(position_ids, "_unsloth_position_bound", None)
    if bound is None:
        # Caller-supplied positions can exceed the KV length.
        bound = step_positions(position_ids)
    if bound > rope_len:
        state.eager_steps += 1
        state.generation_epoch = -1
        return None
    if state.ineligible_epoch == GENERATION_EPOCH:
        state.eager_steps += 1
        return None
    if (
        state.generation_epoch != GENERATION_EPOCH
        or state.optimizer_steps != K._OPTIMIZER_STEPS
        or state.buffer_epoch != BUFFER_EPOCH
        or state.rope_len != rope_len
    ):
        reason = _eligible(model, layers)
        if reason == "block swap":
            # Only for this call: a later one may have its offloaded layers in GPU memory again.
            state.ineligible_epoch = GENERATION_EPOCH
            state.eager_steps += 1
            return None
        if reason is not None:
            state.disabled = reason
            return None
        # Adapters may move: casts update in place; a re-made cast changes the fingerprint.
        fingerprint = _fingerprint(model, layers, rope_len, True)
        if fingerprint is None:
            # Ineligible for this generation (several or non-CUDA devices, DoRA or non-LoRA).
            state.clear()
            state.ineligible_epoch = GENERATION_EPOCH
            state.eager_steps += 1
            return None
        if (
            fingerprint != state.fingerprint
            or state.buffer_epoch != BUFFER_EPOCH
            or state.rope_len != rope_len
        ):
            state.clear()
            state.fingerprint = fingerprint
        state.host_embedding = _host_embedding(model)
        state.generation_epoch = GENERATION_EPOCH
        state.optimizer_steps = K._OPTIMIZER_STEPS
        state.buffer_epoch = BUFFER_EPOCH
        state.rope_len = rope_len

    device = input_ids.device
    config = model.config
    s = _static_inputs(state, bsz, device, paged.dtype, config.hidden_size)
    s["ids"].copy_(input_ids)
    if state.host_embedding is not None:
        _fill_embeds(state, s, input_ids)
    last = position_ids[:, -1:] if position_ids.dim() == 2 else position_ids
    if last.numel() != bsz:
        return None
    s["pos"].copy_(last.view(bsz, 1))
    s["slot"].fill_(seq_len)

    padded = _padded_step(state, model, paged, attention_mask, kv_len)
    span = cap if padded else _full_span(model, kv_len, cap, bsz)
    if padded:
        _padding_on_gpu(state, s, attention_mask, bsz, kv_len, cap, device)
    elif span is not None:
        mask = mask_fn(model, attention_mask, bsz, 1, s["like"], seq_len)
        if mask is not None and mask.shape[-2] != 1:
            return None
        _fill_keep(state, s, mask, bsz, kv_len, cap, device)

    autocast = _autocast_state()
    key = (bsz, device, autocast, torch.is_inference_mode_enabled(), span, padded)
    step = state.graphs.get(key)
    if step is None and not worth_capturing(kv_len):
        state.eager_steps += 1
        state.short_skips += 1
        return None
    if step is None:
        if len(state.graphs) >= (MAX_GRAPHS if span is None else MAX_FULL_GRAPHS):
            state.graphs.clear()
            state.pool = None
        try:
            step = _capture(
                state, model, fast_forward_inference, logits_fn, mask_fn, s, rope_len,
                past_key_values, autocast, attention_mask, seq_len, span, padded,
            )  # fmt: skip
            # The warmup may have built LoRA cast caches or RoPE rows the graph now reads.
            state.fingerprint = _fingerprint(model, layers, rope_len)
        except Exception as error:
            reason = f"capture failed: {type(error).__name__}: {error}"
            if padded:
                # Only this graph: the next step captures the one that masks from Python.
                state.padded_off = reason
                state.eager_steps += 1
            else:
                state.disabled = reason
            state.clear()
            _reset_rng_capture_flag(device)
            if os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS_STRICT", "0") == "1":
                raise
            return None
        state.graphs[key] = step
        state.captures += 1
    st = step.statics
    st.kv_len = kv_len
    st.mask = (
        None if span is not None else mask_fn(model, attention_mask, bsz, 1, s["like"], seq_len)
    )
    try:
        step.replay()
    finally:
        st.mask = None
    state.replays += 1
    next_cache = [
        (
            layer.self_attn.paged_attention_K[:kv_len].permute(1, 2, 0, 3),
            layer.self_attn.paged_attention_V[:kv_len].permute(1, 2, 0, 3),
        )
        for layer in layers
    ]
    return step.logits.clone(), next_cache


def _autocast_state():
    try:
        enabled = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda") if enabled else None
    except TypeError:
        enabled = torch.is_autocast_enabled()
        dtype = torch.get_autocast_gpu_dtype() if enabled else None
    return (enabled, dtype)


def _capture(
    state,
    model,
    fast_forward_inference,
    logits_fn,
    mask_fn,
    s,
    rope_len,
    past_key_values,
    autocast,
    attention_mask,
    seq_len,
    span = None,
    padded = False,
):
    if state.stream is not None and state.stream.device.index != torch.cuda.current_device():
        state.pool = None
    if state.pool is None:
        state.pool = torch.cuda.graph_pool_handle()
    keep = drop = None
    if span is not None:
        keep, drop = (s["attend"], None) if padded else (s.get("keep"), s.get("drop"))
    st = _StepStatics(
        rope_len, s["slot"], span, keep, drop,
        s["embeds"] if state.host_embedding is not None else None,
    )  # fmt: skip
    step = _Step(st)
    stream = state.stream = capture_stream(step.claim)
    st.kv_len = seq_len + 1
    if span is None:
        st.mask = mask_fn(model, attention_mask, s["ids"].shape[0], 1, s["like"], seq_len)
    enabled, dtype = autocast
    # No autocast weight cache: a cast cached during capture would be freed into the graph's pool.
    no_cache = lambda: torch.autocast("cuda", dtype = dtype, enabled = enabled, cache_enabled = False)
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream), no_cache():
            # Warmup (JIT, workspaces, lazy RoPE / LoRA casts); its K / V write equals the replay's.
            _run_step(model, fast_forward_inference, logits_fn, s, st, past_key_values)
            stream.synchronize()

            def split(fn):
                # The next segment reads the attention core's output address.
                _end(step.segments[-1])
                fixed, core = _bind_core(fn)
                step.cores.append(core)
                graph = torch.cuda.CUDAGraph()
                step.segments.append(graph)
                _begin(graph, state.pool)
                return fixed

            graph = torch.cuda.CUDAGraph()
            step.segments.append(graph)
            if span is None:
                st.attention = split
            _begin(graph, state.pool)
            try:
                step.logits = _run_step(
                    model, fast_forward_inference, logits_fn, s, st, past_key_values
                )
            finally:
                st.attention = _run_now
                if torch.cuda.is_current_stream_capturing():
                    _end(step.segments[-1])
        return step
    finally:
        # Also after a failed warmup / capture: the eager fallback must not race the side stream.
        torch.cuda.current_stream().wait_stream(stream)
        st.mask = None


def _bind_core(fn):
    """Same address twice = persistent; replays copy fresh outputs in (key omits KV length)."""
    out = fn()
    if fn().data_ptr() != out.data_ptr():
        fixed = torch.empty_like(out)
        return fixed, lambda: fixed.copy_(fn())
    address = out.data_ptr()

    def core():
        result = fn()
        if result.data_ptr() != address:
            out.copy_(result)
        return out

    return out, core


def _reset_rng_capture_flag(device):
    """torch marks the CUDA RNG as capturing in capture_begin and clears it only in a capture_end that
    succeeds, so a capture that fails in between leaves every later random op (sampling, dropout,
    vLLM's sampler) raising "Offset increment outside graph capture encountered unexpectedly".
    A tiny capture that ends cleanly clears the flag again. It is tried outside inference mode first,
    then inside it: when another library (vLLM) captured first under inference mode, the RNG's graph
    state tensors are inference tensors, and capture_begin can only refill them in inference mode
    (that refill is also what makes our own capture fail in that case)."""
    if torch.cuda.is_current_stream_capturing():
        return
    for inference in (False, True):
        try:
            with torch.cuda.device(device):
                x = torch.zeros(1, device = device)
                claim = StreamClaim()  # held while the graph below lives
                stream = capture_stream(claim)
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.inference_mode(inference), torch.cuda.stream(stream):
                    graph.capture_begin(capture_error_mode = "thread_local")
                    try:
                        x.add_(1)
                    finally:
                        graph.capture_end()
                torch.cuda.current_stream().wait_stream(stream)
                del graph
            return
        except Exception:
            continue


def _begin(graph, pool):
    # Outside inference mode: the first capture creates the CUDA RNG's graph state tensors, and
    # inference tensors there make every later capture under no_grad fail (torch 2.10).
    with torch.inference_mode(False):
        graph.capture_begin(pool = pool, capture_error_mode = "thread_local")


def _end(graph):
    with torch.inference_mode(False):
        graph.capture_end()


def stats(model):
    state = getattr(model, "__dict__", {}).get("_unsloth_decode_graphs")
    if state is None:
        return {}
    return {
        "captures": state.captures,
        "replays": state.replays,
        "graphs": len(state.graphs),
        "eager_steps": state.eager_steps,
        "short_skips": state.short_skips,
        "disabled": state.disabled,
        "padded_off": state.padded_off,
    }
