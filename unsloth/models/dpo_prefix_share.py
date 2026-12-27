# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DPO / ORPO / CPO / SimPO: run each pair's common prompt through the backbone once if it saves enough tokens."""

from __future__ import annotations

import contextlib
import functools
import inspect
import math
import os
from dataclasses import dataclass
from typing import List, Optional

import torch

from . import varlen_pack as _varlen_pack

__all__ = [
    "PairLayout",
    "build_pair_layout",
    "preference_prefix_share",
    "wrap_preference_trainer",
    "wrap_reward_trainer",
    "prefix_share_mode",
    "varlen_scope",
    "wrap_varlen_trainer",
]

ENGAGED_COUNT = 0
DECLINED_COUNT = 0
COST_DECLINED_COUNT = 0
LAST_VERIFY = None
# (saved tokens, tok_r) of the last batch build_pair_layout sized, accepted or not.
_LAST_SIZED = None

_STATE = "_unsloth_dpo_prefix_share_state"
_UNSAFE = "_unsloth_dpo_prefix_share_unsafe"
_VERIFIED = "_unsloth_dpo_prefix_share_verified"
_ACTIVE = "_unsloth_dpo_prefix_share_active"

# Relative L2 per token. Qwen3-0.6B: flex vs padded mean 1.6e-2 / max 3.3e-2 bf16; sibling leak mean 8e-2 / max 0.66.
_VERIFY_MEAN_TOL = 0.05
_VERIFY_MAX_TOL = 0.3


def prefix_share_mode() -> str:
    mode = os.environ.get("UNSLOTH_DPO_PREFIX_SHARE", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return "off"
    if mode in ("1", "true", "yes", "on", "force"):
        return "on"
    return "auto"


def _env_number(
    name,
    default,
    cast = float,
):
    try:
        return cast(os.environ.get(name, default))
    except ValueError:
        return cast(default)


# Qwen3-1.7B LoRA A100 (bs 4, C = 300): 800 tokens saved +14% step time, 2048 -8%, 4096 -24%.
def _tokr_threshold() -> float:
    return _env_number("UNSLOTH_DPO_PREFIX_SHARE_TOKR", "1.3")


def _min_saved() -> int:
    return _env_number("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED", "2048", int)


# A shared forward pays a fixed host cost per layer; this is the GEMM time (us) it must save to win.
def _layer_us_threshold() -> float:
    return _env_number("UNSLOTH_DPO_PREFIX_SHARE_LAYER_US", "500")


_MATMUL_FLOPS = {}
# The cost gate's threshold was tuned at this size.
_PROBE_N = 4096


def _is_oom(exc) -> bool:
    oom = getattr(torch, "OutOfMemoryError", None)
    return (isinstance(oom, type) and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def _matmul_flops(device) -> Optional[float]:
    """Out of memory returns None uncached, so the next call probes again."""
    key = str(device)
    if key in _MATMUL_FLOPS:
        return _MATMUL_FLOPS[key]
    flops = None
    a = out = None
    try:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        n = _PROBE_N
        with torch.no_grad(), torch.cuda.device(device):
            # Constant operands: drawing them would advance the training RNG (dropout, sampling).
            a = torch.full((n, n), 0.5, device = device, dtype = dtype)
            out = torch.empty_like(a)
            for _ in range(2):
                torch.matmul(a, a, out = out)
            start = torch.cuda.Event(enable_timing = True)
            end = torch.cuda.Event(enable_timing = True)
            start.record()
            for _ in range(5):
                torch.matmul(a, a, out = out)
            end.record()
            end.synchronize()
            seconds = start.elapsed_time(end) / 1e3
        if seconds > 0:
            flops = 5 * 2 * n**3 / seconds
    except Exception as exc:
        _log(f"matmul throughput probe failed ({exc!r})")
        if _is_oom(exc):
            return None
    finally:
        del a, out
    _MATMUL_FLOPS[key] = flops
    return flops


def _text_config(causal_lm):
    from ..utils.prefix_grouper_hf import _text_config_of
    return _text_config_of(getattr(causal_lm, "config", None))


def _layer_params(causal_lm) -> Optional[int]:
    """Weights one decoder layer multiplies each token by (attention + gated MLP), from the config."""
    config = _text_config(causal_lm)
    if config is None:
        config = getattr(causal_lm, "config", None)
    try:
        hidden = int(config.hidden_size)
        heads = int(config.num_attention_heads)
        from ..utils.per_layer_config import kv_heads_and_head_dim

        kv_heads, head_dim = map(int, kv_heads_and_head_dim(config, heads, hidden))
        inter = int(config.intermediate_size)
    except Exception:
        return None
    return 2 * hidden * heads * head_dim + 2 * hidden * kv_heads * head_dim + 3 * hidden * inter


def _cost_min_saved(causal_lm, device) -> int:
    """0 when the model or GPU cannot be sized, leaving only the token gates."""
    threshold_us = _layer_us_threshold()
    cache = getattr(causal_lm, "_unsloth_dpo_prefix_share_cost_min", None)
    if cache is not None and cache[:2] == (str(device), threshold_us):
        return cache[2]
    params = _layer_params(causal_lm)
    probed = threshold_us > 0 and params
    flops = _matmul_flops(device) if probed else None
    tokens = math.ceil(threshold_us * 1e-6 * flops / (2 * params)) if flops else 0
    _log(f"cost gate: {tokens} saved tokens (layer {params} params, {flops} FLOP/s)")
    if probed and flops is None and str(device) not in _MATMUL_FLOPS:
        return tokens  # the probe ran out of memory: no answer to keep
    try:
        causal_lm._unsloth_dpo_prefix_share_cost_min = (str(device), threshold_us, tokens)
    except Exception:
        pass
    return tokens


def _effective_min_saved(causal_lm, device) -> int:
    """An explicit UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED turns the cost gate off."""
    if os.environ.get("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED") is not None:
        return _min_saved()
    return max(_min_saved(), _cost_min_saved(causal_lm, device))


def _verify_on() -> bool:
    return os.environ.get("UNSLOTH_DPO_PREFIX_SHARE_VERIFY", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _log(message):
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") in ("1", "True", "true"):
        print(f"Unsloth: DPO prefix share: {message}", flush = True)


@dataclass
class PairLayout:
    """Flat shared-prefix stream for ``2B`` paired rows, and the map back to ``[2B, L]``."""

    flat_ids: torch.Tensor  # [1, T]
    position_ids: torch.Tensor  # [1, T]
    prefix_seg_info: object  # PrefixSegInfo
    gather: torch.Tensor  # [2B * L] flat index each padded (row, col) reads its hidden state from
    rows: int
    L: int
    tok_r: float
    shared: List[int]  # shared prefix length per pair


def build_pair_layout(
    input_ids,
    attention_mask,
    *,
    min_tok_r = None,
    min_saved = None,
    max_segment_cap = None,
    cost_min_saved = None,
    count_padding = False,
):
    """Expects right-padded [2B, L], row i paired with row i + B; cost_min_saved runs last: it may probe the GPU."""
    from ..utils.prefix_grouper_kernel import build_seg_info_multigroup

    if not (isinstance(input_ids, torch.Tensor) and isinstance(attention_mask, torch.Tensor)):
        return None
    if input_ids.dim() != 2 or attention_mask.shape != input_ids.shape:
        return None
    if input_ids.dtype not in (torch.int64, torch.int32) or input_ids.is_floating_point():
        return None
    rows, L = input_ids.shape
    if rows < 2 or rows % 2 != 0 or L < 2:
        return None
    B = rows // 2
    device = input_ids.device
    keep = attention_mask.to(torch.bool)
    n_real = keep.sum(dim = 1)
    ar = torch.arange(L, device = device)
    right_padded = (keep == (ar < n_real.unsqueeze(1))).all()
    same = (input_ids[:B] == input_ids[B:]) & keep[:B] & keep[B:]
    lcp = same.to(torch.int32).cumprod(dim = 1).sum(dim = 1)
    host = torch.cat(
        [n_real.to(torch.long), lcp.to(torch.long), right_padded.to(torch.long).view(1)]
    )
    host = host.tolist()
    if not host[-1]:
        return None
    n_list = host[:rows]
    lcp_list = host[rows : rows + B]

    shared = []
    specs = []
    for i in range(B):
        n_c, n_r = n_list[i], n_list[B + i]
        s = min(lcp_list[i], n_c - 1, n_r - 1)
        if s < 1:
            return None
        shared.append(s)
        specs.append((s, [n_c - s, n_r - s]))
    if max_segment_cap is not None and max(n_list) > max_segment_cap:
        return None
    flat_len = sum(n_list) - sum(shared)
    unshared = rows * L if count_padding else sum(n_list)
    saved = unshared - flat_len
    tok_r = unshared / flat_len
    global _LAST_SIZED
    _LAST_SIZED = (saved, tok_r)
    if min_tok_r is None:
        min_tok_r = _tokr_threshold()
    if min_saved is None:
        min_saved = _min_saved()
    if tok_r < min_tok_r or saved < min_saved:
        return None
    if cost_min_saved is not None and saved < cost_min_saved():
        return None

    seg, meta = build_seg_info_multigroup(specs, device)
    T = seg.T
    assert T == flat_len, (T, flat_len)

    src_rows = []
    src_cols = []
    positions = []
    gather = []
    for i in range(B):
        s = shared[i]
        n_c, n_r = n_list[i], n_list[B + i]
        base = meta[i]["base"]
        (c0, _), (r0, _) = meta[i]["suffix_slices"]
        # Flat order: prefix (from the chosen row), chosen suffix, rejected suffix.
        src_rows.append(torch.full((n_c,), i, dtype = torch.long))
        src_cols.append(torch.arange(n_c, dtype = torch.long))
        src_rows.append(torch.full((n_r - s,), B + i, dtype = torch.long))
        src_cols.append(torch.arange(s, n_r, dtype = torch.long))
        positions.append(torch.arange(n_c, dtype = torch.long))
        positions.append(torch.arange(s, n_r, dtype = torch.long))
        # Chosen row: prefix then its own suffix, contiguous from base. Pad columns read the last token.
        g_c = torch.full((L,), base + n_c - 1, dtype = torch.long)
        g_c[:n_c] = torch.arange(base, base + n_c, dtype = torch.long)
        assert c0 == base + s
        g_r = torch.full((L,), r0 + (n_r - s) - 1, dtype = torch.long)
        g_r[:s] = torch.arange(base, base + s, dtype = torch.long)
        g_r[s:n_r] = torch.arange(r0, r0 + (n_r - s), dtype = torch.long)
        gather.append((i, g_c))
        gather.append((B + i, g_r))
    gather.sort(key = lambda x: x[0])
    table = torch.cat(
        [torch.cat(src_rows), torch.cat(src_cols), torch.cat(positions)] + [g for _, g in gather]
    ).to(device)
    fr, fc, pos, g = torch.split(table, [T, T, T, rows * L])
    flat_ids = input_ids[fr, fc].unsqueeze(0)
    return PairLayout(
        flat_ids = flat_ids,
        position_ids = pos.unsqueeze(0),
        prefix_seg_info = seg,
        gather = g,
        rows = rows,
        L = L,
        tok_r = tok_r,
        shared = shared,
    )


_SSM_MOE_ATTRS = (
    "mamba_d_ssm",
    "mamba_d_state",
    "mamba_expand",
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "moe_intermediate_size",
)


def _unwrap(trainer, model):
    seen = 0
    while seen < 6 and model is not None:
        inner = getattr(model, "module", None)  # DDP
        if isinstance(model, torch.nn.parallel.DistributedDataParallel) and inner is not None:
            model = inner
        elif getattr(model, "_orig_mod", None) is not None:
            model = model._orig_mod
        else:
            break
        seen += 1
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            model = get_base()
        except Exception:
            return None
    return model


def _backbone_of(causal_lm):
    prefix = getattr(causal_lm, "base_model_prefix", None)
    backbone = getattr(causal_lm, prefix, None) if isinstance(prefix, str) else None
    if not isinstance(backbone, torch.nn.Module) or backbone is causal_lm:
        return None
    if not isinstance(getattr(backbone, "layers", None), torch.nn.ModuleList):
        return None
    return backbone


def _rows_backbone_of(causal_lm):
    backbone = _backbone_of(causal_lm)
    if backbone is not None:
        return backbone
    prefix = getattr(causal_lm, "base_model_prefix", None)
    backbone = getattr(causal_lm, prefix, None) if isinstance(prefix, str) and prefix else None
    if backbone is causal_lm or not isinstance(backbone, torch.nn.Module):
        return None
    decoder = getattr(backbone, "language_model", None)
    return backbone if isinstance(getattr(decoder, "layers", None), torch.nn.ModuleList) else None


def _decoder_device(causal_lm):
    """The card the decoder runs on, skipping cpu/meta parameters: the input embedding may sit in host RAM."""
    first = None
    for parameter in causal_lm.parameters():
        if parameter.device.type not in ("cpu", "meta"):
            return parameter.device
        first = parameter.device if first is None else first
    return first


_LENGTH_DEPENDENT_ROPE = ("longrope", "su", "dynamic")


def _length_dependent_rope(config):
    """LongRoPE / dynamic NTK pick frequencies from sequence length; the shared stream is longer than either row."""
    for name in ("rope_scaling", "rope_parameters"):
        params = getattr(config, name, None)
        if not isinstance(params, dict):
            continue
        # transformers 5 can nest one dict per layer type.
        for entry in [params, *(v for v in params.values() if isinstance(v, dict))]:
            kind = entry.get("rope_type", entry.get("type"))
            if isinstance(kind, str) and kind.lower() in _LENGTH_DEPENDENT_ROPE:
                return True
    return False


def _model_eligible(causal_lm, device):
    if causal_lm.__dict__.get("_unsloth_pp_stage") is not None:
        return False  # the shared rows' attention mask is not handed to the other pipeline stages
    cached = getattr(causal_lm, "_unsloth_dpo_prefix_share_eligible", None)
    if cached is None:
        cached = False
        try:
            from ..utils.prefix_grouper import prefix_seg_info_applied
            from ..utils.prefix_grouper_kernel import TORCH_SUPPORTS_PREFIX_GROUPER

            config = _text_config(causal_lm)
            cached = bool(
                TORCH_SUPPORTS_PREFIX_GROUPER
                and config is not None
                and not getattr(config, "attn_logit_softcapping", None)
                and not getattr(config, "attention_dropout", 0)
                and not any(getattr(config, a, None) is not None for a in _SSM_MOE_ATTRS)
                and not _length_dependent_rope(config)
                and _rows_backbone_of(causal_lm) is not None
                and not any(type(p).__name__ == "DTensor" for p in causal_lm.parameters())
                and prefix_seg_info_applied(causal_lm)
            )
        except Exception:
            cached = False
        try:
            causal_lm._unsloth_dpo_prefix_share_eligible = cached
        except Exception:
            pass
    if not cached:
        return False
    if _forwards_are_collective(causal_lm):
        return False
    from ..utils.prefix_grouper_kernel import compile_check_failed

    if compile_check_failed() is not None:
        return False
    if device is None or device.type != "cuda":
        return False
    if prefix_share_mode() == "auto":
        try:
            if torch.cuda.get_device_capability(device)[0] < 8:
                return False
        except Exception:
            return False
    return True


def _segment_cap(causal_lm):
    window = getattr(getattr(causal_lm, "config", None), "sliding_window", None)
    return window if isinstance(window, int) and window > 0 else None


def _shared_segment_cap(causal_lm):
    """The longest prompt plus answer that the shared forward reads like the plain one."""
    config = _text_config(causal_lm)
    window = getattr(config, "sliding_window", None)
    caps = [window] if isinstance(window, int) and window > 0 else []
    budget, ratio = (
        getattr(config, f"indexer_{name}", None) for name in ("budget", "compress_ratio")
    )
    if budget and ratio:  # Qwen4 drops tokens past it
        caps.append(budget // ratio * ratio + ratio - 1)
    return min(caps, default = None)


def _distributed_world():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:
        pass
    return 1


def _forwards_are_collective(causal_lm):
    """Under ZeRO-3 / FSDP2 a rank that reruns its forward unshared desyncs its all-gathers from other ranks."""
    if _distributed_world() <= 1:
        return False
    try:
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective
    except Exception:
        grpo_forwards_are_collective = None
    try:
        if grpo_forwards_are_collective is not None:
            return bool(grpo_forwards_are_collective(causal_lm))
        from unsloth_zoo.temporary_patches.utils import zero3_partitioned_training
        return bool(zero3_partitioned_training())
    except Exception:
        return False


def _cp_active():
    try:
        from ..context_parallel import get_cp_manager
    except Exception:
        return False
    try:
        return get_cp_manager() is not None
    except Exception:
        return False


_PASSTHROUGH_NONE = (
    "position_ids",
    "past_key_values",
    "inputs_embeds",
    "cache_position",
    "causal_mask",
)
_ALLOWED_KWARGS = frozenset(
    (
        "input_ids",
        "attention_mask",
        "use_cache",
        "return_dict",
        "output_attentions",
        "output_hidden_states",
        "vision_feature_layer",  # Ministral 3 fills it in, also without an image
    )
    + _PASSTHROUGH_NONE
)


_VARLEN_IGNORED_KWARGS = ("logits_to_keep", "num_logits_to_keep")


def _unknown_kwarg_set(kwargs):
    for name, value in kwargs.items():
        if name in _ALLOWED_KWARGS or value is None or value is False:
            continue
        if isinstance(value, int) and not isinstance(value, bool) and value == 0:
            continue
        return True
    return False


class _HookState:
    def __init__(
        self,
        causal_lm,
        count_padding = False,
        pair_share = True,
        varlen = False,
        rows_alone = False,
        trainer = None,
    ):
        self.causal_lm = causal_lm
        self.rows_alone = rows_alone
        self.trainer = trainer
        self.count_padding = count_padding
        self.pair_share = pair_share
        self.varlen = varlen
        # Decided per loss: graphs may switch off between policy and reference; padded vs packed rounds differently.
        self.bucket = _packed_bucket() if varlen else None
        self.pending = []
        # By the ids of (input_ids, attention_mask); the tensors are kept, so no id is reused while this loss runs.
        self.shared_layouts = {}
        self.packed_layouts = {}
        self.rows_layouts = {}


def _neftune_active(causal_lm):
    """NEFTune noise scales by 1 / sqrt(seq_len * hidden), so the flat stream would get less."""
    try:
        embeddings = causal_lm.get_input_embeddings()
    except Exception:
        return False
    return bool(
        embeddings is not None
        and embeddings.training
        and getattr(embeddings, "neftune_noise_alpha", None) is not None
    )


def _dropout_active(causal_lm):
    """Shared prompt dropout masks would correlate chosen / rejected and change the DPO objective."""
    dropout_type = torch.nn.modules.dropout._DropoutNd
    peft_config = getattr(causal_lm, "peft_config", None)
    if peft_config and any(
        getattr(config, "lora_dropout", 0) > 0 for config in peft_config.values()
    ):
        return any(
            isinstance(m, dropout_type) and m.training and m.p > 0 for m in causal_lm.modules()
        )
    modules = getattr(causal_lm, "_unsloth_dps_dropouts", None)
    if modules is None:
        modules = [m for m in causal_lm.modules() if isinstance(m, dropout_type)]
        try:
            causal_lm._unsloth_dps_dropouts = modules
        except Exception:
            pass
    return any(m.training and m.p > 0 for m in modules)


def _pre_hook(module, args, kwargs):
    global DECLINED_COUNT, COST_DECLINED_COUNT, _LAST_SIZED
    state = getattr(module, _STATE, None)
    if state is None:
        return None
    if args:
        if len(args) != 1 or "input_ids" in kwargs or not isinstance(args[0], torch.Tensor):
            return None
        kwargs = dict(kwargs, input_ids = args[0])
    if _neftune_active(state.causal_lm):
        DECLINED_COUNT += 1
        return None
    # The fast decoder ignores logits_to_keep (Distillation passes it): pack, but never share.
    head_slice = any(kwargs.get(name) for name in _VARLEN_IGNORED_KWARGS)
    per_row = [name for name in _varlen_pack.PER_ROW_KWARGS if kwargs.get(name) is not None]
    if _unknown_kwarg_set(
        {k: v for k, v in kwargs.items() if k not in _VARLEN_IGNORED_KWARGS and k not in per_row}
    ) or (per_row and not state.rows_alone):
        DECLINED_COUNT += 1
        return None
    if any(kwargs.get(name) is not None for name in _PASSTHROUGH_NONE if name != "causal_mask"):
        return None
    if kwargs.get("use_cache") or kwargs.get("output_attentions"):
        return None
    # TRL < 1.0 DPO always requests all hidden states; gathering them back needs a ModelOutput.
    if kwargs.get("output_hidden_states") and kwargs.get("return_dict") is False:
        return None
    input_ids = kwargs.get("input_ids")
    attention_mask = kwargs.get("attention_mask")
    if attention_mask is None or not isinstance(input_ids, torch.Tensor):
        return None
    if per_row:
        return _rows_alone_pre(module, state, kwargs)
    if (
        not state.pair_share
        or head_slice
        or getattr(module, _UNSAFE, False)
        or _dropout_active(state.causal_lm)
    ):
        if state.pair_share:
            DECLINED_COUNT += 1
        return _varlen_pre(module, state, kwargs)
    # TRL >= 1.0 gives the reference pass the policy's very tensors: reading lengths again waits for the policy pass.
    key = (id(input_ids), id(attention_mask))
    if key in state.shared_layouts:
        return _shared_kwargs(state, state.shared_layouts[key][0], kwargs)
    if key in state.packed_layouts:
        DECLINED_COUNT += 1
        return _varlen_pre(module, state, kwargs)
    _LAST_SIZED = None
    min_saved = None
    cost = []

    def cost_min_saved():
        # Last gate: the cost gate's one-time GEMM probe runs only for a batch that would share.
        cost.append(_effective_min_saved(state.causal_lm, input_ids.device))
        return cost[-1]

    try:
        layout = build_pair_layout(
            input_ids,
            attention_mask,
            min_saved = _min_saved(),
            max_segment_cap = _shared_segment_cap(state.causal_lm),
            cost_min_saved = (
                None
                if os.environ.get("UNSLOTH_DPO_PREFIX_SHARE_MIN_SAVED") is not None
                else cost_min_saved
            ),
            count_padding = state.count_padding,
        )
    except Exception as exc:
        _log(f"layout failed ({exc!r}); unshared forward")
        layout = None
    if cost:
        min_saved = cost[-1]
    if layout is None:
        DECLINED_COUNT += 1
        sized = _LAST_SIZED
        if (
            sized is not None
            and min_saved is not None
            and sized[1] >= _tokr_threshold()
            and _min_saved() <= sized[0] < min_saved
        ):
            COST_DECLINED_COUNT += 1
        return _varlen_pre(module, state, kwargs)
    state.shared_layouts[key] = (layout, input_ids, attention_mask)
    return _shared_kwargs(state, layout, kwargs)


def _shared_kwargs(state, layout, kwargs):
    new_kwargs = dict(kwargs)
    new_kwargs["input_ids"] = layout.flat_ids
    new_kwargs["position_ids"] = layout.position_ids
    new_kwargs["attention_mask"] = None
    new_kwargs["prefix_seg_info"] = layout.prefix_seg_info
    if "causal_mask" in new_kwargs:
        new_kwargs["causal_mask"] = None
    state.pending.append(("shared", layout, kwargs))
    return (), new_kwargs


def _packed_bucket():
    try:
        from . import _block_compile
        return (
            None if _block_compile.packed_rows_lose_graphs() else _block_compile.packed_row_bucket()
        )
    except Exception as exc:
        _log(f"varlen check failed ({exc!r}); padded forward")
        return None


def _rows_alone_pre(
    module,
    state,
    kwargs,
    packed = None,
):
    if kwargs.get("output_hidden_states"):
        return None
    input_ids, attention_mask = kwargs["input_ids"], kwargs["attention_mask"]
    key = (id(input_ids), id(attention_mask))
    tokens = input_ids.numel() if packed is None else packed.real
    # One decision per loss: the policy and the reference pass take the same path.
    if key not in state.rows_layouts:
        layout = None
        if _varlen_pack.rows_alone_wanted(tokens, state.trainer):
            layout = _varlen_pack.build_rows_layout(input_ids, attention_mask)
        state.rows_layouts[key] = (layout, input_ids, attention_mask)
    layout = state.rows_layouts[key][0]
    if layout is None:
        lm = state.causal_lm
        _varlen_pack.rows_run_together(
            state.trainer,
            tokens,
            lambda n: _varlen_pack.together_fits(lm, n, _decoder_device(lm)),
        )
        return None
    setattr(module, _STATE, None)
    try:
        hidden = [
            _hidden_of(module(**_varlen_pack.row_kwargs(kwargs, layout, row)))
            for row in range(len(layout.ids) - 1)
        ]
    finally:
        setattr(module, _STATE, state)
    state.pending.append(("alone", (layout, hidden), kwargs))
    return (), _varlen_pack.row_kwargs(kwargs, layout, len(layout.ids) - 1)


def _before_sm80(device):
    """T4 and RTX 20. On an RTX 3090 (bf16) the check of the first batches turned packing off, so newer cards keep padding."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8


def _gemma4_text_varlen(trainer, model, backbone, device):
    """Gemma 4 E2B / E4B on a text dataset: with use_cache = False it builds both masks from positions that restart."""
    if (
        type(backbone).__name__ != "Gemma4Model"
        or getattr(trainer, "_is_vision_dataset", None) is not False
        or type(trainer).__name__ not in ("UnslothDPOTrainer", "DPOTrainer")
        or not _before_sm80(device)
        or not _varlen_pack.varlen_packing_on()
        or getattr(backbone, _varlen_pack._UNSAFE, False)
        or _distributed_world() > 1
        or getattr(model, "_unsloth_pp_stage", None) is not None
    ):
        return False
    config = model.config.get_text_config()
    if (
        not getattr(config, "num_kv_shared_layers", 0)
        or getattr(config, "_attn_implementation", None) != "sdpa"
        or getattr(config, "use_bidirectional_attention", None)
        or getattr(config, "attention_dropout", 0)
        or _length_dependent_rope(config)
    ):
        return False
    from ..utils.hf_packed_attention import enable_hf_packed_attention

    return enable_hf_packed_attention()


def _varlen_pre(module, state, kwargs):
    input_ids, attention_mask = kwargs["input_ids"], kwargs["attention_mask"]
    key = (id(input_ids), id(attention_mask))
    layout = None
    if key in state.packed_layouts:
        layout = state.packed_layouts[key][0]
    elif state.varlen and state.bucket is not None:
        try:
            limit = None
            if type(module).__name__ == "Gemma4Model":
                if kwargs.get("use_cache") is not False or kwargs.get("causal_mask") is not None:
                    return None
                # At least a quarter fewer positions, and the mask of the one row at most twice the area of the batch's.
                rows, width = input_ids.shape
                limit = min(3 * rows * width // 4, 2048, math.isqrt(2 * rows * width**2))
            layout = _varlen_pack.build_varlen_layout(
                input_ids,
                attention_mask,
                max_row_length = _segment_cap(state.causal_lm),
                bucket = state.bucket,
                max_flat_length = limit,
            )
        except Exception as exc:
            _log(f"varlen layout failed ({exc!r}); padded forward")
    if state.varlen:
        state.packed_layouts[key] = (layout, input_ids, attention_mask)
    if getattr(module, _varlen_pack._UNSAFE, False):
        layout = None
    if state.rows_alone:
        alone = _rows_alone_pre(module, state, kwargs, layout)
        if alone is not None:
            return alone
    if layout is None:
        return None
    state.pending.append(("varlen", layout, kwargs))
    return (), _varlen_pack.packed_kwargs(kwargs, layout)


def _hidden_of(output):
    if isinstance(output, tuple):
        return output[0]
    return output.last_hidden_state


def _with_hidden(
    output,
    hidden,
    layout = None,
):
    if isinstance(output, tuple):
        return (hidden,) + tuple(output[1:])
    output.last_hidden_state = hidden
    every = getattr(output, "hidden_states", None)
    if layout is not None and isinstance(every, (tuple, list)) and every:
        output.hidden_states = tuple(_gather(h, layout) for h in every)
    return output


def _gather(hidden, layout):
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3 or hidden.shape[0] != 1:
        return hidden
    if hidden.shape[1] != layout.flat_ids.shape[1]:
        raise RuntimeError(
            f"Unsloth: DPO prefix share got hidden states {tuple(hidden.shape)} for a "
            f"{tuple(layout.flat_ids.shape)} stream."
        )
    full = hidden[0].index_select(0, layout.gather.to(hidden.device))
    return full.view(layout.rows, layout.L, hidden.shape[-1])


def _token_rel_err(shared, unshared, keep):
    # A model split over GPUs returns its last block's device; the mask stays on the input device.
    keep = keep.to(device = shared.device, dtype = torch.bool)
    a = shared.float()[keep]
    b = unshared.to(shared.device).float()[keep]
    num = (a - b).norm(dim = -1)
    den = b.norm(dim = -1).clamp_min(1e-6)
    rel = num / den
    return float(rel.mean()), float(rel.max())


def _other_texts_move(
    module,
    state,
    layout,
    kwargs,
    keep,
    scope = contextlib.nullcontext,
) -> bool:
    """If editing the first text moves another, it is a leak, not rounding."""
    at = layout.gather.view(layout.rows, layout.L)
    keep = keep.to(at.device)
    first = at[0][keep[0]]
    first = first[
        ~torch.isin(first, at[1:][keep[1:]])
    ]  # a shared prompt belongs to the other texts too
    ids = layout.flat_ids.clone()
    old = ids[0, first]
    ids[0, first] = torch.where(old > 0, old - 1, old + 1)
    setattr(module, _STATE, None)
    try:
        with torch.no_grad(), scope(), _dropout_off(state.causal_lm):
            before, after = (
                _gather(_hidden_of(module(**{**kwargs, "input_ids": row})), layout)
                for row in (layout.flat_ids, ids)
            )
    finally:
        setattr(module, _STATE, state)
    keep = keep.to(before.device)
    same = [torch.equal(before[i][keep[i]], after[i][keep[i]]) for i in range(layout.rows)]
    return same[0] or not all(same[1:])  # a first text that did not move either proves nothing


def _rows_agree(
    module,
    state,
    layout,
    kwargs,
    keep,
    seen,
    scope = contextlib.nullcontext,
) -> bool:
    """A far-off token in a row agreeing on average is rounding, unless the texts see each other."""
    if not seen["mean_rel"] <= _VERIFY_MEAN_TOL:
        return False
    if seen["max_rel"] <= _VERIFY_MAX_TOL:
        return True
    seen["other_texts_move"] = _other_texts_move(module, state, layout, kwargs, keep, scope)
    return not seen["other_texts_move"]


def _post_hook(module, args, kwargs, output):
    global ENGAGED_COUNT, LAST_VERIFY
    state = getattr(module, _STATE, None)
    if state is None or not state.pending:
        return None
    if state.pending[-1][0] == "alone":
        _, (layout, rows), _ = state.pending.pop()
        _varlen_pack.ALONE_COUNT += 1
        return _with_hidden(output, _varlen_pack.gather_rows([*rows, _hidden_of(output)], layout))
    if kwargs.get("prefix_seg_info") is None:
        if kwargs.get("packed_seq_lengths") is None or state.pending[-1][0] != "varlen":
            return None
        _, layout, original_kwargs = state.pending.pop()
        return _varlen_post(module, state, output, layout, original_kwargs)
    if state.pending[-1][0] != "shared":
        return None
    _, layout, original_kwargs = state.pending.pop()
    hidden = _hidden_of(output)  # [1, T, H]
    if not (isinstance(hidden, torch.Tensor) and hidden.dim() == 3 and hidden.shape[0] == 1):
        raise RuntimeError(
            f"Unsloth: DPO prefix share expected [1, T, H] hidden states, got {type(hidden).__name__}."
        )
    full = _gather(hidden, layout)

    if _verify_on() and not getattr(module, _VERIFIED, False):
        # First shared forward of this backbone: the unshared forward must agree on every real token.
        setattr(module, _STATE, None)  # run the plain forward through the hooks untouched
        try:
            with torch.no_grad():
                reference = _hidden_of(module(**original_kwargs))
        finally:
            setattr(module, _STATE, state)
        keep = original_kwargs["attention_mask"].to(torch.bool)
        mean_err, max_err = _token_rel_err(full.detach(), reference, keep)
        LAST_VERIFY = {"mean_rel": mean_err, "max_rel": max_err, "tok_r": layout.tok_r}
        _log(f"verify mean_rel={mean_err:.3e} max_rel={max_err:.3e} tok_r={layout.tok_r:.3f}")
        if not _rows_agree(module, state, layout, kwargs, keep, LAST_VERIFY):
            setattr(module, _UNSAFE, True)
            print(
                "Unsloth: DPO prefix share is off for this model: the shared-prefix forward "
                f"disagrees with the unshared one (mean {mean_err:.3e}, max {max_err:.3e}).",
                flush = True,
            )
            # The unshared forward again, in the caller's grad mode, is the result.
            setattr(module, _STATE, None)
            try:
                return module(**original_kwargs)
            finally:
                setattr(module, _STATE, state)
        setattr(module, _VERIFIED, True)
    ENGAGED_COUNT += 1
    return _with_hidden(output, full, layout)


@contextlib.contextmanager
def _uncompiled():
    from . import _block_compile
    with (
        _block_compile.graphs_quiet(),
        torch.compiler.set_stance("force_eager")
        if hasattr(torch.compiler, "set_stance")
        else contextlib.nullcontext(),
    ):
        yield


@contextlib.contextmanager
def _dropout_off(model):
    dropout_type = torch.nn.modules.dropout._DropoutNd
    active = [m for m in model.modules() if isinstance(m, dropout_type) and m.training and m.p > 0]
    try:
        for m in active:
            m.training = False
        yield bool(active)
    finally:
        for m in active:
            m.training = True


def _varlen_post(module, state, output, layout, original_kwargs):
    hidden = _hidden_of(output)
    if not (isinstance(hidden, torch.Tensor) and hidden.dim() == 3 and hidden.shape[0] == 1):
        raise RuntimeError(
            f"Unsloth: varlen packing expected [1, T, H] hidden states, got {type(hidden).__name__}."
        )
    full = _varlen_pack.gather_back(hidden, layout)
    if _verify_on() and not getattr(module, _varlen_pack._VERIFIED, False):
        setattr(module, _STATE, None)
        try:
            with torch.no_grad(), _uncompiled(), _dropout_off(state.causal_lm) as had_dropout:
                reference = _hidden_of(module(**original_kwargs))
                packed = full.detach()
                if had_dropout:
                    packed = _hidden_of(
                        module(**_varlen_pack.packed_kwargs(original_kwargs, layout))
                    )
                    packed = _varlen_pack.gather_back(packed, layout)
        finally:
            setattr(module, _STATE, state)
        keep = original_kwargs["attention_mask"].to(torch.bool)
        mean_err, max_err = _token_rel_err(packed, reference, keep)
        _varlen_pack.LAST_VERIFY = {
            "mean_rel": mean_err,
            "max_rel": max_err,
            "pad_fraction": layout.pad_fraction,
        }
        _log(f"varlen verify mean_rel={mean_err:.3e} max_rel={max_err:.3e}")
        packed_kwargs = _varlen_pack.packed_kwargs(original_kwargs, layout)
        seen = _varlen_pack.LAST_VERIFY
        if not _rows_agree(module, state, layout, packed_kwargs, keep, seen, _uncompiled):
            setattr(module, _varlen_pack._UNSAFE, True)
            print(
                "Unsloth: padding-free packing is off for this model: the packed forward disagrees "
                f"with the padded one (mean {mean_err:.3e}, max {max_err:.3e}).",
                flush = True,
            )
            setattr(module, _STATE, None)
            try:
                return module(**original_kwargs)
            finally:
                setattr(module, _STATE, state)
        setattr(module, _varlen_pack._VERIFIED, True)
    _varlen_pack.ENGAGED_COUNT += 1
    return _with_hidden(output, full, layout)


@contextlib.contextmanager
def preference_prefix_share(
    trainer,
    *models,
    count_padding = False,
    pair_share = True,
):
    pair_share = pair_share and prefix_share_mode() != "off"
    if (
        not pair_share
        and not _varlen_pack.varlen_packing_on()
        and _varlen_pack.rows_alone_mode() == "off"
    ) or _cp_active():
        yield
        return
    if getattr(trainer, _ACTIVE, False):
        yield  # nested: the outer call already hooked everything
        return
    if getattr(trainer, "is_encoder_decoder", False) or getattr(trainer, "is_vision_model", False):
        yield
        return
    # The trainer's own flag: TRL >= 1.0 turns a requested padding_free off and runs padded.
    if getattr(
        trainer, "padding_free", getattr(getattr(trainer, "args", None), "padding_free", False)
    ):
        yield
        return
    handles = []
    seen = set()
    candidates = list(models) + [
        getattr(trainer, "model", None),
        getattr(trainer, "ref_model", None),
    ]
    if not pair_share:
        candidates.append(getattr(trainer, "teacher_model", None))
    try:
        for model in candidates:
            if not isinstance(model, torch.nn.Module):
                continue
            causal_lm = _unwrap(trainer, model)
            if not isinstance(causal_lm, torch.nn.Module) or id(causal_lm) in seen:
                continue
            seen.add(id(causal_lm))
            device = _decoder_device(causal_lm)
            if device is None:
                continue
            backbone = _rows_backbone_of(causal_lm)
            if backbone is None or getattr(backbone, _STATE, None) is not None:
                continue
            shared = (
                pair_share
                and not getattr(backbone, _UNSAFE, False)
                and _model_eligible(causal_lm, device)
            )
            varlen = _varlen_pack.varlen_model_eligible(
                causal_lm, backbone, device
            ) and not _forwards_are_collective(causal_lm)
            rows_alone = _varlen_pack.rows_alone_eligible(
                causal_lm, device
            ) and not _forwards_are_collective(causal_lm)
            varlen = varlen or _gemma4_text_varlen(trainer, causal_lm, backbone, device)
            if not shared and not varlen and not rows_alone:
                continue
            if _distributed_world() > 1 and _verify_on():
                # A rank-local verify forward would desynchronise sharded collectives.
                if shared:
                    setattr(backbone, _VERIFIED, True)
                if varlen:
                    setattr(backbone, _varlen_pack._VERIFIED, True)
            setattr(
                backbone,
                _STATE,
                _HookState(causal_lm, count_padding, shared, varlen, rows_alone, trainer),
            )
            handles.append(
                (
                    backbone,
                    backbone.register_forward_pre_hook(_pre_hook, with_kwargs = True),
                    backbone.register_forward_hook(_post_hook, with_kwargs = True),
                )
            )
        setattr(trainer, _ACTIVE, True)
        yield
    finally:
        try:
            setattr(trainer, _ACTIVE, False)
        except Exception:
            pass
        for backbone, pre, post in handles:
            pre.remove()
            post.remove()
            try:
                setattr(backbone, _STATE, None)
            except Exception:
                pass


def _compile_error_type():
    """PrefixGrouperCompileError, or () where the kernel cannot import (every backbone declines)."""
    try:
        from ..utils.prefix_grouper_kernel import PrefixGrouperCompileError
    except Exception:
        return ()
    return PrefixGrouperCompileError


def _wrap_method(
    function,
    count_padding = False,
    pair_share = True,
):
    if getattr(function, "_unsloth_dpo_prefix_share", False):
        return function

    @functools.wraps(function)
    def wrapped(self, *args, **kwargs):
        models = [a for a in args[:1] if isinstance(a, torch.nn.Module)]
        extra = {} if pair_share else {"pair_share": False}
        try:
            with preference_prefix_share(self, *models, count_padding = count_padding, **extra):
                return function(self, *args, **kwargs)
        except _compile_error_type():
            # Flex failed its first-call check; compile_check_failed() makes this rerun unshared.
            return function(self, *args, **kwargs)

    wrapped._unsloth_dpo_prefix_share = True
    return wrapped


def wrap_preference_trainer(trainer_cls):
    """Scope the shared forward to ``trainer_cls``'s preference forwards; returns the wrapped names."""
    wrapped = []
    for name in ("_compute_loss", "compute_ref_log_probs", "concatenated_forward"):
        function = trainer_cls.__dict__.get(name)
        if function is None:
            for klass in trainer_cls.__mro__[1:]:
                if name in klass.__dict__:
                    function = klass.__dict__[name]
                    break
        if function is None or not callable(function):
            continue
        try:
            params = list(inspect.signature(function).parameters)
        except (TypeError, ValueError):
            continue
        # Only methods whose first argument is the model being run.
        if len(params) < 2 or params[1] != "model":
            continue
        setattr(trainer_cls, name, _wrap_method(function))
        wrapped.append(name)
    return wrapped


_KTO_METHODS = (
    "compute_loss",
    "prediction_step",
    "compute_ref_log_probs",
    "compute_reference_log_probs",
)


def wrap_varlen_trainer(trainer_cls, names = _KTO_METHODS):
    wrapped = []
    for name in names:
        function = None
        for klass in trainer_cls.__mro__:
            if name in klass.__dict__:
                function = klass.__dict__[name]
                break
        if (
            function is None
            or not callable(function)
            or isinstance(function, (staticmethod, classmethod))
        ):
            continue
        setattr(trainer_cls, name, _wrap_method(function, pair_share = False))
        wrapped.append(name)
    return wrapped


@contextlib.contextmanager
def varlen_scope(trainer, *models):
    with preference_prefix_share(trainer, *models, pair_share = False):
        yield


# TRL >= 0.24: one [2B, L] forward, rows i and i + B pair. Gate on TRL version and owner, never source text.
_REWARD_ONE_FORWARD_TRL = (0, 24)
_REWARD_OWNERS = frozenset(("RewardTrainer.compute_loss", "_UnslothRewardTrainer.compute_loss"))
_REWARD_DECLINE_WARNED = set()


def _trl_version():
    try:
        import re
        from importlib.metadata import version

        match = re.match(r"(\d+)\.(\d+)", version("trl"))
        return (int(match.group(1)), int(match.group(2))) if match else None
    except Exception:
        return None


def _decline_reward(reason):
    if reward_prefix_share_on() and reason not in _REWARD_DECLINE_WARNED:
        _REWARD_DECLINE_WARNED.add(reason)
        import warnings
        warnings.warn(
            f"Unsloth: UNSLOTH_REWARD_PREFIX_SHARE is set but the reward shared-prefix forward is off: {reason}.",
            stacklevel = 3,
        )
    return []


def wrap_reward_trainer(trainer_cls):
    function = None
    for klass in trainer_cls.__mro__:
        if "compute_loss" in klass.__dict__:
            function = klass.__dict__["compute_loss"]
            break
    if function is None or not callable(function):
        return []
    if getattr(function, "_unsloth_dpo_prefix_share", False):
        return ["compute_loss"]
    trl_version = _trl_version()
    if trl_version is None or trl_version < _REWARD_ONE_FORWARD_TRL:
        return _decline_reward(
            f"TRL {trl_version} runs chosen and rejected as two forwards (needs >= 0.24)"
        )
    # Custom compute_loss may split the batch differently; only TRL's own (or its Unsloth copy) is safe.
    if getattr(function, "__qualname__", None) not in _REWARD_OWNERS:
        return _decline_reward(
            f"compute_loss is overridden by {getattr(function, '__qualname__', function)!r}"
        )
    try:
        params = list(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return _decline_reward("compute_loss has no readable signature")
    if len(params) < 2 or params[1] != "model":
        return _decline_reward("compute_loss does not take the model second")
    shared = _wrap_method(function, count_padding = True)

    @functools.wraps(function)
    def compute_loss(self, model, *args, **kwargs):
        if not reward_prefix_share_on():
            return function(self, model, *args, **kwargs)
        return shared(self, model, *args, **kwargs)

    compute_loss._unsloth_dpo_prefix_share = True
    setattr(trainer_cls, "compute_loss", compute_loss)
    return ["compute_loss"]


def reward_prefix_share_on() -> bool:
    value = os.environ.get("UNSLOTH_REWARD_PREFIX_SHARE", "0").strip().lower()
    return value in ("1", "true", "yes", "on")
