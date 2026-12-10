# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MoE expert cache and lazy tensor reads."""

import contextlib
import contextvars
import functools
import os
import re
import sys

from typing import (
    Iterable,
    Mapping,
    Optional,
)
from core.inference.llama_server_args import (
    _CACHE_RAM_FLAGS,
    _DEVICE_FLAGS,
    _GPU_LAYER_FLAGS,
    _MOE_OFFLOAD_FLAGS,
    _SPLIT_MODE_FLAGS,
    _flag_name,
    _last_flag_value,
    resolve_effective_load_state,
)
from core.inference.lookup_tables import (
    HOST_FORCED_TABLE_ARCHS as _HOST_FORCED_TABLE_ARCHS,
    HOST_FORCED_TABLE_MARKER as _HOST_FORCED_TABLE_MARKER,
    LAZY_READ_AUTO_MIN_BYTES as _LOOKUP_LAZY_READ_AUTO_MIN_BYTES,
    LAZY_READ_TENSORS as _LOOKUP_LAZY_READ_TENSORS,
    is_per_layer_embedding as _is_per_layer_embedding,
    lazy_read_bytes as _lookup_lazy_read_bytes,
)

import math
from core.inference.llama_server_args import (
    extra_args_select_load_mode,
    memory_env_selects_load_mode,
)
from typing import Any, Sequence
from .log import (
    logger,
)
from .memory_policy import (
    _CPU_FFN_COUNT_FLAGS,
    _CPU_MOE_COUNT_FLAGS,
    _LLAMA_ARG_TRUE_VALUES,
    _MOE_SWITCH_OFF,
    _MOE_SWITCH_ON,
    _QWEN4_CACHED_SPILL_MTP_MIN_RESIDENT_SHARE,
    _QWEN4_CTX_POLICY_ENV,
    _QWEN4_SPILLED_MTP_MIN_RESIDENT_SHARE,
    _TENSOR_SPLIT_FLAGS,
    _moe_switch,
    _override_targets_host,
)


# GPU cache of host-resident experts (ggml-org/llama.cpp#29887); "auto" is sized by the
# fork's fitter (unslothai/llama.cpp#251). One run, so a retry can strip it.
_MOE_CACHE_AUTO_TOKENS = ("--moe-cache-mib", "auto")
# --moe-cache-mib auto only beats the --fit split at a middling resident expert share r
# (unknown r keeps the split). Cache vs split decode / prompt t/s, L4 gemma-4-26B-A4B:
# r 0.23 23.5/384 vs 24.5/448, r 0.53 44.9/556 vs 31.2/593, r 0.82 48.5/592 vs 42.0/897.
# RTX PRO 6000 Qwen3.8-Flash-Next: r <= 0.745 decode +24-42%, r 0.846 prompt -6-40%.
# Inkling-2-Mini UD-Q4_K_M at 200K on 16 GB, r 0.33: decode 1.6x (RTX card) to 3.0x (B200 held
# to 16 GB), prompt flat. Break-even sits near r 0.24 (L4 gemma r 0.23 decode 0.96x).
_MOE_CACHE_MIN_RESIDENT_SHARE = 0.25
_MOE_CACHE_MAX_RESIDENT_SHARE = 0.75
# Drafted launches may get the cache. L4 gemma-4 decode cache/split at r 0.53/0.82/0.23:
# MTP 1.76x/1.25x/0.96x, ngram-mod 1.19x/0.87x/1.11x (the band covers the losses).
_MOE_CACHE_WITH_DRAFTER = True
# Skip the spill micro-batch raise if it pushes more than this share of resident experts
# off the GPU. L4 gemma-4: r 0.23 lost 14% (decode -3%), r 0.53/0.82 lost 4-6%.
_MOE_SPILL_UB_MAX_RESIDENT_LOSS = 0.10
# "on" = ungated v0.1.906, "off" = v0.1.905 (no cache / no raise), else auto.
_MOE_CACHE_ENV = "UNSLOTH_MOE_CACHE"
_MOE_CACHE_CPU_SHARE_ENV = "UNSLOTH_MOE_CACHE_CPU_SHARE"
_MOE_CACHE_CPU_SHARE_DEFAULT = "1"
# Gen cap as well as GB/s: PCIe 4 x8 (15.75 GB/s) lost decode at share 1 on every host measured.
_MOE_CACHE_CPU_SHARE_MAX_LINK_GBPS = 16.0
_MOE_CACHE_CPU_SHARE_MAX_LINK_GEN = 3
_PCIE_LANE_GBPS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.877}
# "off" keeps a refused pin without the expert cache (no cache on a memory-mapped load).
_MOE_CACHE_MMAP_ENV = "UNSLOTH_MOE_CACHE_MMAP"
# The expert cache on routed experts left in pageable host memory: a memory-mapped load on a HIP
# build, or on a CUDA build that cannot map them (toolkit before 12.8, or RAM too short for llama.cpp
# to copy them into host memory). A prompt micro-batch then reuses the cache only on a libllama with
# the prompt reuse change (LLAMA_MOE_CACHE_PROMPT_REUSE); older builds re-upload every routed expert
# of every prompt micro-batch. R9700 ROCm, Qwen4-35B-A3B UD-Q4_K_XL, 30 GB RAM, Studio's mmap plan:
# no cache 16K prompt 10.2 s, decode 33.9 tok/s; + cache, reuse build 7.0 s, 64.6 tok/s;
# + cache, older build 12.7 s. "on" admits it on any build, "off" never, else auto (reuse builds).
_MOE_CACHE_PAGEABLE_ENV = "UNSLOTH_MOE_CACHE_PAGEABLE"
_MOE_SPILL_UBATCH_ENV = "UNSLOTH_MOE_SPILL_UBATCH"
# Default serving slots for a MoE whose weights do not fit the discrete GPUs (experts spill to host RAM).
# At 2 slots one chat decodes and prefills as fast as at 4 (Qwen4-35B-A3B with MTP, DFlash2 or no
# drafter, gemma-4-26B-A4B with MTP; RTX 5060 Ti 16 GB and RTX 4090 24 GB) and Qwen4 gets 12-19% more
# context; 1 slot lost 4-32% on two concurrent chats. "off" keeps the requested count; a number sets it.
_MOE_SPILL_SLOTS_ENV = "UNSLOTH_MOE_SPILL_SLOTS"
_MOE_SPILL_DEFAULT_SLOTS = 2


def _moe_resident_expert_share(
    shortfall_bytes: Optional[float], expert_bytes: Optional[int]
) -> Optional[float]:
    """1 - shortfall / expert bytes (the fitter offloads experts first); None if unknown."""
    if shortfall_bytes is None or not expert_bytes or expert_bytes <= 0:
        return None
    return min(1.0, max(0.0, 1.0 - float(shortfall_bytes) / float(expert_bytes)))


# Qwen4 takes the cache whenever routed experts spill, below the band too. Other qwen4exp models (Flash-Next)
# keep the band, so the model is told apart by name (_is_qwen4_family).
_MOE_CACHE_ANY_SPILL_ARCH = "qwen4exp"
# Beyond Qwen4, archs whose spilled loads get the expert cache when a plain pin is refused (measured, see _moe_pins_for_cache).
_MOE_PIN_FOR_CACHE_ARCHS = frozenset({"gemma4"})
# Any other MoE gets the Qwen4 / gemma4 cache paths with the all_moe share gate; "off" restores main's.
_MOE_CACHE_ALL_ENV = "UNSLOTH_MOE_CACHE_ALL"
# Below 0.80 the cache won or tied every timed case vs the --fit split (48 cases, 8-24 GB cards).
_MOE_CACHE_ALL_MAX_RESIDENT_SHARE = 0.80
# A cache holding about one token's routed experts reloads most of them every token.
_MOE_CACHE_ALL_MIN_TOKEN_SETS = 2.0
# Smaller caches lost prefill (Qwen3.6-35B-A3B, 2.9 GB cache: 0.89-0.93x).
_MOE_CACHE_ALL_MIN_MIB = 3072
# gpt-oss-20b decoded 0.88x with the cache on an 8 GB card.
_MOE_CACHE_ALL_EXCLUDED_ARCHS = frozenset({"gpt-oss"})
# Draft depth for the same models when their experts spill: one drafted token gains, two lose.
_SPILLED_MOE_MTP_DRAFT_N_MAX = 1
# Device memory their draft context takes beyond what the fitter projects (its CUDA scratch pool and
# kernels, mostly grown after the first prompt); measured flat in context, slots and draft depth.
_SPILLED_MOE_MTP_SCRATCH_MIB = 480
# Below this resident expert share, a spilled head's drafts cost more expert reads than they save.
_SPILLED_MOE_MTP_MIN_RESIDENT_SHARE = 0.3
# Fewer decode threads than this and a spilled head's verify rows cost more host expert work than the drafts save.
# MTP n1 vs no drafting, Qwen4-35B-A3B UD-Q4_K_XL, Studio's 16 GB plan with the expert cache: Kaggle T4 (2 threads)
# -7% d0 / -12% 16K; RTX 5060 Ti on an EPYC host +8% / -2% at 23 threads, -3% / -11% held to 2. DFlash2 n3 did not
# move with the thread count there (+26% / +8% at both), so only embedded MTP stands down.
_SPILLED_MOE_MTP_MIN_DECODE_THREADS = 3


def _moe_cache_share_admits(
    resident_share: Optional[float],
    *,
    drafter: bool,
    switch: str = "auto",
    any_spill: bool = False,
    all_moe: bool = False,
    min_share: float = 0.0,
) -> bool:
    """Whether ``--moe-cache-mib auto`` beats the --fit split at this resident share; ``any_spill``
    admits every spilled share (see _is_qwen4_family), ``all_moe`` every share in [min_share, 0.80)."""
    if switch != "auto":
        return switch == "on"
    if drafter and not _MOE_CACHE_WITH_DRAFTER:
        return False
    if any_spill:
        return resident_share is not None and resident_share < 1.0
    if all_moe:
        return (
            resident_share is not None
            and min_share <= resident_share < _MOE_CACHE_ALL_MAX_RESIDENT_SHARE
        )
    return (
        resident_share is not None
        and _MOE_CACHE_MIN_RESIDENT_SHARE <= resident_share <= _MOE_CACHE_MAX_RESIDENT_SHARE
    )


def _moe_cache_cpu_share_tokens(
    cmd: Sequence[str],
    caps: Optional[Mapping[str, Any]],
    env: Optional[Mapping[str, str]] = None,
    link_gbps: Optional[float] = None,
    link_gen: Optional[int] = None,
) -> list[str]:
    if not (caps or {}).get("supports_moe_cache_cpu_share"):
        return []
    if any(
        a == "--moe-cache-cpu-share" or str(a).startswith("--moe-cache-cpu-share=") for a in cmd
    ):
        return []
    source_env = os.environ if env is None else env
    # An argv value would override the user's own env share.
    if str(source_env.get("LLAMA_ARG_MOE_CACHE_CPU_SHARE") or "").strip():
        return []
    raw = (source_env.get(_MOE_CACHE_CPU_SHARE_ENV) or "").strip().lower()
    if raw in _MOE_SWITCH_OFF:
        return []
    if raw in ("", "auto"):
        if (
            link_gbps is None
            or link_gbps > _MOE_CACHE_CPU_SHARE_MAX_LINK_GBPS
            or link_gen is None
            or link_gen > _MOE_CACHE_CPU_SHARE_MAX_LINK_GEN
        ):
            return []
        raw = _MOE_CACHE_CPU_SHARE_DEFAULT
    elif raw in _MOE_SWITCH_ON:
        raw = _MOE_CACHE_CPU_SHARE_DEFAULT
    try:
        share = float(raw)
        if math.isnan(share):
            raise ValueError(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a number in [0, 1]; using %s.",
            _MOE_CACHE_CPU_SHARE_ENV,
            raw,
            _MOE_CACHE_CPU_SHARE_DEFAULT,
        )
        share = float(_MOE_CACHE_CPU_SHARE_DEFAULT)
    share = min(max(share, 0.0), 1.0)
    if share <= 0.0:
        return []
    return ["--moe-cache-cpu-share", f"{share:g}"]


def _spill_mtp_below_floor(resident_share: Optional[float], *, cached: bool = False) -> bool:
    if _moe_switch(_QWEN4_CTX_POLICY_ENV) == "off":
        floor = _SPILLED_MOE_MTP_MIN_RESIDENT_SHARE
    elif cached:
        floor = _QWEN4_CACHED_SPILL_MTP_MIN_RESIDENT_SHARE
    else:
        floor = _QWEN4_SPILLED_MTP_MIN_RESIDENT_SHARE
    return resident_share is not None and resident_share < floor


def _spill_mtp_host_too_weak(
    resident_share: Optional[float], decode_threads: Optional[int]
) -> bool:
    """Whether the host has too few decode threads for a spilled MoE head to draft; unpriceable = no."""
    return (
        resident_share is not None
        and resident_share < 1.0
        and decode_threads is not None
        and decode_threads < _SPILLED_MOE_MTP_MIN_DECODE_THREADS
    )


def _moe_spill_default_slots(
    n_parallel: int,
    resident_share: Optional[float],
    *,
    slots_from_default: bool,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[int]:
    """The slot count for a default-slot MoE load whose routed experts spill (``resident_share``, the
    share of the weights the GPUs hold, below 1), or None to keep ``n_parallel``. An unpriceable share
    keeps it unless the switch is "on"."""
    raw = str((os.environ if env is None else env).get(_MOE_SPILL_SLOTS_ENV) or "").strip().lower()
    if raw in _MOE_SWITCH_OFF:
        return None
    target = int(raw) if raw.isdigit() and int(raw) >= 1 else _MOE_SPILL_DEFAULT_SLOTS
    if not slots_from_default or n_parallel <= target:
        return None
    if resident_share is None:
        return target if raw in _MOE_SWITCH_ON and not raw.isdigit() else None
    return target if resident_share < 1.0 else None


def _moe_spill_raise_keeps_experts(
    share_before: Optional[float],
    share_after: Optional[float],
    *,
    switch: str = "auto",
) -> bool:
    """Keep the spill micro-batch raise? Nothing spilling = no; unpriceable = yes."""
    if switch != "auto":
        return switch == "on"
    if share_before is None:
        return True
    if share_before >= 1.0:
        return False
    if share_after is None:
        return True
    return share_before - share_after <= _MOE_SPILL_UB_MAX_RESIDENT_LOSS * share_before


# User placement: the fitter aborts on most of it, and the cache refuses >1 device (--rpc adds one).
_MOE_CACHE_USER_OWNED_FLAGS = (
    frozenset({"--moe-cache-mib", "-ot", "--override-tensor", "--rpc"})
    | _CPU_FFN_COUNT_FLAGS
    | _DEVICE_FLAGS
    | _GPU_LAYER_FLAGS
    | _MOE_OFFLOAD_FLAGS
    | _SPLIT_MODE_FLAGS
    | _TENSOR_SPLIT_FLAGS
)
_MOE_CACHE_USER_OWNED_ENV = (
    "LLAMA_ARG_MOE_CACHE_MIB",
    "LLAMA_ARG_OVERRIDE_TENSOR",
    "LLAMA_ARG_CPU_MOE",
    "LLAMA_ARG_N_CPU_MOE",
    "LLAMA_ARG_N_CPU_FFN",
    "LLAMA_ARG_DEVICE",
    "LLAMA_ARG_MAIN_GPU",
    "LLAMA_ARG_SPLIT_MODE",
    "LLAMA_ARG_TENSOR_SPLIT",
    "LLAMA_ARG_RPC",
)
# Exact startup errors: healthy launches also log "moe cache auto:" and "MoE cache size =".
_MOE_CACHE_ERROR_RE = re.compile(
    r"MoE cache (?:requires a GPU backend|does not support tensor parallelism"
    r"|requires a MoE model|is too small to hold the experts of one token)"
    r"|failed to (?:create the MoE cache context|allocate the MoE cache buffers)"
    r"|the MoE cache is too small for the experts selected in layer",
    re.IGNORECASE,
)

_LAZY_READ_TENSORS = _LOOKUP_LAZY_READ_TENSORS
_LAZY_READ_AUTO_MIN_BYTES = _LOOKUP_LAZY_READ_AUTO_MIN_BYTES
_LAZY_RESIDENT_MARGIN_FRAC = 0.10
# Embedded NextN/MTP heads llama.cpp skips at load unless --spec-type draft-mtp, measured:
# Nemotron 3.5 Super: b11642 + ggml-org#30520; qwen35*, glm5-next/glm5next: b12776; qwen4exp: ggml-org 59b7165.
_NEXTN_SKIPPED_WITHOUT_MTP_ARCHS = frozenset(
    {"nemotron_h_moe", "qwen35", "qwen35moe", "glm5-next", "glm5next", "qwen4exp"}
)
# qwen35 loaded NextN unconditionally before b10212 (llama.cpp 82dbc4f017).
_NEXTN_SKIP_MIN_BUILD = {"qwen35": 10212, "qwen35moe": 10212}
# From b12676 llama.cpp replays these targets' pending tokens: no per-draft-token rollback copies.
_RS_REPLAY_ARCHS = frozenset(
    {
        "qwen35",
        "qwen35moe",
        "qwen4exp",
        "clover_moe",
        "kimi-k3",
        "kimi-k31",
        "glm5-next",
        "glm5next",
        "bailingmoe3",
        "raon1",
    }
)
_RS_REPLAY_MIN_BUILD = 12676
# --tensor-read-lazy predates ggml-org/llama.cpp#27969; a build reads only its own spelling.
_LAZY_MODE_SPELLINGS: dict[str, tuple[frozenset[str], str]] = {
    "--lazy-mode": (frozenset({"-lzm", "--lazy-mode"}), "LLAMA_ARG_LAZY_MODE"),
    "--tensor-read-lazy": (frozenset({"--tensor-read-lazy"}), "LLAMA_ARG_TENSOR_READ_LAZY"),
}


# llama-server's --cache-ram default (MiB): the host-RAM prompt cache it grows into.
_LLAMA_CACHE_RAM_DEFAULT_MIB = 8192
# llama-server's own host RAM with every layer on a GPU (0.9 GiB on a T4); the fit charges VRAM only.
_LLAMA_SERVER_HOST_MIB = 1024
# Share of total host RAM a --load-mode none launch may hold: the host-side weights it pins
# (cudaMallocHost, never paged out) plus what llama-server grows into after load. Measured with
# Inkling-2-Mini UD-IQ3_XXS on an 8 GB card and a 16 GB host: a 7.7 GB peak (49%) ran, 10-11 GB
# (63-70%) hung the machine. Above it the load keeps mmap, whose weight pages the OS can evict.
_PINNED_HOST_SAFE_FRAC = 0.5
# Windows CUDA keeps less: the desktop compositor and the WDDM sysmem fallback share the same RAM.
_PINNED_HOST_SAFE_FRAC_WINDOWS = 0.4
# A memory-mapped MoE spill on Windows CUDA decodes at about half speed, so it may pin past the share cap
# while max(6 GiB, 15% of RAM) stays free; "off" keeps the share cap. Hosts of 16 GiB or less keep the
# cap: the hang behind it was a 16 GB host pinning 63-70%, i.e. about 5-6 GiB left free.
_WIN_MOE_PIN_ENV = "UNSLOTH_WIN_MOE_PIN"
_WIN_MOE_PIN_FREE_MIB = 6 * 1024
_WIN_MOE_PIN_FREE_FRAC = 0.15
_WIN_MOE_PIN_MIN_TOTAL_MIB = 16 * 1024
# Linux ROCm too: mmap'd expert pages get evicted and re-read from disk every token (14 tok/s mmap, 50.9 pinned).
_ROCM_MOE_PIN_ENV = "UNSLOTH_ROCM_MOE_PIN"
# A cushion, not a measured term: a load right after an mmap load of the same file pushed other memory to swap.
_ROCM_MOE_PIN_LOAD_MARGIN_MIB = 4 * 1024
# Small cards default to one slot once weights spill to RAM; extra slots cost RAM, not VRAM.
_SMALL_CARD_SINGLE_SLOT_MIB = 12 * 1024
# Below this a prompt cache cannot hold a useful saved state; 0 turns it off instead.
_CACHE_RAM_MIN_USEFUL_MIB = 256
# Share of room beside the load a lowered --cache-ram may take; the cache fills to its cap (keeps
# earlier prompts), the other half absorbs what the fit does not price (desktop, browser, WDDM
# sysmem spill), keeping the 8 GB + 16 GB Inkling-2-Mini peak under 9 GiB on Linux and Windows.
_CACHE_RAM_LOWERED_SHARE = 0.5


def _prompt_cache_host_bytes(
    cache_ram: Optional[int],
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]] = None,
    *,
    supports_cache_ram: bool,
) -> Optional[int]:
    """Host RAM llama-server's prompt cache may grow into; None when unbounded (-1) or unreadable.
    Env, then the launch value, then last-wins pass-through flag; 0 without cache support."""
    if not supports_cache_ram:
        return 0
    source_env = os.environ if env is None else env
    value: object = _LLAMA_CACHE_RAM_DEFAULT_MIB
    if str(source_env.get("LLAMA_ARG_CACHE_RAM") or "").strip():
        value = source_env.get("LLAMA_ARG_CACHE_RAM")
    if cache_ram is not None:
        value = cache_ram
    try:
        override = _last_flag_value(extra_args, _CACHE_RAM_FLAGS)
        if override is not None:
            value = override
        text = str(value).strip().lower()
        # The fork's "auto" never sizes above the default.
        mib = _LLAMA_CACHE_RAM_DEFAULT_MIB if text == "auto" else int(text)
    except (TypeError, ValueError):
        return None
    return None if mib < 0 else mib * 1024 * 1024


def _argv_loads_pinned(argv: Iterable[str], env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``argv`` (with the env twins) loads the weights into a pinned host
    copy, i.e. ``--load-mode none``: no mmap, no page-lock, no DirectIO."""
    mlock, reserves_ram, direct_io = resolve_effective_load_state(list(argv), env)
    return bool(reserves_ram and not mlock and not direct_io)


def _moe_cache_host_expert_bytes(expert_bytes: int, shortfall_bytes: Optional[float]) -> int:
    """Routed-expert bytes an expert-cache load keeps in host RAM: what the fit leaves on the CPU
    (its VRAM shortfall, capped at every expert), or every expert when the shortfall is unpriced."""
    if not expert_bytes or expert_bytes <= 0 or shortfall_bytes is None:
        return max(0, int(expert_bytes or 0))
    return int(min(expert_bytes, max(0.0, float(shortfall_bytes))))


def _moe_cache_dropped_by_mmap(
    fit_load_mode: Optional[str],
    requested_load_mode: Optional[str],
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]],
) -> bool:
    """Whether a planned --moe-cache-mib will be dropped at launch because the load stays mmap:
    Studio's fit kept mmap and nothing else (the request, extra args, inherited env) names a
    load mode, so the argv never loads pinned (``_argv_loads_pinned``)."""
    return (
        fit_load_mode is None
        and not requested_load_mode
        and not extra_args_select_load_mode(extra_args)
        and not memory_env_selects_load_mode(env)
    )


_GPU_MEMORY_SKIP_TORCH: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "_GPU_MEMORY_SKIP_TORCH", default = False
)


def _gpu_device_node_present() -> bool:
    """Whether this host exposes a GPU device node (ROCm, NVIDIA, WSL)."""
    if sys.platform == "darwin":
        return False
    if os.name == "nt":
        return True
    return any(os.path.exists(p) for p in ("/dev/kfd", "/dev/nvidiactl", "/dev/dxg"))


@contextlib.contextmanager
def _without_torch_gpu_probe():
    token = _GPU_MEMORY_SKIP_TORCH.set(True)
    try:
        yield
    finally:
        _GPU_MEMORY_SKIP_TORCH.reset(token)


def _effective_lazy_mode(
    extra_args: Optional[Iterable[str]],
    env: Optional[Mapping[str, str]] = None,
    *,
    flag: str = "--lazy-mode",
) -> str:
    """llama.cpp's lazy mode for this launch: env first, then last-wins argv, both in
    the build's own spelling ``flag``.

    A value llama-server would refuse reads as "off", which discounts nothing."""
    source_env = os.environ if env is None else env
    flags, env_name = _LAZY_MODE_SPELLINGS.get(flag, _LAZY_MODE_SPELLINGS["--lazy-mode"])
    mode = "auto"
    value = str(source_env.get(env_name) or "").strip().lower()
    if value:
        mode = value
    try:
        value = _last_flag_value(extra_args, flags)
    except ValueError:
        return "off"
    if value:
        mode = value.strip().lower()
    return mode if mode in ("auto", "on", "on-direct") else "off"


def _lazy_read_bytes(
    architecture: Optional[str], tensor_bytes: Mapping[str, int], mode: str
) -> int:
    """Bytes of ``tensor_bytes`` llama.cpp reads lazily under ``mode``."""
    return _lookup_lazy_read_bytes(architecture, tensor_bytes, mode)


_HOST_INPUT_HEAD_NAMES = frozenset({"token_embd.weight", "output.weight"})


def _is_host_input_or_head_tensor(name: str) -> bool:
    """token_embd, output.weight and any per-layer lookup table: the host-pinned input tensors."""
    return name in _HOST_INPUT_HEAD_NAMES or _is_per_layer_embedding(name)


def _override_places_tensor_on_device(
    name: str,
    extra_args: Optional[Iterable[str]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Whether the first tensor override (env or argv) matching ``name`` may put it on a device; a
    device pattern Python cannot read counts as a match."""
    from core.inference.offload_layout import std_regex

    for pattern, on_host in _main_tensor_overrides(extra_args, env):
        regex = std_regex(pattern)
        if regex is None:
            if not on_host:
                return True
        elif regex.search(name):
            return not on_host
    return False


def _main_tensor_overrides(
    extra_args: Optional[Iterable[str]] = None,
    env: Optional[Mapping[str, str]] = None,
    *,
    n_cpu_moe: Optional[int] = None,
) -> list[tuple[str, bool]]:
    """The main model's ``(pattern, on_host)`` tensor overrides in llama.cpp's order: inherited env
    by option (-ot, -cmoe, -ncmoe, -ncffn), Studio's ``--n-cpu-moe``, then argv. Draft flags place
    the drafter and are not read."""
    from core.inference.offload_layout import (
        FFN_DENSE_OVERRIDE,
        FFN_EXPS_OVERRIDE,
        block_ffn_overrides,
    )

    source_env = os.environ if env is None else env
    overrides: list[tuple[str, bool]] = []

    def add_value(value: str) -> None:
        # parse_tensor_buffer_overrides: comma-separated, split at the first '='.
        for part in str(value).split(","):
            # An empty pattern is a valid regex that matches every tensor.
            pattern, eq, target = part.partition("=")
            if eq:
                overrides.append((pattern, _override_targets_host(f"x={target}")))

    def add_count(raw: Optional[str], body: str) -> None:
        try:
            count = int(str(raw).strip())
        except (TypeError, ValueError):
            return
        overrides.extend((pattern, True) for pattern in block_ffn_overrides(count, body))

    if source_env.get("LLAMA_ARG_OVERRIDE_TENSOR"):
        add_value(source_env["LLAMA_ARG_OVERRIDE_TENSOR"])
    if str(source_env.get("LLAMA_ARG_CPU_MOE") or "") in _LLAMA_ARG_TRUE_VALUES:
        overrides.append((FFN_EXPS_OVERRIDE, True))
    add_count(source_env.get("LLAMA_ARG_N_CPU_MOE"), FFN_EXPS_OVERRIDE)
    add_count(source_env.get("LLAMA_ARG_N_CPU_FFN"), FFN_DENSE_OVERRIDE)
    if n_cpu_moe:
        add_count(str(n_cpu_moe), FFN_EXPS_OVERRIDE)
    args = [str(a) for a in extra_args or ()]
    for i, raw in enumerate(args):
        flag = _flag_name(raw)
        _, eq, inline = raw.partition("=")
        value = inline if eq else (args[i + 1] if i + 1 < len(args) else "")
        if flag in {"-ot", "--override-tensor"}:
            add_value(value)
        elif flag in _MOE_OFFLOAD_FLAGS - _CPU_MOE_COUNT_FLAGS:
            overrides.append((FFN_EXPS_OVERRIDE, True))
        elif flag in _CPU_MOE_COUNT_FLAGS:
            add_count(value, FFN_EXPS_OVERRIDE)
        elif flag in _CPU_FFN_COUNT_FLAGS:
            add_count(value, FFN_DENSE_OVERRIDE)
    return overrides


@functools.lru_cache(maxsize = 8)
def _host_forced_in_files(key: tuple) -> frozenset[str]:
    """``_host_forced_table_archs`` for the files ``key`` names (path, size, mtime)."""
    import mmap

    for path, _size, _mtime in key:
        try:
            with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access = mmap.ACCESS_READ) as m:
                if m.find(_HOST_FORCED_TABLE_MARKER) >= 0:
                    return _HOST_FORCED_TABLE_ARCHS
        except (OSError, ValueError):
            continue
    return frozenset()


def _lazy_read_names(
    architecture: Optional[str], tensor_bytes: Mapping[str, int], mode: str
) -> frozenset[str]:
    """Names of ``tensor_bytes`` llama.cpp reads lazily under ``mode``. It picks the lazy
    (CPU) buffer before applying ``-ot``, so these stay on the host whatever an override says."""
    return frozenset(
        name
        for name, size in (tensor_bytes or {}).items()
        if _lazy_read_bytes(architecture, {name: size}, mode)
    )


def _host_pinned_input_bytes(
    scan: "Optional[tuple[Optional[str], Mapping[str, int], int]]",
    extra_args: Optional[Iterable[str]] = None,
    env: Optional[Mapping[str, str]] = None,
    *,
    lazy_mode: str = "off",
    host_forced: Iterable[str] = (),
) -> int:
    """Bytes llama.cpp keeps on the host however many layers it offloads."""
    if not scan:
        return 0
    architecture, named, _experts = scan
    streamed = _lazy_read_names(architecture, named, lazy_mode)
    total = 0
    for name, size in (named or {}).items():
        if _is_per_layer_embedding(name):
            if (
                name in streamed
                or architecture in host_forced
                or not _override_places_tensor_on_device(name, extra_args, env)
            ):
                total += int(size)
    token_embd = int((named or {}).get("token_embd.weight") or 0)
    if token_embd and int((named or {}).get("output.weight") or 0):
        if not _override_places_tensor_on_device("token_embd.weight", extra_args, env):
            total += token_embd
    return total
