# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server-side KV parking (llama-server ``--preempt-ram``): gating, the resident-window cap, notices,
park grace, RAM sizing.

A llama-server that parks swaps a sequence's KV to host RAM when the shared ``--kv-unified`` pool is
full, instead of failing a request; Studio admits by slots once the running server reports it in
``/props.preempt``. Studio never changes today's plan for it (slots, cache types, drafter, placement,
single-slot opt-ins). Only when ``UNSLOTH_KV_RESIDENT_SEQS`` (a count or ``auto``) or the user asks, and the
build has the resident-window contract (KV_RESIDENT_CONTRACT), it caps the resident sliding windows
(``--kv-resident-seqs R``) and spends what that frees on context in the same memory.

The gate is the server Studio spawns and the libraries it links, read without spawning it. A build
without the preemption marker gets exactly the non-parking launch. ``UNSLOTH_LLAMA_SERVER_PREEMPT=0``
(or false / no / off) turns the feature off everywhere; ``1`` also parks on a build without the contract
and where parking was not measured (all but Gemma 4 on NVIDIA under x86-64 Linux). Parking is by swap
only: every recompute opt-in is dropped from the final argv and environment.
"""

from __future__ import annotations

import os
import re
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Union

PREEMPT_ENV = "UNSLOTH_LLAMA_SERVER_PREEMPT"
_OFF_VALUES = frozenset({"0", "false", "no", "off"})

DSV4_POOL_ENV = "LLAMA_DSV4_PREEMPT_POOL"

PREEMPT_RAM_MARKERS = (b"LLAMA_ARG_PREEMPT_RAM",)
DSV4_PREEMPT_POOL_MARKERS = (b"LLAMA_DSV4_PREEMPT_POOL",)

# Resident-window contract: --kv-resident-seqs N (#739) with the recurrent rows (#747) and the Qwen4 k-pool
# (#748) sized for N. Studio caps the resident windows only when the spawned server, its common library
# and the libllama they link carry every marker below (one library set, never stray siblings).
# common/arg.cpp: .set_env("LLAMA_ARG_KV_RESIDENT_SEQS") (server or libllama-common).
KV_RESIDENT_COMMON_MARKERS = (b"LLAMA_ARG_KV_RESIDENT_SEQS",)
# libllama kill switches, one per pin: resident windows, recurrent rows (hybrid pricing) and the Qwen4 QSA
# k-pool. The lone-sequence attention path and the park layout (LLAMA_KVU_FAST_*) are not part of the
# contract: they change no memory, and a restored chat differs by rounding at most, like any shared batch.
KV_RESIDENT_LIB_ENVS = (
    "LLAMA_KVU_RESIDENT",
    "LLAMA_KVU_RSROWS",
    "LLAMA_KVU_QSAPOOL",
)
KV_RESIDENT_LIB_MARKERS = tuple(name.encode() + b"\0" for name in KV_RESIDENT_LIB_ENVS)
# tools/server: the 400 for an n_cmpl family larger than R, in the wording of the builds whose parking is fixed
# (a waiting prompt cannot block or fail a running one, a parked slot is no prompt donor). Earlier builds say
# "at once, but this server keeps" there, which Studio releases before this contract look for: parking stays off.
KV_RESIDENT_SERVER_MARKERS = (b"recurrent state rows in parallel; this server keeps",)
# Bumped whenever the marker set above changes meaning.
KV_RESIDENT_CONTRACT = 4
# tools/server log line of the builds that load a hybrid model's saved chat (one that finished a turn, lies in the
# RAM prompt cache and goes on) only once a recurrent state row is free. Earlier builds load it at once, fail, and
# clean up so slowly that no chat gets a token meanwhile: there Studio parks no hybrid model on its own.
HYBRID_RESTORE_MARKERS = (
    b"no recurrent state row is free: the saved chat is loaded when the request starts",
)
# At 0 in the server's environment: the windows are not capped, so Studio prices a window per slot.
_KV_RESIDENT_PRICE_KILLS = ("LLAMA_KVU_RESIDENT",)
KVU_RESIDENT_ENV = "LLAMA_KVU_RESIDENT"
KV_RESIDENT_ARG_ENV = "LLAMA_ARG_KV_RESIDENT_SEQS"
PREEMPT_RAM_ARG_ENV = "LLAMA_ARG_PREEMPT_RAM"
PREEMPT_RECOMPUTE_ARG_ENV = "LLAMA_ARG_PREEMPT_RECOMPUTE"
# Opt-in: Studio's own resident count (e.g. 1 = most context for one user, others wait in host RAM).
STUDIO_RESIDENT_ENV = "UNSLOTH_KV_RESIDENT_SEQS"
# ``auto`` goes below the throughput-safe count only when that leaves less context than this.
KV_RESIDENT_NEEDED_CTX = 32768
_ON_VALUES = frozenset({"1", "true", "yes", "on"})

PREEMPT_NOTICES_MIN = 2

PARK_GRACE_CAP_S = 1800.0

# Per parked slot on top of its KV: sampler, draft and recurrent bookkeeping (#10301 sizing).
PREEMPT_RAM_SLOT_MARGIN_MIB = 64
PREEMPT_RAM_HOST_SHARE = 0.25
PREEMPT_RAM_RESERVE_FLOOR_MIB = 4096
PREEMPT_RAM_RESERVE_SHARE = 0.15

DSV4_ARCHITECTURES = frozenset({"deepseek4", "deepseek41"})

_GATED_OFF_ARCHITECTURES = frozenset(
    {
        "mamba",
        "mamba2",
        "rwkv6",
        "rwkv6qwen2",
        "rwkv7",
        "arwkv7",
    }
)


# llama.cpp's llm_arch_is_hybrid (kvu-r15/final3) plus NemoChonk: recurrent state rows beside the KV cells,
# which --kv-resident-seqs caps too (rsrows), so a multi-slot plan keeps at least 2.
HYBRID_ROW_ARCHITECTURES = frozenset(
    {
        "bailingmoe3",
        "clover_moe",
        "deepseek4",
        "deepseek41",
        "falcon-h1",
        "glm5-next",
        "granitehybrid",
        "inkling",
        "inkling2",
        "inkling2_loop",
        "jamba",
        "kimi-k3",
        "kimi-k31",
        "kimi-linear",
        "lfm2",
        "lfm2moe",
        "lfm3",
        "metis16",
        "minimax-01",
        "nemochonk",
        "nemotron_h",
        "nemotron_h_moe",
        "plamo2",
        "qwen35",
        "qwen35moe",
        "qwen3next",
        "qwen4exp",
        "raon1",
        "zaya1",
        "zonos3",
    }
)


def has_recurrent_rows(architecture: Optional[str]) -> bool:
    return (architecture or "").strip().lower() in HYBRID_ROW_ARCHITECTURES


def preempt_switch_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """False only when ``UNSLOTH_LLAMA_SERVER_PREEMPT`` is 0/false/no/off; unset (auto) and 1 are on,
    the build's markers deciding the rest."""
    value = (os.environ if env is None else env).get(PREEMPT_ENV)
    return value is None or value.strip().lower() not in _OFF_VALUES


def preempt_switch_forced(env: Optional[Mapping[str, str]] = None) -> bool:
    """``UNSLOTH_LLAMA_SERVER_PREEMPT=1``: park even on a build without the resident-window pins."""
    value = (os.environ if env is None else env).get(PREEMPT_ENV)
    return value is not None and value.strip().lower() in _ON_VALUES


def parking_asked(extra_args, env: Optional[Mapping[str, str]] = None) -> bool:
    """``UNSLOTH_LLAMA_SERVER_PREEMPT=1`` or the user's own ``--preempt-ram``: park where it was not measured too."""
    env = os.environ if env is None else env
    return preempt_switch_forced(env) or extra_args_preempt_ram(extra_args, env) is not None


def kv_resident_killed(env: Optional[Mapping[str, str]] = None) -> bool:
    """A kill switch the server inherits turns the resident cap off."""
    env = os.environ if env is None else env
    return any(str(env.get(name) or "").strip() == "0" for name in _KV_RESIDENT_PRICE_KILLS)


def architecture_gated_off(architecture: Optional[str]) -> bool:
    return (architecture or "").strip().lower() in _GATED_OFF_ARCHITECTURES


def is_dsv4_architecture(architecture: Optional[str]) -> bool:
    return (architecture or "").strip().lower() in DSV4_ARCHITECTURES


def dsv4_pool_killed(env: Optional[Mapping[str, str]] = None) -> bool:
    """``LLAMA_DSV4_PREEMPT_POOL=0`` in the environment the server inherits disables libllama's row pool."""
    value = (os.environ if env is None else env).get(DSV4_POOL_ENV)
    return value is not None and value.strip() == "0"


def dsv4_can_park(has_pool_marker: bool, env: Optional[Mapping[str, str]] = None) -> bool:
    return bool(has_pool_marker) and not dsv4_pool_killed(env)


@dataclass(frozen = True)
class ServerPreempt:
    """``/props.preempt`` of one llama-server process."""

    enabled: bool
    ram_mib: int
    notices: int
    policy: Optional[str] = None
    resident: int = 0
    # /props.preempt.recompute: the server may drop and re-prefill a generating sequence.
    recompute: bool = False

    @property
    def parks(self) -> bool:
        # A build that parks without the notices would leave stream readers blind to the park; Studio's
        # slot admission also assumes swap parks only.
        return (
            self.enabled
            and self.notices >= PREEMPT_NOTICES_MIN
            and self.ram_mib != 0
            and not self.recompute
        )


def parse_props_preempt(props: Optional[Mapping]) -> Optional[ServerPreempt]:
    """None for a server without ``/props.preempt`` (stock or older builds)."""
    if not isinstance(props, Mapping):
        return None
    raw = props.get("preempt")
    if not isinstance(raw, Mapping):
        return None
    try:
        ram_mib = int(raw.get("ram_mib") or 0)
    except (TypeError, ValueError):
        ram_mib = 0
    try:
        notices = int(raw.get("notices") or 0)
    except (TypeError, ValueError):
        notices = 0
    policy = raw.get("policy")
    try:
        resident = max(0, int(raw.get("resident") or 0))
    except (TypeError, ValueError):
        resident = 0
    return ServerPreempt(
        resident = resident,
        enabled = raw.get("enabled") is True,
        ram_mib = ram_mib,
        notices = notices,
        policy = policy if isinstance(policy, str) else None,
        recompute = raw.get("recompute") is True,
    )


def server_instance_key(backend) -> Optional[tuple]:
    """Identity of the llama-server process a backend talks to now: a relaunch or a model swap changes it."""
    process = getattr(backend, "_process", None)
    if process is None:
        return None
    return (id(process), getattr(process, "pid", None), getattr(backend, "_port", None))


def record_server_preempt(backend, props: Optional[Mapping]) -> Optional[ServerPreempt]:
    """Store ``/props.preempt`` against the current server process (never process-global)."""
    info = parse_props_preempt(props)
    backend._server_preempt = (server_instance_key(backend), info)
    planned = int(getattr(backend, "_kv_resident_seqs_planned", 0) or 0)
    if info is not None and planned and info.resident != planned:
        # Priced for R windows but the server keeps another count: say so (the planner over-priced if larger).
        import logging
        logging.getLogger(__name__).warning(
            "llama-server applies --kv-resident-seqs %d; the launch priced %d.",
            info.resident,
            planned,
        )
    return info


def server_confirms_parking(backend, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether THIS backend's running llama-server parks: env switch, model gate, then its own /props."""
    if backend is None or not preempt_switch_on(env):
        return False
    architecture = getattr(backend, "_architecture", None)
    if architecture_gated_off(architecture):
        return False
    if is_dsv4_architecture(architecture) and not (
        getattr(backend, "_preempt_dsv4_pool", False) and not dsv4_pool_killed(env)
    ):
        return False
    if int(getattr(backend, "effective_parallel_slots", 1) or 1) < 2:
        return False
    recorded = getattr(backend, "_server_preempt", None)
    if not isinstance(recorded, tuple) or len(recorded) != 2:
        return False
    key, info = recorded
    if info is None or key is None or key != server_instance_key(backend):
        return False
    return info.parks


# ---- argv / env resolution: llama.cpp reads long options with "_" as "-" and argv over LLAMA_ARG_*.


def flag_name(token) -> str:
    """The option a token names as llama.cpp's parser sees it: ``--kv_resident_seqs=2`` -> ``--kv-resident-seqs``."""
    text = str(token)
    if not text.startswith("--"):
        return text
    return text.split("=", 1)[0].replace("_", "-")


def _last_int_arg(args, flag: str) -> Optional[int]:
    """The last integer the argv gives ``flag`` (``--flag N`` or ``--flag=N``, any ``_`` spelling)."""
    value: Optional[int] = None
    args = [str(a) for a in (args or ())]
    for i, raw in enumerate(args):
        if flag_name(raw) != flag:
            continue
        if "=" in raw and raw.startswith("--"):
            text = raw.split("=", 1)[1]
        elif i + 1 < len(args):
            text = args[i + 1]
        else:
            continue
        try:
            value = int(text)
        except ValueError:
            continue
    return value


def _env_int(env: Mapping[str, str], name: str) -> Optional[int]:
    value = env.get(name)
    if value is None or not str(value).strip():
        return None
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def args_kv_unified(args, env: Optional[Mapping[str, str]] = None) -> Optional[bool]:
    """The last ``-kvu`` / ``-no-kvu`` (any spelling) in argv, else ``LLAMA_ARG_KV_UNIFIED``; None = unset."""
    value: Optional[bool] = None
    for raw in args or ():
        name = flag_name(raw)
        if name in ("-kvu", "--kv-unified"):
            value = True
        elif name in ("-no-kvu", "--no-kv-unified"):
            value = False
    if value is None:
        raw = (os.environ if env is None else env).get("LLAMA_ARG_KV_UNIFIED")
        if raw is not None and raw.strip():
            value = raw.strip().lower() in _ON_VALUES
    return value


def extra_args_preempt_ram(extra_args, env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The ``--preempt-ram`` the server will read: the last one in argv (any spelling, with or without
    ``=``), else ``LLAMA_ARG_PREEMPT_RAM`` from ``env`` (only when ``env`` is given); None = unset."""
    named = _last_int_arg(extra_args, "--preempt-ram")
    if named is not None or env is None:
        return named
    return _env_int(env, PREEMPT_RAM_ARG_ENV)


def user_kv_resident_seqs(extra_args, env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The ``--kv-resident-seqs`` a user chose: extra args (any spelling), else ``LLAMA_ARG_KV_RESIDENT_SEQS``."""
    named = _last_int_arg(extra_args, "--kv-resident-seqs")
    if named is not None:
        return named
    return _env_int(os.environ if env is None else env, KV_RESIDENT_ARG_ENV)


def studio_resident_opt_in(env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """``UNSLOTH_KV_RESIDENT_SEQS=N`` (N >= 1): Studio plans N resident windows whatever it costs in throughput."""
    value = _env_int(os.environ if env is None else env, STUDIO_RESIDENT_ENV)
    return value if value is not None and value >= 1 else None


def studio_resident_auto(env: Optional[Mapping[str, str]] = None) -> bool:
    """``UNSLOTH_KV_RESIDENT_SEQS=auto``: Studio picks the count and spends the windows it saves on context."""
    env = os.environ if env is None else env
    return str(env.get(STUDIO_RESIDENT_ENV) or "").strip().lower() == "auto"


def parking_planned(
    *,
    caps: Mapping,
    architecture: Optional[str],
    has_preempt_marker: bool,
    has_dsv4_pool_marker: bool = False,
    has_resident_marker: bool = False,
    measured: bool = True,
    hybrid_unfixed: bool = False,
    extra_args = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Before launch: the build carries the preemption marker (and, for DeepSeek-V4, the row pool one)
    and nothing opts out, so Studio names a budget. /props confirms it after launch; admission keeps
    the fair share until it does. Unset switch: only builds with the resident-window contract, whose
    markers also name the builds with the parking fixes; =1 parks on any build with the preemption
    marker. ``measured`` = the model family, system and backend were timed with parking;
    elsewhere it takes =1 or the user's own --preempt-ram. ``hybrid_unfixed`` = a model with recurrent
    state rows on a build without HYBRID_RESTORE_MARKERS: the same two ways only."""
    env = os.environ if env is None else env
    if not preempt_switch_on(env) or not has_preempt_marker:
        return False
    if not has_resident_marker and not preempt_switch_forced(env):
        return False
    if (not measured or hybrid_unfixed) and not parking_asked(extra_args, env):
        return False
    if not caps.get("supports_kv_unified"):
        return False
    if architecture_gated_off(architecture):
        return False
    if is_dsv4_architecture(architecture) and not dsv4_can_park(has_dsv4_pool_marker, env):
        return False
    if extra_args_preempt_ram(extra_args, env) == 0:
        return False
    if args_kv_unified(extra_args, env) is False:
        return False
    return True


def resident_cap_possible(
    *,
    parking: bool,
    has_resident_marker: bool,
    architecture: Optional[str] = None,
    hybrid_unfixed: bool = False,
    extra_args = None,
    env: Optional[Mapping[str, str]] = None,
) -> bool:
    """Whether a launch may cap the resident windows: parking, the full contract, no kill switch, not DeepSeek-V4
    (per-sequence row streams, which libllama refuses to cap). ``hybrid_unfixed`` (parking_planned): only a count
    the user names, since the stall needs fewer rows than slots."""
    if (
        hybrid_unfixed
        and user_kv_resident_seqs(extra_args, env) is None
        and studio_resident_opt_in(env) is None
    ):
        return False
    return bool(
        parking
        and has_resident_marker
        and not kv_resident_killed(env)
        and not is_dsv4_architecture(architecture)
    )


def _pad_cells(cells: int) -> int:
    return -(-max(0, int(cells)) // 256) * 256


def throughput_safe_resident(
    n_parallel: int,
    window: int,
    ubatch: int,
    *,
    recurrent_rows: bool = False,
) -> int:
    """The smallest R whose padded SWA pool, W*R + U cells, still holds every slot's window at once
    (clamp(ceil((N*W - U) / W), 1, N), padding included), so N users batch without parks. A hybrid
    recurrent model needs a state row per generating sequence: at least 2 rows on a multi-slot plan."""
    n = max(1, int(n_parallel or 1))
    w = max(0, int(window or 0))
    u = max(0, int(ubatch or 0))
    if n < 2:
        return n
    if w <= 0:
        r = n
    else:
        r = min(n, max(1, -(-(n * w - u) // w)))
        while r > 1 and _pad_cells(w * (r - 1) + u) >= n * w:
            r -= 1
    if recurrent_rows:
        r = max(r, 2)
    return min(n, r)


def resident_candidates(n_parallel: int, safe: int) -> tuple[int, ...]:
    """Capped plans worth pricing, largest R first: the throughput-safe count, 2 and 1 (each below N)."""
    n = max(1, int(n_parallel or 1))
    return tuple(sorted({r for r in (safe, 2, 1) if 1 <= r < n}, reverse = True))


def choose_resident(
    contexts: Mapping[int, int],
    *,
    base_ctx: int,
    safe: int,
    needed_ctx: int = KV_RESIDENT_NEEDED_CTX,
    recurrent_rows: bool = False,
) -> int:
    """R for the launch from the context each capped plan reaches (``contexts[R]``, same memory as the
    uncapped ``base_ctx`` plan): 0 (keep the uncapped plan) unless a cap gains context. Among the gaining
    plans, the smallest R that keeps the uncapped plan's concurrency (R >= ``safe``); a smaller R only
    when that plan stays under ``needed_ctx`` and the smaller one reaches more (never below 2 rows for a
    hybrid recurrent model)."""
    floor = 2 if recurrent_rows else 1
    gaining = {r: c for r, c in contexts.items() if c and c > base_ctx and r >= floor}
    if not gaining:
        return 0
    safe_plans = [r for r in gaining if r >= safe]
    best = min(safe_plans) if safe_plans else 0
    best_ctx = gaining[best] if best else base_ctx
    if best_ctx < needed_ctx:
        smaller = [r for r in gaining if (not best or r < best) and gaining[r] > best_ctx]
        if smaller:
            return max(smaller, key = lambda r: (gaining[r], -r))
    return best


def strip_preempt_recompute(args) -> tuple[list, bool]:
    """``args`` without any positive recompute opt-in (``--preempt-recompute`` / ``--preempt_recompute``)."""
    out, removed = [], False
    for raw in args or ():
        if flag_name(raw) == "--preempt-recompute":
            removed = True
            continue
        out.append(raw)
    return out, removed


def preempt_ram_mib(
    *,
    target_pool_bytes: int,
    draft_pool_bytes: int,
    slots: int,
    available_mib: Optional[int],
    total_mib: Optional[int],
    expert_host_bytes: int = 0,
    unsized_mib: int = 8192,
    draft_kv_bytes: Optional[int] = None,
) -> int:
    """``--preempt-ram`` from host RAM (#10301): need = (target + draft pool + 64 MiB) x slots, each slot may
    park the whole pool; bound = min(25% avail, avail - max(4 GiB, 15% total)) after the experts the load keeps
    in host RAM. 0 turns parking off; unreadable RAM gets the fixed ``unsized_mib``.

    The server runs budget / full state + 1 requests at once, so a budget below one full state means one at a
    time however short the chats: 0 instead, and Studio's fair share runs every slot. A full state is the
    target pool + ``draft_kv_bytes`` (the draft pool also holds the drafter's weights; None = all of it)."""
    slots = max(0, int(slots or 0))
    if slots < 2:
        return 0
    target, draft = max(0, int(target_pool_bytes or 0)), max(0, int(draft_pool_bytes or 0))
    pool_mib = -(-(target + draft) // (1 << 20))
    need = (pool_mib + PREEMPT_RAM_SLOT_MARGIN_MIB) * slots
    draft_kv = draft if draft_kv_bytes is None else min(draft, max(0, int(draft_kv_bytes)))
    state = -(-(target + draft_kv) // (1 << 20)) + PREEMPT_RAM_SLOT_MARGIN_MIB
    if not available_mib or available_mib <= 0:
        if not pool_mib:
            return unsized_mib
        return min(need, unsized_mib) if unsized_mib >= state else 0
    avail = int(available_mib) - -(-max(0, int(expert_host_bytes or 0)) // (1 << 20))
    total = int(total_mib or available_mib)
    reserve = max(PREEMPT_RAM_RESERVE_FLOOR_MIB, int(total * PREEMPT_RAM_RESERVE_SHARE))
    bound = min(int(avail * PREEMPT_RAM_HOST_SHARE), avail - reserve)
    if bound <= 0 or (pool_mib and bound < state):
        return 0
    return int(min(need, bound)) if pool_mib else int(bound)


def host_can_park(available_mib: Optional[int], total_mib: Optional[int]) -> bool:
    """Whether the host bound leaves any RAM to park into; unreadable RAM is sized later (fixed budget)."""
    return (
        preempt_ram_mib(
            target_pool_bytes = 0,
            draft_pool_bytes = 0,
            slots = 2,
            available_mib = available_mib,
            total_mib = total_mib,
        )
        > 0
    )


# Park notices; the index names the completion when n_cmpl > 1.
_NOTICE_RE = re.compile(r"^:\s*(preempted|resumed|recomputed|preempt-keepalive)(?:\s+(\d+))?\s*$")
_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")


def parse_notice(line: Union[str, bytes]) -> Optional[tuple[str, Optional[int]]]:
    """(kind, completion index) of one SSE comment line, or None when it is not a park notice."""
    if isinstance(line, (bytes, bytearray)):
        line = bytes(line).decode("utf-8", "replace")
    match = _NOTICE_RE.match(line.strip("\r\n"))
    if match is None:
        return None
    index = match.group(2)
    return match.group(1), int(index) if index is not None else None


def strip_notices(text: str) -> str:
    """``text`` without park notice lines, for readers that do not skip SSE comments."""
    if ":" not in text:
        return text
    lines = text.splitlines(keepends = True)
    return "".join(line for line in lines if parse_notice(line) is None)


_KEEPALIVE_KEY = "keepalive"
_ROW_WAIT_KEY = "row-wait"

# Streams in flight per llama-server process (server_instance_key), for row_wait_grace.
_streams_lock = threading.Lock()
_streams_in_flight: dict = {}


def streams_in_flight(backend) -> int:
    key = server_instance_key(backend) if backend is not None else None
    with _streams_lock:
        return _streams_in_flight.get(key, 0) if key is not None else 0


def row_wait_grace(backend, others: Optional[int] = None) -> bool:
    """A hybrid model whose recurrent state rows are capped at R (0 < R < slots) holds a new request
    without any SSE notice while R others keep the rows (final3 only logs it), so when R or more
    streams are already in flight its first-token clock runs as a park (capped, ends at its first
    data line). Conservative: the count is Studio's own streams, whatever the server queued."""
    if backend is None or not preempt_switch_on():
        return False
    if not getattr(backend, "_preempt_hybrid_rows", False):
        return False
    try:
        resident = int(getattr(backend, "_kv_resident_seqs_planned", 0) or 0)
        slots = int(getattr(backend, "effective_parallel_slots", 1) or 1)
    except Exception:
        return False
    if not 0 < resident < slots:
        return False
    if others is None:
        others = streams_in_flight(backend)
    return others >= resident


class StreamTicket:
    """One stream counted in flight on its server process until ``close``; ``row_wait`` says
    whether it started behind R others (``row_wait_grace``)."""

    __slots__ = ("key", "row_wait", "_open")

    def __init__(self, key, row_wait: bool) -> None:
        self.key = key
        self.row_wait = row_wait
        self._open = key is not None

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        with _streams_lock:
            left = _streams_in_flight.get(self.key, 0) - 1
            if left > 0:
                _streams_in_flight[self.key] = left
            else:
                _streams_in_flight.pop(self.key, None)

    def __enter__(self) -> "StreamTicket":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# Sync responses whose stream started behind R others (read by LlamaCppBackend._iter_text_cancellable).
_row_wait_responses: "weakref.WeakSet" = weakref.WeakSet()


def grant_row_wait(response) -> None:
    try:
        _row_wait_responses.add(response)
    except TypeError:
        pass


def row_wait_granted(response) -> bool:
    try:
        return response in _row_wait_responses
    except TypeError:
        return False


def stream_started(backend) -> StreamTicket:
    """Count a stream on ``backend``'s llama-server; close the ticket when the stream ends."""
    key = server_instance_key(backend) if backend is not None else None
    if key is None:
        return StreamTicket(None, False)
    with _streams_lock:
        others = _streams_in_flight.get(key, 0)
        _streams_in_flight[key] = others + 1
    return StreamTicket(key, row_wait_grace(backend, others))


class ParkGrace:
    """Stops a stream's first-token and stall timers while llama-server has it parked.

    Fed every raw chunk (``observe``: text or bytes, any split) or every logical SSE line
    (``observe_line``: line endings stripped, as ``aiter_sse_lines`` yields). ``paused_s`` is the
    time spent parked, each park counted up to ``cap_s``; readers add it to their deadlines. Both
    say whether the input held nothing but notices (or a notice still arriving), so keepalives
    never count as output. Parks are tracked per completion index: the clock runs again only once
    every index resumed. ``row_wait`` starts parked: see ``row_wait_grace``; the first data line or
    park notice ends it. Disabled when the switch is off; a server that does not park never sends
    a notice, so it changes nothing there.
    """

    __slots__ = (
        "cap_s",
        "enabled",
        "_clock",
        "_buffer",
        "_parked",
        "_since",
        "_paused",
        "_after_notice",
        "parks",
        "recomputes",
    )

    def __init__(
        self,
        cap_s: float = PARK_GRACE_CAP_S,
        *,
        enabled: Optional[bool] = None,
        clock: Optional[Callable[[], float]] = None,
        row_wait: bool = False,
    ) -> None:
        self.cap_s = float(cap_s)
        self.enabled = preempt_switch_on() if enabled is None else bool(enabled)
        # Looked up per call, so a patched time.monotonic reaches it.
        self._clock = clock or (lambda: time.monotonic())
        self._buffer = ""
        # Parked keys: a completion index (None unindexed), _KEEPALIVE_KEY, _ROW_WAIT_KEY.
        self._parked: set = set()
        self._since: Optional[float] = None
        self._paused = 0.0
        self._after_notice = False
        self.parks = 0
        self.recomputes = 0
        if self.enabled and row_wait:
            self._park(_ROW_WAIT_KEY, self._clock())

    @property
    def parked(self) -> bool:
        return bool(self._parked)

    @property
    def row_waiting(self) -> bool:
        return _ROW_WAIT_KEY in self._parked

    def _park(self, key, now: float) -> bool:
        if key in self._parked:
            return False
        if not self._parked:
            self._since = now
        self._parked.add(key)
        return True

    def _unpark(self, key, now: float) -> None:
        if key not in self._parked:
            return
        self._parked.discard(key)
        if not self._parked and self._since is not None:
            self._paused += min(self.cap_s, max(0.0, now - self._since))
            self._since = None

    def _note(self, kind: str, index: Optional[int], now: float) -> None:
        if kind == "preempted":
            # A real park replaces the row wait (a fresh capped span).
            self._unpark(_ROW_WAIT_KEY, now)
            self._unpark(_KEEPALIVE_KEY, now)
            self.parks += self._park(index, now)
        elif kind == "preempt-keepalive":
            if not self._parked:
                self._park(_KEEPALIVE_KEY, now)
        elif kind == "resumed":
            self._unpark(_ROW_WAIT_KEY, now)
            self._unpark(_KEEPALIVE_KEY, now)
            self._unpark(index, now)
        elif kind == "recomputed":
            self.recomputes += 1

    def _saw_line(self, line: str, now: float) -> None:
        # A data line means the server runs this request: a row wait is over.
        if line.strip() and not line.lstrip().startswith(":"):
            self._unpark(_ROW_WAIT_KEY, now)

    def observe(self, chunk: Union[str, bytes, None]) -> bool:
        """Feed one raw chunk; True when it held park notices (or the start of one) and nothing
        but blank lines besides."""
        if not self.enabled or not chunk:
            return False
        if isinstance(chunk, (bytes, bytearray)):
            chunk = bytes(chunk).decode("utf-8", "replace")
        if ":" not in chunk and not self._buffer:
            if not chunk.strip():
                # Blank keep-alive line of a parked stream still is not output.
                return self.parked
            self._saw_line(chunk, self._clock())
            return False
        text = self._buffer + chunk
        lines = _LINE_SPLIT_RE.split(text)
        self._buffer = lines.pop()
        if len(self._buffer) > 256:
            self._buffer = ""
        now = self._clock()
        saw_notice = False
        only_notices = True
        for line in lines:
            parsed = parse_notice(line)
            if parsed is not None:
                saw_notice = True
                self._note(parsed[0], parsed[1], now)
            elif line.strip():
                only_notices = False
                self._saw_line(line, now)
        pending_notice = False
        if self._buffer:
            if parse_notice(self._buffer) is not None or _could_be_notice(self._buffer):
                # A notice split across chunks is not output either.
                pending_notice = True
            else:
                only_notices = False
                self._saw_line(self._buffer, now)
        return (saw_notice or pending_notice) and only_notices

    def observe_line(self, line: Union[str, bytes, None]) -> bool:
        """Feed one logical SSE line (no line ending); True for a park notice, the blank line that
        ends one, and a blank line while parked."""
        if not self.enabled or line is None:
            return False
        if isinstance(line, (bytes, bytearray)):
            line = bytes(line).decode("utf-8", "replace")
        line = line.rstrip("\r\n")
        now = self._clock()
        parsed = parse_notice(line)
        if parsed is not None:
            self._note(parsed[0], parsed[1], now)
            self._after_notice = True
            return True
        after_notice, self._after_notice = self._after_notice, False
        if not line.strip():
            return after_notice or self.parked
        self._saw_line(line, now)
        return False

    def paused_s(self, now: Optional[float] = None) -> float:
        """Parked seconds so far, each park capped at ``cap_s``."""
        if not self.enabled:
            return 0.0
        paused = self._paused
        if self._since is not None:
            now = self._clock() if now is None else now
            paused += min(self.cap_s, max(0.0, now - self._since))
        return paused


def _could_be_notice(prefix: str) -> bool:
    stripped = prefix.lstrip()
    if not stripped.startswith(":"):
        return False
    body = stripped[1:].lstrip()
    return any(
        word.startswith(body) or body.startswith(word)
        for word in ("preempted", "resumed", "recomputed", "preempt-keepalive")
    )
