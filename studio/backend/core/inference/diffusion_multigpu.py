# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Several CUDA/ROCm cards in ONE computer per pipeline (single process, single host, no NCCL and no multi-node),
split only at component or denoiser-call boundaries, never inside a forward. Component placement and the guidance
(CFG) split keep outputs bit-identical to one card; splitting a batch across cards changes the GEMM shapes each card
runs, so a batch split can differ slightly from one card. UNSLOTH_DIFFUSION_MULTIGPU=0 disables."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import functools
import gc
import math
import os
import queue
import sys
import threading
import time
import types
import weakref
from collections import OrderedDict
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Optional, Sequence
from . import diffusion_card_trial as card_trial
from . import media_load_ids
from .diffusion_compiling import is_compiling as _thread_compiling
from .diffusion_load_stop import raise_if_load_stopped

MULTIGPU_ENV = "UNSLOTH_DIFFUSION_MULTIGPU"
CFG_PARALLEL_ENV = "UNSLOTH_DIFFUSION_CFG_PARALLEL"

DENOISER_ATTRS: tuple[str, ...] = (
    "transformer",
    "transformer_2",
    "unconditional_transformer",
    "unet",
)
_KEEP_WITH_DENOISER_PREFIXES: tuple[str, ...] = ("controlnet",)
_ENTRY_METHODS: tuple[str, ...] = (
    "forward",
    "encode",
    "decode",
    "get_text_features",
    "get_image_features",
)
# MemoryPlan.secondary_components sentinel: only text encoders move; the VAE decodes beside the denoiser.
TEXT_ENCODERS_ONLY: tuple[str, ...] = ("<text_encoders>",)
TEXT_ENCODER_HEADROOM_MIB = 1024
_RESIDENT_FRACTION = 0.85


def multigpu_mode() -> str:
    raw = (os.environ.get(MULTIGPU_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no", "disable", "disabled"):
        return "off"
    if raw == "force":
        return "force"
    return "auto"


MULTIGPU_ALL_ENV = "UNSLOTH_DIFFUSION_MULTIGPU_ALL"


def multigpu_all_enabled() -> bool:
    if multigpu_mode() == "off":
        return False
    return (os.environ.get(MULTIGPU_ALL_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
        "disable",
        "disabled",
    )


UNET_CFG_PARALLEL_ENV = "UNSLOTH_DIFFUSION_CFG_PARALLEL_UNET"
# Automatic (no gpu_ids) arms CFG-parallel on an idle card of the same model; 0 leaves it to explicit picks.
AUTO_CFG_PARALLEL_ENV = "UNSLOTH_DIFFUSION_CFG_PARALLEL_AUTO"
# MiB in use at or below which a card counts as idle (driver plus another process's context).
AUTO_CFG_PARALLEL_IDLE_USED_MIB = 1024
# WDDM counts a display as used memory and busy; which card drives it is unknown, so both limits allow one.
WINDOWS_DISPLAY_BASELINE_MIB = 2048
WINDOWS_IDLE_UTIL_PCT = 15.0
IDLE_USED_MIB_ENV = "UNSLOTH_DIFFUSION_CFG_PARALLEL_IDLE_USED_MIB"
IDLE_UTIL_PCT_ENV = "UNSLOTH_DIFFUSION_CFG_PARALLEL_IDLE_UTIL_PCT"


def automatic_cfg_parallel_off() -> bool:
    return (os.environ.get(AUTO_CFG_PARALLEL_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


# Idle also needs nvidia-smi utilization.gpu (percent) at or below this: a card running a job is not lent.
AUTO_CFG_PARALLEL_IDLE_UTIL_PCT = 5.0


def _env_float(name: str) -> Optional[float]:
    try:
        value = float((os.environ.get(name) or "").strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _wddm_host() -> bool:
    if sys.platform == "win32":
        return True
    try:
        from utils.paths.path_utils import _IS_WSL
    except Exception:  # noqa: BLE001
        return False
    return bool(_IS_WSL)


def idle_used_limit_mib() -> int:
    override = _env_float(IDLE_USED_MIB_ENV)
    if override is not None:
        return int(override)
    if _wddm_host():
        return AUTO_CFG_PARALLEL_IDLE_USED_MIB + WINDOWS_DISPLAY_BASELINE_MIB
    return AUTO_CFG_PARALLEL_IDLE_USED_MIB


def idle_util_limit_pct() -> float:
    override = _env_float(IDLE_UTIL_PCT_ENV)
    if override is not None:
        return override
    if _wddm_host():
        return WINDOWS_IDLE_UTIL_PCT
    return AUTO_CFG_PARALLEL_IDLE_UTIL_PCT


def _idle_card(probe: Any, own_mib: int = 0) -> bool:
    """own_mib is this load's own memory on the card; utilisation is never waived: NVML cannot say whose it is."""
    free, total = getattr(probe, "free_mib", None), getattr(probe, "total_mib", None)
    if free is None or total is None:
        return False
    own = max(0, int(own_mib or 0))
    util = getattr(probe, "util_pct", None)
    if util is not None and float(util) > idle_util_limit_pct():
        return False
    return int(total) - int(free) - own <= idle_used_limit_mib()


# nvidia-smi's utilization.gpu covers the last sample period (up to 1 s): wait past it before a re-read.
_UTIL_SETTLE_S = 1.2


def _settled_util_pct(ordinal: int, util: Optional[float], own_mib: int) -> Optional[float]:
    """This load's encoder may just have run on the card, so a busy reading is re-read once it has finished."""
    if not own_mib or util is None or float(util) <= idle_util_limit_pct():
        return util
    time.sleep(_UTIL_SETTLE_S)
    again = _smi_util_pct(int(ordinal))
    return util if again is None else again


def automatic_partner(
    primary: Any,
    cards: Sequence[Any],
    need_mib: int,
    *,
    p2p: Optional[dict[int, bool]] = None,
    own_mib: Optional[Mapping[int, int]] = None,
    pending_mib: Optional[Mapping[int, int]] = None,
) -> tuple[Optional[int], str]:
    """own_mib: this load's memory already on a card; pending_mib: what it will place there (ordinal -> MiB)."""
    p2p = p2p or {}
    own_mib = own_mib or {}
    pending_mib = pending_mib or {}
    pidx = getattr(primary, "ordinal", None)
    pname = getattr(primary, "name", None)
    rejected: dict[str, list[int]] = {}
    fits: list[tuple[int, int, int]] = []
    for card in cards:
        o = int(card.ordinal)
        if o == pidx:
            continue
        if not pname or card.name != pname:
            rejected.setdefault("a different card model", []).append(o)
            continue
        if not _idle_card(card, int(own_mib.get(o, 0))):
            rejected.setdefault("busy", []).append(o)
            continue
        free = int(card.free_mib)
        pending = max(0, int(pending_mib.get(o, 0)))
        usable = free - _replica_reserve_mib(free, card.total_mib) - pending
        if usable < int(need_mib):
            beside = f" beside this load's {pending} MiB" if pending else ""
            rejected.setdefault(f"short of the {int(need_mib)} MiB replica{beside}", []).append(o)
            continue
        # a card holding nothing of this load first: one beside its encoders is the fallback
        clean = 0 if o in own_mib or pending else 1
        fits.append((clean, usable, 1 if p2p.get(o) else 0, -o))
    if fits:
        best = max(fits)
        return -best[3], (
            "idle card of the same model"
            if best[0]
            else "same-model card beside this load's text encoders"
        )
    if not rejected:
        return None, "no other card"
    return None, "; ".join(f"cuda:{','.join(map(str, v))} {k}" for k, v in rejected.items())


def cfg_parallel_mode() -> str:
    if multigpu_mode() == "off":
        return "off"
    raw = (os.environ.get(CFG_PARALLEL_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no", "disable", "disabled"):
        return "off"
    if raw == "force":
        return "force"
    return "auto"


@dataclasses.dataclass(frozen = True)
class MultiGpuSelection:
    primary: int
    secondaries: tuple[int, ...]
    # No gpu_ids were picked (the UI's Automatic).
    automatic: bool = False
    # (ordinal, why) of every picked card the selection left out; never compared.
    excluded: tuple[tuple[int, str], ...] = dataclasses.field(default = (), compare = False)


_SELECTION: contextvars.ContextVar[Optional[MultiGpuSelection]] = contextvars.ContextVar(
    "unsloth_diffusion_multigpu_selection", default = None
)


AUTOMATIC_ORDINALS = "automatic"

# bf16 compute needs sm_80 on the card that runs it.
BF16_MIN_CAPABILITY = (8, 0)


def _sm(cap: Optional[tuple[int, int]]) -> str:
    return "sm unknown" if cap is None else f"sm {int(cap[0])}.{int(cap[1])}"


def _card_label(ordinal: int) -> str:
    try:
        import torch
        name = str(torch.cuda.get_device_name(int(ordinal)))
    except Exception:  # noqa: BLE001
        name = ""
    return (
        f"cuda:{int(ordinal)} ({name}, {_sm(_capability(int(ordinal)))})"
        if name
        else (f"cuda:{int(ordinal)} ({_sm(_capability(int(ordinal)))})")
    )


def _torch_arch_floor() -> Optional[tuple[int, int]]:
    try:
        import torch

        caps = []
        for arch in torch.cuda.get_arch_list():
            digits = str(arch).partition("_")[2]
            if str(arch).startswith("sm_") and digits.isdigit() and len(digits) >= 2:
                caps.append((int(digits[:-1]), int(digits[-1])))
        return min(caps) if caps else None
    except Exception:  # noqa: BLE001
        return None


def _capability_exclusion(primary: int, ordinal: int) -> Optional[str]:
    """Excludes only cards below the primary that torch has no kernels for; placement_refusal gates the rest."""
    need = _capability(int(primary))
    have = _capability(int(ordinal))
    if need is None or have is None or have >= need:
        return None
    floor = _torch_arch_floor()
    if floor is not None and have < floor:
        return (
            f"{_card_label(ordinal)} left out: this torch build has no kernels below {_sm(floor)}"
        )
    return None


def selection_and_reason(
    primary: Optional[int],
    ordinals: Optional[Sequence[int]],
    *,
    automatic: bool = False,
) -> tuple[Optional[MultiGpuSelection], Optional[str]]:
    """The reason is set only when other cards were picked but none is left."""
    if primary is None or multigpu_mode() == "off":
        return None, None
    picked = tuple(dict.fromkeys(int(o) for o in (ordinals or ()) if int(o) != int(primary)))
    others = picked
    excluded: list[tuple[int, str]] = []
    masked: list[str] = []
    try:
        import torch

        # nvidia-smi can list a card this process's torch cannot address (a mask applied after the listing).
        if torch.cuda.is_available():
            visible = int(torch.cuda.device_count())
            masked = [
                f"cuda:{o} left out: this process sees {visible} CUDA card(s) (CUDA_VISIBLE_DEVICES)"
                for o in others
                if not 0 <= o < visible
            ]
            others = tuple(o for o in others if 0 <= o < visible)
    except Exception:  # noqa: BLE001 - unknown count: the capability filter below still applies
        pass
    if not others:
        return None, ("; ".join(masked) or None) if picked else None
    if _rocm_torch():
        from .diffusion_device import _ordinals_without_torch_kernels
        missing = _ordinals_without_torch_kernels()
        # ROCm's capability is the gfx target, which does not order; match the primary's load dtype.
        for o in others:
            if o in missing:
                excluded.append(
                    (o, f"cuda:{o} left out: the installed PyTorch has no kernels for it")
                )
            elif not _rocm_dtype_parity(int(primary), o):
                excluded.append(
                    (
                        o,
                        f"cuda:{o} left out: no native bf16 (this load runs bf16 on cuda:{int(primary)})",
                    )
                )
    else:
        for o in others:
            why = _capability_exclusion(int(primary), o)
            if why is not None:
                excluded.append((o, why))
    dropped = {o for o, _why in excluded}
    others = tuple(o for o in others if o not in dropped)
    if not others:
        return None, "; ".join(why for _o, why in excluded)
    return (
        MultiGpuSelection(
            primary = int(primary),
            secondaries = others,
            automatic = automatic,
            excluded = tuple(excluded),
        ),
        None,
    )


def make_selection(
    primary: Optional[int],
    ordinals: Optional[Sequence[int]],
    *,
    automatic: bool = False,
) -> Optional[MultiGpuSelection]:
    return selection_and_reason(primary, ordinals, automatic = automatic)[0]


def models_kept_loaded() -> bool:
    try:
        from .gpu_residency import current_policy
        return current_policy() != "off"
    except Exception:  # noqa: BLE001
        return False


def _rocm_mask_var() -> Optional[str]:
    """HIP's precedence order, as in hardware._get_parent_visible_gpu_spec; ROCR_VISIBLE_DEVICES is Linux only."""
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if name == "ROCR_VISIBLE_DEVICES" and sys.platform == "win32":
            continue
        if os.environ.get(name) is not None:
            return name
    return None


def _masked_host_reason() -> Optional[str]:
    try:
        from utils.hardware import hardware as hw

        if hw.IS_ROCM:
            name, kind = _rocm_mask_var(), "ROCm"
        else:
            name, kind = "CUDA_VISIBLE_DEVICES", "CUDA"
        mask = os.environ.get(name) if name is not None else None
        if mask is None or hw.get_device() != hw.DeviceType.CUDA:
            return None
        visible = hw.get_parent_visible_gpu_ids()
        if len(visible) != 1:
            return None
        physical = int(hw.get_physical_gpu_count())
        if not hw._physical_gpu_count_from_smi or physical < 2:
            return None
        return (
            f"only 1 of the {physical} {kind} cards on this host is visible to Studio "
            f"({name}={mask.strip()}); Automatic placement can use another card only when it is visible"
        )
    except Exception:  # noqa: BLE001 -- informational only
        return None


def automatic_selection(primary: Optional[int]) -> Optional[MultiGpuSelection]:
    return automatic_selection_and_reason(primary)[0]


def automatic_selection_and_reason(
    primary: Optional[int],
) -> tuple[Optional[MultiGpuSelection], Optional[str]]:
    if multigpu_mode() == "off":
        return None, None
    rocm = False
    try:
        from .diffusion_device import auto_cuda_ranking_possible, resolve_diffusion_device_target
        if not auto_cuda_ranking_possible():
            rocm = _rocm_automatic_host()
            if not rocm:
                masked = _masked_host_reason()
                if masked is None or resolve_diffusion_device_target().device != "cuda":
                    return None, None
                return None, masked
        if resolve_diffusion_device_target().device != "cuda":
            return None, None
    except Exception:  # noqa: BLE001 -- an unreadable host keeps one card
        return None, None
    try:
        import torch
        if primary is None:
            primary = int(torch.cuda.current_device())
        count = int(torch.cuda.device_count())
    except Exception as exc:  # noqa: BLE001 -- an unreadable host keeps one card
        return None, f"the CUDA card count could not be read ({type(exc).__name__})"
    ordinals: Sequence[int] = range(count)
    if rocm:
        ordinals, why = _rocm_discrete_ordinals(int(primary), count)
        if why is not None:
            return None, why
    return selection_and_reason(primary, ordinals, automatic = True)


def _rocm_automatic_host() -> bool:
    try:
        from utils.hardware import hardware as hw

        device = hw.get_device()
        if not hw.IS_ROCM or device != hw.DeviceType.CUDA:
            return False
        return len(hw.get_parent_visible_gpu_ids()) >= 2
    except Exception:  # noqa: BLE001 -- unknown host keeps one card
        return False


def _rocm_discrete_ordinals(primary: int, count: int) -> tuple[tuple[int, ...], Optional[str]]:
    """An APU's memory is the host pool, so its free reading would outbid a discrete card."""
    from .host_pinning import device_integrated_status

    status = {o: device_integrated_status(o) for o in range(int(count))}
    if status.get(int(primary)) is not False:
        kind = (
            "an integrated GPU" if status.get(int(primary)) else "not classified as a discrete card"
        )
        return (), (
            f"cuda:{int(primary)} is {kind}; Automatic placement spreads only over discrete AMD cards "
            f"(pick the cards with gpu_ids to use them)"
        )
    kept = tuple(o for o, integrated in status.items() if integrated is False)
    left = [
        f"cuda:{o} left out: {'integrated GPU (its memory is the host pool)' if integrated else 'not classified as a discrete card'}"
        for o, integrated in status.items()
        if integrated is not False
    ]
    if len(kept) < 2 and left:
        return (), "; ".join(left)
    return kept, None


def _capability(ordinal: int) -> Optional[tuple[int, int]]:
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(int(ordinal))
        return int(major), int(minor)
    except Exception:  # noqa: BLE001
        return None


def _rocm_torch() -> bool:
    """AMD SDK / Radeon wheels leave torch.version.hip unset."""
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch
        return is_rocm_torch(torch)
    except Exception:  # noqa: BLE001
        return False


def _rocm_bf16(ordinal: int) -> Optional[bool]:
    try:
        import torch

        from .rocm_bf16 import rocm_bf16_supported
        return bool(rocm_bf16_supported(torch, int(ordinal)))
    except Exception:  # noqa: BLE001
        return None


def _rocm_dtype_parity(primary: int, ordinal: int) -> bool:
    """A ROCm secondary needs native bf16 if the primary has it (RDNA1/2, GCN, Vega lack it); unreadable is kept."""
    if _rocm_bf16(primary) is not True:
        return True
    return _rocm_bf16(ordinal) is not False


@contextlib.contextmanager
def selection_scope(
    selection: Optional[MultiGpuSelection],
) -> Iterator[Optional[MultiGpuSelection]]:
    if selection is None:
        yield None
        return
    # Only a CFG replica reads the recorded compile arguments.
    if (
        not selection.automatic
        or cfg_parallel_mode() == "force"
        or not automatic_cfg_parallel_off()
    ):
        install_compile_recorder()
    token = _SELECTION.set(selection)
    try:
        yield selection
    finally:
        _SELECTION.reset(token)


def _kept_loaded_policy() -> Optional[str]:
    try:
        from .gpu_residency import current_policy
        policy = str(current_policy())
    except Exception:  # noqa: BLE001
        return None
    return None if policy == "off" else policy


KEPT_LOADED_REASON = (
    "Keep multiple models loaded is {policy}: the residency arbiter prices and claims one card per image or video "
    "load, so a second card would hold memory it never accounted for"
)


@dataclasses.dataclass(frozen = True)
class OneCardNote:
    primary: Optional[int]
    automatic: bool
    reason: str

    def summary(self) -> str:
        card = f"cuda:{self.primary}" if self.primary is not None else "the selected card"
        return f"one card: everything on {card} ({self.reason})"


def one_card_note(
    primary: Optional[int], ordinals: Any
) -> tuple[Optional[MultiGpuSelection], Optional[OneCardNote]]:
    automatic = ordinals == AUTOMATIC_ORDINALS
    if automatic:
        selection = automatic_selection(primary)
        why = automatic_selection_and_reason(primary)[1] if selection is None else None
    else:
        selection = make_selection(primary, ordinals)
        why = selection_and_reason(primary, ordinals)[1] if selection is None and ordinals else None
    if selection is not None and models_kept_loaded():
        policy = (_kept_loaded_policy() or "on").title()
        return None, OneCardNote(
            selection.primary, automatic, KEPT_LOADED_REASON.format(policy = policy)
        )
    if selection is None and why is not None:
        if automatic and primary is None:
            with contextlib.suppress(Exception):
                import torch
                primary = int(torch.cuda.current_device())
        return None, OneCardNote(None if primary is None else int(primary), automatic, why)
    return selection, None


def _log_info(message: str, *args: Any) -> None:
    try:
        from loggers import get_logger
        get_logger(__name__).info(message, *args)
    except Exception:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).info(message, *args)


def record_one_card_note(pipe: Any, note: Optional[OneCardNote]) -> bool:
    if pipe is None or note is None or placement_decision(pipe) is not None:
        return False
    with contextlib.suppress(TypeError):
        _DECISIONS[pipe] = PlacementDecision(
            chosen = "one_card",
            summary = f"placement: {note.summary()}",
            primary = note.primary,
            automatic = bool(note.automatic),
        )
        return True
    return False


def _weak_pipe(pipe: Any) -> Callable[[], Any]:
    if pipe is None:
        return lambda: None
    try:
        return weakref.ref(pipe)
    except TypeError:
        # Not weakly referenceable: keep no reference, so an unchanged pipe reads as a new one.
        return lambda: None


def with_load_selection(run_load: Callable[..., Any]) -> Callable[..., Any]:
    """Pops _gpu_ordinals (selected cards or AUTOMATIC_ORDINALS) and runs the load inside selection_scope."""
    import functools

    @functools.wraps(run_load)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        ordinals = kwargs.pop("_gpu_ordinals", None)
        selection, note = one_card_note(kwargs.get("gpu_ordinal"), ordinals)
        if note is not None:
            _log_info("diffusion.multigpu: %s", note.summary())
        # Weakly: a strong local would keep the replaced pipeline alive through the whole replacement load.
        before = _weak_pipe(getattr(getattr(self, "_state", None), "pipe", None))
        with selection_scope(selection):
            result = run_load(self, *args, **kwargs)
        if note is not None:
            pipe = getattr(getattr(self, "_state", None), "pipe", None)
            if pipe is not None and pipe is not before():
                record_one_card_note(pipe, note)
        return result

    return wrapper


def peer_selection(selection: Optional[MultiGpuSelection]) -> Optional[MultiGpuSelection]:
    """For sd.cpp (kernels not gated per card): drops secondaries below the primary's capability."""
    if selection is None or _rocm_torch():
        return selection
    need = _capability(int(selection.primary))
    if need is None:
        return selection
    kept = tuple(o for o in selection.secondaries if (_capability(o) or need) >= need)
    if kept == tuple(selection.secondaries):
        return selection
    dropped = [o for o in selection.secondaries if o not in kept]
    _log_info(
        "diffusion.multigpu: sd.cpp keeps %s off this load (below cuda:%s's %s)",
        ", ".join(_card_label(o) for o in dropped),
        selection.primary,
        _sm(need),
    )
    if not kept:
        return None
    return dataclasses.replace(selection, secondaries = kept)


def current_selection() -> Optional[MultiGpuSelection]:
    if multigpu_mode() == "off":
        return None
    return _SELECTION.get()


@dataclasses.dataclass(frozen = True)
class DeviceProbe:
    ordinal: int
    name: str
    total_mib: Optional[int]
    free_mib: Optional[int]
    util_pct: Optional[float] = None


_PROBE_LOCK = threading.Lock()
_NAMES: dict[int, str] = {}


def _free_total_mib(ordinal: int) -> tuple[Optional[int], Optional[int]]:
    selection = _SELECTION.get()
    if selection is not None and selection.automatic and int(ordinal) != selection.primary:
        # An automatic load must not open a CUDA context on a card it may never use.
        from .diffusion_device import smi_free_total_mib
        return smi_free_total_mib(int(ordinal))
    try:
        import torch

        from utils.hardware import trusted_mem_get_info

        free, total = trusted_mem_get_info(int(ordinal), module = torch.cuda)
        return int(free) // (1 << 20), int(total) // (1 << 20)
    except Exception:  # noqa: BLE001
        return None, None


def probe_devices(ordinals: Sequence[int]) -> dict[int, DeviceProbe]:
    import torch

    ords = [int(o) for o in ordinals]
    with _PROBE_LOCK:
        for o in ords:
            if o not in _NAMES:
                try:
                    _NAMES[o] = str(torch.cuda.get_device_name(o))
                except Exception:  # noqa: BLE001
                    _NAMES[o] = ""
    from .diffusion_device import smi_rows_snapshot

    out: dict[int, DeviceProbe] = {}
    with smi_rows_snapshot():
        for o in ords:
            free, total = _free_total_mib(o)
            out[o] = DeviceProbe(
                ordinal = o,
                name = _NAMES.get(o, ""),
                total_mib = total,
                free_mib = free,
                util_pct = _util_pct(o),
            )
    return out


def _util_pct(ordinal: int) -> Optional[float]:
    """nvidia-smi utilisation of a secondary under automatic selection, else None; unknown counts as idle."""
    selection = _SELECTION.get()
    if selection is None or not selection.automatic or int(ordinal) == selection.primary:
        return None
    return _smi_util_pct(ordinal)


def _smi_util_pct(ordinal: int) -> Optional[float]:
    try:
        from .diffusion_device import smi_util_pct
        return smi_util_pct(int(ordinal))
    except Exception:  # noqa: BLE001
        return None


def working_for_others(ordinals: Sequence[int]) -> tuple[int, ...]:
    """The cards that compute, read twice: a reading covers up to the last second. Unknown counts as idle."""
    from .diffusion_device import smi_rows_snapshot

    busy = tuple(ordinals)
    for wait_s in (0.0, _UTIL_SETTLE_S):
        if not busy:
            break
        time.sleep(wait_s)
        with smi_rows_snapshot():
            busy = tuple(o for o in busy if (_smi_util_pct(o) or 0.0) > idle_util_limit_pct())
    return busy


def best_secondary(
    selection: MultiGpuSelection,
    probes: Optional[dict[int, DeviceProbe]] = None,
    *,
    mode: Optional[str] = None,
) -> Optional[int]:
    if not selection.secondaries:
        return None
    from .diffusion_memory import (
        DeviceMemory,
        _fast_device_budget_mib,
        _safe_device_budget_mib,
        _user_budget_reserve_mib,
    )

    budgeted = _user_budget_reserve_mib(1 << 20) > 0
    limit_of = _fast_device_budget_mib if mode == "fast" else _safe_device_budget_mib

    def usable(free: Optional[int], total: Optional[int]) -> int:
        if free is None:
            return -1
        if not budgeted:
            return int(free)
        memory = DeviceMemory("cuda", "cuda", "discrete_vram", int(free), total)
        return int(limit_of(memory) or 0)

    peer = _peer_rank(selection)
    if probes is None and selection.automatic:
        free = {o: _free_total_mib(o) for o in selection.secondaries}
        return max(selection.secondaries, key = lambda o: (peer(o), usable(*free[o]), -o))
    if probes is None:
        probes = probe_devices((selection.primary, *selection.secondaries))

    def key(o: int) -> tuple[int, int, int]:
        p = probes.get(o)
        return (peer(o), usable(p.free_mib, p.total_mib) if p is not None else -1, -o)

    return max(selection.secondaries, key = key)


def _peer_rank(selection: MultiGpuSelection) -> Callable[[int], int]:
    if _rocm_torch():
        return lambda o: 1
    need = _capability(int(selection.primary))
    if need is None:
        return lambda o: 1
    return lambda o: 1 if (_capability(int(o)) or need) >= need else 0


def same_model_secondaries(
    selection: Optional[MultiGpuSelection], logger: Any = None
) -> tuple[int, ...]:
    """Secondaries of the primary's card model; unreadable names keep every card."""
    if selection is None or not selection.secondaries:
        return ()
    try:
        import torch
        name = str(torch.cuda.get_device_name(int(selection.primary)))
        names = {o: str(torch.cuda.get_device_name(int(o))) for o in selection.secondaries}
    except Exception:  # noqa: BLE001
        return tuple(selection.secondaries)
    kept = tuple(o for o in selection.secondaries if names[o] == name)
    if logger is not None and len(kept) < len(selection.secondaries):
        logger.info(
            "diffusion.multigpu: %s not used for a split of the same work (a different card model than cuda:%s)",
            ", ".join(f"cuda:{o}" for o in selection.secondaries if o not in kept),
            selection.primary,
        )
    return kept


def secondary_below_primary(ordinal: int) -> bool:
    selection = current_selection()
    if selection is None or _rocm_torch():
        return False
    need, have = _capability(int(selection.primary)), _capability(int(ordinal))
    return need is not None and have is not None and have < need


@dataclasses.dataclass(frozen = True)
class CompanionSplit:
    secondary_ordinal: int
    primary_required_mib: int
    primary_limit_mib: int
    secondary_required_mib: int
    secondary_limit_mib: int
    reason: str
    # None = every companion moves; TEXT_ENCODERS_ONLY = the VAE stays with the denoiser.
    components: Optional[tuple[str, ...]] = None
    # Working memory the secondary is priced with above its weights.
    secondary_headroom_mib: int = 0


def plan_companion_split(
    *,
    single_card_policy: str,
    model_dense_mib: Optional[int],
    companion_dense_mib: Optional[int],
    runtime_headroom_mib: int,
    base_overhead_mib: int,
    primary_limit_mib: Optional[int],
    secondary_limit_mib: Callable[[int], Optional[int]],
    selection: Optional[MultiGpuSelection],
    text_encoder_dense_mib: Optional[int] = None,
    phase_headroom_mib: Optional[tuple[int, int, int]] = None,
) -> Optional[CompanionSplit]:
    """phase_headroom_mib is MiB above the weights; in an encoders-only split the VAE decodes on the primary."""
    mode = multigpu_mode()
    if selection is None or mode == "off":
        return None
    if single_card_policy == "none" and mode != "force":
        return None
    if model_dense_mib is None or not companion_dense_mib or primary_limit_mib is None:
        return None
    limits: dict[int, int] = {}
    for ordinal in selection.secondaries:
        limit = secondary_limit_mib(ordinal)
        if limit is not None:
            limits[ordinal] = int(limit)
    if not limits:
        return None
    runtime = int(runtime_headroom_mib)
    if phase_headroom_mib is not None:
        encode, denoise, decode = (int(v) for v in phase_headroom_mib)
        # (primary headroom, secondary headroom) in MiB
        companions_split = (denoise, max(encode, decode))
        encoders_split = (max(denoise, decode), encode)
    else:
        companions_split = (runtime, runtime)
        encoders_split = (runtime, TEXT_ENCODER_HEADROOM_MIB)
    candidates: list[tuple[int, int, int, Optional[tuple[str, ...]], str]] = [
        (int(companion_dense_mib), *companions_split, None, "text encoders + VAE"),
    ]
    if text_encoder_dense_mib and 0 < int(text_encoder_dense_mib) <= int(companion_dense_mib):
        candidates.append(
            (int(text_encoder_dense_mib), *encoders_split, TEXT_ENCODERS_ONLY, "text encoders")
        )
    for moved_mib, pri_headroom, sec_headroom, components, label in candidates:
        primary_required = (
            max(0, int(model_dense_mib) - moved_mib) + int(pri_headroom) + int(base_overhead_mib)
        )
        if primary_required > int(primary_limit_mib):
            continue
        secondary_required = moved_mib + sec_headroom + int(base_overhead_mib)
        fits = [o for o, limit in limits.items() if secondary_required <= limit]
        if not fits:
            continue
        peer = _peer_rank(selection)
        best = max(fits, key = lambda o: (peer(o), limits[o], -o))
        return CompanionSplit(
            secondary_ordinal = best,
            primary_required_mib = primary_required,
            primary_limit_mib = int(primary_limit_mib),
            secondary_required_mib = secondary_required,
            secondary_headroom_mib = int(sec_headroom),
            secondary_limit_mib = limits[best],
            components = components,
            reason = (
                f"multi-GPU: denoiser resident on cuda:{selection.primary} ({primary_required} of "
                f"{int(primary_limit_mib)} MiB), {label} on cuda:{best} ({secondary_required} of {limits[best]} MiB); "
                f"single card would use '{single_card_policy}'"
            ),
        )
    return None


@dataclasses.dataclass(frozen = True)
class AssignmentTrial:
    moved: tuple[str, ...]
    moved_mib: int
    primary_need_mib: int
    primary_limit_mib: int
    secondary_need_mib: int
    secondary_limit_mib: int

    @property
    def fits(self) -> bool:
        return (
            self.primary_need_mib <= self.primary_limit_mib
            and self.secondary_need_mib <= self.secondary_limit_mib
        )

    def why_not(self, primary: int, secondary: int) -> str:
        moved = "+".join(self.moved)
        if self.primary_need_mib > self.primary_limit_mib:
            return (
                f"{moved} on cuda:{secondary}: cuda:{primary} still needs {_gib(self.primary_need_mib)} of "
                f"{_gib(self.primary_limit_mib)}"
            )
        return (
            f"{moved} on cuda:{secondary}: needs {_gib(self.secondary_need_mib)} there, "
            f"{_gib(self.secondary_limit_mib)} allowed"
        )


def _gib(mib: Optional[int]) -> str:
    return "unknown" if mib is None else f"{int(mib) / 1024:.1f} GiB"


def component_assignment_trials(
    sizes: dict[str, tuple[int, str]],
    *,
    headroom_mib: int,
    overhead_mib: int,
    primary_limit_mib: int,
    secondary_limit_mib: int,
    move_denoisers: bool = True,
    encoders_only_limit_mib: Optional[int] = None,
) -> list[AssignmentTrial]:
    """encoders_only_limit_mib: what a secondary holding only text encoders may take, without the resident margin."""
    dits = [n for n, (_m, r) in sizes.items() if r == "dit"]
    if not dits:
        return []
    first = "transformer" if "transformer" in dits else dits[0]
    seconds = [n for n in dits if n != first]
    companions = [
        n
        for n, (_m, r) in sizes.items()
        if r != "dit" and not n.startswith(_KEEP_WITH_DENOISER_PREFIXES)
    ]
    encoders = [n for n in companions if sizes[n][1] == "text_encoder"]
    candidates: list[tuple[str, ...]] = []
    if companions:
        candidates.append(tuple(companions))
    if encoders and len(encoders) < len(companions):
        candidates.append(tuple(encoders))
    if seconds and move_denoisers:
        candidates.append(tuple(seconds))
        if companions:
            candidates.append(tuple(seconds + companions))

    def need(names: list) -> int:
        weights = sum(sizes[n][0] for n in names)
        busy = any(sizes[n][1] != "text_encoder" for n in names)
        return weights + (headroom_mib if busy else TEXT_ENCODER_HEADROOM_MIB) + overhead_mib

    def secondary(moved: tuple[str, ...]) -> tuple[int, int]:
        standard = (need(list(moved)), int(secondary_limit_mib))
        if encoders_only_limit_mib is None or any(sizes[n][1] != "text_encoder" for n in moved):
            return standard
        encoders = (
            sum(sizes[n][0] for n in moved) + TEXT_ENCODER_HEADROOM_MIB,
            int(encoders_only_limit_mib),
        )
        return encoders if encoders[1] - encoders[0] > standard[1] - standard[0] else standard

    trials = []
    for moved in candidates:
        sec_need, sec_limit = secondary(moved)
        trials.append(
            AssignmentTrial(
                moved = moved,
                moved_mib = sum(sizes[n][0] for n in moved),
                primary_need_mib = need([n for n in sizes if n not in moved]),
                primary_limit_mib = int(primary_limit_mib),
                secondary_need_mib = sec_need,
                secondary_limit_mib = sec_limit,
            )
        )
    return trials


def choose_component_assignment(
    sizes: dict[str, tuple[int, str]],
    *,
    headroom_mib: int,
    overhead_mib: int,
    primary_limit_mib: int,
    secondary_limit_mib: int,
    move_denoisers: bool = True,
    encoders_only_limit_mib: Optional[int] = None,
) -> Optional[tuple[str, ...]]:
    """sizes: name -> (MiB, role 'dit' / 'text_encoder' / 'other'); the first denoiser stays on the primary."""
    for trial in component_assignment_trials(
        sizes,
        headroom_mib = headroom_mib,
        overhead_mib = overhead_mib,
        primary_limit_mib = primary_limit_mib,
        secondary_limit_mib = secondary_limit_mib,
        move_denoisers = move_denoisers,
        encoders_only_limit_mib = encoders_only_limit_mib,
    ):
        if trial.fits:
            return trial.moved
    return None


_FP8_DTYPE_NAMES = (
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
)
_PLAIN_TENSOR_TYPES: tuple[str, ...] = ("Tensor", "Parameter", "Buffer")


def _weight_kernels(module: Any) -> set[str]:
    """packed: GGUF, NVFP4, bitsandbytes, torchao and other subclasses, with kernels chosen for the primary's card."""
    kinds: set[str] = set()
    if module is None:
        return {"unknown"}
    with contextlib.suppress(Exception):
        from .diffusion_comfy_quant import fp8_stored_layers
        if fp8_stored_layers(module) > 0:
            kinds.add("fp8")
    with contextlib.suppress(Exception):
        from .diffusion_grouped_int8 import grouped_packed_layers
        from .diffusion_packed_block import packed_block_layers
        if packed_block_layers(module) > 0 or grouped_packed_layers(module) > 0:
            kinds.add("packed")
    try:
        tensors = [*module.parameters(), *module.buffers()]
    except Exception:  # noqa: BLE001 - unreadable: only the layer counters above
        tensors = []
    if not tensors and not kinds:
        # Nothing to read (a stub or an unbuilt module): the caller assumes the load's dtype.
        return {"unknown"}
    for t in tensors:
        dtype = str(getattr(t, "dtype", "")).rpartition(".")[2]
        cls = type(t).__name__
        low = cls.lower()
        if dtype in _FP8_DTYPE_NAMES or "float8" in low or "fp8" in low:
            kinds.add("fp8")
        elif dtype == "int8" and cls in _PLAIN_TENSOR_TYPES:
            kinds.add("int8")
        elif dtype in ("uint8", "int4", "uint4") or cls not in _PLAIN_TENSOR_TYPES:
            kinds.add("packed")
        elif dtype == "bfloat16":
            kinds.add("bf16")
    return kinds


def _kernel_floors() -> dict[str, tuple[int, int]]:
    """int8 (torch._int_mm) and fp8 (scaled_mm) floors follow diffusion_transformer_quant._HOSTED_AUTO_FLOORS."""
    floors = {"bf16": BF16_MIN_CAPABILITY, "int8": (7, 5), "fp8": (8, 9)}
    with contextlib.suppress(Exception):
        from .diffusion_transformer_quant import _HOSTED_AUTO_FLOORS, TQ_FP8, TQ_INT8

        table = dict(_HOSTED_AUTO_FLOORS)
        floors["int8"] = tuple(table.get(TQ_INT8, floors["int8"]))
        floors["fp8"] = tuple(table.get(TQ_FP8, floors["fp8"]))
    return floors


_KIND_LABELS = {
    "bf16": "bf16 compute needs",
    "fp8": "FP8 weights (scaled_mm) need",
    "int8": "INT8 GEMMs need",
}


def _too_old_for_the_vae(ordinal: int) -> bool:
    """The fused VAE kernels follow the primary and never ask which card holds the VAE."""
    if _rocm_torch():
        return False
    from .._triton_guard import TRITON_MIN_CAPABILITY, triton_off_reason

    have = _capability(int(ordinal))
    return have is not None and have < TRITON_MIN_CAPABILITY and triton_off_reason() is None


def placement_refusal(pipe: Any, names: Sequence[str], primary: int, ordinal: int) -> Optional[str]:
    """Only a CUDA card of lower capability than the primary is checked; unknown capabilities and ROCm pass."""
    if _rocm_torch():
        return None
    need = _capability(int(primary))
    have = _capability(int(ordinal))
    if need is None or have is None or have >= need:
        return None
    if any(str(n) in DENOISER_ATTRS for n in names):
        with contextlib.suppress(Exception):
            from .diffusion_layer_split_plan import _backend_cards
            kept, backend = _backend_cards(pipe, int(primary), (int(ordinal),), None, guard = False)
            if int(ordinal) not in kept:
                return (
                    f"denoiser cannot run on cuda:{int(ordinal)} ({_sm(have)}): attention backend {backend} was "
                    f"verified for cuda:{int(primary)}'s architecture only"
                )
    floors = _kernel_floors()
    no_vae = _too_old_for_the_vae(ordinal)
    for name in names:
        if no_vae and str(name).startswith("vae"):
            return f"{name} cannot run on cuda:{int(ordinal)} ({_sm(have)}): its Triton kernels need sm 7.0"
        kinds = _weight_kernels(getattr(pipe, str(name), None))
        if "unknown" in kinds:
            # unreadable weights run the load's dtype: bf16 on an Ampere or newer primary
            kinds = {"bf16"} if need >= BF16_MIN_CAPABILITY else set()
        for kind in ("packed", "fp8", "int8", "bf16"):
            if kind not in kinds:
                continue
            floor = need if kind == "packed" else floors[kind]
            if have >= floor:
                continue
            what = (
                f"packed / quantized weights whose kernels were chosen for cuda:{int(primary)} ({_sm(need)})"
                if kind == "packed"
                else f"{_KIND_LABELS[kind]} {_sm(floor)}"
            )
            return f"{name} cannot run on cuda:{int(ordinal)} ({_sm(have)}): {what}"
    return None


def _secondary_runs_denoiser(
    pipe: Any, selection: MultiGpuSelection, secondary: int, sizes: dict, logger: Any
) -> bool:
    """On ROCm (mixed gfx targets), or a CUDA card below the primary, apply the layer split's attention gate."""
    if sum(1 for _m, role in sizes.values() if role == "dit") < 2:
        return True
    if not _rocm_torch():
        # Arch-pinned attention backends (flash3 / Sage / FA2) run only on the primary's capability.
        need, have = _capability(int(selection.primary)), _capability(int(secondary))
        if need is None or have is None or have >= need:
            return True
        try:
            from .diffusion_layer_split_plan import _backend_cards
            kept, backend = _backend_cards(pipe, int(selection.primary), (int(secondary),), None)
        except Exception:  # noqa: BLE001 - unverifiable: keep the denoisers on the primary
            return False
        if int(secondary) in kept:
            return True
        if logger is not None:
            logger.info(
                "diffusion.multigpu: second denoiser stays on cuda:%s (attention backend %s was verified for "
                "cuda:%s's architecture only)",
                selection.primary,
                backend,
                selection.primary,
            )
        return False
    try:
        from .diffusion_layer_split_plan import _rocm_backend_cards
        kept, _backend = _rocm_backend_cards(
            pipe, int(selection.primary), (int(secondary),), logger
        )
    except Exception:  # noqa: BLE001 - unverifiable: keep the denoisers on the primary
        return False
    if int(secondary) in kept:
        return True
    if logger is not None:
        logger.info(
            "diffusion.multigpu: second denoiser stays on cuda:%s (attention backend not verified on cuda:%s)",
            selection.primary,
            secondary,
        )
    return False


@dataclasses.dataclass(frozen = True)
class PlacementCandidate:
    kind: str
    reason: str


@dataclasses.dataclass(frozen = True)
class PlacementDecision:
    """fallback_resident: the one-card plan a split would fall back to keeps everything resident."""

    chosen: str
    summary: str
    primary: Optional[int]
    automatic: bool
    rejected: tuple[PlacementCandidate, ...] = ()
    fallback_resident: bool = False
    # For a cfg_replica beside a companion split: what runs when the replica declines.
    fallback_kind: Optional[str] = None
    fallback_summary: Optional[str] = None

    def describe(self) -> dict[str, Any]:
        return {
            "chosen": self.chosen,
            "summary": self.summary,
            "primary": None if self.primary is None else f"cuda:{self.primary}",
            "automatic": self.automatic,
            "rejected": [{"kind": c.kind, "reason": c.reason} for c in self.rejected],
        }


_DECISIONS: "weakref.WeakKeyDictionary[Any, PlacementDecision]" = weakref.WeakKeyDictionary()


def placement_decision(pipe: Any) -> Optional[PlacementDecision]:
    try:
        return _DECISIONS.get(pipe) if pipe is not None else None
    except TypeError:
        return None


def _record_decision(
    pipe: Any,
    selection: MultiGpuSelection,
    chosen: str,
    summary: str,
    rejected: Sequence[PlacementCandidate] = (),
    *,
    fallback_resident: bool = False,
    fallback_kind: Optional[str] = None,
    fallback_summary: Optional[str] = None,
) -> None:
    left_out = tuple(PlacementCandidate("card", why) for _o, why in selection.excluded)
    with contextlib.suppress(TypeError):
        _DECISIONS[pipe] = PlacementDecision(
            chosen = chosen,
            summary = f"placement: {summary}",
            primary = int(selection.primary),
            automatic = bool(selection.automatic),
            rejected = (*tuple(rejected), *left_out),
            fallback_resident = bool(fallback_resident),
            fallback_kind = fallback_kind,
            fallback_summary = fallback_summary,
        )


def note_tensor_parallel(pipe: Any, devices: Sequence[Any]) -> None:
    """TP engages after the refinement, so the refinement's choice becomes a rejected candidate."""
    selection = current_selection()
    if selection is None or pipe is None:
        return
    prior = placement_decision(pipe)
    rejected: list[PlacementCandidate] = []
    if prior is not None:
        rejected.append(
            PlacementCandidate(
                prior.chosen,
                f"{prior.summary.removeprefix('placement: ')}: replaced by tensor parallel",
            )
        )
        rejected.extend(c for c in prior.rejected if c.kind != "card")
    cards = ", ".join(str(d) for d in devices)
    _record_decision(
        pipe,
        selection,
        "tensor_parallel",
        f"tensor parallel: the denoiser's blocks sharded over {cards}, resident on both; every step runs on both "
        "cards, so results can differ slightly from one card",
        rejected,
    )


def forget_placement_decision(pipe: Any) -> None:
    with contextlib.suppress(TypeError):
        _DECISIONS.pop(pipe, None)


def _denoiser_mib(sizes: dict[str, tuple[int, str]]) -> int:
    return sum(m for m, role in sizes.values() if role == "dit")


def _one_card_rejection(plan: Any, primary: int) -> PlacementCandidate:
    required = plan.estimates.get("resident_required_mib")
    budget = plan.estimates.get("safe_device_budget_mib")
    return PlacementCandidate(
        "one_card",
        f"everything resident on cuda:{primary} needs {_gib(required)}, {_gib(budget)} free after the reserve; "
        f"one card would use '{plan.offload_policy}'",
    )


# Exposed share of a step below which streaming counts as hidden behind compute.
STREAM_HIDDEN_FRACTION = 0.05
STREAM_GATE_ENV = "UNSLOTH_DIFFUSION_SPLIT_STREAM_GATE"
_GEMM_PROBES: dict = {}


def _gemm_tflops(device_index: int, dtype: Any) -> Optional[float]:
    """dtype is the denoiser's compute dtype: fp16 on a T4, where bf16 runs emulated."""
    key = (int(device_index), str(dtype))
    if key in _GEMM_PROBES:
        return _GEMM_PROBES[key]
    result = None
    try:
        torch = _torch()
        with torch.cuda.device(int(device_index)):
            a = torch.randn(4096, 3072, dtype = dtype, device = "cuda")
            b = torch.randn(3072, 3072, dtype = dtype, device = "cuda")
            start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            torch.mm(a, b)
            torch.cuda.synchronize()
            best = float("inf")
            for _ in range(3):
                start.record()
                for _ in range(10):
                    torch.mm(a, b)
                end.record()
                end.synchronize()
                best = min(best, start.elapsed_time(end) / 10)
            del a, b
        if best > 0:
            result = 2.0 * 4096 * 3072 * 3072 / (best / 1000.0) / 1e12
    except Exception:  # noqa: BLE001 - unmeasurable: no gate
        result = None
    _GEMM_PROBES[key] = result
    return result


def stream_exposure(
    streamed_mib: int,
    dense_params: float,
    *,
    h2d_gib_s: float,
    tflops: float,
    side_px: int = 1024,
) -> tuple[float, float, float]:
    """Returns (transfer s, compute s, exposed share); exposed share = time waiting on the stream / step time."""
    from .diffusion_memory import _DIT_COMPUTE_EFFICIENCY, _DIT_PIXELS_PER_TOKEN

    transfer = max(0, int(streamed_mib)) / 1024.0 / max(float(h2d_gib_s), 1e-6)
    tokens = (int(side_px) // _DIT_PIXELS_PER_TOKEN) ** 2
    compute = (
        _DIT_COMPUTE_EFFICIENCY
        * 2.0
        * float(dense_params)
        * tokens
        / (max(float(tflops), 1e-6) * 1e12)
    )
    step = max(transfer, compute)
    exposed = max(0.0, transfer - compute) / step if step > 0 else 0.0
    return transfer, compute, exposed


# Code buffers of fused quantized modules; float buffers are scales or tables.
_QUANT_CODE_DTYPES = frozenset(
    ("int8", "uint8", "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
)


def logical_weight_elements(module: Any) -> int:
    """parameters() misses quantized / packed layouts, so leaf linears count in x out + bias."""
    seen: set[int] = set()
    total = 0
    for sub in module.modules():
        in_f, out_f = getattr(sub, "in_features", None), getattr(sub, "out_features", None)
        linear_like = (
            isinstance(in_f, int)
            and isinstance(out_f, int)
            and in_f > 0
            and out_f > 0
            and next(sub.children(), None) is None
        )
        if linear_like:
            own = [*sub.parameters(recurse = False), *sub.buffers(recurse = False)]
            if any(id(t) in seen for t in own):
                continue  # tied to a layer already counted
            seen.update(id(t) for t in own)
            total += int(in_f) * int(out_f)
            bias = getattr(sub, "bias", None)
            if bias is not None and hasattr(bias, "numel"):
                total += int(bias.numel())
            continue
        for t in sub.parameters(recurse = False):
            if id(t) not in seen:
                seen.add(id(t))
                total += int(t.numel())
        for t in sub.buffers(recurse = False):
            if id(t) not in seen and str(t.dtype).replace("torch.", "") in _QUANT_CODE_DTYPES:
                seen.add(id(t))
                total += int(t.numel())
    return total


def _priced_stream(
    pipe: Any, plan: Any, sizes: dict, selection: Any
) -> Optional[tuple[int, float, float, float]]:
    """(streamed MiB, transfer s, compute s, exposed share) of one step of the one-card group plan."""
    try:
        from .diffusion_memory import _COST_CANVAS_PX, _offload_cost_measurements

        measured = _offload_cost_measurements()
        denoiser = getattr(pipe, "transformer", None)
        if measured is None or denoiser is None:
            return None
        dtype = next((p.dtype for p in denoiser.parameters() if p.is_floating_point()), None)
        dtype = getattr(denoiser, "dtype", None) or dtype
        if dtype is None or not getattr(dtype, "is_floating_point", False) or dtype.itemsize < 2:
            dtype = _torch().float16
        if dtype == _torch().float32:
            dtype = _torch().float16
        tflops = _gemm_tflops(int(selection.primary), dtype)
        if tflops is None:
            return None
        dit = _denoiser_mib(sizes)
        resident = int(getattr(plan, "resident_transformer_mib", None) or 0)
        streamed = max(0, dit - resident)
        params = logical_weight_elements(denoiser)
        transfer, compute, exposed = stream_exposure(
            streamed, params, h2d_gib_s = measured[0], tflops = tflops, side_px = _COST_CANVAS_PX
        )
    except Exception:  # noqa: BLE001 - unpriced: the split is tried as before
        return None
    try:
        _STREAM_ESTIMATES[pipe] = {
            "streamed_mib": streamed,
            "h2d_gib_s": round(measured[0], 2),
            "tflops": round(tflops, 1),
            "transfer_s": round(transfer, 3),
            "compute_s": round(compute, 3),
            "exposed": round(exposed, 3),
        }
    except TypeError:
        pass
    return streamed, transfer, compute, exposed


# With the stream hidden, a split this lopsided only adds the hop between cards.
LOPSIDED_SPLIT_SHARE = 0.9
# Transfer / compute limit: leaves room for PCIe jitter and int8 GEMMs running faster than the 16-bit price.
STREAM_SPLIT_HIDDEN_RATIO = 0.70


def _lopsided_split_reason(
    pipe: Any, plan: Any, sizes: dict, selection: Any, split: Any
) -> Optional[str]:
    """Why Automatic keeps the one-card plan over a lopsided split (it fits, its stream is hidden), or None."""
    if not getattr(selection, "automatic", False):
        return None
    if (os.environ.get(STREAM_GATE_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    if getattr(plan, "offload_policy", None) != "group":
        return None
    if getattr(pipe, "transformer_2", None) is not None:
        return None  # two experts: the stream is priced for one denoiser only
    per_card: dict[int, int] = {}
    for r in getattr(split, "ranges", ()) or ():
        per_card[int(r.card)] = per_card.get(int(r.card), 0) + max(0, int(r.mib))
    total = sum(per_card.values())
    if len(set(getattr(split, "cards", ()) or ()) | set(per_card)) < 2 or total <= 0:
        return None
    busy, busy_mib = max(per_card.items(), key = lambda kv: kv[1])
    share = busy_mib / total
    if share < LOPSIDED_SPLIT_SHARE:
        return None
    try:
        probes = probe_devices(tuple(sorted({int(selection.primary), *per_card})))
        names = {(probes[o].name or "").strip() for o in probes}
    except Exception:  # noqa: BLE001 - unnamed cards: a faster secondary may win, keep the split
        return None
    if len(names) != 1 or not next(iter(names)):
        return None
    priced = _priced_stream(pipe, plan, sizes, selection)
    if priced is None:
        return None
    streamed, transfer, compute, exposed = priced
    if exposed >= STREAM_HIDDEN_FRACTION or transfer > STREAM_SPLIT_HIDDEN_RATIO * compute:
        return None
    return (
        f"one card streaming the denoiser: the layer split would run {share:.0%} of its blocks on cuda:{busy}, and "
        f"streaming is hidden behind compute on cuda:{int(selection.primary)} ({_gib(streamed)} per step in "
        f"{transfer:.2f} s against {compute:.2f} s, {exposed:.0%} exposed), so the split adds a hop without "
        f"capacity or speed; {STREAM_GATE_ENV}=0 tries the split"
    )


def _hidden_stream_reason(pipe: Any, plan: Any, sizes: dict, selection: Any) -> Optional[str]:
    """Why Automatic keeps the one-card plan over a layer split, or None (try the split); only group plans are priced."""
    if not getattr(selection, "automatic", False):
        return None
    if (os.environ.get(STREAM_GATE_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    if getattr(plan, "offload_policy", None) != "group":
        return None
    denoiser_cls = type(getattr(pipe, "transformer", None)).__name__
    if denoiser_cls not in _DIT_BATCH_SPLIT_KWARGS:
        # Only families where a second-card copy serves every request: even batches split, guided steps pair.
        return None
    partner = _copy_partner(pipe, selection)
    if partner is None:
        return None
    from .diffusion_memory import _COST_CANVAS_PX

    priced = _priced_stream(pipe, plan, sizes, selection)
    if priced is None:
        return None
    streamed, transfer, compute, exposed = priced
    if exposed >= STREAM_HIDDEN_FRACTION:
        return None
    if streamed > 0:
        # Split or whole depends on which card runs cooler, so a plan that streams keeps the split.
        return None
    return (
        f"one card plus a copy on cuda:{partner}: streaming is hidden behind compute ({_gib(streamed)} per step in "
        f"{transfer:.2f} s against {compute:.2f} s, {exposed:.0%} exposed at {_COST_CANVAS_PX}px), so a split would "
        f"not be faster, while the copy splits even batches and guided steps; {STREAM_GATE_ENV}=0 tries the split"
    )


def _copy_partner(pipe: Any, selection: Any) -> Optional[int]:
    """Secondaries are sized from nvidia-smi, so no CUDA context is opened on them."""
    try:
        denoiser = getattr(pipe, "transformer", None)
        need = replica_need_mib(denoiser)
        probes = probe_devices((selection.primary, *selection.secondaries))
        primary = probes.get(int(selection.primary))
        cards = [
            probes[o]
            for o in selection.secondaries
            if probes.get(o) is not None and probes[o].free_mib is not None
        ]
        if primary is None:
            return None
        pick, _why = automatic_partner(primary, cards, need)
        return pick
    except Exception:  # noqa: BLE001 - unsized: the split is tried as before
        return None


_STREAM_ESTIMATES: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()


# CFG replica placement over a split: 0 = split first, force = take the replica without pricing it.
CFG_REPLICA_PLACEMENT_ENV = "UNSLOTH_DIFFUSION_CFG_REPLICA_PLACEMENT"
# The FLOP price under-reads a real forward, so the real margin is wider.
REPLICA_MIN_GAIN = 1.05
# The 1 GiB reserve already holds a block working set up to that size.
_REPLICA_BASE_RESERVE_MIB = 1024
# Two-card token-split step as a share of the one-card step, two swaps per attention included.
SEQUENCE_SPLIT_STEP_SHARE = 0.6


def cfg_replica_placement_mode() -> str:
    raw = (os.environ.get(CFG_REPLICA_PLACEMENT_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no", "disable", "disabled"):
        return "off"
    if raw == "force":
        return "force"
    return "auto"


@dataclasses.dataclass(frozen = True)
class DefaultRequest:
    """guided None = unknown; tokens are per branch, None = the 1024px image canvas."""

    guided: Optional[bool]
    steps: Optional[int] = None
    tokens: Optional[int] = None
    why: str = ""
    # Joint-sequence denoisers (FLUX.2): the prompt's tokens beside the image tokens.
    text_tokens: Optional[int] = None


_DEFAULT_REQUESTS: "weakref.WeakKeyDictionary[Any, DefaultRequest]" = weakref.WeakKeyDictionary()


def note_default_request(
    pipe: Any,
    *,
    guided: Optional[bool],
    steps: Optional[int] = None,
    tokens: Optional[int] = None,
    why: str = "",
    text_tokens: Optional[int] = None,
) -> None:
    if pipe is None:
        return
    with contextlib.suppress(TypeError):
        _DEFAULT_REQUESTS[pipe] = DefaultRequest(
            guided = None if guided is None else bool(guided),
            steps = int(steps) if steps else None,
            tokens = int(tokens) if tokens else None,
            why = str(why or ""),
            text_tokens = int(text_tokens) if text_tokens else None,
        )


def default_request(pipe: Any) -> Optional[DefaultRequest]:
    try:
        return _DEFAULT_REQUESTS.get(pipe) if pipe is not None else None
    except TypeError:
        return None


def video_default_tokens(pipe: Any, width: int, height: int, frames: int) -> Optional[int]:
    try:
        spatial = int(getattr(pipe, "vae_scale_factor_spatial"))
        temporal = int(getattr(pipe, "vae_scale_factor_temporal"))
        config = getattr(getattr(pipe, "transformer", None), "config", None)
        patch = getattr(config, "patch_size", None)
        if isinstance(patch, (tuple, list)):
            sides = [int(p) for p in patch]
            pt, ph, pw = (1, sides[0], sides[-1]) if len(sides) < 3 else tuple(sides[-3:])
        else:
            pt, ph, pw = 1, int(patch), int(patch)
        pt = max(1, int(getattr(config, "patch_size_t", None) or pt))
        if min(spatial, temporal, ph, pw) <= 0:
            return None
        latent_frames = (max(1, int(frames)) - 1) // temporal + 1
        return (
            -(-latent_frames // pt)
            * (int(height) // (spatial * ph))
            * (int(width) // (spatial * pw))
        ) or None
    except Exception:  # noqa: BLE001 - unknown shape: the image canvas prices the step
        return None


REPLICA_LAYOUT_UNSPLITTABLE: dict[str, str] = {
    "HiDreamImageTransformer2DModel": "the pipeline batches both branches inside its llama states (dim 1), which no "
    "cut separates",
    "Ideogram4Transformer2DModel": "the negative branch runs a separate unconditional transformer",
    "Ideogram46Transformer2DModel": "one denoiser call per step at the default guidance 1; above it the negative "
    "branch packs its own sequence",
    "MiniMaxH3Transformer3DModel": "one denoiser call per step (no guidance pair)",
    "MiniMaxH3ImageTransformer2DModel": "guidance-distilled: one denoiser call per step",
    "CosmosTransformer3DModel": "Anima's modular guider prepares the models before each branch, so the branches "
    "never overlap",
}


# Guidance split only runs while no denoiser block streams.
STREAMED_REPLICA_REFUSED = {
    "ZImageTransformer2DModel": "Z-Image splits guidance only while no group-offload block streams, and this one-card "
    "plan streams the denoiser: the replica would sit idle",
}


PAGED_REPLICA_ENV = "UNSLOTH_DIFFUSION_CFG_REPLICA_PAGED"


def pages_whole_denoiser(plan: Any) -> bool:
    """Whole-module offload moves the denoiser in once per render, so a second card's copy can run the other branch."""
    if (os.environ.get(PAGED_REPLICA_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    return (
        getattr(plan, "offload_policy", None) == "model"
        and (getattr(plan, "estimates", None) or {}).get("whole_module_fits_mib") is not None
    )


def paged_replica_ram_refusal(pipe: Any, denoiser_mib: int) -> Optional[str]:
    from . import diffusion_memory as dm
    from .diffusion_small_host import (
        host_commit_mib,
        host_ram_check_disabled,
        host_ram_mib,
        host_reserve_mib,
    )
    from .video_load_host_ram import mapped_host_mib

    if host_ram_check_disabled():
        return None
    total, free = host_ram_mib()
    if free is None:
        return "free host RAM is unreadable"
    torch = _torch()
    parts = [
        m
        for m in (getattr(pipe, "components", None) or {}).values()
        if isinstance(m, torch.nn.Module)
    ]
    # still in the checkpoint's file pages, which count as free until the first render pins a copy
    mapped = mapped_host_mib(parts) or dm._mapped_commit_mib(parts)
    keep = host_reserve_mib(total)
    need = int(denoiser_mib) + mapped + keep
    if need > int(free):
        return (
            f"whole-module offload keeps the denoiser in host RAM: {need} MiB with {keep} MiB kept free, "
            f"{int(free)} MiB available"
        )
    commit = host_commit_mib()
    # Windows charges the copy on the second card to the commit limit too
    need = 2 * int(denoiser_mib) + keep
    if commit is not None and need > int(commit):
        return (
            f"whole-module offload keeps the denoiser in host RAM: {need} MiB of Windows commit with {keep} MiB kept "
            f"free, {int(commit)} MiB available"
        )
    return None


def paged_replica_planned(pipe: Any) -> bool:
    denoiser = getattr(pipe, "transformer", None)
    decision = placement_decision(pipe)
    return (
        decision is not None
        and decision.chosen == "cfg_replica"
        and _whole_module_hook(denoiser) is not None
    )


def _whole_module_hook(module: Any) -> Any:
    hook = getattr(module, "_hf_hook", None)
    if hook is None or "_old_forward" not in getattr(module, "__dict__", {}):
        return None
    try:
        from accelerate.hooks import CpuOffload
    except Exception:  # noqa: BLE001
        return None
    return hook if isinstance(hook, CpuOffload) else None


class _PagedCall:
    """In ``_old_forward``, below accelerate's hook, a router survives diffusers' re-hooking after every render.
    Slots: accelerate copies a wrapped callable's ``__dict__``, which would pin a dropped replica."""

    __slots__ = ("router", "__signature__")

    def __init__(self, router: Any):
        self.router = router
        signature = getattr(router, "__signature__", None)
        if signature is not None:
            self.__signature__ = signature

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.router(*args, **kwargs)


def _paged_call(module: Any) -> Optional[_PagedCall]:
    slots = getattr(module, "__dict__", {})
    for key in ("_old_forward", "forward"):  # ``forward`` between hook removal and the next hook
        if isinstance(slots.get(key), _PagedCall):
            return slots[key]
    return None


def _plan_streams_denoiser(plan: Any, sizes: Mapping[str, tuple[int, str]]) -> bool:
    if getattr(plan, "offload_policy", None) != "group" or not bool(
        getattr(plan, "stream_transformer", True)
    ):
        return False
    dit = int(sizes.get("transformer", (0, "dit"))[0] or _denoiser_mib(dict(sizes)))
    return dit - int(getattr(plan, "resident_transformer_mib", None) or 0) > 0


def replica_layout_refusal(denoiser: Any) -> Optional[str]:
    name = type(denoiser).__name__
    if name in REPLICA_LAYOUT_UNSPLITTABLE:
        return REPLICA_LAYOUT_UNSPLITTABLE[name]
    if name == "LTX2VideoTransformer3DModel" and not multigpu_all_enabled():
        return f"LTX-2 batches both branches in one call, and its batch split is off ({MULTIGPU_ALL_ENV}=0)"
    if name == "LTX2VideoTransformer3DModel" and _batch_split_disabled():
        # one call carries both branches: only the batch split hands half of it to the replica
        return f"LTX-2 batches both branches in one call, and its batch split is off ({BATCH_SPLIT_ENV}=0)"
    if name == "ZImageTransformer2DModel":
        from .diffusion_zimage_cfg_split import ZIMAGE_CFG_SPLIT_ENV, zimage_cfg_split_disabled
        if zimage_cfg_split_disabled():
            return f"Z-Image batches both branches in one call, and its guidance split is off ({ZIMAGE_CFG_SPLIT_ENV}=0)"
    if name == "Cosmos3OmniTransformer" and not multigpu_all_enabled():
        return f"Cosmos 3's branches pair only with {MULTIGPU_ALL_ENV} on"
    try:
        from .diffusion_cfg_batch import NOT_BATCHABLE, PIPELINE_BATCHED, STATELESS_CLASSES
    except Exception:  # noqa: BLE001
        return "the CFG policy table is unavailable"
    if name not in STATELESS_CLASSES and name not in PIPELINE_BATCHED and name not in NOT_BATCHABLE:
        return f"{name} is not a denoiser class Studio has mapped"
    return None


def _module_mib(module: Any) -> int:
    from .diffusion_memory import _storage_nbytes

    seen: set[int] = set()
    nbytes = 0
    for t in (*module.parameters(), *module.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        nbytes += sum(_storage_nbytes(t))
    return int(nbytes >> 20)


def replica_working_mib(module: Any) -> int:
    from .diffusion_layer_split_plan import _WORKING_SET_BLOCKS, _WORKING_SET_MIN_MIB
    try:
        # not the regional compile's discovery, which patches some classes
        names = set(
            getattr(module, "_repeated_blocks", None)
            or getattr(module, "_no_split_modules", None)
            or ()
        )
        largest = max(
            (_module_mib(m) for m in module.modules() if type(m).__name__ in names), default = 0
        )
    except Exception:  # noqa: BLE001 - unreadable layout: the floor
        largest = 0
    return max(int(_WORKING_SET_MIN_MIB), int(_WORKING_SET_BLOCKS) * int(largest))


def _config_int(config: Any, *names: str) -> int:
    for name in names:
        value = getattr(config, name, None)
        if value is None and isinstance(config, Mapping):
            value = config.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return int(value)
    return 0


def _replica_tokens(module: Any) -> int:
    with contextlib.suppress(Exception):
        for pipe, request in list(_DEFAULT_REQUESTS.items()):
            if request.tokens and any(
                getattr(pipe, n, None) is module for n in ("transformer", "unet")
            ):
                return int(request.tokens)
    from .diffusion_memory import _COST_CANVAS_PX, _DIT_PIXELS_PER_TOKEN
    return (_COST_CANVAS_PX // _DIT_PIXELS_PER_TOKEN) ** 2


def replica_activation_mib(module: Any, tokens: Optional[int] = None) -> int:
    """Activation MiB of one batch-1 guidance branch in the widest block; 0 without a DiT width (U-Nets)."""
    try:
        config = getattr(module, "config", None)
        heads = _config_int(config, "num_attention_heads", "num_heads")
        head_dim = _config_int(config, "attention_head_dim", "head_dim")
        inner = heads * head_dim
        hidden = _config_int(config, "hidden_size", "dim", "inner_dim") or inner
        if hidden <= 0:
            return 0
        dtype = getattr(module, "dtype", None)
        if not getattr(dtype, "is_floating_point", False):
            dtype = next((p.dtype for p in module.parameters() if p.is_floating_point()), None)
        # quantized weights still compute in >= 16-bit activations
        elem = max(2, int(getattr(dtype, "itemsize", 2) or 2))
        from .diffusion_attention import block_activation_bytes

        per_query, per_key = block_activation_bytes(hidden, inner or hidden, hidden, elem)
        n = int(tokens) if tokens else _replica_tokens(module)
        return int(-(-n * (per_query + per_key) // (1 << 20)))
    except Exception:  # noqa: BLE001 - unreadable config: the weights-only need, as before
        return 0


def latent_tokens(module: Any, latent: Any) -> Optional[int]:
    """latent: (B, C, [F,] H, W), counted after patching, or packed (B, N, C)."""
    try:
        shape = tuple(int(s) for s in latent.shape)
        if len(shape) == 3:
            return shape[1] or None
        if len(shape) not in (4, 5):
            return None
        config = getattr(module, "config", None)
        patch = getattr(config, "patch_size", None)
        if patch is None and isinstance(config, Mapping):
            patch = config.get("patch_size")
        if isinstance(patch, (tuple, list)):
            sides = [max(1, int(p)) for p in patch]
            pt, ph, pw = (1, sides[0], sides[-1]) if len(sides) < 3 else tuple(sides[-3:])
        else:
            pt = 1
            ph = pw = max(1, int(patch or 1))
        if len(shape) == 5:
            pt = max(1, int(getattr(config, "patch_size_t", None) or pt))
            return (-(-shape[2] // pt) * (shape[3] // ph) * (shape[4] // pw)) or None
        return ((shape[2] // ph) * (shape[3] // pw)) or None
    except Exception:  # noqa: BLE001 - unknown shape: the default request prices the replica
        return None


def replica_need_mib(
    module: Any,
    tokens: Optional[int] = None,
    *,
    activations: bool = True,
) -> int:
    """Excludes _replica_reserve_mib; activations=False for user selections, priced later on the real shape."""
    return (
        _module_mib(module)
        + (replica_activation_mib(module, tokens) if activations else 0)
        + max(0, replica_working_mib(module) - _REPLICA_BASE_RESERVE_MIB)
    )


def _prices_default_request(selection: Any) -> bool:
    """Explicit and forced selections are priced at replica build."""
    return bool(getattr(selection, "automatic", False)) and cfg_parallel_mode() != "force"


def replica_fits(free_mib: Optional[int], total_mib: Optional[int], need_mib: int) -> bool:
    if free_mib is None:
        return False
    return int(need_mib) + _replica_reserve_mib(free_mib, total_mib) <= int(free_mib)


def price_replica_layout(
    *,
    guided: bool,
    compute_s: float,
    primary_stream_s: float,
    steps: int,
    encoder_stream_s: float = 0.0,
    sequence_split: bool = False,
) -> tuple[float, float]:
    """(replica, alternative) seconds per render; encoder_stream_s is paid once per render by the replica layout."""
    branches = 2 if guided else 1
    # An unguided step runs half its tokens on the replica (diffusion_sequence_parallel).
    share = SEQUENCE_SPLIT_STEP_SHARE if sequence_split and not guided else 1.0
    replica = int(steps) * (share * float(compute_s) + float(primary_stream_s)) + float(
        encoder_stream_s
    )
    alternative = int(steps) * branches * float(compute_s)
    return replica, alternative


def choose_replica_layout(
    *,
    guided: bool,
    compute_s: float,
    primary_stream_s: float,
    steps: int,
    encoder_stream_s: float = 0.0,
    min_gain: float = REPLICA_MIN_GAIN,
    sequence_split: bool = False,
) -> tuple[bool, float, float]:
    replica, alternative = price_replica_layout(
        guided = guided,
        compute_s = compute_s,
        primary_stream_s = primary_stream_s,
        steps = steps,
        encoder_stream_s = encoder_stream_s,
        sequence_split = sequence_split,
    )
    return replica > 0 and alternative >= float(min_gain) * replica, replica, alternative


def denoiser_compute_s(params: float, tokens: int, tflops: float) -> float:
    """2 x params x tokens FLOPs at the card's measured GEMM rate."""
    from .diffusion_memory import _DIT_COMPUTE_EFFICIENCY
    return (
        _DIT_COMPUTE_EFFICIENCY
        * 2.0
        * float(params)
        * int(tokens)
        / (max(float(tflops), 1e-6) * 1e12)
    )


def _denoiser_compute_dtype(denoiser: Any) -> Any:
    torch = _torch()
    dtype = next((p.dtype for p in denoiser.parameters() if p.is_floating_point()), None)
    dtype = getattr(denoiser, "dtype", None) or dtype
    if dtype is None or not getattr(dtype, "is_floating_point", False) or dtype.itemsize < 2:
        dtype = torch.float16
    if dtype == torch.float32:
        dtype = torch.float16
    return dtype


def _replica_card(
    selection: Any,
    need_mib: int,
    *,
    exclude: Sequence[int] = (),
    own_mib: Optional[Mapping[int, int]] = None,
    pending_mib: Optional[Mapping[int, int]] = None,
) -> tuple[Optional[int], str]:
    """(ordinal or None, why): the secondary card install_cfg_parallel would pick, by the same rule."""
    pending_mib = pending_mib or {}
    probes = probe_devices((selection.primary, *selection.secondaries))
    primary = probes.get(int(selection.primary))
    cards = [
        probes[o]
        for o in selection.secondaries
        if probes.get(o) is not None and probes[o].free_mib is not None and o not in exclude
    ]
    if primary is None or not cards:
        return None, "no other card"
    if selection.automatic and cfg_parallel_mode() != "force":
        return automatic_partner(primary, cards, need_mib, own_mib = own_mib, pending_mib = pending_mib)
    if cfg_parallel_mode() != "force":
        same = [c for c in cards if c.name and c.name == primary.name]
        if not same:
            return None, "secondary card is a different model (bit-identity needs the same kernels)"
        cards = same

    def pending(c: Any) -> int:
        return max(0, int(pending_mib.get(int(c.ordinal), 0)))

    fits = [c for c in cards if replica_fits(c.free_mib, c.total_mib, need_mib + pending(c))]
    if not fits:
        best = max(cards, key = lambda c: int(c.free_mib) - pending(c))
        beside = f" beside this load's {pending(best)} MiB" if pending(best) else ""
        return (
            None,
            f"replica needs {need_mib} MiB{beside}, {best.free_mib} MiB free on cuda:{best.ordinal}",
        )
    own_mib = own_mib or {}
    best = max(
        fits,
        key = lambda c: (
            0 if pending(c) or int(c.ordinal) in own_mib else 1,
            int(c.free_mib) - _replica_reserve_mib(c.free_mib, c.total_mib) - pending(c),
            -c.ordinal,
        ),
    )
    return int(best.ordinal), "same-model card"


_MODE_ESTIMATES: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()

_ALTERNATIVE_LABELS = {
    "layer_split": "layer split",
    "companion_split": "companion split",
    "one_card": "one card",
}


def _sequence_split_layout_refusal(denoiser: Any, request: Any, selection: Any) -> Optional[str]:
    from . import diffusion_sequence_parallel as sp

    name = type(denoiser).__name__
    if sp.mode() == "off":
        return f"{sp.SP_ENV}=0"
    if sp.read_plan(type(denoiser)) is None:
        return f"{name} has no checked sequence-parallel plan"
    if not sp.joint_sequence(name):
        return f"{name} takes a replica for guided steps only"
    # Speed optims run before placement, so a compiled denoiser is already visible here.
    from .diffusion_cfg_batch import compiled_denoiser, per_call_scaled

    compiled = compiled_denoiser(denoiser)
    if compiled is not None:
        return f"compiled submodules ({compiled}) never split by tokens"
    # Each token half would take its own activation amax (dynamic NVFP4).
    scaled = per_call_scaled(denoiser)
    if scaled is not None:
        return f"per-call activation scaling ({scaled}) never splits by tokens"
    if not request.tokens or not request.text_tokens:
        return "the default request's token count is unknown"
    tokens = int(request.tokens) + int(request.text_tokens)
    if sp.mode() != "force" and tokens < sp.MIN_TOKENS:
        return f"the default request has {tokens} tokens, under {sp.MIN_TOKENS}"
    return None


def _note_split_floor(denoiser: Any, selection: Any, partner: Any) -> str:
    from . import diffusion_sequence_parallel as sp
    try:
        if not sp.joint_sequence(type(denoiser).__name__) or sp.mode() == "off":
            return ""
        if sp.read_plan(type(denoiser)) is None:
            return ""
        if sp.mode() == "force":
            return " (single-branch steps split by tokens: forced)"
        probes = probe_devices((int(selection.primary), int(partner)))

        def probed(device: Any) -> Optional[tuple]:
            probe = probes.get(device.index)
            return (probe.name,) if probe is not None and probe.name else None

        unpaired = sp.pair_refusal(
            f"cuda:{int(selection.primary)}",
            f"cuda:{int(partner)}",
            type(denoiser).__name__,
            identify = probed,
        )
        if unpaired is not None:
            return f" (single-branch steps run whole on cuda:{int(selection.primary)}: {unpaired})"
        floor = sequence_split_floor(denoiser, selection)
        sp.note_min_tokens(denoiser, floor)
    except Exception:  # noqa: BLE001
        return ""
    return (
        f" (single-branch steps of {floor} tokens or more split by tokens; smaller ones run whole on cuda:"
        f"{int(selection.primary)})"
    )


def sequence_split_floor(denoiser: Any, selection: Any) -> int:
    from . import diffusion_sequence_parallel as sp
    try:
        from .diffusion_memory import _DIT_COMPUTE_EFFICIENCY
        tflops = _gemm_tflops(int(selection.primary), _denoiser_compute_dtype(denoiser))
        return sp.priced_min_tokens(
            logical_weight_elements(denoiser), tflops, _DIT_COMPUTE_EFFICIENCY
        )
    except Exception:  # noqa: BLE001
        return sp.MIN_TOKENS


def replica_layout(
    pipe: Any,
    plan: Any,
    sizes: Mapping[str, tuple[int, str]],
    selection: Any,
    *,
    alternative: str,
    moved: Sequence[str] = (),
    own_mib: Optional[Mapping[int, int]] = None,
    pending_mib: Optional[Mapping[int, int]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """(why the replica wins, None), (None, why it lost), or (None, None) when it does not apply."""
    mode = cfg_replica_placement_mode()
    if mode == "off" or cfg_parallel_mode() == "off" or selection is None:
        return None, None
    if multigpu_mode() == "force" and mode != "force":
        return None, None
    if selection.automatic and cfg_parallel_mode() != "force" and automatic_cfg_parallel_off():
        return None, None
    torch = _torch()
    denoiser = getattr(pipe, "transformer", None)
    if not isinstance(denoiser, torch.nn.Module):
        return None, None
    request = default_request(pipe)
    if request is None or request.guided is None:
        return None, None
    if not request.guided and mode != "force":
        why_not = _sequence_split_layout_refusal(denoiser, request, selection)
        if why_not is not None:
            return None, (
                f"the default request runs one denoiser branch per step ({request.why or 'no CFG'}): a copy would "
                f"only split even batches ({why_not})"
            )
    if getattr(pipe, "transformer_2", None) is not None:
        return None, "two-expert denoiser"
    refusal = replica_layout_refusal(denoiser)
    if refusal is not None:
        return None, refusal
    policy = getattr(plan, "offload_policy", None)
    if policy not in ("none", "group") and not pages_whole_denoiser(plan):
        return None, f"the one-card plan pages the denoiser per call ('{policy}')"
    if type(denoiser).__name__ in STREAMED_REPLICA_REFUSED and _plan_streams_denoiser(plan, sizes):
        return None, STREAMED_REPLICA_REFUSED[type(denoiser).__name__]
    if policy == "model":
        in_ram = int(sizes.get("transformer", (0, "dit"))[0] or _module_mib(denoiser))
        refusal = paged_replica_ram_refusal(pipe, in_ram)
        if refusal is not None:
            return None, refusal
    from .diffusion_bg_compile import load_time_enabled as bg_compile_enabled

    if bg_compile_enabled():
        return (
            None,
            "background compile replays through the denoiser (UNSLOTH_DIFFUSION_BG_COMPILE)",
        )
    try:
        need = replica_need_mib(denoiser, activations = _prices_default_request(selection))
        partner, why = _replica_card(selection, need, own_mib = own_mib, pending_mib = pending_mib)
    except Exception as exc:  # noqa: BLE001 - unsized: the old order
        return None, f"replica card unknown ({type(exc).__name__})"
    if partner is None:
        return None, f"no card for a replica ({why})"
    if not request.guided:
        from . import diffusion_sequence_parallel as sp

        probes = probe_devices((int(selection.primary), int(partner)))

        def probed(device: Any) -> Optional[tuple]:
            probe = probes.get(device.index)
            return (probe.name,) if probe is not None and probe.name else None

        unpaired = sp.pair_refusal(
            f"cuda:{int(selection.primary)}",
            f"cuda:{int(partner)}",
            type(denoiser).__name__,
            identify = probed,
        )
        if unpaired is not None:
            return None, f"no token split on this pair ({unpaired})"
    label = _ALTERNATIVE_LABELS.get(alternative, alternative)
    if alternative == "one_card" or mode == "force":
        runs = (
            "the default request is guided, so each step runs its second branch on the replica at the same time"
            if request.guided
            else "the default request has one branch per step, so each step runs half its tokens on the replica"
        ) + _note_split_floor(denoiser, selection, partner)
        return (
            f"one card plus a CFG replica on cuda:{partner} ({need} MiB fits there; {runs})"
            + (
                ""
                if alternative == "one_card"
                else f"; {CFG_REPLICA_PLACEMENT_ENV}=force over the {label}"
            )
        ), None
    try:
        from .diffusion_memory import (
            _COST_CANVAS_PX,
            _DIT_PIXELS_PER_TOKEN,
            _offload_cost_measurements,
        )
        measured = _offload_cost_measurements()
        tflops = _gemm_tflops(int(selection.primary), _denoiser_compute_dtype(denoiser))
    except Exception:  # noqa: BLE001
        measured, tflops = None, None
    dit = int(sizes.get("transformer", (0, "dit"))[0] or _denoiser_mib(dict(sizes)))
    streamed = 0
    if policy == "group" and bool(getattr(plan, "stream_transformer", True)):
        streamed = max(0, dit - int(getattr(plan, "resident_transformer_mib", None) or 0))
    if measured is None or tflops is None:
        if streamed == 0 and (dit > 0 or policy == "none"):
            with contextlib.suppress(TypeError):
                _MODE_ESTIMATES[pipe] = {
                    "alternative": alternative,
                    "replica_card": f"cuda:{partner}",
                    "replica_need_mib": int(need),
                    "priced": False,
                    "chosen": "cfg_replica",
                }
            return (
                f"one card plus a CFG replica on cuda:{partner} ({need} MiB fits there): unpriced (no host-to-device "
                f"or GEMM measurement on this card yet), but the default request is guided and the denoiser stays "
                f"resident on cuda:{selection.primary}, so each step runs one forward per card instead of two on one; "
                f"{CFG_REPLICA_PLACEMENT_ENV}=0 keeps the {label}"
            ), None
        return (
            None,
            "unpriced (no host-to-device or GEMM measurement on this card) and the one-card plan streams the "
            "denoiser: the split order stays",
        )
    h2d = float(measured[0])
    tokens = int(request.tokens or (_COST_CANVAS_PX // _DIT_PIXELS_PER_TOKEN) ** 2)
    params = float(logical_weight_elements(denoiser))
    compute = denoiser_compute_s(params, tokens, tflops)
    stream_s = streamed / 1024.0 / max(h2d, 1e-6)
    encoders_s = 0.0
    if alternative == "companion_split" and bool(getattr(plan, "stream_text_encoders", False)):
        te = sum(int(sizes[n][0]) for n in moved if n in sizes and sizes[n][1] == "text_encoder")
        encoders_s = te / 1024.0 / max(h2d, 1e-6)
    steps = int(request.steps or 20)
    take, replica_s, alt_s = choose_replica_layout(
        guided = bool(request.guided),
        compute_s = compute,
        primary_stream_s = stream_s,
        steps = steps,
        encoder_stream_s = encoders_s,
        sequence_split = not request.guided,
    )
    with contextlib.suppress(TypeError):
        _MODE_ESTIMATES[pipe] = {
            "alternative": alternative,
            "replica_card": f"cuda:{partner}",
            "replica_need_mib": int(need),
            "tokens": tokens,
            "steps": steps,
            "compute_s": round(compute, 3),
            "primary_streamed_mib": int(streamed),
            "primary_stream_s": round(stream_s, 3),
            "encoder_stream_s": round(encoders_s, 3),
            "h2d_gib_s": round(h2d, 2),
            "tflops": round(float(tflops), 1),
            "replica_render_s": round(replica_s, 2),
            "alternative_render_s": round(alt_s, 2),
            "chosen": "cfg_replica" if take else alternative,
        }
    priced = (
        f"{replica_s / steps:.2f} s/step with the replica ({_gib(streamed)} streamed per step on cuda:"
        f"{selection.primary}) against {alt_s / steps:.2f} s/step for the {label} over {steps} steps at {tokens} "
        f"tokens ({h2d:.1f} GiB/s, {float(tflops):.0f} TFLOPS measured)"
    )
    if take:
        runs = (
            "the default request is guided, so the replica runs the second branch beside the first"
            if request.guided
            else "the default request has one branch per step, so the replica runs half of each step's tokens"
        ) + _note_split_floor(denoiser, selection, partner)
        return (
            f"one card plus a CFG replica on cuda:{partner}: {runs}; predicted {priced}; "
            f"{CFG_REPLICA_PLACEMENT_ENV}=0 keeps the {label}"
        ), None
    return None, f"predicted slower or within {REPLICA_MIN_GAIN:.2f}x: {priced}"


def _weakrefable(obj: Any) -> bool:
    try:
        weakref.ref(obj)
        return True
    except TypeError:
        return False


def _split_moved_names(
    pipe: Any,
    plan: Any,
    sizes: Optional[Mapping[str, tuple[int, str]]] = None,
) -> tuple[str, ...]:
    names = getattr(plan, "secondary_components", None)
    companions = companion_names(pipe) or tuple(
        n for n, (_mib, role) in (sizes or {}).items() if role != "dit" and n not in DENOISER_ATTRS
    )
    if names and tuple(names) == TEXT_ENCODERS_ONLY:
        return tuple(n for n in companions if n.startswith("text_encoder"))
    return tuple(names) if names else companions


def _replica_shares_component(name: str) -> bool:
    """A replica may sit beside a text encoder (it never runs during denoising), not a VAE (decode needs room)."""
    return str(name).startswith("text_encoder")


def _own_mib_on_cards(pipe: Any, names: Sequence[str]) -> dict[int, int]:
    """Counted per tensor: a component spread over cards is credited only where its bytes are."""
    torch = _torch()
    from .diffusion_memory import _storage_nbytes

    nbytes: dict[int, int] = {}
    seen: set[int] = set()
    components = getattr(pipe, "components", {}) or {}
    for name in names:
        module = components.get(name) if isinstance(components, Mapping) else None
        if not isinstance(module, torch.nn.Module):
            continue
        try:
            tensors = (*module.parameters(), *module.buffers())
        except Exception:  # noqa: BLE001 - unreadable: not counted
            continue
        for t in tensors:
            if id(t) in seen:
                continue
            seen.add(id(t))
            device = getattr(t, "device", None)
            if getattr(device, "type", None) != "cuda" or device.index is None:
                continue
            try:
                size = sum(_storage_nbytes(t))
            except Exception:  # noqa: BLE001
                continue
            nbytes[int(device.index)] = nbytes.get(int(device.index), 0) + int(size)
    return {o: b >> 20 for o, b in nbytes.items()}


_ENCODER_WORKING: "weakref.WeakKeyDictionary[Any, int]" = weakref.WeakKeyDictionary()


def note_encoder_working_mib(pipe: Any, mib: Optional[int]) -> None:
    if pipe is None or not mib:
        return
    with contextlib.suppress(TypeError):
        _ENCODER_WORKING[pipe] = int(mib)


def encoder_working_mib(pipe: Any) -> int:
    try:
        noted = _ENCODER_WORKING.get(pipe) if pipe is not None else None
    except TypeError:
        noted = None
    return max(TEXT_ENCODER_HEADROOM_MIB, int(noted or 0))


def beside_encoder_extra_mib(
    pipe: Any,
    denoiser: Any,
    need_mib: int,
    reserve_mib: int = _REPLICA_BASE_RESERVE_MIB,
) -> int:
    """MiB a replica must leave free, beyond its need and reserve, for the next uncached prompt's encode beside it."""
    try:
        weights = _module_mib(denoiser)
    except Exception:  # noqa: BLE001 - unsized: the whole need counts as weights
        weights = int(need_mib)
    working = max(0, int(need_mib) - int(weights))
    return max(0, encoder_working_mib(pipe) - working - int(reserve_mib))


def _replica_over_planned_split(
    pipe: Any,
    plan: Any,
    selection: Any,
    split_summary: str,
    logger: Any = None,
) -> tuple[Any, list[PlacementCandidate]]:
    """(plan to run, []) when a CFG replica replaces or joins the planned split, else (None, rejected candidates)."""
    rejected: list[PlacementCandidate] = []
    try:
        from .diffusion_memory import _loaded_component_mib
        sizes = dict(_loaded_component_mib(pipe) or {})
    except Exception:  # noqa: BLE001 - unsized: the split stays
        return None, rejected
    moved = _split_moved_names(pipe, plan, sizes)
    secondary = int(plan.secondary_ordinal)
    label = _ALTERNATIVE_LABELS["companion_split"]
    if moved and all(_replica_shares_component(n) for n in moved):
        own = _own_mib_on_cards(pipe, moved)
        moved_mib = sum(int(sizes[n][0]) for n in moved if n in sizes)
        note_encoder_working_mib(
            pipe, (getattr(plan, "estimates", None) or {}).get("multigpu_secondary_headroom_mib")
        )
        extra = 0
        with contextlib.suppress(Exception):  # unsized here: replica_layout reports it
            denoiser = getattr(pipe, "transformer", None)
            extra = beside_encoder_extra_mib(
                pipe,
                denoiser,
                replica_need_mib(denoiser, activations = _prices_default_request(selection)),
            )
        pending = {secondary: max(0, moved_mib - int(own.get(secondary, 0))) + extra}
        replica, why = replica_layout(
            pipe,
            plan,
            sizes,
            selection,
            alternative = "companion_split",
            moved = moved,
            own_mib = own,
            pending_mib = pending,
        )
        if replica is not None:
            prefix = f"one card plus a CFG replica on cuda:{secondary}"
            on_split_card = replica.startswith(prefix) and not replica[len(prefix) :][:1].isdigit()
            beside = (
                f"the replica sits beside {', '.join(moved)} on cuda:{secondary}; "
                if on_split_card
                else ""
            )
            rejected.append(
                PlacementCandidate(
                    "companion_split",
                    f"the {label} runs both guidance branches on cuda:{selection.primary}; kept for the encoders, "
                    "with a CFG replica for the second branch",
                )
            )
            _record_decision(
                pipe,
                selection,
                "cfg_replica",
                f"{replica}; {beside}{split_summary}",
                rejected,
                fallback_resident = False,
                fallback_kind = "companion_split",
                fallback_summary = split_summary,
            )
            if logger is not None:
                logger.info("diffusion.multigpu: %s; %s(the split stays placed)", replica, beside)
            return plan, []
        if why:
            rejected.append(
                PlacementCandidate("cfg_replica", f"beside the encoders on cuda:{secondary}: {why}")
            )
    fallback = getattr(plan, "fallback_plan", None)
    if (
        fallback is None
        or getattr(fallback, "secondary_ordinal", None) is not None
        or getattr(fallback, "layer_split", None) is not None
    ):
        return None, rejected
    replica, why = replica_layout(
        pipe, fallback, sizes, selection, alternative = "companion_split", moved = moved
    )
    if replica is None:
        if why:
            rejected.append(PlacementCandidate("cfg_replica", f"instead of the {label}: {why}"))
        return None, rejected
    rejected.append(
        PlacementCandidate(
            "companion_split",
            f"the {label} would fit, but the CFG replica layout is predicted faster (one forward per guided step "
            "instead of two)",
        )
    )
    _record_decision(
        pipe,
        selection,
        "cfg_replica",
        f"{replica}; cuda:{selection.primary} runs its one-card '{fallback.offload_policy}' plan",
        rejected,
        fallback_resident = getattr(fallback, "offload_policy", None) == "none",
    )
    if logger is not None:
        logger.info("diffusion.multigpu: %s (instead of the %s)", replica, label)
    return fallback, []


# True / False: the speed layer was set up for a denoiser cut across cards / whole on the primary. Unset: not previewed.
SET_UP_FOR_CUT_ATTR = "_unsloth_set_up_for_cut"


# Kept whole on one card, measured on two RTX 3060; other models stay cut until a pair has run them.
_WHOLE_FIRST_DENOISERS = (
    "Flux3Transformer2DModel",
    "QwenImage21Transformer2DModel",
    "ZImageTransformer2DModel",
)
_WHOLE_FIRST_ON_EQUAL_CARDS = ("MOSSImageTransformer",)
_EQUAL_CARDS_MIB = 256
# Below every 16 GB card (a T4 reports 14.6).
_EQUAL_CARDS_BELOW_GIB = 14


def _two_equal_12gb_cards(selection: Any) -> bool:
    if len(selection.secondaries) != 1 or _rocm_torch():
        return False
    from .video_minimax_h3 import H3_12GB_TIER_GPU_GIB

    cards = (int(selection.primary), int(selection.secondaries[0]))
    try:
        # one source for both: nvidia-smi and PyTorch totals differ by hundreds of MiB
        first, second = (_torch().cuda.get_device_properties(o) for o in cards)
        sizes = (int(first.total_memory), int(second.total_memory))
        if (
            min(sizes) < H3_12GB_TIER_GPU_GIB * 1024**3
            or max(sizes) >= _EQUAL_CARDS_BELOW_GIB * 1024**3
        ):
            return False
        apart = (max(sizes) - min(sizes)) >> 20
        return str(first.name) == str(second.name) and apart <= _EQUAL_CARDS_MIB
    except Exception:  # noqa: BLE001
        return False


def _whole_denoiser_plan(
    pipe: Any, plan: Any, sizes: Mapping[str, tuple[int, str]], selection: Any
) -> Optional[Any]:
    """Whole-denoiser plan as a group plan, else None: only the group tier takes parked encoders or a CFG replica."""
    policy = getattr(plan, "offload_policy", None)
    if policy not in ("group", "streaming") or getattr(pipe, "transformer_2", None) is not None:
        return None
    name = type(getattr(pipe, "transformer", None)).__name__
    if name not in _WHOLE_FIRST_DENOISERS and not (
        name in _WHOLE_FIRST_ON_EQUAL_CARDS and _two_equal_12gb_cards(selection)
    ):
        return None
    if not bool(getattr(plan, "stream_transformer", True)):
        return None  # never cut: refine_plan_for_layer_split declines it
    dit = _denoiser_mib(dict(sizes))
    if dit <= 0 or int(getattr(plan, "resident_transformer_mib", None) or 0) < dit:
        return None
    if policy == "group":
        return plan
    return dataclasses.replace(plan, offload_policy = "group", stream_text_encoders = True)


# A cut costs about 13% for the hop (2x RTX 3060, Z-Image); a card 1.25x as fast earns that back.
CUT_FASTER_CARD_RATIO = 1.25


def _cut_reaches_a_faster_card(selection: Any) -> bool:
    """Another model of card beside the primary that is clearly faster, or whose speed is unknown."""
    primary = int(selection.primary)
    try:
        torch = _torch()
        name = str(torch.cuda.get_device_name(primary))
        others = [
            int(o) for o in selection.secondaries if str(torch.cuda.get_device_name(int(o))) != name
        ]
        if not others:
            return False
        from utils.hardware import hardware as hw
        from utils.hardware import nvidia

        from .diffusion_device import physical_gpu_id_for_ordinal

        if not hw._cuda_order_matches_smi():
            return True
        speeds = nvidia.get_cuda_card_speeds(timeout = 5)
        own = speeds[physical_gpu_id_for_ordinal(primary)][1]
        return any(
            speeds[physical_gpu_id_for_ordinal(o)][1] >= CUT_FASTER_CARD_RATIO * own for o in others
        )
    except Exception:  # noqa: BLE001
        return True


def _cut_refuses_edits(pipe: Any) -> bool:
    """Qwen-Image-2.1 fits its large edits by keeping the pictures in system memory, which a cut denoiser cannot."""
    denoiser = getattr(pipe, "transformer", None)
    return type(denoiser).__name__ == "QwenImage21Transformer2DModel"


def refine_plan_for_multigpu(
    pipe: Any,
    plan: Any,
    logger: Any = None,
    *,
    card_reserve_mib: Optional[Mapping[int, int]] = None,
) -> Any:
    """Post-load: with a card selection and no explicit offload mode, an offload plan may become a resident split."""
    selection = current_selection()
    if selection is None or plan is None:
        return plan
    primary = int(selection.primary)
    with contextlib.suppress(TypeError):
        _MODE_ESTIMATES.pop(pipe, None)

    def keep(chosen: str, summary: str, *rejected: PlacementCandidate) -> Any:
        fallback = getattr(plan, "fallback_plan", None)
        # without its replica, a cfg_replica load is this plan itself
        resident = fallback if chosen != "cfg_replica" else plan
        _record_decision(
            pipe,
            selection,
            chosen,
            summary,
            (*planned_rejected, *rejected),
            fallback_resident = getattr(resident, "offload_policy", None) == "none",
        )
        return plan

    def one_card_plan(why: str) -> Any:
        if plan.offload_policy == "none":
            return keep("one_card", f"one card: everything resident on cuda:{primary} ({why})")
        return keep(
            "offload", f"one card with '{plan.offload_policy}' offload on cuda:{primary} ({why})"
        )

    planned_rejected: list[PlacementCandidate] = []
    if getattr(plan, "secondary_ordinal", None) is not None:
        refused = placement_refusal(
            pipe, _split_moved_names(pipe, plan), primary, int(plan.secondary_ordinal)
        )
        fallback = getattr(plan, "fallback_plan", None)
        if refused is not None and fallback is not None:
            # The loaded weights cannot run on the planned card: plan again from the one-card plan.
            planned_rejected.append(PlacementCandidate("companion_split", refused))
            if logger is not None:
                logger.info("diffusion.multigpu: planned companion split dropped (%s)", refused)
            plan = fallback
    if getattr(plan, "secondary_ordinal", None) is not None:
        split_summary = (
            f"companion split: {', '.join(plan.secondary_components or ('companions',))} on "
            f"cuda:{plan.secondary_ordinal}, the denoiser resident on cuda:{primary} (planned before the load)"
        )
        replaced, replica_rejected = _replica_over_planned_split(
            pipe, plan, selection, split_summary, logger
        )
        if replaced is not None:
            return replaced
        return keep("companion_split", split_summary, *replica_rejected)
    if getattr(plan, "layer_split", None) is not None:
        return keep("layer_split", f"layer split across {_cards(plan.layer_split.cards)}")
    from .diffusion_layer_split_plan import layer_split_mode, refine_plan_for_layer_split

    layer_force = layer_split_mode() == "force"
    if plan.offload_policy == "none" and multigpu_mode() != "force" and not layer_force:
        required = plan.estimates.get("resident_required_mib")
        budget = plan.estimates.get("safe_device_budget_mib")
        not_needed = f"not needed: the model fits cuda:{primary}"
        resident = f"everything resident on cuda:{primary} (needs {_gib(required)}, {_gib(budget)} free after the reserve)"
        unneeded = (
            PlacementCandidate("companion_split", not_needed),
            PlacementCandidate("layer_split", not_needed),
        )
        replica, replica_why = replica_layout(pipe, plan, {}, selection, alternative = "one_card")
        if replica is not None:
            return keep("cfg_replica", f"{replica}; {resident}", *unneeded)
        extra = (PlacementCandidate("cfg_replica", replica_why),) if replica_why else ()
        return keep("one_card", f"one card: {resident}", *unneeded, *extra)
    if getattr(plan, "requested_mode", None) not in ("auto", "fast"):
        return one_card_plan(
            f"memory mode '{getattr(plan, 'requested_mode', None)}' was chosen explicitly"
        )
    if plan.estimates.get("explicit_cpu_offload"):
        return one_card_plan("CPU offload was requested explicitly")
    memory = plan.device_memory
    if memory.is_unified or getattr(memory, "device", None) != "cuda":
        if memory.is_unified:
            from .diffusion_layer_split_plan import note_unified_primary
            note_unified_primary(pipe, selection, logger)
        return one_card_plan("unified memory" if memory.is_unified else "not a CUDA card")
    budget = plan.estimates.get("safe_device_budget_mib")
    if budget is None:
        return one_card_plan(f"free memory of cuda:{primary} is unknown")
    from .diffusion_memory import _loaded_component_mib

    sizes = _loaded_component_mib(pipe)
    if not sizes:
        return one_card_plan("component sizes are unreadable")
    single = plan
    # memory another process holds on the primary was not in the one-card plan's price
    held = int((card_reserve_mib or {}).get(primary, 0) or 0)
    set_up_for_cut = getattr(pipe, "__dict__", {}).get(SET_UP_FOR_CUT_ATTR)
    whole = (
        _whole_denoiser_plan(pipe, plan, sizes, selection)
        if held <= 0 and set_up_for_cut is not True
        else None
    )
    if whole is not None:
        plan = whole
    mode = getattr(plan, "requested_mode", None)
    if plan.estimates.get("fast_fell_back_to_auto"):
        mode = "fast"
    secondary = best_secondary(selection, mode = mode)
    if secondary is None:
        return one_card_plan("no second card")
    reserve = {int(o): max(0, int(m)) for o, m in (card_reserve_mib or {}).items()}

    def card_limit(ordinal: int) -> Optional[int]:
        limit = secondary_resident_limit_mib(ordinal, mode)
        return None if limit is None else int(limit) - reserve.get(int(ordinal), 0)

    sec_limit = card_limit(secondary)
    if sec_limit is None:
        return one_card_plan(f"free memory of cuda:{secondary} is unknown")
    from .diffusion_memory import _fast_device_budget_mib

    primary_limit = (
        _fast_device_budget_mib(memory) if mode == "fast" else int(int(budget) * _RESIDENT_FRACTION)
    )
    if primary_limit is None:
        return one_card_plan(f"free memory of cuda:{primary} is unknown")
    from .diffusion_memory import plan_keeps_transformer_resident

    if mode != "fast" and plan.offload_policy != "none" and plan_keeps_transformer_resident(plan):
        # Denoiser stays resident on one card, so the 85% margin must not refuse a lighter split.
        primary_limit = max(int(primary_limit), int(budget))
    primary_limit = int(primary_limit) - reserve.get(primary, 0)
    measured_headroom = plan.estimates.get("measured_runtime_headroom_mib")
    flat_headroom = (
        plan.estimates.get("calibrated_headroom_mib")
        or plan.estimates.get("calibrated_split_headroom_mib")
        or plan.estimates.get("runtime_headroom_mib")
    )
    headroom = int(measured_headroom or flat_headroom or 0)
    if measured_headroom:
        headroom += int(plan.estimates.get("lora_activation_mib") or 0)
    if plan.estimates.get("measured_omits_references"):
        # A split has no resident groups to stream back, so a reference request needs the flat headroom.
        headroom = max(headroom, int(flat_headroom or 0))
    overhead = int(plan.estimates.get("base_overhead_mib") or 0)
    rejected: list[PlacementCandidate] = list(planned_rejected)
    if plan.offload_policy != "none":
        rejected.append(_one_card_rejection(plan, primary))

    def replica_instead(alternative: str, moved: Sequence[str] = ()) -> bool:
        replica, why = replica_layout(
            pipe, plan, sizes, selection, alternative = alternative, moved = moved
        )
        if replica is None:
            if why:
                rejected.append(PlacementCandidate("cfg_replica", why))
            return False
        label = _ALTERNATIVE_LABELS.get(alternative, alternative)
        request = default_request(pipe)
        per_step = (
            "half of each step's tokens on each card"
            if request is not None and request.guided is False
            else "one forward per guided step instead of two"
        )
        rejected.append(
            PlacementCandidate(
                alternative,
                f"the {label} would fit, but the CFG replica layout is predicted faster ({per_step})",
            )
        )
        _record_decision(
            pipe,
            selection,
            "cfg_replica",
            f"{replica}; cuda:{primary} runs its one-card '{plan.offload_policy}' plan",
            rejected,
            fallback_resident = plan.offload_policy == "none",
        )
        if logger is not None:
            logger.info("diffusion.multigpu: %s", replica)
        return True

    def layer_split_or_plan() -> Any:
        if not layer_force and replica_instead("layer_split"):
            return plan
        hidden = None if layer_force else _hidden_stream_reason(pipe, plan, sizes, selection)
        if hidden is not None:
            rejected.append(PlacementCandidate("layer_split", hidden))
            if logger is not None:
                logger.info("diffusion.multigpu: layer split not used (%s)", hidden)
            return offload_or_park(plan, hidden)
        if not layer_force and (
            set_up_for_cut is False
            or whole is not None
            and (_cut_refuses_edits(pipe) or not _cut_reaches_a_faster_card(selection))
        ):
            stays = f"the whole denoiser stays on cuda:{primary}, so a cut would only add the hop between the cards"
            if whole is None:
                stays = f"the speed layer was set up for the denoiser on cuda:{primary} alone"
            rejected.append(PlacementCandidate("layer_split", stays))
            if logger is not None:
                logger.info("diffusion.multigpu: layer split not used (%s)", stays)
            return offload_or_park(plan, stays)

        def split_with(primary_mib: int, card_mib: Callable[[int], Optional[int]], log: Any) -> Any:
            return refine_plan_for_layer_split(
                pipe,
                plan,
                selection = selection,
                sizes = sizes,
                primary_limit_mib = int(primary_mib),
                secondary_limit_mib = card_mib,
                headroom_mib = headroom,
                overhead_mib = overhead,
                logger = log,
            )

        # Retry at the primary's full safe budget if the 85% margin fails; secondaries keep 85%.
        safe_primary = max(int(primary_limit), int(budget) - reserve.get(primary, 0))
        roomier = safe_primary > int(primary_limit)
        from .diffusion_layer_split_plan import _DECLINES, FIT_DECLINE, _record_decline

        with contextlib.suppress(TypeError):
            _DECLINES.pop(pipe, None)
        refined = split_with(int(primary_limit), card_limit, None if roomier else logger)
        if getattr(refined, "layer_split", None) is None and roomier:
            try:
                declined = str(_DECLINES.get(pipe) or "")
            except TypeError:
                declined = ""
            if declined.startswith(FIT_DECLINE):
                refined = split_with(safe_primary, card_limit, logger)
            elif declined:
                _record_decline(pipe, declined, logger)
        split = getattr(refined, "layer_split", None)
        lopsided = (
            None
            if split is None or layer_force
            else _lopsided_split_reason(pipe, plan, sizes, selection, split)
        )
        if lopsided is not None:
            rejected.append(PlacementCandidate("layer_split", lopsided))
            if logger is not None:
                logger.info("diffusion.multigpu: layer split not used (%s)", lopsided)
            return offload_or_park(plan, lopsided)
        if split is not None:
            _record_decision(
                pipe,
                selection,
                "layer_split",
                f"layer split: denoiser blocks across {_cards(split.cards)} (denoiser "
                f"{_gib(_denoiser_mib(sizes))} does not fit one card with its working memory)",
                rejected,
                fallback_resident = plan.offload_policy == "none",
            )
            return refined
        from .diffusion_layer_split_plan import (
            LAYER_SPLIT_ENV,
            engine_available,
            layer_split_status,
            plan_offloads_denoiser,
        )

        if layer_split_mode() == "off":
            declined = f"{LAYER_SPLIT_ENV}=0"
        elif not engine_available():
            declined = "the layer split engine is unavailable"
        elif not plan_offloads_denoiser(plan) and not layer_force:
            declined = f"not needed: the denoiser stays resident on cuda:{primary}"
        else:
            declined = (layer_split_status(pipe) or {}).get("declined") or "no split fits"
        rejected.append(PlacementCandidate("layer_split", str(declined)))
        if plan.offload_policy == "none":
            _record_decision(
                pipe,
                selection,
                "one_card",
                f"one card: everything resident on cuda:{primary} (no forced split fits)",
                rejected,
            )
            return refined
        return offload_or_park(refined, "no split fits")

    def offload_or_park(out: Any, why: str) -> Any:
        summary = f"one card with '{plan.offload_policy}' offload on cuda:{primary} ({why})"
        names, park_why = _encoder_park_names(out)
        if names is None:
            if park_why:
                rejected.append(PlacementCandidate("encoder_park", park_why))
            _record_decision(pipe, selection, "offload", summary, rejected)
            return single if out is plan else out
        tight = _copy_tight_beside(
            pipe, selection, int(secondary), sum(int(sizes[n][0]) for n in names)
        )
        if tight is not None:
            rejected.append(PlacementCandidate("encoder_park", tight))
            _record_decision(pipe, selection, "offload", summary, rejected)
            return out
        summary = (
            f"{summary}; {', '.join(names)} resident on cuda:{secondary} beside it ({park_why})"
        )
        if logger is not None:
            logger.info("diffusion.multigpu: %s", summary)
        _record_decision(pipe, selection, "offload", summary, rejected)
        return dataclasses.replace(
            out,
            parked_ordinal = int(secondary),
            parked_components = tuple(names),
            reasons = tuple(out.reasons)
            + (f"multi-GPU: {', '.join(names)} resident on cuda:{secondary} ({park_why})",),
        )

    def _encoder_park_names(out: Any) -> tuple[Optional[tuple[str, ...]], Optional[str]]:
        from .diffusion_memory import OFFLOAD_GROUP

        if not park_encoders_enabled():
            return None, f"{PARK_ENCODERS_ENV}=0"
        if getattr(out, "offload_policy", None) != OFFLOAD_GROUP:
            return None, None
        if (
            getattr(out, "layer_split", None) is not None
            or getattr(out, "secondary_ordinal", None) is not None
        ):
            return None, None
        if not hasattr(out, "parked_components"):
            return None, None
        busy = _park_card_busy(int(secondary))
        if busy is not None:
            return None, busy
        enc_limit = encoder_card_limit_mib(secondary)
        names, why = plan_encoder_park(
            sizes,
            encoders_limit_mib = (
                None if enc_limit is None else int(enc_limit) - reserve.get(int(secondary), 0)
            ),
            # None: text encoders only
            resident_limit_mib = None if _too_old_for_the_vae(secondary) else sec_limit,
            headroom_mib = headroom,
            overhead_mib = overhead,
        )
        if names is None:
            return None, why
        # a lower-capability card of a mixed pair may not run the parked weights' kernels
        refused = placement_refusal(pipe, names, primary, int(secondary))
        if refused is not None:
            return None, refused
        return names, why

    if layer_force:
        return layer_split_or_plan()
    move_denoisers = _secondary_runs_denoiser(pipe, selection, secondary, sizes, logger)
    encoders_limit = encoder_card_limit_mib(secondary)
    trials = component_assignment_trials(
        sizes,
        headroom_mib = headroom,
        overhead_mib = overhead,
        primary_limit_mib = int(primary_limit),
        secondary_limit_mib = int(sec_limit),
        move_denoisers = move_denoisers,
        encoders_only_limit_mib = (
            None if encoders_limit is None else int(encoders_limit) - reserve.get(int(secondary), 0)
        ),
    )
    refusals = {
        trial.moved: placement_refusal(pipe, trial.moved, primary, secondary) for trial in trials
    }
    winner = next((t for t in trials if t.fits and refusals.get(t.moved) is None), None)
    moved = winner.moved if winner is not None else None
    for trial in trials:
        if trial is winner:
            break
        why = refusals.get(trial.moved) if trial.fits else None
        rejected.append(
            PlacementCandidate("companion_split", why or trial.why_not(primary, secondary))
        )
    if moved is None:
        if not trials:
            rejected.append(
                PlacementCandidate("companion_split", "no denoiser among the loaded components")
            )
        return layer_split_or_plan()
    if replica_instead("companion_split", moved):
        return plan
    reason = (
        f"multi-GPU (loaded sizes): {', '.join(moved)} on cuda:{secondary}, the rest resident on "
        f"cuda:{selection.primary}; single card would use '{plan.offload_policy}'"
    )
    if logger is not None:
        logger.info("diffusion.multigpu: %s", reason)
    on_primary = winner.primary_need_mib
    _record_decision(
        pipe,
        selection,
        "companion_split",
        f"companion split: {', '.join(moved)} on cuda:{secondary} (denoiser {_gib(_denoiser_mib(sizes))} fits "
        f"cuda:{primary}, {_gib(on_primary)} of {_gib(int(primary_limit))} with its working memory; "
        f"{', '.join(moved)} {_gib(winner.moved_mib)} does not fit beside it)",
        rejected,
        fallback_resident = plan.offload_policy == "none",
    )
    return dataclasses.replace(
        plan,
        offload_policy = "none",
        # The fit above may be priced with the tiled decode peak, so the plan's VAE savers must stay on.
        vae_tiling = plan.vae_tiling,
        vae_slicing = plan.vae_slicing,
        stream_text_encoders = False,
        stream_transformer = True,
        resident_transformer_mib = None,
        resident_text_encoder_mib = None,
        reasons = tuple(plan.reasons) + (reason,),
        secondary_ordinal = secondary,
        secondary_components = tuple(moved),
        fallback_plan = single,
    )


def _cards(ordinals: Sequence[int]) -> str:
    return ", ".join(f"cuda:{int(o)}" for o in ordinals)


# =0: a group-offload fallback keeps every component on the primary (text encoders stream there per prompt).
PARK_ENCODERS_ENV = "UNSLOTH_DIFFUSION_PARK_ENCODERS"
_PARKED_KEY = "parked"


def park_encoders_enabled() -> bool:
    return (os.environ.get(PARK_ENCODERS_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def plan_encoder_park(
    sizes: Mapping[str, tuple[int, str]],
    *,
    encoders_limit_mib: Optional[int],
    resident_limit_mib: Optional[int],
    headroom_mib: int,
    overhead_mib: int,
) -> tuple[Optional[tuple[str, ...]], str]:
    """Encoders alone are priced as weights + a forward's room; adding the VAE takes runtime headroom and overhead."""
    encoders = tuple(n for n, (_m, r) in sizes.items() if r == "text_encoder")
    if not encoders:
        return None, "no text encoder among the loaded components"
    te_mib = sum(int(sizes[n][0]) for n in encoders)
    vaes = tuple(n for n, (_m, r) in sizes.items() if r == "other" and str(n).startswith("vae"))
    if vaes and resident_limit_mib is not None:
        vae_mib = sum(int(sizes[n][0]) for n in vaes)
        need = (
            te_mib + vae_mib + max(TEXT_ENCODER_HEADROOM_MIB, int(headroom_mib)) + int(overhead_mib)
        )
        if need <= int(resident_limit_mib):
            return encoders + vaes, (
                f"{'+'.join(encoders + vaes)} {_gib(te_mib + vae_mib)} ({_gib(need)} of "
                f"{_gib(resident_limit_mib)} with the decode)"
            )
    if encoders_limit_mib is None:
        return None, "free memory of the second card is unknown"
    need = te_mib + TEXT_ENCODER_HEADROOM_MIB
    if need > int(encoders_limit_mib):
        return None, (
            f"{'+'.join(encoders)} needs {_gib(need)} there, {_gib(encoders_limit_mib)} allowed"
        )
    return (
        encoders,
        f"{'+'.join(encoders)} {_gib(te_mib)} ({_gib(need)} of {_gib(encoders_limit_mib)})",
    )


# Two RTX 3060: Klein's copy beside the text encoder left 263 MiB free.
_COPY_BESIDE_ENCODER_SPARE_MIB = 1024


def _copy_tight_beside(pipe: Any, selection: Any, card: int, parked_mib: int) -> Optional[str]:
    denoiser = getattr(pipe, "transformer", None)
    if type(denoiser).__name__ not in _DIT_BATCH_SPLIT_KWARGS:
        return None
    if cfg_parallel_mode() == "off" or _copy_partner(pipe, selection) != card:
        return None
    free, total = _free_total_mib(card)
    if free is None:
        return None
    need = replica_need_mib(denoiser)
    reserve = _replica_reserve_mib(free, total)
    left = (
        free - parked_mib - need - reserve - beside_encoder_extra_mib(pipe, denoiser, need, reserve)
    )
    if not 0 <= left < _COPY_BESIDE_ENCODER_SPARE_MIB:
        return None
    return f"a copy of the denoiser ({need} MiB) would leave cuda:{card} only {left} MiB beside the text encoder"


def _park_card_busy(ordinal: int) -> Optional[str]:
    free, total = _free_total_mib(int(ordinal))
    if free is None or total is None:
        return f"free memory of cuda:{ordinal} is unknown"
    probe = DeviceProbe(int(ordinal), "", total, free, _smi_util_pct(int(ordinal)))
    if not _idle_card(probe):
        return (
            f"cuda:{ordinal} is in use ({int(total) - int(free)} MiB held, idle = at most "
            f"{idle_used_limit_mib()} MiB and {idle_util_limit_pct():g}% busy)"
        )
    return None


def park_beside_stream(
    pipe: Any,
    *,
    primary: Any,
    secondary_ordinal: int,
    names: Sequence[str],
    logger: Any = None,
) -> tuple[str, ...]:
    """Call before the primary's group offload hooks the rest; never raises, returns () when nothing is parked."""
    torch = _torch()
    components = {
        str(n): m
        for n, m in (getattr(pipe, "components", {}) or {}).items()
        if isinstance(m, torch.nn.Module)
    }
    moved = tuple(n for n in names if n in components)
    if not moved:
        return ()
    primary_dev = torch.device(primary)
    if primary_dev.type != "cuda":
        return ()
    if primary_dev.index is None:
        primary_dev = torch.device("cuda", torch.cuda.current_device())
    secondary_dev = torch.device("cuda", int(secondary_ordinal))
    if secondary_dev == primary_dev:
        return ()
    if parked_components(pipe):
        unpark_components(pipe)  # a retry of the same group offload: price the card without them
    busy = _park_card_busy(int(secondary_ordinal))
    if busy is not None:
        if logger is not None:
            logger.info("diffusion.multigpu: components not parked (%s)", busy)
        return ()
    from .diffusion_layer_split_plan import secondary_reserve_mib

    free, _total = _free_total_mib(int(secondary_ordinal))
    need = sum(_module_mib(components[n]) for n in moved) + TEXT_ENCODER_HEADROOM_MIB
    if free is None or need + secondary_reserve_mib() > int(free):
        if logger is not None:
            logger.info(
                "diffusion.multigpu: components not parked (%s needs %d MiB, %s MiB free on %s)",
                "+".join(moved),
                need,
                free,
                secondary_dev,
            )
        return ()
    from .diffusion_fast_load import fast_upload

    done: list[str] = []
    try:
        for name in moved:
            module = components[name]
            with fast_upload([module], secondary_dev, logger = logger):
                module.to(secondary_dev)
            done.append(name)
            install_boundary(module, primary_dev)
    except Exception as exc:  # noqa: BLE001 - the group offload streams them as before
        for name in done:
            remove_boundary(components[name])
            with contextlib.suppress(Exception):
                components[name].to("cpu")
        with contextlib.suppress(Exception):
            _empty_cache_synced()
        if logger is not None:
            logger.warning("diffusion.multigpu: parking failed (%s); streaming on one card", exc)
        return ()
    global _SPLIT_EVER_PLACED
    _SPLIT_EVER_PLACED = True
    for name, module in components.items():
        if name not in moved:
            module._unsloth_split_home = primary_dev
    install_execution_device_patch()
    placement = {n: str(secondary_dev if n in moved else primary_dev) for n in components}
    with contextlib.suppress(TypeError):
        _PLACEMENTS[pipe] = {
            "placement": placement,
            "primary": str(primary_dev),
            "secondary": str(secondary_dev),
            "moved": list(moved),
            _PARKED_KEY: True,
        }
    if logger is not None:
        logger.info(
            "diffusion.multigpu: parked %s resident on %s beside the denoiser streamed on %s",
            ", ".join(moved),
            secondary_dev,
            primary_dev,
        )
    return moved


def unpark_components(pipe: Any) -> None:
    """Parked components go back to host memory; the caller's offload must place them. Never raises."""
    names = parked_components(pipe)
    if not names:
        return
    components = getattr(pipe, "components", {}) or {}
    for name in names:
        module = components.get(name)
        if module is None:
            continue
        remove_boundary(module)
        with contextlib.suppress(Exception):
            module.to("cpu")
    for module in components.values():
        with contextlib.suppress(Exception):
            if "_unsloth_split_home" in getattr(module, "__dict__", {}):
                del module.__dict__["_unsloth_split_home"]
    with contextlib.suppress(TypeError):
        _PLACEMENTS.pop(pipe, None)
    with contextlib.suppress(Exception):
        _empty_cache_synced()


def parked_components(pipe: Any) -> tuple[str, ...]:
    try:
        info = _PLACEMENTS.get(pipe) if pipe is not None else None
    except TypeError:
        return ()
    if not info or not info.get(_PARKED_KEY):
        return ()
    return tuple(str(n) for n in info.get("moved") or ())


def encoder_card_limit_mib(ordinal: int) -> Optional[int]:
    from .diffusion_layer_split_plan import secondary_reserve_mib
    from .diffusion_memory import _user_budget_reserve_mib

    free, total = _free_total_mib(int(ordinal))
    if free is None:
        return None
    return max(0, int(free) - max(secondary_reserve_mib(), _user_budget_reserve_mib(total or free)))


def _reusable_free_total_mib(card: Any) -> tuple[Optional[int], Optional[int]]:
    free, total = _free_total_mib(card.index)
    if free is not None:
        with contextlib.suppress(Exception):
            from .diffusion_memory import cuda_reusable_cache_bytes
            free += cuda_reusable_cache_bytes(card) // (1 << 20)
    return free, total


def _replica_reserve_mib(free: Optional[int], total: Optional[int]) -> int:
    from .diffusion_memory import _user_budget_reserve_mib
    return max(1024, _user_budget_reserve_mib(total or free))


def secondary_device_memory(ordinal: int) -> Any:
    from .diffusion_memory import DeviceMemory

    free, total = _free_total_mib(int(ordinal))
    if free is None:
        return None
    return DeviceMemory(
        backend = "cuda", device = "cuda", memory_kind = "discrete_vram", free_mib = free, total_mib = total
    )


def secondary_safe_budget_mib(ordinal: int) -> Optional[int]:
    from .diffusion_memory import _safe_device_budget_mib
    memory = secondary_device_memory(ordinal)
    return None if memory is None else _safe_device_budget_mib(memory)


def secondary_resident_limit_mib(ordinal: int, mode: str) -> Optional[int]:
    from .diffusion_memory import _fast_device_budget_mib

    if mode == "fast":
        memory = secondary_device_memory(ordinal)
        return None if memory is None else _fast_device_budget_mib(memory)
    budget = secondary_safe_budget_mib(ordinal)
    return None if budget is None else int(int(budget) * _RESIDENT_FRACTION)


def _torch():
    import torch
    return torch


def move_to_device(
    obj: Any,
    device: Any,
    _depth: int = 0,
    *,
    tensor_fn: Optional[Callable[[Any], Any]] = None,
    objects: bool = True,
) -> Any:
    """objects=False keeps dataclasses and attribute holders: a KV cache the callee writes must keep identity."""
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        if obj.device == device:
            return obj
        return obj.to(device) if tensor_fn is None else tensor_fn(obj)
    if (
        _depth > 6
        or obj is None
        or isinstance(obj, (str, bytes, int, float, bool, torch.device, torch.dtype))
    ):
        return obj
    if isinstance(obj, dict):
        # ModelOutput mirrors its keys as attributes; __setitem__ keeps both in sync.
        try:
            out = copy.copy(obj)
            for key, value in obj.items():
                moved = move_to_device(
                    value, device, _depth + 1, tensor_fn = tensor_fn, objects = objects
                )
                if moved is not value:
                    out[key] = moved
            return out
        except Exception:  # noqa: BLE001
            return type(obj)(
                (k, move_to_device(v, device, _depth + 1, tensor_fn = tensor_fn, objects = objects))
                for k, v in obj.items()
            )
    if isinstance(obj, tuple):
        moved = [
            move_to_device(v, device, _depth + 1, tensor_fn = tensor_fn, objects = objects) for v in obj
        ]
        if all(a is b for a, b in zip(moved, obj)):
            return obj
        if hasattr(obj, "_fields"):
            return type(obj)(*moved)
        return type(obj)(moved) if type(obj) is not tuple else tuple(moved)
    if isinstance(obj, list):
        return [
            move_to_device(v, device, _depth + 1, tensor_fn = tensor_fn, objects = objects) for v in obj
        ]
    if type(obj).__name__ == "BlockMask" and callable(getattr(obj, "to", None)):
        return obj.to(device)
    if isinstance(obj, torch.nn.Module) or not objects:
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        changes = {}
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name, None)
            moved = move_to_device(value, device, _depth + 1, tensor_fn = tensor_fn, objects = objects)
            if moved is not value:
                changes[f.name] = moved
        if not changes:
            return obj
        try:
            return dataclasses.replace(obj, **changes)
        except Exception:  # noqa: BLE001 - init=False fields
            out = copy.copy(obj)
            for k, v in changes.items():
                object.__setattr__(out, k, v)
            return out
    state = getattr(obj, "__dict__", None)
    if (
        isinstance(state, dict)
        and state
        and any(isinstance(v, torch.Tensor) for v in state.values())
    ):
        if all(
            isinstance(
                v, (torch.Tensor, bool, int, float, str, type(None), torch.dtype, torch.device)
            )
            for v in state.values()
        ):
            out = copy.copy(obj)
            for k, v in state.items():
                if isinstance(v, torch.Tensor) and v.device != device:
                    setattr(out, k, v.to(device) if tensor_fn is None else tensor_fn(v))
            return out
    return obj


def _module_device(module: Any) -> Any:
    torch = _torch()
    for tensor in module.parameters():
        return tensor.device
    for tensor in module.buffers():
        return tensor.device
    return None


def _execution_device(module: Any) -> Any:
    """A group-offloaded denoiser's first tensors may sit in host memory, so its onload card is used."""
    device = _module_device(module)
    if device is not None and getattr(device, "type", None) == "cuda":
        return device
    hook = _whole_module_hook(module)
    if hook is not None:
        onload = _torch().device(hook.execution_device)
        if onload.type == "cuda" and onload.index is None:
            onload = _torch().device("cuda", _torch().cuda.current_device())
        return onload
    try:
        from .diffusion_memory import _offload_groups
        for group in _offload_groups(module):
            onload = getattr(group, "onload_device", None)
            if onload is not None and getattr(onload, "type", None) == "cuda":
                onload = _torch().device(onload)
                if onload.index is None:
                    # Bare "cuda" onloads: name the card so replica search compares ordinals.
                    onload = _torch().device("cuda", _torch().cuda.current_device())
                return onload
    except Exception:  # noqa: BLE001 - unknown: the parameter device stands
        pass
    return device


def _card_mib(device: Any) -> Optional[tuple]:
    if getattr(device, "type", None) != "cuda" or device.index is None:
        return None
    try:
        cuda = _torch().cuda
        held = (cuda.memory_allocated(device), cuda.memory_reserved(device))
        return (*(int(n) >> 20 for n in held), _free_total_mib(device.index)[0])
    except Exception:  # noqa: BLE001
        return None


def _empty_cache_synced() -> None:
    from .diffusion_cuda_graph import empty_cache_synced
    empty_cache_synced(_torch())


def _device_context(device: Any):
    torch = _torch()
    if getattr(device, "type", None) == "cuda" and device.index is not None:
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def _crosses(device: Any, home: Any) -> bool:
    """A module on the CPU (offloaded, or between loads) is left to its own hooks."""
    return device is not None and device != home and device.type == "cuda"


def install_boundary(module: Any, home: Any) -> list[str]:
    """Arguments go to the module's current card, results come back to ``home``."""
    torch = _torch()
    home = torch.device(home)
    wrapped_names: list[str] = []
    for name in _ENTRY_METHODS:
        bound = getattr(module, name, None)
        if not callable(bound) or getattr(bound, "_unsloth_boundary", None) is not None:
            continue

        def _make(orig: Callable[..., Any]) -> Callable[..., Any]:
            def boundary(*args: Any, **kwargs: Any) -> Any:
                device = _module_device(module)
                if not _crosses(device, home):
                    return orig(*args, **kwargs)
                args, kwargs = move_to_device((args, kwargs), device)
                with _device_context(device):
                    out = orig(*args, **kwargs)
                return move_to_device(out, home)

            boundary._unsloth_boundary = orig  # type: ignore[attr-defined]
            boundary.__wrapped__ = orig  # type: ignore[attr-defined]
            boundary._unsloth_had_override = name in module.__dict__  # type: ignore[attr-defined]
            return boundary

        setattr(module, name, _make(bound))
        wrapped_names.append(name)
    return wrapped_names


def remove_boundary(module: Any) -> None:
    for name in _ENTRY_METHODS:
        current = module.__dict__.get(name) if hasattr(module, "__dict__") else None
        if current is not None and getattr(current, "_unsloth_boundary", None) is not None:
            if getattr(current, "_unsloth_had_override", False):
                module.__dict__[name] = current._unsloth_boundary
                continue
            try:
                delattr(module, name)
            except AttributeError:
                pass


_EXEC_PATCH_LOCK = threading.Lock()


# Set once this process places a split, so a one-card load never walks its components looking for one.
_SPLIT_EVER_PLACED = False


def _split_home(pipe: Any) -> Any:
    if not _SPLIT_EVER_PLACED:
        return None
    try:
        components = pipe.components
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(components, dict):
        return None
    from .diffusion_layer_split import layer_split_of

    for module in components.values():
        layered = layer_split_of(module)
        if layered is not None:
            return layered.current_home()
    for module in components.values():
        home = getattr(module, "_unsloth_split_home", None)
        if home is not None:
            return home
    return None


def _pipeline_bases() -> list[type]:
    """ModularPipeline is not a subclass of DiffusionPipeline."""
    bases: list[type] = []
    try:
        from diffusers import DiffusionPipeline
        bases.append(DiffusionPipeline)
    except Exception:  # noqa: BLE001
        pass
    try:
        from diffusers import ModularPipeline
        bases.append(ModularPipeline)
    except Exception:  # noqa: BLE001 - diffusers before modular pipelines
        pass
    return bases


def _patch_execution_device(cls: type) -> bool:
    if getattr(cls, "_unsloth_split_exec_patch", False):
        return True
    orig_exec = cls.__dict__.get("_execution_device")
    orig_dev = cls.__dict__.get("device")
    if not isinstance(orig_exec, property) or not isinstance(orig_dev, property):
        return False

    def _exec(self: Any) -> Any:
        home = _split_home(self)
        return home if home is not None else orig_exec.fget(self)

    def _dev(self: Any) -> Any:
        home = _split_home(self)
        return home if home is not None else orig_dev.fget(self)

    cls._execution_device = property(_exec, doc = orig_exec.__doc__)
    cls.device = property(_dev, doc = orig_dev.__doc__)
    cls._unsloth_split_exec_patch = True
    return True


def install_execution_device_patch() -> bool:
    """Diffusers may report the secondary card, so latents land there. Inert without a split denoiser."""
    bases = _pipeline_bases()
    if not bases:
        return False
    with _EXEC_PATCH_LOCK:
        patched = [_patch_execution_device(cls) for cls in bases]
    return patched[0]


def companion_names(pipe: Any) -> tuple[str, ...]:
    torch = _torch()
    names = []
    for name, module in (getattr(pipe, "components", {}) or {}).items():
        if not isinstance(module, torch.nn.Module):
            continue
        if name in DENOISER_ATTRS or str(name).startswith(_KEEP_WITH_DENOISER_PREFIXES):
            continue
        names.append(str(name))
    return tuple(names)


_PLACEMENTS: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()


def place_split(
    pipe: Any,
    *,
    primary: Any,
    secondary_ordinal: int,
    names: Optional[Sequence[str]] = None,
    logger: Any = None,
) -> dict[str, str]:
    """Raises on failure: the caller must fall back to single-card offload."""
    torch = _torch()
    from .diffusion_fast_load import fast_upload

    primary_dev = torch.device(primary)
    if primary_dev.type == "cuda" and primary_dev.index is None:
        primary_dev = torch.device("cuda", torch.cuda.current_device())
    secondary_dev = torch.device("cuda", int(secondary_ordinal))
    if names and tuple(names) == TEXT_ENCODERS_ONLY:
        moved = tuple(n for n in companion_names(pipe) if n.startswith("text_encoder"))
    else:
        moved = tuple(names) if names else companion_names(pipe)
    components = {
        str(n): m
        for n, m in (getattr(pipe, "components", {}) or {}).items()
        if isinstance(m, torch.nn.Module)
    }
    placement: dict[str, str] = {}
    order = sorted(components, key = lambda n: 0 if n in moved else 1)
    for name in order:
        module = components[name]
        device = secondary_dev if name in moved else primary_dev
        with fast_upload([module], device, logger = logger):
            module.to(device)
        placement[name] = str(device)
    for name in moved:
        if name in components:
            install_boundary(components[name], primary_dev)
    global _SPLIT_EVER_PLACED
    _SPLIT_EVER_PLACED = True
    for name, module in components.items():
        if name not in moved:
            module._unsloth_split_home = primary_dev
    install_execution_device_patch()
    info = {
        "placement": placement,
        "primary": str(primary_dev),
        "secondary": str(secondary_dev),
        "moved": list(moved),
    }
    try:
        _PLACEMENTS[pipe] = info
    except TypeError:
        pass
    if logger is not None:
        logger.info(
            "diffusion.multigpu: placed %s on %s, the rest on %s",
            ", ".join(moved) or "nothing",
            secondary_dev,
            primary_dev,
        )
    return placement


def undo_split(pipe: Any) -> None:
    """Removes layer splits and component boundaries; weights stay where they are."""
    torch = _torch()
    from .diffusion_layer_split import undo_layer_split as undo_layers
    from .diffusion_layer_split_plan import forget_applied_layer_split

    for name in DENOISER_ATTRS:
        try:
            undo_layers(pipe, attr = name)
        except Exception:  # noqa: BLE001 - best effort; the component boundaries below still come off
            pass
    forget_applied_layer_split(pipe)
    for module in (getattr(pipe, "components", {}) or {}).values():
        if isinstance(module, torch.nn.Module):
            remove_boundary(module)
            if "_unsloth_split_home" in module.__dict__:
                del module.__dict__["_unsloth_split_home"]
    try:
        _PLACEMENTS.pop(pipe, None)
    except TypeError:
        pass


def apply_split_plan(
    pipe: Any,
    plan: Any,
    *,
    placement: str,
    logger: Any = None,
) -> bool:
    secondary = getattr(plan, "secondary_ordinal", None)
    if secondary is None:
        return False
    try:
        place_split(
            pipe,
            primary = placement,
            secondary_ordinal = int(secondary),
            names = getattr(plan, "secondary_components", None),
            logger = logger,
        )
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to one card
        if logger is not None:
            logger.warning(
                "diffusion.multigpu: split placement failed (%s); falling back to one card", exc
            )
        undo_split(pipe)
        try:
            pipe.to("cpu")
            _empty_cache_synced()
        except Exception:  # noqa: BLE001
            pass
        return False


def is_split(pipe: Any) -> bool:
    if pipe is None:
        return False
    try:
        if pipe in _PLACEMENTS:
            return True
    except TypeError:
        return False
    from .diffusion_layer_split_plan import is_layer_split

    return is_layer_split(pipe)


def placement_status(pipe: Any) -> Optional[dict[str, Any]]:
    if pipe is None:
        return None
    try:
        info = _PLACEMENTS.get(pipe)
        cfg = _CFG_ROUTERS.get(pipe)
        declined = _CFG_DECLINES.get(pipe)
    except TypeError:
        return None
    from .diffusion_layer_split_plan import layer_split_status

    layer = layer_split_status(pipe)
    decision = placement_decision(pipe)
    if info is None and cfg is None and declined is None and layer is None and decision is None:
        return None
    out: dict[str, Any] = dict(info or {})
    try:
        stream = _STREAM_ESTIMATES.get(pipe)
    except TypeError:
        stream = None
    if stream is not None:
        out["stream_estimate"] = dict(stream)
    try:
        priced = _MODE_ESTIMATES.get(pipe)
    except TypeError:
        priced = None
    if priced is not None:
        out["mode_estimate"] = dict(priced)
    from .diffusion_layer_split import layer_split_stats

    live = {
        name: stats
        for name in DENOISER_ATTRS
        if (stats := layer_split_stats(getattr(pipe, name, None))) is not None
    }
    if layer is not None:
        out["layer_split"] = dict(layer)
        if live:
            out["layer_split"]["live"] = live
    elif "layer_split" in out:  # Placed by the engine directly, without a planner record.
        engine = out["layer_split"]
        out["layer_split"] = dict(live.get(engine.get("denoiser", "transformer")) or engine)
    if cfg is not None:
        out["cfg_parallel"] = cfg.describe()
    elif declined is not None:
        out["cfg_parallel"] = {"armed": False, "declined": declined}
    if decision is not None:
        if cfg is None:
            cfg_rejected = declined
        elif cfg.disabled_reason not in (None, "uninstalled"):
            cfg_rejected = f"disabled at run time: {cfg.disabled_reason}"
        else:
            cfg_rejected = None
        out["decision"] = _live_decision(pipe, decision, info, layer, cfg_rejected)
        choice = _replica_choice(out["decision"])
        if choice is not None:
            out.setdefault("cfg_parallel", {"armed": False})["placement"] = choice
    return out


def _replica_choice(live: Mapping[str, Any]) -> Optional[dict[str, str]]:
    if live.get("chosen") == "cfg_replica":
        return {"chosen": "cfg_replica", "reason": str(live.get("summary") or "")}
    for candidate in live.get("rejected") or ():
        if candidate.get("kind") == "cfg_replica":
            return {"chosen": str(live.get("chosen")), "reason": str(candidate.get("reason") or "")}
    return None


def _live_decision(
    pipe: Any,
    decision: PlacementDecision,
    info: Optional[dict],
    layer: Optional[dict],
    cfg_declined: Optional[str],
) -> dict[str, Any]:
    """A failed split reports its one-card fallback; a declined CFG replica joins the rejected candidates."""
    out = decision.describe()
    failed = None
    if decision.chosen == "companion_split" and info is None:
        failed = "the companion split did not engage at placement"
    elif decision.chosen == "layer_split" and not (layer or {}).get("cards"):
        failed = f"the layer split did not engage ({(layer or {}).get('declined') or 'placement failed'})"
    elif decision.chosen == "cfg_replica" and cfg_declined is not None:
        failed = f"the CFG replica fell back to one card: {cfg_declined}"
        cfg_declined = None
    if failed is not None:
        out["rejected"] = [{"kind": decision.chosen, "reason": failed}, *out["rejected"]]
        if decision.fallback_kind is not None and (
            decision.fallback_kind != "companion_split" or info is not None
        ):
            out["chosen"] = decision.fallback_kind
            out["summary"] = (
                f"placement: {decision.fallback_summary or decision.fallback_kind} ({failed})"
            )
        elif decision.fallback_resident:
            out["chosen"] = "one_card"
            out["summary"] = (
                f"placement: one card: everything resident on cuda:{decision.primary} ({failed})"
            )
        else:
            out["chosen"] = "offload"
            out["summary"] = (
                f"placement: one card with offload on cuda:{decision.primary} ({failed})"
            )
    if cfg_declined is not None:
        out["rejected"] = [*out["rejected"], {"kind": "cfg_parallel", "reason": cfg_declined}]
    return out


_COMPILE_RECORDER_LOCK = threading.Lock()


def install_compile_recorder() -> bool:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    with _COMPILE_RECORDER_LOCK:
        current = torch.nn.Module.compile
        if getattr(current, "_unsloth_recorder", False):
            return True

        def compile(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: A001 - mirrors nn.Module.compile
            self.__dict__["_unsloth_compile_args"] = (args, dict(kwargs))
            return current(self, *args, **kwargs)

        compile._unsloth_recorder = True  # type: ignore[attr-defined]
        compile.__wrapped__ = current  # type: ignore[attr-defined]
        torch.nn.Module.compile = compile
        return True


_ROOT_HOOK_DICTS = (
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
)


# Offload hooks move weights without changing the math; a resident replica drops them.
_OFFLOAD_REGISTRY_HOOKS = frozenset(
    {"group_offloading", "layer_execution_tracker", "lazy_prefetch_group_offloading"}
)
_OFFLOAD_MODULE_MARKERS = (
    "diffusers.hooks.group_offloading",
    "diffusers.hooks.hooks",
    "accelerate.hooks",
    "diffusion_offload_prefetch",
    "diffusion_small_host",
    "diffusion_pinned_arena",
)


def _origin_modules(fn: Any) -> list[str]:
    out: list[str] = []
    seen = 0
    while fn is not None and seen < 6:
        seen += 1
        out.append(str(getattr(fn, "__module__", "") or ""))
        out.append(str(getattr(type(fn), "__module__", "") or ""))
        out.append(str(getattr(getattr(fn, "func", None), "__module__", "") or ""))
        fn = (
            getattr(fn, "__wrapped__", None)
            or getattr(fn, "__func__", None)
            or getattr(fn, "func", None)
        )
    return out


def _is_offload_object(obj: Any) -> bool:
    return any(marker in mod for mod in _origin_modules(obj) for marker in _OFFLOAD_MODULE_MARKERS)


def _registry_kind(sub: Any) -> str:
    registry = sub.__dict__.get("_diffusers_hook")
    hooks = getattr(registry, "hooks", None) if registry is not None else None
    if not hooks:
        return "none"
    return "offload" if set(hooks) <= _OFFLOAD_REGISTRY_HOOKS else "other"


def _immutable_capture(value: Any, depth: int) -> bool:
    """deepcopy shares closures and both branches call them concurrently, so only immutable values qualify."""
    torch = _torch()
    if depth > 3:
        return False
    if isinstance(
        value, (str, bytes, int, float, complex, bool, type(None), torch.dtype, torch.device, type)
    ):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_immutable_capture(v, depth + 1) for v in value)
    if isinstance(value, types.FunctionType):
        return _portable(value, depth)
    return False


def _portable(fn: Any, depth: int = 0) -> bool:
    """A captured module or CUDA tensor would keep pointing at the source card."""
    torch = _torch()
    if depth > 3:
        return False
    if isinstance(fn, torch.nn.Module) or (
        isinstance(fn, torch.Tensor) and fn.device.type != "cpu"
    ):
        return False
    if isinstance(fn, (list, tuple, set)):
        return all(_portable(v, depth + 1) for v in fn)
    if isinstance(fn, dict):
        return all(_portable(v, depth + 1) for v in fn.values())
    if isinstance(
        fn,
        (str, bytes, int, float, bool, type(None), torch.Tensor, torch.dtype, torch.device, type),
    ):
        return True
    if isinstance(fn, (types.FunctionType, types.MethodType)):
        owner = getattr(fn, "__self__", None)
        if owner is not None and not _portable(owner, depth + 1):
            return False
        func = getattr(fn, "__func__", fn)
        for cell in getattr(func, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if not _immutable_capture(value, depth + 1):
                return False
        return True
    partial_func = getattr(fn, "func", None)
    if partial_func is not None and hasattr(fn, "args"):
        return _portable(partial_func, depth + 1) and all(
            _portable(a, depth + 1)
            for a in (*fn.args, *(getattr(fn, "keywords", None) or {}).values())
        )
    state = getattr(fn, "__dict__", None)
    if isinstance(state, dict):
        return all(_portable(v, depth + 1) for v in state.values())
    return True


# Foreign hooks may keep state in a module global that replica threads race on, so they decline.
_TRUSTED_HOOK_MODULES = ("core.inference.", "studio.backend.core.inference.")


def _hook_origin(fn: Any) -> str:
    target = getattr(fn, "func", None) if hasattr(fn, "args") and hasattr(fn, "func") else fn
    target = getattr(target, "__func__", target)
    if isinstance(target, (types.FunctionType, types.BuiltinFunctionType)):
        return str(getattr(target, "__module__", None) or "")
    return str(getattr(type(target), "__module__", None) or "")


def _trusted_hook(fn: Any) -> bool:
    return _hook_origin(fn).startswith(_TRUSTED_HOOK_MODULES) and _portable(fn)


def _named_modules(module: Any) -> list:
    """Same order and de-duplication as ``module.named_modules()``, without nested generators."""
    base = _torch().nn.Module.named_modules
    if type(module).named_modules is not base or "named_modules" in module.__dict__:
        return list(module.named_modules())
    out: list = []
    memo: set = set()
    stock: set = set()
    add = out.append

    def visit(prefix: str, sub: Any) -> None:
        cls = type(sub)
        if cls not in stock:
            if cls.named_modules is not base:
                out.extend(sub.named_modules(memo, prefix, True))
                return
            stock.add(cls)
        if "named_modules" in sub.__dict__:
            out.extend(sub.named_modules(memo, prefix, True))
            return
        if sub in memo:
            return
        memo.add(sub)
        add((prefix, sub))
        children = sub._modules
        if children:
            dot = prefix + "." if prefix else ""
            for key, child in children.items():
                if child is not None:
                    visit(dot + key, child)

    visit("", module)
    return out


def _plain_lookup(cls: Any) -> bool:
    torch = _torch()
    return (
        cls.__getattr__ is torch.nn.Module.__getattr__
        and cls.__getattribute__ is object.__getattribute__
        and not any(hasattr(cls, n) for n in _HOOK_SLOTS)
    )


_HOOK_SLOTS = ("_hf_hook", "_forward_hooks", "_forward_pre_hooks")


def _nothing_to_report(state: dict) -> bool:
    """True only when :func:`_hooks_present` provably finds nothing in this ``__dict__``."""
    if (
        state.get("_diffusers_hook") is not None
        or "_hf_hook" in state
        or state.get("forward") is not None
        or "_forward_hooks" not in state
        or "_forward_pre_hooks" not in state
        or state["_forward_hooks"]
        or state["_forward_pre_hooks"]
    ):
        return False
    for slot in ("_parameters", "_buffers", "_modules"):
        members = state.get(slot)
        if members is not None and "_hf_hook" in members:
            return False
    return True


def _root_hooks(module: Any) -> dict:
    return {
        **(getattr(module, "_forward_pre_hooks", None) or {}),
        **(getattr(module, "_forward_hooks", None) or {}),
    }


def _first_forward_hook_ids(module: Any) -> set:
    slots = module.__dict__
    handles = [
        *(slots.get("_unsloth_first_call_hooks") or {}).values(),
        slots.get("_unsloth_weight_pitch_hook"),
    ]
    return {h.id for h in handles if hasattr(h, "id")}


def _run_first_forward_hooks(module: Any) -> None:
    """Must run before the replica is copied, or the copy keeps the stock kernels."""
    ids = _first_forward_hook_ids(module)
    for i, hook in list(module._forward_pre_hooks.items()):
        if i in ids:
            hook(module, (), {}) if i in module._forward_pre_hooks_with_kwargs else hook(module, ())


def _root_hook_refusal(module: Any) -> Optional[str]:
    """Refuse a root hook the second card's call would skip; the hooks handled by id below pass."""
    from .diffusion_dynamic_text import hook_ids

    fine = _first_forward_hook_ids(module)
    fine |= hook_ids(module)
    # AMD's attention gate: the replica has its own (track_rocm_flash_replica)
    fine |= {h.id for h in module.__dict__.get("_unsloth_rocm_flash_hooks") or ()}
    for i, hook in _root_hooks(module).items():
        if i not in fine:
            fn = getattr(hook, "__func__", hook)
            name = getattr(fn, "__qualname__", type(hook).__name__)
            return f"denoiser carries a root hook ({_hook_origin(hook)}.{name})"
    return None


def _hooks_present(module: Any, *, paged: bool = False) -> Optional[str]:
    """``paged``: the root's whole-module offload hook is not a blocker, since the replica does not carry it."""
    paged = paged or _paged_call(module) is not None
    plain: dict = {}
    for name, sub in _named_modules(module):
        cls = type(sub)
        fast = plain.get(cls)
        if fast is None:
            fast = plain[cls] = _plain_lookup(cls)
        if fast and _nothing_to_report(sub.__dict__):
            continue
        kind = _registry_kind(sub)
        if kind == "other":
            return f"{name or '<root>'}._diffusers_hook ({', '.join(sorted(sub._diffusers_hook.hooks))})"
        if getattr(sub, "_hf_hook", None) is not None and not (
            paged and not name and _whole_module_hook(sub) is not None
        ):
            return f"{name or '<root>'}._hf_hook"
        for attr in ("_forward_hooks", "_forward_pre_hooks"):
            for hook in (getattr(sub, attr, None) or {}).values():
                if _is_offload_object(hook) or getattr(hook, "_unsloth_stop_hook", False):
                    continue
                if name and not _trusted_hook(hook):
                    return f"{name}.{attr}"
                if not name and not _hook_origin(hook).startswith(_TRUSTED_HOOK_MODULES):
                    return f"<root>.{attr} (a hook outside Unsloth: its per-call state cannot be mirrored)"
        override = sub.__dict__.get("forward")
        if override is None or isinstance(override, (types.MethodType, CfgParallelRouter)):
            continue
        if not name and _resident_graph(sub) is not None:
            # install_cfg_parallel moves the root's graph under the router
            continue
        if kind == "offload" or _is_offload_object(override):
            continue
        if callable(override) and not _trusted_hook(override):
            return f"{name or '<root>'}.forward (instance override)"
    return None


def _offload_attr_keys(sub: Any) -> list[str]:
    torch = _torch()
    keys = []
    kind = _registry_kind(sub)
    for key, value in sub.__dict__.items():
        if key in ("_parameters", "_buffers", "_modules") or key.startswith("_forward_"):
            continue
        if key == "_diffusers_hook" and kind == "offload":
            keys.append(key)
        elif key == "forward" and (kind == "offload" or _is_offload_object(value)):
            keys.append(key)
        elif not isinstance(value, (torch.Tensor, torch.nn.Module)) and _is_offload_object(value):
            keys.append(key)
    return keys


_DROP = object()


def _rebind_root_forward(original: Any, source: Any, replica: Any) -> None:
    """Peels offload wrappers and rebinds a source-bound method to the copy; raises on anything else."""
    seen = 0
    while original is not None and _is_offload_object(original) and seen < 8:
        seen += 1
        original = getattr(original, "__wrapped__", None)
    if isinstance(original, types.MethodType) and original.__self__ is source:
        if original.__func__ is getattr(type(source), "forward", None):
            return
        replica.__dict__["forward"] = types.MethodType(original.__func__, replica)
        return
    raise RuntimeError(
        f"the denoiser's root forward override ({original!r}) cannot be reproduced on a replica"
    )


def build_replica(module: Any, device: Any) -> Any:
    """Built outside inference mode: inside it, torchao weights raise or silently stay on the source card."""
    if getattr(module, "_unsloth_tp2", None) is not None:
        raise RuntimeError(
            "a tensor-parallel denoiser already spans both cards; it has no single-card replica"
        )
    torch = _torch()
    device = torch.device(device)
    with torch.inference_mode(False), torch.no_grad():
        replica = _copy_module(module, device)
    stray = sorted(
        {
            str(t.device)
            for t in (*replica.parameters(), *replica.buffers())
            if t.device.type == "cuda" and t.device != device
        }
    )
    if stray:
        raise RuntimeError(f"replica weights stayed on {', '.join(stray)}, not {device}")
    # The ROCm flash gate is thread-local state set by root hooks; the copy runs on its own worker thread.
    from .diffusion_attention import track_rocm_flash_replica

    track_rocm_flash_replica(module, replica, device)
    _set_up_kernels(replica, device)
    return replica


def _set_up_kernels(replica: Any, device: Any) -> None:
    """Kernels are chosen per card; without them a copy runs slower paths that round differently."""
    if device.type != "cuda" or device.index is None or _rocm_torch():
        return
    from loggers import get_logger

    from .diffusion_int8_gemm import after_layer_split

    logger = get_logger(__name__)
    try:
        with _device_context(device):
            after_layer_split(replica, logger, copy_card = device.index)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "diffusion.multigpu: no kernels for the copy on %s (%s)", device, _error_text(exc)
        )


def _compiled_below_hook(module: Any) -> bool:
    ref = module.__dict__.get("_unsloth_below_hook_ref")
    if ref is None or "_unsloth_compile_args" not in module.__dict__:
        return False
    from .diffusion_block_graph import _own_forward

    return _own_forward(getattr(ref, "forward", None), module) is None


def _copy_module(module: Any, device: Any) -> Any:
    torch = _torch()
    memo: dict[int, Any] = {}
    keep: list[Any] = []
    for _name, param in module.named_parameters(remove_duplicate = True):
        if id(param) in memo:
            continue
        raise_if_load_stopped()
        copied = param.detach().to(device)
        new = copied
        if isinstance(param, torch.nn.Parameter):
            try:
                new = torch.nn.Parameter(copied, requires_grad = param.requires_grad)
            except Exception:  # noqa: BLE001 - a tensor subclass that refuses the wrapper stays a plain tensor
                new = copied
        memo[id(param)] = new
        keep.append(param)
    for _name, buffer in module.named_buffers(remove_duplicate = True):
        if id(buffer) in memo:
            continue
        memo[id(buffer)] = buffer.detach().to(device)
        keep.append(buffer)
    from .diffusion_flux_convrot_fused import is_replica_record as f3_qkv_record
    from .diffusion_flux_convrot_fused import rebuild_replica as f3_qkv_rebuild
    from .diffusion_int8_lora_columns import before_replica_rebuild as lora_columns_before
    from .diffusion_int8_lora_columns import is_replica_record as lora_columns_record
    from .diffusion_int8_lora_columns import rebuild_replica as lora_columns_rebuild
    from .diffusion_moss_fused import is_replica_record as moss_qkv_record
    from .diffusion_moss_fused import rebuild_replica as moss_qkv_rebuild
    from .diffusion_qwenimage21_dense_fused import is_replica_record, rebuild_replica
    from .diffusion_zimage_fused import is_replica_record as zimage_qkv_record
    from .diffusion_zimage_fused import rebuild_replica as zimage_qkv_rebuild

    for sub in module.modules():
        offload_keys = set(_offload_attr_keys(sub))
        for key, value in sub.__dict__.items():
            if (
                isinstance(value, (CfgParallelRouter, _PagedCall))
                or key in offload_keys
                or key in _SOURCE_ONLY_ATTRS
                or is_replica_record(key, value)
                or f3_qkv_record(key, value)
                or lora_columns_record(key, value)
                or moss_qkv_record(key, value)
                or zimage_qkv_record(key, value)
            ):
                # Pinned offload copies and source-card caches are dropped, not deep-copied.
                memo[id(value)] = _DROP
        for attr in ("_forward_hooks", "_forward_pre_hooks"):
            for hook in (getattr(sub, attr, None) or {}).values():
                if _is_offload_object(hook) or getattr(hook, "_unsloth_stop_hook", False):
                    memo[id(hook)] = _DROP
        # shared, or the two CFG branches of one step run different GEMMs
        for value in _shared_state_values(sub):
            memo[id(value)] = value
    guard = module.__dict__.get("_unsloth_compile_guard")
    if guard is not None:
        memo[id(guard)] = _DROP
    if "_unsloth_adaln" in module.__dict__:
        from .diffusion_adaln_precompute import replica_memo
        replica_memo(module, device, memo)
    # The copy's scale tensors must be normal, not inference, tensors: a later strength is written into them in place.
    with torch.inference_mode(False):
        for sub in module.modules():
            scaling = sub.__dict__.get("scaling")
            if isinstance(scaling, dict):
                for value in scaling.values():
                    if isinstance(value, torch.Tensor) and id(value) not in memo:
                        memo[id(value)] = value.detach().to(device).clone()
                        keep.append(value)
    memo[id(memo)] = keep
    replica = copy.deepcopy(module, memo)
    paged = _paged_call(module)
    router = module.__dict__.get("forward") if paged is None else paged.router
    for sub in replica.modules():
        for key in [k for k, v in sub.__dict__.items() if v is _DROP]:
            del sub.__dict__[key]
        for attr in _ROOT_HOOK_DICTS:
            hooks = sub.__dict__.get(attr)
            if hooks:
                for hook_id in [k for k, v in hooks.items() if v is _DROP]:
                    del hooks[hook_id]
                    for other in _ROOT_HOOK_DICTS:
                        sub.__dict__.get(other, {}).pop(hook_id, None)
    # Release the copies before re-fusing on the replica's card, else each replaced allocation stays alive.
    memo.clear()
    del keep
    param = copied = new = buffer = (
        None  # These names still reference the copy loop's last parameter.
    )
    lora_columns_before(module, replica)
    try:
        rebuild_replica(module, replica)
    except Exception:  # noqa: BLE001 - the replica keeps the stock projections
        pass
    try:
        f3_qkv_rebuild(module, replica)
    except Exception:  # noqa: BLE001 - the replica runs three GEMMs
        pass
    # the LoRA columns last: they widen the weights the others merged
    for rebuild in (moss_qkv_rebuild, zimage_qkv_rebuild, lora_columns_rebuild):
        try:
            rebuild(module, replica)
        except Exception:  # noqa: BLE001 - the replica runs three GEMMs
            pass
    if isinstance(router, CfgParallelRouter) and router.had_override:
        _rebind_root_forward(router.orig_forward, module, replica)
    # The source's __call__ runs its root hooks around every branch; the copy must not run them again.
    for attr in _ROOT_HOOK_DICTS:
        hooks = getattr(replica, attr, None)
        if hooks is not None:
            hooks.clear()
    compiled_subs = 0
    for (name, src), (_rname, dst) in zip(module.named_modules(), replica.named_modules()):
        for key, value in list(dst.__dict__.items()):
            if (
                isinstance(value, torch.Tensor)
                and value.device != device
                and value.device.type == "cuda"
            ):
                dst.__dict__[key] = value.to(device)
        if getattr(src, "_compiled_call_impl", None) is not None or _compiled_below_hook(src):
            recorded = src.__dict__.get("_unsloth_compile_args")
            dst._compiled_call_impl = None
            if recorded is None:
                raise RuntimeError(f"compiled submodule '{name}' has no recorded compile arguments")
            args, kwargs = recorded
            dst.compile(*args, **kwargs)
            compiled_subs += 1
        elif "_compiled_call_impl" in dst.__dict__:
            dst._compiled_call_impl = None
    if compiled_subs:
        _rewrap_compiled(module, replica)
    replica._unsloth_replica_compiled = compiled_subs
    replica.eval()
    return replica


# Per-step precision state that only the source's step loop advances, so the replica shares it.
_SHARED_STATE_TYPES = frozenset({"NVFP4StepController", "StepPolicy"})
# Copies of source-only caches would pin source-card tensors that no render clears.
_SOURCE_ONLY_ATTRS = frozenset(
    {
        "_unsloth_adaln",
        "_unsloth_below_hook_ref",
        "_unsloth_cond_cache",
        # the host copies of whole-module offload (diffusion_memory._KEEP_ATTR): a deepcopy would double them
        "_unsloth_offload_keep_cpu",
        "_unsloth_rocm_flash_replicas",
    }
)


def _shared_state_values(sub: Any) -> list:
    return [value for value in sub.__dict__.values() if type(value).__name__ in _SHARED_STATE_TYPES]


def _rewrap_compiled(source: Any, replica: Any) -> None:
    """Re-wraps the compiled blocks in the order the source got its wrappers; ``dst.compile`` replaced them."""
    if "_unsloth_compile_guard" in source.__dict__:
        from .diffusion_speed import guard_compiled_blocks
        guard_compiled_blocks(replica)
    from . import diffusion_block_restride

    compiled = [getattr(m, "_compiled_call_impl", None) for m in source.modules()]
    # compiled below an offload hook: the wrappers moved into the hook with the compile
    compiled += [
        getattr(m.__dict__.get("_unsloth_below_hook_ref"), "forward", None)
        for m in source.modules()
    ]
    if any(map(diffusion_block_restride.is_wrapped, compiled)):
        diffusion_block_restride.install(replica)
    if any(getattr(fn, "_unsloth_stg_adapter", False) for fn in compiled):
        from .video_ltx2 import install_stg_compile_adapter
        install_stg_compile_adapter(replica)


_ADAPTER_ATTRS = (
    "scaling",
    # PEFT stores the selection here; ``active_adapters`` is a property over it.
    "_active_adapter",
    "active_adapters",
    "merged_adapters",
    "disable_adapters",
    "_disable_adapters",
)
_ADAPTER_ATTR_SET = frozenset(_ADAPTER_ATTRS)
_TRAVERSAL_METHODS = ("named_modules", "named_parameters", "named_buffers", "_named_members")


def _stock_traversal(module: Any) -> bool:
    """No traversal override on the root, so :func:`_named_modules` is equivalent."""
    base = _torch().nn.Module
    cls = type(module)
    return all(
        getattr(cls, n, None) is getattr(base, n) and n not in module.__dict__
        for n in _TRAVERSAL_METHODS
    )


def _stock_fingerprint_parts(named: list) -> list:
    """Must keep the order and de-duplication of torch's ``_named_members``."""
    params: list = []
    buffers: list = []
    adapters: list = []
    seen_params: set = set()
    seen_buffers: set = set()
    for prefix, sub in named:
        own_params = sub._parameters
        own_buffers = sub._buffers
        if own_params or own_buffers:
            dot = prefix + "." if prefix else ""
            if own_params:
                _member_parts(own_params, dot, seen_params, params)
            if own_buffers:
                _member_parts(own_buffers, dot, seen_buffers, buffers)
        if not _ADAPTER_ATTR_SET.isdisjoint(sub.__dict__):
            _adapter_parts(prefix, sub, adapters)
    return params + buffers + adapters


def _member_parts(members: dict, dot: str, seen: set, out: list) -> None:
    for key, value in members.items():
        if value is None or value in seen:
            continue
        seen.add(value)
        try:
            version = value._version
        except Exception:  # noqa: BLE001 - inference tensors carry no version
            version = -1
        out.append((dot + key, id(value), version))


def _adapter_parts(name: str, sub: Any, parts: list) -> None:
    for attr in _ADAPTER_ATTRS:
        value = sub.__dict__.get(attr)
        if isinstance(value, dict):
            value = {
                k: (id(v), v._version) if hasattr(v, "_version") else v for k, v in value.items()
            }
        if value is not None and not callable(value):
            parts.append((name, attr, repr(value)))


def _kept_buffers(module: Any) -> dict:
    state = module.__dict__.get("_unsloth_offload_keep_cpu")
    if not state or _paged_call(module) is None:
        return {}
    host, seen = state.get("buffer_host") or {}, state.get("buffer_version") or {}
    out = {}
    for name, buffer in module.named_buffers():
        if name not in host or buffer.device.type == "cpu":
            continue
        if buffer.is_inference():
            out[name] = -1
            continue
        entry = seen.get(name)
        if entry is not None and entry[0] is buffer and entry[1] == buffer._version:
            out[name] = id(host[name])
    return out


def weights_fingerprint(module: Any) -> int:
    """A ``.data`` swap to different values is not seen; diffusers' LoRA paths do not do that."""
    # Identity + version, not data pointer: offload round trips must not force a rebuild.
    if _stock_traversal(module):
        parts = _stock_fingerprint_parts(_named_modules(module))
        kept = _kept_buffers(module)
        if kept:
            # whole-module offload hands the module new buffer objects at every onload
            parts = [
                (part[0], "kept", kept[part[0]]) if kept.get(part[0]) is not None else part
                for part in parts
            ]
        return hash(tuple(parts))
    parts = []
    for name, param in (*module.named_parameters(), *module.named_buffers()):
        try:
            version = param._version
        except Exception:  # noqa: BLE001 - inference tensors carry no version
            version = -1
        parts.append((name, id(param), version))
    for name, sub in module.named_modules():
        _adapter_parts(name, sub, parts)
    return hash(tuple(parts))


_PROBE_SAMPLES = 64


def _dense_leaves(t: Any, depth: int = 0) -> Iterator[Any]:
    """Yields ``t`` itself, or a torchao subclass's inner tensors (qdata, scales)."""
    flatten = getattr(type(t), "__tensor_flatten__", None)
    if flatten is None or depth > 4:
        yield t
        return
    try:
        names, _ctx = t.__tensor_flatten__()
    except Exception:  # noqa: BLE001 - an opaque subclass: probe the outer tensor
        yield t
        return
    for name in names:
        inner = getattr(t, name, None)
        if inner is not None:
            yield from _dense_leaves(inner, depth + 1)


def weights_probe(module: Any, index_cache: Optional[dict] = None) -> Optional[bytes]:
    """Inference tensors have no version counter, so their bytes are sampled; an edit can go unseen."""
    torch = _torch()
    cache = {} if index_cache is None else index_cache
    by_device: dict = {}
    with torch.no_grad():
        for _name, t in (*module.named_parameters(), *module.named_buffers()):
            if not t.is_inference():
                continue
            for leaf in _dense_leaves(t):
                if not isinstance(leaf, torch.Tensor) or leaf.numel() == 0 or leaf.is_meta:
                    continue
                # bytes, not elements: a gather is not implemented for every weight dtype (fp8, packed fp4)
                flat = _as_bytes(leaf)
                n = flat.numel()
                key = (n, flat.device)
                idx = cache.get(key)
                if idx is None:
                    # integer spacing: a float32 linspace rounds n - 1 up to n past 2**24 bytes and reads past the end
                    k = min(n, _PROBE_SAMPLES)
                    idx = torch.arange(k, device = flat.device) * (n - 1) // max(k - 1, 1)
                    cache[key] = idx
                by_device.setdefault(flat.device, []).append(flat.index_select(0, idx))
    if not by_device:
        return None
    return b"".join(
        torch.cat(chunks).cpu().numpy().tobytes()
        for _dev, chunks in sorted(by_device.items(), key = lambda kv: str(kv[0]))
    )


_LATENT_KEYS = ("hidden_states", "sample", "x", "latents", "img", "latent")


def _latent_arg(args: tuple, kwargs: dict) -> Any:
    torch = _torch()
    for key in _LATENT_KEYS:
        value = kwargs.get(key)
        if isinstance(value, torch.Tensor):
            return value
    # Cosmos 3: ``vision_tokens=[t]``, a new list each call around the same tensor
    vision = kwargs.get("vision_tokens")
    if (
        isinstance(vision, (list, tuple))
        and len(vision) == 1
        and isinstance(vision[0], torch.Tensor)
        and multigpu_all_enabled()
    ):
        return vision[0]
    for value in args:
        if isinstance(value, torch.Tensor):
            return value
    return None


_PLAIN_TYPES = (type(None), bool, int, float, str, bytes)


def _holds_opaque_tensors(obj: Any, depth: int = 0) -> bool:
    """Tensors in non-plain containers: a replica cannot move them, and threads must not share caches."""
    torch = _torch()
    if isinstance(obj, (torch.Tensor, *_PLAIN_TYPES, torch.device, torch.dtype, torch.nn.Module)):
        return False
    if depth < 4 and isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return any(_holds_opaque_tensors(v, depth + 1) for v in obj)
    if depth < 4 and isinstance(obj, list):
        return any(_holds_opaque_tensors(v, depth + 1) for v in obj)
    if depth < 4 and isinstance(obj, dict):
        return any(_holds_opaque_tensors(v, depth + 1) for v in obj.values())
    if isinstance(obj, tuple):
        values: Any = obj
    else:
        try:
            values = vars(obj).values()
        except TypeError:
            return False
    for value in values:
        if isinstance(value, torch.Tensor) or (
            isinstance(value, (list, tuple, dict)) and next(_iter_tensors(value), None) is not None
        ):
            return True
        if (
            depth < 4
            and not isinstance(value, _PLAIN_TYPES)
            and _holds_opaque_tensors(value, depth + 1)
        ):
            return True
    return False


# Prefix-KV cache: "extract" prefills on the primary; "cached" odd branches may use a replica.
_KV_KWARG = "kv_cache"
_KV_MODE_KWARG = "kv_cache_mode"


class _Unmirrorable(Exception):
    pass


def _walk_cache(
    obj: Any,
    move: Optional[Callable[[Any], Any]],
    found: list,
    depth: int = 0,
) -> Any:
    """With ``move`` None it only collects tensors into ``found``."""
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        found.append(obj)
        return move(obj) if move is not None else obj
    if isinstance(obj, (*_PLAIN_TYPES, torch.device, torch.dtype)):
        return obj
    if depth >= 4 or isinstance(obj, torch.nn.Module):
        raise _Unmirrorable(type(obj).__name__)
    if isinstance(obj, list):
        out = [_walk_cache(v, move, found, depth + 1) for v in obj]
        return out if move is not None else obj
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        out_t = tuple(_walk_cache(v, move, found, depth + 1) for v in obj)
        return out_t if move is not None else obj
    if isinstance(obj, dict) and type(obj) is dict:
        out_d = {k: _walk_cache(v, move, found, depth + 1) for k, v in obj.items()}
        return out_d if move is not None else obj
    attrs = getattr(obj, "__dict__", None)
    if type(attrs) is not dict or hasattr(type(obj), "__slots__"):
        raise _Unmirrorable(type(obj).__name__)
    copied = {k: _walk_cache(v, move, found, depth + 1) for k, v in attrs.items()}
    if move is None:
        return obj
    cls = type(obj)
    clone = cls.__new__(cls)  # not object.__new__: a C base (SimpleNamespace) refuses it
    clone.__dict__.update(copied)
    return clone


def _cache_tensors(cache: Any) -> Optional[list]:
    torch = _torch()
    if cache is None or isinstance(cache, (torch.Tensor, list, tuple, dict, *_PLAIN_TYPES)):
        return None
    found: list = []
    try:
        _walk_cache(cache, None, found)
    except _Unmirrorable:
        return None
    return found


def _prefix_kv_mode(kwargs: Any) -> Optional[str]:
    if not isinstance(kwargs, dict) or kwargs.get(_KV_KWARG) is None:
        return None
    mode = kwargs.get(_KV_MODE_KWARG)
    if mode not in ("extract", "cached"):
        return None
    return mode if _cache_tensors(kwargs[_KV_KWARG]) is not None else None


def _is_prefill(kwargs: Any) -> bool:
    """A prefill writes (or returns, FLUX.2) the cache the pipeline reads back: always on the primary."""
    return isinstance(kwargs, dict) and kwargs.get(_KV_MODE_KWARG) == "extract"


def _without_prefix_kv(args: tuple, kwargs: dict) -> tuple:
    if _prefix_kv_mode(kwargs) != "cached":
        return args, kwargs
    return args, {k: v for k, v in kwargs.items() if k != _KV_KWARG}


def _iter_tensors(obj: Any, depth: int = 0) -> Iterator[Any]:
    torch = _torch()
    if isinstance(obj, torch.Tensor):
        yield obj
    elif depth < 4 and isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_tensors(v, depth + 1)
    elif depth < 4 and isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v, depth + 1)


def _to_primary(out: Any, primary: Any) -> Any:
    """The worker's own capture hold is dropped when its job finished, so hold captures off here."""
    from .diffusion_cuda_graph import outside_capture
    with outside_capture():
        return move_to_device(out, primary)


class _ReplicaWorker:
    """Grad, inference, autocast and context variables are per thread, so they are applied per job."""

    def __init__(self, device: Any):
        self.device = device
        self._jobs: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._thread = threading.Thread(
            target = self._loop, name = f"unsloth-cfg-replica-{device}", daemon = True
        )
        # Global capture mode forbids this thread's CUDA allocations while any recording runs, so hold them out.
        from .diffusion_cuda_graph import capture_hold, capture_release

        capture_hold()
        try:
            self._thread.start()
        except BaseException:
            capture_release()
            raise

    def _loop(self) -> None:
        from .diffusion_cuda_graph import capture_release, held_work

        torch = _torch()
        try:
            with held_work():
                if getattr(self.device, "type", None) == "cuda":
                    try:
                        torch.cuda.set_device(self.device)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001 - refused while a capture records: each job binds its device anyway
            pass
        finally:
            capture_release()
        while True:
            job = self._jobs.get()
            if job is None:
                return
            fn, ctx, modes, done = job
            job = None
            try:
                try:
                    with held_work():
                        try:
                            done["result"] = ctx.run(self._run, fn, modes)
                        except BaseException as exc:  # noqa: BLE001 - surfaced on the caller's thread
                            done["error"] = exc
                        fn = ctx = None
                except Exception as exc:  # noqa: BLE001 - refused while a capture records: the job never ran
                    done["error"] = exc
                    fn = ctx = None
            finally:
                capture_release()
                done["event"].set()

    def _run(self, fn: Callable[[], Any], modes: dict) -> Any:
        torch = _torch()
        with contextlib.ExitStack() as stack:
            if modes.get("inference"):
                stack.enter_context(torch.inference_mode())
            stack.enter_context(torch.set_grad_enabled(modes.get("grad", False)))
            autocast_dtype = modes.get("autocast")
            if autocast_dtype is not None:
                stack.enter_context(torch.autocast(device_type = "cuda", dtype = autocast_dtype))
            stack.enter_context(_device_context(self.device))
            return fn()

    def submit(self, fn: Callable[[], Any]) -> dict:
        torch = _torch()
        autocast = None
        try:
            if torch.is_autocast_enabled("cuda"):
                autocast = torch.get_autocast_dtype("cuda")
        except Exception:  # noqa: BLE001 - older torch
            pass
        modes = {
            "inference": torch.is_inference_mode_enabled(),
            "grad": torch.is_grad_enabled(),
            "autocast": autocast,
        }
        done: dict[str, Any] = {"event": threading.Event()}
        from .diffusion_cuda_graph import capture_hold

        capture_hold()
        self._jobs.put((fn, contextvars.copy_context(), modes, done))
        return done

    @staticmethod
    def wait(done: dict) -> Any:
        done["event"].wait()
        if "error" in done:
            raise done["error"]
        return done.get("result")

    def call(self, fn: Callable[[], Any]) -> Any:
        return self.wait(self.submit(fn))

    def close(self) -> None:
        self._jobs.put(None)


def _leaves(
    obj: Any,
    path: tuple = (),
    depth: int = 0,
) -> list[tuple[tuple, Any]]:
    if depth < 4 and isinstance(obj, (tuple, list)) and not hasattr(obj, "_fields"):
        out: list = []
        for i, v in enumerate(obj):
            out.extend(_leaves(v, path + (i,), depth + 1))
        return out or [(path, obj)]
    if depth < 4 and isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out.extend(_leaves(v, path + (k,), depth + 1))
        return out or [(path, obj)]
    return [(path, obj)]


def _rebuild(
    template: Any,
    values: dict,
    path: tuple = (),
    depth: int = 0,
) -> Any:
    if (
        depth < 4
        and isinstance(template, (tuple, list))
        and not hasattr(template, "_fields")
        and len(template)
    ):
        items = [_rebuild(v, values, path + (i,), depth + 1) for i, v in enumerate(template)]
        return type(template)(items) if isinstance(template, tuple) else items
    if depth < 4 and isinstance(template, dict) and template:
        return type(template)(
            (k, _rebuild(v, values, path + (k,), depth + 1)) for k, v in template.items()
        )
    return values[path]


_SMALL_TENSOR_NUMEL = 4096


def _as_bytes(t: Any) -> Any:
    """A one-element ``t.expand(n)`` keeps stride 0 through ``contiguous()``, so copy it.

    The bytes are a plain tensor: a list of GGUF and plain bytes in one ``torch.cat`` raises ``KeyError(None)``."""
    torch = _torch()
    flat = t.reshape(-1).contiguous()
    if flat.numel() and flat.stride(0) != 1:
        flat = flat.clone(memory_format = torch.contiguous_format)
    with torch._C.DisableTorchFunctionSubclass():
        return flat.view(torch.uint8)


def _bitwise_equal(a: Any, b: Any) -> bool:
    torch = _torch()
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a is b:
        return True
    try:
        return bool(torch.equal(_as_bytes(a), _as_bytes(b)))
    except Exception:  # noqa: BLE001 - a layout that cannot be viewed as bytes is never assumed equal
        return False


def _bitwise_equal_all(pairs: Any) -> bool:
    """One host read per device, not one per pair."""
    torch = _torch()
    by_device: dict = {}
    for a, b in pairs:
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return False
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            return False
        if a is b or a.numel() == 0:
            continue
        try:
            if a.device.type == "cpu":
                if not torch.equal(_as_bytes(a), _as_bytes(b)):
                    return False
                continue
            by_device.setdefault(a.device, []).append((_as_bytes(a) == _as_bytes(b)).all())
        except Exception:  # noqa: BLE001 - a layout that cannot be viewed as bytes is never assumed equal
            return False
    try:
        return all(bool(torch.stack(flags).all().item()) for flags in by_device.values())
    except Exception:  # noqa: BLE001 - an unreadable verdict is never assumed equal
        return False


def _unchanged_since_launch(snapshots: list) -> bool:
    """One host sync for all pairs; it waits for the primary branch, which the guidance combine needs anyway."""
    torch = _torch()
    checks = []
    for src, snap in snapshots:
        if src.shape != snap.shape or src.dtype != snap.dtype:
            return False
        if src.numel() == 0:
            continue
        try:
            now = _as_bytes(src.to(snap.device))
            checks.append(
                torch.equal(now, _as_bytes(snap))
                if snap.device.type == "cpu"
                else (now == _as_bytes(snap)).all()
            )
        except Exception:  # noqa: BLE001 - an unverifiable tensor never accepts a prediction
            return False
    if not checks:
        return True
    host = [c for c in checks if isinstance(c, bool)]
    device = [c for c in checks if not isinstance(c, bool)]
    return all(host) and (not device or bool(torch.stack(device).all().item()))


def _same_value(a: Any, b: Any) -> bool:
    if a is b:
        return True
    torch = _torch()
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return False
    try:
        return bool(a == b) and type(a) is type(b)
    except Exception:  # noqa: BLE001 - incomparable objects must be the same object
        return False


# Source-only root hooks write per-call _unsloth_* state; the replica mirrors it before each call.
_STATE_PREFIX = "_unsloth_"
_STATE_TYPES = (bool, int, float, str, type(None))
_STATE_KEEP = frozenset({"_unsloth_replica_compiled"})
_STATE_MARK = "\0" + _STATE_PREFIX


def _may_hold_state(state: dict) -> bool:
    try:
        joined = "\0".join(state)
    except TypeError:
        return True
    return joined.startswith(_STATE_PREFIX) or _STATE_MARK in joined


def _hook_state(pairs: list) -> tuple:
    out = []
    for i, (src, _dst) in enumerate(pairs):
        state = src.__dict__
        if not _may_hold_state(state):
            continue
        for key, value in state.items():
            if key.startswith(_STATE_PREFIX) and isinstance(value, _STATE_TYPES):
                out.append((i, key, value))
    return tuple(out)


def _mirror_hook_state(pairs: list) -> tuple:
    state = _hook_state(pairs)
    wanted: dict = {}
    for i, key, value in state:
        wanted.setdefault(i, {})[key] = value
    for i, (_src, dst) in enumerate(pairs):
        mine = wanted.get(i, {})
        if not mine and not _may_hold_state(dst.__dict__):
            continue
        for key in [
            k
            for k, v in dst.__dict__.items()
            if k.startswith(_STATE_PREFIX)
            and isinstance(v, _STATE_TYPES)
            and k not in mine
            and k not in _STATE_KEEP
        ]:
            del dst.__dict__[key]
        for key, value in mine.items():
            if dst.__dict__.get(key, _DROP) is not value and dst.__dict__.get(key, _DROP) != value:
                dst.__dict__[key] = value
    return state


def _autocast_state(torch: Any) -> tuple:
    try:
        return (
            torch.is_autocast_cache_enabled(),
            *(
                (dev, torch.get_autocast_dtype(dev))
                if torch.is_autocast_enabled(dev)
                else (dev, None)
                for dev in ("cuda", "cpu")
            ),
        )
    except Exception:  # noqa: BLE001 - torch without per-device autocast queries
        return ()


def _call_signature(args: tuple, kwargs: dict) -> tuple:
    """Numbers are keyed by value: 0 / 1 and ``dynamic=False`` compiles stay specialised."""
    torch = _torch()
    sig: list = []
    for path, leaf in _leaves((args, kwargs)):
        if isinstance(leaf, torch.Tensor):
            try:
                stride = tuple(leaf.stride())
                # A step's timestep is a one-value view into the schedule whose offset moves every step.
                single = all(n == 1 or by == 0 for n, by in zip(leaf.shape, stride))
                offset = 0 if single else leaf.storage_offset()
            except Exception:  # noqa: BLE001 - layouts without strides
                stride = offset = None
            sig.append(
                (
                    path,
                    tuple(leaf.shape),
                    stride,
                    offset,
                    leaf.dtype,
                    leaf.device,
                    leaf.requires_grad,
                    leaf.is_inference(),
                )
            )
        elif leaf is None or isinstance(leaf, (bool, str)):
            sig.append((path, leaf))
        elif isinstance(leaf, (int, float)):
            sig.append((path, type(leaf), leaf))
        elif path and path[-1] == _KV_KWARG and (held := _cache_tensors(leaf)) is not None:
            # A new prefix length may compile, so it must not count as warm.
            sig.append((path, type(leaf), tuple((tuple(t.shape), t.dtype) for t in held)))
        else:
            sig.append((path, type(leaf)))
    return (
        tuple(sig),
        torch.is_inference_mode_enabled(),
        torch.is_grad_enabled(),
        _autocast_state(torch),
    )


def _shared_states(pairs: list) -> tuple:
    found: dict = {}
    for pair in pairs:
        for sub in pair:
            for value in _shared_state_values(sub):
                found.setdefault(id(value), value)
    return tuple(found.values())


def _shared_state_key(states: tuple) -> tuple:
    key = []
    for state in states:
        try:
            key.append(state.compile_key())
        except Exception:  # noqa: BLE001 - an unreadable state is never warm
            key.append(object())
    return tuple(key)


def _note_warm(seen: set, sig: tuple) -> None:
    if len(seen) >= 256:
        seen.clear()
    seen.add(sig)


def _background_compile_call() -> bool:
    try:
        from .diffusion_bg_compile import capture_suppressed, eager_forced
    except Exception:  # noqa: BLE001
        return False
    return bool(eager_forced() or capture_suppressed())


def _eager_forced_render() -> bool:
    """A foreground render running eager while its compile is in flight, not the compile thread's replay."""
    try:
        from .diffusion_bg_compile import capture_suppressed, eager_forced
    except Exception:  # noqa: BLE001
        return False
    return bool(eager_forced() and not capture_suppressed())


def _error_text(exc: BaseException) -> str:
    """The message; with the type and the place for an error that does not explain itself (``KeyError(None)``)."""
    text = str(exc).strip()
    if text and isinstance(exc, RuntimeError):
        return text
    name = type(exc).__name__
    text = f"{name}: {text}" if text else name
    trace = exc.__traceback__
    if trace is None:
        return text
    while trace.tb_next is not None:
        trace = trace.tb_next
    code = trace.tb_frame.f_code
    return f"{text} ({os.path.basename(code.co_filename)}:{trace.tb_lineno} in {code.co_name})"


class _NoRoomForCopy(RuntimeError):
    pass


class _LostCopy(NamedTuple):
    card: Any
    asked_mib: int  # 0: it failed for another reason than room
    own_mib: int
    idle_only: bool


class CfgParallelRouter:
    """A predicted odd branch is used only if the real call passes identical tensors and equal plain values."""

    _unsloth_cfg_router_layer = True
    modality = "diffusion"

    def __init__(
        self,
        module: Any,
        *,
        primary: Any,
        secondary: Any,
        replica_factory: Optional[Callable[[], Any]] = None,
        logger: Any = None,
    ):
        torch = _torch()
        self.module_ref = weakref.ref(module)
        self.orig_forward = module.forward
        # FLUX.3's modular denoise step passes only kwargs named in forward's signature: expose the wrapped one.
        try:
            import inspect
            self.__signature__ = inspect.signature(self.orig_forward)
        except (TypeError, ValueError):
            pass
        self.inner: Any = None
        self._pairing = False
        self.had_override = "forward" in module.__dict__
        self.primary = torch.device(primary)
        self.secondary = torch.device(secondary)
        self.logger = logger
        self.replica: Any = None
        self.replica_factory = replica_factory or (lambda: build_replica(module, self.secondary))
        self.worker: Optional[_ReplicaWorker] = None
        self.disabled_reason: Optional[str] = None
        self.dropped = False
        self.util_before_free: Any = None
        self.lost_copy: Optional[_LostCopy] = None
        self.lent = False
        self.short_this_render: Optional[str] = None
        self.prev_latent: Any = None
        self.branch = 0
        self.cfg_seen = False
        self.singles = 0
        self.prefetched: dict[int, tuple[Any, Any]] = {}
        # Tensors the previous step's odd branches read: copied before the next primary branch is queued.
        self.carry: list[Any] = []
        self.next_carry: list[Any] = []
        self.stats = {
            "replica_calls": 0,
            "primary_calls": 0,
            "steps_parallel": 0,
            "replica_build_s": None,
            "replica_rebuilds": 0,
            "predicted_hits": 0,
            "predicted_misses": 0,
            "opaque_primary_calls": 0,
            "pairs_parallel": 0,
            "exclusion_skips": 0,
            "kv_cache_copies": 0,
            "kv_cache_declined": 0,
            "kv_prefill_primary_calls": 0,
            "replica_failures": 0,
            "batch_splits": 0,
            "batch_split_skip": None,
            # Paired rows the cards could not split: each row ran alone on the source.
            "rows_alone_steps": 0,
            "sequence_splits": 0,
            "sequence_split_skip": None,
            # a guidance branch with more tokens than the replica was priced for, run on the source
            "branch_room_skip": None,
            "sequence_split_released": None,
            "replica_at_load": None,
        }
        # why this load's calls are never split by tokens (set once a split failed), else None
        self.sequence_split_off: Optional[str] = None
        self.step_trial = card_trial.StepTrial()
        # Image loads: a picture shares every step, and one card's step is timed after it (time_one_step).
        self.between_pictures = False
        self.timing_owed: Optional[dict] = None
        self.timing = False
        self.timing_step = False
        self.timing_failed = False
        self._split_choice: dict = {}
        # This request's guidance, None if the caller did not say.
        self.expect_single: Optional[bool] = None
        self._split_warm: set = set()
        self.edit_split_off: Optional[str] = None
        self._split_skip_logged: Optional[str] = None
        self._uneven_logged: Optional[tuple] = None
        # The last render ran one call per step, so a batch can split from its first step.
        self.last_render_single = False
        # This call's two rows are two single renders, never one batch of two on one card.
        self.rows_paired = False
        # Source cache id -> (source cache, the tensors it held when copied, the replica's copy).
        self.kv_mirrors: dict[int, tuple[Any, list, Any]] = {}
        self.kv_declined: dict[int, tuple[Any, list]] = {}
        self._opaque_logged = False
        # Set when a long capture refused replica work; until it ends, calls use the source without waiting again.
        self.exclusion_refused = False
        self.template: Optional[tuple[Any, Any, dict]] = None
        self.pending: Optional[dict] = None
        self.b0_leaves: dict = {}
        self.fingerprint: Optional[int] = None
        self.probe: Optional[bytes] = None
        self.probe_index: dict = {}
        self.probed_this_render = False
        self.pairs: list = []
        # Shared per-step states' compile guards join every warm-call signature.
        self.shared_states: tuple = ()
        # A call new to a card may compile, and FX tracing is process-wide up to torch 2.13: run it alone.
        self.warm_primary: set = set()
        self.warm_replica: set = set()
        self._pair_job: Optional[dict] = None
        self.load_cards = 2
        self._pair_sig: Optional[tuple] = None
        # why the denoiser's layers scale activations per call (a split batch would change them), read once
        self._split_scaled: Optional[tuple] = None
        # tokens per call the replica card was priced for at build; a larger split is priced again
        self.admitted_tokens: Optional[int] = None
        self._lend_split_room: Optional[Callable[[], bool]] = None
        self._room_refused: Optional[str] = None

    def describe(self) -> dict[str, Any]:
        return {
            "secondary": str(self.secondary),
            "armed": self.disabled_reason is None,
            "replica_built": self.replica is not None,
            "replica_compiled_submodules": getattr(self.replica, "_unsloth_replica_compiled", None),
            "disabled_reason": self.disabled_reason,
            **self.stats,
        }

    def disable(self, reason: str) -> None:
        if self.disabled_reason is None:
            self.disabled_reason = reason
            if (
                reason.startswith("replica ")
                or "no longer idle" in reason
                or "carries hooks" in reason
            ):
                self.stats["replica_failures"] += 1
                # the load's CFG batching lever takes over after this render (end_cfg_render)
                self.fallback_pending = getattr(self, "fallback", None) is not None
            if self.logger is not None:
                self.logger.warning(
                    "diffusion.multigpu: CFG-parallel disabled (%s); one card from here", reason
                )
            if self.replica is not None:
                media_load_ids.forget_key(self.modality)
        self.drop_replica()
        if (self.dropped or self.stats["replica_failures"]) and self.secondary.type == "cuda":
            # a replica that ran out of memory leaves its blocks cached on the borrowed card
            with contextlib.suppress(Exception):
                self.free_dropped()

    def drop_replica(self) -> None:
        if self.worker is not None:
            self.worker.close()
            self.worker = None
        self._drop_pending()
        if self.replica is not None:
            self.dropped = True
        self.replica = None
        self.kv_mirrors.clear()
        self.kv_declined.clear()
        self.pairs = []
        self.shared_states = ()
        self.warm_primary.clear()
        self.warm_replica.clear()
        self._split_warm.clear()
        self.timing_owed = None
        self.prefetched.clear()
        self.carry = []
        self.next_carry = []
        self.prev_latent = None
        self.template = None
        self.b0_leaves = {}

    def free_dropped(self) -> None:
        from .diffusion_cuda_graph import outside_capture
        with outside_capture(), _device_context(self.secondary):
            if self.dropped:
                gc.collect()  # swapped kernels refer back to their modules
                self.dropped = (
                    sys.exc_info()[1] is not None
                )  # a failed call's frames still hold the copy
            _empty_cache_synced()

    def end_render(self) -> None:
        self.short_this_render = self.util_before_free = None
        self._drop_pending()
        self.prefetched.clear()
        self.kv_mirrors.clear()
        self.kv_declined.clear()
        self.carry = []
        self.next_carry = []
        self.prev_latent = None
        self.template = None
        self.b0_leaves = {}
        self.last_render_single = self.singles >= 1 and not self.cfg_seen
        self.branch = 0
        # no speculative branch before the next render's first odd call
        self.cfg_seen = False
        self.singles = 0
        self.probed_this_render = False
        self.expect_single = None
        self._split_choice.clear()

    def new_trial(self) -> None:
        self.step_trial = card_trial.StepTrial()
        self.timing_owed = None

    def _note_refusal(self, exc: BaseException) -> None:
        from .diffusion_cuda_graph import OutsideWorkRefused
        if isinstance(exc, OutsideWorkRefused):
            self.exclusion_refused = True

    def _refused_this_capture(self) -> bool:
        if not self.exclusion_refused:
            return False
        from .diffusion_cuda_graph import capture_in_progress

        if capture_in_progress():
            self.stats["exclusion_skips"] += 1
            return True
        self.exclusion_refused = False
        return False

    def _signature(self, args: tuple, kwargs: dict) -> tuple:
        """Includes guarded model state: an NVFP4 protect flip recompiles under seen args."""
        return (*_call_signature(args, kwargs), _shared_state_key(self.shared_states))

    def _row_key(self, signature: tuple) -> tuple:
        torch = _torch()
        return (
            signature,
            torch.is_inference_mode_enabled(),
            _autocast_state(torch),
            _shared_state_key(self.shared_states),
        )

    def _primary(self, *args: Any, **kwargs: Any) -> Any:
        inner = self.inner
        return (inner if inner is not None else self.orig_forward)(*args, **kwargs)

    def _arm(self, args: tuple, kwargs: dict) -> None:
        """Arm AdaLN precompute rows for a batch half: the pre-hook armed the whole batch."""
        module = self.module_ref()
        if module is not None and "_unsloth_adaln" in module.__dict__:
            from .diffusion_adaln_precompute import arm_call
            arm_call(module, args, kwargs)

    def _primary_noting(self, sig: Optional[tuple], args: tuple, kwargs: dict) -> Any:
        sig = self._signature(args, kwargs) if sig is None else sig
        job = self._pair_job
        if sig not in self.warm_primary and job is not None:
            job["event"].wait()  # may compile: not while the replica runs
        out = self._primary(*args, **kwargs)
        _note_warm(self.warm_primary, sig)
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._pairing:
            self.stats["primary_calls"] += 1
            return self._primary_noting(self._pair_sig, args, kwargs)
        if self.disabled_reason is not None or _background_compile_call():
            # Disabled, forced-eager or compile-replay calls stay on the source card.
            if self.rows_paired and (self.disabled_reason is not None or _eager_forced_render()):
                kept = (self.prev_latent, self.branch)
                out = self._rows_one_by_one(_latent_arg(args, kwargs), args, kwargs)
                if self.disabled_reason is None:
                    self.prev_latent, self.branch = kept
                if out is not None:
                    return out
            self.stats["primary_calls"] += 1
            return self._primary(*args, **kwargs)
        latent = _latent_arg(args, kwargs)
        sig = None
        if latent is not None and self.prev_latent is not None and latent is self.prev_latent:
            self.branch += 1
        else:
            if self.branch == 0 and self.prev_latent is not None:
                self.singles += 1
                if self.singles >= 3:
                    self.cfg_seen = False
            self.branch = 0
            self.prev_latent = latent
            self.prefetched.clear()
            self.carry, self.next_carry = self.next_carry, []
            if self.replica is not None and self.disabled_reason is None:
                self._drop_if_stale()
            self._drop_pending()
            self.b0_leaves = dict(_leaves((args, kwargs)))
            self._room_refused = None
            if self.cfg_seen and self.replica is not None and self.disabled_reason is None:
                self._room_refused = self._split_room_refusal(self.module_ref(), latent)
                if self._room_refused is None:
                    # Copy inputs before queuing the primary; a later copy serialises the branches.
                    self._prefetch(args, kwargs)
                    sig = self._signature(args, kwargs)
                    self._launch_prediction(latent, sig)
        if (
            self.branch == 0
            and not self.cfg_seen
            and (self.singles >= 1 or self._single_render() or self.rows_paired)
            and self.disabled_reason is None
        ):
            out = self._batch_split(latent, args, kwargs)
            if out is None and self.rows_paired:
                out = self._rows_one_by_one(latent, args, kwargs)
            if out is None:
                out = self._sequence_split(latent, args, kwargs)
            if out is not None:
                return out
        prefill = self.branch % 2 == 1 and _is_prefill(kwargs)
        if (
            self.branch % 2 == 1
            and self.disabled_reason is None
            and not prefill
            and _holds_opaque_tensors(_without_prefix_kv(args, kwargs))
        ):
            self._drop_pending()
            self.template = None
            self.stats["opaque_primary_calls"] += 1
            if not self._opaque_logged and self.logger is not None:
                self._opaque_logged = True
                self.logger.info(
                    "diffusion.multigpu: a guidance branch carries tensors inside an object the replica cannot copy;"
                    " that branch stays on %s",
                    self.primary,
                )
        elif self.branch % 2 == 1 and self.disabled_reason is None:
            self.singles = 0
            if self.replica is None:
                self.cfg_seen = True
                self._build_replica(latent)
                if self.branch == 1 and not prefill:
                    self._record_template(args, kwargs, latent)
            elif prefill:
                self._drop_pending()
                self.template = None
            elif self.cfg_seen and self._room_refused is not None:
                self.stats["branch_room_skip"] = self._room_refused
            elif self.cfg_seen and self._refused_this_capture():
                # this step's prefetch or prediction was refused: the branch runs on the source
                self._drop_pending()
            elif self.cfg_seen:
                if self.branch == 1:
                    self._record_template(args, kwargs, latent)
                try:
                    out = self._take_prediction(args, kwargs) if self.branch == 1 else None
                    if out is None:
                        out = self._run_replica(args, kwargs)
                    self.stats["replica_calls"] += 1
                    if self.branch == 1:
                        self.stats["steps_parallel"] += 1
                    return out
                except _KVMirrorDeclined:
                    self._drop_pending()
                except Exception as exc:  # noqa: BLE001 - this branch is recomputed on the primary below
                    self._note_refusal(exc)
                    self.disable(f"replica call failed: {type(exc).__name__}: {exc}")
            self.cfg_seen = True
        if prefill:
            self.stats["kv_prefill_primary_calls"] += 1
        self.stats["primary_calls"] += 1
        return self._primary_noting(sig, args, kwargs)

    def _batch_split(self, latent: Any, args: tuple, kwargs: dict) -> Any:
        """Run an even batch's halves on both cards at once; None means the caller runs it whole."""
        torch = _torch()
        module = self.module_ref()
        allowed, joins_all = _batch_split_kwargs(module)
        if allowed is None or _batch_split_disabled() or _thread_compiling():
            return None
        if getattr(module, "_compiled_call_impl", None) is not None:
            return self._skip_split("denoiser is compiled whole")
        n = latent.shape[0] if isinstance(latent, torch.Tensor) and latent.dim() >= 1 else 0
        if n < 2 or n % 2:
            return None
        if args:
            return self._skip_split("positional inputs")
        extra = sorted(
            k for k, v in kwargs.items() if k not in allowed and v is not None and v is not False
        )
        if extra:
            return self._skip_split(f"unknown inputs {extra}")
        if kwargs.get("joint_attention_kwargs") or (joins_all and kwargs.get("attention_kwargs")):
            return self._skip_split("attention kwargs")
        if self._split_scaled is None:
            from .diffusion_cfg_batch import per_call_scaled
            self._split_scaled = (per_call_scaled(module),)
        if self._split_scaled[0] is not None:
            # each half would take its own activation amax (dynamic NVFP4): not the one-card computation
            return self._skip_split(f"per-call activation scaling ({self._split_scaled[0]})")
        if self.replica is not None:
            room = self._split_room_refusal(
                module, latent, lend_for_pair = self.rows_paired and n == 2
            )
            if room is not None:
                return self._skip_split(room)
        try:
            (a0, k0), (a1, k1) = [
                (_split_batch(args, n, h), _split_batch(kwargs, n, h)) for h in (0, 1)
            ]
        except TypeError as exc:
            return self._skip_split(f"unsplittable input ({exc})")

        # the denoiser's root hooks already wrap the whole batch, so run_pair need not refuse them
        def first_half() -> Any:
            self._arm(a0, k0)
            return self._primary_noting(None, a0, k0)

        res = self.run_pair(first_half, a1, k1, inside_call = True)
        if res is None:
            self._skip_split(f"pair not run ({self.disabled_reason or 'replica unavailable'})")
            self._arm(args, kwargs)  # the caller runs the whole batch: its rows, not a half's
        # run_pair forgets the step: keep this latent so the next call is read as a new step
        self.prev_latent = latent
        self.branch = 0
        if res is None:
            return None
        first, second = res
        if second is None:
            self._arm(a1, k1)
            second = self._primary(*a1, **k1)
        if joins_all:
            try:
                joined = _join_outputs(first, second)
            except TypeError as exc:
                return self._skip_split(f"unjoinable output ({exc})")
        else:
            joined = None
        self.stats["primary_calls"] += 1
        self.stats["batch_splits"] += 1
        return joined if joins_all else _join_batch(first, second)

    def _rows_one_by_one(self, latent: Any, args: tuple, kwargs: dict) -> Any:
        """Run each row alone on the source, so each image stays its one-card render; None means run it whole."""
        torch = _torch()
        n = latent.shape[0] if isinstance(latent, torch.Tensor) and latent.dim() >= 1 else 0
        if n != 2 or _thread_compiling():
            return None
        try:
            halves = [(_split_batch(args, n, h), _split_batch(kwargs, n, h)) for h in (0, 1)]
        except TypeError:
            return None
        outs = []
        for a, k in halves:
            self._arm(a, k)
            outs.append(self._primary(*a, **k))
        _allowed, joins_all = _batch_split_kwargs(self.module_ref())
        try:
            joined = _join_outputs(*outs) if joins_all else _join_batch(*outs)
        except TypeError:
            return None
        self.prev_latent = latent
        self.branch = 0
        self.stats["primary_calls"] += 1
        self.stats["rows_alone_steps"] += 1
        return joined

    def _single_render(self) -> bool:
        return self.last_render_single if self.expect_single is None else self.expect_single

    def note_single_branch(self) -> None:
        self.singles = max(1, self.singles)

    def rows_pair_refusal(
        self,
        *,
        own_split: bool = False,
        tokens: Optional[int] = None,
    ) -> Optional[str]:
        module = self.module_ref()
        if module is None:
            return "denoiser gone"
        if self.disabled_reason is not None:
            return f"CFG-parallel disabled ({self.disabled_reason})"
        allowed, _joins_all = _batch_split_kwargs(module)
        if allowed is None and not own_split:
            return f"{type(module).__name__} has no batch split"
        if _batch_split_disabled():
            return f"{BATCH_SPLIT_ENV}=0"
        hooked = _root_hook_refusal(module) if own_split else None
        if hooked is not None:
            return hooked
        if getattr(module, "_compiled_call_impl", None) is not None:
            return "denoiser is compiled whole"
        if self._split_scaled is None:
            from .diffusion_cfg_batch import per_call_scaled
            self._split_scaled = (per_call_scaled(module),)
        if self._split_scaled[0] is not None:
            return f"per-call activation scaling ({self._split_scaled[0]})"
        flow_map = getattr(module, "target_timestep_embedder", None) is not None or bool(
            getattr(getattr(module, "config", None), "flow_map", False)
        )
        if module.__dict__.get("_unsloth_cond_live") and not flow_map:
            return "the conditioning cache keeps calls whole"
        if self.replica is None:
            hooked = _hooks_present(module)
            if hooked is not None:
                return f"denoiser carries hooks ({hooked})"
            need = replica_need_mib(module, tokens)
            if self.dropped:
                with contextlib.suppress(Exception):
                    if getattr(self, "automatic_idle_only", False):
                        self.util_before_free = self._other_work_pct()
                    self.free_dropped()
            free, total = self._secondary_free_total_mib()
            if free is not None and need + _replica_reserve_mib(free, total) > free:
                return f"replica needs {need} MiB, {free} MiB free on {self.secondary}"
        elif tokens:
            return self._split_room_refusal(module, None, tokens = tokens)
        return None

    def _skip_split(self, reason: str) -> None:
        self.stats["batch_split_skip"] = reason
        return None

    def _sequence_split(self, latent: Any, args: tuple, kwargs: dict) -> Any:
        """Split one image's tokens across both cards; None means the caller runs the step whole on the source."""
        from . import diffusion_sequence_parallel as sp

        module = self.module_ref()
        if module is None:
            return None
        if self.sequence_split_off is not None:
            self.stats["sequence_split_skip"] = self.sequence_split_off
            return None
        args, kwargs = sp.keyword_call(module, args, kwargs)
        why = sp.refusal(module, sp.call_tokens(module, latent, kwargs))
        if why is None and (args or _holds_opaque_tensors((args, kwargs))):
            why = "positional or opaque inputs"
        if why is None:
            why = sp.call_refusal(module, kwargs)
        edit = why is None and sp.tail_call(module, kwargs)
        if edit and self.edit_split_off is not None:
            why = self.edit_split_off
        if edit and self.replica is None and not self.lent:
            why = "an edit split needs the replica built"
        if why is None:
            why = sp.pair_refusal(self.primary, self.secondary, type(module).__name__)
        if why is None:
            if self._split_scaled is None:
                from .diffusion_cfg_batch import per_call_scaled
                self._split_scaled = (per_call_scaled(module),)
            if self._split_scaled[0] is not None:
                why = f"per-call activation scaling ({self._split_scaled[0]})"
        if why is not None:
            self.stats["sequence_split_skip"] = why
            if why != self._split_skip_logged and self.logger is not None:
                self._split_skip_logged = why
                self.logger.info(
                    "diffusion.multigpu: single-branch steps run whole on %s, %s idle (no token split: %s)",
                    self.primary,
                    self.secondary,
                    why,
                )
            return None
        self._drop_pending()
        self.template = None
        size, work = None, 0
        if sp.mode() != "force" and card_trial.applies(self.primary):
            rows = 1 if latent is None else int(latent.shape[0])
            work = rows * (sp.call_tokens(module, latent, kwargs) or 1)
            size = (card_trial.near(work), rows, edit)
            wins = self.step_trial.wins(size)
            if self.between_pictures:
                # one picture, one way: cards round differently
                wins = self._split_choice.setdefault(size, wins)
            if wins is False:
                return self._whole_step(size, work, latent, kwargs)
        if self.replica is None and self.disabled_reason is None:
            self._build_replica(latent)
        if self.replica is None or self.worker is None or self.disabled_reason is not None:
            self.stats["sequence_split_skip"] = f"replica unavailable ({self.disabled_reason})"
            self.prev_latent = latent
            self.branch = 0
            return None
        room = self._split_room_refusal(module, latent)
        if (
            room is not None
            and self._lend_split_room is not None
            and not edit
            and not self.rows_paired
            and latent.shape[0] == 1
        ):
            # Only after all the other split checks passed. Never spend the card's reserve.
            if self._lend_split_room():
                room = self._split_room_refusal(module, latent)
        if room is not None:
            self.stats["sequence_split_skip"] = room
            if room != self._split_skip_logged and self.logger is not None:
                self._split_skip_logged = room
                self.logger.info(
                    "diffusion.multigpu: this step runs whole on %s (no token split: %s)",
                    self.primary,
                    room,
                )
            self.prev_latent = latent
            self.branch = 0
            return None
        if size is not None and not (self.between_pictures or self.step_trial.share_next(size)):
            return self._whole_step(size, work, latent, kwargs)
        begin = 0.0 if size is None else card_trial.finished(self.primary)
        try:
            r_kwargs = self._shared_inputs(kwargs)
        except Exception as exc:  # noqa: BLE001 - e.g. no room on the replica card: this step runs whole
            if edit:
                self._edit_split_failed(exc)
                return None
            self.disable(f"replica input copy failed: {type(exc).__name__}: {exc}")
            return None
        try:
            out = self._shared_step(module, kwargs, r_kwargs)
        except Exception as exc:  # noqa: BLE001 - the step reruns whole on the source; no later step splits
            from .diffusion_batched import is_oom_error

            if edit:
                self._edit_split_failed(exc)
                self.prev_latent = latent
                self.branch = 0
                return None
            cause = exc.__cause__ if isinstance(exc, sp.SequenceParallelError) else None
            shown = cause if cause is not None else exc
            media_load_ids.forget_key(self.modality)
            self.sequence_split_off = f"a split call failed ({type(shown).__name__}: {shown})"[:300]
            self.stats["sequence_split_skip"] = self.sequence_split_off
            if is_oom_error(exc):
                # out of memory on either card: free the replica's copy too, so the rerun has its memory
                self.stats["replica_failures"] += 1
                self.drop_replica()
                with contextlib.suppress(Exception):
                    from .diffusion_cuda_graph import outside_capture
                    self.free_dropped()
                    if self.primary.type == "cuda":
                        with outside_capture(), _device_context(self.primary):
                            _empty_cache_synced()
            if self.logger is not None:
                self.logger.warning(
                    "diffusion.multigpu: sequence-parallel step failed (%s); this load runs its single calls on %s",
                    exc,
                    self.primary,
                )
            self.prev_latent = latent
            self.branch = 0
            return None
        if size is not None:
            self._time_split(size, work, card_trial.finished(self.primary) - begin, kwargs)
        # a new step's latent is told apart by identity: keep this one
        self.prev_latent = latent
        self.branch = 0
        self.stats["primary_calls"] += 1
        self.stats["replica_calls"] += 1
        self.stats["steps_parallel"] += 1
        self.stats["sequence_splits"] += 1
        uneven = sp.uneven_tail(module, kwargs) if edit else None
        if uneven is not None:
            self.stats["uneven_reference_splits"] = self.stats.get("uneven_reference_splits", 0) + 1
            if uneven != self._uneven_logged and self.logger is not None:
                self._uneven_logged = uneven
                self.logger.info(
                    "diffusion.multigpu: edit steps split by tokens over %s + %s with unequal reference halves "
                    "(%d + %d of %d reference tokens)",
                    self.primary,
                    self.secondary,
                    uneven[0],
                    uneven[1],
                    sum(uneven),
                )
        return out

    def _whole_step(self, size: tuple, work: int, latent: Any, kwargs: dict) -> Any:
        """One card's step where two could share it: timed until this size has a time, then only run."""
        trial = self.step_trial
        sig = self._signature((), kwargs)
        # a first call of these shapes also compiles: no time to compare with
        timed = trial.whole_s(size) is None and sig in self.warm_primary
        begin = card_trial.finished(self.primary) if timed else 0.0
        out = self._primary_noting(sig, (), kwargs)
        if timed:
            trial.note_whole(size, card_trial.finished(self.primary) - begin, work)
        self.stats["sequence_split_skip"] = trial.refusal(size) or "one card's step is timed first"
        self.prev_latent = latent
        self.branch = 0
        self.stats["primary_calls"] += 1
        return out

    def _shared_inputs(self, kwargs: dict) -> dict:
        self.prefetched.clear()
        _mirror_hook_state(self.pairs)
        try:
            return self._to_replica(kwargs)
        finally:
            self.next_carry = []
            self.prefetched.clear()

    def _shared_step(self, module: Any, kwargs: dict, r_kwargs: dict) -> Any:
        from . import diffusion_sequence_parallel as sp
        return sp.run(
            module,
            self.replica,
            self.worker.submit,
            _ReplicaWorker.wait,
            primary_forward = self.orig_forward,
            args = (),
            kwargs = kwargs,
            replica_args = (),
            replica_kwargs = r_kwargs,
            devices = (self.primary, self.secondary),
        )

    def time_one_step(self, stopped: Callable[[], bool]) -> bool:
        """One step of a waiting size both ways, on idle cards (diffusion_card_trial.time_when_idle). The caller holds
        the render lock. False: ``stopped``, so it waits for the next idle time."""
        owed, module = self.timing_owed, self.module_ref()
        if owed is None or module is None or self.replica is None or self.worker is None:
            self.timing_owed = None
            return True
        torch = _torch()
        size, work, kwargs = owed["size"], owed["work"], owed["kwargs"]
        sig = self._signature((), kwargs)

        def whole() -> None:
            self._arm((), kwargs)
            self._primary_noting(sig, (), kwargs)

        def shared() -> None:
            self._shared_step(module, kwargs, self._shared_inputs(kwargs))

        # one card's first call of these shapes warms it up
        steps = [whole] * (1 if sig in self.warm_primary else 2) + [shared]
        seconds = []
        with (
            torch.inference_mode(owed["inference"]),
            torch.no_grad(),
            _device_context(self.primary),
        ):
            for step in steps:
                if stopped():
                    return False
                begin = card_trial.finished(self.primary)
                step()
                seconds.append(card_trial.finished(self.primary) - begin)
        self.timing_owed = None
        self.step_trial.note_both(size, seconds[-2], seconds[-1], work)
        if self.logger is not None:
            self.logger.info(
                "diffusion.multigpu: single-branch steps of %s tokens run on %s (%s, timed after the picture)",
                work,
                "both cards" if self.step_trial.wins(size) else self.primary,
                self.step_trial.speeds(size),
            )
        return True

    def _time_split(self, size: tuple, work: int, seconds: float, kwargs: dict) -> None:
        trial, known = self.step_trial, self.step_trial.wins(size)
        if self.between_pictures and trial.whole_s(size) is None:
            self._split_warm.add(size)
            if self.timing_owed is None:
                inference = _torch().is_inference_mode_enabled()
                self.timing_owed = dict(size = size, work = work, kwargs = kwargs, inference = inference)
            return
        if size not in self._split_warm:
            # the first shared step of a size warms the other card up
            self._split_warm.add(size)
            return
        trial.note_shared(size, seconds, work)
        if trial.wins(size) != known and self.logger is not None:
            self.logger.info(
                "diffusion.multigpu: single-branch steps of %s tokens run on %s (%s)",
                work,
                "both cards" if trial.wins(size) else self.primary,
                trial.speeds(size),
            )

    def _split_room_refusal(
        self,
        module: Any,
        latent: Any,
        *,
        lend_for_pair: bool = False,
        tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Why the replica can't take this share, or None. Calls bigger than at build are priced: a CUDA OOM can stick."""
        if module is None:
            return None
        tokens = tokens or latent_tokens(module, latent)
        admitted = self.admitted_tokens
        if not tokens or (admitted is not None and int(tokens) <= int(admitted)):
            return None
        free, total = self._secondary_free_total_mib()
        if free is None:
            if self._lend_split_room is not None:
                return "cannot confirm room on the replica card"
            return None
        need = replica_activation_mib(module, int(tokens)) + max(
            0, replica_working_mib(module) - _REPLICA_BASE_RESERVE_MIB
        )
        reserve = _replica_reserve_mib(free, total)
        if need + reserve <= free:
            return None
        if lend_for_pair and self._lend_split_room is not None and self._lend_split_room():
            return self._split_room_refusal(module, latent)
        return (
            f"a {tokens}-token call needs {need} MiB and a {reserve} MiB reserve on {self.secondary}, "
            f"{free} MiB free beside the replica (built for {admitted} tokens)"
        )

    def _edit_split_failed(self, exc: BaseException) -> None:
        from . import diffusion_sequence_parallel as sp
        from .diffusion_batched import is_oom_error

        cause = exc.__cause__ if isinstance(exc, sp.SequenceParallelError) else None
        shown = cause if cause is not None else exc
        media_load_ids.forget_key(self.modality)
        self.edit_split_off = f"an edit split failed ({type(shown).__name__}: {shown})"[:300]
        self.stats["sequence_split_skip"] = self.edit_split_off
        if is_oom_error(exc):
            with contextlib.suppress(Exception):
                from .diffusion_cuda_graph import outside_capture
                for card in (self.secondary, self.primary):
                    if card.type == "cuda":
                        with outside_capture(), _device_context(card):
                            _empty_cache_synced()
        if self.logger is not None:
            self.logger.warning(
                "diffusion.multigpu: an edit split failed (%s); this load's edits run whole on %s",
                exc,
                self.primary,
            )

    def run_pair(
        self,
        primary_call: Callable[[], Any],
        args: tuple,
        kwargs: dict,
        *,
        inside_call: bool = False,
        signatures: Optional[tuple] = None,
    ) -> Optional[tuple]:
        """None: run both halves on the source. A None second result: the replica failed, so rerun that half."""
        if self.disabled_reason is not None or _background_compile_call():
            return None
        module = self.module_ref()
        if module is None or _holds_opaque_tensors((args, kwargs)):
            return None
        if not inside_call and _root_hooks(module):
            hooked = _root_hook_refusal(module)
            if hooked is not None or _first_forward_hook_ids(module) & set(_root_hooks(module)):
                return self._skip_split(hooked or "the first step arms the kernels on one card")
            from .diffusion_dynamic_text import around_calls

            with around_calls(module):
                return self.run_pair(
                    primary_call, args, kwargs, inside_call = True, signatures = signatures
                )
        self._drop_pending()
        self.template = None
        self.prev_latent = None
        self.branch = 0
        if self.replica is not None:
            self._drop_if_stale()
        if self.replica is None and self.disabled_reason is None:
            self._build_replica(_latent_arg(args, kwargs))
        if self.replica is None or self.worker is None or self.disabled_reason is not None:
            return None
        if self._refused_this_capture():
            return None
        self.prefetched.clear()
        hook_state = _mirror_hook_state(self.pairs)
        sig = self._signature(args, kwargs) if signatures is None else self._row_key(signatures[1])
        try:
            r_args = self._to_replica(args)
            r_kwargs = self._to_replica(kwargs)
        except _KVMirrorDeclined:
            return None
        except Exception as exc:  # noqa: BLE001
            self.disable(f"replica input copy failed: {type(exc).__name__}: {exc}")
            return None
        finally:
            self.next_carry = []
            self.prefetched.clear()
        job = self.worker.submit(_replica_call(self.replica, r_args, r_kwargs))
        if sig not in self.warm_replica:
            job["event"].wait()  # may compile: the primary half waits
        self._pairing = True
        self._pair_sig = None if signatures is None else self._row_key(signatures[0])
        self._pair_job = job
        try:
            first = primary_call()
        except BaseException:
            with contextlib.suppress(BaseException):
                _ReplicaWorker.wait(job)
            raise
        finally:
            self._pairing = False
            self._pair_job = self._pair_sig = None
        try:
            second = _ReplicaWorker.wait(job)
            if _hook_state(self.pairs) != hook_state:
                # source hook state moved during the first half: rerun
                _mirror_hook_state(self.pairs)
                second = self.worker.call(_replica_call(self.replica, r_args, r_kwargs))
            second = _to_primary(second, self.primary)
        except Exception as exc:  # noqa: BLE001
            self.disable(f"replica call failed: {type(exc).__name__}: {exc}")
            return first, None
        _note_warm(self.warm_replica, sig)
        self.stats["replica_calls"] += 1
        self.stats["steps_parallel"] += 1
        self.stats["pairs_parallel"] += 1
        return first, second

    def _record_template(self, args: tuple, kwargs: dict, latent: Any) -> None:
        torch = _torch()
        b0_by_id = {id(v): p for p, v in self.b0_leaves.items() if isinstance(v, torch.Tensor)}
        kinds: dict = {}
        for path, leaf in _leaves((args, kwargs)):
            if isinstance(leaf, torch.Tensor):
                if leaf is latent:
                    kinds[path] = ("latent",)
                elif id(leaf) in b0_by_id and self.b0_leaves.get(b0_by_id[id(leaf)]) is leaf:
                    kinds[path] = ("b0", b0_by_id[id(leaf)])
                elif (
                    isinstance(self.b0_leaves.get(path), torch.Tensor)
                    and leaf.numel() <= _SMALL_TENSOR_NUMEL
                    and _bitwise_equal(leaf, self.b0_leaves[path])
                ):
                    kinds[path] = ("b0eq", path)
                else:
                    kinds[path] = ("const", leaf)
            else:
                kinds[path] = ("value", leaf)
        self.template = ((args, kwargs), kinds)

    def _predict(self, latent: Any) -> Optional[tuple]:
        if self.template is None or latent is None:
            return None
        structure, kinds = self.template
        values: dict = {}
        for path, kind in kinds.items():
            if kind[0] == "latent":
                values[path] = latent
            elif kind[0] in ("b0", "b0eq"):
                if kind[1] not in self.b0_leaves:
                    return None
                values[path] = self.b0_leaves[kind[1]]
            else:
                values[path] = kind[1]
        try:
            return _rebuild(structure, values)
        except KeyError:
            return None

    def _launch_prediction(self, latent: Any, sig: tuple) -> None:
        if self._refused_this_capture():
            return
        predicted = self._predict(latent)
        if predicted is None or self.worker is None:
            return
        p_args, p_kwargs = predicted
        if _is_prefill(p_kwargs):
            return
        if (
            sig not in self.warm_primary
            or self._signature(p_args, p_kwargs) not in self.warm_replica
        ):
            return  # a side may compile: the odd branch runs unpredicted, after the primary one
        try:
            r_args = self._to_replica(p_args)
            r_kwargs = self._to_replica(p_kwargs)
        except Exception as exc:  # noqa: BLE001 - no prediction this step; the branch runs unpredicted
            self._note_refusal(exc)
            return
        torch = _torch()
        # Bitwise-compared snapshots catch in-place edits; version counters miss inference tensors.
        snapshots = []
        for (_path, src), (_rpath, used) in zip(
            _leaves((p_args, p_kwargs)), _leaves((r_args, r_kwargs))
        ):
            if isinstance(src, torch.Tensor):
                snapshots.append((src, used.clone() if used is src else used))
        replica = self.replica
        _structure, kinds = self.template
        hook_state = _mirror_hook_state(self.pairs)
        self.pending = {
            "hook_state": hook_state,
            "leaves": _leaves((p_args, p_kwargs)),
            "by_value": {path for path, kind in kinds.items() if kind[0] == "b0eq"},
            "snapshots": snapshots,
            "job": self.worker.submit(_replica_call(replica, r_args, r_kwargs)),
        }

    def _take_prediction(self, args: tuple, kwargs: dict) -> Any:
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        # Only once the replica has launched its step: a check copies from the source card, and PyTorch then makes
        # everything launched later on the replica's card wait for the source card's queue.
        pending["job"]["event"].wait()
        actual = _leaves((args, kwargs))
        predicted = pending["leaves"]
        by_value = pending["by_value"]
        # Host-side checks first, then every by-value tensor pair under one device read.
        ok = (
            len(actual) == len(predicted)
            and all(
                pa == pp and (pa in by_value or _same_value(va, vp))
                for (pa, va), (pp, vp) in zip(actual, predicted)
            )
            and _bitwise_equal_all(
                (va, vp) for (pa, va), (_pp, vp) in zip(actual, predicted) if pa in by_value
            )
        )
        # the source's root hooks have now run for this call: the replica must have seen the same state
        ok = ok and _hook_state(self.pairs) == pending["hook_state"]
        ok = ok and _unchanged_since_launch(pending["snapshots"])
        try:
            out = _ReplicaWorker.wait(pending["job"])
        except Exception:
            if ok:
                raise
            out = None
        if not ok:
            self.stats["predicted_misses"] += 1
            self.prefetched.clear()
            return None
        self.stats["predicted_hits"] += 1
        return _to_primary(out, self.primary)

    def _drop_pending(self) -> None:
        pending, self.pending = self.pending, None
        if pending is not None:
            with contextlib.suppress(Exception):
                _ReplicaWorker.wait(pending["job"])
            self.stats["predicted_misses"] += 1

    def _drop_if_stale(self) -> None:
        module = self.module_ref()
        if module is None:
            return
        try:
            current = weights_fingerprint(module)
        except Exception as exc:  # noqa: BLE001 - unverifiable weights: never risk a stale replica
            self.disable(f"cannot fingerprint the denoiser: {_error_text(exc)}")
            return
        if current == self.fingerprint and not self.probed_this_render:
            from .diffusion_cuda_graph import OutsideWorkRefused, outside_capture
            try:
                with outside_capture():
                    probe = weights_probe(module, self.probe_index)
            except OutsideWorkRefused:
                probe = self.probe  # another pipeline is recording: re-read on the next step
            except Exception as exc:  # noqa: BLE001 - unverifiable weights: never risk a stale replica
                self.disable(f"cannot probe the denoiser weights: {_error_text(exc)}")
                return
            else:
                self.probed_this_render = True
            if probe != self.probe:
                current = None
        if current != self.fingerprint:
            if self.logger is not None:
                self.logger.info(
                    "diffusion.multigpu: denoiser weights changed; rebuilding the CFG-parallel replica"
                )
            self.stats["replica_rebuilds"] += 1
            if _paged_call(module) is not None and self.stats["replica_rebuilds"] > 2:
                self.disable("whole-module offload changes the denoiser's weights between renders")
                return
            self.drop_replica()
            # other weights, another LoRA: other step times
            self.new_trial()
            return
        # A step cache may be installed on the source after the build; the copy would then run uncached.
        hooked = _hooks_present(module)
        if hooked is not None:
            self.disable(f"denoiser gained hooks after the replica was built ({hooked})")

    def build_at_load(self, tokens: Optional[int]) -> Optional[str]:
        """None when built, else why not; a failed build leaves the router armed for the lazy build."""
        from . import diffusion_sequence_parallel as sp

        module = self.module_ref()
        if module is None:
            return "denoiser gone"
        if self.disabled_reason is not None:
            return f"CFG-parallel disabled ({self.disabled_reason})"
        if self.replica is not None:
            return "replica already built"
        torch = _torch()
        with torch.no_grad():
            why = sp.refusal(module, tokens)
        if why is None:
            why = sp.pair_refusal(self.primary, self.secondary, type(module).__name__)
        if why is None:
            from .diffusion_cfg_batch import per_call_scaled
            scaled = per_call_scaled(module)
            if scaled is not None:
                why = f"per-call activation scaling ({scaled})"
        if why is None:
            why = self._build_replica(None, at_load = True)
        if why is not None:
            return why
        self.probed_this_render = False
        self.last_render_single = True
        return None

    def _other_work_pct(self) -> Any:
        util, self.util_before_free = self.util_before_free, None
        if util is None:
            card = self.secondary.index
            util = _settled_util_pct(
                card, _smi_util_pct(card), int(getattr(self, "own_mib", 0) or 0)
            )
        return util

    def _build_replica(
        self,
        latent: Any = None,
        *,
        at_load: bool = False,
    ) -> Optional[str]:
        module = self.module_ref()
        if module is None:
            return "denoiser gone"
        if self.short_this_render is not None:
            return self.short_this_render
        from .diffusion_cuda_graph import OutsideWorkRefused, outside_capture

        t0 = time.perf_counter()
        hooked, asked_mib = None, 0
        try:
            hooked = _hooks_present(module)
            if hooked is not None:
                raise RuntimeError(f"denoiser carries hooks ({hooked})")
            tokens = latent_tokens(module, latent)
            asked_mib = need_mib = replica_need_mib(module, tokens)
            automatic = getattr(self, "automatic_idle_only", False)
            # Read utilization before our own work, the freeing below included: that itself reads as busy.
            own_mib = int(getattr(self, "own_mib", 0) or 0)
            util = self._other_work_pct() if automatic else None
            if self.dropped:
                self.free_dropped()
            free, total = self._secondary_free_total_mib()
            if automatic:
                probe = DeviceProbe(
                    ordinal = self.secondary.index,
                    name = "",
                    total_mib = total,
                    free_mib = free,
                    util_pct = util,
                )
                if self.lent and _idle_card(dataclasses.replace(probe, util_pct = None), own_mib):
                    settled = _settled_util_pct(self.secondary.index, util, max(1, own_mib))
                    util, probe = settled, dataclasses.replace(probe, util_pct = settled)
                if not _idle_card(probe, own_mib):
                    raise _NoRoomForCopy(
                        f"{self.secondary} is no longer idle ({free} of {total} MiB free, {util}% busy)"
                    )
            reserve = _replica_reserve_mib(free, total)
            encode = 0
            if getattr(self, "encoder_card", False):
                ref = getattr(self, "pipe_ref", None)
                encode = beside_encoder_extra_mib(ref() if ref else None, module, need_mib, reserve)
            asked_mib = need_mib + encode
            if free is not None and need_mib + encode + reserve > free:
                beside = f" and {encode} MiB more for the next encode beside it" if encode else ""
                raise _NoRoomForCopy(
                    f"replica needs {need_mib} MiB{beside}, {free} MiB free on {self.secondary}"
                )
            if at_load:
                with outside_capture(), _device_context(self.primary):
                    _run_first_forward_hooks(module)
            self.fingerprint = weights_fingerprint(module)
            # Copying weights to the replica card is CUDA work another pipeline's capture prohibits.
            with outside_capture(), _device_context(self.secondary):
                _empty_cache_synced()
                before = _card_mib(self.secondary)
                self.probe = weights_probe(module, self.probe_index)
                self.dropped = True  # half built, it holds memory as well
                self.replica = self.replica_factory()
                self.stats["replica_card_mib"] = {
                    "before": before,
                    "after": _card_mib(self.secondary),
                }
            self.probed_this_render = True
            self.admitted_tokens = int(tokens or _replica_tokens(module))
            self.pairs = list(zip(module.modules(), self.replica.modules()))
            self.shared_states = _shared_states(self.pairs)
            self.worker = _ReplicaWorker(self.secondary)
            weakref.finalize(self, self.worker.close)
            self.lent = self.dropped = False
            self.stats["replica_build_s"] = round(time.perf_counter() - t0, 3)
            if self.logger is not None:
                self.logger.info(
                    "diffusion.multigpu: CFG-parallel replica on %s built in %.2fs (allocated / reserved / free MiB "
                    "there: %s before, %s after)",
                    self.secondary,
                    time.perf_counter() - t0,
                    self.stats["replica_card_mib"]["before"],
                    self.stats["replica_card_mib"]["after"],
                )
        except Exception as exc:  # noqa: BLE001
            self.replica = None
            # A refused build's capture is still recording: no allocator call may run now.
            if at_load:
                self.drop_replica()
            if not isinstance(exc, OutsideWorkRefused):
                with contextlib.suppress(Exception):
                    with outside_capture():
                        _empty_cache_synced()
            if at_load:
                if self.logger is not None:
                    self.logger.info(
                        "diffusion.multigpu: replica not built at load (%s); the first split step builds it",
                        _error_text(exc),
                    )
                return f"replica not built at load: {_error_text(exc)}"
            if self.lent and isinstance(exc, _NoRoomForCopy):
                self.short_this_render = f"replica unavailable: {exc}"
                if self.logger is not None:
                    self.logger.info(
                        "diffusion.multigpu: one card for this request (%s); the next one asks again",
                        exc,
                    )
                return self.short_this_render
            if hooked is None:
                from .diffusion_batched import is_oom_error
                no_room = isinstance(exc, _NoRoomForCopy) or is_oom_error(exc)
                self.lost_copy = _LostCopy(
                    self.secondary,
                    max(1, asked_mib) if no_room else 0,
                    int(getattr(self, "own_mib", 0) or 0),
                    bool(getattr(self, "automatic_idle_only", False)),
                )
            why = f"replica unavailable: {_error_text(exc)}"
            self.disable(why)
            return why
        return None

    def _prefetch(self, args: tuple, kwargs: dict) -> None:
        from .diffusion_cuda_graph import outside_capture
        if self._refused_this_capture():
            return
        try:
            with outside_capture():
                for tensor in (*_iter_tensors((args, kwargs)), *self.carry):
                    if tensor.device == self.secondary or id(tensor) in self.prefetched:
                        continue
                    self.prefetched[id(tensor)] = (tensor, tensor.to(self.secondary))
        except Exception as exc:  # noqa: BLE001 - only an optimisation: no prefetch, the call copies its inputs itself
            self.prefetched.clear()
            self._note_refusal(exc)

    def _to_replica(self, obj: Any) -> Any:
        torch = _torch()

        def one(tensor: Any) -> Any:
            if tensor is not self.prev_latent and not any(tensor is t for t in self.next_carry):
                self.next_carry.append(tensor)
            if tensor.device == self.secondary:
                return tensor
            hit = self.prefetched.get(id(tensor))
            if hit is not None and hit[0] is tensor:
                return hit[1]
            copied = tensor.to(self.secondary)
            self.prefetched[id(tensor)] = (tensor, copied)
            return copied

        def walk(value: Any, depth: int = 0) -> Any:
            if isinstance(value, torch.Tensor):
                return one(value)
            if depth == 0 and isinstance(value, dict) and _prefix_kv_mode(value) == "cached":
                return type(value)(
                    (k, self._kv_mirror(v) if k == _KV_KWARG else walk(v, depth + 1))
                    for k, v in value.items()
                )
            if depth < 4 and isinstance(value, tuple) and not hasattr(value, "_fields"):
                return tuple(walk(v, depth + 1) for v in value)
            if depth < 4 and isinstance(value, list):
                return [walk(v, depth + 1) for v in value]
            if depth < 4 and isinstance(value, dict):
                return type(value)((k, walk(v, depth + 1)) for k, v in value.items())
            return value

        from .diffusion_cuda_graph import outside_capture

        with outside_capture():
            return walk(obj)

    def _kv_mirror(self, cache: Any) -> Any:
        held = _cache_tensors(cache) or []
        entry = self.kv_mirrors.get(id(cache))
        if (
            entry is not None
            and entry[0] is cache
            and len(entry[1]) == len(held)
            and all(a is b for a, b in zip(entry[1], held))
        ):
            return entry[2]
        declined = self.kv_declined.get(id(cache))
        if (
            declined is not None
            and declined[0] is cache
            and len(declined[1]) == len(held)
            and all(a is b for a, b in zip(declined[1], held))
        ):
            raise _KVMirrorDeclined("prefix cache does not fit on the replica card")
        need = sum(t.numel() * t.element_size() for t in held)
        free, total = self._secondary_free_total_mib()
        if free is not None and need + (_replica_reserve_mib(free, total) << 20) > free * (1 << 20):
            self.kv_declined[id(cache)] = (cache, held)
            self.stats["kv_cache_declined"] += 1
            if self.logger is not None:
                self.logger.info(
                    "diffusion.multigpu: prefix KV cache (%d MiB) does not fit on %s (%d MiB free);"
                    " its guidance branch stays on %s this render",
                    need >> 20,
                    self.secondary,
                    free,
                    self.primary,
                )
            raise _KVMirrorDeclined("prefix cache does not fit on the replica card")
        secondary = self.secondary
        mirror = _walk_cache(cache, lambda t: t if t.device == secondary else t.to(secondary), [])
        while len(self.kv_mirrors) >= 4:
            self.kv_mirrors.pop(next(iter(self.kv_mirrors)))
        self.kv_mirrors[id(cache)] = (cache, held, mirror)
        self.stats["kv_cache_copies"] += 1
        return mirror

    def _secondary_free_total_mib(self) -> tuple[Optional[int], Optional[int]]:
        return _reusable_free_total_mib(self.secondary)

    def _run_replica(self, args: tuple, kwargs: dict) -> Any:
        # Unpredicted: inputs copied after the primary; in-place edits make the copy stale.
        self.prefetched.clear()
        _mirror_hook_state(self.pairs)
        sig = self._signature(args, kwargs)
        r_args = self._to_replica(args)
        r_kwargs = self._to_replica(kwargs)
        replica = self.replica
        out = self.worker.call(_replica_call(replica, r_args, r_kwargs))
        _note_warm(self.warm_replica, sig)
        return _to_primary(out, self.primary)


class _KVMirrorDeclined(RuntimeError):
    """A prefix-KV cache too large for the replica card's free memory: the branch runs on the primary."""


def _replica_call(replica: Any, args: tuple, kwargs: dict) -> Callable[[], Any]:
    return lambda: replica(*args, **kwargs)


# U-Net kwargs a batch split may carry; any other tensor-bearing one keeps the call whole on the source.
_UNET_SPLIT_KWARGS = frozenset(
    {
        "encoder_hidden_states",
        "timestep_cond",
        "added_cond_kwargs",
        "cross_attention_kwargs",
        "down_block_additional_residuals",
        "mid_block_additional_residual",
        "return_dict",
    }
)


def _unet_cfg_parallel_disabled() -> bool:
    return (os.environ.get(UNET_CFG_PARALLEL_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _split_batch(
    value: Any,
    n: int,
    half: int,
    depth: int = 0,
) -> Any:
    """Halve tensors of leading size n on dim 0, share the rest; TypeError on an object it cannot see into."""
    torch = _torch()
    if isinstance(value, torch.Tensor):
        if value.dim() >= 1 and value.shape[0] == n:
            b = n // 2
            return value[:b] if half == 0 else value[b:]
        return value
    if value is None or isinstance(value, _PLAIN_TYPES):
        return value
    if depth > 4:
        raise TypeError("nested too deep")
    if isinstance(value, dict):
        return {k: _split_batch(v, n, half, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_split_batch(v, n, half, depth + 1) for v in value)
    raise TypeError(f"cannot split {type(value).__name__}")


def _join_batch(a: Any, b: Any) -> Any:
    torch = _torch()
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.cat([a, b.to(a.device)], dim = 0)
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a:
        return (_join_batch(a[0], b[0]),) + tuple(a[1:])
    sample_a, sample_b = getattr(a, "sample", None), getattr(b, "sample", None)
    if isinstance(sample_a, torch.Tensor) and isinstance(sample_b, torch.Tensor):
        return type(a)(sample = torch.cat([sample_a, sample_b.to(sample_a.device)], dim = 0))
    raise TypeError(f"unexpected U-Net output {type(a).__name__}")


class UnetCfgParallelRouter(CfgParallelRouter):
    """Split a U-Net's even batch (CFG is one 2B call) across cards; UNSLOTH_DIFFUSION_CFG_PARALLEL_UNET=0 disables."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        torch = _torch()
        module = self.module_ref()
        if (
            self._pairing
            or self.disabled_reason is not None
            or _background_compile_call()
            or _thread_compiling()
            # compiled whole after the router was installed: its graph owns the call
            or getattr(module, "_compiled_call_impl", None) is not None
        ):
            self.stats["primary_calls"] += 1
            return self._primary(*args, **kwargs)
        sample = kwargs.get("sample", args[0] if args else None)
        n = sample.shape[0] if isinstance(sample, torch.Tensor) and sample.dim() >= 1 else 0
        halves = None
        if (
            n >= 2
            and n % 2 == 0
            and set(k for k in kwargs if k not in ("sample", "timestep")) <= _UNET_SPLIT_KWARGS
        ):
            try:
                halves = [(_split_batch(args, n, h), _split_batch(kwargs, n, h)) for h in (0, 1)]
            except TypeError:
                halves = None
        if halves is None:
            self.stats["primary_calls"] += 1
            return self._primary(*args, **kwargs)
        (a0, k0), (a1, k1) = halves
        self.stats["primary_calls"] += 1
        res = self.run_pair(lambda: self._primary_noting(None, a0, k0), a1, k1)
        if res is None:
            return self._primary(*args, **kwargs)
        first, second = res
        if second is None:
            second = self._primary(*a1, **k1)
        return _join_batch(first, second)


# Listed inputs must be per-sample on dim 0; unbatched ids lead with the token count.
_DIT_BATCH_SPLIT_KWARGS = {
    "FluxTransformer2DModel": frozenset(
        {
            "hidden_states",
            "encoder_hidden_states",
            "pooled_projections",
            "timestep",
            "img_ids",
            "txt_ids",
            "guidance",
            "joint_attention_kwargs",
            "return_dict",
        }
    ),
    "Flux2Transformer2DModel": frozenset(
        {
            "hidden_states",
            "encoder_hidden_states",
            "timestep",
            "img_ids",
            "txt_ids",
            "guidance",
            "joint_attention_kwargs",
            "return_dict",
        }
    ),
    # FLUX.3 ids are [S, 4] and shared; conditioning cache inputs are unlisted, so such a call stays whole.
    "Flux3Transformer2DModel": frozenset(
        {
            "hidden_states",
            "encoder_hidden_states",
            "timestep",
            "target_timestep",
            "img_ids",
            "txt_ids",
            "image_cond_hidden_states",
            "image_cond_ids",
            "attention_kwargs",
            "return_dict",
        }
    ),
    "Lumina2Transformer2DModel": frozenset(
        {
            "hidden_states",
            "timestep",
            "encoder_hidden_states",
            "encoder_attention_mask",
            "return_dict",
        }
    ),
}
# Every tensor input is per sample on dim 0 or unbatched; LTX-2 returns (video, audio), both joined.
_DIT_BATCH_SPLIT_KWARGS_ALL = {
    "LTX2VideoTransformer3DModel": frozenset(
        {
            "hidden_states",
            "audio_hidden_states",
            "encoder_hidden_states",
            "audio_encoder_hidden_states",
            "timestep",
            "audio_timestep",
            "sigma",
            "audio_sigma",
            "encoder_attention_mask",
            "audio_encoder_attention_mask",
            "num_frames",
            "height",
            "width",
            "fps",
            "audio_num_frames",
            "video_coords",
            "audio_coords",
            "isolate_modalities",
            "use_cross_timestep",
            "attention_kwargs",
            "return_dict",
        }
    ),
    "ChromaTransformer2DModel": frozenset(
        {
            "hidden_states",
            "encoder_hidden_states",
            "timestep",
            "img_ids",
            "txt_ids",
            "attention_mask",
            "joint_attention_kwargs",
            "return_dict",
        }
    ),
    "QwenImageTransformer2DModel": frozenset(
        {
            "hidden_states",
            "encoder_hidden_states",
            "encoder_hidden_states_mask",
            "timestep",
            "img_shapes",
            "guidance",
            "attention_kwargs",
            "return_dict",
        }
    ),
    "HunyuanImageTransformer2DModel": frozenset(
        {
            "hidden_states",
            "timestep",
            "timestep_r",
            "encoder_hidden_states",
            "encoder_attention_mask",
            "encoder_hidden_states_2",
            "encoder_attention_mask_2",
            "guidance",
            "attention_kwargs",
            "return_dict",
        }
    ),
    "Krea2Transformer2DModel": frozenset(
        {
            "hidden_states",
            "encoder_hidden_states",
            "timestep",
            "position_ids",
            "encoder_attention_mask",
            "attention_kwargs",
            "return_dict",
        }
    ),
}
BATCH_SPLIT_ENV = "UNSLOTH_DIFFUSION_BATCH_SPLIT"


def _batch_split_kwargs(module: Any) -> tuple[Optional[frozenset], bool]:
    """(inputs a batch split may carry, or None; whether every output tensor is joined)"""
    name = type(module).__name__ if module is not None else None
    allowed = _DIT_BATCH_SPLIT_KWARGS.get(name)
    if allowed is not None:
        return allowed, False
    if name in _DIT_BATCH_SPLIT_KWARGS_ALL and multigpu_all_enabled():
        return _DIT_BATCH_SPLIT_KWARGS_ALL[name], True
    return None, False


def _join_outputs(
    a: Any,
    b: Any,
    depth: int = 0,
) -> Any:
    torch = _torch()
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.cat([a, b.to(a.device)], dim = 0)
    if (
        depth < 4
        and isinstance(a, (tuple, list))
        and isinstance(b, (tuple, list))
        and len(a) == len(b)
    ):
        joined = [_join_outputs(x, y, depth + 1) for x, y in zip(a, b)]
        return tuple(joined) if isinstance(a, tuple) else joined
    if depth < 4 and isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return type(a)(**{k: _join_outputs(a[k], b[k], depth + 1) for k in a})
    if a is None and b is None:
        return None
    sample_a, sample_b = getattr(a, "sample", None), getattr(b, "sample", None)
    if isinstance(sample_a, torch.Tensor) and isinstance(sample_b, torch.Tensor):
        return type(a)(sample = torch.cat([sample_a, sample_b.to(sample_a.device)], dim = 0))
    raise TypeError(f"unexpected denoiser output {type(a).__name__}")


def _batch_split_disabled() -> bool:
    return (os.environ.get(BATCH_SPLIT_ENV) or "").strip().lower() in ("0", "off", "false", "no")


# 0 keeps one FLUX.3 image per call.
FLUX3_ROWS_PAIRS_ENV = "UNSLOTH_DIFFUSION_FLUX3_ROWS_PAIRS"


# 0 disables pairing of concurrent FLUX.2 Klein requests.
FLUX2_PAIRS_ENV = "UNSLOTH_DIFFUSION_FLUX2_REQUEST_PAIRS"
_FLUX2_PAIR_TAG = "flux2 pair"


def flux2_pair_key(prompt_key: Any) -> tuple:
    return (_FLUX2_PAIR_TAG, prompt_key)


def is_flux2_pair_key(prompt_key: Any) -> bool:
    return (
        isinstance(prompt_key, tuple) and len(prompt_key) == 2 and prompt_key[0] == _FLUX2_PAIR_TAG
    )


def flux2_rows_pair_refusal(
    pipe: Any,
    width: Any = None,
    height: Any = None,
) -> Optional[str]:
    if (os.environ.get(FLUX2_PAIRS_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return f"{FLUX2_PAIRS_ENV}=0"
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return "pipeline cannot be tracked"
    if router is None:
        return "CFG-parallel not armed"
    if router.load_cards != 2:
        return f"{router.load_cards} cards: pairs are measured on two"
    tokens = None
    if width and height:
        from .diffusion_memory import _DIT_PIXELS_PER_TOKEN
        tokens = (int(width) // _DIT_PIXELS_PER_TOKEN) * (int(height) // _DIT_PIXELS_PER_TOKEN)
    return router.rows_pair_refusal(tokens = tokens)


def flux3_rows_pair_refusal(pipe: Any) -> Optional[str]:
    if (os.environ.get(FLUX3_ROWS_PAIRS_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return f"{FLUX3_ROWS_PAIRS_ENV}=0"
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return "pipeline cannot be tracked"
    if router is None:
        return "CFG-parallel not armed"
    return router.rows_pair_refusal()


# "0": one image per call on two cards (the token split).
ZIMAGE_ROWS_PAIRS_ENV = "UNSLOTH_DIFFUSION_ZIMAGE_ROWS_PAIRS"


def zimage_rows_pair_refusal(
    pipe: Any,
    width: Any = None,
    height: Any = None,
) -> Optional[str]:
    if (os.environ.get(ZIMAGE_ROWS_PAIRS_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return f"{ZIMAGE_ROWS_PAIRS_ENV}=0"
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return "pipeline cannot be tracked"
    if router is None:
        return "CFG-parallel not armed"
    from .diffusion_memory import _DIT_PIXELS_PER_TOKEN
    from .diffusion_zimage_cfg_split import rows_pair_refusal

    why = rows_pair_refusal(pipe)
    if why is not None:
        return why
    tokens = None
    if width and height:
        tokens = (int(width) // _DIT_PIXELS_PER_TOKEN) * (int(height) // _DIT_PIXELS_PER_TOKEN)
    return router.rows_pair_refusal(own_split = True, tokens = tokens)


# "0" restricts the loan back to square 1536 / 2048 canvases.
FLUX3_SPLIT_TE_LOAN_ASPECT_ENV = "UNSLOTH_FLUX3_SPLIT_TE_LOAN_ASPECT"
_FLUX3_SPLIT_LOAN_MIN_PIXELS = 1024 * 1024


def _flux3_split_loan_canvas_ok(width: Any, height: Any) -> bool:
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        return False
    raw = (os.environ.get(FLUX3_SPLIT_TE_LOAN_ASPECT_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return height in (1536, 2048) and height == width
    return width * height > _FLUX3_SPLIT_LOAN_MIN_PIXELS


@contextlib.contextmanager
def flux3_split_room(pipe: Any, steps: int, kwargs: dict):
    """A large Klein call may borrow the replica card's idle encoder space until this call ends."""
    if (
        os.environ.get("UNSLOTH_FLUX3_SPLIT_TE_LOAN", "1") == "0"
        or steps < 8
        or not _flux3_split_loan_canvas_ok(kwargs.get("width"), kwargs.get("height"))
        or kwargs.get("image") is not None
        or not pipe.is_distilled
        or getattr(pipe, "_unsloth_cuda_graphs", None)
        or getattr(pipe, "_unsloth_loras", None)
    ):
        yield
        return
    router = _CFG_ROUTERS.get(pipe)
    if router is None or router.replica is None or router._lend_split_room:
        yield
        return
    if router.rows_paired and os.environ.get("UNSLOTH_FLUX3_PAIR_TE_LOAN") != "1":
        yield
        return

    from . import diffusion_vae_oom as recovery
    from .diffusion_sequence_parallel import _card_identity
    from .diffusion_te_truncate import _find_stack

    card = router.secondary
    try:
        t4 = all(_card_identity(dev) == ("Tesla T4", (7, 5)) for dev in (router.primary, card))
    except Exception:  # noqa: BLE001
        t4 = False
    if not t4:
        yield
        return
    session = recovery.DecodeSession(pipe.vae, card, logger = router.logger)

    tried = False

    def lend() -> bool:
        nonlocal tried
        if tried:
            return False
        tried = True
        encoder = pipe.text_encoder
        if encoder is None or recovery._hooked(encoder):
            return False
        stack = _find_stack(encoder)
        if stack is None or len(stack[1]) < 16:
            return False
        # About 3 GiB for half the 32 live decoder layers. Leave embeddings and the boundary in place.
        layers = list(stack[1])[:16]
        if any(recovery._placement(layer, card) != "plain" for layer in layers):
            return False
        host = recovery._host_free_mib()
        mib = (sum(recovery._nbytes(layer) for layer in layers) + (1 << 20) - 1) >> 20
        if host is None or host < mib + recovery.HOST_MARGIN_MIB:
            return False
        for i, layer in enumerate(layers):
            change = session._component_change(f"text_encoder.layer.{i}", layer)
            if not session.apply(lambda layer = layer: recovery._to_host(layer), change):
                session.restore()
                return False
        if router.logger is not None:
            router.logger.info(
                "diffusion.multigpu: lent %d MiB of text layers for the Klein split", mib
            )
        return True

    router._lend_split_room = lend
    try:
        yield
    finally:
        router._lend_split_room = None
        session.restore()


@contextlib.contextmanager
def _flux2_encodes_alone(pipe: Any):
    """Prompts encoded in one batch round differently: encode each alone so its seed repeats the single render."""
    encode = getattr(pipe, "encode_prompt", None)
    if not type(pipe).__name__.startswith("Flux2Klein") or not callable(encode):
        yield
        return

    @functools.wraps(encode)
    def encode_prompt(*args: Any, **kwargs: Any) -> Any:
        prompts = kwargs.get("prompt")
        if type(prompts) is not list or len(prompts) < 2 or kwargs.get("prompt_embeds") is not None:
            return encode(*args, **kwargs)
        rows = [encode(*args, **{**kwargs, "prompt": prompt}) for prompt in prompts]
        return tuple(_torch().cat(parts) for parts in zip(*rows))

    had_own = "encode_prompt" in pipe.__dict__
    pipe.encode_prompt = encode_prompt
    try:
        yield
    finally:
        if had_own:
            pipe.encode_prompt = encode
        else:
            del pipe.encode_prompt


@contextlib.contextmanager
def flux3_rows_pair_render(pipe: Any, paired: bool):
    """paired: the call's two rows are two single renders, run one per card or one by one on the source."""
    try:
        router = _CFG_ROUTERS.get(pipe) if (paired and pipe is not None) else None
    except TypeError:
        router = None
    if router is None:
        yield
        return
    from .diffusion_zimage_cfg_split import _sliced_decode

    router.rows_paired = True
    try:
        with _flux2_encodes_alone(pipe), _sliced_decode(getattr(pipe, "vae", None)):
            yield
    finally:
        router.rows_paired = False


_CFG_ROUTERS: "weakref.WeakKeyDictionary[Any, CfgParallelRouter]" = weakref.WeakKeyDictionary()
_LOST_COPIES: "weakref.WeakKeyDictionary[Any, _LostCopy]" = weakref.WeakKeyDictionary()
_CFG_DECLINES: "weakref.WeakKeyDictionary[Any, str]" = weakref.WeakKeyDictionary()


def _cfg_denoiser(pipe: Any) -> Any:
    denoiser = getattr(pipe, "transformer", None)
    if denoiser is not None:
        return denoiser
    unet = getattr(pipe, "unet", None)
    if (
        unet is not None
        and type(unet).__name__ == "UNet2DConditionModel"
        and not _unet_cfg_parallel_disabled()
    ):
        if _batch_coupled_processors(unet):
            return None  # PAG-style processors chunk the batch themselves: a dim-0 split would mix their thirds
        return unet
    return None


def _batch_coupled_processors(unet: Any) -> bool:
    try:
        processors = getattr(unet, "attn_processors", None) or {}
        return any("PAG" in type(p).__name__ for p in processors.values())
    except Exception:  # noqa: BLE001 - unreadable: treat as coupled
        return True


def cfg_parallel_decline(
    pipe: Any, *, offload_policy: str, selection: Optional[MultiGpuSelection]
) -> Optional[str]:
    if selection is None:
        return "one card selected"
    mode = cfg_parallel_mode()
    if mode == "off":
        return f"{CFG_PARALLEL_ENV}=0"
    from .diffusion_layer_split_plan import is_layer_split

    if is_layer_split(pipe):
        return "denoiser is split across cards (layer split)"
    # Automatic placement borrows only an idle card of the same model, unless forced.
    if selection.automatic and mode != "force" and automatic_cfg_parallel_off():
        return f"automatic GPU placement (select several cards or set {CFG_PARALLEL_ENV}=force)"
    from .diffusion_bg_compile import load_time_enabled as bg_compile_enabled

    if bg_compile_enabled():
        # its replays call the denoiser, which would enter the router and race a render's branch state
        return "background compile replays through the denoiser (UNSLOTH_DIFFUSION_BG_COMPILE)"
    denoiser = _cfg_denoiser(pipe)
    torch = _torch()
    if not isinstance(denoiser, torch.nn.Module):
        if (
            isinstance(getattr(pipe, "unet", None), torch.nn.Module)
            and _unet_cfg_parallel_disabled()
        ):
            return f"U-Net CFG-parallel off ({UNET_CFG_PARALLEL_ENV}=0)"
        return "no DiT denoiser (a U-Net batches its guidance branches)"
    from .diffusion_layer_split import is_layer_split

    if is_layer_split(denoiser):
        return "denoiser is split across cards (layer split)"
    if getattr(denoiser, "_unsloth_tp2", None) is not None:
        return "denoiser is tensor parallel across cards"
    # A group or streaming plan is fine only when it left the denoiser itself resident, without offload hooks.
    paged = offload_policy == "model" and paged_replica_planned(pipe)
    if offload_policy in ("model", "sequential") and not paged:
        return f"denoiser is offloaded ({offload_policy})"
    hooked = _hooks_present(denoiser, paged = True) if paged else _hooks_present(denoiser)
    if hooked is not None:
        return f"denoiser is offloaded or hooked ({offload_policy}: {hooked})"
    if getattr(pipe, "transformer_2", None) is not None:
        return "two-expert denoiser"
    if getattr(denoiser, "_compiled_call_impl", None) is not None:
        return "denoiser is compiled whole"
    device = _execution_device(denoiser)
    if device is None or device.type != "cuda":
        return "denoiser is not on a CUDA card"
    return None


def _resident_graph(module: Any) -> Any:
    slot = module.__dict__.get("forward")
    try:
        from .diffusion_cuda_graph import GraphedCompiledCall, GraphedForward
    except Exception:  # noqa: BLE001
        return None
    if (
        type(slot) is GraphedForward
        and slot.placement is None
        and not isinstance(slot, GraphedCompiledCall)
    ):
        return slot
    return None


def _token_split_clause(denoiser: Any) -> str:
    try:
        from . import diffusion_sequence_parallel as sp

        if sp.mode() == "off" or sp.read_plan(type(denoiser)) is None:
            return ""
        if sp.mode() == "force":
            return ", or a single-branch step splits by tokens (forced)"
        return f", or a single-branch step of {sp.min_tokens(denoiser)} tokens or more splits by tokens"
    except Exception:  # noqa: BLE001 - log text only
        return ""


def install_cfg_parallel(
    pipe: Any,
    *,
    offload_policy: str,
    logger: Any = None,
    modality: str = "diffusion",
) -> Optional[str]:
    """Arm CFG-parallel; the replica is built lazily. Returns the decline reason or None."""
    selection = current_selection()
    reason = cfg_parallel_decline(pipe, offload_policy = offload_policy, selection = selection)
    if reason is None:
        denoiser = _cfg_denoiser(pipe)
        primary = _execution_device(denoiser)
        probes = probe_devices((selection.primary, *selection.secondaries))
        same = [
            o
            for o in selection.secondaries
            if probes.get(o) is not None
            and probes.get(primary.index) is not None
            and probes[o].name == probes[primary.index].name
        ]
        candidates = same if cfg_parallel_mode() != "force" else list(selection.secondaries)
        if cfg_parallel_mode() == "force":
            # force pairs different card models; a weaker card must still run the replica's weights
            names = tuple(n for n in DENOISER_ATTRS if getattr(pipe, n, None) is denoiser) or (
                "transformer",
            )
            candidates = [
                o
                for o in candidates
                if placement_refusal(pipe, names, int(selection.primary), int(o)) is None
            ]
        automatic = selection.automatic and cfg_parallel_mode() != "force"
        auto_reason = None
        try:
            placed = dict(((_PLACEMENTS.get(pipe) or {}).get("placement") or {}).items())
        except TypeError:
            placed = {}
        # Text encoders may share the replica's card; the VAE decode companions may not.
        occupied = {str(d) for n, d in placed.items() if not _replica_shares_component(n)} - {
            str(primary)
        }
        shared = [
            n for n, d in placed.items() if _replica_shares_component(n) and str(d) != str(primary)
        ]
        own = {
            int(str(placed[n]).rpartition(":")[2]): 0
            for n in shared
            if str(placed[n]).startswith("cuda:") and str(placed[n]).rpartition(":")[2].isdigit()
        }
        own.update(_own_mib_on_cards(pipe, shared))
        if automatic:
            for o, mib in own.items():
                probe = probes.get(o)
                if probe is not None:
                    settled = _settled_util_pct(o, probe.util_pct, max(1, int(mib)))
                    if settled != probe.util_pct:
                        probes[o] = dataclasses.replace(probe, util_pct = settled)
        if automatic:
            need = replica_need_mib(denoiser)
            beside = {o: beside_encoder_extra_mib(pipe, denoiser, need) for o in own}
            pick, auto_reason = automatic_partner(
                probes.get(primary.index) or DeviceProbe(primary.index, "", None, None),
                # a card holding the split's decode components cannot take the replica
                [
                    probes[o]
                    for o in selection.secondaries
                    if probes.get(o) is not None
                    and probes[o].free_mib is not None
                    and f"cuda:{o}" not in occupied
                ],
                need,
                own_mib = own,
                pending_mib = {o: mib for o, mib in beside.items() if mib},
            )
            candidates = [o for o in candidates if _idle_card(probes.get(o), own.get(o, 0))]
            if pick is not None:
                candidates = [pick]
        if occupied:
            candidates = [o for o in candidates if f"cuda:{o}" not in occupied]
        if not candidates and occupied:
            reason = f"the only replica card ({', '.join(sorted(occupied))}) holds the split's components"
        elif not candidates and automatic and same:
            reason = (
                f"automatic GPU placement: no idle card for a replica ({auto_reason}; idle = at most "
                f"{idle_used_limit_mib()} MiB in use and {idle_util_limit_pct():g}% busy; "
                f"select several cards or set {CFG_PARALLEL_ENV}=force)"
            )
        elif not candidates:
            reason = "secondary card is a different model (bit-identity needs the same kernels)"
        else:
            need_mib = replica_need_mib(denoiser, activations = automatic)

            def extra(o: int) -> int:
                # beside this load's text encoders: room for their next encode too
                if o not in own or probes.get(o) is None:
                    return 0
                return beside_encoder_extra_mib(
                    pipe,
                    denoiser,
                    need_mib,
                    _replica_reserve_mib(probes[o].free_mib, probes[o].total_mib),
                )

            def usable(o: int) -> int:
                if probes.get(o) is None:
                    return -1
                free_o = probes[o].free_mib
                if free_o is None:
                    return -1
                return int(free_o) - _replica_reserve_mib(free_o, probes[o].total_mib) - extra(o)

            # a card holding nothing of this load first; one beside its encoders only when no other fits
            fitting = [
                o
                for o in candidates
                if probes.get(o) is not None
                and probes[o].free_mib is not None
                and need_mib
                + extra(o)
                + _replica_reserve_mib(probes[o].free_mib, probes[o].total_mib)
                <= probes[o].free_mib
            ]
            best = max(fitting or candidates, key = lambda o: (0 if o in own else 1, usable(o)))
            free = probes[best].free_mib
            if (
                free is not None
                and need_mib + extra(best) + _replica_reserve_mib(free, probes[best].total_mib)
                > free
            ):
                encode = (
                    f" and {extra(best)} MiB more for the next encode of the text encoder beside it"
                    if extra(best)
                    else ""
                )
                reason = f"replica needs {need_mib} MiB{encode}, {free} MiB free on cuda:{best}"
            else:
                graph = _resident_graph(denoiser)
                if graph is not None:
                    del denoiser.__dict__["forward"]
                router_cls = (
                    UnetCfgParallelRouter
                    if denoiser is not getattr(pipe, "transformer", None)
                    else CfgParallelRouter
                )
                router = router_cls(
                    denoiser, primary = primary, secondary = f"cuda:{best}", logger = logger
                )
                router.inner = graph
                router.modality = modality
                paged = graph is None and paged_replica_planned(pipe)
                if paged:
                    router.orig_forward = denoiser.__dict__["_old_forward"]
                router.automatic_idle_only = automatic
                router.load_cards = 1 + len(selection.secondaries)
                # this load's own encoders must not count as another process's use at the build's idle check
                router.own_mib = int(own.get(best, 0))
                router.encoder_card = best in own
                router.pipe_ref = weakref.ref(pipe) if _weakrefable(pipe) else None
                try:
                    _CFG_ROUTERS[pipe] = router
                    _LOST_COPIES.pop(pipe, None)
                except TypeError:
                    if graph is not None:
                        denoiser.__dict__["forward"] = graph
                    return "pipeline cannot be tracked (not weak-referenceable)"
                if paged:
                    denoiser.__dict__["_old_forward"] = _PagedCall(router)
                else:
                    denoiser.forward = router
                denoiser._unsloth_cfg_router = router
                if logger is not None:
                    logger.info(
                        "diffusion.multigpu: CFG-parallel armed (replica on cuda:%s when guidance runs two branches or"
                        " an even batch splits%s%s)",
                        best,
                        _token_split_clause(denoiser),
                        "; U-Net batch split" if router_cls is UnetCfgParallelRouter else "",
                    )
                return None
    if selection is not None:
        with contextlib.suppress(TypeError):
            _CFG_DECLINES[pipe] = reason
        if logger is not None:
            logger.info("diffusion.multigpu: CFG-parallel not armed (%s)", reason)
    return reason


# 0 = keep the lazy build inside the first render
REPLICA_AT_LOAD_ENV = "UNSLOTH_DIFFUSION_REPLICA_AT_LOAD"


def replica_at_load_enabled() -> bool:
    return (os.environ.get(REPLICA_AT_LOAD_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
        "disable",
        "disabled",
    )


def build_token_split_replica_at_load(pipe: Any, logger: Any = None) -> Optional[str]:
    """Build the replica at load when the default request would split its tokens, else say why."""
    if not replica_at_load_enabled():
        return f"{REPLICA_AT_LOAD_ENV}=0"
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return "pipeline cannot be tracked"
    if router is None:
        return "CFG-parallel not armed"
    request = default_request(pipe)
    if request is None or request.guided is not False:
        why = "the default request is guided or unknown"
    elif not request.tokens or not request.text_tokens:
        why = "the default request's token count is unknown"
        # Klein's vae_scale_factor is lazy and an edit never builds a missing replica: price _build_replica's canvas.
        if (
            request.tokens is None
            and request.text_tokens is None
            and type(pipe).__name__ == "Flux3KleinPipeline"
            and type(pipe.transformer).__name__ == "Flux3Transformer2DModel"
        ):
            from .diffusion_memory import _DIT_PIXELS_PER_TOKEN
            from .diffusion_sequence_parallel import _flux3_text_window

            config = getattr(getattr(pipe, "vae", None), "config", None)
            channels = getattr(config, "block_out_channels", None)
            if channels and 2 ** len(channels) == _DIT_PIXELS_PER_TOKEN:
                why = router.build_at_load(
                    _replica_tokens(pipe.transformer) + _flux3_text_window(pipe)
                )
    else:
        why = router.build_at_load(int(request.tokens) + int(request.text_tokens))
    router.stats["replica_at_load"] = why or "built"
    if logger is not None and why is None:
        logger.info(
            "diffusion.multigpu: token-split replica on %s built at load in %ss (the first render splits every step)",
            router.secondary,
            router.stats.get("replica_build_s"),
        )
    return why


def prepare_copy_while_idle(pipe: Any) -> Optional[int]:
    if not replica_at_load_enabled():
        return None
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return None
    if router is None or router.disabled_reason is not None:
        return None
    request = default_request(pipe)
    guided = request is not None and bool(request.guided)
    if not guided and router.rows_pair_refusal() is not None:
        return None
    if router.replica is None and router._build_replica(None, at_load = True) is not None:
        return None
    return 1 if guided else 2


def release_idle_copy(
    pipe: Any,
    reason: str,
    wanted: Callable[[int], bool],
    logger: Any = None,
) -> bool:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    if router is None or router.replica is None or not wanted(router.secondary.index):
        return False
    before = _card_mib(router.secondary)
    router.drop_replica()
    router.lent = True
    with contextlib.suppress(Exception):
        router.free_dropped()
    if logger is not None:
        logger.info(
            "diffusion.multigpu: the copy on %s made way for %s (allocated / reserved / free MiB there: %s before, "
            "%s after)",
            router.secondary,
            reason,
            before,
            _card_mib(router.secondary),
        )
    return True


def lost_card_is_back(pipe: Any) -> bool:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
        lost = router.lost_copy if router is not None else _LOST_COPIES.get(pipe)
    except TypeError:
        return False
    if lost is None:
        return False
    if lost.asked_mib == 0:
        return True
    free, total = _reusable_free_total_mib(lost.card)
    if free is None or total is None:
        return False
    if lost.asked_mib + _replica_reserve_mib(free, total) > free:
        return False
    if not lost.idle_only:
        return True
    card = lost.card.index
    probe = DeviceProbe(ordinal = card, name = "", total_mib = total, free_mib = free)
    if not _idle_card(probe, lost.own_mib):
        return False
    util = _settled_util_pct(card, _smi_util_pct(card), lost.own_mib)
    return _idle_card(dataclasses.replace(probe, util_pct = util), lost.own_mib)


def release_sequence_split_replica(
    pipe: Any,
    reason: str,
    logger: Any = None,
) -> bool:
    """Once the denoiser is compiled no call splits its tokens: free the replica. True when released."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    request = default_request(pipe)
    if router is None or router.replica is None or request is None or request.guided is not False:
        return False
    router.sequence_split_off = reason
    router.stats["sequence_split_skip"] = reason
    router.stats["sequence_split_released"] = reason
    router.drop_replica()
    with contextlib.suppress(Exception):
        router.free_dropped()
    if logger is not None:
        logger.info(
            "diffusion.multigpu: token-split replica on %s released (%s); one card from here",
            router.secondary,
            reason,
        )
    return True


def invalidate_cfg_replica(
    pipe: Any,
    reason: str,
    logger: Any = None,
) -> bool:
    """Call after denoiser mutations that the per-step staleness check misses."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    if router is None:
        return False
    # before the replica check: a size that lost has none
    router.new_trial()
    router.between_pictures = False  # the next request looks up the times kept for the new weights
    if router.replica is None:
        return False
    if logger is not None:
        logger.info(
            "diffusion.multigpu: CFG-parallel replica dropped (%s); rebuilt on the next step the cards share",
            reason,
        )
    router.stats["replica_rebuilds"] += 1
    router.drop_replica()
    return True


def shares_steps_with_second_card(pipe: Any) -> bool:
    """A forced-eager call stays on the source card, so such a load must not be forced for speed."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    return router is not None and router.disabled_reason is None


_ADAPTER_SCALE_ATTRS = ("scaling", "_active_adapter", "_disable_adapters")
REPLICA_SCALES_ENV = "UNSLOTH_DIFFUSION_REPLICA_LORA_SCALES"


def replica_scales_enabled() -> bool:
    raw = (os.environ.get(REPLICA_SCALES_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def cfg_replica_is_current(pipe: Any) -> bool:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
        module = router.module_ref() if router is not None and router.replica is not None else None
        return module is not None and weights_fingerprint(module) == router.fingerprint
    except Exception:  # noqa: BLE001 - unverifiable: the copy is built again
        return False


def _mirror_scales(held: dict, wanted: dict) -> bool:
    """Write a layer's scales onto the copy in place (compiled code reads them); True if a Python value changed."""
    torch = _torch()
    changed = False
    for name, value in wanted.items():
        mine = held[name]
        if isinstance(value, torch.Tensor):
            if not isinstance(mine, torch.Tensor):
                raise ValueError(f"the copy holds no tensor for the scale of {name}")
            mine.copy_(value)
        elif isinstance(mine, torch.Tensor):
            raise ValueError(f"the copy holds a tensor for the scale of {name}")
        elif mine != value:
            held[name] = value
            changed = True
    return changed


def mirror_cfg_replica_loras(
    pipe: Any,
    write: Callable,
    logger: Any = None,
) -> bool:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
        module = router.module_ref() if router is not None and router.replica is not None else None
        if module is None:
            return False
        from .diffusion_cuda_graph import outside_capture

        with outside_capture(), _device_context(router.secondary):
            if not write(module, router.replica):
                return False
            router.probe = weights_probe(module, router.probe_index)
    except Exception as exc:  # noqa: BLE001 - maybe half written
        if logger is not None:
            logger.warning(
                "diffusion.multigpu: the new LoRA did not reach the copy (%s)", _error_text(exc)
            )
        return False
    return mirror_cfg_replica_adapter_scales(pipe, logger)


def mirror_cfg_replica_adapter_scales(pipe: Any, logger: Any = None) -> bool:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    if router is None or router.replica is None:
        return False
    module = router.module_ref()
    if module is None:
        return False
    src = [
        (n, m) for n, m in module.named_modules() if isinstance(getattr(m, "scaling", None), dict)
    ]
    dst = dict(
        (n, m)
        for n, m in router.replica.named_modules()
        if isinstance(getattr(m, "scaling", None), dict)
    )
    if not src or len(src) != len(dst):
        return False
    for name, layer in src:
        copy_layer = dst.get(name)
        if copy_layer is None or set(copy_layer.scaling) != set(layer.scaling):
            return False  # a different adapter set: only a rebuild is right
    guards_changed = False
    try:
        with _torch().no_grad():
            for name, layer in src:
                copy_layer = dst[name]
                for attr in _ADAPTER_SCALE_ATTRS:
                    if attr not in layer.__dict__:
                        continue
                    value = layer.__dict__[attr]
                    held = copy_layer.__dict__.get(attr)
                    if isinstance(value, dict):
                        guards_changed |= _mirror_scales(held, value)
                    elif held != value:
                        copy_layer.__dict__[attr] = copy.copy(value)
                        guards_changed = True
        # the fingerprint covers adapter scales: record the new ones, else the next step rebuilds the replica
        router.fingerprint = weights_fingerprint(module)
    except Exception:  # noqa: BLE001 - half written or unverifiable: the caller drops the replica
        return False
    if guards_changed:
        # Python values guard compiled regions: both sides may recompile, so warm them one at a time again
        router.warm_primary.clear()
        router.warm_replica.clear()
    router.stats["adapter_scale_mirrors"] = router.stats.get("adapter_scale_mirrors", 0) + 1
    try:
        from .diffusion_int8_lora_columns import refit
        refit(router.replica)  # its own columns, made for the old strength
    except Exception:  # noqa: BLE001 - half written: drop the replica
        return False
    if logger is not None:
        logger.info(
            "diffusion.multigpu: CFG-parallel replica kept; LoRA scales mirrored onto it (%d layers)",
            len(src),
        )
    return True


def _router_slot(module: Any, router: Any) -> Any:
    """The object whose forward or inner is the router: the module, a static step skip, or None."""
    slot = module.__dict__.get("forward")
    paged = _paged_call(module)
    if slot is router or (paged is not None and paged.router is router):
        return module
    if (
        getattr(slot, "_unsloth_outer_forward", False) is True
        and getattr(slot, "inner", None) is router
    ):
        return slot
    return None


def drop_displaced_cfg_router(
    pipe: Any,
    reason: str,
    logger: Any = None,
) -> bool:
    """Uninstall the router when a later layer replaced the denoiser's forward and bypasses it."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    if router is None:
        return False
    module = router.module_ref()
    holder = _router_slot(module, router) if module is not None else None
    if holder is module and module is not None:
        return False
    if holder is not None:
        # The replica cannot carry a step skip, which holds the source module.
        reason = "a static step skip wraps the denoiser"
    uninstall_cfg_parallel(pipe)
    with contextlib.suppress(TypeError):
        _CFG_DECLINES[pipe] = reason
    if logger is not None:
        logger.info("diffusion.multigpu: CFG-parallel dropped (%s)", reason)
    return True


def begin_image_render(pipe: Any, guided: Optional[bool], model: Callable[[], str]) -> None:
    """Every step of a request runs the same way, also its first and also in the first picture after a load."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return
    if router is None:
        return
    from .diffusion_cfg_batch import PIPELINE_BATCHED, compiled_denoiser

    module = router.module_ref()
    # whole-module offload has the weights in RAM between pictures: nothing to time there
    if compiled_denoiser(module) is not None or _paged_call(module) is not None:
        return
    if guided is not None:
        batched = type(module).__name__ in PIPELINE_BATCHED
        router.expect_single = batched or not guided
    if not router.between_pictures and card_trial.applies(router.primary):
        router.between_pictures = True
        router.new_trial()
        with contextlib.suppress(Exception):  # no card identity: times stay with this load
            kept = card_trial.KeptTimes((router.primary.index, router.secondary.index), model())
            router.step_trial = card_trial.StepTrial(kept)


def time_steps_when_idle(
    pipe: Any,
    lock: Any,
    logger: Any = None,
) -> None:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return
    if router is not None and router.timing_owed is not None:
        card_trial.time_when_idle(pipe, router, lock, logger)


def timing_a_step(pipe: Any) -> bool:
    """The render lock is held by time_when_idle, which soon gives it back, not by a picture."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    return router is not None and router.timing_step


def end_cfg_render(pipe: Any) -> None:
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return
    if router is not None:
        router.end_render()
        if (
            getattr(router, "dropped", False) and router.disabled_reason
        ):  # else the next build asks first, then frees
            with contextlib.suppress(Exception):
                router.free_dropped()
        if getattr(router, "fallback_pending", False):
            # Hand the denoiser to the fallback between renders, never inside one.
            fallback, router.fallback, router.fallback_pending = router.fallback, None, False
            reason = router.disabled_reason
            uninstall_cfg_parallel(pipe)
            # else status()["multi_gpu"] still reads "cfg_replica" with no reason
            with contextlib.suppress(TypeError):
                _CFG_DECLINES[pipe] = f"disabled at run time: {reason}"
            try:
                result = fallback(pipe)
            except Exception as exc:  # noqa: BLE001 - an optional lever: one card stands
                result = f"{type(exc).__name__}: {exc}"
            if router.logger is not None:
                router.logger.info(
                    "diffusion.multigpu: CFG-parallel off after a render-time replica failure (%s); CFG batching %s",
                    reason,
                    "armed" if result is None else f"not armed ({result})",
                )


def set_cfg_parallel_fallback(pipe: Any, fallback: Callable[[Any], Optional[str]]) -> bool:
    """fallback(pipe) returns a decline reason or None when armed; it must not hold pipe, or the load stays alive."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return False
    if router is None:
        return False
    router.fallback = fallback
    router.fallback_pending = False
    return True


def release_cfg_prefix_kv(pipe: Any) -> None:
    """Drop the replica's prefix-KV copies, which hold the primary's tensors; call after the last denoise step."""
    try:
        router = _CFG_ROUTERS.get(pipe) if pipe is not None else None
    except TypeError:
        return
    if router is not None:
        router.kv_mirrors.clear()
        router.kv_declined.clear()


def uninstall_cfg_parallel(pipe: Any) -> None:
    try:
        router = _CFG_ROUTERS.pop(pipe, None) if pipe is not None else None
    except TypeError:
        return
    if router is None:
        return
    if router.lost_copy is not None:
        _LOST_COPIES[pipe] = router.lost_copy
    if router.disabled_reason is None:
        router.disabled_reason = "uninstalled"
    router.drop_replica()
    module = router.module_ref()
    if module is not None:
        holder = _router_slot(module, router)
        paged = _paged_call(module)
        if paged is not None and paged.router is router:
            for key in ("_old_forward", "forward"):
                if module.__dict__.get(key) is paged:
                    module.__dict__[key] = router.orig_forward
        elif holder is module:
            if router.inner is not None:
                module.__dict__["forward"] = router.inner
                router.inner = None
            elif router.had_override:
                module.__dict__["forward"] = router.orig_forward
            else:
                del module.__dict__["forward"]
        elif holder is not None:
            # under a static step skip: hand the skip what the router wrapped
            holder.inner = (
                router.inner
                if router.inner is not None
                else (router.orig_forward if router.had_override else None)
            )
            router.inner = None
        if module.__dict__.get("_unsloth_cfg_router") is router:
            del module.__dict__["_unsloth_cfg_router"]
