# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Choices match RAG_EMBED_DEVICE (core/rag/config.py)."""

from __future__ import annotations

import os
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

from loggers import get_logger

logger = get_logger(__name__)

__all__ = [
    "AUDIO_DEVICE_CHOICES",
    "audio_device_default",
    "audio_device_env_locked",
    "audio_device_forces_cpu",
    "mask_accelerators_for_cpu_audio",
    "mask_accelerators_for_gpu_audio",
    "normalize_audio_device",
    "parse_audio_gpu_index",
    "stt_auto_yields_gpu",
    "stt_device_default",
    "stt_device_forces_cpu",
]

AUDIO_DEVICE_CHOICES = ("auto", "cpu", "gpu")

_CPU_ALIASES = frozenset({"cpu", "ram", "cpu_ram", "system", "system_ram"})
_GPU_ALIASES = frozenset(
    {"gpu", "cuda", "rocm", "hip", "xpu", "mps", "metal", "accelerator", "accel"}
)
_GPU_INDEX_RE = re.compile(r"^(?:gpu|cuda|rocm|hip|xpu):(\d+)$")


def parse_audio_gpu_index(value: Optional[str]) -> Optional[int]:
    """Return the explicit GPU index for ``gpu:<n>`` / ``cuda:<n>`` preferences, or None."""
    raw = os.environ.get("UNSLOTH_AUDIO_DEVICE") if value is None else value
    text = str(raw or "").strip().lower()
    match = _GPU_INDEX_RE.match(text)
    return int(match.group(1)) if match else None


def normalize_audio_device(value: Optional[str]) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return "auto"
    if text in _CPU_ALIASES:
        return "cpu"
    if text in _GPU_ALIASES or _GPU_INDEX_RE.match(text):
        return "gpu"
    if text == "auto":
        return "auto"
    return "auto"


def audio_device_default() -> str:
    """Does not reach GGUF TTS: headless callers send gpu_memory_mode, gpu_layers"""
    return normalize_audio_device(os.environ.get("UNSLOTH_AUDIO_DEVICE"))


def audio_device_env_locked() -> bool:
    return bool(str(os.environ.get("UNSLOTH_AUDIO_DEVICE") or "").strip())


def stt_device_default() -> str:
    if audio_device_env_locked():
        return audio_device_default()
    try:
        from utils.stt_device_settings import get_stored_stt_device
        return get_stored_stt_device()
    except Exception:  # noqa: BLE001 - store unavailable: detect as before
        return "auto"


def stt_device_forces_cpu(value: Optional[str]) -> bool:
    if value is None:
        return stt_device_default() == "cpu"
    return normalize_audio_device(value) == "cpu"


def stt_device_asks_for_gpu(value: Optional[str]) -> bool:
    return (stt_device_default() if value is None else normalize_audio_device(value)) == "gpu"


def card_instead_of_integrated_gpu(rows: Iterable[tuple[int, bool]]) -> Optional[int]:
    """Speech programs take the first GPU: pin a discrete one when the first listed is an iGPU (#13042)."""
    rows = list(rows)
    if not rows or not rows[0][1]:
        return None
    return next((index for index, integrated in rows if not integrated), None)


_STT_WORK_MIB = 1024


def _loaded_weights_mib(paths: tuple) -> int:
    files = (f for p in map(Path, paths) for f in (p.rglob("*") if p.is_dir() else (p,)))
    return sum(f.stat().st_size for f in files if f.is_file()) >> 20


def _chat_servers_reserve_mib(gpu: int) -> Optional[float]:
    from core.inference import llama_cpp

    reserve = 0.0
    for server in llama_cpp._serving_backends_snapshot():
        if not server.is_active or getattr(server, "_gpu_offload_active", None) is False:
            continue
        if gpu not in (getattr(server, "_child_gpu_physical_ids", None) or (gpu,)):
            continue
        argv = server._launched_argv or ()
        # Fitted with weights left over: every free MiB went to layers or to the expert cache.
        if server._weights_left_the_gpu() and llama_cpp.fit_is_effectively_on(argv):
            return None
        reserve = max(reserve, llama_cpp._single_device_fit_margin(argv, None) or 0)
    return reserve


def stt_auto_yields_gpu(
    value: Optional[str],
    *paths: Any,
    on_card: bool = False,
) -> bool:
    """Call it once the previous voice model is gone, or its memory counts as taken. on_card: the engine was
    pinned to a card instead of the integrated GPU."""
    if sys.platform == "darwin" or (
        (stt_device_default() if value is None else normalize_audio_device(value)) != "auto"
    ):
        return False
    try:
        from core.inference import gpu_residency
        from routes.training_vram import summarize_resident_chat
        from utils.hardware.hardware import get_parent_visible_gpu_ids

        chat = summarize_resident_chat()
        if not chat["any"]:
            return False
        rows = gpu_residency._free_mib_by_gpu()[0] or {}
        # The voice engine takes the first GPU this process may use.
        ids = list(get_parent_visible_gpu_ids() or rows)
        gpu = next(iter(ids), 0)
        if on_card:
            own = (i for i in ids if "free_mib" in rows.get(i, {}) and not rows[i].get("apu_pool"))
            gpu = next(own, gpu)
        row = rows.get(gpu, {})
        # The CPU would use the same RAM.
        if row.get("unified") or row.get("apu_pool"):
            return False
        if not chat["loading"]:
            kept = _chat_servers_reserve_mib(gpu)
            free = row.get("free_mib")
            if kept is not None and (
                free is None or free - kept >= _loaded_weights_mib(paths) + _STT_WORK_MIB
            ):
                return False
    except Exception as exc:  # noqa: BLE001 - a failed look must not stop dictation
        logger.debug("Could not check the GPU for the voice model: %s", exc)
        return False
    logger.info("The voice model runs on the CPU: the chat model needs the GPU memory")
    return True


def audio_device_forces_cpu(value: Optional[str]) -> bool:
    if value is None:
        return audio_device_default() == "cpu"
    return normalize_audio_device(value) == "cpu"


def audio_load_runs_on_cpu(
    audio_type: Optional[str],
    value: Optional[str],
    model: Any = None,
) -> bool:
    if audio_device_forces_cpu(value) or getattr(model, "cpu_only", False):
        return True
    from core.inference.audio_cpp_models import AUDIO_CPP_AUDIO_TYPES

    if audio_type not in AUDIO_CPP_AUDIO_TYPES:
        return False
    from core.inference.audio_cpp_server import runtime_runs_on_cpu

    return runtime_runs_on_cpu()


def mask_accelerators_for_cpu_audio(env: dict) -> None:
    """Before torch import; keep ROCR mask: clearing it exposes more agents."""
    from utils.hidden_cuda import hidden_cuda

    env["CUDA_VISIBLE_DEVICES"] = hidden_cuda()
    env["HIP_VISIBLE_DEVICES"] = "-1"


def mask_accelerators_for_gpu_audio(env: dict, gpu_index: int) -> None:
    """Pin an audio subprocess to a specific GPU index; mutates env."""
    idx = str(gpu_index)
    env["CUDA_VISIBLE_DEVICES"] = idx
    env["HIP_VISIBLE_DEVICES"] = idx
    env["ZE_AFFINITY_MASK"] = idx
