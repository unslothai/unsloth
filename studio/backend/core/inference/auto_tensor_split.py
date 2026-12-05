# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto ``--split-mode tensor`` for a dense model on a matching idle pair of NVIDIA cards.

A layer split runs the cards one after the other, so in decode each is idle about half the
time; a tensor split runs both on every layer. Kaggle 2x T4 (b12966, no NCCL), decode tok/s:
Qwen3.8-27B UD-Q4_K_XL across both cards 13.99 -> 19.22 with MTP 2 (+37%), 11.66 -> 12.50
without; UD-IQ3_XXS that fits one card 12.15 on one -> 24.03 across both (+98%). A MoE gained
only 5.6% (Qwen4-35B-A3B) and 2x R9700 on ROCm lost 30-46% prefill, so only dense models on
Linux CUDA builds are switched. ``UNSLOTH_AUTO_TENSOR_SPLIT=0`` turns it off.
"""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Optional, Sequence

from core.inference.llama_server_args import (
    _DEVICE_FLAGS,
    _FIT_FLAGS,
    _GPU_LAYER_FLAGS,
    _MOE_OFFLOAD_FLAGS,
    _SPLIT_MODE_FLAGS,
    _flag_name,
)

AUTO_TENSOR_SPLIT_ENV = "UNSLOTH_AUTO_TENSOR_SPLIT"
# Any user placement in the extras keeps today's launch.
_USER_PLACEMENT_FLAGS = (
    frozenset(
        {
            "--tensor-split",
            "-ts",
            "-ot",
            "--override-tensor",
            "--rpc",
            "-ncffn",
            "--n-cpu-ffn",
            "-fitt",
            "--fit-target",
            "-fitc",
            "--fit-ctx",
        }
    )
    | _DEVICE_FLAGS
    | _FIT_FLAGS
    | _GPU_LAYER_FLAGS
    | _MOE_OFFLOAD_FLAGS
    | _SPLIT_MODE_FLAGS
)
_USER_PLACEMENT_ENV = (
    "LLAMA_ARG_SPLIT_MODE",
    "LLAMA_ARG_TENSOR_SPLIT",
    "LLAMA_ARG_MAIN_GPU",
    "LLAMA_ARG_DEVICE",
    "LLAMA_ARG_N_GPU_LAYERS",
    "LLAMA_ARG_FIT",
    "LLAMA_ARG_OVERRIDE_TENSOR",
    "LLAMA_ARG_CPU_MOE",
    "LLAMA_ARG_N_CPU_MOE",
    "LLAMA_ARG_RPC",
    "CUDA_VISIBLE_DEVICES",
)
# A pair is "matching" with the same name and totals within 2%, "idle" with 80% free and <= 10% busy.
_MAX_TOTAL_SKEW = 0.02
_MIN_FREE_SHARE = 0.80
_MAX_UTILIZATION_PCT = 10.0


def _switch_off(env: Mapping[str, str]) -> bool:
    return str(env.get(AUTO_TENSOR_SPLIT_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _extras_place(extra_args: Optional[Iterable[str]]) -> bool:
    return any(_flag_name(str(tok)) in _USER_PLACEMENT_FLAGS for tok in (extra_args or ()))


def auto_tensor_split_reason(
    *,
    platform: str,
    backends: Iterable[str],
    help_lists_tensor: bool,
    gpu_memory_mode: str,
    tensor_parallel: bool,
    tensor_split: Optional[Sequence[float]],
    gpu_ids: Optional[Sequence[int]],
    extra_args: Optional[Sequence[str]],
    env: Mapping[str, str],
    n_moe_layers: int,
    gpus: Sequence[tuple[int, int]],
    total_by_idx: Mapping[int, int],
    shared_gpus: Iterable[int],
    refused: bool = False,
    smi_rows: Callable[[], Optional[Sequence[Mapping[str, object]]]],
) -> Optional[str]:
    """None when Auto should launch a tensor split, else why not. ``smi_rows`` (index, name,
    total_mib, util_pct per card) is only called once every cheaper condition holds."""
    if _switch_off(env):
        return f"{AUTO_TENSOR_SPLIT_ENV}=0"
    if not platform.startswith("linux"):
        return "not Linux"
    backends = frozenset(backends)
    if "cuda" not in backends or "hip" in backends:
        return "not a CUDA build"
    if not help_lists_tensor:
        return "this llama-server has no --split-mode tensor"
    if gpu_memory_mode == "manual" or tensor_parallel or tensor_split or gpu_ids:
        return "placement chosen by the user"
    if _extras_place(extra_args) or any(env.get(name) for name in _USER_PLACEMENT_ENV):
        return "placement set in the extra arguments or environment"
    if refused:
        return "a tensor split failed for this model on this build"
    if n_moe_layers > 0:
        return "MoE model"
    if len(gpus) != 2:
        return f"{len(gpus)} GPU(s), not a pair"
    if set(shared_gpus or ()) & {idx for idx, _ in gpus}:
        return "another model holds one of the cards"
    totals = [int(total_by_idx.get(idx) or 0) for idx, _ in gpus]
    if min(totals) <= 0 or (max(totals) - min(totals)) > _MAX_TOTAL_SKEW * max(totals):
        return "cards differ in memory"
    if any(free < _MIN_FREE_SHARE * total for (_, free), total in zip(gpus, totals)):
        return "a card is busy (less than 80% free)"
    rows = smi_rows()
    if not rows:
        return "nvidia-smi did not answer"
    by_idx = {int(r["index"]): r for r in rows}
    if len(by_idx) != 2 or set(by_idx) != {idx for idx, _ in gpus}:
        return "nvidia-smi does not show exactly these two cards"
    names = {str(r.get("name") or "").strip() for r in by_idx.values()}
    if len(names) != 1 or not next(iter(names)):
        return "different GPU models"
    if any(float(r.get("util_pct") or 0.0) > _MAX_UTILIZATION_PCT for r in by_idx.values()):
        return "a card is busy (utilisation)"
    return None


def nvidia_smi_rows() -> Optional[list[dict[str, object]]]:
    """index, name, total_mib, util_pct for every NVIDIA card; None when nvidia-smi cannot answer."""
    from utils.hardware import gpu_query
    from utils.hardware.nvidia import _nvidia_smi_executable

    try:
        result = gpu_query.run_nvidia_smi(
            [
                _nvidia_smi_executable(),
                "--query-gpu=index,name,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout = 10,
            cache = False,
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    rows: list[dict[str, object]] = []
    for line in (result.stdout or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            rows.append(
                dict(
                    index = int(parts[0]),
                    name = parts[1],
                    total_mib = float(parts[2]),
                    util_pct = float(parts[3]),
                )
            )
        except ValueError:
            continue
    return rows
