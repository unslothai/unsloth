# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GPU memory for audio.cpp MoE families whose routed experts can stay in CPU RAM."""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

# The runtime's shared MoE control; the family-prefixed cpu_expert_layers is its legacy alias.
CPU_EXPERT_LAYERS_OPTION = "moe_cpu_expert_layers"


@dataclass(frozen = True)
class MoeFamily:
    layers: int
    # What the runtime keeps on the CPU when the option is not set.
    default_cpu_layers: int
    # Weights besides the routed expert banks when the GGUF is not on disk yet:
    # the largest published package's (Drama 3 BF16 embedding and head, 6.97 GiB).
    fallback_dense_gib: float
    # Runtime peak over the GPU-resident weights at default options, plus Studio's 0.9 GiB margin.
    # drama3-small peaks 0.54 GiB over its weights (README, RTX 4090, 30 s clone reference).
    overhead_gib: float


MOE_FAMILIES = {
    # 40 MoE layers of 256 experts, three banks each (docs/models/fish_drama3.md in audio.cpp).
    "fish_drama3": MoeFamily(
        layers = 40, default_cpu_layers = 4, fallback_dense_gib = 7.0, overhead_gib = 1.5
    ),
}


@dataclass(frozen = True)
class ExpertSplit:
    total_bytes: int
    # Every routed expert bank; the runtime moves whole layers, first MoE layers first.
    expert_bytes: int
    layers: int

    def gpu_bytes(self, cpu_layers: int) -> int:
        cpu_layers = max(0, min(int(cpu_layers), self.layers))
        return self.total_bytes - self.expert_bytes * cpu_layers // self.layers

    def cpu_bytes(self, cpu_layers: int) -> int:
        return self.total_bytes - self.gpu_bytes(cpu_layers)


def is_moe_family(family: Optional[str]) -> bool:
    return (family or "") in MOE_FAMILIES


def default_cpu_layers(family: Optional[str]) -> Optional[int]:
    policy = MOE_FAMILIES.get(family or "")
    return policy.default_cpu_layers if policy else None


def _tensor_nbytes(shape: tuple, ggml_type: int) -> Optional[int]:
    try:
        from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
        block, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(ggml_type)]
    except Exception:  # noqa: BLE001 - an unknown type means no measured split
        return None
    count = 1
    for dim in shape:
        count *= int(dim)
    return count // block * type_size


@functools.lru_cache(maxsize = 16)
def _expert_bytes_in(path: str, size: int, mtime_ns: int, layers: int) -> Optional[int]:
    """Bytes of the routed expert banks: 3-D tensors whose two matrix dims match the largest one's."""
    del size, mtime_ns  # cache key only
    from utils.models.gguf_metadata import iter_gguf_kv, iter_gguf_tensors, read_gguf_counts

    tensors = []
    try:
        with open(path, "rb") as f:
            n_tensors, n_kv = read_gguf_counts(f)
            for _key, _vtype in iter_gguf_kv(f, n_kv):
                pass
            for _name, shape, ggml_type in iter_gguf_tensors(f, n_tensors):
                if len(shape) == 3 and shape[2] >= 8:
                    nbytes = _tensor_nbytes(shape, ggml_type)
                    if nbytes is None:
                        return None
                    tensors.append((shape, nbytes))
    except (OSError, ValueError) as exc:
        logger.debug("audio.cpp MoE split: could not read %s: %s", path, exc)
        return None
    if not tensors:
        return None
    largest = max(tensors, key = lambda item: item[1])[0]
    matrix = sorted(largest[:2])
    banks = [nbytes for shape, nbytes in tensors if sorted(shape[:2]) == matrix]
    # Gate, up and down per layer; anything else is not the layout the runtime offloads.
    if len(banks) % layers or len(banks) // layers not in (2, 3):
        return None
    return sum(banks)


def expert_split(
    family: Optional[str],
    size_bytes: int,
    gguf_path: Optional[str] = None,
) -> Optional[ExpertSplit]:
    policy = MOE_FAMILIES.get(family or "")
    if policy is None or size_bytes <= 0:
        return None
    if gguf_path:
        try:
            stat = os.stat(gguf_path)
            expert_bytes = _expert_bytes_in(
                str(Path(gguf_path)), stat.st_size, stat.st_mtime_ns, policy.layers
            )
        except OSError:
            expert_bytes = None
        if expert_bytes is not None and 0 < expert_bytes < size_bytes:
            return ExpertSplit(size_bytes, expert_bytes, policy.layers)
    # Not on disk: the largest dense share puts the fewest bytes in each offloaded layer.
    dense = min(size_bytes, int(policy.fallback_dense_gib * 1024**3))
    return ExpertSplit(size_bytes, size_bytes - dense, policy.layers)


def resident_gb(split: ExpertSplit, family: str, cpu_layers: int) -> float:
    policy = MOE_FAMILIES[family]
    return round(split.gpu_bytes(cpu_layers) / 1024**3 + policy.overhead_gib, 2)


def fewest_cpu_layers(split: ExpertSplit, family: str, free_gb: Optional[float]) -> int:
    """The fewest expert layers on the CPU that fit free_gb; every layer when none does."""
    if free_gb is None:
        return MOE_FAMILIES[family].default_cpu_layers
    for cpu_layers in range(split.layers + 1):
        if resident_gb(split, family, cpu_layers) <= free_gb:
            return cpu_layers
    return split.layers


def local_gguf(model) -> Optional[str]:
    """The model's main GGUF when it is already downloaded."""
    if model is None:
        return None
    from core.inference import audio_cpp_files

    try:
        files = audio_cpp_files.cached_files(model) or []
    except Exception:  # noqa: BLE001 - not downloaded counts as unknown
        return None
    main = Path(getattr(model, "gguf_file", "") or "").name
    return next((str(path) for path in files if path.name == main), None)
