# Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Autotuning utils
"""

import logging
import os
from itertools import product
from typing import List

import torch
import triton

logger = logging.getLogger(__name__)

DEFAULT_M_BLOCK_SIZES = [64, 128]
DEFAULT_N_BLOCK_SIZES = [64, 128, 256]
DEFAULT_K_BLOCK_SIZES = [64, 128, 256]
DEFAULT_NUM_CTAS = 1
DEFAULT_NUM_WARPS = [4, 8]
DEFAULT_NUM_STAGES = [3, 4, 5]
BOOLS = [True, False]


def val_to_list(val):
    if val is None:
        return None
    elif isinstance(val, list):
        return val
    else:
        return [val]


def convert_args_to_list(args):
    return [val_to_list(arg) for arg in args]


# TMA disabled for now: incompatible with permute_x/permute_y in the MoE grouped GEMM passes.
_TRITON_HAS_TMA = False


def get_forward_configs(
    BLOCK_M = DEFAULT_M_BLOCK_SIZES,
    BLOCK_N = DEFAULT_N_BLOCK_SIZES,
    BLOCK_K = DEFAULT_K_BLOCK_SIZES,
    TMA_LOAD_X = None,
    TMA_LOAD_W = None,
    TMA_STORE = False,
    num_warps = DEFAULT_NUM_WARPS,
    num_stages = DEFAULT_NUM_STAGES,
    num_ctas = DEFAULT_NUM_CTAS,
):
    # Auto-detect TMA support
    if TMA_LOAD_X is None:
        TMA_LOAD_X = _TRITON_HAS_TMA
    if TMA_LOAD_W is None:
        TMA_LOAD_W = _TRITON_HAS_TMA

    (
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        TMA_LOAD_X,
        TMA_LOAD_W,
        TMA_STORE,
        num_warps,
        num_stages,
        num_ctas,
    ) = convert_args_to_list(
        [
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            TMA_LOAD_X,
            TMA_LOAD_W,
            TMA_STORE,
            num_warps,
            num_stages,
            num_ctas,
        ]
    )
    kernel_configs = []
    for (
        block_m,
        block_n,
        block_k,
        w,
        s,
        tma_load_x,
        tma_load_w,
        tma_store,
        num_ctas,
    ) in product(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        TMA_LOAD_X,
        TMA_LOAD_W,
        TMA_STORE,
        num_ctas,
    ):
        kernel_configs.append(
            triton.Config(
                dict(
                    BLOCK_SIZE_M = block_m,
                    BLOCK_SIZE_N = block_n,
                    BLOCK_SIZE_K = block_k,
                    USE_TMA_LOAD_X = tma_load_x,
                    USE_TMA_LOAD_W = tma_load_w,
                    USE_TMA_STORE = tma_store,
                ),
                num_warps = w,
                num_stages = s,
                num_ctas = num_ctas,
            )
        )

    return kernel_configs


def get_dX_kernel_configs(
    BLOCK_M = DEFAULT_M_BLOCK_SIZES,
    BLOCK_N = DEFAULT_N_BLOCK_SIZES,
    BLOCK_K = DEFAULT_K_BLOCK_SIZES,
    TMA_LOAD_dY = None,
    TMA_LOAD_W = None,
    TMA_STORE = False,
    num_warps = DEFAULT_NUM_WARPS,
    num_stages = DEFAULT_NUM_STAGES,
    num_ctas = DEFAULT_NUM_CTAS,
):
    if TMA_LOAD_dY is None:
        TMA_LOAD_dY = _TRITON_HAS_TMA
    if TMA_LOAD_W is None:
        TMA_LOAD_W = _TRITON_HAS_TMA
    (
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        TMA_LOAD_dY,
        TMA_LOAD_W,
        TMA_STORE,
        num_warps,
        num_stages,
        num_ctas,
    ) = convert_args_to_list(
        [
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            TMA_LOAD_dY,
            TMA_LOAD_W,
            TMA_STORE,
            num_warps,
            num_stages,
            num_ctas,
        ]
    )
    kernel_configs = []
    for (
        block_m,
        block_n,
        block_k,
        w,
        s,
        tma_load_dy,
        tma_load_w,
        tma_store,
        num_ctas,
    ) in product(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        TMA_LOAD_dY,
        TMA_LOAD_W,
        TMA_STORE,
        num_ctas,
    ):
        kernel_configs.append(
            triton.Config(
                dict(
                    BLOCK_SIZE_M = block_m,
                    BLOCK_SIZE_N = block_n,
                    BLOCK_SIZE_K = block_k,
                    USE_TMA_LOAD_dY = tma_load_dy,
                    USE_TMA_LOAD_W = tma_load_w,
                    USE_TMA_STORE = tma_store,
                ),
                num_warps = w,
                num_stages = s,
                num_ctas = num_ctas,
            )
        )

    return kernel_configs


def get_dW_kernel_configs(
    BLOCK_M = DEFAULT_M_BLOCK_SIZES,
    BLOCK_N = DEFAULT_N_BLOCK_SIZES,
    BLOCK_K = DEFAULT_K_BLOCK_SIZES,
    num_warps = DEFAULT_NUM_WARPS,
    num_stages = DEFAULT_NUM_STAGES,
    num_ctas = DEFAULT_NUM_CTAS,
    TMA_LOAD_dY = None,
    TMA_LOAD_X = None,
    TMA_STORE = False,
):
    if TMA_LOAD_dY is None:
        TMA_LOAD_dY = _TRITON_HAS_TMA
    if TMA_LOAD_X is None:
        TMA_LOAD_X = _TRITON_HAS_TMA
    (
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        num_ctas,
        TMA_LOAD_dY,
        TMA_LOAD_X,
        TMA_STORE,
    ) = convert_args_to_list(
        [
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            num_warps,
            num_stages,
            num_ctas,
            TMA_LOAD_dY,
            TMA_LOAD_X,
            TMA_STORE,
        ]
    )
    kernel_configs = []
    for (
        block_m,
        block_n,
        block_k,
        w,
        s,
        tma_load_dy,
        tma_load_x,
        tma_store,
        num_ctas,
    ) in product(
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        num_warps,
        num_stages,
        TMA_LOAD_dY,
        TMA_LOAD_X,
        TMA_STORE,
        num_ctas,
    ):
        kernel_configs.append(
            triton.Config(
                dict(
                    BLOCK_SIZE_M = block_m,
                    BLOCK_SIZE_N = block_n,
                    BLOCK_SIZE_K = block_k,
                    USE_TMA_LOAD_dY = tma_load_dy,
                    USE_TMA_LOAD_X = tma_load_x,
                    USE_TMA_STORE = tma_store,
                ),
                num_warps = w,
                num_stages = s,
                num_ctas = num_ctas,
            )
        )

    return kernel_configs


def estimate_smem_reqs(
    num_stages: int, BLOCK_SIZE_M: int, BLOCK_SIZE_N: int, BLOCK_SIZE_K: int, dtype: torch.dtype
):
    num_bytes = dtype.itemsize
    return (
        num_stages * BLOCK_SIZE_K * (BLOCK_SIZE_M + BLOCK_SIZE_N) + BLOCK_SIZE_M * BLOCK_SIZE_N
    ) * num_bytes


def exceeds_smem_capacity(
    num_stages: int,
    BLOCK_SIZE_M: int,
    BLOCK_SIZE_N: int,
    BLOCK_SIZE_K: int,
    dtype: torch.dtype,
    smem_size: int,
    slack: float = 50000,
):
    smem_reqs = estimate_smem_reqs(num_stages, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, dtype)
    return smem_reqs > smem_size + slack


def common_prune_criteria(config: triton.Config, kwargs: dict, dtype):
    from ..interface import supports_tma
    from .tuning import get_device_properties

    smem_size = get_device_properties().SIZE_SMEM

    num_stages = config.num_stages
    BLOCK_SIZE_M = config.kwargs["BLOCK_SIZE_M"]
    BLOCK_SIZE_N = config.kwargs["BLOCK_SIZE_N"]
    BLOCK_SIZE_K = config.kwargs["BLOCK_SIZE_K"]

    num_tokens = kwargs["NUM_TOKENS"]
    num_experts = kwargs["NUM_EXPERTS"]
    permute_x = kwargs["PERMUTE_X"]
    permute_y = kwargs["PERMUTE_Y"]
    # NUM_TOKENS counts tokens before routing: each expert sees NUM_TOKENS * TOPK / NUM_EXPERTS rows on average.
    rows_per_expert = num_tokens * kwargs.get("TOPK", 1) // num_experts

    MIN_BLOCK_SIZE_M = DEFAULT_M_BLOCK_SIZES[0]
    if exceeds_smem_capacity(
        num_stages, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, dtype, smem_size
    ):
        return True
    # A row tile over twice the rows per expert mostly pads; the smallest tile is always kept.
    if BLOCK_SIZE_M > max(2 * rows_per_expert, MIN_BLOCK_SIZE_M):
        return True
    if permute_x and permute_y:
        return True
    return False


def maybe_disable_tma(config: triton.Config):
    from ..interface import supports_tma
    tma_keys = [k for k in config.kwargs.keys() if k.startswith("USE_TMA_")]
    if not supports_tma():
        logger.info("Disabling TMA")
        for k in tma_keys:
            config.kwargs[k] = False


# gfx1151 full-sweep winners (bf16 MoE GEMMs), benched instead of the full grid; one dW tile won every shape.
_ROCM_AUTOTUNE_SHORTLISTS = {
    "gfx1151": {
        "fwd": (
            (64, 128, 64, 8, 3),
            (64, 128, 64, 8, 4),
            (128, 64, 64, 8, 3),
            (128, 64, 64, 8, 4),
        ),
        "dX": (
            (64, 64, 128, 8, 3),
            (64, 128, 64, 8, 3),
            (128, 64, 64, 8, 3),
        ),
        "dW": ((64, 64, 128, 4, 3),),
    },
}

# (fwd, dX, dW) tiles per ROCm arch, keyed by the (num_experts, hidden_dim, intermediate_dim) the caller passes.
_ROCM_PRETUNED_CONFIGS = {
    "gfx1151": {
        (128, 2048, 768): ((128, 64, 64, 8, 3), (128, 64, 64, 8, 3), (64, 64, 128, 4, 3)),
        (128, 768, 1024): ((64, 128, 64, 8, 4), (64, 128, 64, 8, 3), (64, 64, 128, 4, 3)),
        (512, 2048, 512): ((64, 128, 64, 8, 3), (64, 64, 128, 8, 3), (64, 64, 128, 4, 3)),
        (512, 512, 1024): ((64, 128, 64, 8, 4), (64, 64, 128, 8, 3), (64, 64, 128, 4, 3)),
        (64, 2048, 1536): ((128, 64, 64, 8, 4), (128, 64, 64, 8, 3), (64, 64, 128, 4, 3)),
        (64, 1536, 1024): ((64, 128, 64, 8, 4), (64, 128, 64, 8, 3), (64, 64, 128, 4, 3)),
        (32, 2880, 2880): ((64, 128, 64, 8, 3), (64, 128, 64, 8, 3), (64, 64, 128, 4, 3)),
        (32, 2880, 1440): ((64, 128, 64, 8, 3), (128, 64, 64, 8, 3), (64, 64, 128, 4, 3)),
    },
}

_DEVICE_ARCHS = {}


def _is_rocm_torch() -> bool:
    # torch.version.hip, or a +rocm tag for wheels that leave hip unset (unsloth.rocm_build.is_rocm_torch).
    if getattr(torch.version, "hip", None):
        return True
    version = getattr(torch.version, "__version__", None)
    return isinstance(version, str) and "rocm" in version.lower()


def _full_autotune_requested() -> bool:
    return os.environ.get("UNSLOTH_MOE_AUTOTUNE_FULL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _current_device_arch(index = None):
    try:
        if not _is_rocm_torch() or not torch.cuda.is_available():
            return None
        if index is None:
            index = torch.cuda.current_device()
    except Exception:
        return None
    if index not in _DEVICE_ARCHS:
        try:
            arch = getattr(torch.cuda.get_device_properties(index), "gcnArchName", None)
            _DEVICE_ARCHS[index] = str(arch).split(":")[0] if arch else None
        except Exception:
            _DEVICE_ARCHS[index] = None
    return _DEVICE_ARCHS[index]


def _config_tuple(config: triton.Config):
    kw = config.kwargs
    return (
        kw["BLOCK_SIZE_M"],
        kw["BLOCK_SIZE_N"],
        kw["BLOCK_SIZE_K"],
        config.num_warps,
        config.num_stages,
    )


def autotune_shortlist(kind: str, arch = None):
    if _full_autotune_requested():
        return None
    if arch is None:
        arch = _current_device_arch()
    return _ROCM_AUTOTUNE_SHORTLISTS.get(arch, {}).get(kind)


def pretuned_configs(
    num_experts,
    hidden_dim,
    intermediate_dim,
    dtype,
    weight_dtype = None,
    index = None,
):
    if _full_autotune_requested() or dtype != torch.bfloat16:
        return None
    if weight_dtype is not None and weight_dtype != dtype:
        return None
    table = _ROCM_PRETUNED_CONFIGS.get(_current_device_arch(index))
    if not table:
        return None
    return table.get((num_experts, hidden_dim, intermediate_dim))


# Tile dims each kernel statically asserts divide N / K (the forward masks N).
_DIVIDED_DIMS = {"fwd": ("K",), "dX": ("N", "K"), "dW": ("N", "K")}
_DIM_TILE = {"N": "BLOCK_SIZE_N", "K": "BLOCK_SIZE_K"}


def _shortlist_fits(config: triton.Config, kind: str, kwargs: dict) -> bool:
    for dim in _DIVIDED_DIMS[kind]:
        size = kwargs.get(dim)
        if isinstance(size, int) and size % config.kwargs[_DIM_TILE[dim]]:
            return False
    return True


def _shortlist_dtypes_ok(kwargs: dict) -> bool:
    # The shortlist was measured on 16-bit operands; float32 doubles the LDS of every tile.
    for name in ("x_ptr", "w_ptr", "dY_ptr"):
        t = kwargs.get(name)
        if isinstance(t, torch.Tensor) and t.element_size() > 2:
            return False
    return True


def pretuned_tiles_launch_as_measured() -> bool:
    # Pretuned tiles were measured on Triton 3.6: a 4-stage 64x128x64 / 128x64x64 forward tile
    # compiles to 40-56 KiB of LDS there, but to 72 KiB on Triton 3.8+, over gfx1151's 64 KiB.
    try:
        major, minor = (int(x) for x in triton.__version__.split(".")[:2])
    except Exception:
        return False
    return (major, minor) < (3, 8)


def _prune_with_shortlist(
    configs,
    kind: str,
    prune,
    kwargs = None,
):
    shortlist = autotune_shortlist(kind)
    if shortlist and _shortlist_dtypes_ok(kwargs or {}):
        wanted = set(shortlist)
        short = [
            config
            for config in configs
            if _config_tuple(config) in wanted and _shortlist_fits(config, kind, kwargs or {})
        ]
        if short:
            pruned = prune(short)
            if pruned:
                logger.debug(
                    f"MoE {kind} autotune shortlist: {len(pruned)} of {len(configs)} configs"
                )
                return pruned
    return prune(configs)


def _prune_kernel_configs_fwd(configs: list[triton.Config], args, **kwargs):
    x = kwargs["x_ptr"]
    dtype = x.dtype

    logger.debug(f"Pruning configs: {len(configs)}")

    pruned_configs = []
    for config in configs:
        # disable TMA if gpu does not support it
        maybe_disable_tma(config)

        if common_prune_criteria(config, kwargs, dtype):
            continue
        if config.kwargs["USE_TMA_LOAD_X"] and kwargs["PERMUTE_X"]:
            # Dynamically disable TMA_LOAD_X for permuted X, and TMA_LOAD_dY for permuted Y.
            config.kwargs["USE_TMA_LOAD_X"] = False
        if config.kwargs["USE_TMA_STORE"] and kwargs["PERMUTE_Y"]:
            continue

        pruned_configs.append(config)

    logger.debug(f"Pruned configs: {len(pruned_configs)}")
    return pruned_configs


def _prune_dX_configs(configs: List[triton.Config], args, **kwargs):
    dtype = kwargs["w_ptr"].dtype

    logger.debug(f"Pruning configs: {len(configs)}")
    pruned_configs = []

    for config in configs:
        if common_prune_criteria(config, kwargs, dtype):
            continue
        if config.kwargs["USE_TMA_LOAD_dY"] and kwargs["PERMUTE_Y"]:
            # dynamically disable TMA_LOAD_dY for permuted Y
            config.kwargs["USE_TMA_LOAD_dY"] = False
        if config.kwargs["USE_TMA_STORE"] and kwargs["PERMUTE_X"]:
            continue
        pruned_configs.append(config)

    logger.debug(f"Pruned configs: {len(pruned_configs)}")
    return pruned_configs


def _prune_kernel_configs_backward_dW(configs: list[triton.Config], args, **kwargs):
    dtype = kwargs["x_ptr"].dtype

    pruned_configs = []
    logger.debug(f"Pruning configs: {len(configs)}")

    for config in configs:
        if common_prune_criteria(config, kwargs, dtype):
            continue
        if config.kwargs["USE_TMA_LOAD_dY"] and kwargs["PERMUTE_Y"]:
            config.kwargs["USE_TMA_LOAD_dY"] = False
        if config.kwargs["USE_TMA_LOAD_X"] and kwargs["PERMUTE_X"]:
            config.kwargs["USE_TMA_LOAD_X"] = False
        pruned_configs.append(config)

    logger.debug(f"Pruned configs: {len(pruned_configs)}")
    return pruned_configs


def prune_kernel_configs_fwd(configs: list[triton.Config], args, **kwargs):
    return _prune_with_shortlist(
        configs, "fwd", lambda short: _prune_kernel_configs_fwd(short, args, **kwargs), kwargs
    )


def prune_dX_configs(configs: List[triton.Config], args, **kwargs):
    return _prune_with_shortlist(
        configs, "dX", lambda short: _prune_dX_configs(short, args, **kwargs), kwargs
    )


def prune_kernel_configs_backward_dW(configs: list[triton.Config], args, **kwargs):
    return _prune_with_shortlist(
        configs,
        "dW",
        lambda short: _prune_kernel_configs_backward_dW(short, args, **kwargs),
        kwargs,
    )
