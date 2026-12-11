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

"""Auto-tuning cache system for MoE kernels to ensure tuning runs only once at training start."""

import hashlib
import json
import logging
import os
import re
import time
from typing import Dict, List, Optional, Tuple, Any
import torch
import triton
import threading

try:
    from ...rocm_build import is_rocm_torch
except ImportError:
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_rocm_build",
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "rocm_build.py",
        ),
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch = _rocm_build.is_rocm_torch

logger = logging.getLogger(__name__)

_kernel_config_cache: Dict[str, Any] = {}
_autotune_completed: Dict[str, bool] = {}

# Bump when a kernel change alters which tiles fit; other revisions / Triton versions are misses.
_CACHE_SCHEMA_VERSION = 2


def _get_cache_key(
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    dtype: torch.dtype,
    device_capability: Tuple[int, int],
    seq_len: int = 8192,  # Default sequence length for tuning
    weight_dtype: Optional[torch.dtype] = None,
    device_model: Optional[Tuple[Any, ...]] = None,
) -> str:
    """Cache key for this MoE shape on this GPU model; ``device_model=None`` gives the pre-model key."""
    key_data = {
        "num_experts": num_experts,
        "hidden_dim": hidden_dim,
        "intermediate_dim": intermediate_dim,
        "top_k": top_k,
        "dtype": str(dtype),
        "device_capability": device_capability,
        "seq_len": seq_len,
        "schema_version": _CACHE_SCHEMA_VERSION,
        "triton_version": getattr(triton, "__version__", None),
    }
    if weight_dtype is not None and weight_dtype != dtype:
        key_data["weight_dtype"] = str(weight_dtype)
    if device_model is not None:
        key_data["device_model"] = list(device_model)
    key_str = json.dumps(key_data, sort_keys = True)
    return hashlib.md5(key_str.encode()).hexdigest()


def _get_cache_file_path(cache_key: str) -> str:
    """Get the file path for the cache file."""
    cache_dir = os.path.expanduser("~/.cache/unsloth/moe_autotune")
    os.makedirs(cache_dir, exist_ok = True)
    return os.path.join(cache_dir, f"{cache_key}.json")


def _device_kwargs(device) -> Dict[str, Any]:
    # device=None keeps the current-device calls (and their callers' signatures) exactly as before.
    return {} if device is None else {"device": device}


def load_cached_config(cache_key: str, device = None) -> Optional[Dict[str, Any]]:
    """Load cached kernel configuration from disk."""
    cache_file = _get_cache_file_path(cache_key)
    if not os.path.exists(cache_file):
        return None

    try:
        with open(cache_file, "r", encoding = "utf-8") as f:
            cached_data = json.load(f)

        # Invalidate if device capability changed. JSON stores the tuple as a list, so compare as tuples.
        current_device_capability = tuple(torch.cuda.get_device_capability(device))
        cached_device_capability = cached_data.get("device_capability")
        if not isinstance(cached_device_capability, (list, tuple)) or (
            tuple(cached_device_capability) != current_device_capability
        ):
            logger.info("Device capability changed, invalidating cache")
            os.remove(cache_file)
            return None

        if cached_data.get("schema_version") != _CACHE_SCHEMA_VERSION or cached_data.get(
            "triton_version"
        ) != getattr(triton, "__version__", None):
            logger.info("MoE kernel cache schema or Triton version changed, ignoring cache")
            return None

        logger.info(f"Loaded cached MoE kernel config: {cache_key}")
        return cached_data
    except Exception as e:
        # Don't unlink: a concurrent save may have replaced the file since we read it.
        logger.warning(f"Failed to load cache file {cache_file}: {e}")
        return None


def save_cached_config(
    cache_key: str,
    config_fwd: Any,
    config_bwd_dx: Any,
    config_bwd_dw: Any,
    metadata: Dict[str, Any] = None,
    device = None,
) -> None:
    """Save kernel configuration to disk cache."""
    cache_file = _get_cache_file_path(cache_key)

    cache_data = {
        "timestamp": time.time(),
        "device_capability": torch.cuda.get_device_capability(device),
        "schema_version": _CACHE_SCHEMA_VERSION,
        "triton_version": getattr(triton, "__version__", None),
        "config_fwd": config_fwd.__dict__ if hasattr(config_fwd, "__dict__") else str(config_fwd),
        "config_bwd_dx": config_bwd_dx.__dict__
        if hasattr(config_bwd_dx, "__dict__")
        else str(config_bwd_dx),
        "config_bwd_dw": config_bwd_dw.__dict__
        if hasattr(config_bwd_dw, "__dict__")
        else str(config_bwd_dw),
        "metadata": metadata or {},
    }

    # os.replace is atomic: readers on other ranks never see a truncated file.
    tmp_file = f"{cache_file}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_file, "w", encoding = "utf-8") as f:
            json.dump(cache_data, f, indent = 2)
        # Windows refuses to replace a file another process has open: retry briefly.
        for attempt in range(5):
            try:
                os.replace(tmp_file, cache_file)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05)
        logger.info(f"Saved MoE kernel config cache: {cache_key}")
    except Exception as e:
        logger.warning(f"Failed to save cache file {cache_file}: {e}")
        try:
            os.remove(tmp_file)
        except OSError:
            pass


# Eager only: a traced .best_config read runs before any kernel, so tuning silently falls back.
@torch.compiler.disable
def get_or_autotune_moe_kernels(
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    dtype: torch.dtype,
    force_autotune: bool = False,
    seq_len: int = 8192,
    weight_dtype: Optional[torch.dtype] = None,
    device = None,
) -> Tuple[Any, Any, Any]:
    """
    Get cached kernel configurations or run auto-tuning.

    Args:
        num_experts: Number of experts in the MoE layer
        hidden_dim: Hidden dimension of the model
        intermediate_dim: Intermediate dimension for MoE MLP
        top_k: Number of experts to route to
        dtype: Data type of the activations (X and dY)
        weight_dtype: Data type of the expert weights, if different from dtype
        force_autotune: Force re-running autotuning even if cache exists
        seq_len: Sequence length to use for tuning benchmarks
        device: The operands' CUDA device (default: current). On a mixed-GPU host the configs
            must fit the card the kernels launch on, so capability, shared memory, the cache key
            (which also carries the GPU model) and tuning all follow it. A non-CUDA device keeps
            the current device.

    Returns:
        Tuple of (config_fwd, config_bwd_dx, config_bwd_dw)
    """
    device = _operand_cuda_device(device)
    device_capability = torch.cuda.get_device_capability(device)
    dev_kw = _device_kwargs(device)
    device_model = _device_model(device)
    key_args = (
        num_experts,
        hidden_dim,
        intermediate_dim,
        top_k,
        dtype,
        device_capability,
        seq_len,
        weight_dtype,
    )
    cache_key = _get_cache_key(*key_args, device_model = device_model)

    if os.environ.get("UNSLOTH_MOE_DISABLE_AUTOTUNE", "0") == "1":
        logger.info(
            f"UNSLOTH_MOE_DISABLE_AUTOTUNE=1: Using Heuristic (Safe) MoE kernel configs for SM{device_capability[0]}{device_capability[1]}"
        )
        return _get_heuristic_configs(
            n_dim = 2 * intermediate_dim,
            k_dim = hidden_dim,
            dtype = dtype,
            weight_dtype = weight_dtype,
            **dev_kw,
        )
    if not force_autotune and cache_key in _kernel_config_cache:
        logger.info(f"Using in-memory cached MoE kernel configs: {cache_key}")
        return _kernel_config_cache[cache_key]

    if not force_autotune:
        # Pre-model-key entries are never read: nothing records which GPU model tuned them.
        cached_data = load_cached_config(cache_key, **dev_kw)
        if cached_data is not None:
            try:
                from .grouped_gemm.kernels.tuning import (
                    KernelConfigForward,
                    KernelConfigBackward_dX,
                    KernelConfigBackward_dW,
                )

                config_fwd = KernelConfigForward(**cached_data["config_fwd"])
                config_bwd_dx = KernelConfigBackward_dX(**cached_data["config_bwd_dx"])
                config_bwd_dw = KernelConfigBackward_dW(**cached_data["config_bwd_dw"])

                # A disk entry may predate a kernel change: refit to dims and SMEM.
                configs = _fit_configs_to_dims(
                    (config_fwd, config_bwd_dx, config_bwd_dw), 2 * intermediate_dim, hidden_dim
                )
                # ROCm: autotuner already launched these on this card; LDS model over-counts.
                configs = _fit_configs_to_smem(
                    configs, dtype, weight_dtype, fit_rocm = False, **dev_kw
                )
                _kernel_config_cache[cache_key] = configs
                return configs
            except Exception as e:
                logger.warning(f"Failed to reconstruct cached configs: {e}")

    if not force_autotune:
        configs = _pretuned_moe_configs(
            num_experts, hidden_dim, intermediate_dim, dtype, weight_dtype, device
        )
        if configs is not None:
            _kernel_config_cache[cache_key] = configs
            return configs

    if cache_key in _autotune_completed and not force_autotune:
        logger.info(f"Autotuning already completed for: {cache_key}")
        return _kernel_config_cache[cache_key]

    logger.info(f"Running MoE kernel auto-tuning for: {cache_key}")
    logger.info(
        f"Configuration: {num_experts} experts, {hidden_dim} hidden, {intermediate_dim} intermediate, top_k={top_k}"
    )

    try:
        configs = _run_moe_autotuning(
            num_experts, hidden_dim, intermediate_dim, top_k, dtype, seq_len, weight_dtype, **dev_kw
        )

        _kernel_config_cache[cache_key] = configs
        _autotune_completed[cache_key] = True

        config_fwd, config_bwd_dx, config_bwd_dw = configs
        save_cached_config(
            cache_key,
            config_fwd,
            config_bwd_dx,
            config_bwd_dw,
            {
                "num_experts": num_experts,
                "hidden_dim": hidden_dim,
                "intermediate_dim": intermediate_dim,
            },
            **dev_kw,
        )

        logger.info(f"MoE kernel auto-tuning completed: {cache_key}")
        return configs

    except Exception as e:
        logger.error(f"MoE kernel auto-tuning failed: {e}")
        if "AttributeError" in str(e) and "_experimental_make_tensor_descriptor" in str(e):
            logger.warning(
                "Unsloth: Your Triton version might be incompatible with TMA features. Falling back to default configs."
            )
        logger.info("Falling back to default kernel configurations")
        return _get_default_configs(
            n_dim = 2 * intermediate_dim,
            k_dim = hidden_dim,
            dtype = dtype,
            weight_dtype = weight_dtype,
            **dev_kw,
        )


def _pretuned_moe_configs(
    num_experts,
    hidden_dim,
    intermediate_dim,
    dtype,
    weight_dtype,
    device = None,
):
    try:
        from .grouped_gemm.kernels.autotuning import (
            pretuned_configs,
            pretuned_tiles_launch_as_measured,
        )
        from .grouped_gemm.kernels.tuning import (
            KernelConfigForward,
            KernelConfigBackward_dX,
            KernelConfigBackward_dW,
        )

        index = None if device is None else _cuda_index(device)
        tiles = pretuned_configs(
            num_experts, hidden_dim, intermediate_dim, dtype, weight_dtype, index = index
        )
        if tiles is None:
            return None
        configs = []
        for cls, (m, n, k, warps, stages) in zip(
            (KernelConfigForward, KernelConfigBackward_dX, KernelConfigBackward_dW), tiles
        ):
            configs.append(
                cls(
                    BLOCK_SIZE_M = m,
                    BLOCK_SIZE_N = n,
                    BLOCK_SIZE_K = k,
                    num_warps = warps,
                    num_stages = stages,
                )
            )
        configs = _fit_configs_to_dims(tuple(configs), 2 * intermediate_dim, hidden_dim)
        configs = _fit_configs_to_smem(
            configs,
            dtype,
            weight_dtype,
            fit_rocm = not pretuned_tiles_launch_as_measured(),
            **_device_kwargs(device),
        )
        logger.info(
            f"Using pretuned MoE kernel configs: {num_experts} experts, {hidden_dim} hidden, "
            f"{intermediate_dim} intermediate"
        )
        return configs
    except Exception as e:
        logger.warning(f"Pretuned MoE kernel configs unavailable: {e}")
        return None


def _operand_cuda_device(device):
    """``device`` when it names a CUDA card (torch.device, str or int), else None (current device)."""
    if device is None or isinstance(device, int):
        return device
    try:
        return device if torch.device(device).type == "cuda" else None
    except (TypeError, RuntimeError):
        return None


_DEVICE_MODELS: Dict[int, Optional[Tuple[Any, ...]]] = {}


_DRIVER_VERSION: List[Optional[str]] = []


def _parse_nvrm_version(line: str) -> Optional[str]:
    match = re.search(r"\s(\d+\.\d+(?:\.\d+)*)\s", line)
    return match.group(1) if match else None


def _nvml_driver_version() -> Optional[str]:
    # cuDriverGetVersion is too coarse: patch releases share its CUDA API level.
    import ctypes

    names = ["libnvidia-ml.so.1"]
    if os.name == "nt":
        names = [
            "nvml.dll",
            os.path.join(
                os.environ.get("ProgramFiles", r"C:\Program Files"),
                "NVIDIA Corporation",
                "NVSMI",
                "nvml.dll",
            ),
        ]
    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
        if init() != 0:
            return None
        try:
            buf = ctypes.create_string_buffer(96)
            if lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(96)) != 0:
                return None
            return buf.value.decode("ascii", "replace").strip() or None
        finally:
            lib.nvmlShutdown()
    return None


def _amdgpu_driver_version() -> Optional[str]:
    try:
        with open("/sys/module/amdgpu/version", encoding = "utf-8") as f:
            version = f.read().strip()
        if version:
            return f"amdgpu-{version}"
    except OSError:
        pass
    if os.path.isdir("/sys/module/amdgpu"):
        import platform
        return f"amdgpu-kernel-{platform.release()}"
    return None


def _driver_version() -> Optional[str]:
    if os.environ.get("UNSLOTH_MOE_AUTOTUNE_DRIVER_KEY", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    if not _DRIVER_VERSION:
        version = None
        if is_rocm_torch(torch):
            try:
                version = _amdgpu_driver_version()
            except Exception:
                pass
        else:
            try:
                with open("/proc/driver/nvidia/version", encoding = "utf-8") as f:
                    version = _parse_nvrm_version(f.readline())
            except Exception:
                pass
            if version is None:
                try:
                    version = _nvml_driver_version()
                except Exception:
                    pass
            if version is None:
                try:
                    import ctypes

                    lib = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
                    out = ctypes.c_int(0)
                    if lib.cuDriverGetVersion(ctypes.byref(out)) == 0 and out.value > 0:
                        version = f"cuda-{out.value}"
                except Exception:
                    pass
        _DRIVER_VERSION.append(version)
    return _DRIVER_VERSION[0]


def _device_model(device = None) -> Optional[Tuple[Any, ...]]:
    """Driver joins the key: a driver update can change which tile wins."""
    try:
        index = torch.cuda.current_device() if device is None else _cuda_index(device)
    except Exception:
        return None
    if index not in _DEVICE_MODELS:
        try:
            p = torch.cuda.get_device_properties(index)
            model = (
                getattr(p, "name", None),
                getattr(p, "major", None),
                getattr(p, "minor", None),
                getattr(p, "multi_processor_count", None),
            )
        except Exception:
            model = None
        driver = _driver_version() if model is not None else None
        if driver is not None:
            model = (*model, driver)
        _DEVICE_MODELS[index] = model
    return _DEVICE_MODELS[index]


def _run_moe_autotuning(
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    dtype: torch.dtype,
    seq_len: int,
    weight_dtype: Optional[torch.dtype] = None,
    device = None,
) -> Tuple[Any, Any, Any]:
    """Run the actual auto-tuning for MoE kernels on `device` (default: current)."""
    if device is None:
        with _cuda_stack_restored():
            return _run_moe_autotuning_on(
                "cuda", num_experts, hidden_dim, intermediate_dim, top_k, dtype, weight_dtype
            )
    # Tune on the operands' card: the tensors and the benchmarks both belong there.
    with torch.cuda.device(device), _cuda_stack_restored():
        return _run_moe_autotuning_on(
            device, num_experts, hidden_dim, intermediate_dim, top_k, dtype, weight_dtype
        )


# A benchmarked tile that spills past the per-thread CUDA stack (1 KiB by default) makes the driver grow the stack
# limit and reserve that stack for every resident thread until the process exits (1.4 GiB on an A100 for a 7.5 KiB
# frame), outside torch's allocator. The driver never shrinks it, so tuning puts it back.
_CU_LIMIT_STACK_SIZE = 0
_CUDA_DRIVER = []


def _cuda_driver():
    if not _CUDA_DRIVER:
        driver = None
        if os.environ.get("UNSLOTH_MOE_RESTORE_CUDA_STACK", "1") != "0" and not getattr(
            torch.version, "hip", None
        ):
            try:
                import ctypes
                import sys

                driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
                driver.cuCtxGetLimit, driver.cuCtxSetLimit  # noqa: B018 (both symbols must exist)
            except Exception:
                driver = None
        _CUDA_DRIVER.append(driver)
    return _CUDA_DRIVER[0]


def _cuda_stack_limit(driver) -> Optional[int]:
    import ctypes

    size = ctypes.c_size_t()
    try:
        if driver.cuCtxGetLimit(ctypes.byref(size), _CU_LIMIT_STACK_SIZE) != 0:
            return None
    except Exception:
        return None
    return size.value


class _cuda_stack_restored:
    """Puts the current context's CUDA stack limit back to its value on entry if the block grew it."""

    def __enter__(self):
        self.driver = _cuda_driver()
        self.limit = None if self.driver is None else _cuda_stack_limit(self.driver)
        return self

    def __exit__(self, *exc):
        if self.limit is None or (_cuda_stack_limit(self.driver) or 0) <= self.limit:
            return False
        try:
            if torch.cuda.is_current_stream_capturing():
                return False
            import ctypes

            torch.cuda.synchronize()
            self.driver.cuCtxSetLimit(_CU_LIMIT_STACK_SIZE, ctypes.c_size_t(self.limit))
        except Exception:
            pass
        return False


_TUNING_SEED = 0


def _tuning_generator(device) -> torch.Generator:
    """Private generator: a global fork/restore would rewind other threads' draws."""
    if isinstance(device, int):
        device = torch.device("cuda", device)
    generator = torch.Generator(device = torch.device(device))
    generator.manual_seed(_TUNING_SEED)
    return generator


def _run_moe_autotuning_on(
    device,
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    top_k: int,
    dtype: torch.dtype,
    weight_dtype: Optional[torch.dtype] = None,
) -> Tuple[Any, Any, Any]:
    # Fixed token count avoids OOMs and a seq_len dependency, so the passed seq_len is ignored.
    num_tokens = 4096
    total_tokens = num_tokens * top_k

    gen = _tuning_generator(device)
    hidden_states = torch.randn(num_tokens, hidden_dim, device = device, dtype = dtype, generator = gen)

    gate_up_weights = torch.randn(
        num_experts,
        2 * intermediate_dim,
        hidden_dim,
        device = device,
        dtype = dtype if weight_dtype is None else weight_dtype,
        generator = gen,
    )

    m_sizes = torch.randint(
        1, total_tokens // num_experts + 1, (num_experts,), device = device, generator = gen
    )
    m_sizes = m_sizes * (total_tokens // m_sizes.sum().item())
    diff = total_tokens - m_sizes.sum().item()
    if diff != 0:
        m_sizes[0] += diff

    gather_indices = torch.arange(total_tokens, device = device)
    torch.randperm(total_tokens, out = gather_indices, generator = gen)

    # Autotune via the interface function with autotune=True (lets triton tune)
    from .grouped_gemm.interface import (
        _autotuner_for,
        grouped_gemm_forward,
        grouped_gemm_dX,
    )
    from .grouped_gemm.kernels.forward import _autotuned_grouped_gemm_forward_kernel
    from .grouped_gemm.kernels.backward import _autotuned_grouped_gemm_dX_kernel
    from .grouped_gemm.kernels.tuning import (
        KernelConfigForward,
        KernelConfigBackward_dX,
    )

    logger.info("Autotuning forward kernel (first GEMM)...")
    _ = grouped_gemm_forward(
        X = hidden_states,
        W = gate_up_weights,
        topk = top_k,
        m_sizes = m_sizes,
        gather_indices = gather_indices,
        permute_x = True,
        permute_y = False,
        autotune = True,
    )
    triton_config_fwd = _autotuner_for(
        _autotuned_grouped_gemm_forward_kernel, hidden_states.device
    ).best_config

    config_fwd = KernelConfigForward(
        BLOCK_SIZE_M = triton_config_fwd.kwargs["BLOCK_SIZE_M"],
        BLOCK_SIZE_N = triton_config_fwd.kwargs["BLOCK_SIZE_N"],
        BLOCK_SIZE_K = triton_config_fwd.kwargs["BLOCK_SIZE_K"],
        num_warps = triton_config_fwd.num_warps,
        num_stages = triton_config_fwd.num_stages,
        use_tma_load_x = triton_config_fwd.kwargs.get("USE_TMA_LOAD_X", False),
        use_tma_load_w = triton_config_fwd.kwargs.get("USE_TMA_LOAD_W", False),
        use_tma_store = triton_config_fwd.kwargs.get("USE_TMA_STORE", False),
    )

    logger.info("Autotuning backward dX kernel...")
    dummy_grad = torch.randn(
        total_tokens, 2 * intermediate_dim, device = device, dtype = dtype, generator = gen
    )
    _ = grouped_gemm_dX(
        dY = dummy_grad,
        W = gate_up_weights,
        gather_indices = gather_indices,
        m_sizes = m_sizes,
        topk = top_k,
        permute_x = True,
        permute_y = False,
        autotune = True,
    )
    triton_config_bwd_dx = _autotuner_for(
        _autotuned_grouped_gemm_dX_kernel, dummy_grad.device
    ).best_config

    # Safe Backward Configs: 64x64x256
    config_bwd_dx = KernelConfigBackward_dX(
        BLOCK_SIZE_M = triton_config_bwd_dx.kwargs["BLOCK_SIZE_M"],
        BLOCK_SIZE_N = triton_config_bwd_dx.kwargs["BLOCK_SIZE_N"],
        BLOCK_SIZE_K = triton_config_bwd_dx.kwargs["BLOCK_SIZE_K"],
        num_warps = triton_config_bwd_dx.num_warps,
        num_stages = triton_config_bwd_dx.num_stages,
        use_tma_load_dy = triton_config_bwd_dx.kwargs.get("USE_TMA_LOAD_dY", False),
        use_tma_load_w = triton_config_bwd_dx.kwargs.get("USE_TMA_LOAD_W", False),
        use_tma_store = triton_config_bwd_dx.kwargs.get("USE_TMA_STORE", False),
    )

    config_bwd_dw = _autotune_dw_config(
        hidden_states, dummy_grad, m_sizes, gather_indices, top_k, num_experts
    )

    return config_fwd, config_bwd_dx, config_bwd_dw


def _autotune_dw_config(hidden_states, dummy_grad, m_sizes, gather_indices, top_k, num_experts):
    """Autotune the dW kernel the launcher dispatches to and read the config from that kernel's tuner."""
    from .grouped_gemm.interface import _autotuner_for, _use_per_expert_dW_kernel, grouped_gemm_dW
    from .grouped_gemm.kernels.backward import (
        _autotuned_grouped_gemm_dW_kernel,
        _autotuned_grouped_gemm_dW_per_expert_kernel,
    )
    from .grouped_gemm.kernels.tuning import KernelConfigBackward_dW

    per_expert = _use_per_expert_dW_kernel()
    logger.info("Autotuning backward dW kernel...")
    _ = grouped_gemm_dW(
        X = hidden_states,
        dY = dummy_grad,
        m_sizes = m_sizes,
        gather_indices = gather_indices,
        topk = top_k,
        permute_x = True,
        permute_y = False,
        autotune = True,
    )
    if per_expert:
        triton_config_bwd_dw = _autotuner_for(
            _autotuned_grouped_gemm_dW_per_expert_kernel, hidden_states.device
        ).best_config
    else:
        triton_config_bwd_dw = _autotuner_for(
            _autotuned_grouped_gemm_dW_kernel, hidden_states.device
        ).best_config

    return KernelConfigBackward_dW(
        BLOCK_SIZE_M = triton_config_bwd_dw.kwargs["BLOCK_SIZE_M"],
        BLOCK_SIZE_N = triton_config_bwd_dw.kwargs["BLOCK_SIZE_N"],
        BLOCK_SIZE_K = triton_config_bwd_dw.kwargs["BLOCK_SIZE_K"],
        num_warps = triton_config_bwd_dw.num_warps,
        num_stages = triton_config_bwd_dw.num_stages,
        use_tma_load_dy = triton_config_bwd_dw.kwargs.get("USE_TMA_LOAD_dY", False),
        use_tma_load_x = triton_config_bwd_dw.kwargs.get("USE_TMA_LOAD_X", False),
        use_tma_store = triton_config_bwd_dw.kwargs.get("USE_TMA_STORE", False),
    )


_MIN_FALLBACK_BLOCK_SIZE = 16


def _fit_block_size(block_size: int, dim: Optional[int]) -> int:
    # Largest power of two <= block_size and >= 16 dividing dim; else unchanged (the kernel asserts still fire).
    if dim is None or dim <= 0 or dim % block_size == 0:
        return block_size
    candidate = 1 << (block_size.bit_length() - 1)
    while candidate >= _MIN_FALLBACK_BLOCK_SIZE:
        if dim % candidate == 0:
            return candidate
        candidate >>= 1
    return block_size


def _fit_configs_to_dims(
    configs: Tuple[Any, Any, Any], n_dim: Optional[int], k_dim: Optional[int]
) -> Tuple[Any, Any, Any]:
    # The kernels static_assert K % BLOCK_SIZE_K == 0 and N % BLOCK_SIZE_N == 0; W is [E, N, K] for all three.
    # BLOCK_SIZE_M tiles the masked per-expert token count, so it stays.
    for config in configs:
        config.BLOCK_SIZE_N = _fit_block_size(config.BLOCK_SIZE_N, n_dim)
        config.BLOCK_SIZE_K = _fit_block_size(config.BLOCK_SIZE_K, k_dim)
    return configs


def _device_smem_per_block(device = None) -> Optional[int]:
    # Read per launching card: the operands' device, else the current device.
    try:
        index = torch.cuda.current_device() if device is None else _cuda_index(device)
    except Exception:
        return None
    if is_rocm_torch(torch):
        try:
            lds = int(
                triton.runtime.driver.active.utils.get_device_properties(index)["max_shared_mem"]
            )
            return lds if lds > 0 else None
        except Exception:
            return None
    try:
        return int(torch.cuda.get_device_properties(index).shared_memory_per_block_optin)
    except Exception:
        try:
            return int(
                triton.runtime.driver.active.utils.get_device_properties(index)["max_shared_mem"]
            )
        except Exception:
            return None


def _cuda_index(device) -> int:
    if isinstance(device, int):
        return device
    device = torch.device(device)
    return torch.cuda.current_device() if device.index is None else device.index


def _itemsize(dtype: Optional[torch.dtype], default: int = 2) -> int:
    return default if dtype is None else dtype.itemsize


# ("rocm", pad): pad = async-copy row padding divisor (gfx950 [512:+32] 1/16, gfx1250 [128:+16] 1/8), 0 = no async copy.
_ROCM_LDS = ("rocm", 0)
_ROCM_ASYNC_COPY_PAD = {"gfx950": 16, "gfx1250": 8}
_ROCM_DW_SCRATCH = 1024


def _rocm_lds_model(device = None, lds: Optional[int] = None) -> Tuple[str, int]:
    try:
        index = torch.cuda.current_device() if device is None else _cuda_index(device)
        props = triton.runtime.driver.active.utils.get_device_properties(index)
        arch = str(props.get("arch") or "").split(":")[0]
    except Exception:
        arch = ""
    pad = _ROCM_ASYNC_COPY_PAD.get(arch, 8)
    env = os.environ.get("TRITON_HIP_USE_ASYNC_COPY", "").strip().lower()
    if env:
        return ("rocm", pad if env in ("1", "true", "on", "yes", "y") else 0)
    if arch:
        return ("rocm", _ROCM_ASYNC_COPY_PAD.get(arch, 0))
    # Unknown arch: only the 64 KiB cards are measured on the register-staged model.
    return ("rocm", pad if lds is not None and lds > 65536 else 0)


def _estimate_lds_rocm(
    kind: str,
    config: Any,
    act_bytes: int,
    weight_bytes: int,
    async_pad: int = 0,
) -> int:
    M, N, K = config.BLOCK_SIZE_M, config.BLOCK_SIZE_N, config.BLOCK_SIZE_K
    stages = max(int(config.num_stages), 1)
    if kind == "fwd":
        a, b, out, scratch = M * K * act_bytes, N * K * weight_bytes, M * N * act_bytes, 0
    elif kind == "dX":
        a, b, out, scratch = M * N * act_bytes, N * K * weight_bytes, M * K * act_bytes, 0
    else:
        a, b, out = M * N * act_bytes, M * K * act_bytes, N * K * act_bytes
        scratch = _ROCM_DW_SCRATCH
        if act_bytes >= 4:
            stages = 1  # launcher runs float32 X single-stage
    if async_pad:
        # Async copy holds every num_stages buffer; the register-staged (stages - 1) model undercounts gfx950.
        buffers = max(stages - 1, min(stages, 2)) if kind == "dW" else stages
        need = buffers * (a + b)
        return max(need + need // async_pad + scratch, out)
    return max(max(stages - 1, 1) * (a + b) + scratch, out)


def _estimate_smem(
    kind: str,
    config: Any,
    act_bytes: int,
    weight_bytes: int,
    capability: Tuple[int, int],
    pipelined_dW: bool = False,
) -> int:
    """Shared memory in bytes per launch, matching compiled metadata.shared (Triton 3.6-3.8,
    sm_75..120) or exceeding it by <= 1 KiB; for pipelined_dW (per-expert dW, unpermuted
    operands) 16-bit SMEM grows with num_stages."""
    if capability[0] == "rocm":
        return _estimate_lds_rocm(kind, config, act_bytes, weight_bytes, capability[1])
    M, N, K = config.BLOCK_SIZE_M, config.BLOCK_SIZE_N, config.BLOCK_SIZE_K
    stages = max(int(config.num_stages), 1)
    if kind == "fwd":
        a, b, a_cast = M * K * act_bytes, N * K * weight_bytes, act_bytes != weight_bytes
    elif kind == "dX":
        a, b, a_cast = M * N * act_bytes, N * K * weight_bytes, act_bytes != weight_bytes
    else:
        # The launcher runs float32 X single stage.
        a, b, a_cast = M * N * act_bytes, M * K * act_bytes, False
        if act_bytes >= 4:
            stages = 1
    major = capability[0]
    if major < 8:
        # No cp.async multi-buffering; 16-bit dot operands add a 2x larger-tile scratch.
        dot_bytes = act_bytes if kind == "dW" else weight_bytes
        if dot_bytes >= 4:
            return a + b
        return max(a + b, 2 * max(a * dot_bytes // act_bytes, b))
    hopper_like = major in (9, 10, 11)
    if kind == "dW":
        if stages > 4:
            buffers = stages if hopper_like else stages - 1
        else:
            buffers = min(stages, 2) if hopper_like else 1
        need = buffers * (a + b) + (2048 if hopper_like else 1024)
        if pipelined_dW and stages > 1:
            # sm_90+ buffers both tiles per stage; sm_80-class cp.async buffers X (b) stages - 1 times beside one dY tile.
            piped = stages * (a + b) + 2048 if hopper_like else (stages - 1) * b + a + 1024
            need = max(need, piped)
        return need
    if hopper_like:
        # A cast operand keeps num_stages - 1 buffers plus one copy in the dot dtype.
        if a_cast:
            return max(stages - 1, 1) * a + stages * b + a * weight_bytes // act_bytes + 64
        return stages * (a + b) + 64
    return max(stages - 1, 1) * (a + b)


_LOOP_DIM = {"fwd": "BLOCK_SIZE_K", "dX": "BLOCK_SIZE_N", "dW": "BLOCK_SIZE_M"}
_MIN_SMEM_BLOCK = 16


def _fit_config_to_smem(
    kind: str,
    config: Any,
    act_bytes: int,
    weight_bytes: int,
    capability: Tuple[int, int],
    smem: int,
    pipelined_dW: bool = False,
) -> Any:
    # Halving a power-of-two tile keeps it dividing N / K.
    def fits():
        return (
            _estimate_smem(kind, config, act_bytes, weight_bytes, capability, pipelined_dW) <= smem
        )

    before = (config.BLOCK_SIZE_M, config.BLOCK_SIZE_N, config.BLOCK_SIZE_K, config.num_stages)
    loop_dim = _LOOP_DIM[kind]
    rocm = capability[0] == "rocm"
    tiles = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
    while not fits():
        if config.num_stages > 3:
            config.num_stages -= 1
        elif rocm and max(getattr(config, n) for n in tiles) > 64:
            name = max(tiles, key = lambda n: getattr(config, n))
            setattr(config, name, getattr(config, name) // 2)
        elif not rocm and getattr(config, loop_dim) > 32:
            setattr(config, loop_dim, getattr(config, loop_dim) // 2)
        elif config.num_stages > 2:
            config.num_stages -= 1
        else:
            name = max(
                ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"), key = lambda n: getattr(config, n)
            )
            if getattr(config, name) > _MIN_SMEM_BLOCK:
                setattr(config, name, getattr(config, name) // 2)
            elif config.num_stages > 1:
                config.num_stages = 1
            else:
                break
    after = (config.BLOCK_SIZE_M, config.BLOCK_SIZE_N, config.BLOCK_SIZE_K, config.num_stages)
    if after != before:
        logger.info(
            f"MoE {kind} config (M, N, K, stages) {before} -> {after} to fit {smem} B shared memory"
        )
    return config


def _fit_configs_to_smem(
    configs: Tuple[Any, Any, Any],
    dtype: Optional[torch.dtype] = None,
    weight_dtype: Optional[torch.dtype] = None,
    device = None,
    fit_rocm: bool = True,
) -> Tuple[Any, Any, Any]:
    try:
        if not torch.cuda.is_available():
            return configs
        if is_rocm_torch(torch):
            if not fit_rocm:
                return configs
            capability = _ROCM_LDS
        else:
            capability = tuple(torch.cuda.get_device_capability(device))
    except Exception:
        return configs
    smem = _device_smem_per_block(**_device_kwargs(device))
    if smem is None:
        return configs
    if capability == _ROCM_LDS:
        capability = _rocm_lds_model(device, smem)
    act_bytes = _itemsize(dtype)
    weight_bytes = _itemsize(weight_dtype, act_bytes)
    for kind, config in zip(("fwd", "dX", "dW"), configs):
        _fit_config_to_smem(kind, config, act_bytes, weight_bytes, capability, smem)
    return configs


# Smallest dW output (N x K) that the 128-wide N tile speeds up on both dW kernels.
_WIDE_DW_MIN_OUTPUT = 768 * 1024


def _wide_dw_device_ok(device = None) -> bool:
    """NVIDIA sm80+ only: on T4 (sm75) the 128-wide dW tile was 7-9x slower, and ROCm is unmeasured."""
    try:
        if not torch.cuda.is_available() or is_rocm_torch(torch):
            return False
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:
        return False


# Where fp32 dW is slower on the 128-wide tile: B200 (sm100) 13-15%; L4 (sm89) 6-18% faster.
_FP32_NARROW_DW_MAJORS = (10,)


def _fp32_narrow_dw_device(device = None) -> bool:
    try:
        return torch.cuda.get_device_capability(device)[0] in _FP32_NARROW_DW_MAJORS
    except Exception:
        return False


# gfx1151 tunes the 16-bit fallback dW to 4 warps; at 8 the 64x128x64 tile returned wrong dW, then faulted.
_ROCM_FALLBACK_DW_WARPS = 4


def _rocm_fallback_dw_warps(
    configs: Tuple[Any, Any, Any], dtype: Optional[torch.dtype] = None
) -> Tuple[Any, Any, Any]:
    try:
        if _itemsize(dtype) <= 2 and torch.cuda.is_available() and is_rocm_torch(torch):
            configs[2].num_warps = _ROCM_FALLBACK_DW_WARPS
    except Exception:
        pass
    return configs


def _get_heuristic_configs(
    n_dim: Optional[int] = None,
    k_dim: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    weight_dtype: Optional[torch.dtype] = None,
    device = None,
) -> Tuple[Any, Any, Any]:
    """
    Get 'Safe Heuristic' kernel configurations.
    These are verified to be safe on A100 (SM80) and provide ~9x speedup on H100/B200.
    """
    from .grouped_gemm.kernels.tuning import (
        KernelConfigForward,
        KernelConfigBackward_dX,
        KernelConfigBackward_dW,
    )

    # Safe forward config 64x128x128 fits A100 SMEM; the backward pair below is 64x64x256.
    config_fwd = KernelConfigForward(
        BLOCK_SIZE_M = 64,
        BLOCK_SIZE_N = 128,
        BLOCK_SIZE_K = 128,
        num_warps = 8,
        num_stages = 3,
        permute_x = True,
        permute_y = True,
        use_tma_load_x = False,
        use_tma_load_w = False,  # TMA loads might need alignment checks, safer to disable for heuristic
        use_tma_store = False,
    )

    config_bwd_dx = KernelConfigBackward_dX(
        BLOCK_SIZE_M = 64,
        BLOCK_SIZE_N = 64,
        BLOCK_SIZE_K = 256,
        num_warps = 8,
        num_stages = 4,
        permute_x = True,
        permute_y = True,
        use_tma_load_dy = False,
        use_tma_load_w = False,
        use_tma_store = False,
    )

    config_bwd_dw = KernelConfigBackward_dW(
        BLOCK_SIZE_M = 64,
        BLOCK_SIZE_N = 64,
        BLOCK_SIZE_K = 256,
        num_warps = 8,
        num_stages = 4,
        permute_x = True,
        permute_y = True,
        use_tma_load_dy = False,
        use_tma_load_x = False,
        use_tma_store = False,
    )

    configs = _fit_configs_to_dims((config_fwd, config_bwd_dx, config_bwd_dw), n_dim, k_dim)
    # dW tiles N x K and reduces over tokens. When K leaves only BLOCK_SIZE_K 64 (gpt-oss: K = 2880), a 64 x 64
    # output tile starves the kernel; a 128-wide N tile at 3 stages is faster at the same error. Other K, an N
    # that 128 does not divide, or an N x K output too small to fill the card at half the programs (the legacy
    # kernel was 5-23% slower at N 1024 x K <= 576) keep the fitted tile. The SMEM fit below still shrinks it.
    # float32 activations keep it on sm100, where the wide tile is 13-15% slower (B200).
    config_bwd_dw = configs[2]
    if (
        config_bwd_dw.BLOCK_SIZE_K == 64
        and k_dim is not None
        and n_dim is not None
        and n_dim % 128 == 0
        and n_dim * k_dim >= _WIDE_DW_MIN_OUTPUT
        and _wide_dw_device_ok(device)
        and not (dtype == torch.float32 and _fp32_narrow_dw_device(device))
    ):
        config_bwd_dw.BLOCK_SIZE_N = 128
        config_bwd_dw.num_stages = 3
    configs = _fit_configs_to_smem(configs, dtype, weight_dtype, **_device_kwargs(device))
    return _rocm_fallback_dw_warps(configs, dtype)


def _get_default_configs(
    n_dim: Optional[int] = None,
    k_dim: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    weight_dtype: Optional[torch.dtype] = None,
    device = None,
) -> Tuple[Any, Any, Any]:
    """Get default kernel configurations as fallback."""
    from .grouped_gemm.kernels.tuning import (
        KernelConfigForward,
        KernelConfigBackward_dX,
        KernelConfigBackward_dW,
    )

    logger.warning("Using default MoE kernel configurations (not optimal)")

    config_fwd = KernelConfigForward(
        BLOCK_SIZE_M = 128,
        BLOCK_SIZE_N = 128,
        BLOCK_SIZE_K = 64,
        num_warps = 8,
        num_stages = 3,
        use_tma_load_x = False,
        use_tma_load_w = False,
        use_tma_store = False,
    )

    config_bwd_dx = KernelConfigBackward_dX(
        BLOCK_SIZE_M = 128,
        BLOCK_SIZE_N = 128,
        BLOCK_SIZE_K = 64,
        num_warps = 8,
        num_stages = 3,
        use_tma_load_dy = False,
        use_tma_load_w = False,
        use_tma_store = False,
    )

    config_bwd_dw = KernelConfigBackward_dW(
        BLOCK_SIZE_M = 128,
        BLOCK_SIZE_N = 128,
        BLOCK_SIZE_K = 64,
        num_warps = 8,
        num_stages = 3,
        use_tma_load_dy = False,
        use_tma_load_x = False,
        use_tma_store = False,
    )

    configs = _fit_configs_to_dims((config_fwd, config_bwd_dx, config_bwd_dw), n_dim, k_dim)
    configs = _fit_configs_to_smem(configs, dtype, weight_dtype, **_device_kwargs(device))
    return _rocm_fallback_dw_warps(configs, dtype)


def clear_cache() -> None:
    """Clear all cached kernel configurations."""
    global _kernel_config_cache, _autotune_completed
    _kernel_config_cache.clear()
    _DEVICE_MODELS.clear()
    _DRIVER_VERSION.clear()
    _autotune_completed.clear()
    logger.info("Cleared MoE kernel cache")


def is_autotuning_completed(cache_key: str) -> bool:
    """Check if autotuning has been completed for a given cache key."""
    return cache_key in _autotune_completed
