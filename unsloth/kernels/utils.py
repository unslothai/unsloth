# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import importlib
import contextlib
import os
import sys
import triton
import ctypes

MAX_FUSED_SIZE: int = 65536
next_power_of_2 = triton.next_power_of_2
import functools
from typing import Optional

from ..device_type import (
    is_hip,
    get_device_type,
    DEVICE_TYPE,
    DEVICE_TYPE_TORCH,
    DEVICE_COUNT,
    ALLOW_PREQUANTIZED_MODELS,
)
from ..bnb_availability import native_kernels_ready
from ..fake_tensors import cpp_is_fake, dispatch_modes_active as _dispatch_stack
from ..rocm_build import is_rocm_torch as _is_rocm_torch
from .indexing import long_indexing
from .fp8 import weight_dequant, fp8_linear, can_use_fp8_rowwise_gemv, fp8_rowwise_gemv
from .fp8 import _FP8_BLOCK_ADD, _SMALL_M_MAX, _is_per_row_scale, fp8_linear_add
from .fp8 import _is_transposed_view as _nvfp4_is_transposed_view

# Kill switch for the traced NVFP4 base GEMM routing in matmul_lora (0: the dense-dequantize order).
_NVFP4_TRACED_OPAQUE = os.environ.get("UNSLOTH_NVFP4_TRACED_OPAQUE", "1") != "0"
from .nvfp4 import NVFP4QuantState, nvfp4_dequantize, nvfp4_linear, nvfp4_lora_first

# torch.cuda.amp.custom_fwd is deprecated from 2.4.
import torch

torch_Tensor = torch.Tensor
from unsloth_zoo.utils import Version

if DEVICE_TYPE == "xpu" and Version(torch.__version__) < Version("2.6.0"):
    raise RuntimeError("Intel xpu currently supports unsloth with torch.version >= 2.6.0")

# torch.amp.custom_fwd(device_type=) is 2.4+; say so here, not as an AttributeError mid-import.
if DEVICE_TYPE == "npu" and Version(torch.__version__) < Version("2.4.0"):
    raise RuntimeError("NPUs currently support unsloth with torch.version >= 2.4.0")

if Version(torch.__version__) < Version("2.4.0"):
    torch_amp_custom_fwd = torch.cuda.amp.custom_fwd
    torch_amp_custom_bwd = torch.cuda.amp.custom_bwd
else:
    torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = "cuda")
    torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = "cuda")

# DEVICE_COUNT == 0 means no visible accelerator (e.g. a CPU-only CI runner); consumers only index
# these arrays during GPU work, so empty containers only need to exist for the module to import.
if DEVICE_TYPE == "xpu":
    torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = "xpu")
    torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = "xpu")
elif DEVICE_TYPE == "npu":
    # A mismatched device_type makes these inert, not loud (pytorch#165730): "cuda" drops autocast.
    torch_amp_custom_fwd = torch.amp.custom_fwd(device_type = "npu")
    torch_amp_custom_bwd = torch.amp.custom_bwd(device_type = "npu")


# tl.math.tanh is now libdevice.tanh.
import triton.language as tl

if Version(triton.__version__) >= Version("3.0.0"):
    if DEVICE_TYPE == "xpu":
        triton_tanh = tl.extra.intel.libdevice.tanh
    else:
        from triton.language.extra import libdevice
        triton_tanh = libdevice.tanh
    triton_cast = tl.cast
else:
    triton_tanh = tl.math.tanh

    # No casting in old Triton versions.
    @triton.jit
    def triton_cast(x, dtype):
        return x.to(dtype)


@functools.lru_cache(1)
def is_cdna():
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in (
        "gfx940",
        "gfx941",
        "gfx942",
        "gfx950",  # CDNA4 (MI350/MI355X)
    )


@functools.lru_cache(1)
def is_rdna():
    """Detect ROCm-supported RDNA consumer/workstation GPUs (RDNA2, RDNA3, RDNA3.5, RDNA4)."""
    return is_hip() and triton.runtime.driver.active.get_current_target().arch in (
        # RDNA2 (Navi 21-24)
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1033",
        "gfx1034",
        "gfx1035",
        "gfx1036",
        # RDNA3 (Navi 31-33)
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        # RDNA3.5 (Strix Point / Strix Halo)
        "gfx1150",
        "gfx1151",
        "gfx1152",
        # RDNA4 (Navi 48-44)
        "gfx1200",
        "gfx1201",
    )


@functools.lru_cache(1)
def max_num_warps():
    # 1024 threads per block: 16 warps on every wave64 AMD arch (gfx906 / gfx90a too, not only is_cdna's).
    if not is_hip():
        return 32
    try:
        return 1024 // int(triton.runtime.driver.active.get_current_target().warp_size)
    except Exception:
        return 16


def calculate_settings(
    n: int,
) -> (
    int,
    int,
):
    BLOCK_SIZE: int = next_power_of_2(n)
    if BLOCK_SIZE > MAX_FUSED_SIZE:
        raise RuntimeError(
            f"Cannot launch Triton kernel since n = {n} exceeds "
            f"the maximum CUDA blocksize = {MAX_FUSED_SIZE}."
        )
    num_warps: int = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8
    return BLOCK_SIZE, num_warps


# UNSLOTH_NORM_ARCH_WARPS=0 keeps calculate_settings' warps in the LayerNorm / RMSNorm kernels.
_NORM_ARCH_WARPS = os.environ.get("UNSLOTH_NORM_ARCH_WARPS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


@functools.lru_cache(maxsize = None)
def _cuda_capability(index):
    return tuple(torch.cuda.get_device_capability(index))


def norm_num_warps(table, n_cols, num_warps, device):
    """num_warps from table[(capability, n_cols)] for CUDA devices, else the default."""
    if not _NORM_ARCH_WARPS or device is None or device.type != "cuda" or _is_rocm_torch(torch):
        return num_warps
    index = device.index if device.index is not None else torch.cuda.current_device()
    if torch.compiler.is_compiling():
        capability = tuple(torch.cuda.get_device_capability(index))
    else:
        capability = _cuda_capability(index)
    if type(n_cols) is not int:
        # A traced op's fake run passes a symbolic width, which cannot be hashed: match by equality.
        for (table_capability, width), warps in table.items():
            if table_capability == capability and width == n_cols:
                return warps
        return num_warps
    return table.get((capability, n_cols), num_warps)


HAS_CUDA_STREAM = False
try:
    import bitsandbytes as bnb

    # If an earlier import bitsandbytes died in __init__, CPython evicts only the parent from
    # sys.modules, so this retry re-runs __init__ without rebinding bnb.functional; import x.y as z
    # survives that, plain attribute access does not.
    import bitsandbytes.functional as bnb_functional
except Exception:
    # device_type.py already degrades to 16bit/full finetuning when bnb is missing (gfx906, whose
    # generic wheel has no kernels), so keep the import working and fail only if a 4bit path is entered.
    bnb = None
    bnb_functional = None


def _bnb_required(*args, **kwargs):
    raise RuntimeError(
        "Unsloth: 4bit QLoRA needs `bitsandbytes`, which is not installed. "
        "16bit LoRA and full finetuning work without it."
    )


if bnb is not None:
    # https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1330/files
    HAS_CUDA_STREAM = Version(bnb.__version__) > Version("0.43.3")
    get_ptr = bnb_functional.get_ptr
else:
    get_ptr = _bnb_required

if DEVICE_TYPE == "xpu":
    HAS_XPU_STREAM = True

if DEVICE_COUNT > 1:
    if DEVICE_TYPE in ("cuda", "hip"):
        torch_gpu_device = torch.cuda.device
    elif DEVICE_TYPE == "xpu":
        torch_gpu_device = torch.xpu.device
    elif DEVICE_TYPE == "npu":
        # Unbound without this, and rope_embedding imports it at module scope: ImportError.
        torch_gpu_device = torch.npu.device
else:
    from contextlib import nullcontext
    def torch_gpu_device(device):
        return nullcontext()


if DEVICE_TYPE == "xpu":
    _gpu_getCurrentRawStream = torch._C._xpu_getCurrentRawStream
elif DEVICE_TYPE == "mlx":

    def _gpu_getCurrentRawStream(_index = 0):
        return 0
elif hasattr(torch._C, "_cuda_getCurrentRawStream"):
    _gpu_getCurrentRawStream = torch._C._cuda_getCurrentRawStream
else:
    # CPU-only torch wheel: _get_tensor_stream only runs during real GPU work, so a no-op is safe.
    def _gpu_getCurrentRawStream(_index = 0):
        return 0


c_void_p = ctypes.c_void_p


def _get_tensor_stream(tensor: torch_Tensor) -> c_void_p:
    return c_void_p(_gpu_getCurrentRawStream(tensor.device.index))


# Import-time stream snapshots and the old scratch pair. The kernels now read the live stream, but
# these stay defined for external readers (e.g. tests/kaggle/t4_smoke/run_t4_smoke.py).
global CUDA_STREAMS
global XPU_STREAMS
global WEIGHT_BUFFERS
global ABSMAX_BUFFERS

# DEVICE_COUNT == 0 means no visible accelerator (CPU-only CI runner).
if DEVICE_TYPE == "xpu":
    if DEVICE_COUNT > 0:
        _XPU_STREAMS = {
            (index := torch.xpu.device(i).idx): ctypes.c_void_p(
                torch._C._xpu_getCurrentRawStream(index)
            )
            for i in range(DEVICE_COUNT)
        }
        XPU_STREAMS = [None] * (max(_XPU_STREAMS.keys()) + 1)
        WEIGHT_BUFFERS = [None] * (max(_XPU_STREAMS.keys()) + 1)
        ABSMAX_BUFFERS = [None] * (max(_XPU_STREAMS.keys()) + 1)
        for k, v in _XPU_STREAMS.items():
            XPU_STREAMS[k] = v
        XPU_STREAMS = tuple(XPU_STREAMS)
        del _XPU_STREAMS
    else:
        XPU_STREAMS = ()
        WEIGHT_BUFFERS = []
        ABSMAX_BUFFERS = []
elif DEVICE_TYPE in ("mlx", "npu"):
    # npu joins mlx: the else arm reads CUDA raw streams a NPU build has no runtime for.
    CUDA_STREAMS = ()
    XPU_STREAMS = ()
    WEIGHT_BUFFERS = []
    ABSMAX_BUFFERS = []
else:
    if DEVICE_COUNT > 0:
        # Each card's default stream at import, which torch represents as a NULL handle. Not queried: the first stream
        # query opens a CUDA context on the current card, GPU 0 in a worker that picks its card after import.
        CUDA_STREAMS = tuple(ctypes.c_void_p(None) for _ in range(DEVICE_COUNT))
        WEIGHT_BUFFERS = [None] * DEVICE_COUNT
        ABSMAX_BUFFERS = [None] * DEVICE_COUNT
    else:
        CUDA_STREAMS = ()
        WEIGHT_BUFFERS = []
        ABSMAX_BUFFERS = []

ctypes_c_int = ctypes.c_int
ctypes_c_int32 = ctypes.c_int32
# Same verdict device_type.py used to clear ALLOW_BITSANDBYTES, applied to the binds themselves:
# 0.45.5 leaves functional.lib = None when the native library fails to load, so these lookups
# would kill `import unsloth` instead of degrading to 16bit.
if bnb is None or not native_kernels_ready(bnb, DEVICE_TYPE):
    cdequantize_blockwise_fp32 = _bnb_required
    cdequantize_blockwise_fp16_nf4 = _bnb_required
    cdequantize_blockwise_bf16_nf4 = _bnb_required
    cdequantize_blockwise_fp32_nf4 = _bnb_required
    cgemm_4bit_inference_naive_fp16 = _bnb_required
    cgemm_4bit_inference_naive_bf16 = _bnb_required
else:
    cdequantize_blockwise_fp32 = bnb_functional.lib.cdequantize_blockwise_fp32
    cdequantize_blockwise_fp16_nf4 = bnb_functional.lib.cdequantize_blockwise_fp16_nf4
    cdequantize_blockwise_bf16_nf4 = bnb_functional.lib.cdequantize_blockwise_bf16_nf4
    cdequantize_blockwise_fp32_nf4 = bnb_functional.lib.cdequantize_blockwise_fp32_nf4

    if DEVICE_TYPE == "xpu":
        # xpu inference gemv, per bitsandbytes backends/xpu/ops.py#L115.
        cgemm_4bit_inference_naive_fp16 = bnb_functional.lib.cgemv_4bit_inference_fp16
        cgemm_4bit_inference_naive_bf16 = bnb_functional.lib.cgemv_4bit_inference_bf16
    else:
        cgemm_4bit_inference_naive_fp16 = bnb_functional.lib.cgemm_4bit_inference_naive_fp16
        cgemm_4bit_inference_naive_bf16 = bnb_functional.lib.cgemm_4bit_inference_naive_bf16


if DEVICE_TYPE == "xpu":
    torch_device_stream = torch.xpu.current_stream
elif DEVICE_TYPE == "npu":
    # RoPE synchronizes on this in its first forward, which would otherwise reach CUDA.
    torch_device_stream = torch.npu.current_stream
else:
    torch_device_stream = torch.cuda.current_stream

torch_mm = torch.mm
torch_mv = torch.mv
torch_matmul = torch.matmul
torch_addmm = torch.addmm
torch_empty = torch.empty
torch_float32 = torch.float32
torch_float16 = torch.float16
torch_bfloat16 = torch.bfloat16


if importlib.util.find_spec("torchao") is not None:
    try:
        from torchao.quantization import Float8Tensor
    except:
        import torchao
        if Version(torchao.__version__) >= Version("0.15.0"):
            print(
                f"Unsloth: `from torchao.quantization import Float8Tensor` failed on version={torchao.__version__}"
            )
        Float8Tensor = type(None)
else:
    Float8Tensor = type(None)


def float8_block_linear(
    X,
    W,
    bias = None,
):
    """X @ W.t() for a torchao Float8Tensor with 128 x 128 scales (load_in_fp8 = "block") through fp8_linear, as for an
    FP8 repository, else None. torchao's own kernel compiles and times 48 variants per weight shape and per power of
    two of rows, minutes in the first step of a model with many layer shapes."""
    if W.ndim != 2 or tuple(W.block_size) != (128, 128) or W.act_quant_kwargs is None:
        return None
    codes, scale = W.qdata, W.scale
    if _nvfp4_is_transposed_view(codes):
        # fp8_linear takes the scales in the stored layout and reads the orientation off the codes.
        scale = scale.t()
    if X.dtype not in (torch_bfloat16, torch_float16):
        X = X.to(torch_bfloat16)  # torchao's block kernel answers in bf16 too
    out = fp8_linear(X, codes, scale)
    return out if bias is None else out + bias.to(out.dtype)


def _fp8_add_operands(W, W_quant):
    """(codes, scales, block rows, block columns) of an FP8 LoRA base for fp8_linear_add, else None: a transposed
    weight (an input gradient, which does not need it), a weight-only Float8Tensor, a fixed input scale, or scales
    that do not fit the weight keep the base-then-LoRA order."""
    if isinstance(W, Float8Tensor):
        if W.ndim != 2 or W.act_quant_kwargs is None or W.qdata.dtype != torch.float8_e4m3fn:
            return None
        codes, scale, block = W.qdata, W.scale, tuple(W.block_size)
        if block == (1, W.shape[1]):
            block = (128, 128)
        elif block != (128, 128):
            return None
    else:
        codes, scale = W, W_quant
        if not isinstance(scale, torch_Tensor) or getattr(W, "input_scale_ub", None) is not None:
            return None
        block = getattr(W, "block_size", None) or getattr(scale, "block_size", None) or (128, 128)
    if codes.dim() != 2 or len(block) != 2 or _nvfp4_is_transposed_view(codes):
        return None
    n, k = int(block[0]), int(block[1])
    if not _is_per_row_scale(codes, scale):
        grid = (-(-codes.shape[0] // n), -(-codes.shape[1] // k))
        if scale.numel() != 1 and tuple(scale.shape) != grid or not _FP8_BLOCK_ADD:
            return None
    return codes, scale, n, k


def QUANT_STATE(W):
    return getattr(W, "quant_state", None)


# Only an FSDP2 all-gathered 4-bit weight loses quant_state, and its packed bytes are (N, 1): the getters
# gate _base_quant_state on that shape, per weight. Never on a process-global flag: dynamo guards on a
# global it reads, so preparing one FSDP2 QLoRA model recompiled every compiled dense LoRA forward (#13880).


def _base_quant_state(base_layer, W):
    """W's quant state, else its bitsandbytes Linear4bit's own copy of it. FSDP2 all-gathers the packed
    bytes into a plain Parameter that drops `quant_state`; read without it, the packed (N, 1) buffer
    would be taken for a dense weight."""
    W_quant = getattr(W, "quant_state", None)
    if W_quant is not None:
        return W_quant
    # Linear4bit keeps its copy as a plain attribute. getattr would go through nn.Module.__getattr__,
    # which raises and catches for every dense weight: 10x this function's cost on each LoRA forward.
    W_quant = base_layer.__dict__.get("quant_state", None)
    if (
        W_quant is None
        or getattr(W, "ndim", 0) != 2
        or W.shape[1] != 1
        or not any(cls.__name__ == "Linear4bit" for cls in type(base_layer).__mro__)
    ):
        return None
    return W_quant


# fp8 weight dtypes: a weight_scale / weight_scale_inv is only a quant state while the weight
# itself is still fp8. compressed-tensors layers expose an already-dequantized bf16 weight at
# forward time while keeping a weight_scale, and reading that as a quant state routes it into
# fast_gemv / fast_dequantize, which then reads a missing absmax and crashes.
_FP8_WEIGHT_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)


def _has_multiple_active_adapters(proj):
    # Adapter activation can change after the single-adapter fast paths are installed.
    adapters = getattr(proj, "active_adapters", None)
    if adapters is None:
        adapters = getattr(proj, "active_adapter", ())
    return not isinstance(adapters, str) and len(adapters) > 1


def _has_active_dora_adapter(proj):
    # DoRA rescales the output by lora_magnitude_vector, which the fast LoRA path never applies.
    magnitude = getattr(proj, "lora_magnitude_vector", None)
    if not magnitude or getattr(proj, "disable_adapters", True) or getattr(proj, "merged", False):
        return False
    adapters = getattr(proj, "active_adapters", None)
    if adapters is None:
        adapters = getattr(proj, "active_adapter", ())
    if isinstance(adapters, str):
        adapters = (adapters,)
    return any(adapter in magnitude for adapter in adapters)


def _has_non_lora_adapter(proj):
    # VeRA, LoHa, LoKr, IA3, OFT and AdaLoRA layers from peft.get_peft_model hold no lora_A Linears (#1385).
    modules = proj._modules
    return "base_layer" in modules and not isinstance(modules.get("lora_A"), torch.nn.ModuleDict)


def _has_active_lora_bias(proj):
    # PEFT lora_bias=True gives lora_B a bias, which the fast LoRA paths never add.
    lora_B = getattr(proj, "lora_B", None)
    if not lora_B or getattr(proj, "disable_adapters", True) or getattr(proj, "merged", False):
        return False
    adapters = getattr(proj, "active_adapters", None)
    if adapters is None:
        adapters = getattr(proj, "active_adapter", ())
    if isinstance(adapters, str):
        adapters = (adapters,)
    return any(adapter in lora_B and lora_B[adapter].bias is not None for adapter in adapters)


def _has_lora_dropout_module(proj):
    dropout = getattr(proj, "lora_dropout", None)
    if not dropout:
        return False
    adapters = getattr(proj, "active_adapters", None)
    if adapters is None:
        adapters = getattr(proj, "active_adapter", ())
    if isinstance(adapters, str):
        adapters = (adapters,)
    return any(
        adapter in dropout and type(dropout[adapter]) is not torch.nn.Identity
        for adapter in adapters
    )


def has_mxfp4_base(*projs):
    """A packed MXFP4 base that cannot hand its bytes to the fused LoRA kernels (they would then hold a 16-bit
    weight until backward): use PEFT. Bases with ``mxfp4_quant_state`` pass ``weight_packed`` + that state instead."""
    return any(
        getattr(type(base), "_unsloth_mxfp4_packed_linear", False)
        and getattr(type(base), "mxfp4_quant_state", None) is None
        for base in (getattr(p, "base_layer", p) for p in projs)
    )


def _packed_base(base_layer):
    """(weight_packed, quant state) of a packed MXFP4 base, else None; QAT fake-quantizes the decoded weight instead."""
    cls = type(base_layer)
    if (
        not getattr(cls, "_unsloth_mxfp4_packed_linear", False)
        or getattr(cls, "mxfp4_quant_state", None) is None
    ):
        return None
    if getattr(base_layer, "weight_fake_quantizer", None) is not None:
        return None
    return base_layer.weight_packed, base_layer.mxfp4_quant_state()


_QAT_MODULE_PREFIXES = ("torchao.quantization.qat.", "torchao.prototype.qat.")
_IS_QAT_LINEAR = {}


def _is_qat_linear(module):
    # torchao QAT linears fake-quantize the weight and / or input inside forward(); memoized per class.
    cls = type(module)
    is_qat = _IS_QAT_LINEAR.get(cls)
    if is_qat is None:
        is_qat = _IS_QAT_LINEAR[cls] = any(
            c.__module__.startswith(_QAT_MODULE_PREFIXES) for c in cls.__mro__
        )
    return is_qat


def _has_qat_linear(proj):
    # Decode reads raw weights, so QAT (base or adapter) must run the module forward.
    modules = proj._modules
    if _is_qat_linear(modules.get("base_layer", proj)):
        return True
    for name in ("lora_A", "lora_B"):
        adapters = modules.get(name)
        if adapters is not None:
            for module in adapters._modules.values():
                if _is_qat_linear(module):
                    return True
    return False


_IS_LLM_INT8_LINEAR = {}


def is_llm_int8_linear(layer):
    """bitsandbytes' 8-bit linear: `.weight` holds int8 codes whose row scales are kept beside it (SCB), so only its own
    forward can use it."""
    cls = type(layer)
    is_int8 = _IS_LLM_INT8_LINEAR.get(cls)
    if is_int8 is None:
        is_int8 = _IS_LLM_INT8_LINEAR[cls] = any(c.__name__ == "Linear8bitLt" for c in cls.__mro__)
    return is_int8


def _has_packed_qweight(proj):
    # GPTQ / AWQ keep a packed qweight and no dense .weight tensor: only their own forward can run them. LLM.int8's
    # .weight is a tensor, of codes.
    # Check the packed base first: reading .weight decodes the whole tensor.
    base_layer = proj._modules.get("base_layer", proj)
    if is_llm_int8_linear(base_layer):
        return True
    return _packed_base(base_layer) is None and not isinstance(
        getattr(base_layer, "weight", None), torch_Tensor
    )


def _fp8_lora_state(base_layer, W):
    """The fp8 frozen-base state (kernels/fp8_lora.py, float8_training with LoRA), refreshed if W changed."""
    state = base_layer.__dict__.get("_unsloth_fp8_lora")
    if state is None or W.requires_grad:
        return None
    if getattr(type(state), "_unsloth_int8_nf4", False):
        # W is the state's proxy; the codes follow the packed 4-bit master.
        return state.refresh(base_layer.weight)
    return state.refresh(W)


def _int8_nf4_proxy(base_layer, W):
    state = base_layer.__dict__.get("_unsloth_fp8_lora")
    if state is not None and getattr(type(state), "_unsloth_int8_nf4", False):
        if state.refresh(base_layer.weight).wq is not None:
            return state.proxy
    return W


def _is_packed_state(quant_state):
    return getattr(type(quant_state), "_unsloth_packed_weight_state", False)


def get_lora_parameters(proj):
    """Return (weight, weight quant_state, lora A, lora B, lora scale); with QAT the base layer and
    lora weights are also fake-quantized; tensor parallel projections (models/tp_native.py)
    return local shards of their DTensors."""
    localize = proj.__dict__.get("_unsloth_tp_local")
    if localize is not None:
        return localize(proj)
    # For DPO or disabled adapters.
    base_layer = getattr(proj, "base_layer", proj)
    packed = _packed_base(base_layer)
    W = base_layer.weight if packed is None else packed[0]
    if packed is None:
        W = _int8_nf4_proxy(base_layer, W)

    # Optionally apply fake quantization to base layer weights for QAT.
    if hasattr(base_layer, "weight_fake_quantizer"):
        weight_fake_quantizer = getattr(base_layer, "weight_fake_quantizer", None)
        if weight_fake_quantizer is not None:
            W = weight_fake_quantizer(W)

    W_quant = getattr(W, "quant_state", None)
    if W_quant is None:
        if getattr(W, "ndim", 0) == 2 and W.shape[1] == 1:
            W_quant = _base_quant_state(base_layer, W)
        # Only fall back to a weight_scale(_inv) when the weight is still fp8; a bf16 weight (a decompressed
        # compressed-tensors layer) must not carry a scale as its quant state or fast_gemv crashes.
        if W_quant is None and W.dtype in _FP8_WEIGHT_DTYPES:
            W_quant = getattr(base_layer, "weight_scale_inv", None)
            if W_quant is None:
                W_quant = getattr(base_layer, "weight_scale", None)

    if getattr(base_layer, "quant_method", None) == "fp8" or (
        # Kernels assume 128 x 128: tag other block sizes and multi-row one-column grids (else read as per-row).
        W.dtype in _FP8_WEIGHT_DTYPES
        and getattr(base_layer, "block_size", None) is not None
        and (
            list(base_layer.block_size) != [128, 128]
            or (getattr(W_quant, "ndim", 0) == 2 and W_quant.shape[1] == 1 and W_quant.numel() > 1)
        )
    ):
        W.block_size = getattr(base_layer, "block_size", None) or [128, 128]
        # A decompressed compressed-tensors layer keeps quant_method == "fp8" while its weight is back to
        # bf16, so it has no quant state to carry the block size.
        if W_quant is not None:
            W_quant.block_size = W.block_size

    if packed is not None:
        W_quant = packed[1]
    elif W_quant is None:
        W_quant = _fp8_lora_state(base_layer, W)

    if getattr(proj, "disable_adapters", True) or proj.merged:
        return W, W_quant, None, None, None

    adapter = getattr(proj, "active_adapters", None)
    if adapter is None:
        adapter = getattr(proj, "active_adapter", ("default"))
    if not isinstance(adapter, str):
        if len(adapter) > 1:
            raise ValueError("Unsloth: LoRA parameter extraction requires a single active adapter.")
        adapter = adapter[0]

    # Optionally apply fake quantization to lora weights for QAT.
    lora_A_linear = proj.lora_A[adapter]
    lora_B_linear = proj.lora_B[adapter]
    A = lora_A_linear.weight
    B = lora_B_linear.weight
    if hasattr(lora_A_linear, "weight_fake_quantizer"):
        lora_A_fake_quantizer = getattr(lora_A_linear, "weight_fake_quantizer", None)
        if lora_A_fake_quantizer is not None:
            A = lora_A_fake_quantizer(A)
    if hasattr(lora_B_linear, "weight_fake_quantizer"):
        lora_B_fake_quantizer = getattr(lora_B_linear, "weight_fake_quantizer", None)
        if lora_B_fake_quantizer is not None:
            B = lora_B_fake_quantizer(B)

    return (
        W,
        W_quant,
        A,
        B,
        proj.scaling[adapter],
    )


def get_lora_parameters_bias(proj, _master = False):
    localize = proj.__dict__.get("_unsloth_tp_local")
    if localize is not None:
        return localize(proj, bias = True)
    # For DPO or disabled adapters.
    base_layer = getattr(proj, "base_layer", proj)
    packed = _packed_base(base_layer)
    W = base_layer.weight if packed is None else packed[0]
    if packed is None and not _master:
        W = _int8_nf4_proxy(base_layer, W)

    W_quant = getattr(W, "quant_state", None)
    if W_quant is None:
        if getattr(W, "ndim", 0) == 2 and W.shape[1] == 1:
            W_quant = _base_quant_state(base_layer, W)
        # Only fall back to a weight_scale(_inv) when the weight is still fp8; a bf16 weight (a decompressed
        # compressed-tensors layer) must not carry a scale as its quant state or fast_gemv crashes.
        if W_quant is None and W.dtype in _FP8_WEIGHT_DTYPES:
            W_quant = getattr(base_layer, "weight_scale_inv", None)
            if W_quant is None:
                W_quant = getattr(base_layer, "weight_scale", None)

    if getattr(base_layer, "quant_method", None) == "fp8" or (
        # Kernels assume 128 x 128: tag other block sizes and multi-row one-column grids (else read as per-row).
        W.dtype in _FP8_WEIGHT_DTYPES
        and getattr(base_layer, "block_size", None) is not None
        and (
            list(base_layer.block_size) != [128, 128]
            or (getattr(W_quant, "ndim", 0) == 2 and W_quant.shape[1] == 1 and W_quant.numel() > 1)
        )
    ):
        W.block_size = getattr(base_layer, "block_size", None) or [128, 128]
        # A decompressed compressed-tensors layer keeps quant_method fp8 but has no quant state.
        if W_quant is not None:
            W_quant.block_size = W.block_size

    if packed is not None:
        W_quant = packed[1]
    elif W_quant is None:
        W_quant = _fp8_lora_state(base_layer, W)

    if getattr(proj, "disable_adapters", True) or proj.merged:
        return W, W_quant, None, None, None, base_layer.bias

    adapter = getattr(proj, "active_adapters", None)
    if adapter is None:
        adapter = getattr(proj, "active_adapter", ("default"))
    if not isinstance(adapter, str):
        if len(adapter) > 1:
            raise ValueError("Unsloth: LoRA parameter extraction requires a single active adapter.")
        adapter = adapter[0]

    return (
        W,
        W_quant,
        proj.lora_A[adapter].weight,
        proj.lora_B[adapter].weight,
        proj.scaling[adapter],
        base_layer.bias,
    )


def get_lora_master_parameters_bias(proj):
    base_layer = getattr(proj, "base_layer", proj)
    state = base_layer.__dict__.get("_unsloth_fp8_lora")
    if state is None or not getattr(type(state), "_unsloth_int8_nf4", False):
        return get_lora_parameters_bias(proj)
    # The state stays attached: a forward running beside the read still finds it.
    W, W_quant, A, B, s, bias = get_lora_parameters_bias(proj, _master = True)
    if W_quant is None or W_quant is state:
        W_quant = state.quant_state
    if W.device != state.device:
        W = W.data.to(state.device)
    return W, W_quant, A, B, s, bias


def _unpack_quant_state(quant_state):
    """(absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2) from a bnb
    4bit quant state, class or legacy list form. The nested fields are None (and blocksize2 0)
    when the absmax is not double quantized."""
    if type(quant_state) is not list:
        # New quant_state as a class, per TimDettmers/bitsandbytes#763.
        absmax = quant_state.absmax
        shape = quant_state.shape
        dtype = quant_state.dtype
        blocksize = quant_state.blocksize
        code = quant_state.code
        offset = quant_state.offset
        state2 = quant_state.state2
    else:
        # Old quant_state as a list of lists
        absmax, shape, dtype, blocksize, compressed_stats, _, code = quant_state
        offset, state2 = compressed_stats if compressed_stats is not None else (None, None)
    if state2 is None:
        return absmax, shape, dtype, blocksize, code, None, None, None, 0
    if type(state2) is list:
        absmax2, code2, blocksize2 = state2[0], state2[1], state2[2]
    else:
        absmax2, code2, blocksize2 = state2.absmax, state2.code, state2.blocksize
    if not isinstance(offset, torch_Tensor):
        offset = torch.tensor(offset, dtype = torch_float32, device = absmax.device)
    return absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2


def _quant_type(quant_state):
    if type(quant_state) is list:
        return quant_state[5]
    return getattr(quant_state, "quant_type", "nf4")


# Eager use_global_buffer scratch per (kind, device), default stream only (other streams, compiling
# and graph capture get fresh outputs); allocated outside inference mode so training can write it.
_SCRATCH = {}
_DEFAULT_STREAMS = {}


def _host_matmul_4bit(
    X,
    W,
    quant_state,
    out = None,
):
    """X @ W.T for a 4-bit weight on the CPU, via bitsandbytes."""
    packed = getattr(quant_state, "packing_format_for_cpu", False)
    result = bnb.matmul_4bit(X, W if packed else W.t(), quant_state = quant_state)
    return result if out is None else out.copy_(result.view(out.shape))


def _host_dequantize_4bit(
    W,
    quant_state,
    out = None,
):
    if getattr(quant_state, "packing_format_for_cpu", False):
        # CPU forwards repack the weight (AVX512-BF16): unpack on a copy of quant_state.
        if W.shape[0] != quant_state.shape[0]:
            W = W.t()
        W, quant_state = bnb_functional._convert_weight_packed_for_cpu_inverse(
            W, copy.copy(quant_state)
        )
    return bnb_functional.dequantize_4bit(W, quant_state, out = out)


def _can_use_scratch(device):
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return False
    default = _DEFAULT_STREAMS.get(device.index)
    if default is None:
        default = _DEFAULT_STREAMS[device.index] = torch.cuda.default_stream(device).cuda_stream
    return _gpu_getCurrentRawStream(device.index) == default


def _scratch(kind, device, numel, dtype):
    key = (kind, device.index)
    buffer = _SCRATCH.get(key)
    if buffer is None or buffer.dtype != dtype or buffer.numel() < numel:
        with torch.inference_mode(False):
            buffer = torch_empty(numel, dtype = dtype, device = device, requires_grad = False)
        _SCRATCH[key] = buffer
    return buffer[:numel]


# Compute capabilities _nf4_kernels_supported already read, by device index (CUDA).
_CAPABILITIES = {}


def _nf4_kernels_supported():
    # ptxas rejects their ld eviction hints below sm_70 (Maxwell, Pascal).
    if DEVICE_TYPE == "hip":
        return True
    for i in range(DEVICE_COUNT):
        _CAPABILITIES[i] = tuple(torch.cuda.get_device_capability(i))
    return all(_CAPABILITIES[i][0] >= 7 for i in range(DEVICE_COUNT))


# Fused NF4 kernels, traceable by torch.compile and on the live stream by construction.
# UNSLOTH_BNB_TRITON=0 keeps the bitsandbytes ctypes path.
_USE_NF4_KERNELS = False
_TRITON_GEMV_EAGER = False
_GEMV_MAX_ROWS = 1
_is_compiling = torch.compiler.is_compiling
# gfx1151 ROCm and NVIDIA L4: the Triton skinny decode linear (rocm_skinny_linear.py) where measured.
_ROCM_SKINNY_LINEAR = False
if (
    os.environ.get("UNSLOTH_ROCM_SKINNY_LINEAR", "1") != "0"
    if _is_rocm_torch(torch)
    else os.environ.get("UNSLOTH_CUDA_SKINNY_LINEAR", "1") != "0" and torch.version.cuda is not None
):
    try:
        from . import rocm_skinny_linear as _rocm_skinny
        if _rocm_skinny.triton is not None:
            _rocm_skinny_decode_linear = _rocm_skinny.skinny_decode_linear
            _rocm_skinny_supported = _rocm_skinny.skinny_linear_supported
            _ROCM_SKINNY_LINEAR = True
    except Exception:
        pass
_nf4_lora_linear = _gguf_lora_linear = _gguf_lora_prompt = _fp8_lora_linear = None


def _nf4_lora_takes(
    rows,
    index,
    lora = True,
):
    return lora and rows <= 16


if _is_rocm_torch(torch):
    try:
        from .nf4_lora_rows_hip import nf4_lora_linear as _nf4_lora_linear
        from .gguf_lora_rows_hip import fp8_lora_linear as _fp8_lora_linear
        from .gguf_lora_rows_hip import gguf_lora_linear as _gguf_lora_linear
        from .gguf_lora_rows_hip import gguf_lora_prompt as _gguf_lora_prompt
    except Exception:
        pass
elif torch.version.cuda is not None:
    try:
        from .nf4_lora_rows_cuda import (
            nf4_lora_linear as _nf4_lora_linear,
            takes as _nf4_lora_takes,
        )
    except Exception:
        pass
# Our own NF4 kernel on a T4: LoRA first, then the base onto it (_nf4_onto_lora). Calls that took it.
LORA_FIRST_STATS = {"calls": 0}


def _lora_first_decode(device, rows):
    # Only where the one launch kernel is on. An RTX 4060 Ti and an RTX 5060 Ti take 1% more time per one-row step.
    return (
        _CAPABILITIES.get(device.index) == (7, 5)
        and not _is_rocm_torch(torch)
        and _nf4_lora_takes(rows, device.index)
    )


_NF4_LORA_ROWS = 32
_INT8_DECODE = False
try:
    from . import int8_decode as _int8_decode_mod
    if _int8_decode_mod.enabled() and _int8_decode_mod.triton is not None:
        from .int8_lora import Int8LoRABaseState as _Int8LoRABaseState
        _int8_decode_for_state = _int8_decode_mod.decode_linear_for_state
        _INT8_DECODE = True
except Exception:
    pass
_current_device = torch.cuda.current_device
if (
    DEVICE_TYPE in ("cuda", "hip")
    and HAS_CUDA_STREAM
    and os.environ.get("UNSLOTH_BNB_TRITON", "1") != "0"
    and _nf4_kernels_supported()
):
    try:
        import triton
        from .nf4 import dequantize_nf4, dequantize_nf4_planned
        from .nf4_gemv import GEMV_MAX_ROWS as _GEMV_MAX_ROWS
        from .nf4_gemv import (
            gemv_nf4,
            gemv_nf4_planned,
            gemv_nf4_rows,
            gemv_nf4_rows_planned,
            triton_gemv_eager,
        )

        _USE_NF4_KERNELS = True
        # Eager decode uses the Triton GEMV where it is faster; compiled code always does.
        _TRITON_GEMV_EAGER = triton_gemv_eager()
    except Exception:
        pass


def _no_plan():
    return None


class _NF4Plan(list):
    # One weight's decode launch (see fast_dequantize). It holds a closure and the scratch buffer,
    # so copies and pickles of the model drop it and rebuild on first use.
    def __reduce__(self):
        return (_no_plan, ())


def _plan_inputs(quant_state):
    """Tensors a cached plan reads: in-place edits are seen, replaced tensors are not (see _same_inputs)."""
    state2 = quant_state.state2
    return (
        quant_state.absmax,
        quant_state.code,
        quant_state.offset,
        state2,
        getattr(state2, "absmax", None),
        getattr(state2, "code", None),
    )


def _same_inputs(inputs, quant_state):
    absmax, code, offset, state2, absmax2, code2 = inputs
    return (
        absmax is quant_state.absmax
        and code is quant_state.code
        and offset is quant_state.offset
        and state2 is quant_state.state2
        and (absmax2 is None or (absmax2 is state2.absmax and code2 is state2.code))
    )


# Set by unsloth.models.fsdp2_qlora on an FSDP2 all-gathered 4-bit weight.
_FSDP2_GATHERED = "_unsloth_fsdp2_gathered"


def _gathered_plan_hit(plan, W):
    """FSDP2 re-allocates an all-gathered weight at a new address, so a plan is reused only while
    its tensor and W (or a view like W.t()) keep the address and 16 byte alignment it was built
    for; else rebuilt."""
    address = W.data_ptr()
    if plan[6].data_ptr() != address or (address & 15) != (plan[0] & 15):
        return False
    gathered = W if W._base is None else W._base
    return getattr(gathered, _FSDP2_GATHERED, False)


def _nf4_kernels_failed(error):
    """A Triton compile failure on an untested GPU switches to the bitsandbytes kernels for good.
    False (re-raise) while tracing, for Dynamo's own exceptions (a graph break is not a kernel
    failure) and for out-of-memory, which the fallback would not fix."""
    global _USE_NF4_KERNELS
    if (
        torch.compiler.is_compiling()
        or isinstance(error, torch.cuda.OutOfMemoryError)
        or type(error).__module__.startswith("torch._dynamo")
    ):
        return False
    _USE_NF4_KERNELS = False
    print(
        f"Unsloth: fused NF4 kernels failed ({type(error).__name__}: {error}), using bitsandbytes."
    )
    return True


def _inference_mode_unless_traced(f):
    """inference_mode, except while compiling with grad on: AOT can't trace an inference-mode region and a
    dequant saved for backward can't be an inference tensor."""
    inference = torch.inference_mode()(f)

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        if torch.compiler.is_compiling() and torch.is_grad_enabled():
            return f(*args, **kwargs)
        return inference(*args, **kwargs)

    return wrapper


if DEVICE_TYPE == "xpu" and HAS_XPU_STREAM:

    @_inference_mode_unless_traced
    def fast_dequantize(
        W,
        quant_state = None,
        out = None,
        use_global_buffer = False,
        dtype = None,
    ):
        # TODO: After adding XPU BNB support, check this function
        if isinstance(W, Float8Tensor):
            return W.dequantize()
        if quant_state is None:
            return W
        if W.dtype == torch.float8_e4m3fn:
            return weight_dequant(W, quant_state, dtype or torch.bfloat16)
        if type(quant_state) is NVFP4QuantState:
            return nvfp4_dequantize(
                W, quant_state.scale, quant_state.global_scale, quant_state.dtype
            )
        absmax, shape, dtype, blocksize, _, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if code2 is None:
            return bnb_functional.dequantize_4bit(W, quant_state, out = out)
        device = W.device
        device_index = device.index
        # Live stream, as bitsandbytes' xpu ops read it; a snapshot ignores torch.xpu.stream().
        XPU_STREAM = _get_tensor_stream(W)

        n_elements_absmax = absmax.numel()
        if use_global_buffer:
            # Use same buffers for faster inference
            size = shape[0] * shape[1]
            global WEIGHT_BUFFERS
            global ABSMAX_BUFFERS
            WEIGHT_BUFFER = WEIGHT_BUFFERS[device_index]
            ABSMAX_BUFFER = ABSMAX_BUFFERS[device_index]
            if WEIGHT_BUFFER is None or WEIGHT_BUFFER.dtype != dtype:
                WEIGHT_BUFFERS[device_index] = WEIGHT_BUFFER = torch_empty(
                    size, dtype = dtype, device = device, requires_grad = False
                )
                ABSMAX_BUFFERS[device_index] = ABSMAX_BUFFER = torch_empty(
                    n_elements_absmax,
                    dtype = torch.float32,
                    device = device,
                    requires_grad = False,
                )

            if size > WEIGHT_BUFFER.numel():
                WEIGHT_BUFFER.resize_(size)
            if n_elements_absmax > ABSMAX_BUFFER.numel():
                ABSMAX_BUFFER.resize_(n_elements_absmax)

            out = WEIGHT_BUFFER[:size].view(shape)
            out_absmax = ABSMAX_BUFFER[:n_elements_absmax]
        else:
            if out is None:
                out = torch_empty(shape, dtype = dtype, device = device, requires_grad = False)
            else:
                assert out.shape == shape
                assert out.dtype == dtype
            out_absmax = torch_empty(
                n_elements_absmax,
                dtype = torch_float32,
                device = device,
                requires_grad = False,
            )

        ptr_out_absmax = get_ptr(out_absmax)
        with torch_gpu_device(device):
            cdequantize_blockwise_fp32(
                get_ptr(code2),
                get_ptr(absmax),
                get_ptr(absmax2),
                ptr_out_absmax,
                ctypes_c_int(blocksize2),
                ctypes_c_int(n_elements_absmax),
                XPU_STREAM,
            )
            out_absmax += offset

            # Kernel must match `out`'s dtype: bf16 bits in an fp32 buffer corrupt silently.
            fx = (
                cdequantize_blockwise_fp16_nf4
                if dtype == torch_float16
                else cdequantize_blockwise_fp32_nf4
                if dtype == torch_float32
                else cdequantize_blockwise_bf16_nf4
            )
            fx(
                get_ptr(None),
                get_ptr(W),
                ptr_out_absmax,
                get_ptr(out),
                ctypes_c_int(blocksize),
                ctypes_c_int(out.numel()),
                XPU_STREAM,
            )
        # Careful returning transposed data.
        is_transposed = True if W.shape[0] == 1 else False
        return out.t() if is_transposed else out

elif DEVICE_TYPE in ("cuda", "hip") and HAS_CUDA_STREAM:

    def _fast_dequantize_ctypes(
        W,
        quant_state,
        out = None,
        use_global_buffer = False,
    ):
        # bitsandbytes ctypes kernels, used when the NF4 kernels are unavailable or disabled.
        if W.is_cpu:
            return _host_dequantize_4bit(W, quant_state, out)
        absmax, shape, dtype, blocksize, _, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if code2 is None or dtype not in (torch_float16, torch_bfloat16):
            return bnb_functional.dequantize_4bit(W, quant_state, out = out)
        device = W.device
        # Each launch reads the live stream, so out_absmax += offset stays ordered between them.
        CUDA_STREAM = _get_tensor_stream(W)

        n_elements_absmax = absmax.numel()
        if out is not None:
            assert out.shape == shape
            assert out.dtype == dtype
        elif use_global_buffer and _can_use_scratch(device):
            out = _scratch("weight", device, shape[0] * shape[1], dtype).view(shape)
        else:
            out = torch_empty(shape, dtype = dtype, device = device, requires_grad = False)
        if use_global_buffer and _can_use_scratch(device):
            out_absmax = _scratch("absmax", device, n_elements_absmax, torch_float32)
        else:
            out_absmax = torch_empty(
                n_elements_absmax, dtype = torch_float32, device = device, requires_grad = False
            )

        ptr_out_absmax = get_ptr(out_absmax)
        with torch_gpu_device(device):
            cdequantize_blockwise_fp32(
                get_ptr(code2),
                get_ptr(absmax),
                get_ptr(absmax2),
                ptr_out_absmax,
                ctypes_c_int(blocksize2),
                ctypes_c_int(n_elements_absmax),
                CUDA_STREAM,
            )
            out_absmax += offset

            fx = (
                cdequantize_blockwise_fp16_nf4
                if dtype == torch_float16
                else cdequantize_blockwise_fp32_nf4
                if dtype == torch_float32
                else cdequantize_blockwise_bf16_nf4
            )
            fx(
                get_ptr(None),
                get_ptr(W),
                ptr_out_absmax,
                get_ptr(out),
                ctypes_c_int(blocksize),
                ctypes_c_int(out.numel()),
                CUDA_STREAM,
            )
        # Careful returning transposed data.
        is_transposed = True if W.shape[0] == 1 else False
        return out.t() if is_transposed else out

    def fast_dequantize(
        W,
        quant_state = None,
        out = None,
        use_global_buffer = False,
        dtype = None,
    ):
        if isinstance(W, Float8Tensor):
            return W.dequantize()
        if quant_state is None:
            return W
        if W.dtype == torch.float8_e4m3fn:
            return weight_dequant(W, quant_state, dtype or torch.bfloat16)
        if type(quant_state) is NVFP4QuantState:
            return nvfp4_dequantize(
                W, quant_state.scale, quant_state.global_scale, quant_state.dtype
            )
        if _quant_type(quant_state) != "nf4":
            # The NF4 kernels would decode an FP4 weight with the wrong codebook.
            return bnb_functional.dequantize_4bit(W, quant_state, out = out)
        if not _USE_NF4_KERNELS:
            return _fast_dequantize_ctypes(W, quant_state, out, use_global_buffer)
        device = W.device
        # Decode dequantizes each weight into the scratch buffer once per token: repeat the first
        # launch for this weight directly (see dequantize_nf4_planned).
        scratch = (
            out is None
            and use_global_buffer
            and not _is_compiling()  # first: tracing _current_device() adds a guard
            and device.index == _current_device()
            and _can_use_scratch(device)
        )
        if scratch and type(quant_state) is not list:
            plan = getattr(quant_state, "_unsloth_nf4_plan", None)
            if (
                plan is not None
                and (plan[0] == W.data_ptr() or _gathered_plan_hit(plan, W))
                and _same_inputs(plan[1], quant_state)
                and plan[2] is quant_state.dtype
            ):
                if _SCRATCH.get(("weight", device.index)) is plan[4]:
                    out = plan[5]
                else:
                    shape = quant_state.shape
                    out = _scratch("weight", device, shape[0] * shape[1], plan[2]).view(shape)
                    plan[4], plan[5] = _SCRATCH[("weight", device.index)], out
                try:
                    done = plan[3](out)
                except Exception:
                    done = False
                if done:
                    return out.t() if W.shape[0] == 1 else out
                quant_state._unsloth_nf4_plan = None
                out = None
        if W.is_cpu:
            return _host_dequantize_4bit(W, quant_state, out)
        absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if out is not None:
            assert out.shape == shape
            assert out.dtype == dtype
        elif use_global_buffer and _can_use_scratch(device):
            out = _scratch("weight", device, shape[0] * shape[1], dtype).view(shape)
        try:
            if (
                scratch
                and dtype in (torch_float16, torch_bfloat16, torch_float32)
                and blocksize & (blocksize - 1) == 0
                and (code2 is None or blocksize2 & (blocksize2 - 1) == 0)
            ):
                # Launches once; the scratch buffer always starts 16 byte aligned, as reruns need.
                rerun = dequantize_nf4_planned(
                    W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, out
                )
                if rerun is not None and type(quant_state) is not list:
                    quant_state._unsloth_nf4_plan = _NF4Plan(
                        [
                            W.data_ptr(),
                            _plan_inputs(quant_state),
                            dtype,
                            rerun,
                            _SCRATCH.get(("weight", device.index)),
                            out,
                            W,
                        ]
                    )
            else:
                out = dequantize_nf4(
                    W,
                    absmax,
                    code2,
                    absmax2,
                    offset,
                    code,
                    blocksize,
                    blocksize2,
                    shape,
                    dtype,
                    out = out,
                )
        except Exception as error:
            if not _nf4_kernels_failed(error):
                raise
            return _fast_dequantize_ctypes(W, quant_state, out, use_global_buffer)
        # Careful returning transposed data.
        is_transposed = True if W.shape[0] == 1 else False
        return out.t() if is_transposed else out

else:

    @_inference_mode_unless_traced
    def fast_dequantize(
        W,
        quant_state = None,
        out = None,
        use_global_buffer = False,
        dtype = None,
    ):
        if isinstance(W, Float8Tensor):
            return W.dequantize()
        if quant_state is None:
            return W
        if W.dtype == torch.float8_e4m3fn:
            return weight_dequant(W, quant_state, dtype or torch.bfloat16)
        if type(quant_state) is NVFP4QuantState:
            return nvfp4_dequantize(
                W, quant_state.scale, quant_state.global_scale, quant_state.dtype
            )
        if type(quant_state) is not list:
            # New quant_state as a class, per https://github.com/TimDettmers/bitsandbytes/pull/763
            absmax = quant_state.absmax
            shape = quant_state.shape
            dtype = quant_state.dtype
            blocksize = quant_state.blocksize
            offset = quant_state.offset
            state2 = quant_state.state2
            absmax2 = state2.absmax
            code2 = state2.code
            blocksize2 = state2.blocksize
        else:
            absmax, shape, dtype, blocksize, compressed_stats, _, _ = quant_state
            offset, state2 = compressed_stats
            absmax2, code2, blocksize2, _, _, _, _ = state2
        pass

        n_elements_absmax = absmax.numel()
        device = W.device

        if out is None:
            out = torch_empty(shape, dtype = dtype, device = device, requires_grad = False)
        else:
            assert out.shape == shape
            assert out.dtype == dtype
        out_absmax = torch_empty(
            n_elements_absmax, dtype = torch_float32, device = device, requires_grad = False
        )

        ptr_out_absmax = get_ptr(out_absmax)
        cdequantize_blockwise_fp32(
            get_ptr(code2),
            get_ptr(absmax),
            get_ptr(absmax2),
            ptr_out_absmax,
            ctypes_c_int(blocksize2),
            ctypes_c_int(n_elements_absmax),
        )
        out_absmax += offset

        fx = (
            cdequantize_blockwise_fp16_nf4
            if dtype == torch_float16
            else cdequantize_blockwise_fp32_nf4
            if dtype == torch_float32
            else cdequantize_blockwise_bf16_nf4
        )
        fx(
            get_ptr(None),
            get_ptr(W),
            ptr_out_absmax,
            get_ptr(out),
            ctypes_c_int(blocksize),
            ctypes_c_int(out.numel()),
        )

        # Careful returning transposed data.
        is_transposed = True if W.shape[0] == 1 else False
        return out.t() if is_transposed else out

    pass


if DEVICE_TYPE == "xpu" and HAS_XPU_STREAM:

    def fast_gemv(
        X,
        W,
        quant_state,
        out = None,
    ):
        if quant_state is None:
            return torch_matmul(X, W, out = out)
        # Fast X @ W where seq_len == 1, from bitsandbytes functional.py#L1469 and TimDettmers/bitsandbytes#763.
        _, q_len, hd = X.shape
        absmax, shape, dtype, blocksize, stats, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if shape[1] % blocksize != 0:
            # The gemv kernel needs each weight row to start a new block (bitsandbytes' xpu gemm_4bit checks too).
            return torch_matmul(X, fast_dequantize(W, quant_state, dtype = X.dtype).t(), out = out)
        device = W.device
        XPU_STREAM = _get_tensor_stream(W)

        bout = shape[0]

        if out is None:
            out = torch_empty(
                (
                    1,
                    1,
                    bout,
                ),
                dtype = dtype,
                device = device,
            )

        # The xpu gemv takes m = 1, n = rows (the CUDA one is transposed).
        m = 1
        n = shape[0]
        k = shape[1]
        lda = shape[0]
        ldc = shape[0]
        ldb = (hd + 1) // 2
        m = ctypes_c_int32(m)
        n = ctypes_c_int32(n)
        k = ctypes_c_int32(k)
        lda = ctypes_c_int32(lda)
        ldb = ctypes_c_int32(ldb)
        ldc = ctypes_c_int32(ldc)

        with torch_gpu_device(device):
            if code2 is not None:
                df = torch_empty(absmax.shape, dtype = torch_float32, device = device)
                cdequantize_blockwise_fp32(
                    get_ptr(code2),
                    get_ptr(absmax),
                    get_ptr(absmax2),
                    get_ptr(df),
                    ctypes_c_int(blocksize2),
                    ctypes_c_int(df.numel()),
                    XPU_STREAM,
                )
                df += offset
                absmax = df

            fx = (
                cgemm_4bit_inference_naive_fp16
                if dtype == torch_float16
                else cgemm_4bit_inference_naive_bf16
            )

            blocksize = ctypes_c_int32(blocksize)
            fx(
                m,
                n,
                k,
                get_ptr(X),
                get_ptr(W),
                get_ptr(absmax),
                get_ptr(stats),
                get_ptr(out),
                lda,
                ldb,
                ldc,
                blocksize,
                XPU_STREAM,
            )

        return out

elif DEVICE_TYPE in ("cuda", "hip") and HAS_CUDA_STREAM:

    def _fast_gemv_ctypes(
        X,
        W,
        quant_state,
        out = None,
    ):
        # Fast X @ W where seq_len == 1, from bitsandbytes functional.py#L1469 and TimDettmers/bitsandbytes#763.
        if W.is_cpu:
            return _host_matmul_4bit(X, W, quant_state, out)
        _, q_len, hd = X.shape
        absmax, shape, dtype, blocksize, stats, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if shape[1] % blocksize != 0:
            # The gemv kernels assume each weight row starts a new quantization block.
            return torch_matmul(X, fast_dequantize(W, quant_state, dtype = X.dtype).t(), out = out)
        if out is not None and not out.is_contiguous():
            # cgemm_4bit_inference stores flat rows through the raw pointer.
            result = _fast_gemv_ctypes(X, W, quant_state)
            dst = out if out.numel() == result.numel() else out[: result.shape[0]]
            dst.copy_(result.view(dst.shape))
            return out
        device = W.device
        CUDA_STREAM = c_void_p(_gpu_getCurrentRawStream(device.index))

        bout = shape[0]

        if out is None:
            out = torch_empty(
                (
                    1,
                    1,
                    bout,
                ),
                dtype = dtype,
                device = device,
            )

        n = 1
        m = shape[0]
        k = shape[1]
        lda = shape[0]
        ldc = shape[0]
        ldb = (hd + 1) // 2
        m = ctypes_c_int32(m)
        n = ctypes_c_int32(n)
        k = ctypes_c_int32(k)
        lda = ctypes_c_int32(lda)
        ldb = ctypes_c_int32(ldb)
        ldc = ctypes_c_int32(ldc)

        with torch_gpu_device(device):
            if code2 is not None:
                df = torch_empty(absmax.shape, dtype = torch_float32, device = device)
                cdequantize_blockwise_fp32(
                    get_ptr(code2),
                    get_ptr(absmax),
                    get_ptr(absmax2),
                    get_ptr(df),
                    ctypes_c_int(blocksize2),
                    ctypes_c_int(df.numel()),
                    CUDA_STREAM,
                )
                df += offset
                absmax = df

            fx = (
                cgemm_4bit_inference_naive_fp16
                if dtype == torch_float16
                else cgemm_4bit_inference_naive_bf16
            )

            blocksize = ctypes_c_int32(blocksize)
            fx(
                m,
                n,
                k,
                get_ptr(X),
                get_ptr(W),
                get_ptr(absmax),
                get_ptr(stats),
                get_ptr(out),
                lda,
                ldb,
                ldc,
                blocksize,
                CUDA_STREAM,
            )

        return out

    def fast_gemv(
        X,
        W,
        quant_state,
        out = None,
    ):
        if quant_state is None:
            return torch_matmul(X, W, out = out)
        if not _USE_NF4_KERNELS or not (_TRITON_GEMV_EAGER or _is_compiling()):
            return _fast_gemv_ctypes(X, W, quant_state, out)
        # Eager decode runs every weight once per token: repeat the first launch for this weight
        # directly (see gemv_nf4_planned).
        eager = (
            not _is_compiling()
            and type(quant_state) is not list
            and X.is_contiguous()
            and X.device.index == _current_device()
        )
        if eager:
            plan = getattr(quant_state, "_unsloth_gemv_plan", None)
            if (
                plan is not None
                and plan[0] == W.data_ptr()
                and _same_inputs(plan[1], quant_state)
                and plan[2] is X.dtype
                and X.data_ptr() & 15 == plan[3]
                and X.numel() == plan[6]
                and (
                    out is None
                    or (
                        out.dtype is X.dtype
                        and out.is_contiguous()
                        and out.numel() >= plan[4]
                        and out.data_ptr() & 15 == 0
                        and out.get_device() == X.get_device()
                    )
                )
            ):
                if out is None:
                    out = torch_empty((1, 1, plan[4]), dtype = X.dtype, device = X.device)
                try:
                    done = plan[5](X, out)
                except Exception:
                    done = False
                if done:
                    return out
                quant_state._unsloth_gemv_plan = None
        if W.is_cpu:
            return _host_matmul_4bit(X, W, quant_state, out)
        absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if out is not None:
            m_rows = X.numel() // int(shape[1])
            if not isinstance(m_rows, torch.SymInt) and out.numel() < m_rows * int(shape[0]):
                raise ValueError("Unsloth: fast_gemv out has the wrong size")
        if shape[1] % blocksize != 0:
            # The gemv kernels assume each weight row starts a new quantization block.
            return torch_matmul(X, fast_dequantize(W, quant_state, dtype = X.dtype).t(), out = out)
        try:
            if (
                eager
                and X.dim() == 3
                and X.shape[0] == 1
                and X.shape[1] == 1
                and (
                    out is None
                    or (
                        out.dtype is X.dtype
                        and out.is_contiguous()
                        and out.numel() >= int(shape[0])
                        and out.data_ptr() & 15 == 0
                        and out.get_device() == X.get_device()
                    )
                )
            ):
                if out is None:
                    out = torch_empty((1, 1, int(shape[0])), dtype = X.dtype, device = X.device)
                # Launches once.
                rerun = gemv_nf4_planned(
                    X, W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, out
                )
                if rerun is not None:
                    quant_state._unsloth_gemv_plan = _NF4Plan(
                        [
                            W.data_ptr(),
                            _plan_inputs(quant_state),
                            X.dtype,
                            X.data_ptr() & 15,
                            int(shape[0]),
                            rerun,
                            int(shape[1]),
                        ]
                    )
                return out
            return gemv_nf4(
                X,
                W,
                absmax,
                code2,
                absmax2,
                offset,
                code,
                blocksize,
                blocksize2,
                shape,
                dtype,
                out = out,
            )
        except Exception as error:
            if not _nf4_kernels_failed(error):
                raise
            return _fast_gemv_ctypes(X, W, quant_state, out)

else:

    def fast_gemv(
        X,
        W,
        quant_state,
        out = None,
    ):
        if quant_state is None:
            return torch_matmul(X, W, out = out)
        # Fast X @ W where seq_len == 1, from bitsandbytes functional.py#L1469 and TimDettmers/bitsandbytes#763.
        _, q_len, hd = X.shape

        if type(quant_state) is not list:
            absmax = quant_state.absmax
            shape = quant_state.shape
            dtype = quant_state.dtype
            blocksize = quant_state.blocksize
            stats = quant_state.code
            offset = quant_state.offset
            state2 = quant_state.state2
            absmax2 = state2.absmax
            code2 = state2.code
            blocksize2 = state2.blocksize
        else:
            absmax, shape, dtype, blocksize, compressed_stats, quant_type, stats = quant_state
            offset, state2 = compressed_stats
            absmax2, code2, blocksize2, _, _, _, _ = state2
        pass
        bout = shape[0]
        device = W.device

        if out is None:
            out = torch_empty(
                (
                    1,
                    1,
                    bout,
                ),
                dtype = dtype,
                device = device,
            )

        n = 1
        m = shape[0]
        k = shape[1]
        lda = shape[0]
        ldc = shape[0]
        ldb = (hd + 1) // 2
        m = ctypes_c_int32(m)
        n = ctypes_c_int32(n)
        k = ctypes_c_int32(k)
        lda = ctypes_c_int32(lda)
        ldb = ctypes_c_int32(ldb)
        ldc = ctypes_c_int32(ldc)

        df = torch_empty(absmax.shape, dtype = torch_float32, device = device)
        cdequantize_blockwise_fp32(
            get_ptr(code2),
            get_ptr(absmax),
            get_ptr(absmax2),
            get_ptr(df),
            ctypes_c_int(blocksize2),
            ctypes_c_int(df.numel()),
        )
        df += offset
        absmax = df

        fx = (
            cgemm_4bit_inference_naive_fp16
            if dtype == torch_float16
            else cgemm_4bit_inference_naive_bf16
        )

        blocksize = ctypes_c_int32(blocksize)
        fx(
            m,
            n,
            k,
            get_ptr(X),
            get_ptr(W),
            get_ptr(absmax),
            get_ptr(stats),
            get_ptr(out),
            lda,
            ldb,
            ldc,
            blocksize,
        )

        return out

    pass


from .int4_packed import (
    Int4QuantState,
    int4_dequantize_weight as _int4_dequantize_weight,
    int4_matmul as _int4_matmul,
)

if DEVICE_TYPE in ("cuda", "hip") and HAS_CUDA_STREAM and getattr(bnb, "__unsloth_shim__", False):
    # Unsloth's bitsandbytes stand-in has no native library: the paths that would call bitsandbytes'
    # ctypes kernels (UNSLOTH_BNB_TRITON=0, pre-Volta GPUs, a failed Triton compile) use its torch
    # dequantize, never Triton again.
    def _shim_quant_state(quant_state):
        if type(quant_state) is not list:
            return quant_state
        absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        state2 = None
        if code2 is not None:
            state2 = bnb_functional.QuantState(
                absmax = absmax2, code = code2, blocksize = blocksize2, dtype = torch_float32
            )
        return bnb_functional.QuantState(
            absmax = absmax,
            shape = shape,
            code = code,
            blocksize = blocksize,
            quant_type = _quant_type(quant_state),
            dtype = dtype,
            offset = offset if code2 is not None else None,
            state2 = state2,
        )

    def _shim_dequantize(
        W,
        quant_state,
        out = None,
    ):
        quant_state = _shim_quant_state(quant_state)
        return bnb_functional._dequantize_4bit_impl(
            W.reshape(-1, 1), quant_state, out = out, use_triton = False
        )

    def _fast_dequantize_ctypes(
        W,
        quant_state,
        out = None,
        use_global_buffer = False,
    ):
        out = _shim_dequantize(W, quant_state, out = out)
        # Careful returning transposed data, as the other paths do.
        return out.t() if W.shape[0] == 1 else out

    def _fast_gemv_ctypes(
        X,
        W,
        quant_state,
        out = None,
    ):
        W = _shim_dequantize(W, quant_state).to(X.dtype)
        return torch_matmul(X, W.t(), out = out)


_fast_dequantize_bnb = fast_dequantize
_fast_gemv_bnb = fast_gemv


def fast_dequantize(
    W,
    quant_state = None,
    out = None,
    use_global_buffer = False,
    dtype = None,
):
    # dtype only steers the FP8 dequant (default bf16); every other format keeps its own dtype.
    quant_type = type(quant_state)
    if quant_type is Int4QuantState:
        return _int4_dequantize_weight(W, quant_state)
    # A packed MXFP4 base hands in weight_packed (or its .t()) with a decoder as the quant state.
    if getattr(quant_type, "_unsloth_packed_weight_state", False):
        return quant_state.dequantize(W)
    return _fast_dequantize_bnb(
        W, quant_state, out = out, use_global_buffer = use_global_buffer, dtype = dtype
    )


def fast_gemv(
    X,
    W,
    quant_state,
    out = None,
):
    if type(quant_state) is Int4QuantState:
        return _int4_matmul(X, W, quant_state, out = out)
    return _fast_gemv_bnb(X, W, quant_state, out = out)


def _quant_state_dtype(quant_state):
    if type(quant_state) is list:
        return quant_state[2]
    return getattr(quant_state, "dtype", None)


# Max GEMV decode rows per compute capability, from end-to-end decode A/Bs (#2798). Fixed, not timed, so
# decoding is reproducible; others dequantize. UNSLOTH_GEMV_MAX_ROWS overrides where the Triton GEMV runs.
# sm86: measured on an RTX 3070; A10 / A40 / RTX A6000 unmeasured, so GeForce only.
_GEMV_ROWS_BY_ARCH = {(7, 5): 4, (8, 0): 2, (8, 6): 4, (8, 9): 4, (12, 0): 4}
_GEMV_ROWS_GEFORCE_ONLY = {(8, 6)}
_GEMV_ROWS_CAP = {}
# Rows from which bnb gemm_4bit replaces the GEMV (default: above the cap). T4 used it from 4 rows until the
# GEMV dequantized each tile once for all rows: Colab T4 Llama-3.2-3B decode at 4 rows, 115 vs 92 tok/s.
_GEMV_ROWS_BNB_FROM_BY_ARCH = {}
_GEMV_ROWS_BNB_FROM = {}


def _gemv_rows_cap(device):
    index = device.index
    cap = _GEMV_ROWS_CAP.get(index)
    if cap is None:
        if "UNSLOTH_GEMV_MAX_ROWS" in os.environ:
            cap = _GEMV_MAX_ROWS
            bnb_from = cap + 1
        else:
            try:
                # ROCm reports gfx versions here (gfx1200 is (12, 0)), so the table is CUDA only.
                arch = None if _is_rocm_torch(torch) else torch.cuda.get_device_capability(device)
                if arch in _GEMV_ROWS_GEFORCE_ONLY and not _is_geforce_device(device):
                    arch = None
            except Exception:
                arch = None
            cap = min(_GEMV_MAX_ROWS, _GEMV_ROWS_BY_ARCH.get(arch, 1))
            bnb_from = _GEMV_ROWS_BNB_FROM_BY_ARCH.get(arch, cap + 1)
        _GEMV_ROWS_BNB_FROM[index] = bnb_from
        _GEMV_ROWS_CAP[index] = cap
    return cap


# bitsandbytes >= 0.50 fused 4-bit GEMM above the GEMV cap: faster end to end only where the GPU, not the
# launch loop, bounds decode (T4; slower on A100). UNSLOTH_BNB_GEMM_4BIT=0 off, =1 any arch and dtype.
# gfx1151 (ROCm): bitsandbytes 0.51 fuses 2 to 512 rows (its own cap) and beats dequantize + GEMM there (Qwen3-4B / 8B
# projections, bf16 and fp16; 2x+ to 64 rows, 1.8x for 8B at 512, 4B bf16 5% slower at 512 only); 0.50 fuses only up
# to 8 rows and dequantizes the rest about 2x slower than Unsloth, so follow bitsandbytes' choice there.
# sm89 at <= _BNB_GEMM_4BIT_SM89_MAX_GBS (L4): 2 to 64 rows, bf16 too, only where bitsandbytes' own heuristic
# fuses (its dequantize fallback is slower than ours). Faster memory loses at more rows: RTX 4090 at 16 rows.
# sm86 GeForce (RTX 3090): above the GEMV cap up to 16 rows, bf16 too, where bitsandbytes fuses; A10 / A40 / RTX A6000 unmeasured.
# sm120 GeForce (RTX 5090, Qwen3-4B QLoRA decode, bf16): above the GEMV cap up to 8 rows, 6.6% faster end to end at
# batch 8 and 1.1% slower at 16, where bitsandbytes fuses: smaller cards (RTX 5050 to 5080, <= 84 SMs) dequantize
# small weights in bitsandbytes (slower than ours); RTX PRO Blackwell unmeasured.
# Per CUDA arch: (most rows, bf16 too, follow bitsandbytes' fused-or-dequantize choice).
_BNB_GEMM_4BIT_ARCH_RULES = {
    (7, 5): (16, False, False),
    (8, 6): (16, True, True),
    (8, 9): (64, True, True),
    (12, 0): (8, True, True),
}
_BNB_GEMM_4BIT_SM89_MAX_GBS = 400
_BNB_GEMM_4BIT_ARCHS = set(_BNB_GEMM_4BIT_ARCH_RULES)
_BNB_GEMM_4BIT_ROCM_RULE = (512, True, True)
# UNSLOTH_BNB_GEMM_4BIT=1 on any other arch.
_BNB_GEMM_4BIT_OTHER_RULE = (16, True, False)
_BNB_GEMM_4BIT_MAX_ROWS = max(
    _BNB_GEMM_4BIT_ROCM_RULE[0], *(r[0] for r in _BNB_GEMM_4BIT_ARCH_RULES.values())
)
_BNB_GEMM_4BIT_SHIM_ROWS = 16
_BNB_GEMM_4BIT_ROCM_ARCHS = ("gfx1151",)
# sm75 has fp16 MMA only: bitsandbytes itself dequantizes bf16 batches of 8+ there.
_BNB_GEMM_4BIT_DTYPES = (torch.float16,)
# None = undecided; False lets fast_linear_forward skip the check.
_BNB_GEMM_4BIT = None
_BNB_GEMM_4BIT_DEVICE = {}


def _bnb_gemm_4bit_arch_ok(device, unknown = False):
    """unknown: the answer for an sm89 card whose bandwidth cannot be read yet (no CUDA context there)."""
    if os.environ.get("UNSLOTH_BNB_GEMM_4BIT") == "1":
        return True
    if _is_rocm_torch(torch):
        # ROCm reports gfx versions as capabilities (gfx1151 is (11, 5)): match the arch name instead.
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        return arch in _BNB_GEMM_4BIT_ROCM_ARCHS
    cap = tuple(torch.cuda.get_device_capability(device))
    if cap not in _BNB_GEMM_4BIT_ARCHS:
        return False
    if cap == (8, 9):
        gbs = _memory_gbs(device)
        if gbs is None:
            return unknown
        return gbs <= _BNB_GEMM_4BIT_SM89_MAX_GBS
    if cap in ((8, 6), (12, 0)):
        return _is_geforce_device(device)
    return True


def _is_geforce_device(device):
    try:
        return "GEFORCE" in torch.cuda.get_device_name(device).upper()
    except Exception:
        return False


def _memory_gbs(device):
    """Peak DRAM bandwidth in GB/s from the reported memory clock (kHz, double data rate) and bus width, or None."""
    try:
        props = torch.cuda.get_device_properties(device)
        bus_bits = int(props.memory_bus_width)
        index = torch.cuda._get_device_index(device, optional = True)
        # memory_clock_rate reads the current device (torch 2.10-2.14). Switching to a GPU without a CUDA
        # context would create one there (and torch's lazy switch back leaves that GPU current): unknown instead.
        if not torch.cuda.is_available() or torch.cuda.current_device() == index:
            clock_khz = int(props.memory_clock_rate)
        elif torch._C._cuda_hasPrimaryContext(index):
            with torch.cuda.device(index):
                clock_khz = int(props.memory_clock_rate)
        else:
            return None
    except Exception:
        return None
    if clock_khz <= 0 or bus_bits <= 0:
        return None
    return 2 * clock_khz * 1e3 * bus_bits / 8 / 1e9


def _bnb_gemm_4bit_device_ok(device):
    index = device.index
    ok = _BNB_GEMM_4BIT_DEVICE.get(index)
    if ok is None:
        try:
            ok = _bnb_gemm_4bit_arch_ok(device)
        except Exception:
            ok = False
        _BNB_GEMM_4BIT_DEVICE[index] = ok
    return ok


_BNB_GEMM_4BIT_RULE = {}


def _bnb_gemm_4bit_device_rule(device):
    """(most rows, bf16 too, follow bitsandbytes' choice) on an eligible device (_bnb_gemm_4bit_device_ok)."""
    index = device.index
    rule = _BNB_GEMM_4BIT_RULE.get(index)
    if rule is None:
        rule = _BNB_GEMM_4BIT_OTHER_RULE
        try:
            if _is_rocm_torch(torch):
                arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
                if arch in _BNB_GEMM_4BIT_ROCM_ARCHS:
                    rule = _BNB_GEMM_4BIT_ROCM_RULE
                    # Forced on: every shape up to the rows fused, as on a CUDA table arch.
                    if os.environ.get("UNSLOTH_BNB_GEMM_4BIT") == "1":
                        rule = (rule[0], True, False)
            else:
                cap = tuple(torch.cuda.get_device_capability(device))
                gbs = _memory_gbs(device) if cap == (8, 9) else None
                forced = os.environ.get("UNSLOTH_BNB_GEMM_4BIT") == "1"
                # Forced on, an sm89 card the bandwidth rule rejects gets the 16-row rule, not 64, and a non
                # GeForce sm86 / sm120 card (A10, RTX PRO 6000) not the GeForce one.
                if (
                    cap in _BNB_GEMM_4BIT_ARCHS
                    and not (cap == (8, 9) and (gbs is None or gbs > _BNB_GEMM_4BIT_SM89_MAX_GBS))
                    and not (forced and cap in ((8, 6), (12, 0)) and not _is_geforce_device(device))
                ):
                    rule = _BNB_GEMM_4BIT_ARCH_RULES.get(cap, rule)
                    if forced:
                        rule = (rule[0], True, False)
        except Exception:
            pass
        _BNB_GEMM_4BIT_RULE[index] = rule
    return rule


def _bnb_picks_fused(X, quant_state, rows):
    """bitsandbytes' fused-or-dequantize choice, cached per device (QuantStates move between GPUs in place)."""
    picks = getattr(quant_state, "_unsloth_bnb_picks", None)
    key = (X.device.index, rows, X.dtype)
    take = None if picks is None else picks.get(key)
    if take is None:
        try:
            from bitsandbytes.backends.cuda import ops as _bnb_cuda_ops

            N, K = int(quant_state.shape[0]), int(quant_state.shape[-1])
            # gemm_4bit dequantizes itself above its row cap (ROCm: 256 on 0.50, 512 on 0.51).
            max_m = getattr(_bnb_cuda_ops, "_gemm_4bit_custom_max_m", None)
            take = (max_m is None or rows <= max_m) and bool(
                _bnb_cuda_ops._gemm_4bit_use_custom_fn(X.device.index, X.dtype, rows, N, K)
            )
        except Exception:
            take = False
        if picks is None or len(picks) > 256:
            picks = {}
            try:
                quant_state._unsloth_bnb_picks = picks
            except Exception:
                return take
        picks[key] = take
    return take


def _bnb_gemm_4bit_ok(X, W, quant_state):
    global _BNB_GEMM_4BIT, _BNB_GEMM_4BIT_DTYPES
    # Before the lazy setup: dynamo cannot trace torch.cuda.device_count().
    if _is_compiling() or torch.is_grad_enabled():
        return False
    if _BNB_GEMM_4BIT is None:
        if os.environ.get("UNSLOTH_BNB_GEMM_4BIT") == "1" or _is_rocm_torch(torch):
            _BNB_GEMM_4BIT_DTYPES = (torch.float16, torch.bfloat16)
        try:
            _BNB_GEMM_4BIT = (
                bnb is not None
                and os.environ.get("UNSLOTH_BNB_GEMM_4BIT") != "0"
                and hasattr(torch.ops.bitsandbytes, "gemm_4bit")
                # A context-free sm89 card counts: its per-device check decides on the first call there.
                and any(
                    _bnb_gemm_4bit_arch_ok(i, unknown = True)
                    for i in range(torch.cuda.device_count())
                )
            )
        except Exception:
            _BNB_GEMM_4BIT = False
    # Before any raw pointer and before the per-device cache, which a fake CUDA input must not settle.
    if not (_BNB_GEMM_4BIT and X.is_cuda) or _shim_rows_declined(X, W):
        return False
    if not _bnb_gemm_4bit_device_ok(X.device):
        return False
    rows_max, bf16_ok, ask_bnb = _bnb_gemm_4bit_device_rule(X.device)
    rows = X.numel() // X.shape[-1]
    return (
        (X.dtype in _BNB_GEMM_4BIT_DTYPES or (bf16_ok and X.dtype is torch.bfloat16))
        and rows <= rows_max
        # bitsandbytes passes raw pointers to the kernel on X's device.
        and W.device == X.device
        # Its fp16 kernels load 16 bytes at a time from both pointers.
        and not (X.data_ptr() & 15 or W.data_ptr() & 15)
        and type(quant_state) is not list
        and quant_state.absmax.device == X.device
        and getattr(quant_state, "quant_type", None) in ("nf4", "fp4")
        # bitsandbytes dequantizes (and warns) itself when K is not a multiple of the blocksize.
        and quant_state.shape[-1] % quant_state.blocksize == 0
        # matmul_4bit raises for any other nested blocksize, a list state2 or a non-tensor offset.
        and (
            not quant_state.nested
            or (
                type(quant_state.state2) is not list
                and quant_state.state2.blocksize == 256
                and isinstance(quant_state.offset, torch_Tensor)
            )
        )
        and (not ask_bnb or _bnb_picks_fused(X, quant_state, rows))
    )


def _gemv_rows(
    X,
    W,
    quant_state,
    out,
    max_rows = None,
    bias = None,
    add_out = False,
):
    """One gemv_nf4_rows launch for 2.._GEMV_MAX_ROWS decode rows (#2798); None = dequantize.
    bias (_fusable_bias): added to the fp32 sums in the kernel, before the cast.
    max_rows (the bitsandbytes stand-in, _shim_rows_linear): that row cap instead of the per-arch one, and
    programs of up to max_rows rows (a traced dynamic batch launches exactly max_rows per program).
    add_out (eager only, also for 1 row): what out holds is added to the fp32 sums too."""
    M = X.shape[0]
    least = 1 if add_out else 2
    key = -M if add_out else M
    # First, so rows above the cap cost the dequantize path nothing.
    if max_rows is None:
        if not least <= M <= _gemv_rows_cap(X.device) or W.device != X.device:
            return None
        if not _is_compiling() and _shim_rows_declined(X, W):
            return None
        if (
            not _is_compiling()
            and M >= _GEMV_ROWS_BNB_FROM.get(X.device.index, M + 1)
            and _bnb_gemm_4bit_ok(X, W, quant_state)
        ):
            return None
        if W.is_cpu:
            return None
        program_rows = None
    else:
        if not least <= M <= max_rows or W.device != X.device:
            return None
        program_rows = max_rows
    eager = (
        not _is_compiling()
        and type(quant_state) is not list
        and X.is_contiguous()
        and X.device.index == _current_device()
    )
    if eager:
        plans = getattr(quant_state, "_unsloth_gemv_rows", None)
        plan = plans.get(key) if plans is not None else None
        if (
            plan
            and plan[0] == W.data_ptr()
            and _same_inputs(plan[1], quant_state)
            and plan[2] is X.dtype
            and X.data_ptr() & 15 == plan[3]
            and X.numel() == M * plan[7]
            and plan[8] == (-1 if bias is None else bias.data_ptr() & 15)
            and (
                plan[4] == plan[6]
                if out is None
                else (
                    out.dtype is X.dtype
                    and out.data_ptr() & 15 == 0
                    and out.stride(0) == plan[4]
                    and out.stride(-1) == 1
                    and out.shape == (M, 1, plan[6])
                    and out.device == X.device
                )
            )
        ):
            if out is None:
                out = torch_empty((M, 1, plan[6]), dtype = X.dtype, device = X.device)
            try:
                if plan[5](X, out, bias):
                    return out
            except Exception:
                pass
            plans.pop(key, None)
    absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = _unpack_quant_state(
        quant_state
    )
    if (
        shape[1] % blocksize != 0
        or X.dtype not in (torch.float16, torch.bfloat16)
        or X.numel() != M * shape[1]
        or any(t is not None and t.device != X.device for t in (absmax, code, code2, absmax2))
    ):
        return None
    if out is not None and (
        out.device != X.device
        or out.dtype != X.dtype
        or out.stride(-1) != 1
        or out.shape != (M, 1, shape[0])
        or out.stride(0) < shape[0]
    ):
        return None
    if not X.is_contiguous():
        X = X.contiguous()
    args = (absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape)
    try:
        if out is None:
            out = torch_empty((M, 1, shape[0]), dtype = X.dtype, device = X.device)
        if not eager or out.data_ptr() & 15:
            return gemv_nf4_rows(
                X, W, *args, out, max_rows = program_rows, bias = bias, add_out = add_out
            )
        rerun = gemv_nf4_rows_planned(
            X, W, *args, out, max_rows = program_rows, bias = bias, add_out = add_out
        )
        if rerun is not None:
            _rows_plans(quant_state)[key] = _NF4Plan(
                [
                    W.data_ptr(),
                    _plan_inputs(quant_state),
                    X.dtype,
                    X.data_ptr() & 15,
                    out.stride(0),
                    rerun,
                    int(shape[0]),
                    int(shape[1]),
                    -1 if bias is None else bias.data_ptr() & 15,
                ]
            )
        return out
    except Exception as error:
        if not _nf4_kernels_failed(error):
            raise
        return None


def _nf4_onto_lora(
    X,
    W,
    quant_state,
    A,
    B,
    scale,
    bias = None,
    out = None,
    temp_lora = None,
):
    """X (M, 1, K) @ dequant(W).T + scale * X @ A.T @ B.T + bias as (M, 1, N), or None (out is then undefined).
    The LoRA part is written first and our NF4 kernel adds it to its fp32 sums: as many launches as adding it to a
    base output already rounded to 16 bits, which loses updates smaller than half a step of that output."""
    M, _, in_dim = X.shape
    if (
        not _lora_first_decode(X.device, M)
        or not _USE_NF4_KERNELS
        or not _TRITON_GEMV_EAGER
        or M > _gemv_rows_cap(X.device)
        or W.device != X.device
        or type(X) is not torch_Tensor
        or X.dtype not in (torch.float16, torch.bfloat16)
        or A.dtype is not X.dtype
        or B.dtype is not X.dtype
        or in_dim % quant_state.blocksize != 0
        or X.data_ptr() & 15
    ):
        return None
    N = int(quant_state.shape[0])
    if out is None:
        out = torch_empty((M, 1, N), dtype = X.dtype, device = X.device)
    elif out.dtype is not X.dtype or out.shape != (M, 1, N) or out.stride(-1) != 1:
        return None
    if M == 1:
        temp_lora = torch_mv(A, X.ravel(), out = temp_lora)
        # Without out=, mv / mm follow a different autocast dtype; the in-place update does not.
        if temp_lora.dtype is not X.dtype:
            temp_lora = temp_lora.to(X.dtype)
        out.view(N).addmv_(B, temp_lora, beta = 0, alpha = scale)
    else:
        temp_lora = torch_mm(X.view(M, in_dim), A.t(), out = temp_lora)
        if temp_lora.dtype is not X.dtype:
            temp_lora = temp_lora.to(X.dtype)
        out.view(M, N).addmm_(temp_lora, B.t(), beta = 0, alpha = scale)
    kernel_bias = _fusable_bias(X, bias, N)
    out = _gemv_rows(X, W, quant_state, out, bias = kernel_bias, add_out = True)
    if out is None:
        return None
    if bias is not None and kernel_bias is None:
        out += bias
    LORA_FIRST_STATS["calls"] += 1
    return out


# Unsloth's bitsandbytes stand-in has no fused small batch 4-bit GEMM (bitsandbytes >= 0.50 runs gemm_4bit for
# 2+ rows), so 2 to 16 decode rows would dequantize the whole weight per step. There they take the tl.dot rows
# kernel (sm80+, nf4_gemm_rows.py) or the rows GEMV in programs of up to 8 rows (T4: Triton has no mma on sm75),
# which reads each 4-bit weight once instead of writing and reading a 16-bit copy. UNSLOTH_SHIM_ROWS=0 turns
# this off (dequantize, as before).

_SHIM_ROWS = (
    _USE_NF4_KERNELS
    and not _is_rocm_torch(torch)
    and bool(getattr(bnb, "__unsloth_shim__", False))
    and os.environ.get("UNSLOTH_SHIM_ROWS", "1") != "0"
)
# The rows GEMV unrolls at most 8 rows per program.
_SHIM_ROWS_MAX = max(2, min(8, int(os.environ.get("UNSLOTH_SHIM_ROWS_MAX", "8"))))
_SHIM_MMA = _SHIM_ROWS and os.environ.get("UNSLOTH_SHIM_MMA", "1") != "0"
_SHIM_MMA_OK = {}
# Calls that took each kernel (eager Python counts, as rocm_skinny_linear.STATS; graph replays do not count).
SHIM_ROWS_STATS = {"mma": 0, "gemv": 0}
if _SHIM_ROWS:
    try:
        from .nf4_gemm_rows import nf4_gemm_rows as _nf4_gemm_rows
        from .nf4_gemm_rows import nf4_gemm_rows_supported as _nf4_gemm_rows_supported
    except Exception:
        _SHIM_MMA = False
    # Tensor cores through Triton from sm80, read from the capabilities the import check already took.
    if _SHIM_MMA:
        _SHIM_MMA_OK.update({i: cap[0] >= 8 for i, cap in _CAPABILITIES.items()})
    try:
        # The stand-in's matmul_4bit routes here; bound now so a first call under torch.compile finds it.
        # The stand-in is imported as the top level bitsandbytes package, not under unsloth.bnb_shim.
        if bnb.__name__ == "bitsandbytes":
            from bitsandbytes.autograd import _functions as _shim_functions
            _shim_functions._KERNELS[:] = [sys.modules[__name__]]
    except Exception:
        pass


def shim_rows_prepare():
    """Record which visible GPUs take the tl.dot rows kernel; eager only (model load), so compiled code never
    queries the device."""
    if not _SHIM_MMA:
        return
    try:
        for index in range(torch.cuda.device_count()):
            if index not in _SHIM_MMA_OK:
                _SHIM_MMA_OK[index] = _nf4_gemm_rows_supported(torch.device("cuda", index))
    except Exception:
        pass


def _shim_autocast_mismatch(X):
    """Autocast to another dtype: F.linear would follow it, the rows kernels compute in X's dtype. Dynamo
    folds both queries to constants (torch >= 2.4 takes the device type), so this also holds when compiled."""
    device_type = X.device.type
    return (
        torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) != X.dtype
    )


_functorch_wrapped = getattr(
    getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", None
)


_jit_tracing = getattr(torch._C, "_is_tracing", None) or torch.jit.is_tracing
_function_stack = getattr(torch._C, "_len_torch_function_stack", None)
_function_stack_at = getattr(torch._C, "_get_function_stack_at", None)


def _function_modes_active():
    """A TorchFunctionMode other than `with torch.device(...)` (a DeviceContext) is on."""
    n = _function_stack() if _function_stack is not None else 0
    if not n:
        return False
    if _function_stack_at is None:
        return True
    from torch.utils._device import DeviceContext

    return any(not isinstance(_function_stack_at(i), DeviceContext) for i in range(n))


def _shim_rows_declined(X, W = None):
    """Eager calls the raw-pointer kernels must not take: forward-mode AD, a TorchDispatchMode, a TorchFunctionMode
    or a JIT trace (they keep the dispatched ops), a tensor subclass (a fake weight too), or a functorch (vmap,
    grad) wrapper, which is a plain Tensor without storage."""
    return (
        _forward_ad_active()
        or _dispatch_stack()
        or _function_modes_active()
        or _jit_tracing()
        or type(X) is not torch_Tensor
        or (cpp_is_fake is not None and cpp_is_fake(X))
        or (_functorch_wrapped is not None and _functorch_wrapped(X))
        or (W is not None and _shim_weight_declined(W))
    )


def _shim_weight_declined(W):
    """A weight whose pointer is not real: a fake tensor, another tensor subclass or a functorch wrapper. A plain
    tensor or a Parameter (bitsandbytes' Params4bit) is real."""
    # type(), not isinstance: Parameter(DTensor) or Parameter(FakeTensor) keep their own type and pass isinstance.
    cls = type(W)
    if cls is not torch_Tensor and (
        not issubclass(cls, torch.nn.Parameter)
        or cls.__torch_dispatch__ is not torch_Tensor.__torch_dispatch__
    ):
        return True
    return (cpp_is_fake is not None and cpp_is_fake(W)) or (
        _functorch_wrapped is not None and _functorch_wrapped(W)
    )


def _add_bias(out, bias):
    return out if bias is None else out + bias


def _fusable_bias(X, bias, N):
    """bias when the rows GEMV can add it to its fp32 sums (one rounding, as F.linear), else None."""
    if (
        bias is None
        or not isinstance(bias, torch_Tensor)
        or bias.dtype is not X.dtype
        or bias.device != X.device
        or bias.shape != (N,)
        or not bias.is_contiguous()
        or (bias.requires_grad and torch.is_grad_enabled())
    ):
        return None
    return bias


def _shim_rows_linear(
    X,
    W,
    quant_state,
    bias = None,
):
    """X @ dequant(W).T + bias as (M, 1, N), or None. The GEMV adds a bias in X's dtype in fp32 before the
    cast; any other bias is added after it."""
    M, K = X.shape
    if (
        not _SHIM_ROWS
        # Live: a failed Triton compile turns the NF4 kernels off for the process.
        or not _USE_NF4_KERNELS
        or not 2 <= M <= 16
        or type(quant_state) is list
        or getattr(quant_state, "quant_type", None) != "nf4"
        or X.dtype not in (torch.float16, torch.bfloat16)
        or W.device != X.device
        or len(quant_state.shape) != 2
    ):
        return None
    N = int(quant_state.shape[0])
    # Both kernels read the packed rows in memory order: the (N * K / 2, 1) buffer or its transpose.
    if W.numel() * 2 != N * K or not (W.is_contiguous() or W.t().is_contiguous()):
        return None
    compiling = _is_compiling()
    if _shim_autocast_mismatch(X) or (not compiling and _shim_rows_declined(X, W)):
        return None
    gemv_ok = compiling or _TRITON_GEMV_EAGER
    # M <= 4 uses GEMV even with a bias (tl.dot was slower on L4); the kernel adds the bias before rounding.
    if M <= 4:
        if not gemv_ok:
            return None
        # The rows GEMV reads the weight once for up to 4 rows: fastest there on T4 and L4. Under torch.compile
        # a dynamic batch runs max_rows rows per program, so 1 or 2 rows ask for 2 (a guard on the batch).
        gemv_bias = _fusable_bias(X, bias, N)
        out = _gemv_rows(
            X.reshape(M, 1, K),
            W,
            quant_state,
            None,
            max_rows = 2 if M <= 2 else 4,
            bias = gemv_bias,
        )
        if out is None:
            return None
        if not compiling:
            SHIM_ROWS_STATS["gemv"] += 1
        return out if gemv_bias is not None else _add_bias(out, bias)
    fused_bias = bias if bias is not None and bias.dtype is X.dtype else None
    mma_ok = False
    if _SHIM_MMA:
        mma_ok = _SHIM_MMA_OK.get(X.device.index)
        if mma_ok is None and not compiling:
            shim_rows_prepare()
            mma_ok = _SHIM_MMA_OK.get(X.device.index)
    if mma_ok:
        absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = (
            _unpack_quant_state(quant_state)
        )
        if dtype is X.dtype and all(
            t is None or not isinstance(t, torch_Tensor) or t.device == X.device
            for t in (absmax, code, code2, absmax2, offset)
        ):
            X = X.contiguous()
            try:
                out = _nf4_gemm_rows(
                    X,
                    W,
                    absmax,
                    code2,
                    absmax2,
                    offset,
                    code,
                    blocksize,
                    blocksize2,
                    shape,
                    bias = fused_bias,
                )
            except Exception as error:
                if not _nf4_kernels_failed(error):
                    raise
                return None
            if out is not None:
                if not compiling:
                    SHIM_ROWS_STATS["mma"] += 1
                out = out.view(M, 1, N)
                return out if fused_bias is not None else _add_bias(out, bias)
    # No tensor cores through Triton (T4): programs of up to 8 rows (Colab T4 Gemma-3-1B decode at 6 and 8 rows
    # ran faster with every projection on it than with the small ones dequantizing); more rows dequantize.
    if M > _SHIM_ROWS_MAX or not gemv_ok:
        return None
    gemv_bias = _fusable_bias(X, bias, N)
    out = _gemv_rows(
        X.reshape(M, 1, K), W, quant_state, None, max_rows = _SHIM_ROWS_MAX, bias = gemv_bias
    )
    if out is None:
        return None
    if not compiling:
        SHIM_ROWS_STATS["gemv"] += 1
    return out if gemv_bias is not None else _add_bias(out, bias)


class _NF4Plans(dict):
    # Rows -> _NF4Plan; dropped by copies and pickles.
    def __reduce__(self):
        return (_no_plan, ())


def _rows_plans(quant_state):
    plans = getattr(quant_state, "_unsloth_gemv_rows", None)
    if plans is None:
        plans = quant_state._unsloth_gemv_rows = _NF4Plans()
    return plans


_OPTIMIZER_STEPS = 0


def _count_optimizer_step(optimizer, args, kwargs):
    global _OPTIMIZER_STEPS
    _OPTIMIZER_STEPS += 1


try:
    # Fused optimizers (AdamW(fused = True), the transformers default on torch >= 2.8) update
    # parameters without bumping _version, so the LoRA cast cache also keys on optimizer steps.
    from torch.optim.optimizer import register_optimizer_step_post_hook
    _count_optimizer_step._unsloth_step_observer = True
    register_optimizer_step_post_hook(_count_optimizer_step)
except Exception:
    pass


def _fast_lora_weights(lora_A, lora_B, dtype):
    if lora_A.dtype == dtype and lora_B.dtype == dtype:
        return lora_A, lora_B
    # Keyed on _version: adapters keep training between decodes (GRPO). Inference tensors have no
    # version counter (and cannot change outside inference mode), so they key on storage alone.
    if lora_A.is_inference() or lora_B.is_inference():
        key = (None, None, lora_A.data_ptr(), lora_B.data_ptr(), dtype)
    else:
        key = (
            _OPTIMIZER_STEPS,
            lora_A._version,
            lora_B._version,
            lora_A.data_ptr(),
            lora_B.data_ptr(),
            dtype,
        )
    cache = getattr(lora_A, "_fast_lora", None)
    if cache is None or cache[0] != key:
        if cache is not None and _refresh_lora_cast(cache, lora_A, lora_B, dtype):
            # Same tensors, new values: a captured decode graph reading them stays valid.
            cache = (key, cache[1], cache[2])
        else:
            cache = (key, *_new_lora_cast(lora_A, lora_B, dtype))
        lora_A._fast_lora = cache
    return cache[1], cache[2]


def _new_lora_cast(lora_A, lora_B, dtype):
    if torch.is_inference_mode_enabled() and not _is_compiling():
        # Normal tensors, so a later refresh can write them in place outside inference mode too.
        with torch.inference_mode(False), torch.no_grad():
            return lora_A.to(dtype), lora_B.to(dtype)
    return lora_A.to(dtype), lora_B.to(dtype)


def _refresh_lora_cast(cache, lora_A, lora_B, dtype):
    """Copies the adapters into the cached casts in place (addresses kept) when they still fit."""
    A, B = cache[1], cache[2]
    if _is_compiling() or torch.is_grad_enabled():
        return False
    pairs = [(cast, source) for cast, source in ((A, lora_A), (B, lora_B)) if cast is not source]
    for cast, source in pairs:
        if (
            cast.dtype != dtype
            or cast.shape != source.shape
            or cast.device != source.device
            or cast.requires_grad
            or cast._base is not None
            or (cast.is_inference() and not torch.is_inference_mode_enabled())
        ):
            return False
    for cast, source in pairs:
        cast.copy_(source)
    return True


# =0 turns it off; =all also takes Radeon, where only the layers without a one-launch kernel would use it: not measured.
_DECODE_LORA_FIRST = os.environ.get("UNSLOTH_DECODE_LORA_FIRST", "1")
_DECODE_LORA_FIRST = _DECODE_LORA_FIRST == "all" or (
    _DECODE_LORA_FIRST != "0" and not _is_rocm_torch(torch)
)


def _add_product(update, a, b, scale):
    """update = out.addmv_ or out.addmm_: out = scale * out + a @ b, one rounding. PyTorch lets cuBLAS add partial sums in
    bf16: on an RTX 5090 the error is then 1.4 times as large for some layers, at one row as well as at many, and a small
    LoRA already in `out` counts up to 2.5 times. So that is off for this product."""
    if torch.version.cuda is None:
        return update(a, b, beta = scale)
    before = torch._C._get_cublas_allow_bf16_reduced_precision_reduction()
    if type(before) is not tuple:
        before = (before,)  # newer torch adds a second value: whether split K is allowed at all
    if not before[0]:
        return update(a, b, beta = scale)
    set_reduction = torch._C._set_cublas_allow_bf16_reduced_precision_reduction
    set_reduction(False, *before[1:])
    try:
        return update(a, b, beta = scale)
    finally:
        set_reduction(*before)


def _decode_lora_first_ok(X, W, A, B, out):
    """One token of a plain bf16 layer, no gradient: the LoRA may be written before the base product. Asked for every
    layer of every token, so it holds only what can differ here."""
    return (
        _DECODE_LORA_FIRST
        and X.dtype is torch.bfloat16
        and W.dtype is torch.bfloat16
        and LORA_FUSED_PASSES
        and not (
            torch.is_grad_enabled() and (X.requires_grad or A.requires_grad or B.requires_grad)
        )
        and not _is_compiling()
        and not _functorch_active()
        and not _lora_subclass(X, W, A, B)
        and (out is None or (type(out) is torch_Tensor and out.dtype is torch.bfloat16))
        and W.layout is torch.strided
    )


def fast_linear_forward(
    proj,
    X,
    temp_lora = None,
    out = None,
):
    if (
        _has_non_lora_adapter(proj)
        or _has_multiple_active_adapters(proj)
        or _has_active_dora_adapter(proj)
        or _has_active_lora_bias(proj)
        or _has_packed_qweight(proj)
        or _has_qat_linear(proj)
    ):
        result = proj(X)
        return result if out is None else out.copy_(result)
    W, W_quant, lora_A, lora_B, lora_S, bias = get_lora_parameters_bias(proj)
    bsz, q_len, in_dim = X.shape
    # Forward AD: the decode kernels below drop or reject tangents (callers use the return value, not `out`).
    # Asked only for one-row calls, so prefill graphs carry no forward-AD guard; compiled decode checks it too.
    if q_len != 1 or _forward_ad_active():
        # A configured lora_dropout keeps the base-then-LoRA order, as the fused training kernels do.
        result = matmul_lora(
            X, W, W_quant, lora_A, lora_B, lora_S, fused = not _has_lora_dropout_module(proj)
        )
        # matmul_lora is bias-free; the q_len == 1 path below adds the base bias too.
        if bias is not None:
            result += bias
        return result

    lora_cast = None
    if (
        _INT8_DECODE
        and temp_lora is None
        and type(W_quant) is _Int8LoRABaseState
        and not _is_compiling()
        and (lora_A is None or lora_B is not None)
        and not (
            torch.is_grad_enabled()
            and lora_A is not None
            and (lora_A.requires_grad or lora_B.requires_grad)
        )
    ):
        A, B = _fast_lora_weights(lora_A, lora_B, X.dtype) if lora_A is not None else (None, None)
        fused = _int8_decode_for_state(W_quant, X, A, B, lora_S, out)
        if fused is not None:
            if bias is not None:
                fused += bias
            return fused
    if (
        (lora_A is None) == (lora_B is None)
        and bsz <= _NF4_LORA_ROWS
        and not _is_compiling()
        and X.is_cuda
        and _dequant_cache._is_bnb_nf4(W_quant)
        and not (
            torch.is_grad_enabled()
            and (
                X.requires_grad
                or (bias is not None and bias.requires_grad)
                or (lora_A is not None and (lora_A.requires_grad or lora_B.requires_grad))
            )
        )
    ):
        A = B = fused = None
        if (
            _nf4_lora_linear is not None
            and temp_lora is None
            and _nf4_lora_takes(bsz, X.device.index, lora_A is not None)
        ):
            # 4-bit base + LoRA in one launch; a launch costs more than the arithmetic of a few rows.
            if lora_A is not None:
                A, B = lora_cast = _fast_lora_weights(lora_A, lora_B, X.dtype)
            fused = _nf4_lora_linear(X, W, W_quant, A, B, lora_S, bias, out)
        if (
            fused is None
            and lora_A is not None
            and _lora_first_decode(X.device, bsz)
            and _USE_NF4_KERNELS
            and bsz <= _GEMV_MAX_ROWS
        ):
            # LoRA first, then the base onto it: one rounding, with the launches of the path below.
            A, B = lora_cast = lora_cast or _fast_lora_weights(lora_A, lora_B, X.dtype)
            fused = _nf4_onto_lora(X, W, W_quant, A, B, lora_S, bias, out, temp_lora)
        if fused is not None:
            return fused
    if (
        _gguf_lora_linear is not None
        and temp_lora is None
        and bsz <= 128
        and (
            getattr(type(W_quant), "_unsloth_gguf_blocks", False)
            or (
                bsz <= 16  # FP8 with more rows is not measured
                and W.dtype is torch.float8_e4m3fn
                and isinstance(W_quant, torch_Tensor)
            )
        )
        and (lora_A is None) == (lora_B is None)
        and not _is_compiling()
        and not (
            torch.is_grad_enabled()
            and (
                X.requires_grad
                or (lora_A is not None and (lora_A.requires_grad or lora_B.requires_grad))
            )
        )
    ):
        # Radeon: the same for a weight that stays packed as GGUF blocks or is FP8, with or without LoRA.
        A = B = None
        if lora_A is not None:
            A, B = lora_cast = _fast_lora_weights(lora_A, lora_B, X.dtype)
        if W.dtype is torch.float8_e4m3fn:
            fused = _fp8_lora_linear(X, W, W_quant, A, B, lora_S, bias, out)
        else:
            fused = _gguf_lora_linear(X, W_quant, A, B, lora_S, bias, out)
        if fused is not None:
            return fused
    if W_quant is None and temp_lora is None and _ROCM_SKINNY_LINEAR and not _is_compiling():
        # gfx11 ROCm / L4: base GEMM + LoRA in one launch (rocBLAS skinny GEMMs, cuBLAS rank-r GEMMs are slow
        # there). Decided before the LoRA cast: other devices cast once below, and trainable adapters under grad
        # keep the path below (the cached cast is detached). A caller's temp_lora must get X @ A.T: path below.
        A = B = None
        take = _rocm_skinny_supported(X.device)
        if take and lora_A is not None:
            take = lora_B is not None and not (
                torch.is_grad_enabled() and (lora_A.requires_grad or lora_B.requires_grad)
            )
            if take:
                A, B = _fast_lora_weights(lora_A, lora_B, X.dtype)
                # A rejected call reuses this cast below instead of looking it up again.
                lora_cast = (A, B)
        fused = _rocm_skinny_decode_linear(X, W, A, B, lora_S, out) if take else None
        if fused is not None:
            if bias is not None:
                fused += bias
            return fused

    lora_added = False
    if W_quant is None:
        if (
            lora_A is not None
            and lora_B is not None
            and _decode_lora_first_ok(X, W, lora_A, lora_B, out)
            # Training and prefill keep the old order for these adapters: decode must sample from the same model.
            and not _has_lora_dropout_module(proj)
        ):
            # The LoRA first, the base GEMM adds onto it: one rounding. Added to a rounded base product, most of a young
            # adapter is lost, and GRPO samples from nearly the base model.
            if lora_cast is None:
                lora_cast = _fast_lora_weights(lora_A, lora_B, X.dtype)
            A, B = lora_cast
            # The scale goes into the last step, and nothing is written twice: every torch call here costs CPU time per
            # layer and token.
            one = bsz == 1
            rows = X.view(in_dim) if one else X.view(bsz, in_dim)
            flat = None if out is None else out.view(-1) if one else out.view(bsz, -1)
            if one:
                temp_lora = torch_mv(A, rows, out = temp_lora)
            else:
                temp_lora = torch_mm(rows, A.t(), out = temp_lora)
            if temp_lora.dtype is not X.dtype:  # another autocast
                temp_lora = temp_lora.to(X.dtype)
            if one:
                flat = torch_mv(B, temp_lora, out = flat)
            else:
                flat = torch_mm(temp_lora, B.t(), out = flat)
            if flat.dtype is not X.dtype:
                flat = flat.to(X.dtype)
            if one:
                _add_product(flat.addmv_, W, rows, lora_S)
            else:
                _add_product(flat.addmm_, rows, W.t(), lora_S)
            if out is None:
                out = flat.view(bsz, 1, -1)
            lora_added = True
        elif isinstance(W, Float8Tensor) and (block := float8_block_linear(X, W)) is not None:
            out = block
        else:
            out = torch_matmul(X, W.t(), out = out)
    elif type(W_quant) is NVFP4QuantState:
        # Bias is added once below.
        out = nvfp4_linear(X, W, W_quant.scale, W_quant.global_scale)
        # Autocast returns its dtype; in-place LoRA / out= decode buffers need X.dtype.
        if out.dtype != X.dtype:
            out = out.to(X.dtype)
    elif _is_packed_state(W_quant):
        out = W_quant.matmul(X, W, out = out)
    elif W.dtype == torch.float8_e4m3fn:
        # The bias is added once below; the per-channel fp8_linear path would add it a second time.
        if can_use_fp8_rowwise_gemv(X, W, W_quant):
            out = fp8_rowwise_gemv(X, W, W_quant)
        else:
            out = fp8_linear(X, W, W_quant)
    elif type(W_quant) is Int4QuantState:
        out = _int4_matmul(X, W, W_quant, out = out)
    elif bsz == 1 and q_len == 1 and _quant_state_dtype(W_quant) != torch_float32:
        # The 4bit gemv kernels are fp16/bf16 only.
        out = fast_gemv(X, W, W_quant, out = out)
    elif (
        2 <= bsz <= _GEMV_MAX_ROWS
        and _USE_NF4_KERNELS
        and _TRITON_GEMV_EAGER
        and _quant_state_dtype(W_quant) != torch_float32
        and (rows := _gemv_rows(X, W, W_quant, out)) is not None
    ):
        out = rows
    elif (
        # The stand-in where bitsandbytes would run its fused gemm_4bit here (T4 fp16, see _bnb_gemm_4bit_ok);
        # every other GPU dequantizes with either package, so outputs stay bitwise equal there.
        _SHIM_ROWS
        and not _is_compiling()
        and not (torch.is_grad_enabled() and X.requires_grad)
        and 2 <= bsz <= _BNB_GEMM_4BIT_SHIM_ROWS
        and X.dtype is torch.float16
        and X.is_cuda
        and _bnb_gemm_4bit_device_ok(X.device)
        # Only where bitsandbytes takes every fp16 batch up to the rule's rows (T4).
        and not _bnb_gemm_4bit_device_rule(X.device)[2]
        and bsz <= _bnb_gemm_4bit_device_rule(X.device)[0]
        and (rows := _shim_rows_linear(X.reshape(bsz, in_dim), W, W_quant)) is not None
    ):
        out = rows if out is None else out.copy_(rows)
    elif (
        # _is_compiling() first: reading the lazy global while tracing guards on it and recompiles later.
        not _is_compiling()
        and _BNB_GEMM_4BIT is not False
        and bsz <= _BNB_GEMM_4BIT_MAX_ROWS
        and _bnb_gemm_4bit_ok(X, W, W_quant)
    ):
        out = bnb.matmul_4bit(X, W.t(), quant_state = W_quant, out = out)
    elif W.is_cpu:
        out = _host_matmul_4bit(X, W, W_quant, out)
    else:
        W = fast_dequantize(W.t(), W_quant, use_global_buffer = True, dtype = X.dtype)
        out = torch_matmul(X, W, out = out)

    if out.dtype != X.dtype:
        # Matmul under another autocast returns that dtype; LoRA and buffers need X.dtype.
        out = out.to(X.dtype)

    if lora_A is not None and not lora_added:
        out_dim = out.shape[2]
        dtype = X.dtype

        if lora_cast is not None:
            A, B = lora_cast
        elif _is_compiling():
            A, B = lora_A.to(dtype), lora_B.to(dtype)
        else:
            A, B = _fast_lora_weights(lora_A, lora_B, dtype)

        # Update through a 1-D / 2-D view but return `out` itself: a re-view of a strided buffer
        # (down_proj writes into temp_up[..., :hd]) breaks torch.matmul's fold to one mm downstream.
        if bsz == 1:
            temp_lora = torch_mv(A, X.ravel(), out = temp_lora)
            # Without out=, mv / mm follow a different autocast dtype; the in-place update does not.
            if temp_lora.dtype != dtype:
                temp_lora = temp_lora.to(dtype)
            res = out.view(out_dim).addmv_(B, temp_lora, alpha = lora_S)
        else:
            temp_lora = torch_mm(X.view(bsz, in_dim), A.t(), out = temp_lora)
            if temp_lora.dtype != dtype:
                temp_lora = temp_lora.to(dtype)
            res = out.view(bsz, out_dim).addmm_(temp_lora, B.t(), alpha = lora_S)
        # A subclass operand makes the in-place method return its type (#16249).
        if type(res) is not type(out):
            out = out.as_subclass(type(res))

    if bias is not None:
        out += bias

    return out


_is_functorch_wrapped_tensor = getattr(torch._C._functorch, "is_functorch_wrapped_tensor", None)


def _functorch_wrapped(*tensors):
    # vmap / grad transforms wrap tensors; an in-place write from them into a plain buffer is not allowed.
    check = _is_functorch_wrapped_tensor
    return check is not None and any(check(t) for t in tensors)


# Folded at trace time: torch < 2.12 Dynamo cannot trace torch._C._is_autocast_available (fullgraph LoRA fails).
_assume_constant_result = getattr(torch.compiler, "assume_constant_result", None) or getattr(
    torch._dynamo, "assume_constant_result", lambda fn: fn
)


@_assume_constant_result
def _autocast_available(device_type):
    check = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    if check is not None:
        return check(device_type)
    return device_type in ("cuda", "cpu", "xpu", "mps", "hpu", "xla")


def _lora_16bit_autocast_swap(X, W, W_quant):
    """bf16 X under an fp16 autocast, base weight in bf16. An fp16 X keeps the bf16 autocast: its range holds a base
    product past fp16's before the LoRA term cancels it."""
    # Meta and other devices without autocast raise in is_autocast_enabled, eager and compiled.
    if (
        X.dtype is not torch.bfloat16
        or not _autocast_available(X.device.type)
        or not _shim_autocast_mismatch(X)
    ):
        return False
    if torch.get_autocast_dtype(X.device.type) is not torch.float16:
        return False
    base = _quant_state_dtype(W_quant) if W_quant is not None else W.dtype
    return base is X.dtype


def _lora_first_addmm(X, Wt, XA, Bt, alpha):
    # alpha * XA @ Bt into a fresh buffer (beta 0 never reads it), then the base GEMM accumulates onto it.
    # Wrapped tensors only exist inside an active torch.func transform.
    if _functorch_active() and _functorch_wrapped(X, Wt, XA, Bt):
        out = torch.addmm(XA.new_zeros(1), XA, Bt, beta = 0, alpha = alpha)
        out = torch.addmm(out, X, Wt)
        # Functional addmm follows an autocast; the in-place path below keeps X's dtype.
        return out if out.dtype is X.dtype else out.to(X.dtype)
    out = torch.empty((X.shape[0], Wt.shape[1]), dtype = X.dtype, device = X.device)
    # Both updates mutate the plain buffer; a subclass operand's returned type is kept for the result.
    return _accumulated(out.addmm_(XA, Bt, alpha = alpha, beta = 0), out.addmm_(X, Wt))


def _accumulated(lora_out, base_out):
    # The more derived of the two returned types, else the base GEMM's.
    return lora_out if isinstance(lora_out, type(base_out)) else base_out


# Traced, x.addmm_ copies x first; this op stays in place. No derivative: grad off only.
_HAS_ADDMM_OP = hasattr(torch.library, "custom_op")
_HAS_LORA_FIRST_OP = False
if _HAS_ADDMM_OP:

    @torch.library.custom_op("unsloth::addmm_", mutates_args = ["out"])
    def _addmm_op(
        out: torch.Tensor, A: torch.Tensor, B: torch.Tensor, alpha: float, beta: float
    ) -> None:
        out.addmm_(A, B, alpha = alpha, beta = beta)

    # Traced fused LoRA order as one opaque op, so Inductor does not copy the rank-r term into a new
    # output before the base GEMM. Returns a new tensor, so a saved output aliases nothing.
    if torch.ops.unsloth.__dict__.get("_lora_first_addmm_ready", False):
        _HAS_LORA_FIRST_OP = True
    else:
        try:

            @torch.library.custom_op("unsloth::lora_first_addmm", mutates_args = ())
            def _lora_first_addmm_op(
                X: torch.Tensor, Wt: torch.Tensor, XA: torch.Tensor, Bt: torch.Tensor, alpha: float
            ) -> torch.Tensor:
                return _lora_first_addmm(X, Wt, XA, Bt, alpha)

            @_lora_first_addmm_op.register_fake
            def _(X, Wt, XA, Bt, alpha):
                return X.new_empty((X.shape[0], Wt.shape[1]))

            # out = alpha * XA @ Bt + X @ Wt, so a compiled differentiable caller gets the addmm gradients.
            def _lora_first_addmm_setup(ctx, inputs, output):
                # Save only what the requested gradients read (a frozen inference-mode base cannot be saved).
                X, Wt, XA, Bt, alpha = inputs
                ctx.alpha = alpha
                need = ctx.needs_input_grad
                ctx.save_for_backward(
                    X if need[1] else None,
                    Wt if need[0] else None,
                    XA if need[3] else None,
                    Bt if need[2] else None,
                )

            def _lora_first_addmm_backward(ctx, grad):
                X, Wt, XA, Bt = ctx.saved_tensors
                need = ctx.needs_input_grad
                dX = grad @ Wt.t() if need[0] else None
                dWt = X.t() @ grad if need[1] else None
                dXA = (grad @ Bt.t()) * ctx.alpha if need[2] else None
                dBt = (XA.t() @ grad) * ctx.alpha if need[3] else None
                return dX, dWt, dXA, dBt, None

            _lora_first_addmm_op.register_autograd(
                _lora_first_addmm_backward, setup_context = _lora_first_addmm_setup
            )
            # Marked only after every registration succeeded, so a re-executed module can trust it.
            torch.ops.unsloth.__dict__["_lora_first_addmm_ready"] = True
            _HAS_LORA_FIRST_OP = True
        except Exception:
            # An older torch.library, or a registration that failed partway: the functional path below.
            _HAS_LORA_FIRST_OP = False


# Tracing infrastructure (make_fx, export) wraps plain tensors; those are not user subclasses.
_LORA_PLAIN_TYPES = (torch.Tensor, torch.nn.Parameter)
try:
    from torch._subclasses.fake_tensor import FakeTensor as _FakeTensor
    from torch._subclasses.functional_tensor import FunctionalTensor as _FunctionalTensor
    _LORA_PLAIN_TYPES += (_FakeTensor, _FunctionalTensor)
except Exception:
    pass


def _lora_subclass(*tensors):
    return any(t is not None and type(t) not in _LORA_PLAIN_TYPES for t in tensors)


def addmm_(
    out,
    A,
    B,
    alpha = 1.0,
    beta = 1.0,
):
    if (
        _HAS_ADDMM_OP
        and torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(alpha) in (int, float)
        # The op returns nothing, so a subclass operand takes the method below, which returns its type.
        and not _lora_subclass(out, A, B)
        # The op has no forward-mode rule: under forward AD it would drop the update's tangent.
        and not _forward_ad_active()
    ):
        torch.ops.unsloth.addmm_(out, A, B, alpha, beta)
        return out
    return out.addmm_(A, B, alpha = alpha, beta = beta)


# The rank-r product is written first and the base GEMM accumulates onto it (cuBLAS reads it in the
# epilogue of a compute-bound GEMM), instead of a separate read-modify-write pass over the whole output.
# UNSLOTH_LORA_FUSED_PASSES=0 restores the base-then-LoRA order everywhere.
_LORA_FUSED_PASSES_ENV = os.environ.get("UNSLOTH_LORA_FUSED_PASSES")
LORA_FUSED_PASSES = (_LORA_FUSED_PASSES_ENV or "1") != "0"


_VLLM_LORA_ROUNDING_NOTICE = [False]


@contextlib.contextmanager
def vllm_lora_rounding(on = True):
    """RL with vLLM rollouts: the base-then-LoRA order inside, so the trainer scores the policy vLLM sampled.

    vLLM rounds the base GEMM output to bf16 before adding the LoRA term, and merged rollouts fold
    s * B @ A into bf16 weights. Both drop LoRA updates below half a bf16 step. The fused order lets the
    base GEMM accumulate onto the LoRA term; where cuBLAS does that in fp32 (A100, L4, CPU; not B200) the
    trainer keeps those updates, its policy runs ahead of the sampler's as the adapter grows, and the
    trainer / rollout logprob gap grows with it. The gradient math is unchanged, only where the forward
    rounds. The previous order is restored on exit (nesting safe), and an explicit
    UNSLOTH_LORA_FUSED_PASSES wins. Yields whether the fused order is off."""
    global LORA_FUSED_PASSES
    previous = LORA_FUSED_PASSES
    if on and _LORA_FUSED_PASSES_ENV is None and LORA_FUSED_PASSES:
        LORA_FUSED_PASSES = False
        if not _VLLM_LORA_ROUNDING_NOTICE[0]:
            _VLLM_LORA_ROUNDING_NOTICE[0] = True
            print(
                "Unsloth: vLLM rollouts add LoRA after rounding the base output to bf16, so RL training does "
                "too (UNSLOTH_LORA_FUSED_PASSES=1 keeps the fused order)."
            )
    try:
        yield not LORA_FUSED_PASSES
    finally:
        LORA_FUSED_PASSES = previous


try:
    from torch.distributed.tensor import DTensor as _LORA_DTENSOR
except Exception:
    _LORA_DTENSOR = ()
from torch.utils._python_dispatch import is_traceable_wrapper_subclass as _is_wrapper_subclass

_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", lambda: False)


def _exporting():
    # Flag first (torch 2.7 to 2.15): is_exporting() folds to True under 2.10 / 2.11 Dynamo. torch 2.16 has
    # only is_exporting(); torch 2.6 has neither, so assume export.
    flag = getattr(torch.compiler, "_is_exporting_flag", None)
    if flag is not None:
        return flag
    return torch.compiler.is_exporting() if hasattr(torch.compiler, "is_exporting") else True


def _forward_ad_active():
    # Inside torch.autograd.forward_ad.dual_level(); a plain module global, so Dynamo reads it as a constant.
    return getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0


def _lora_fused_ok(
    W,
    W_quant,
    dtype,
    allow_fp16 = False,
    fp8 = False,
):
    # fp16 keeps the old order: a rank-r term rounded on its own can overflow. Packed weights
    # without lora_first have their own GEMMs. addmm_ is not autocast, so the weight must dequantize to `dtype`.
    # allow_fp16: DoRA, whose PEFT forward already rounds the rank-r term on its own in fp16.
    # fp8: the forwards, through fp8_linear_add. A fused backward hands the weight itself to addmm_.
    if not LORA_FUSED_PASSES or dtype not in (
        (torch.bfloat16, torch.float32, torch.float16)
        if allow_fp16
        else (torch.bfloat16, torch.float32)
    ):
        return False
    if isinstance(W, Float8Tensor) or W.dtype == torch.float8_e4m3fn:
        return fp8 and dtype == torch.bfloat16 and _fp8_add_operands(W, W_quant) is not None
    # A DTensor's placements would be lost in the plain accumulator.
    if isinstance(W, _LORA_DTENSOR):
        return False
    # A sparse base cannot be the dense operand of addmm_. Traced code avoids `layout` (Dynamo bans it).
    if W.is_sparse or W.is_sparse_csr:
        return False
    if not _is_compiling() and W.layout != torch.strided:
        return False
    if getattr(type(W_quant), "_unsloth_fp8_dgrad", False):
        return W_quant.dtype == dtype
    if type(W_quant) is Int4QuantState:
        # Training decodes the weight for a 16-bit GEMM anyway; outside it a few rows run on the packed weight.
        return getattr(W_quant, "training", False) and getattr(W_quant, "dtype", None) == dtype
    if _is_packed_state(W_quant):
        return False
    if W_quant is None:
        # A wrapper subclass (TorchAO NF4Tensor, ...) can report a float dtype over packed storage and only
        # implement its own mm.
        if _is_wrapper_subclass(W):
            return False
        return W.dtype == dtype
    return _quant_state_dtype(W_quant) == dtype


def _shares_storage(out, *tensors):
    # True when `out` may alias an operand. Traced (Dynamo, make_fx fake tensors) storage cannot be
    # inspected, so a caller's buffer is then treated as shared and keeps the base-then-LoRA order.
    if _is_compiling():
        return True
    try:
        ptr = out.untyped_storage().data_ptr()
        return any(
            t is not None and isinstance(t, torch_Tensor) and t.untyped_storage().data_ptr() == ptr
            for t in tensors
        )
    except RuntimeError:
        return True


from . import dequant_cache as _dequant_cache


def _lora_delta(X, A, B, s, XA, dtype):
    """s * X @ A.t() @ B.t() in a new tensor, for a base GEMM that adds itself onto it."""
    if XA is None:
        XA = torch_matmul(X, A.t() if A.dtype is dtype else A.t().to(dtype))
    if XA.dtype is not dtype:
        XA = XA.to(dtype)
    B = B.t() if B.dtype is dtype else B.t().to(dtype)
    if _is_compiling():
        return torch.addmm(XA.new_zeros(1), XA, B, beta = 0, alpha = s)
    return XA.new_empty((XA.shape[0], B.shape[1])).addmm_(XA, B, alpha = s, beta = 0)


def matmul_lora(
    X,
    W,
    W_quant,
    A,
    B,
    s,
    out = None,
    use_global_buffer = True,
    XA = None,
    fused = True,
    fused_checked = None,
):
    # XA: X @ A.t() already computed by the caller (shared across projections reading the same X).
    # fused = False: the caller's module needs the base-then-LoRA order (dropout, lora_bias, a weight
    # converted before this call); _lora_fused_ok decides the rest.
    # fused_checked: the dtype the caller already ran _lora_fused_ok(W, W_quant, dtype) for, True.
    dtype = X.dtype
    if (
        A is not None
        and (_is_compiling() or _forward_ad_active())
        and _lora_16bit_autocast_swap(X, W, W_quant)
        and _forward_ad_active()
    ):
        # bf16 X under an fp16 autocast: fp32 tangents and an fp16 base product that can overflow, so forward AD
        # computes in bf16. Eager asks forward AD first (cheap); compiled asks the dtypes first (no guard otherwise).
        with torch.autocast(X.device.type, enabled = False):
            return matmul_lora(
                X,
                W,
                W_quant,
                A,
                B,
                s,
                out = out,
                use_global_buffer = use_global_buffer,
                XA = XA,
                fused = fused,
                fused_checked = fused_checked,
            )

    if X.dim() == 3:
        batch, seq_len, d = X.shape
        X = X.reshape(-1, X.shape[-1])
        reshape = True
    else:
        reshape = False
    if (
        _gguf_lora_prompt is not None
        and getattr(type(W_quant), "_unsloth_gguf_blocks", False)
        and not torch.is_grad_enabled()
        and not _is_compiling()
        # The launch reads raw pointers and drops tangents, which no_grad keeps.
        and not (_functorch_active() or _forward_ad_active())
        and W.stride(-1) == 1  # the blocks, not their transposed view for a backward
        and (A is None) == (B is None)
    ):
        # Radeon: a short prompt goes through a packed GGUF layer in one launch, the LoRA before the one rounding.
        done = _gguf_lora_prompt(X, W_quant, A, B, s, out)
        if done is not None:
            return done.view(batch, seq_len, -1) if reshape else done
    if XA is not None and XA.dim() == 3:
        XA = XA.reshape(-1, XA.shape[-1])
    # Every branch below writes `out` before the LoRA term reads XA: recompute a caller's XA that shares it.
    if XA is not None and out is not None and _shares_storage(out, XA):
        XA = None

    lora_first = (
        A is not None
        and fused
        # Compiled inside torch.func transforms or native forward-mode AD: the op has no forward-mode or
        # batching rule, and a traced beta=0 addmm under jvp crashes, so keep the base-then-LoRA order there.
        and not (_is_compiling() and (_functorch_active() or _forward_ad_active()))
        # A DTensor operand's placements would be lost in the plain accumulator (W is checked below).
        and not (
            isinstance(X, _LORA_DTENSOR)
            or isinstance(A, _LORA_DTENSOR)
            or isinstance(B, _LORA_DTENSOR)
            or isinstance(XA, _LORA_DTENSOR)
        )
        and (fused_checked is dtype or _lora_fused_ok(W, W_quant, dtype, fp8 = True))
        # A caller's buffer must already be the output and must not share storage with a base operand.
        and (
            out is None
            or (
                out.shape == (X.shape[0], B.shape[0])
                and out.dtype == dtype
                and not _shares_storage(out, W, X, A, B, XA)
            )
        )
    )
    fp8 = isinstance(W, Float8Tensor) or W.dtype == torch.float8_e4m3fn
    if lora_first and fp8 and not _is_compiling() and X.shape[0] <= _SMALL_M_MAX:
        lora_first = False  # generation: a few rows have their own kernels
    if lora_first and fp8:
        delta = _lora_delta(X, A, B, s, XA, dtype)
        codes, scale, block_n, block_k = _fp8_add_operands(W, W_quant)
        done = fp8_linear_add(X, codes, scale, delta, block_n, block_k)
        out = done if out is None else out.copy_(done)
        A = None
    elif isinstance(W, Float8Tensor):
        assert W.ndim == 2
        block = float8_block_linear(X, W)
        if block is not None:
            out = block
        else:
            if W.block_size[0] == W.shape[0] and W.block_size[1] == 1:
                # Rowwise scaling becomes colwise after transpose, so this detects the backward pass.
                W = W.dequantize()
            else:
                W = W.contiguous()
            out = torch_matmul(X, W.t(), out = out)
    elif W.dtype == torch.float8_e4m3fn:
        out = fp8_linear(X, W, W_quant)
    elif type(W_quant) is Int4QuantState and W.stride(-1) == 1 and not lora_first:
        # Forward orientation: few rows use the fused kernel, the rest decode once + cuBLAS.
        out = _int4_matmul(X, W, W_quant, out = out)
    elif (
        type(W_quant) is NVFP4QuantState
        and _is_compiling()
        and not _nvfp4_is_transposed_view(W)
        and _NVFP4_TRACED_OPAQUE
        # NVFP4Linear_matmul has no jvp / vmap rule: torch.func and forward-mode AD keep the dense decode.
        and not (_functorch_active() or _forward_ad_active())
    ):
        # Traced forward: decode inside the opaque NVFP4 op. A dense weight as a graph intermediate is saved by
        # AOTAutograd for backward in every layer (+2 GB peak at Qwen3-1.7B); the LoRA term is added below.
        if lora_first and not torch.is_grad_enabled() and type(s) in (int, float):
            # No backward for nvfp4_lora_first: grad-enabled callers take the else branch.
            if XA is None:
                XA = torch_matmul(X, A.t() if A.dtype is dtype else A.t().to(dtype))
            Bt = B.t() if B.dtype is dtype else B.t().to(dtype)
            out = nvfp4_lora_first(
                X, W, W_quant.scale, W_quant.global_scale, XA.to(dtype), Bt, float(s)
            )
            A = None
        else:
            out = nvfp4_linear(X, W, W_quant.scale, W_quant.global_scale)
            if out.dtype != dtype:
                out = out.to(dtype)
    elif _is_packed_state(W_quant) and not (
        lora_first and getattr(type(W_quant), "_unsloth_fp8_dgrad", False)
    ):
        out = W_quant.matmul(X, W, out = out)
    elif lora_first:
        if XA is None:
            XA = torch_matmul(X, A.t() if A.dtype is dtype else A.t().to(dtype))
        if XA.dtype is not dtype:
            # An autocast to another dtype returned XA in that dtype; the in-place accumulates below are not
            # autocast, and the result keeps X's dtype as the decode path does.
            XA = XA.to(dtype)
        B = B.t() if B.dtype is dtype else B.t().to(dtype)
        if getattr(type(W_quant), "_unsloth_fp8_dgrad", False):
            out = W_quant.lora_first(X, W, XA, B, s, out = out)
        elif out is not None:
            # Eager only: a traced caller buffer cannot be checked for aliasing (_shares_storage). Dequantize
            # first: the caller's buffer may share storage with the quant state (absmax, code, ...).
            if W_quant is not None:
                W = _dequant_cache.dequantize(
                    W,
                    W_quant,
                    use_global_buffer = use_global_buffer,
                    dtype = dtype,
                    rows = X.shape[0],
                )
            out = _accumulated(addmm_(out, XA, B, alpha = s, beta = 0), out.addmm_(X, W.t()))
        elif (
            W_quant is not None
            and _HAS_LORA_FIRST_OP
            and type(s) in (int, float)
            and _is_dynamo_compiling()
            and not _exporting()
            and _dequant_cache.traced_route(W, W_quant)
        ):
            # The traced op below, with the base weight from the dequant cache (or decoded) inside the op.
            out = _dequant_cache.nf4_lora_first(X, W, W_quant, XA, B, s)
        else:
            # Unquantized, fast_dequantize returns W as is (FP8 never takes this branch).
            if W_quant is not None:
                W = _dequant_cache.dequantize(
                    W,
                    W_quant,
                    use_global_buffer = use_global_buffer,
                    dtype = dtype,
                    rows = X.shape[0],
                )
            if not _is_compiling():
                out = _lora_first_addmm(X, W.t(), XA, B, s)
            elif (
                _HAS_LORA_FIRST_OP
                and type(s) in (int, float)
                and _is_dynamo_compiling()
                and not _exporting()
            ):
                out = torch.ops.unsloth.lora_first_addmm(X, W.t(), XA, B, s)
            else:
                # Traced without the op: functional, since an in-place accumulate onto a saved buffer breaks the
                # block compile. Export lands here too, so torch.func works on the exported program.
                out = torch.addmm(XA.new_zeros(1), XA, B, beta = 0, alpha = s)
                out = torch.addmm(out, X, W.t())
                if out.dtype is not dtype:
                    # Functional addmm follows an autocast; the eager in-place route keeps X's dtype.
                    out = out.to(dtype)
        A = None
    elif out is None and _dequant_cache.traced_route(W, W_quant) and not _forward_ad_active():
        # The opaque NF4 op has no forward-mode rule: under forward AD the dense route below keeps the tangent.
        # Checked after the NF4 route, so a dense projection's graph gets no forward-AD guard.
        out = _dequant_cache.nf4_matmul(X, W, W_quant)
    else:
        W = _dequant_cache.dequantize(
            W, W_quant, use_global_buffer = use_global_buffer, dtype = dtype, rows = X.shape[0]
        )
        out = torch_matmul(X, W.t(), out = out)
    if W_quant is not None:
        del W

    if A is not None:
        A, B = A.t(), B.t()
        if XA is None:
            XA = torch_matmul(X, A.to(dtype))
        # Under an autocast to another dtype the base GEMM and XA come back in that dtype, and the in-place addmm_
        # is not autocast: the LoRA term accumulates in the base GEMM's dtype (as PEFT adds it under autocast), then
        # the result takes X's dtype, as fast_linear_forward's decode path does.
        acc = out.dtype
        if XA.dtype is not acc:
            XA = XA.to(acc)
        out = addmm_(out, XA, B.to(acc), alpha = s)
        if acc is not dtype:
            out = out.to(dtype)

    return out.view(batch, seq_len, -1) if reshape else out
