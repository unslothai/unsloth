# SPDX-License-Identifier: Apache-2.0
"""The oMLX server symbols the vendored qwen4_exp package imports, cut down for Unsloth Studio.

Functions marked "verbatim" are copied unchanged from oMLX (https://github.com/jundot/omlx, commit
020e17c5b327fd263f30bf9251e6922b940ae366, Apache-2.0); the rest stand in for oMLX server state
(batch scheduler, MTP host, native kernel extension) that Studio's single-stream path does not have.
"""

from __future__ import annotations

import json
import platform
import re
import struct
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx

# omlx/model_settings.py (verbatim).
QWEN4_EXP_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_moe"})


def is_qwen4_exp_model_type(model_type: str | None) -> bool:
    """True for checkpoints served by the vendored Qwen4-Exp implementation."""
    model_type = str(model_type or "").lower().replace("-", "_")
    return model_type.removesuffix("_text") in QWEN4_EXP_MODEL_TYPES


# omlx/memory_monitor.py (verbatim).
_QWEN4_GATHERED_MIN_QUERY_TOKENS = 16


def qwen4_gathered_prefill_route(
    query_tokens: int, cache_tokens: int, indexer_budget: int
) -> bool:
    """Whether Qwen4 text prefill uses sparse gathered QSA."""
    return (
        query_tokens >= _QWEN4_GATHERED_MIN_QUERY_TOKENS
        and cache_tokens + query_tokens > indexer_budget
    )


_TEXT_MROPE_EQUAL_PLANES: list[tuple[Any, int, bool]] = []


def qwen4_text_mrope_broadcast(position_ids: Any, length: int) -> bool:
    """True for missing/2-D text ids, or 3-D mRoPE that is a text broadcast."""
    if position_ids is None:
        return True
    if mx is None or not isinstance(position_ids, mx.array):
        return False
    if position_ids.ndim == 2:
        return tuple(position_ids.shape) == (1, length)
    if position_ids.ndim != 3 or tuple(position_ids.shape) != (3, 1, length):
        return False
    for cached_ids, cached_len, cached_same in _TEXT_MROPE_EQUAL_PLANES:
        if cached_ids is position_ids and cached_len == length:
            return cached_same
    same = bool(
        mx.array_equal(position_ids[0], position_ids[1]).item()
        and mx.array_equal(position_ids[1], position_ids[2]).item()
    )
    _TEXT_MROPE_EQUAL_PLANES.append((position_ids, length, same))
    if len(_TEXT_MROPE_EQUAL_PLANES) > 8:
        del _TEXT_MROPE_EQUAL_PLANES[:-8]
    return same


# omlx/patches/vlm_batch_kv_capacity.py: _ladder_capacity verbatim. install_capacity_methods puts
# oMLX's batch scheduler banks on the class; Studio decodes one stream, so it is a no-op here.
def _ladder_capacity(needed: int, step: int, fraction: int = 16) -> int:
    """Capacity for ``needed`` columns with spare in ``[g, 2g)``."""
    needed = max(int(needed), 1)
    grain = max(step, (1 << (needed.bit_length() - 1)) // fraction)
    grain = ((grain + step - 1) // step) * step
    return ((needed + 2 * grain - 1) // grain) * grain


def install_capacity_methods(cls) -> None:
    return None


# omlx/patches/qwen35_verify_qmm.py: the row-exact half of oMLX's verify routing. oMLX's MTP host arms it around
# a batch-one verify forward (batch_generator._call_backbone, for models with _omlx_mtp_row_exact_verify); Studio's
# speculative loops (unsloth-zoo's engine, mlx-vlm's verify_forward) arm it through LanguageModel.__call__ instead.
# oMLX's fast verify kernels (split-K, msg, mma, sg8) stay unvendored: their rows differ from decode at bf16 tail-ULP.
_ROUTE_ARMED = threading.local()


def is_row_exact_armed() -> bool:
    """True inside a verify forward whose rows must equal serial decode rows (verbatim)."""
    return getattr(_ROUTE_ARMED, "row_exact", False)


@contextmanager
def row_exact_verify(flag: bool = True):
    """Arms the row-exact mode for one verify forward: every multi-row ``nn.QuantizedLinear`` call runs
    ``row_exact_qmv`` (one-row decode arithmetic per row) and the vendored attention, indexer and projection arms
    take their row-exact paths, so each verify row's logits equal its serial decode step's bit for bit."""
    outer = is_row_exact_armed()
    if flag:
        install_row_exact_linear()
    _ROUTE_ARMED.row_exact = bool(flag)
    try:
        yield
    finally:
        _ROUTE_ARMED.row_exact = outer


def _row_exact_quantized_linear(linear, x):
    from .row_exact_qmv import quantized_linear

    if mx.default_device() == mx.gpu:
        return quantized_linear(linear, x)
    # The row-exact kernel is Metal's; elsewhere each row is its own one-row call, as a decode step makes it.
    flat = x.reshape(-1, x.shape[-1])
    rows = [_STOCK_QUANTIZED_CALL(linear, flat[r : r + 1][None])[0] for r in range(flat.shape[0])]
    return mx.concatenate(rows, axis = 0).reshape(*x.shape[:-1], -1)


_STOCK_QUANTIZED_CALL = None


def install_row_exact_linear() -> None:
    """omlx/patches/qwen35_verify_qmm.py apply_verify_qmm_patch, its row-exact branch only: while armed, a multi-row
    ``nn.QuantizedLinear`` call runs each row with one-row arithmetic; unarmed calls (all of decode and prefill) and
    one-row calls take the stock call unchanged. Installed when a fused Qwen4 model is built (and on the first armed
    verify), so a process that never loads one keeps the stock class."""
    global _STOCK_QUANTIZED_CALL
    import mlx.nn as nn

    cls = nn.QuantizedLinear
    if getattr(cls, "_unsloth_row_exact_linear", False):
        return
    stock = cls.__call__
    _STOCK_QUANTIZED_CALL = stock

    def __call__(self, x):
        if is_row_exact_armed() and x.ndim >= 2 and x.size // x.shape[-1] > 1:
            return _row_exact_quantized_linear(self, x)
        return stock(self, x)

    # Unarmed it is the stock call, which unsloth-zoo's pinned fusions recognize by this mark (no __wrapped__).
    __call__._unsloth_exact_route_of = stock
    cls.__call__ = __call__
    cls._unsloth_row_exact_linear = True


# omlx/patches/mlx_lm_mtp: the draft depth oMLX's MTP host configures (its defaults).
def get_mtp_depth() -> int:
    return 1


def is_mtp_depth_fixed() -> bool:
    return False


# omlx/patches/mlx_lm_mtp/prompt_priming.py: only reached with an oMLX MTP host attached.
prompt_priming = SimpleNamespace(
    capture_eligible = lambda host, cache: False,
    maybe_capture = lambda *args, **kwargs: None,
)


# omlx/utils/model_loading.py: _checkpoint_qwen4_mtp_weight_prefix, reading safetensors headers
# with the stdlib instead of the safetensors package.
_MTP_WEIGHT_PREFIXES = (
    "mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "model.language_model.mtp.",
    "model.dfly_layers.",
    "language_model.dfly.",
)


def _safetensors_keys(path: Path) -> tuple:
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        return tuple(k for k in json.loads(f.read(size)) if k != "__metadata__")


def _checkpoint_weight_prefix(model_path, prefixes) -> str | None:
    p = Path(model_path)
    if not p.is_dir():
        return None
    index_path = p / "model.safetensors.index.json"
    if index_path.exists():
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
            return next((x for x in prefixes if any(k.startswith(x) for k in weight_map)), None)
        except Exception:  # noqa: BLE001
            pass
    for shard in sorted(p.glob("*.safetensors")):
        try:
            keys = _safetensors_keys(shard)
        except Exception:  # noqa: BLE001
            continue
        for prefix in prefixes:
            if any(k.startswith(prefix) for k in keys):
                return prefix
    return None


def _checkpoint_qwen4_mtp_weight_prefix(model_path) -> str | None:
    """Return the embedded MTP prefix supported by the Qwen4 runtime."""
    return _checkpoint_weight_prefix(model_path, _MTP_WEIGHT_PREFIXES)


# omlx/custom_kernels/quant_matmul/fast.py: the pure-Python NAX probe (verbatim), used by oMLX when its
# native extension is missing, which is always the case here.
_NAX_ARCH_RE = re.compile(r"applegpu_g(\d+)([a-z])")
_NAX_KERNEL_NEEDLE = b"affine_qmm_t_nax"
_nax_available_cache: bool | None = None
_stock_nax_cache: bool | None = None


def _nax_available_fallback(version: str | None = None, arch: str | None = None) -> bool:
    """Python mirror of mlx metal::is_nax_available() for pre-NAX extensions."""
    if version is None or arch is None:
        if not mx.metal.is_available():
            return False
        if version is None:
            version = platform.mac_ver()[0]
        if arch is None:
            arch = str(mx.device_info().get("architecture", ""))
    try:
        release = tuple(int(part) for part in version.split(".")[:2])
    except ValueError:
        return False
    if len(release) < 2 or release < (26, 2):
        return False
    match = _NAX_ARCH_RE.fullmatch(arch)
    if match is None:
        return False
    gen = int(match.group(1))
    suffix = match.group(2)
    return gen >= (18 if suffix == "p" else 17)


def _stock_mlx_has_nax(lib_path: Path | None = None) -> bool:
    """True when the installed mlx wheel ships the NAX kernels."""
    global _stock_nax_cache
    if lib_path is None and _stock_nax_cache is not None:
        return _stock_nax_cache
    path = lib_path
    if path is None:
        core_file = getattr(mx, "__file__", None)
        if core_file is None:
            return True
        path = Path(core_file).parent / "lib" / "mlx.metallib"
    found = True
    try:
        if path.is_file():
            overlap = len(_NAX_KERNEL_NEEDLE) - 1
            tail = b""
            found = False
            with open(path, "rb") as f:
                while chunk := f.read(1 << 23):
                    if _NAX_KERNEL_NEEDLE in tail + chunk:
                        found = True
                        break
                    tail = chunk[-overlap:]
    except OSError:
        found = True
    if lib_path is None:
        _stock_nax_cache = found
    return found


def is_nax_available() -> bool:
    """True when stock MLX will dispatch to the M5 tensor-unit (NAX) kernels."""
    global _nax_available_cache
    if _nax_available_cache is None:
        _nax_available_cache = _nax_available_fallback() and _stock_mlx_has_nax()
    return _nax_available_cache


# omlx/custom_kernels/{attention,sparse_index}/fast.py without the compiled extension: every vendored
# call site checks these and takes its pure-MLX path.
def _native_unavailable(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        __name__ = name,
        _ext = None,
        NATIVE_AVAILABLE = False,
        is_native_available = lambda: False,
        has_symbol = lambda symbol: False,
    )


attention_fast = _native_unavailable("attention_fast")
sparse_index_fast = _native_unavailable("sparse_index_fast")
