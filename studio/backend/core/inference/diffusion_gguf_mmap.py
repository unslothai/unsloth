# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows reads GGUF into RAM: a mapped file cannot be deleted or replaced there."""

from __future__ import annotations

import errno
import functools
import inspect
import os
import sys
import threading
from typing import Any

GGUF_MMAP_ENV = "UNSLOTH_DIFFUSION_GGUF_MMAP"
# A changed upstream body is left alone.
_STOCK_COPY_LINE = "torch.from_numpy(tensor.data.copy())"
_LOCK = threading.Lock()
_STATE: dict = {}
MAPPED_LOADS: list = []
_LOCAL = threading.local()


def gguf_mmap_enabled() -> bool:
    if os.name == "nt":
        return False
    return os.environ.get(GGUF_MMAP_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def _stock_is_copying(fn: Any) -> bool:
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    return _STOCK_COPY_LINE in source


class _ReadStopped(BaseException):
    """diffusers' load_state_dict answers an Exception by reading the whole file as text."""


def _stoppable_load_state_dict(load_state_dict: Any) -> Any:
    @functools.wraps(load_state_dict)
    def load(*args: Any, **kwargs: Any) -> Any:
        outer = getattr(_LOCAL, "stoppable", False)
        _LOCAL.stoppable = True
        try:
            return load_state_dict(*args, **kwargs)
        except _ReadStopped as stopped:
            raise stopped.__cause__ from None
        finally:
            _LOCAL.stoppable = outer

    load._unsloth_stoppable = True
    return load


def _check_quant_type(name: Any, quant_type: Any) -> None:
    from diffusers.quantizers.gguf.utils import SUPPORTED_GGUF_QUANT_TYPES
    if quant_type not in SUPPORTED_GGUF_QUANT_TYPES:
        _supported_quants_str = "\n".join([str(type) for type in SUPPORTED_GGUF_QUANT_TYPES])
        raise ValueError(
            (
                f"{name} has a quantization type: {str(quant_type)} which is unsupported."
                "\n\nCurrently the following quantization types are supported: \n\n"
                f"{_supported_quants_str}"
                "\n\nTo request support for this quantization type please open an issue here: "
                "https://github.com/huggingface/diffusers"
            )
        )


def _empty_state_dict(reader: Any) -> dict:
    """From diffusers 0.44 on a state dict carries the file's fields, read here as diffusers reads them."""
    from diffusers.models import model_loading_utils as mlu

    state_dict = getattr(mlu, "_TorchStateDict", None)
    if state_dict is None:
        return {}
    metadata = {}
    for name, field in reader.fields.items():
        values = [mlu._gguf_parse_value(field.parts[i], field.types) for i in field.data]
        metadata[name] = values[0] if len(values) == 1 else values
    return state_dict({}, metadata = metadata)


def _threaded_load_gguf_checkpoint(gguf_checkpoint_path, return_tensors = True):
    from .diffusion_load_stop import raise_if_load_stopped
    from .gguf_threaded_read import read_arrays, read_threads

    if not read_threads(gguf_checkpoint_path):
        return _STATE["stock"](gguf_checkpoint_path, return_tensors)
    import gguf
    import torch
    from diffusers.quantizers.gguf.utils import GGUFParameter
    from gguf import GGUFReader

    reader = GGUFReader(gguf_checkpoint_path)
    parsed_parameters = _empty_state_dict(reader)
    if not return_tensors and hasattr(parsed_parameters, "metadata"):
        return parsed_parameters
    unquantized = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    for tensor in reader.tensors:
        if tensor.tensor_type not in unquantized:
            _check_quant_type(tensor.name, tensor.tensor_type)
    try:
        arrays = read_arrays(gguf_checkpoint_path, reader)
    except Exception:
        if getattr(_LOCAL, "stoppable", False):
            try:
                raise_if_load_stopped()
            except Exception as stopped:
                raise _ReadStopped() from stopped
        raise
    for tensor, array in zip(reader.tensors, arrays):
        weights = torch.from_numpy(array)  # BF16 stays raw bytes, as in diffusers
        parsed_parameters[tensor.name] = (
            weights
            if tensor.tensor_type in unquantized
            else GGUFParameter(weights, quant_type = tensor.tensor_type)
        )
    return parsed_parameters


def _open_mapped(reader_cls: Any, path: Any) -> tuple[Any, Any]:
    """(reader, None), or (read-only reader, the file's bytes) when Linux refuses the map for its size."""
    try:
        # "c" = MAP_PRIVATE: writable views, the file is never written.
        return reader_cls(path, "c"), None
    except OSError as exc:
        if exc.errno != errno.ENOMEM or sys.platform != "linux":
            raise
    import torch
    from utils.large_file_maps import private_view

    with open(path, "rb") as handle:
        view = private_view(handle.fileno(), os.path.getsize(path))
    return reader_cls(path, "r"), torch.frombuffer(view, dtype = torch.uint8)


def _cast_mib(path: Any, dtype: Any) -> int:
    """RAM that diffusers' conversion of unquantized tensors of another type than ``dtype`` takes."""
    import gguf
    import torch

    kinds = gguf.GGMLQuantizationType
    held = {kinds.F16: torch.float16, kinds.F32: torch.float32}
    if hasattr(kinds, "BF16"):
        held[kinds.BF16] = torch.bfloat16
    reader, _whole = _open_mapped(gguf.GGUFReader, path)
    count = sum(
        int(t.n_elements) for t in reader.tensors if held.get(t.tensor_type, dtype) != dtype
    )
    return count * dtype.itemsize >> 20


def refuse_cast_without_ram(
    path: Any,
    dtype: Any,
    partner: Any = None,
) -> None:
    """The weights of an F16 file leave the file for RAM; Linux ends the whole server when they do not fit.

    ``partner``: the second file of a model of two halves, counted with the first.
    No reserve: a load that got through before is never refused."""
    from .diffusion_memory import linux_host_room_mib

    try:
        room = linux_host_room_mib() if gguf_mmap_enabled() else None
        # bf16 and fp16 weights double when they become float32
        files = [path] if partner is None else [path, partner]
        most = sum(map(os.path.getsize, files)) * max(1, dtype.itemsize // 2)
        if room is None or sum(room) >= most >> 20:
            return
        need = sum(_cast_mib(file, dtype) for file in files)
        better = "The BF16 file of the same model" if "bfloat16" in str(dtype) else "A Q8_0 file"
    except Exception:  # noqa: BLE001 - uncounted: the load goes on and reports what is wrong
        return
    if sum(room) >= need:
        return
    from .diffusion_batched import HostMemoryLoadError

    raise HostMemoryLoadError(
        f"{' with '.join(os.path.basename(str(file)) for file in files)} needs {need / 1024:.1f} GB of free system memory, because its weights are "
        f"converted while it loads, and {sum(room) / 1024:.1f} GB are free with swap. {better} is not converted and needs less."
    )


def _from_uncounted(whole: Any, tensor: Any) -> Any:
    import numpy as np
    import torch

    data = tensor.data
    start = int(tensor.data_offset)
    dtype = torch.from_numpy(np.empty(0, dtype = data.dtype)).dtype
    return whole[start : start + int(data.nbytes)].view(dtype).reshape(tuple(data.shape))


def _mapped_load_gguf_checkpoint(gguf_checkpoint_path, return_tensors = True):
    stock = _STATE.get("stock")
    if not gguf_mmap_enabled() and stock is not None:
        return stock(gguf_checkpoint_path, return_tensors)
    import gguf
    import torch
    from diffusers.quantizers.gguf.utils import GGUFParameter
    from gguf import GGUFReader

    reader, uncounted = _open_mapped(GGUFReader, gguf_checkpoint_path)
    parsed_parameters = _empty_state_dict(reader)
    if not return_tensors and hasattr(parsed_parameters, "metadata"):
        return parsed_parameters
    unquantized = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)
    # gguf-py returns BF16 as raw uint8 that only GGUFLinear decodes (diffusers#15406).
    bf16 = getattr(gguf.GGMLQuantizationType, "BF16", None)
    nbytes = 0
    for tensor in reader.tensors:
        name = tensor.name
        quant_type = tensor.tensor_type
        is_bf16 = bf16 is not None and quant_type == bf16
        is_gguf_quant = quant_type not in unquantized and not is_bf16
        if is_gguf_quant:
            _check_quant_type(name, quant_type)
        weights = (
            torch.from_numpy(tensor.data)
            if uncounted is None
            else _from_uncounted(uncounted, tensor)
        )
        if is_bf16:
            weights = weights.view(torch.bfloat16)
        nbytes += int(tensor.data.nbytes)
        parsed_parameters[name] = (
            GGUFParameter(weights, quant_type = quant_type) if is_gguf_quant else weights
        )
    MAPPED_LOADS.append((str(gguf_checkpoint_path), nbytes))
    return parsed_parameters


def install_gguf_mmap(logger: Any = None) -> bool:
    """Shapes come first, even with mmap off: diffusers' own reader needs them too."""
    try:
        from utils.gguf_dims import read_padded_ggufs
        read_padded_ggufs()
    except ImportError:
        pass
    mapped = gguf_mmap_enabled()
    if not mapped and sys.platform != "win32":
        return False
    try:
        from diffusers.models import model_loading_utils as mlu
    except Exception:  # noqa: BLE001
        return False
    if not mapped:
        return _install_threaded(mlu)
    with _LOCK:
        current = getattr(mlu, "load_gguf_checkpoint", None)
        if current is _mapped_load_gguf_checkpoint:
            return True
        if current is None or not _stock_is_copying(current):
            return False
        _STATE["stock"] = current
        mlu.load_gguf_checkpoint = _mapped_load_gguf_checkpoint
    if logger is not None:
        try:
            logger.info(
                "diffusion.gguf: GGUF tensors read as views of the file mapping (no whole-file host copy)"
            )
        except Exception:  # noqa: BLE001
            pass
    return True


def _install_threaded(mlu: Any) -> bool:
    from diffusers.loaders import single_file_utils
    with _LOCK:
        current = getattr(mlu, "load_gguf_checkpoint", None)
        if current is _threaded_load_gguf_checkpoint:
            return True
        if current is None or not _stock_is_copying(current):
            return False
        _STATE["stock"] = current
        mlu.load_gguf_checkpoint = _threaded_load_gguf_checkpoint
        outer = getattr(single_file_utils, "load_state_dict", None)
        if outer is not None and not getattr(outer, "_unsloth_stoppable", False):
            ours = _stoppable_load_state_dict(outer)
            _STATE["outer"] = (outer, ours)
            single_file_utils.load_state_dict = ours
    return True


def uninstall_gguf_mmap() -> None:
    try:
        from diffusers.models import model_loading_utils as mlu
    except Exception:  # noqa: BLE001
        _STATE.clear()
        return
    with _LOCK:
        stock = _STATE.pop("stock", None)
        if stock is not None and mlu.load_gguf_checkpoint in (
            _mapped_load_gguf_checkpoint,
            _threaded_load_gguf_checkpoint,
        ):
            mlu.load_gguf_checkpoint = stock
        if "outer" in _STATE:
            from diffusers.loaders import single_file_utils
            outer, ours = _STATE["outer"]
            if single_file_utils.load_state_dict is ours:
                single_file_utils.load_state_dict = outer
                del _STATE["outer"]
