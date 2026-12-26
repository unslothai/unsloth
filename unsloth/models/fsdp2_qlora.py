# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""QLoRA under FSDP2: packed 4-bit bytes are stored as a float dtype to shard and must never be cast."""

__all__ = [
    "is_params4bit",
    "float_storage_survives_wrap",
    "fsdp2_quant_storage_dtype",
    "set_fsdp2_quant_storage",
    "params4bit_to_float_storage",
    "params4bit_to_uint8_storage",
    "patch_fsdp2_params4bit",
    "nonfloat_param_guard",
    "prepare_fsdp2_qlora",
    "fsdp2_qlora_wrap",
    "ShardedAbsmax",
    "absmax_shard_span",
    "register_absmax_shards",
    "finish_absmax_shards",
    "absmax_shards",
    "full_absmax",
]

import contextlib
import copy
import functools
import inspect
import math
import os
import sys

import torch

_FLOAT_STORAGE = (torch.float16, torch.bfloat16, torch.float32)
_QUANT_ATTRS = (
    "quant_state",
    "blocksize",
    "compress_statistics",
    "quant_type",
    "quant_storage",
    "bnb_quantized",
    # A transformers v5 3D expert stack (zoo moe_utils_bnb4bit) records its logical shape here.
    "_original_shape",
)


# Marks an FSDP2 all-gathered 4-bit weight (read by unsloth-zoo's MoE pointer-table caches).
_GATHERED_MARK = "_unsloth_fsdp2_gathered"


def is_params4bit(tensor):
    return any(cls.__name__ == "Params4bit" for cls in type(tensor).__mro__)


def float_storage_survives_wrap(prepare_fn = None, native = False):
    """False if FSDP2 is unpatchable or checks frozen dtypes, or (unless `native`) accelerate casts to float32."""
    if native:
        return not _missing_fsdp2_anchors() and not _fsdp2_checks_frozen_dtypes()
    if prepare_fn is None:
        try:
            from accelerate.utils.fsdp_utils import fsdp2_prepare_model as prepare_fn
        except Exception:
            prepare_fn = None
    if _missing_fsdp2_anchors():
        # Unpatched FSDP2 would scramble float-stored packed bytes.
        return False
    if _fsdp2_checks_frozen_dtypes():
        # torch < 2.8 wants one dtype per unit, frozen weights included.
        return False
    if prepare_fn is None:
        return True
    prepare_fn = inspect.unwrap(prepare_fn)
    try:
        source = inspect.getsource(prepare_fn)
    except (OSError, TypeError):
        return False
    return "model.to(torch.float32)" not in source


def _load_fsdp_param():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_param as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_param as module
    return module


def _load_fsdp_state():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_state as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_state as module
    return module


def _load_fsdp_common():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_common as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_common as module
    return module


def _load_fsdp_param_group():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_param_group as module
    return module


def _load_fsdp_init():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_init as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_init as module
    return module


def _load_fsdp_collectives():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_collectives as module
    return module


def _load_fully_shard():
    try:
        from torch.distributed.fsdp._fully_shard import _fully_shard as module
    except (
        ImportError
    ):  # torch 2.4 / 2.5: the module is `fully_shard` (the package attribute is the function)
        import torch.distributed._composable.fsdp.fully_shard  # noqa: F401
        module = sys.modules["torch.distributed._composable.fsdp.fully_shard"]
    return module


_FSDP_PRIVATE_LOADERS = {
    "_fsdp_param": _load_fsdp_param,
    "_fsdp_state": _load_fsdp_state,
    "_fsdp_common": _load_fsdp_common,
    "_fsdp_param_group": _load_fsdp_param_group,
    "_fsdp_init": _load_fsdp_init,
    "_fsdp_collectives": _load_fsdp_collectives,
    "_fully_shard": _load_fully_shard,
}


def _fsdp_private(submodule):
    loader = _FSDP_PRIVATE_LOADERS.get(submodule)
    if loader is None:
        raise ImportError(f"no FSDP2 module {submodule}")
    return loader()


def _fsdp2_checks_frozen_dtypes():
    try:
        FSDPParamGroup = _fsdp_private("_fsdp_param_group").FSDPParamGroup
        return "requires_grad" not in inspect.getsource(FSDPParamGroup._init_mp_dtypes)
    except Exception:
        return True


def fsdp2_quant_storage_dtype(dtype):
    """The compute dtype, so the all-gather's mixed precision cast is a no-op on the packed bytes."""
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    return dtype if dtype in _FLOAT_STORAGE else None


def _quantize_4bit_underallocates():
    """bitsandbytes <= 0.50 under-allocates float storage when ceil(n / 2) bytes do not fill the last element."""
    try:
        import bitsandbytes

        if getattr(bitsandbytes, "__unsloth_shim__", False):
            return False  # Unsloth's stand-in allocates enough
        packed = torch.ops.bitsandbytes.quantize_4bit(
            torch.empty(6, device = "meta", dtype = torch.bfloat16), 64, "nf4", torch.bfloat16
        )[0]
        return packed.numel() * packed.element_size() < 3
    except Exception:
        return True


def _guard_float_storage_quantize():
    try:
        import bitsandbytes.functional as bnb_functional
    except Exception:
        return False
    original = bnb_functional.quantize_4bit
    if getattr(original, "_unsloth_packed_capacity", False):
        return True
    if not _quantize_4bit_underallocates():
        return False
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return False

    @functools.wraps(original)
    def quantize_4bit(A, *args, **kwargs):
        bound = signature.bind(A, *args, **kwargs)
        storage = bound.arguments.get("quant_storage", torch.uint8)
        itemsize = storage.itemsize if isinstance(storage, torch.dtype) else 1
        if (
            itemsize == 1
            or bound.arguments.get("out") is not None
            or -(-A.numel() // 2) % itemsize == 0
        ):
            return original(A, *args, **kwargs)
        bound.arguments["quant_storage"] = torch.uint8
        packed, state = original(*bound.args, **bound.kwargs)
        packed = packed.reshape(-1)
        packed = torch.cat([packed, packed.new_zeros(-packed.numel() % itemsize)])
        return packed.view(storage).reshape(-1, 1), state

    quantize_4bit._unsloth_packed_capacity = True
    bnb_functional.quantize_4bit = quantize_4bit
    return True


def set_fsdp2_quant_storage(quantization_config, dtype):
    """Replaces only the default uint8 storage, and only if the FSDP2 wrap will not upcast the whole model."""
    changed = _set_fsdp2_quant_storage(quantization_config, dtype)
    if quantization_config is not None and getattr(quantization_config, "load_in_4bit", False):
        storage = getattr(quantization_config, "bnb_4bit_quant_storage", None)
        if isinstance(storage, str):
            storage = getattr(torch, storage, None)
        if storage in _FLOAT_STORAGE:
            _guard_float_storage_quantize()
    return changed


def _set_fsdp2_quant_storage(quantization_config, dtype):
    storage = fsdp2_quant_storage_dtype(dtype)
    if quantization_config is None or storage is None or not float_storage_survives_wrap():
        return False
    if not getattr(quantization_config, "load_in_4bit", False):
        return False
    current = getattr(quantization_config, "bnb_4bit_quant_storage", None)
    if isinstance(current, str):
        current = getattr(torch, current, None)
    if current is not None and current != torch.uint8:
        return False
    quantization_config.bnb_4bit_quant_storage = storage
    return True


def _unread_meta(param):
    # fsdp2_sharded_loading's full-shape stand-in of a 4-bit chunk is repacked like the weight it stands for.
    return param.device.type == "meta" and not param.__dict__.get("_unsloth_fsdp2_pending")


def _own_experts(param):
    """This rank's own 4-bit experts stay out of FSDP2: sharding would mix the ranks' absmax scales."""
    return getattr(param, "_unsloth_ep", None) is not None


def params4bit_to_float_storage(model, dtype):
    """Reinterprets uint8 Params4bit in place: bytes, QuantState and the Parameter object are unchanged."""
    storage = fsdp2_quant_storage_dtype(dtype)
    if storage is None:
        return 0
    itemsize = torch.empty((), dtype = storage).element_size()
    n_converted = 0
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is None or not is_params4bit(param) or param.dtype != torch.uint8:
                continue
            if _own_experts(param):
                continue
            nbytes = param.numel()
            if not param.is_contiguous() or nbytes % itemsize != 0 or _unread_meta(param):
                continue
            param.data = param.data.reshape(-1).view(storage).reshape(-1, 1)
            param.quant_storage = storage
            if name == "weight" and hasattr(module, "quant_storage"):
                # Linear4bit rebuilds a lost Params4bit with it (fix_4bit_weight_quant_state_from_module).
                module.quant_storage = storage
            n_converted += 1
    return n_converted


def params4bit_to_uint8_storage(model):
    """Returns (converted, left); left counts weights that could not be viewed as uint8."""
    converted = left = 0
    for module in model.modules():
        for name, param in list(module._parameters.items()):
            if param is None or not is_params4bit(param) or not param.is_floating_point():
                continue
            if (
                not getattr(param, "bnb_quantized", False)
                or getattr(param, "quant_state", None) is None
            ):
                # Still dense values bitsandbytes quantizes on the next device move, not packed bytes.
                continue
            if not param.is_contiguous() or _unread_meta(param):
                left += 1
                continue
            param.data = param.data.reshape(-1).view(torch.uint8).reshape(-1, 1)
            param.quant_storage = torch.uint8
            if name == "weight" and hasattr(module, "quant_storage"):
                module.quant_storage = torch.uint8
            converted += 1
    return converted, left


@contextlib.contextmanager
def packed_4bit_as_uint8(model, enabled = True):
    """Loader dtype passes would cast float-packed 4-bit bytes as if they were weights; they skip uint8."""
    packed = []
    if enabled:
        for module in model.modules():
            for name, param in module._parameters.items():
                if (
                    param is None
                    or not is_params4bit(param)
                    or not param.is_floating_point()
                    or not getattr(param, "bnb_quantized", False)
                    or getattr(param, "quant_state", None) is None
                    or not param.is_contiguous()
                    or param.device.type == "meta"
                ):
                    continue
                packed.append((module, name, param.dtype))
    for module, name, _ in packed:
        param = module._parameters[name]
        param.data = param.data.reshape(-1).view(torch.uint8).reshape(-1, 1)
        param.quant_storage = torch.uint8
    try:
        yield len(packed)
    finally:
        for module, name, dtype in packed:
            param = module._parameters.get(name)
            if param is None or param.dtype != torch.uint8:
                continue
            param.data = param.data.reshape(-1).view(dtype).reshape(-1, 1)
            param.quant_storage = dtype


def _packed_numel(param):
    if is_params4bit(param) and param.is_floating_point():
        return param.numel() * param.element_size()
    return param.numel()


def patch_size_based_wrap_policy():
    """accelerate's SIZE_BASED_WRAP sums p.numel(), which float packing divides by the storage itemsize."""
    try:
        import accelerate.utils.fsdp_utils as fsdp_utils
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
    except Exception:
        return False
    original = getattr(fsdp_utils, "fsdp2_prepare_auto_wrap_policy", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_original", None) is not None:
        return True

    def fsdp2_prepare_auto_wrap_policy(fsdp2_plugin, *args, **kwargs):
        policy = original(fsdp2_plugin, *args, **kwargs)
        fn = getattr(fsdp2_plugin, "auto_wrap_policy", None)
        fn = getattr(fn, "func", fn)
        min_num_params = getattr(fsdp2_plugin, "min_num_params", None)
        if policy is None or fn is not size_based_auto_wrap_policy or min_num_params is None:
            return policy

        def size_policy(module):
            return sum(_packed_numel(p) for p in module.parameters()) > min_num_params

        return size_policy

    fsdp2_prepare_auto_wrap_policy.__name__ = original.__name__
    fsdp2_prepare_auto_wrap_policy.__doc__ = original.__doc__
    fsdp2_prepare_auto_wrap_policy._unsloth_original = original
    fsdp_utils.fsdp2_prepare_auto_wrap_policy = fsdp2_prepare_auto_wrap_policy
    return True


@contextlib.contextmanager
def nonfloat_frozen_unmanaged():
    """torch < 2.8 asserts one dtype per unit: leave frozen non-float parameters (uint8 Params4bit) out."""
    modules = []
    for name in ("_fully_shard", "_fsdp_init"):
        try:
            modules.append(_fsdp_private(name))
        except Exception:
            pass

    patched = []
    for module in modules:
        original = getattr(module, "_get_managed_states", None)
        if original is None:
            continue

        def _get_managed_states(
            *args,
            _original = original,
            **kwargs,
        ):
            params, buffers = _original(*args, **kwargs)
            params = [
                p for p in params if p.requires_grad or p.is_floating_point() or p.is_complex()
            ]
            return params, buffers

        module._get_managed_states = _get_managed_states
        patched.append((module, original))
    try:
        yield len(patched)
    finally:
        for module, original in patched:
            module._get_managed_states = original


# Attributes a frozen packed weight's gathered copy gets back ({} for a plain parameter, not None).
PACKED_META = "_unsloth_fsdp2_packed_meta"
PACKED_ORIGIN = "_unsloth_fsdp2_packed_origin"


def _quant_meta(param):
    packed = param.__dict__.get(PACKED_META) if hasattr(param, "__dict__") else None
    if packed is not None:
        return packed
    if not is_params4bit(param) or getattr(param, "quant_state", None) is None:
        return None
    return {k: getattr(param, k) for k in _QUANT_ATTRS if hasattr(param, k)}


def _restore_param_class(
    unsharded,
    cls,
    module = None,
):
    """FSDP2 gathers into a plain nn.Parameter; isinstance(weight, Params4bit) checks need the class back."""
    if unsharded is None or cls is None or type(unsharded) is cls:
        return
    if type(unsharded) is not torch.nn.Parameter or not issubclass(cls, torch.nn.Parameter):
        return
    try:
        unsharded.__class__ = cls
    except TypeError:
        return
    if not hasattr(unsharded, "module"):
        try:
            unsharded.module = module
        except Exception:
            pass


def _attach_quant_meta(tensor, meta):
    if tensor is None:
        return
    for k, v in meta.items():
        try:
            setattr(tensor, k, v)
        except Exception:
            pass


# A 4-bit weight's absmax held as an FSDP2 parameter: module attribute `<weight name>` + this suffix.
_ABSMAX_SUFFIX = "_unsloth_absmax"
# Holds the ShardedAbsmax on a holder parameter, or {holder name: ShardedAbsmax} in a module's __dict__.
_ABSMAX_KEY = "_unsloth_fsdp2_absmax"


def _absmax_sharding_enabled():
    value = os.environ.get("UNSLOTH_FSDP2_SHARD_ABSMAX", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _dtensor_cls():
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        try:
            from torch.distributed._tensor import DTensor
        except ImportError:
            return None
    return DTensor


def _local_offset(dtensor):
    """Global dim-0 offset of this rank's local shard of a 1-D DTensor."""
    compute = None
    try:
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset as compute
    except ImportError:
        try:
            from torch.distributed._tensor._utils import (
                compute_local_shape_and_global_offset as compute,
            )
        except ImportError:
            compute = None
    if compute is not None:
        try:
            _, offset = compute(dtensor.shape, dtensor.device_mesh, dtensor.placements)
            return int(offset[0]) if len(offset) else 0
        except Exception:
            pass
    return _even_local_offset(dtensor)


def _even_local_offset(dtensor):
    """Assumes even dim-0 shards; fallback when torch's private helper is missing or fails."""
    mesh = dtensor.device_mesh
    coordinate = mesh.get_coordinate() or [0] * mesh.ndim
    local = dtensor.to_local().shape[0]
    offset, span = 0, local
    for dim in reversed(range(len(dtensor.placements))):
        placement = dtensor.placements[dim]
        if getattr(placement, "dim", None) == 0 and placement.is_shard():
            offset += coordinate[dim] * span
            span *= mesh.size(dim)
    return offset


def absmax_shard_span(param, world_size):
    """Elements per shard boundary unit keeping packed bytes, absmax blocks and nested scales whole, else None."""
    quant_state = getattr(param, "quant_state", None)
    if quant_state is None or not world_size or world_size <= 1:
        return None
    if not is_params4bit(param) or not param.is_floating_point():
        return None
    absmax = getattr(quant_state, "absmax", None)
    shape = getattr(quant_state, "shape", None)
    blocksize = getattr(quant_state, "blocksize", None)
    if not isinstance(absmax, torch.Tensor) or shape is None or not blocksize:
        return None
    if absmax.device.type == "meta" or absmax.dim() != 1 or not absmax.is_contiguous():
        return None
    needed = (absmax.storage_offset() + absmax.numel()) * absmax.element_size()
    if absmax.untyped_storage().nbytes() < needed:
        return None  # sharded loading's zero-stride stand-in, or freed storage
    try:
        n = math.prod(int(d) for d in shape)
    except (TypeError, ValueError):
        return None
    span = int(blocksize)
    state2 = getattr(quant_state, "state2", None)
    if state2 is not None:
        nested = getattr(state2, "blocksize", None)
        if not nested:
            return None
        span *= int(nested)
    if n <= 0 or n % (world_size * span) or absmax.numel() * int(blocksize) != n:
        return None
    if (absmax.numel() * absmax.element_size()) % (world_size * param.element_size()):
        return None
    return span


class ShardedAbsmax:
    """quant_state views the gathered absmax; shard_state holds this rank's slice; both share all other fields."""

    def __init__(self, module, name, weight_name, quant_state, absmax):
        self.module = module
        self.name = name
        self.weight_name = weight_name
        self.quant_state = quant_state
        self.shard_state = None
        self.dtype = absmax.dtype
        self.shape = tuple(absmax.shape)
        self.device = absmax.device
        self.fsdp_param = None
        self.live = None
        self.full = None
        self.depth = 0
        self.handles = []

    def as_scales(self, tensor):
        return tensor.detach().reshape(-1).view(torch.uint8).view(self.dtype).reshape(self.shape)

    def holder(self):
        fsdp_param = self.fsdp_param
        if fsdp_param is not None and getattr(fsdp_param, "sharded_param", None) is not None:
            return fsdp_param.sharded_param
        return self.module._parameters.get(self.name)

    def is_sharded(self):
        DTensor = _dtensor_cls()
        return DTensor is not None and isinstance(self.holder(), DTensor)

    def local_scales(self):
        """A view of the FSDP2 shard, in the absmax dtype."""
        holder = self.holder()
        local = holder.to_local() if hasattr(holder, "to_local") else holder
        return local.detach().reshape(-1).view(torch.uint8).view(self.dtype)

    def placeholder(self):
        empty = torch.empty(self.shape, dtype = self.dtype, device = self.device)
        empty.untyped_storage().resize_(0)
        return empty

    def on_unsharded(self, unsharded):
        if unsharded is None:
            return
        self.live = self.as_scales(unsharded)
        if self.full is None:
            self.quant_state.absmax = self.live
            if self.shard_state is not None:
                self.shard_state.absmax = self.local_scales()

    def attach_shard_state(self):
        """Call after fully_shard; quant_state's absmax may be a placeholder until the first all-gather."""
        weight = self.module._parameters.get(self.weight_name)
        DTensor = _dtensor_cls()
        if DTensor is not None and isinstance(weight, DTensor):
            if getattr(weight, "quant_state", None) is self.quant_state:
                self.shard_state = copy.copy(self.quant_state)
                self.shard_state.absmax = self.local_scales()
                weight.quant_state = self.shard_state
        self.quant_state.absmax = self.live if self.live is not None else self.placeholder()

    def gather(self):
        """Collective over the holder's mesh: every rank must call it."""
        holder = self.holder()
        DTensor = _dtensor_cls()
        if DTensor is None or not isinstance(holder, DTensor):
            return self.as_scales(holder)
        local = holder.to_local()
        mesh = holder.device_mesh
        if local.device.type == "cpu" and mesh.device_type != "cpu":
            # CPUOffloadPolicy keeps shards on the host; NCCL gathers device tensors.
            backend = getattr(torch, mesh.device_type)
            local = local.to(torch.device(mesh.device_type, backend.current_device()))
        as_bytes = local.detach().reshape(-1).view(torch.uint8)
        nbytes = holder.numel() * holder.element_size()
        full = DTensor.from_local(
            as_bytes,
            mesh,
            holder.placements,
            shape = torch.Size((nbytes,)),
            stride = (1,),
        ).full_tensor()
        return full.view(self.dtype).reshape(self.shape)

    def write_back(self, full):
        holder = self.holder()
        DTensor = _dtensor_cls()
        source = full.detach().reshape(-1).view(torch.uint8)
        with torch.no_grad():
            if DTensor is None or not isinstance(holder, DTensor):
                target = holder.detach().reshape(-1).view(torch.uint8)
                if target.data_ptr() != source.data_ptr():
                    target.copy_(source.to(target.device))
                return
            local = holder.to_local().detach().reshape(-1).view(torch.uint8)
            start = _local_offset(holder) * holder.element_size()
            local.copy_(source[start : start + local.numel()].to(local.device))
            live = self.live
            if live is not None and live.untyped_storage().nbytes() > 0:
                live.copy_(full.to(live.device))

    def _states(self):
        return [s for s in (self.quant_state, self.shard_state) if s is not None]

    def materialize(
        self,
        device = None,
        keep = True,
    ):
        """Collective: every rank must call it and later `release`; `keep = False` only takes part in the gather."""
        if self.full is None and (self.depth == 0 or keep):
            full = self.gather()
            if device is not None:
                full = full.to(device)
            if keep:
                self.full = full
                for state in self._states():
                    state.absmax = full
            del full
        self.depth += 1

    def release(self):
        self.depth -= 1
        if self.depth > 0 or self.full is None:
            self.depth = max(self.depth, 0)
            return
        full, self.full = self.full, None
        for state in self._states():
            current = getattr(state, "absmax", None)
            if (
                isinstance(current, torch.Tensor)
                and current is not full
                and current.shape == full.shape
                and current.dtype == full.dtype
            ):
                full = current  # replaced (not updated in place) while whole
                break
        try:
            self.write_back(full)
        finally:
            self.quant_state.absmax = self.live if self.live is not None else self.placeholder()
            if self.shard_state is not None:
                self.shard_state.absmax = self.local_scales()

    def _drop_from_state_dict(self, module, state_dict, prefix, local_metadata):
        # bitsandbytes writes the absmax itself as `<weight>.absmax`; the holder is no checkpoint key.
        state_dict.pop(prefix + self.name, None)

    def _not_missing(self, module, incompatible_keys):
        missing = incompatible_keys.missing_keys
        missing[:] = [k for k in missing if k != self.name and not k.endswith("." + self.name)]

    def unregister(self):
        """For holders FSDP2 did not take: the QuantState owns the scales again."""
        holder = self.module._parameters.pop(self.name, None)
        if holder is not None:
            self.quant_state.absmax = self.as_scales(holder)
        for handle in self.handles:
            handle.remove()
        self.handles = []
        entries = self.module.__dict__.get(_ABSMAX_KEY) or {}
        entries.pop(self.name, None)
        if not entries:
            self.module.__dict__.pop(_ABSMAX_KEY, None)


def absmax_shards(model):
    """Every ShardedAbsmax under `model`, in module order (the same on every rank)."""
    out = []
    seen = set()
    for module in model.modules():
        for entry in (module.__dict__.get(_ABSMAX_KEY) or {}).values():
            if id(entry) not in seen:
                seen.add(id(entry))
                out.append(entry)
    return out


def register_absmax_shards(model, world_size):
    """Call before fully_shard; weights shared by modules or QuantStates keep a replicated absmax."""
    users = {}
    for module in model.modules():
        for param in module._parameters.values():
            if param is not None:
                users[id(param)] = users.get(id(param), 0) + 1
                state = getattr(param, "quant_state", None)
                if state is not None:
                    # Distinct weights sharing one QuantState keep it whole.
                    users[id(state)] = users.get(id(state), 0) + 1
    entries = []
    states = set()
    for module in list(model.modules()):
        for name, param in list(module._parameters.items()):
            if param is None or not is_params4bit(param) or _own_experts(param):
                continue
            if absmax_shard_span(param, world_size) is None:
                continue
            quant_state = param.quant_state
            if users.get(id(param), 0) > 1 or id(quant_state) in states:
                continue
            if users.get(id(quant_state), 0) > users.get(id(param), 0):
                continue
            holder_name = name + _ABSMAX_SUFFIX
            if holder_name in module._parameters or holder_name in module.__dict__:
                continue
            absmax = quant_state.absmax
            entry = ShardedAbsmax(module, holder_name, name, quant_state, absmax)
            try:
                data = absmax.detach().reshape(-1).view(torch.uint8).view(param.dtype)
            except RuntimeError:
                continue
            holder = torch.nn.Parameter(data, requires_grad = False)
            setattr(holder, _ABSMAX_KEY, entry)
            module.register_parameter(holder_name, holder)
            states.add(id(quant_state))
            quant_state.absmax = entry.as_scales(holder)
            entry.handles = [
                module._register_state_dict_hook(entry._drop_from_state_dict),
                module.register_load_state_dict_post_hook(entry._not_missing),
            ]
            module.__dict__.setdefault(_ABSMAX_KEY, {})[holder_name] = entry
            entries.append(entry)
    return entries


def finish_absmax_shards(entries):
    """Call after fully_shard; holders FSDP2 left unmanaged are removed again."""
    sharded = 0
    for entry in entries:
        if entry.fsdp_param is not None and entry.is_sharded():
            entry.attach_shard_state()
            sharded += 1
        else:
            entry.unregister()
    return sharded


@contextlib.contextmanager
def full_absmax(
    model,
    enabled = True,
    device = None,
    keep = True,
):
    """Collective on every rank; a load that rewrites the absmax in place is copied back into the shards on exit."""
    entries = [e for e in absmax_shards(model) if e.is_sharded()] if enabled else []
    done = []
    try:
        for entry in entries:
            entry.materialize(device = device, keep = keep)
            done.append(entry)
        yield len(done)
    finally:
        for entry in reversed(done):
            entry.release()


def _check_fsdp_param_anchors(FSDPParam):
    """Anchors the wrappers rely on in torch 2.6 .. 2.14; returns the missing ones."""
    missing = []
    methods = {}
    for name in ("_init_sharded_param", "init_unsharded_param", "init_dtype_attrs"):
        method = getattr(FSDPParam, name, None)
        if not callable(method):
            missing.append(f"FSDPParam.{name}")
        methods[name] = getattr(method, "_unsloth_original", method)
    if missing:
        return missing
    try:
        params = list(inspect.signature(methods["_init_sharded_param"]).parameters)
        if len(params) < 2 or params[1] != "param":
            missing.append("FSDPParam._init_sharded_param(self, param, ...)")
    except (TypeError, ValueError):
        missing.append("FSDPParam._init_sharded_param signature")
    try:
        if "self._unsharded_param" not in inspect.getsource(methods["init_unsharded_param"]):
            missing.append("FSDPParam.init_unsharded_param sets self._unsharded_param")
        if "self.param_dtype" not in inspect.getsource(methods["init_dtype_attrs"]):
            missing.append("FSDPParam.init_dtype_attrs sets self.param_dtype")
    except (OSError, TypeError):
        missing.append("FSDPParam source")
    return missing


def _check_collectives_anchors(collectives):
    """foreach_all_gather (torch 2.6 .. 2.14) gathers as uint8 when the inputs' dtypes differ."""
    missing = []
    for name in (
        "foreach_all_gather",
        "_get_param_all_gather_inputs",
        "_get_all_gather_input_metadatas",
    ):
        if not callable(getattr(collectives, name, None)):
            missing.append(f"_fsdp_collectives.{name}")
    if missing:
        return missing
    try:
        source = inspect.getsource(collectives.foreach_all_gather)
    except (OSError, TypeError):
        return ["_fsdp_collectives source"]
    for anchor in (
        "_get_param_all_gather_inputs(fsdp_params)",
        "_get_all_gather_input_metadatas(",
        "if dtype == torch.uint8:",
    ):
        if anchor not in source:
            missing.append(f"foreach_all_gather: {anchor}")
    return missing


def _missing_fsdp2_anchors():
    try:
        _fsdp_collectives = _fsdp_private("_fsdp_collectives")
        FSDPParam = _fsdp_private("_fsdp_param").FSDPParam
    except Exception as error:
        return [f"FSDP2 ({type(error).__name__})"]
    return _check_fsdp_param_anchors(FSDPParam) + _check_collectives_anchors(_fsdp_collectives)


def _is_packed_fsdp_param(fsdp_param):
    return (
        getattr(fsdp_param, "_unsloth_quant_meta", None) is not None
        or getattr(fsdp_param, "_unsloth_absmax", None) is not None
    )


# Set by _get_param_all_gather_inputs for the metadata call right after it in the same foreach_all_gather.
_BYTE_ALL_GATHER = [False]
_PATCH_STATE = {"patched": False, "reason": None}


def patch_fsdp2_params4bit():
    """Idempotent; returns (ok, reason) and patches nothing when an FSDP2 anchor is missing."""
    if _PATCH_STATE["patched"]:
        return True, None
    missing = _missing_fsdp2_anchors()
    if missing:
        return False, f"torch {torch.__version__} FSDP2 lacks " + ", ".join(missing)
    _fsdp_collectives = _fsdp_private("_fsdp_collectives")
    FSDPParam = _fsdp_private("_fsdp_param").FSDPParam

    if getattr(FSDPParam.init_dtype_attrs, "_unsloth_original", None) is not None:
        _PATCH_STATE["patched"] = True
        return True, None

    original_init_sharded_param = FSDPParam._init_sharded_param
    original_init_unsharded_param = FSDPParam.init_unsharded_param
    original_init_dtype_attrs = FSDPParam.init_dtype_attrs

    def _init_sharded_param(self, param, *args, **kwargs):
        meta = _quant_meta(param)
        absmax = getattr(param, _ABSMAX_KEY, None)
        out = original_init_sharded_param(self, param, *args, **kwargs)
        if meta is not None:
            self._unsloth_quant_meta = meta
            self._unsloth_param_cls = type(param)
            self._unsloth_param_module = getattr(param, "module", None)
            sharded = getattr(self, "sharded_param", None)
            _attach_quant_meta(sharded, meta)
            if sharded is not None and meta is param.__dict__.get(PACKED_META):
                # fsdp2_save rebuilds the gathered weight from this; that weight is a plain Parameter.
                sharded.__dict__[PACKED_ORIGIN] = (
                    type(param),
                    meta,
                    getattr(param, "module", None),
                )
        if isinstance(absmax, ShardedAbsmax):
            self._unsloth_absmax = absmax
            absmax.fsdp_param = self
            _attach_quant_meta(getattr(self, "sharded_param", None), {_ABSMAX_KEY: absmax})
        return out

    def init_unsharded_param(self, *args, **kwargs):
        out = original_init_unsharded_param(self, *args, **kwargs)
        meta = getattr(self, "_unsloth_quant_meta", None)
        if meta is not None:
            unsharded = getattr(self, "_unsharded_param", None)
            if unsharded is not None and any(
                getattr(unsharded, k, meta) is not v for k, v in meta.items()
            ):
                _attach_quant_meta(unsharded, meta)
            _restore_param_class(
                unsharded,
                getattr(self, "_unsloth_param_cls", None),
                getattr(self, "_unsloth_param_module", None),
            )
            if unsharded is not None and not getattr(unsharded, _GATHERED_MARK, False):
                # FSDP2 reallocates NF4 each pass; zoo's address-keyed tables re-key per call.
                try:
                    setattr(unsharded, _GATHERED_MARK, True)
                except Exception:
                    pass
        absmax = getattr(self, "_unsloth_absmax", None)
        if absmax is not None:
            # The gathered scales: the QuantState reads them until the unit reshards.
            absmax.on_unsharded(getattr(self, "_unsharded_param", None))
        return out

    def init_dtype_attrs(self, mp_policy, *args, **kwargs):
        out = original_init_dtype_attrs(self, mp_policy, *args, **kwargs)
        if getattr(self, "param_dtype", None) is None:
            return out
        # Casting converts values and would destroy packed 4-bit bytes; subclasses with own all-gather hooks keep theirs.
        sharded = getattr(self, "sharded_param", None)
        local = getattr(sharded, "_local_tensor", sharded)
        packed = (
            getattr(self, "_unsloth_quant_meta", None) is not None
            or getattr(self, "_unsloth_absmax", None) is not None
            or (sharded is not None and not sharded.is_floating_point())
        )
        if packed and not hasattr(local, "fsdp_pre_all_gather"):
            self.param_dtype = None
        return out

    original_get_inputs = _fsdp_collectives._get_param_all_gather_inputs
    original_get_metadatas = _fsdp_collectives._get_all_gather_input_metadatas

    def _get_param_all_gather_inputs(fsdp_params, *args, **kwargs):
        out = original_get_inputs(fsdp_params, *args, **kwargs)
        _BYTE_ALL_GATHER[0] = any(_is_packed_fsdp_param(p) for p in fsdp_params)
        return out

    def _get_all_gather_input_metadatas(*args, **kwargs):
        dtypes, numels, dtype = original_get_metadatas(*args, **kwargs)
        if _BYTE_ALL_GATHER[0] and dtype != torch.uint8:
            dtype = torch.uint8
        _BYTE_ALL_GATHER[0] = False
        return dtypes, numels, dtype

    for fn, original in (
        (_init_sharded_param, original_init_sharded_param),
        (init_unsharded_param, original_init_unsharded_param),
        (init_dtype_attrs, original_init_dtype_attrs),
        (_get_param_all_gather_inputs, original_get_inputs),
        (_get_all_gather_input_metadatas, original_get_metadatas),
    ):
        fn.__name__ = original.__name__
        fn.__qualname__ = getattr(original, "__qualname__", original.__name__)
        fn.__doc__ = original.__doc__
        fn._unsloth_original = original

    FSDPParam._init_sharded_param = _init_sharded_param
    FSDPParam.init_unsharded_param = init_unsharded_param
    FSDPParam.init_dtype_attrs = init_dtype_attrs
    _fsdp_collectives._get_param_all_gather_inputs = _get_param_all_gather_inputs
    _fsdp_collectives._get_all_gather_input_metadatas = _get_all_gather_input_metadatas
    _PATCH_STATE["patched"] = True
    return True, None


@contextlib.contextmanager
def nonfloat_param_guard(model = None):
    """torch < 2.12 builds sharded parameters with requires_grad = True first, which raises on uint8."""
    if model is not None:
        for p in model.parameters():
            if p.requires_grad and not (p.is_floating_point() or p.is_complex()):
                p.requires_grad_(False)
    Parameter = torch.nn.Parameter
    original_new = Parameter.__dict__.get("__new__")
    # Called through the class: a raw staticmethod object is not callable before Python 3.10.
    call_new = Parameter.__new__

    def __new__(
        cls,
        data = None,
        requires_grad = True,
    ):
        if data is not None and not (data.is_floating_point() or data.is_complex()):
            requires_grad = False
        return call_new(cls, data, requires_grad)

    Parameter.__new__ = __new__
    try:
        yield
    finally:
        if original_new is None:
            del Parameter.__new__
        else:
            Parameter.__new__ = original_new


def prepare_fsdp2_qlora(
    model,
    dtype = None,
    float_storage = None,
):
    """Make a bitsandbytes 4-bit model shardable by FSDP2; a no-op on a model without Params4bit."""
    info = {"params4bit": 0, "converted": 0, "patched": False, "reason": None}
    params4bit = [p for p in model.parameters() if is_params4bit(p)]
    info["params4bit"] = len(params4bit)
    if not params4bit:
        return info
    if dtype is None:
        dtype = next(
            (
                getattr(p.quant_state, "dtype", None)
                for p in params4bit
                if getattr(p, "quant_state", None) is not None
            ),
            None,
        )
    if float_storage is None:
        float_storage = float_storage_survives_wrap()
    if float_storage:
        info["converted"] = params4bit_to_float_storage(model, dtype)
    info["patched"], info["reason"] = patch_fsdp2_params4bit()
    patch_size_based_wrap_policy()
    return info


@contextlib.contextmanager
def fsdp2_qlora_wrap(
    model,
    prepare_fn = None,
    native = False,
    dtype = None,
    shard_absmax = True,
    world_size = None,
):
    """Wrap the FSDP2 sharding call in this; yields None for a model without bitsandbytes 4-bit weights."""
    if not any(is_params4bit(p) for p in model.parameters()):
        yield None
        return
    survives = float_storage_survives_wrap(prepare_fn, native = native)
    info = prepare_fsdp2_qlora(model, dtype = dtype, float_storage = survives)
    info["reverted"] = 0
    info["absmax_sharded"] = 0
    if not survives or not info["patched"]:
        # The wrap would rewrite or refuse float storage here; the same bytes as uint8 shard safely.
        info["reverted"], left = params4bit_to_uint8_storage(model)
        if left:
            raise RuntimeError(
                f"Unsloth: FSDP2 cannot keep {left} float-packed 4-bit weights intact here "
                f"({info['reason'] or 'the wrap would convert them'}). Load them with the default uint8 "
                "bnb_4bit_quant_storage, or train with DDP."
            )
    info["storage"] = sorted(
        {str(p.dtype).replace("torch.", "") for p in model.parameters() if is_params4bit(p)}
    )
    absmax = []
    if shard_absmax and survives and info["patched"] and _absmax_sharding_enabled():
        if world_size is None:
            dist = torch.distributed
            world_size = (
                dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
            )
        absmax = register_absmax_shards(model, world_size)
    nonfloat = any(not (p.is_floating_point() or p.is_complex()) for p in model.parameters())
    try:
        with contextlib.ExitStack() as stack:
            if nonfloat:
                stack.enter_context(nonfloat_param_guard(model))
                if _fsdp2_checks_frozen_dtypes():
                    stack.enter_context(nonfloat_frozen_unmanaged())
            yield info
    finally:
        info["absmax_sharded"] = finish_absmax_shards(absmax)
