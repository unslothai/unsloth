# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Opt-in (UNSLOTH_NF4_EMBEDDING=1) NF4 storage for frozen, untied token tables under 4-bit LoRA.
Lookups dequantize only the gathered rows; value reads of `weight` see the dequantized table, and
assigning a new weight restores a plain 16-bit embedding."""

import contextlib
import copy
import json
import os
import weakref
import torch
import torch.nn as nn
from torch.utils._pytree import tree_map

__all__ = [
    "nf4_embedding_requested",
    "quantize_frozen_embeddings_nf4",
    "dequantize_nf4_embeddings",
    "is_nf4_embedding",
    "nf4_weights_hidden",
]

NF4_BLOCKSIZE = 64
# The bitsandbytes NF4 code book (normal-float quantiles), so the values match a Linear4bit's NF4.
_NF4_CODE = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)  # fmt: skip
_MIN_BYTES = 64 * 2**20
_QUANT_CHUNK_ELEMENTS = 64 * 2**20


def nf4_embedding_requested():
    return os.environ.get("UNSLOTH_NF4_EMBEDDING", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _code(device):
    return torch.tensor(_NF4_CODE, dtype = torch.float32, device = device)


def quantize_rows_nf4(rows):
    """[R, H] float -> (packed uint8 [R, H // 2], absmax fp32 [R, H // 64]). First value in the high nibble."""
    R, H = rows.shape
    x = rows.float().reshape(R, H // NF4_BLOCKSIZE, NF4_BLOCKSIZE)
    absmax = x.abs().amax(dim = -1)
    scale = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
    x = (x / scale.unsqueeze(-1)).reshape(R, H)
    code = _code(rows.device)
    mids = (code[1:] + code[:-1]) * 0.5
    q = torch.bucketize(x, mids).to(torch.uint8)
    packed = (q[:, 0::2] << 4) | q[:, 1::2]
    return packed.contiguous(), absmax.contiguous()


def dequantize_rows_nf4(packed, absmax, dtype):
    """Inverse of quantize_rows_nf4 for any leading shape: [..., H // 2] uint8 -> [..., H] dtype."""
    code = _code(packed.device)
    hi = code[(packed >> 4).long()]
    lo = code[(packed & 0x0F).long()]
    blocks = packed.shape[-1] * 2 // NF4_BLOCKSIZE
    x = torch.stack((hi, lo), dim = -1).reshape(*packed.shape[:-1], blocks, NF4_BLOCKSIZE)
    x = x * absmax.unsqueeze(-1)
    return x.reshape(*packed.shape[:-1], packed.shape[-1] * 2).to(dtype)


# `weight` is a zero-stride stand-in: metadata reads are free, any value read dequantizes.

_METADATA = set()
for _name in ("shape", "dtype", "device", "requires_grad", "ndim", "is_cuda", "is_meta", "layout",
              "is_leaf", "grad", "grad_fn", "is_sparse", "is_quantized", "is_nested", "names"):  # fmt: skip
    _attr = getattr(torch.Tensor, _name, None)
    if _attr is not None and hasattr(_attr, "__get__"):
        _METADATA.add(_attr.__get__)
for _name in ("size", "dim", "numel", "element_size", "data_ptr", "nelement", "get_device",
              "is_floating_point", "is_contiguous", "stride", "__len__"):  # fmt: skip
    _attr = getattr(torch.Tensor, _name, None)
    if _attr is not None:
        _METADATA.add(_attr)


_DATA_SET = torch._C.TensorBase.data.__set__
_NBYTES = torch._C.TensorBase.nbytes.__get__
_INPLACE_DUNDERS = {"__setitem__", "__iadd__", "__isub__", "__imul__", "__itruediv__"}


class _NF4EmbeddingWeight(torch.Tensor):
    @staticmethod
    def __new__(cls, owner):
        packed = owner.nf4_packed
        base = owner.__dict__.get("_nf4_scalar")
        if base is None or base.device != packed.device:
            base = torch.zeros((), dtype = owner._nf4_dtype, device = packed.device)
            object.__setattr__(owner, "_nf4_scalar", base)
        base = base.expand(packed.shape[0], packed.shape[1] * 2)
        self = torch.Tensor._make_subclass(cls, base, False)
        self._nf4_owner = weakref.ref(owner)
        return self

    def _materialize(self):
        owner = self._nf4_owner()
        if owner is None:
            raise RuntimeError("Unsloth: the NF4 embedding behind this weight no longer exists.")
        if not is_nf4_embedding(owner) or "weight" in owner._parameters:
            return owner.weight.detach()  # restored to a dense table since
        return owner.dequantize_weight()

    @classmethod
    def __torch_function__(
        cls,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = kwargs or {}
        if func in _METADATA:
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)
        if func == _NBYTES:
            return args[0].numel() * args[0].element_size()
        if func is torch.Tensor.untyped_storage:
            # Size queries (export disk estimates) must not decode the whole table.
            return torch.empty(args[0].shape, dtype = args[0].dtype, device = "meta").untyped_storage()
        if func is torch.Tensor.requires_grad_:
            if not (args[1] if len(args) > 1 else kwargs.get("requires_grad", True)):
                return args[0]
            raise RuntimeError(
                "Unsloth: this embedding is stored in NF4 because it was frozen. Call "
                "`unsloth.models.nf4_embedding.dequantize_nf4_embeddings(model)` (or unset "
                "UNSLOTH_NF4_EMBEDDING) before training it."
            )
        unwrap = lambda x: x._materialize() if isinstance(x, _NF4EmbeddingWeight) else x
        if func == _DATA_SET:
            # `weight.data = new` (resize_token_embeddings, merges): become a plain table, then assign.
            owner = args[0]._nf4_owner()
            _restore_plain(owner)
            owner.weight.data = unwrap(args[1])
            return None
        name = getattr(func, "__name__", "")
        target_key = next((k for k in ("tensor", "input", "self") if k in kwargs), None)
        target = args[0] if args else kwargs.get(target_key)
        if isinstance(target, _NF4EmbeddingWeight) and (
            name in _INPLACE_DUNDERS or (name.endswith("_") and not name.endswith("__"))
        ):
            # In-place writes (nn.init, PEFT merges, row edits) land on a restored dense parameter.
            owner = target._nf4_owner()
            if not args:
                kwargs = {k: v for k, v in kwargs.items() if k != target_key}
            rest, kwargs = tree_map(unwrap, tuple(args[1:])), tree_map(unwrap, kwargs)
            _restore_plain(owner)
            if args:
                return func(owner.weight, *rest, **kwargs)
            return func(**kwargs, **{target_key: owner.weight})
        args, kwargs = tree_map(unwrap, args), tree_map(unwrap, kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    def __reduce_ex__(self, protocol):
        return self._materialize().__reduce_ex__(protocol)

    def __deepcopy__(self, memo):
        return self._materialize().clone()

    def __repr__(self, *args, **kwargs):
        return f"NF4EmbeddingWeight(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"


def _nf4_forward(self, input):
    ids = input.reshape(-1).to(self.nf4_packed.device)
    packed = self.nf4_packed.index_select(0, ids)
    absmax = self.nf4_absmax.index_select(0, ids)
    out = dequantize_rows_nf4(packed, absmax, self._nf4_dtype)
    out = out.reshape(*input.shape, packed.shape[-1] * 2)
    # Output dtype of the replaced forward (forced-float32 Gemma 4 returns float32 from a 16-bit table).
    out_dtype = self.__dict__.get("_nf4_out_dtype", self._nf4_dtype)
    scale = getattr(self, "embed_scale", None)
    if scale is not None:
        out = out.to(out_dtype) * scale.to(device = out.device, dtype = out_dtype)
    elif out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out


def _nf4_weight_get(self):
    if "weight" in self._parameters:
        return self._parameters["weight"]
    if self.__dict__.get("_nf4_hidden"):
        return None
    return _NF4EmbeddingWeight(self)


def _nf4_setattr(self, name, value):
    if name == "weight":
        _restore_plain(self)
    nn.Module.__setattr__(self, name, value)


def _nf4_dequantize_weight(self, device = None):
    """The full table in its original dtype (chunked, on `device`, default the packed buffer's)."""
    device = self.nf4_packed.device if device is None else torch.device(device)
    V = self.nf4_packed.shape[0]
    out = torch.empty(V, self.nf4_packed.shape[1] * 2, dtype = self._nf4_dtype, device = device)
    step = max(1, _QUANT_CHUNK_ELEMENTS // max(1, out.shape[1]))
    for i in range(0, V, step):
        out[i : i + step] = dequantize_rows_nf4(
            self.nf4_packed[i : i + step], self.nf4_absmax[i : i + step], self._nf4_dtype
        ).to(device)
    return out


def _nf4_extra_repr(self):
    return nn.Embedding.extra_repr(self) + ", nf4"


def _state_dict_hook(module, state_dict, prefix, local_metadata):
    if is_nf4_embedding(module) and "weight" not in module._parameters:
        state_dict[prefix + "weight"] = _NF4EmbeddingWeight(module)
    return state_dict


def _load_state_dict_pre_hook(
    module, state_dict, prefix, local_metadata, strict, missing_keys, *args
):
    key = prefix + "weight"
    if is_nf4_embedding(module) and key not in state_dict and "weight" not in module._parameters:
        missing_keys.append(key)
    elif is_nf4_embedding(module) and key in state_dict:
        value = state_dict[key]
        if isinstance(value, _NF4EmbeddingWeight) and value._nf4_owner() is module:
            state_dict.pop(key)  # its own table back: nothing to load
            return
        if isinstance(value, _NF4EmbeddingWeight):
            state_dict[key] = value._materialize()
        # Loaded rows are not the checkpoint's: keep them exact (and shape-checked) as a dense table.
        _restore_plain(module)


def _nf4_deepcopy(self, memo):
    # Copies are dense (PEFT modules_to_save / trainable copies need a real parameter).
    dup = copy._reconstruct(self, memo, *self.__reduce_ex__(4))
    _restore_plain(dup)
    return dup


_NF4_CLASSES = {}


def _nf4_class(base):
    cls = _NF4_CLASSES.get(base)
    if cls is None:
        cls = type(
            base.__name__,
            (base,),
            {
                "forward": _nf4_forward,
                "weight": property(_nf4_weight_get),
                "__setattr__": _nf4_setattr,
                "dequantize_weight": _nf4_dequantize_weight,
                "extra_repr": _nf4_extra_repr,
                "__deepcopy__": _nf4_deepcopy,
                "_unsloth_nf4_embedding": True,
                "_unsloth_nf4_base_class": base,
                "__module__": base.__module__,
                "__qualname__": base.__qualname__,
            },
        )
        _NF4_CLASSES[base] = cls
    return cls


def is_nf4_embedding(module):
    return getattr(type(module), "_unsloth_nf4_embedding", False)


def _supported(module):
    """nn.Embedding itself, or a Gemma-style scaled embedding (lookup * embed_scale); nothing whose
    forward does more, and no max_norm (it renormalizes the stored rows)."""
    if not isinstance(module, nn.Embedding) or is_nf4_embedding(module):
        return False
    if module.max_norm is not None or module.sparse:
        return False
    forward = type(module).forward
    if forward is nn.Embedding.forward:
        return True
    return type(module).__name__.endswith("ScaledWordEmbedding") and hasattr(module, "embed_scale")


def _quantize_into(module, weight):
    V, H = weight.shape
    packed = torch.empty(V, H // 2, dtype = torch.uint8, device = weight.device)
    absmax = torch.empty(V, H // NF4_BLOCKSIZE, dtype = torch.float32, device = weight.device)
    step = max(1, _QUANT_CHUNK_ELEMENTS // H)
    with torch.no_grad():
        for i in range(0, V, step):
            packed[i : i + step], absmax[i : i + step] = quantize_rows_nf4(weight[i : i + step])
    module.register_buffer("nf4_packed", packed, persistent = False)
    module.register_buffer("nf4_absmax", absmax, persistent = False)


def _probe_out_dtype(module):
    try:
        with torch.no_grad():
            ids = torch.zeros(1, 1, dtype = torch.long, device = module.weight.device)
            return torch._dynamo.disable(type(module).forward)(module, ids).dtype
    except Exception:
        return module.weight.dtype


def _quantize_module(module):
    weight = module._parameters["weight"]
    dtype = weight.dtype
    base = type(module)
    object.__setattr__(module, "_nf4_out_dtype", _probe_out_dtype(module))
    _quantize_into(module, weight.detach())
    del module._parameters["weight"]
    object.__setattr__(module, "_nf4_dtype", dtype)
    module.__class__ = _nf4_class(base)
    if not getattr(module, "_unsloth_nf4_hooks", False):
        module._register_state_dict_hook(_state_dict_hook)
        module._register_load_state_dict_pre_hook(_load_state_dict_pre_hook, with_module = True)
        object.__setattr__(module, "_unsloth_nf4_hooks", True)
    return weight.numel() * weight.element_size(), (
        module.nf4_packed.numel() + module.nf4_absmax.numel() * 4
    )


def _restore_plain(module):
    if not is_nf4_embedding(module) or "weight" in module._parameters:
        return
    weight = module.dequantize_weight()
    module.__class__ = type(module)._unsloth_nf4_base_class
    del module._buffers["nf4_packed"]
    del module._buffers["nf4_absmax"]
    module.register_parameter("weight", nn.Parameter(weight, requires_grad = False))


def dequantize_nf4_embeddings(model):
    """Turn every NF4 embedding of `model` back into a plain 16-bit nn.Embedding (lossy: NF4 values)."""
    n = 0
    for module in model.modules():
        if is_nf4_embedding(module):
            _restore_plain(module)
            n += 1
    return n


def _shared_with_output(weight, model):
    try:
        out = model.get_output_embeddings()
    except Exception:
        out = None
    # PEFT wrappers (modules_to_save on lm_head) keep the tied original underneath.
    heads = [out, getattr(out, "original_module", None), getattr(out, "base_layer", None)]
    for head in heads:
        head = getattr(head, "weight", None)
        if head is not None and (head is weight or head.data_ptr() == weight.data_ptr()):
            return True
    return False


def _config_ties(model):
    config = getattr(model, "config", None)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return bool(
        getattr(text, "tie_word_embeddings", False) or getattr(config, "tie_word_embeddings", False)
    )


def _input_table_matches_checkpoint(model, embeddings):
    """Merged exports read a frozen NF4 table back from the checkpoint, so tables with rows the
    checkpoint lacks (resized, or seeded by add_new_tokens) stay 16-bit."""
    if any(getattr(m, "_need_to_train_embeddings", False) for m in model.modules()):
        return False
    weight = getattr(embeddings, "weight", None)
    path = getattr(getattr(model, "config", None), "_name_or_path", None)
    if weight is None or not path:
        return False
    try:
        if os.path.isdir(path):
            config_file = os.path.join(path, "config.json")
        else:
            from huggingface_hub import try_to_load_from_cache
            config_file = try_to_load_from_cache(path, "config.json")
        with open(config_file, "r", encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return False
    vocab = config.get("vocab_size", config.get("text_config", {}).get("vocab_size"))
    return vocab == weight.shape[0]


def quantize_frozen_embeddings_nf4(
    model,
    force = None,
    verbose = True,
):
    """Store every frozen, untied, large nn.Embedding of a 4-bit loaded model in NF4. Returns bytes saved."""
    if force is None and not nf4_embedding_requested():
        return 0
    if not force:
        qc = getattr(getattr(model, "config", None), "quantization_config", None)
        qc = qc.get("load_in_4bit") if isinstance(qc, dict) else getattr(qc, "load_in_4bit", False)
        if not (getattr(model, "is_loaded_in_4bit", False) or qc):
            return 0
        if (
            getattr(model, "_unsloth_fast_inference", False)
            or getattr(model, "vllm_engine", None) is not None
        ):
            return 0  # vLLM reads the 16-bit table directly
    try:
        input_embeddings = model.get_input_embeddings()
    except Exception:
        input_embeddings = None
    input_table_ok = force or _input_table_matches_checkpoint(model, input_embeddings)
    saved = 0
    converted = []
    for name, module in model.named_modules():
        if not _supported(module):
            continue
        weight = module._parameters.get("weight", None)
        if (
            weight is None
            or weight.requires_grad
            or weight.device.type == "meta"
            or (weight.device.type == "cpu" and not force)  # host tables were offloaded on purpose
            or getattr(module, "_unsloth_offload_hooks_installed", False)
            or getattr(module, "_hf_hook", None) is not None
            or weight.dim() != 2
            or weight.shape[1] % NF4_BLOCKSIZE != 0
            or not weight.is_floating_point()
            or weight.numel() * weight.element_size() < _MIN_BYTES
            or _shared_with_output(weight, model)
        ):
            continue
        # PEFT-wrapped tables: wrapper merges write through `weight.data`, which would be lost here.
        if (
            ".original_module" in name
            or ".modules_to_save." in name
            or "token_adapter" in name
            or name.endswith(".base_layer")
        ):
            continue
        if module is input_embeddings and (not input_table_ok or _config_ties(model)):
            continue
        try:
            before, after = _quantize_module(module)
        except torch.OutOfMemoryError:
            # Ranks must agree on the layout; a single process keeps the table 16-bit instead.
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                raise
            continue
        saved += before - after
        converted.append(name)
    if converted:
        # Identical on every rank: keep them out of DDP's per-forward buffer broadcast.
        ignore = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
        for name in converted:
            for buffer in ("nf4_packed", "nf4_absmax"):
                fqn = f"{name}.{buffer}" if name else buffer
                if fqn not in ignore:
                    ignore.append(fqn)
        model._ddp_params_and_buffers_to_ignore = ignore
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if verbose:
            print(
                f"Unsloth: Stored {len(converted)} frozen embedding(s) in NF4 to save "
                f"{round(saved / 2**30, 2)} GB of VRAM."
            )
    return saved


@contextlib.contextmanager
def nf4_weights_hidden(model):
    """NF4 tables report `weight = None` inside, so a merged export reads them from the checkpoint."""
    modules = [m for m in model.modules() if is_nf4_embedding(m)]
    for module in modules:
        object.__setattr__(module, "_nf4_hidden", True)
    try:
        yield
    finally:
        for module in modules:
            module.__dict__.pop("_nf4_hidden", None)
