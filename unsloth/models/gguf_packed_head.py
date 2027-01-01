# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Untied GGUF output head kept as its blocks, decoded one vocabulary chunk at a time; tied heads stay dense."""

import functools
import os
import types
import weakref

import torch
from torch import nn

from . import gguf_packed as _gp

__all__ = [
    "UnslothGGUFOutputHead",
    "packed_output_head_enabled",
    "densify_packed_output_head",
    "densify_packed_output_heads",
    "share_packed_output_head",
    "patch_peft_for_packed_output_head",
]


def _zoo_packed_head_ce():
    try:
        from unsloth_zoo.fused_losses import packed_head
    except Exception:
        return False
    return getattr(packed_head, "PACKED_LM_HEAD_CE", 0) >= 1


def packed_output_head_enabled():
    """Needs an unsloth_zoo whose fused cross entropy scores a packed head, else the loss would decode all of it."""
    flag = os.environ.get("UNSLOTH_GGUF_PACKED_LM_HEAD", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return _zoo_packed_head_ce()


# One decoded vocabulary chunk: 128 MiB at 16-bit.
_FORWARD_CHUNK_ELEMS = 1 << 26


def _vocab_step(in_features):
    step = _FORWARD_CHUNK_ELEMS // max(int(in_features), 1)
    return max(256, step // 256 * 256)


# ggml 14 is Q6_K, which RTX 30 loses 30% with, so (8, 6) omits it; types not listed were not timed.
_FAST_BLOCKS = {(8, 6): (12, 8), (8, 9): (12, 14, 8), (12, 0): (12, 14, 8)}
_FAST_ROWS = 16


@functools.cache
def _kernel_decode():
    decode = _gp.gguf_eager_ops().dequantize

    def linear(
        x,
        packed,
        ggml_type,
        shape,
        bias = None,
    ):
        return nn.functional.linear(x, decode(packed, ggml_type, shape, x.dtype), bias)

    def linear_backward_input(grad_output, packed, ggml_type, shape):
        return torch.matmul(grad_output, decode(packed, ggml_type, shape, grad_output.dtype))

    return types.SimpleNamespace(
        dequantize = decode, linear = linear, linear_backward_input = linear_backward_input
    )


# Radeon 8060S, RX 9060 XT and AI PRO R9700 / RX 9070, all measured.
_KERNEL_DECODE_ARCHS = ("gfx1151", "gfx1200", "gfx1201")


@functools.cache
def _kernel_decode_measured(device, ggml_type):
    if device.type != "cuda":
        return False
    arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "")
    arch = arch.split(":")[0].strip().lower()
    return arch in _KERNEL_DECODE_ARCHS and _gp._zoo_unpacks_well(device, ggml_type)


def _head_ops(packed, ggml_type):
    """Before torch 2.14, so on every ROCm torch, gguf_ops() unpacks blocks with PyTorch operations. The kernel gives the
    same bits, 2.5 to 24 times faster on Radeon. UNSLOTH_GGUF_HEAD_KERNEL=0 brings the PyTorch operations back."""
    ops = _gp.gguf_ops()
    if (
        ops.name == "reference"
        and not torch.compiler.is_compiling()
        and os.environ.get("UNSLOTH_GGUF_HEAD_KERNEL", "1").strip().lower()
        not in ("0", "false", "no", "off")
        and os.environ.get("UNSLOTH_GGUF_KERNELS", "auto").strip().lower() in ("auto", "")
        and (
            _kernel_decode_measured(packed.device, int(ggml_type))
            if _gp._ON_ROCM
            else _gp._nvidia_kernels_launch(packed.device)
        )
    ):
        return _kernel_decode()
    return ops


def _rows_read_packed(packed, ggml_type, shape, dtype):
    if not packed.is_cuda or _gp.gguf_ops().name == "reference":
        return 0
    try:
        from unsloth_zoo.gguf_kernels import ops
        x = torch.empty((0,), dtype = dtype, device = packed.device)
        if ops._fused_ok(x, int(ggml_type)):
            return ops._linear_fused_rows(x, int(ggml_type), shape)
    except (ImportError, AttributeError, TypeError):
        pass
    return 0


def _rows_as_fast_packed(packed, ggml_type):
    if not packed.is_cuda or _ON_ROCM:
        return 0
    fast = _FAST_BLOCKS.get(tuple(torch.cuda.get_device_capability(packed.device)), ())
    return _FAST_ROWS if int(ggml_type) in fast else 0


def _card_is_short(model, head, rows):
    from . import _utils

    if any(
        getattr(getattr(m, "_unsloth_block_swap", None), "indices", None)
        for m in _utils._wrapper_chain(model)
    ):
        return True
    packed = head._parameters["weight_packed"]
    free = _utils._offload_free_bytes(model, [packed.device])[packed.device]
    grows = head.out_features * head.in_features * head.compute_dtype.itemsize - packed.nbytes
    return free - grows < _utils._training_reserve_bytes(model, batch_size = rows)[0]


def _chunked_logits(head, x):
    x2 = x.reshape(-1, x.shape[-1])
    V, H = head.out_features, head.in_features
    packed = head._parameters["weight_packed"]
    if (
        head.__dict__.get(_SHARED_DECODE) is not None
        and 0 < x2.shape[0] <= _rows_read_packed(packed, head.ggml_type, (V, H), x2.dtype)
        and not torch.compiler.is_compiling()
    ):
        y = _gp._packed_matmul(x2, packed, head.ggml_type, (V, H), None, None, False)
        return y.view(*x.shape[:-1], V)
    out = x2.new_empty((x2.shape[0], V))
    step, ops = _vocab_step(H), _head_ops(packed, head.ggml_type)
    for start in range(0, V, step):
        stop = min(V, start + step)
        out[:, start:stop] = _gp._packed_matmul(
            x2, packed[start:stop], head.ggml_type, (stop - start, H), None, None, False, ops
        )
    return out.view(*x.shape[:-1], V)


def _chunked_grad_input(head, grad):
    g2 = grad.reshape(-1, grad.shape[-1])
    V, H = head.out_features, head.in_features
    packed = head._parameters["weight_packed"]
    out = None
    step, ops = _vocab_step(H), _head_ops(packed, head.ggml_type)
    for start in range(0, V, step):
        stop = min(V, start + step)
        part = _gp._packed_matmul(
            g2[:, start:stop].contiguous(),
            packed[start:stop],
            head.ggml_type,
            (stop - start, H),
            None,
            None,
            True,
            ops,
        ).float()
        out = part if out is None else out.add_(part)
    return out.to(grad.dtype).view(*grad.shape[:-1], H)


class _PackedHeadLinear(torch.autograd.Function):
    """Chunked logits whose backward returns dX only, since W is frozen."""

    @staticmethod
    def forward(ctx, x, head):
        ctx.head = head
        with torch.no_grad():
            return _chunked_logits(head, x)

    @staticmethod
    def backward(ctx, grad_output):
        with torch.no_grad():
            return _chunked_grad_input(ctx.head, grad_output), None


class UnslothGGUFOutputHead(_gp.UnslothGGUFLinear):
    """Untied GGUF output head kept as blocks. Reading `weight` decodes it whole: use `unsloth_weight_meta()`."""

    _unsloth_packed_lm_head = True

    def unsloth_scoring_weight(self):
        shared = self.__dict__.get(_SHARED_DECODE)
        if shared is None:
            return self.weight
        held = shared[0]() if shared[0] is not None else None
        if held is None:
            from unsloth_zoo.fused_losses.packed_head import PackedHeadWeight
            held = PackedHeadWeight(self)
            shared[0] = weakref.ref(held)
        return held

    def unsloth_decode_rows(
        self,
        start,
        stop,
        dtype = None,
    ):
        packed = self._parameters["weight_packed"][start:stop]
        return _head_ops(packed, self.ggml_type).dequantize(
            packed, self.ggml_type, (stop - start, self.in_features), dtype or self.compute_dtype
        )

    def unsloth_gather_rows(
        self,
        index,
        dtype = None,
    ):
        packed = self._parameters["weight_packed"]
        rows = packed.index_select(0, index.to(packed.device))
        return _head_ops(rows, self.ggml_type).dequantize(
            rows, self.ggml_type, (rows.shape[0], self.in_features), dtype or self.compute_dtype
        )

    def unsloth_weight_meta(self):
        packed = self._parameters["weight_packed"]
        return torch.empty((0,), dtype = self.compute_dtype, device = packed.device)

    def unsloth_densify(self, reason = "this trainer scores a dense lm_head"):
        """Decode to a dense frozen nn.Linear in place, for losses with no packed-head route (unsloth_zoo calls it)."""
        return densify_packed_output_head(self, reason = reason)

    def forward(self, x):
        dtype = _gp._compute_dtype(x)
        if x.dtype != dtype:
            x = x.to(dtype)
        if torch.is_grad_enabled() and x.requires_grad:
            return _PackedHeadLinear.apply(x, self)
        with torch.no_grad():
            y = _gp._token_in_one_launch(self, x, None)
            return _chunked_logits(self, x) if y is None else y


_SHARED_DECODE = "_unsloth_shared_decode"
_ON_ROCM = _gp._ON_ROCM


def _scores_by_vocabulary_chunk(args):
    try:
        from unsloth_zoo.fused_losses.packed_head import _LOGPROBS, PackedHeadWeight  # noqa: F401
    except ImportError:
        return False
    whole = (
        "entropy_coef",
        "use_adaptive_entropy",
        "unsloth_distillation_coef",
        "use_liger_kernel",
    )
    return _LOGPROBS and not any(getattr(args, name, None) for name in whole)


def share_packed_output_head(model, args = None):
    """True keeps the head packed for GRPO; False decodes it once, e.g. where rollouts run slower packed and the card has room."""
    flag = os.environ.get("UNSLOTH_GRPO_PACKED_LM_HEAD", "1").strip().lower()
    if flag in ("0", "false", "no", "off") or not isinstance(model, nn.Module):
        return False
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return False
    heads = [m for m in model.modules() if isinstance(m, UnslothGGUFOutputHead)]
    if len(heads) != 1 or not _scores_by_vocabulary_chunk(args):
        return False
    head = heads[0]
    rows = getattr(args, "per_device_train_batch_size", None) or 1
    rows *= max(
        getattr(args, "steps_per_generation", None) or 1,
        getattr(args, "gradient_accumulation_steps", None) or 1,
    )
    shape = (head.out_features, head.in_features)
    packed = head._parameters["weight_packed"]
    if rows > _rows_read_packed(packed, head.ggml_type, shape, head.compute_dtype):
        return False
    if rows > _rows_as_fast_packed(packed, head.ggml_type) and not _card_is_short(
        model, head, rows
    ):
        return False
    head.__dict__.setdefault(_SHARED_DECODE, [None])
    return True


def keep_head_packed(model, module, name, output_embeddings, weight_scale):
    if module is not output_embeddings and not name.endswith("lm_head"):
        return False
    if weight_scale is not None or module.bias is not None or module.input_permutation is not None:
        return False
    if getattr(model.config.get_text_config(), "tie_word_embeddings", False):
        return False
    weight = module.weight
    if weight.dtype != torch.uint8 or weight.dim() != 2:
        return False
    if int(module.ggml_type) in _gp._UNPACKED_TYPES:
        return False
    return packed_output_head_enabled()


def densify_packed_output_head(module, reason = "lm_head is trained"):
    """Decode a packed output head to a frozen 16-bit nn.Linear in place (same object, so references hold)."""
    if not isinstance(module, UnslothGGUFOutputHead):
        return False
    weight = module.dequantize_weight()
    module._parameters.pop("weight_packed")
    module._buffers.pop("input_permutation", None)
    module._buffers.pop("input_inverse", None)
    module.__dict__.pop("_unsloth_packed_state", None)
    module.__dict__.pop(_SHARED_DECODE, None)
    _gp._swap_class(module, nn.Linear)
    module.weight = nn.Parameter(weight, requires_grad = False)
    print(
        f"Unsloth: {reason}, so the packed GGUF output head is decoded to "
        f"{str(weight.dtype).replace('torch.', '')} ({weight.numel() * weight.element_size() / 2**30:.2f} GiB)."
    )
    return True


def densify_packed_output_heads(*models, reason = "this trainer scores a dense lm_head"):
    """Decode every packed output head under `models` in place; returns how many were decoded."""
    seen, decoded = set(), 0
    for model in models:
        if not isinstance(model, nn.Module):
            continue
        for module in model.modules():
            if isinstance(module, UnslothGGUFOutputHead) and id(module) not in seen:
                seen.add(id(module))
                decoded += bool(densify_packed_output_head(module, reason = reason))
    return decoded


def patch_peft_for_packed_output_head():
    """Decode a packed head before PEFT wraps it (modules_to_save copies it; a LoRA layer adds to it)."""
    try:
        from peft.tuners.lora.model import LoraModel
        from peft.utils.other import ModulesToSaveWrapper
    except Exception:
        return False
    init = ModulesToSaveWrapper.__init__
    if not getattr(init, "_unsloth_packed_head", False):

        def __init__(self, module_to_save, *args, **kwargs):
            densify_packed_output_head(module_to_save)
            return init(self, module_to_save, *args, **kwargs)

        __init__._unsloth_packed_head = True
        ModulesToSaveWrapper.__init__ = __init__
    create = LoraModel.__dict__.get("_create_new_module")
    if isinstance(create, staticmethod) and not getattr(
        create.__func__, "_unsloth_packed_head", False
    ):
        original = create.__func__

        def _create_new_module(lora_config, adapter_name, target, *args, **kwargs):
            densify_packed_output_head(target)
            return original(lora_config, adapter_name, target, *args, **kwargs)

        _create_new_module._unsloth_packed_head = True
        _create_new_module.__wrapped__ = original
        LoraModel._create_new_module = staticmethod(_create_new_module)
    try:
        from peft.utils.other import TrainableTokensWrapper
    except Exception:
        TrainableTokensWrapper = None
    if TrainableTokensWrapper is not None:
        tt_wrap_init = TrainableTokensWrapper.__init__
        if not getattr(tt_wrap_init, "_unsloth_packed_head", False):

            def _tt_wrap_init(self, module_to_save, *args, **kwargs):
                densify_packed_output_head(module_to_save)
                return tt_wrap_init(self, module_to_save, *args, **kwargs)

            _tt_wrap_init._unsloth_packed_head = True
            TrainableTokensWrapper.__init__ = _tt_wrap_init
    try:
        from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
    except Exception:
        TrainableTokensLayer = None
    if TrainableTokensLayer is not None:
        tt_layer_init = TrainableTokensLayer.__init__
        if not getattr(tt_layer_init, "_unsloth_packed_head", False):

            def _tt_layer_init(self, base_layer, *args, **kwargs):
                densify_packed_output_head(base_layer)
                return tt_layer_init(self, base_layer, *args, **kwargs)

            _tt_layer_init._unsloth_packed_head = True
            TrainableTokensLayer.__init__ = _tt_layer_init
    return True


patch_peft_for_packed_output_head()
