# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A frozen, untied GGUF output head (`output.weight`) that stays in its GGUF blocks.

The 16-bit [V, H] head is the largest dense tensor a packed GGUF load used to keep (2.4 GiB for a 27B model with a
248k vocabulary). Here it keeps its blocks and decodes one vocabulary chunk at a time:
- logits (generate, logits_to_keep, eval) are computed chunk by chunk, and so is dX when they need a gradient;
- the training loss goes through unsloth_zoo's packed head cross entropy (`fused_losses.packed_head`), which decodes
  each vocabulary chunk once per step and never builds the whole head.
A tied head shares the input embedding's table, which the embedding lookup needs dense, so it stays dense (one table,
no copy). LoRA or full training of lm_head decodes it to 16-bit first (see `densify_packed_output_head`).
`UNSLOTH_GGUF_PACKED_LM_HEAD=0` keeps every head dense, as before.
"""

import os

import torch
from torch import nn

from . import gguf_packed as _gp

__all__ = [
    "UnslothGGUFOutputHead",
    "packed_output_head_enabled",
    "densify_packed_output_head",
    "patch_peft_for_packed_output_head",
]


def _zoo_packed_head_ce():
    try:
        from unsloth_zoo.fused_losses import packed_head
    except Exception:
        return False
    return getattr(packed_head, "PACKED_LM_HEAD_CE", 0) >= 1


def packed_output_head_enabled():
    """Whether a packed load keeps an untied quantized GGUF head packed: on unless UNSLOTH_GGUF_PACKED_LM_HEAD=0, and
    only with an unsloth_zoo whose fused cross entropy scores a packed head (else the loss would decode all of it)."""
    flag = os.environ.get("UNSLOTH_GGUF_PACKED_LM_HEAD", "1").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    return _zoo_packed_head_ce()


# Elements of one decoded vocabulary chunk in the head's own forward (128 MiB in 16-bit).
_FORWARD_CHUNK_ELEMS = 1 << 26


def _vocab_step(in_features):
    step = _FORWARD_CHUNK_ELEMS // max(int(in_features), 1)
    return max(256, step // 256 * 256)


def _chunked_logits(head, x):
    x2 = x.reshape(-1, x.shape[-1])
    V, H = head.out_features, head.in_features
    packed = head._parameters["weight_packed"]
    out = x2.new_empty((x2.shape[0], V))
    step = _vocab_step(H)
    for start in range(0, V, step):
        stop = min(V, start + step)
        out[:, start:stop] = _gp._packed_matmul(
            x2, packed[start:stop], head.ggml_type, (stop - start, H), None, None, False
        )
    return out.view(*x.shape[:-1], V)


def _chunked_grad_input(head, grad):
    g2 = grad.reshape(-1, grad.shape[-1])
    V, H = head.out_features, head.in_features
    packed = head._parameters["weight_packed"]
    out = None
    step = _vocab_step(H)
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
        ).float()
        out = part if out is None else out.add_(part)
    return out.to(grad.dtype).view(*grad.shape[:-1], H)


class _PackedHeadLinear(torch.autograd.Function):
    """logits = x @ W.T over vocabulary chunks; dX = dlogits @ W over the same chunks. W is frozen."""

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
    """The untied GGUF output head kept as its blocks (`weight_packed` uint8 `(V, row_bytes)`). Implements unsloth_zoo's
    packed head protocol (`unsloth_decode_rows`, `unsloth_gather_rows`, `unsloth_weight_meta`). `weight` still
    decodes the whole head on every read, so callers that only need its dtype / device use `unsloth_weight_meta()` (llama.output_head_weight)."""

    _unsloth_packed_lm_head = True

    def unsloth_decode_rows(
        self,
        start,
        stop,
        dtype = None,
    ):
        packed = self._parameters["weight_packed"][start:stop]
        return _gp.gguf_ops().dequantize(
            packed, self.ggml_type, (stop - start, self.in_features), dtype or self.compute_dtype
        )

    def unsloth_gather_rows(
        self,
        index,
        dtype = None,
    ):
        packed = self._parameters["weight_packed"]
        rows = packed.index_select(0, index.to(packed.device))
        return _gp.gguf_ops().dequantize(
            rows, self.ggml_type, (rows.shape[0], self.in_features), dtype or self.compute_dtype
        )

    def unsloth_weight_meta(self):
        packed = self._parameters["weight_packed"]
        return torch.empty((0,), dtype = self.compute_dtype, device = packed.device)

    def forward(self, x):
        dtype = _gp._compute_dtype(x)
        if x.dtype != dtype:
            x = x.to(dtype)
        if torch.is_grad_enabled() and x.requires_grad:
            return _PackedHeadLinear.apply(x, self)
        with torch.no_grad():
            return _chunked_logits(self, x)


def keep_head_packed(model, module, name, output_embeddings, weight_scale):
    """Whether `convert_gguf_packed_model` keeps this GgufLinear packed as the output head."""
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
    """Decode a packed output head to a frozen 16-bit nn.Linear in place (same object, so ties and references hold).
    For LoRA on lm_head or training it as a full module; returns True when it was packed."""
    if not isinstance(module, UnslothGGUFOutputHead):
        return False
    weight = module.dequantize_weight()
    module._parameters.pop("weight_packed")
    module._buffers.pop("input_permutation", None)
    module._buffers.pop("input_inverse", None)
    module.__dict__.pop("_unsloth_packed_state", None)
    _gp._swap_class(module, nn.Linear)
    module.weight = nn.Parameter(weight, requires_grad = False)
    print(
        f"Unsloth: {reason}, so the packed GGUF output head is decoded to "
        f"{str(weight.dtype).replace('torch.', '')} ({weight.numel() * weight.element_size() / 2**30:.2f} GiB)."
    )
    return True


def patch_peft_for_packed_output_head():
    """PEFT wrapping a packed head (modules_to_save copies it to train it; a LoRA layer adds to it): decode it first."""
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
        LoraModel._create_new_module = staticmethod(_create_new_module)
    return True


patch_peft_for_packed_output_head()
