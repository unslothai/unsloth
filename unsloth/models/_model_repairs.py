# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Repairs for model classes of single transformers versions, applied when such a model loads."""

import functools
import inspect
import logging

import torch

__all__ = [
    "repair_granite4_without_mamba",
    "repair_model_type",
    "repair_olmo3_sliding_rope",
]

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_unsloth_repaired"


def repair_olmo3_sliding_rope():
    """transformers 5.0 to 5.12 scale the RoPE of every Olmo 3 layer; only the full attention layers have the scaling."""
    try:
        from transformers.models.olmo3 import modeling_olmo3 as olmo3

        rope, layer, base = (
            olmo3.Olmo3RotaryEmbedding,
            olmo3.Olmo3DecoderLayer,
            olmo3.Olmo3PreTrainedModel,
        )
        # Other versions name the kind of layer here.
        names = {
            *inspect.signature(rope.__init__).parameters,
            *inspect.signature(rope.forward).parameters,
        }
        post_init, layer_forward = base.post_init, layer.forward
    except Exception as e:
        logger.info(f"Unsloth: Skipping the Olmo 3 RoPE repair ({e})")
        return
    if names & {"rope_type", "layer_type"} or getattr(base, _PATCH_FLAG, False):
        return

    @torch.no_grad()
    def add_sliding_rope(module, args, kwargs, output):
        if module.rope_type == "default" or len(output) != 2:
            return None
        x = args[0] if args else kwargs["x"]
        position_ids = args[1] if len(args) > 1 else kwargs["position_ids"]
        config = module.config
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        # Not a buffer: a load through the meta device would leave a new one empty.
        # Made on the device: a copy from the CPU would stop every forward, and CUDA graphs.
        steps = torch.arange(0, dim, 2, device = x.device).float() / dim
        inv_freq = 1.0 / config.rope_parameters["rope_theta"] ** steps
        angles = position_ids[:, :, None].float() * inv_freq
        angles = torch.cat((angles, angles), dim = -1)
        return *output, angles.cos().to(x.dtype), angles.sin().to(x.dtype)

    # A hook, as the rotary class itself is generated again by the compiler.
    @functools.wraps(post_init)
    def post_init_with_hook(self, *args, **kwargs):
        output = post_init(self, *args, **kwargs)
        rotary = self._modules.get("rotary_emb")
        if rotary is not None and not getattr(rotary, _PATCH_FLAG, False):
            rotary.register_forward_hook(add_sliding_rope, with_kwargs = True)
            setattr(rotary, _PATCH_FLAG, True)
        return output

    @functools.wraps(layer_forward)
    def forward(self, *args, **kwargs):
        rows = kwargs.get("position_embeddings")
        if rows is not None and len(rows) == 4:
            sliding = self.self_attn.attention_type == "sliding_attention"
            kwargs["position_embeddings"] = rows[2:] if sliding else rows[:2]
        return layer_forward(self, *args, **kwargs)

    base.post_init, layer.forward = post_init_with_hook, forward
    setattr(base, _PATCH_FLAG, True)


def repair_granite4_without_mamba():
    """transformers 5.5, 5.6, 5.13 and 5.14 ask the cache of a Granite 4 without Mamba layers for a Mamba state, which raises."""
    try:
        from transformers.models.granitemoehybrid import modeling_granitemoehybrid as granite
        places = (
            (granite.GraniteMoeHybridModel, "_update_mamba_mask"),
            (granite, "create_recurrent_attention_mask"),
        )
        # Others never ask the cache; neither does a function repaired already.
        asking = [
            (owner, name, getattr(owner, name))
            for owner, name in places
            if hasattr(owner, name)
            and "has_previous_state" in getattr(owner, name).__code__.co_names
        ]
    except Exception as e:
        logger.info(f"Unsloth: Skipping the Granite 4 cache repair ({e})")
        return
    for owner, name, make_mask in asking:
        setattr(owner, name, _only_with_mamba(make_mask))


def _only_with_mamba(make_mask):
    @functools.wraps(make_mask)
    def mask(*args, **kwargs):
        config = kwargs["config"] if "config" in kwargs else getattr(args[0], "config", args[0])
        if not {"mamba", "linear_attention"} & set(config.layer_types):
            return None  # No layer reads it.
        return make_mask(*args, **kwargs)

    return mask


# model_type -> its repair, for a loader that knows only the config.
_REPAIRS = {
    "granitemoehybrid": repair_granite4_without_mamba,
    "olmo3": repair_olmo3_sliding_rope,
}


def repair_model_type(model_type):
    repair = _REPAIRS.get(model_type)
    if repair is not None:
        repair()
