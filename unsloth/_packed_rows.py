# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which models may train on packed rows. Apart from trainer.py, which the CPU backend never loads: its trainers for
several processes run this check too."""

import logging
import os
import sys

from .utils.packing import _stateful_mixer_kind, splits_rows_per_document

logger = logging.getLogger("unsloth.trainer")

# mRoPE families whose text model expands 2D position_ids into the text row (transformers 5.2+),
# so packed text rows get the per-document mask, exactly as with processing_class=processor.tokenizer.
# qwen4_exp / qwen4_moe: their QSA indexer reads that mask, so block selection stays per document.
_PROCESSOR_TEXT_PACKING_MROPE_MODELS = frozenset(
    {"qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe"}
)

_HYBRID_CONFIG_MARKERS = (
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "full_attention_interval",
)

_KNOWN_MODEL_PACKAGES = ("transformers", "unsloth", "unsloth_zoo", "peft")


def _uses_multimodal_rope(model_config) -> bool:
    """mRoPE models build a packed mask only from 4-row position_ids; 2D ids leak across docs."""
    if model_config is None:
        return True  # unknown: assume the worst
    try:
        stack = [model_config.to_dict()]
    except Exception:
        return True
    seen = 0
    while stack:
        node = stack.pop()
        seen += 1
        if seen > 10_000:
            return True
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("mrope_section", "mrope_interleaved"):
                    return True
                if key in ("rope_type", "type") and value == "mrope":
                    return True
                if isinstance(value, (dict, list, tuple)):
                    stack.append(value)
        elif isinstance(node, (list, tuple)):
            stack.extend(x for x in node if isinstance(x, (dict, list, tuple)))
    return False


def _config_has_stateful_mixer(config, trust_remote_code = False) -> bool:
    # A string model= only has its config here: build it on the meta device and classify its modules.
    if config is None or not hasattr(config, "model_type"):
        return False
    try:
        import torch
        from transformers import AutoModel, AutoModelForCausalLM
        with torch.device("meta"):
            try:
                model = AutoModelForCausalLM.from_config(
                    config, trust_remote_code = trust_remote_code
                )
            except Exception:
                model = AutoModel.from_config(config, trust_remote_code = trust_remote_code)
    except Exception:
        # Unclassifiable remote code may hide a recurrent mixer: fail closed.
        return bool(trust_remote_code and getattr(config, "auto_map", None))
    return any(_stateful_mixer_kind(module) is not None for module in model.modules())


def _is_hybrid_linear_attention_model(model) -> bool:
    """Hybrid linear-attention/state-space models with causal conv1d leak state across packed
    sequences, so they must not be packed; detected by structural evidence, not model name."""
    if model is None:
        return False

    # Config-level: explicit hybrid layer schedule or linear-attn markers.
    for config in (
        getattr(model, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
    ):
        if config is None:
            continue
        layer_types = getattr(config, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and any(
            isinstance(t, str) and "linear_attention" in t for t in layer_types
        ):
            return True
        if any(hasattr(config, marker) for marker in _HYBRID_CONFIG_MARKERS):
            return True

    # Module-level: any recurrent / causal-conv mixer, whether or not the varlen shim can serve it.
    modules = getattr(model, "modules", None)
    if modules is None:
        return _config_has_stateful_mixer(
            getattr(model, "config", None),
            trust_remote_code = bool(getattr(model, "trust_remote_code", False)),
        )
    return any(_stateful_mixer_kind(module) is not None for module in modules())


def _packed_rows_verdict(
    model,
    model_config,
    packed_lengths = True,
):
    """Whether packed rows keep documents apart: None (cannot be checked), "as_is", "text_prepended" or "mixes"."""
    import torch

    if model is None or isinstance(model, str) or not isinstance(model, torch.nn.Module):
        return None
    target = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    mrope = _uses_multimodal_rope(model_config)
    known = type(target).__module__.split(".")[0] in _KNOWN_MODEL_PACKAGES
    # The hybrid varlen shim wraps the outermost forward, so only a call through it is a packed training forward.
    hybrid = getattr(model, "_unsloth_varlen_forward_wrapped", False)
    if known and not hybrid and _is_hybrid_linear_attention_model(target):
        return None
    if splits_rows_per_document(target):
        return None
    config = getattr(target, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    vocab = getattr(text_config, "vocab_size", None)
    if next(target.parameters(), None) is None or not isinstance(vocab, int) or vocab < 20:
        return None
    if known and any(p.is_meta or hasattr(p, "ds_id") for p in target.parameters()):
        # Offloaded or ZeRO-3 weights: a forward outside the trainer's own wrappers cannot run.
        model_type = str(getattr(model_config, "model_type", "") or "").removesuffix("_text")
        if mrope and model_type not in _PROCESSOR_TEXT_PACKING_MROPE_MODELS:
            raise RuntimeError("the weights of this mRoPE model are offloaded or partitioned")
        return None
    cache = getattr(target, "_unsloth_packed_rows_verdicts", None)
    key = (getattr(text_config, "_attn_implementation", None), bool(hybrid), packed_lengths)
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    from .models.rl import _packing_honored, _text_prepended_position_ids
    from .utils.packing import _install_packed_mask_position_ids

    # What packing itself installs for OPT-like models, whose mask builder never sees position_ids.
    _install_packed_mask_position_ids(target)

    # Known classes probe the backbone (its head cannot mix rows); others run whole (their head may drop position_ids).
    probes = [model if hybrid else target]
    if known and not hybrid:
        backbone = getattr(target, "model", None)
        if not isinstance(backbone, torch.nn.Module):
            backbone = getattr(target, "base_model", target)
        if backbone is not target:
            probes.insert(0, backbone)

    def honored(position_transform):
        for index, probe in enumerate(probes):
            try:
                return _packing_honored(
                    probe,
                    position_transform,
                    packed_lengths = packed_lengths,
                    compiled_blocks = not known,
                )
            except Exception:
                if index == len(probes) - 1:
                    raise

    verdict = "mixes"
    if honored(None):
        verdict = "as_is"
    elif mrope and honored(_text_prepended_position_ids):
        verdict = "text_prepended"
    try:
        target._unsloth_packed_rows_verdicts = {**(cache or {}), key: verdict}
        target._unsloth_packed_rows_verdict = verdict
    except Exception:
        pass
    return verdict


def _split_before_check(model, arguments):
    """The check runs the model, which a load for tensor / expert parallel refuses until it is split. `arguments`: the
    trainer's, by name, with its keyword arguments under "kwargs"."""
    if all(
        os.environ.get(x, "1").strip() in ("", "1") for x in ("UNSLOTH_TP_SIZE", "UNSLOTH_EP_SIZE")
    ):
        return
    from .models.tp_env import split_before_forward

    split_before_forward(model, {**arguments, **(arguments.get("kwargs") or {})})


def _check_failed(error):
    """An error of the check says nothing about the model: rows stay padded, and the message gives this reason."""
    text = " ".join(str(error).split())
    return f"the check for mixed rows could not run: {type(error).__name__}: {text[:300]}"


def _dpo_copies_model(arguments):
    """Older TRL makes a missing ref_model with deepcopy(model), which fails once the model is split."""
    return (
        hasattr(sys.modules.get("trl.trainer.dpo_trainer"), "create_reference_model")
        and arguments.get("ref_model") is None
        and not getattr(arguments.get("args"), "precompute_ref_log_probs", False)
    )


def _dpo_padding_free_allowed(model, arguments = None):
    """TRL's DPO `padding_free = True` flattens a batch into one row and passes position_ids alone."""
    if model is None or isinstance(model, str):
        return True
    if arguments is not None and not _dpo_copies_model(arguments):
        _split_before_check(model, arguments)
    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    try:
        # Nothing hands packed_seq_lengths to the hybrid shim or expands mRoPE position_ids on this route.
        mixes = _is_hybrid_linear_attention_model(base) or _packed_rows_verdict(
            model, getattr(base, "config", None), packed_lengths = False
        ) in ("mixes", "text_prepended")
        reason = f"{type(base).__name__} mixes tokens across packed documents" if mixes else None
    except Exception as error:
        reason = _check_failed(error)
    if reason is not None:
        logger.warning(f"Unsloth: padding_free=True ignored ({reason}).")
    return reason is None
