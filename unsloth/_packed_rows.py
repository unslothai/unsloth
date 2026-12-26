# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Which models may train on packed rows. Apart from trainer.py, which the CPU backend never loads: its trainers for
several processes run this check too."""

import logging
import os

from ._packed_rows_measured import ROWS_KEPT_APART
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
    autocast = True,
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
        raise RuntimeError("its weights are offloaded or partitioned")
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
                    **({} if autocast else {"autocast": False}),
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


# Set to 1 to pack a model whose packed-row check cannot run, on your own responsibility.
_PACK_UNCHECKED_ENV = "UNSLOTH_PACK_UNCHECKED_ROWS"


def _measured_to_keep_rows_apart(model):
    """Decided by class and config alone, so every rank answers the same."""
    target = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    module = type(target).__module__
    # Unsloth's compiler puts its copies of transformers' classes in unsloth_compiled_module_*.
    if module.split(".")[0] != "transformers" and not module.startswith("unsloth_compiled_"):
        return False
    config = getattr(target, "config", None)
    model_type = str(getattr(config, "model_type", "") or "").removesuffix("_text")
    if model_type not in _PROCESSOR_TEXT_PACKING_MROPE_MODELS and _uses_multimodal_rope(config):
        return False
    if getattr(model, "_unsloth_varlen_forward_wrapped", False):
        # The wrapper keeps the recurrent state per document; the list measures these classes without it.
        return model_type in _PROCESSOR_TEXT_PACKING_MROPE_MODELS
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    # Measured with these two only: a flash attention that ignores the document borders leaks on every class.
    return type(target).__name__ in ROWS_KEPT_APART and getattr(
        text_config, "_attn_implementation", None
    ) in ("sdpa", "eager")


def _on_any_rank(failed, mixes):
    """Both flags over all ranks: one rank packing while another pads would train on different batches."""
    from .models._jit_checkpoint import _any_rank, _world

    dist = _world()
    if dist is None:
        return failed, mixes
    return _any_rank(dist, failed, None), _any_rank(dist, mixes, None)


def _unchecked_packed_rows(
    model,
    error,
    asked = False,
):
    """The packed-row check could not run (`error`: an exception or a text). None: rows may be packed all the same, the
    warning is printed here. Else why they may not. Same answer on every rank, but the caller has to make sure that
    every rank asks when one of them failed (_on_any_rank)."""
    if isinstance(error, BaseException):
        error = f"{type(error).__name__}: {error}"
    target = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    name = type(target).__name__
    why = f"could not be checked for packed rows ({error})"
    if _measured_to_keep_rows_apart(model):
        logger.warning(
            f"Unsloth: {name} {why}; they stay on, since this class keeps packed documents apart."
        )
        return None
    if asked and os.environ.get(_PACK_UNCHECKED_ENV, "0") == "1":
        logger.warning(f"Unsloth: {name} {why}; packed all the same ({_PACK_UNCHECKED_ENV}=1).")
        return None
    return f"{why}; to pack {name} unchecked, set {_PACK_UNCHECKED_ENV}=1" if asked else why


def _agreed_verdict(
    model,
    model_config,
    packed_lengths = True,
):
    """(verdict, error) of _packed_rows_verdict, the same on every rank, so every rank has to call this. `error` is
    None unless the check stopped with one here or elsewhere, also when it ran once more without autocast."""
    verdict = failure = None
    try:
        verdict = _packed_rows_verdict(model, model_config, packed_lengths = packed_lengths)
    except Exception as error:
        try:
            verdict = _packed_rows_verdict(
                model, model_config, packed_lengths = packed_lengths, autocast = False
            )
        except Exception:
            failure = f"{type(error).__name__}: {error}"
    failed, mixes = _on_any_rank(failure is not None, verdict == "mixes")
    if mixes:
        return "mixes", None
    if failed:
        return None, failure or "the check failed on another rank"
    return verdict, None


def _packed_rows_kept_apart(model, model_config):
    """Whether the check ran and says that packed rows keep documents apart. Every rank has to call this."""
    verdict, failure = _agreed_verdict(model, model_config)
    if failure is not None:
        logger.info(f"Unsloth: packed-row check failed ({failure}).")
    return verdict in ("as_is", "text_prepended")


def _checked_packed_rows(
    model,
    model_config,
    packed_lengths = True,
    asked = False,
):
    """(verdict, reason), the same on every rank; reason is None where rows may be packed. If the check cannot run,
    only classes measured to keep rows apart are packed, or any class when the user asked for packed rows and set
    UNSLOTH_PACK_UNCHECKED_ROWS=1. Every rank has to call this."""
    verdict, failure = _agreed_verdict(model, model_config, packed_lengths)
    if verdict == "mixes":
        return verdict, "mixes tokens across packed documents"
    if failure is None:
        return verdict, None
    reason = _unchecked_packed_rows(model, failure, asked)
    if reason is None:
        return None, None
    if not asked:
        name = type(model.get_base_model() if hasattr(model, "get_base_model") else model).__name__
        reason = f"{reason}; padding_free = True with {_PACK_UNCHECKED_ENV}=1 trains {name} on such rows unchecked"
    return "unchecked", reason


def _dpo_padding_free_allowed(model):
    """TRL's DPO `padding_free = True` flattens a batch into one row and passes position_ids alone."""
    if model is None or isinstance(model, str):
        return True
    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    reason = "mixes tokens across packed documents"
    # Nothing hands packed_seq_lengths to the hybrid shim or expands mRoPE position_ids on this route.
    if not _is_hybrid_linear_attention_model(base):
        verdict, why = _checked_packed_rows(
            model, getattr(base, "config", None), packed_lengths = False, asked = True
        )
        reason = why if verdict != "text_prepended" else reason
    if reason is not None:
        logger.warning(f"Unsloth: padding_free=True ignored ({type(base).__name__} {reason}).")
    return reason is None
