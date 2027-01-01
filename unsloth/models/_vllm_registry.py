# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Asks the installed vLLM which architectures it has, before a fast_inference load downloads or converts weights."""


def _vllm_architectures(plugins = False):
    """None when vLLM cannot be asked."""
    try:
        # First, as in every vLLM load: it sets what flashinfer and vLLM read at import.
        import unsloth_zoo.vllm_utils  # noqa: F401
        from vllm.model_executor.models.registry import ModelRegistry

        if plugins:  # They can register models; the engine loads them too late for us.
            from vllm.plugins import load_general_plugins
            load_general_plugins()
        return set(ModelRegistry.get_supported_archs())
    except Exception:
        return None


def raise_if_vllm_lacks(architectures, name = None):
    if not architectures:
        return
    for plugins in (False, True):
        known = _vllm_architectures(plugins)
        if not known or known.intersection(architectures):
            return
    from importlib.metadata import version

    raise NotImplementedError(
        f"Unsloth: the installed vLLM ({version('vllm')}) has no {name or architectures[0]}; "
        "set fast_inference = False."
    )


def raise_if_vllm_cannot_load(config):
    """Only for classes Transformers does not have either: vLLM can run the others through its Transformers backend."""
    architectures = list(getattr(config, "architectures", None) or [])
    if not architectures or getattr(config, "auto_map", None):
        return
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

    if getattr(config, "model_type", None) in MODEL_MAPPING_NAMES:
        return
    if any(hasattr(transformers, architecture) for architecture in architectures):
        return
    raise_if_vllm_lacks(architectures)
