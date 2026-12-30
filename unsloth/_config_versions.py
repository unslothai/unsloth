# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""config.json files saved by one transformers and read by another.

An older transformers keeps the field names it does not know as unused attributes while the real field takes its
default, so a model can load with the wrong RoPE and no message. No torch here: the MLX route uses this too."""

import functools
import logging

__all__ = [
    "fix_transformers_configs_of_other_versions",
]

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_unsloth_reads_other_configs"
# Older spellings of the RoPE base and of the rotated share of a head, in transformers 4.
_THETA_FIELDS = ("rope_theta", "global_rope_theta", "rotary_emb_base")
_LOCAL_THETA_FIELDS = ("rope_local_base_freq", "local_rope_theta")
_PARTIAL_FIELDS = ("partial_rotary_factor", "rotary_pct")
# These validate rope_scaling as a dict of exactly these keys.
_EXACT_ROPE_SCALING = {
    "phi3": ("type", "short_factor", "long_factor"),
    "phi4_multimodal": ("type", "short_factor", "long_factor"),
    "phimoe": (
        "type",
        "short_factor",
        "long_factor",
        "short_mscale",
        "long_mscale",
        "original_max_position_embeddings",
    ),
}
_OLD_LAYER_TYPES = {"linear_attention": "mamba", "full_attention": "attention"}
_LAYER_TYPE_FIELDS = ("layer_types", "layers_block_type", "mtp_layers_block_type")
_LAYER_TYPE_MODELS = ("granitemoehybrid", "nemotron_h")


def _is_per_layer(parameters):
    return any(isinstance(value, dict) for value in parameters.values())


def _config_class(config_dict, parent):
    """The installed class of this (sub) config; None when this transformers has none."""
    model_type, field, owner = config_dict.get("model_type"), *parent
    declared = (getattr(owner, "sub_configs", None) or {}).get(field)
    if hasattr(declared, "to_dict"):  # Not AutoConfig.
        return declared
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    try:
        return CONFIG_MAPPING[model_type]
    except Exception:
        return None


@functools.lru_cache(maxsize = None)
def _defaults(cls):
    """What the installed class writes for itself: the field names and shapes that it reads."""
    return cls().to_dict()


def _rope_for_transformers_4(
    config,
    defaults,
    keep_new = False,
):
    parameters = config["rope_parameters"]
    main, local = parameters, None
    if _is_per_layer(parameters):
        main, local = parameters.get("full_attention"), parameters.get("sliding_attention")
        if not isinstance(main, dict):
            return False
    done = False
    for fields, value in (
        (_THETA_FIELDS, main.get("rope_theta")),
        (_LOCAL_THETA_FIELDS, (local or {}).get("rope_theta")),
        (_PARTIAL_FIELDS, main.get("partial_rotary_factor")),
    ):
        for field in fields:
            if value is not None and field in defaults and config.get(field) is None:
                config[field] = value
                done = True
    if main.get("partial_rotary_factor") is not None and "partial_rotary_factor" not in config:
        # Some classes read it with getattr and never write it.
        config["partial_rotary_factor"] = main["partial_rotary_factor"]
    if (
        main.get("original_max_position_embeddings")
        and "original_max_position_embeddings" in defaults
    ):
        config.setdefault(
            "original_max_position_embeddings", main["original_max_position_embeddings"]
        )
    rope_type = main.get("rope_type") or main.get("type") or "default"
    scaling = {
        key: value
        for key, value in main.items()
        if key not in ("rope_theta", "partial_rotary_factor", "type")
    }
    scaling["rope_type"] = rope_type
    exact = _EXACT_ROPE_SCALING.get(config.get("model_type"))
    if exact is not None:
        scaling["type"] = scaling.pop("rope_type")
        scaling = {key: scaling[key] for key in exact if key in scaling}
    # Multimodal RoPE has the type "default" and says the rest in mrope_section.
    plain = rope_type == "axial" or (rope_type == "default" and "mrope_section" not in scaling)
    if not plain and config.get("rope_scaling") is None:
        config["rope_scaling"] = scaling
        done = True
    if done and keep_new is False:
        # A later save must not write the file's RoPE beside a changed rope_scaling.
        del config["rope_parameters"]
    return done


def _rope_for_transformers_5(config, defaults):
    parameters, known = config["rope_parameters"], defaults.get("rope_parameters")
    if not isinstance(known, dict):
        return False
    if _is_per_layer(known):
        # Olmo 3 had one RoPE for every layer until transformers split it; the new class overwrites the old form.
        if config.get("model_type") != "olmo3" or _is_per_layer(parameters):
            return False
        plain = {"rope_type": "default"}
        if parameters.get("rope_theta") is not None:
            plain["rope_theta"] = parameters["rope_theta"]
        config["rope_parameters"] = {"full_attention": parameters, "sliding_attention": plain}
        return True
    done = False
    if _is_per_layer(parameters):
        # One RoPE for every layer here: the scaling of the released file, which is the full attention one.
        if not isinstance(parameters.get("full_attention"), dict):
            return False
        parameters, done = dict(parameters["full_attention"]), True
    if parameters.get("rope_type") == "axial" and known.get("rope_type", "default") == "default":
        parameters, done = {**parameters, "rope_type": "default"}, True
    if done:
        config["rope_parameters"] = parameters
    return done


def _gemma4_global_layers(config, defaults):
    """`per_layer_config` back into the two fields for the full attention layers."""
    fields = {
        "num_key_value_heads": "num_global_key_value_heads",
        "head_dim": "global_head_dim",
    }
    layers, types = config.get("per_layer_config"), config.get("layer_types")
    if not isinstance(layers, dict) or not isinstance(types, list):
        return False
    if any(new not in defaults for new in fields.values()):
        return False
    layers = {int(index): value for index, value in layers.items()}
    full = [index for index, kind in enumerate(types) if kind == "full_attention"]
    if not full or set(layers) - set(full) or any(set(v) - set(fields) for v in layers.values()):
        return False
    for field, name in fields.items():
        base = config.get(field, defaults.get(field))
        values = {layers.get(index, {}).get(field, base) for index in full}
        if len(values) != 1:
            return False
        value = values.pop()
        fields[field] = (name, value)
        if name == "num_global_key_value_heads" and value == base:
            fields[field] = (name, None)
    for name, value in fields.values():
        if config.get(name) is None:
            config[name] = value
    del config["per_layer_config"]
    return True


def _old_layer_types(config, defaults):
    types = [defaults.get(field) for field in _LAYER_TYPE_FIELDS if defaults.get(field)]
    if types and not any("mamba" in kinds for kinds in types):
        return False  # This transformers writes the new names itself.
    done = False
    for field in _LAYER_TYPE_FIELDS:
        types = config.get(field)
        if isinstance(types, list) and any(kind in _OLD_LAYER_TYPES for kind in types):
            config[field] = [_OLD_LAYER_TYPES.get(kind, kind) for kind in types]
            done = True
    return done


def _translate(
    config,
    transformers_4,
    parent = (None, None),
    known = None,
    remote = False,
):
    """In place; the names of the (sub) configs that had to change."""
    # Remote code may read the new names itself.
    remote = remote or "auto_map" in config
    model_type = config.get("model_type")
    rope = isinstance(config.get("rope_parameters"), dict)
    if transformers_4:
        needs_rope = rope
    else:
        needs_rope = rope and (
            model_type == "olmo3"
            or _is_per_layer(config["rope_parameters"])
            or config["rope_parameters"].get("rope_type") == "axial"
        )
    steps = []
    if needs_rope:
        steps.append(
            functools.partial(_rope_for_transformers_4, keep_new = remote)
            if transformers_4
            else _rope_for_transformers_5
        )
    if config.get("per_layer_config") and str(model_type).startswith("gemma4"):
        steps.append(_gemma4_global_layers)
    if model_type in _LAYER_TYPE_MODELS:
        steps.append(_old_layer_types)
    if "num_local_experts" in config and "num_experts" not in config:
        steps.append(_expert_count)
    if model_type == "csm" and config.get("tie_word_embeddings"):
        steps.append(_csm_tie)
    children = [
        (field, value)
        for field, value in config.items()
        if isinstance(value, dict) and "model_type" in value
    ]
    if not steps and not children:
        return []
    cls = _config_class(config, parent)
    changed = []
    defaults = known or {}
    try:
        defaults = _defaults(cls) if cls is not None else defaults
    except Exception:
        pass
    if steps and defaults:
        if any([step(config, defaults) for step in steps]):
            changed.append(str(model_type))
    for field, value in children:
        changed.extend(_translate(value, transformers_4, (field, cls), defaults.get(field), remote))
    return changed


def _expert_count(config, defaults):
    if "num_experts" not in defaults or "num_local_experts" in defaults:
        return False
    config["num_experts"] = config["num_local_experts"]
    return True


def _csm_tie(config, defaults):
    """The new file says it for the codebooks; older classes refuse it and read tie_codebooks_embeddings."""
    if defaults.get("tie_word_embeddings") or "tie_codebooks_embeddings" not in config:
        return False
    config["tie_word_embeddings"] = False
    return True


def fix_transformers_configs_of_other_versions():
    try:
        import transformers
        from transformers import configuration_utils as cu

        base = getattr(cu, "PreTrainedConfig", None) or cu.PretrainedConfig
        transformers_4 = int(transformers.__version__.split(".")[0]) < 5
    except Exception as e:
        logger.info(f"Unsloth: Skipping the config version fix ({e})")
        return
    get_config_dict = getattr(base.__dict__.get("get_config_dict"), "__func__", None)
    if get_config_dict is None or getattr(base, _PATCH_FLAG, False):
        return

    @functools.wraps(get_config_dict)
    def read(cls, *args, **kwargs):
        output = get_config_dict(cls, *args, **kwargs)
        config = output[0] if isinstance(output, tuple) else output
        try:
            if isinstance(config, dict):
                changed = _translate(config, transformers_4)
                if changed:
                    logger.info(
                        f"Unsloth: Read the {', '.join(changed)} config of another transformers version."
                    )
        except Exception as e:
            logger.info(f"Unsloth: Left a config as it is ({e})")
        return output

    base.get_config_dict = classmethod(read)
    setattr(base, _PATCH_FLAG, True)
