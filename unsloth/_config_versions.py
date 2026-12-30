# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Maps config.json fields that another transformers would silently ignore. No torch: MLX uses it too."""

import functools
import inspect
import logging

__all__ = [
    "fix_transformers_configs_of_other_versions",
]

logger = logging.getLogger(__name__)

_PATCH_FLAG = "_unsloth_reads_other_configs"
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
# transformers 5.16 reads the tie of text_config for these, 5.0 to 5.15 in part or not at all.
_TIED_BY_THE_TEXT_PART = (
    "deepseek_vl",
    "deepseek_vl_hybrid",
    "glm4v",
    "glm4v_moe",
    "glm_ocr",
    "got_ocr2",
    "internvl",
    "janus",
    "llava_next_video",
    "llava_onevision",
    "ovis2",
    "perception_lm",
    "qwen2_5_vl",
    "qwen2_vl",
    "video_llama_3",
)
# Types with a tied lm_head that some transformers 5 misses unless the top of the file names it.
_NAME_THE_TIE = _TIED_BY_THE_TEXT_PART + (
    "aria",
    "cohere2_vision",
    "emu3",
    "florence2",
    "shieldgemma2",
    "video_llava",
    "vipllava",
)


def _is_per_layer(parameters):
    return any(isinstance(value, dict) for value in parameters.values())


def _is_foreign(cls):
    return cls is None or cls.__module__.split(".")[0] != "transformers"


def _reads_rope_parameters(cls):
    try:
        return "rope_parameters" in inspect.signature(cls.__init__).parameters
    except Exception:
        return False


def _config_class(config_dict, parent):
    model_type, field, owner = config_dict.get("model_type"), *parent
    declared = (getattr(owner, "sub_configs", None) or {}).get(field)
    if hasattr(declared, "to_dict"):
        return declared
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    try:
        return CONFIG_MAPPING[model_type]
    except Exception:
        return None


@functools.lru_cache(maxsize = None)
def _defaults(cls):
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
    # As transformers 5 does: rope_parameters goes before the old names unless rope_scaling is set.
    wins = not config.get("rope_scaling") and not keep_new
    for fields, value in (
        (_THETA_FIELDS, main.get("rope_theta")),
        (_LOCAL_THETA_FIELDS, (local or {}).get("rope_theta")),
        (_PARTIAL_FIELDS, main.get("partial_rotary_factor")),
    ):
        for field in fields:
            if value is None or field not in defaults or config.get(field) == value:
                continue
            if wins or config.get(field) is None:
                config[field] = value
                done = True
    if main.get("partial_rotary_factor") is not None and "partial_rotary_factor" not in config:
        # Some classes read it with getattr and never write it.
        config["partial_rotary_factor"] = main["partial_rotary_factor"]
        done = True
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
    elif keep_new:
        scaling["type"] = rope_type
    # Multimodal RoPE has the type "default" and says the rest in mrope_section.
    plain = rope_type == "axial" or (rope_type == "default" and "mrope_section" not in scaling)
    if not plain and not config.get("rope_scaling"):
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
        # Olmo 3 had one RoPE for all layers until transformers split it: the file's becomes full attention.
        if config.get("model_type") != "olmo3" or _is_per_layer(parameters):
            return False
        plain = {"rope_type": "default"}
        if parameters.get("rope_theta") is not None:
            plain["rope_theta"] = parameters["rope_theta"]
        config["rope_parameters"] = {"full_attention": parameters, "sliding_attention": plain}
        return True
    done = False
    if _is_per_layer(parameters):
        # This class has one RoPE for every layer: take the file's full attention one.
        if not isinstance(parameters.get("full_attention"), dict):
            return False
        parameters, done = dict(parameters["full_attention"]), True
    if parameters.get("rope_type") == "axial" and known.get("rope_type", "default") == "default":
        parameters, done = {**parameters, "rope_type": "default"}, True
    if done:
        config["rope_parameters"] = parameters
    return done


def _gemma4_global_layers(config, defaults):
    fields = {
        "num_key_value_heads": "num_global_key_value_heads",
        "head_dim": "global_head_dim",
    }
    layers, types = config.get("per_layer_config"), config.get("layer_types")
    if not isinstance(layers, dict) or not isinstance(types, list):
        return False
    if any(new not in defaults for new in fields.values()):
        return False
    if all(config.get(new) is not None for new in fields.values()):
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
    reader = None,
    foreign = False,
):
    """In place; the names of the (sub) configs that had to change. For a foreign class fields are only added."""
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
    steps, rewrites = [], []
    if needs_rope:
        (steps if transformers_4 else rewrites).append(
            _rope_for_transformers_4 if transformers_4 else _rope_for_transformers_5
        )
    if config.get("per_layer_config") and str(model_type).startswith("gemma4"):
        rewrites.append(_gemma4_global_layers)
    if model_type in _LAYER_TYPE_MODELS:
        rewrites.append(_old_layer_types)
    if "num_local_experts" in config and "num_experts" not in config:
        steps.append(_expert_count)
    if model_type == "csm" and config.get("tie_word_embeddings"):
        rewrites.append(_csm_tie)
    children = [
        (field, value)
        for field, value in config.items()
        if isinstance(value, dict) and "model_type" in value
    ]
    if not steps and not rewrites and not children:
        return []
    cls = _config_class(config, parent)
    foreign = foreign or _is_foreign(cls) or (reader is not None and _is_foreign(reader))
    if foreign:
        rewrites = []
        if _reads_rope_parameters(reader or cls):
            steps = [step for step in steps if step is not _rope_for_transformers_4]
        steps = [
            functools.partial(step, keep_new = True) if step is _rope_for_transformers_4 else step
            for step in steps
        ]
    steps += rewrites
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
        changed.extend(
            _translate(value, transformers_4, (field, cls), defaults.get(field), foreign = foreign)
        )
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


def _tie_of_the_text_part(config, cls):
    """Transformers 4 writes the tie only in text_config; without it a file that has no lm_head gets a random one."""
    text, name = config.get("text_config"), "tie_word_embeddings"
    if config.get("model_type") not in _TIED_BY_THE_TEXT_PART or name in config:
        return False
    if not isinstance(text, dict) or text.get(name) is not True:
        return False
    if _is_foreign(cls or _config_class(config, (None, None))):
        return False
    config[name] = True
    return True


def _name_the_tie_in_saved_configs(base):
    """transformers 4 leaves a tie at the top out of config.json, and versions of 5 then read the model as not tied."""
    to_diff_dict, name = base.to_diff_dict, "tie_word_embeddings"

    @functools.wraps(to_diff_dict)
    def saved(self):
        output = to_diff_dict(self)
        if name not in output and self.model_type in _NAME_THE_TIE:
            # The text part decides in transformers 4.
            parts = (self, getattr(self, "text_config", None))
            if all(getattr(part, name, None) is True for part in parts):
                output[name] = True
        return output

    base.to_diff_dict = saved


def fix_transformers_configs_of_other_versions():
    try:
        import transformers
        from transformers import configuration_utils as cu

        base = getattr(cu, "PreTrainedConfig", None) or cu.PretrainedConfig
        version = tuple(int(part) for part in transformers.__version__.split(".")[:2])
        transformers_4 = version < (5,)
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
                reader = None if cls is base else cls
                changed = _translate(config, transformers_4, reader = reader)
                if (5,) <= version < (5, 16) and _tie_of_the_text_part(config, reader):
                    changed.append(str(config.get("model_type")))
                own = reader is None or not _is_foreign(reader)
                if (
                    transformers_4
                    and own
                    and kwargs.get("rope_scaling")
                    and config.get("rope_theta")
                ):
                    # The caller's scaling replaces the file's; a later save must not write both.
                    config.pop("rope_parameters", None)
                if changed:
                    logger.info(
                        f"Unsloth: Read the {', '.join(changed)} config of another transformers version."
                    )
        except Exception as e:
            logger.info(f"Unsloth: Left a config as it is ({e})")
        return output

    base.get_config_dict = classmethod(read)
    if transformers_4:
        _name_the_tie_in_saved_configs(base)
    setattr(base, _PATCH_FLAG, True)
