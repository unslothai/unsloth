# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import dataclasses
import sys
from functools import wraps

# Keyword only: the positional arguments of a user's own config subclass stay where they were.
_KW_ONLY = {"kw_only": True} if sys.version_info >= (3, 10) else {}
_LR_FIELDS = ("loraplus_lr_ratio", "embedding_learning_rate")


def _check_loraplus_ratio(ratio):
    if ratio is not None and not ratio > 0:
        raise ValueError(f"Unsloth: loraplus_lr_ratio must be a positive number, got {ratio!r}.")


def _patch_parser_script_lr_fields():
    """A script dataclass with its own loraplus_lr_ratio or embedding_learning_rate still parses beside a TRL config."""
    try:
        from transformers import HfArgumentParser, TrainingArguments
    except ImportError:
        return
    original = getattr(HfArgumentParser, "_add_dataclass_arguments", None)
    if original is None or getattr(original, "_unsloth_script_lr_fields", False):
        return

    @wraps(original)
    def _add_dataclass_arguments(self, dtype, *args, **kwargs):
        types = getattr(self, "dataclass_types", [])
        if isinstance(dtype, type) and issubclass(dtype, TrainingArguments):
            taken = {
                f.name
                for t in types
                if not (isinstance(t, type) and issubclass(t, TrainingArguments))
                for f in dataclasses.fields(t)
            }.intersection(_LR_FIELDS)
            if taken:
                config = dtype
                fields = config.__dataclass_fields__
                # Builds the real config, but does not offer the script's fields to the parser.
                dtype = type(
                    config.__name__,
                    (config,),
                    {
                        "__new__": lambda cls, **values: config(**values),
                        "__dataclass_fields__": {k: v for k, v in fields.items() if k not in taken},
                        "__doc__": config.__doc__,
                        "__module__": config.__module__,
                    },
                )
                types[:] = [dtype if t is config else t for t in types]
        return original(self, dtype, *args, **kwargs)

    _add_dataclass_arguments._unsloth_script_lr_fields = True
    HfArgumentParser._add_dataclass_arguments = _add_dataclass_arguments


_patch_parser_script_lr_fields()


def _embedding_module_weight_ids(model):
    # Only a modules_to_save copy of an Embedding counts; position/vision embeddings keep base lr.
    from torch.nn import Embedding
    return {
        id(module.weight)
        for name, module in model.named_modules()
        if isinstance(module, Embedding)
        and module.weight is not None
        and name.rsplit(".", 2)[-2:-1] == ["modules_to_save"]
    }


def _input_embedding_lora_ids(model):
    # PEFT's Embedding.weight is frozen; the lookup trains via its LoRA factors and DoRA magnitude, which scales it.
    from torch.nn import ModuleDict, ParameterDict

    ids = set()
    for owner in (model, getattr(model, "module", None)):
        try:
            module = owner.get_input_embeddings()
        except Exception:
            continue
        for name in ("lora_embedding_A", "lora_embedding_B"):
            factors = getattr(module, name, None)
            if isinstance(factors, ParameterDict):
                ids.update(id(p) for p in factors.values() if p.requires_grad)
        magnitude = getattr(module, "lora_magnitude_vector", None)
        if isinstance(magnitude, ModuleDict) and isinstance(factors, ParameterDict):
            ids.update(id(p) for p in magnitude.parameters() if p.requires_grad)
    return ids


def _token_rows(module):
    """PEFT trainable_token_indices: the wrapper's row parameters (token_adapter.trainable_tokens_delta), else None."""
    rows = getattr(getattr(module, "token_adapter", None), "trainable_tokens_delta", None)
    return rows if hasattr(rows, "values") and hasattr(rows, "parameters") else None


def _trainable_token_row_ids(model):
    # The wrapper's .weight is rebuilt on each read, so its identity never matches the rows the optimizer steps.
    ids = set()
    owners = (
        model,
        getattr(model, "module", None),
        getattr(getattr(model, "base_model", None), "model", None),
    )
    for owner in owners:
        if owner is None:
            continue
        modules = [getattr(owner, "lm_head", None)]
        for getter in ("get_input_embeddings", "get_output_embeddings"):
            try:
                modules.append(getattr(owner, getter)())
            except Exception:
                continue
        for module in modules:
            rows = _token_rows(module)
            if rows is not None:
                ids.update(id(p) for p in rows.values() if p.requires_grad)
    return ids


def _lr_group_presence(model):
    """Pipeline parallel calls this before the split, on every rank alike."""
    getter_ids = set()
    owners = (
        model,
        getattr(model, "module", None),
        getattr(getattr(model, "base_model", None), "model", None),
    )
    for owner in owners:
        if owner is None:
            continue
        modules = [getattr(owner, "lm_head", None)]
        for getter in ("get_input_embeddings", "get_output_embeddings"):
            try:
                modules.append(getattr(owner, getter)())
            except Exception:
                continue
        for module in modules:
            weight = getattr(module, "weight", None) if _token_rows(module) is None else None
            if weight is not None:
                getter_ids.add(id(weight))
    embedding_ids = (
        getter_ids
        | _embedding_module_weight_ids(model)
        | _trainable_token_row_ids(model)
        | _input_embedding_lora_ids(model)
    )
    has_lora_b = has_embedding = False
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in embedding_ids or name.endswith("modules_to_save.default.weight"):
            has_embedding = True
        elif ".lora_B." in name:
            has_lora_b = True
    return has_lora_b, has_embedding


def _group_layout(groups):
    return (
        [param for group in groups for param in group["params"]],
        [len(group["params"]) for group in groups],
        [group["lr"] for group in groups],
    )


_LEGACY_ROLE_ORDER = ("non_embeddings", "embeddings")


def _migrate_legacy_optimizer_state(
    state_dict, optimizer, legacy_params, legacy_sizes, group_roles
):
    saved_groups = state_dict.get("param_groups") or []
    if len(saved_groups) != len(_LEGACY_ROLE_ORDER):
        return None
    if any(role not in _LEGACY_ROLE_ORDER for role in group_roles):
        return None
    if tuple(len(g["params"]) for g in saved_groups) != tuple(legacy_sizes):
        return None
    saved_ids = [i for g in saved_groups for i in g["params"]]
    if len(saved_ids) != len(legacy_params) or len(set(saved_ids)) != len(saved_ids):
        return None

    param_of_saved_id = dict(zip(saved_ids, legacy_params))
    new_index_of_param = {
        id(param): index
        for index, param in enumerate(p for g in optimizer.param_groups for p in g["params"])
    }
    if len(new_index_of_param) != len(legacy_params):
        return None
    try:
        remapped_state = {
            new_index_of_param[id(param_of_saved_id[saved_id])]: value
            for saved_id, value in state_dict["state"].items()
        }
    except KeyError:
        return None

    saved_of_role = dict(zip(_LEGACY_ROLE_ORDER, saved_groups))
    cursor, migrated_groups = 0, []
    for group, role in zip(optimizer.param_groups, group_roles):
        size = len(group["params"])
        migrated = {key: value for key, value in group.items() if key != "params"}
        migrated.update(
            {key: value for key, value in saved_of_role[role].items() if key != "params"}
        )
        migrated["weight_decay"] = group["weight_decay"]
        migrated["params"] = list(range(cursor, cursor + size))
        migrated_groups.append(migrated)
        cursor += size
    return {"state": remapped_state, "param_groups": migrated_groups}


_EMBEDDING_SPLIT_MARKER = "unsloth_embedding_split"
_MODULE_IDENTITY_SPLIT = "module_identity"
# Also gives trainable_token_indices rows embedding_learning_rate; older checkpoints are module_identity / None / True.
_TOKEN_ROWS_SPLIT = "token_rows"
_EMBEDDING_LORA_SPLIT = "embedding_lora"


def _split_layout(params, sizes, lrs):
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return None
    out_params, out_sizes, out_lrs, cursor, mixed = [], [], [], 0, False
    for size, lr in zip(sizes, lrs):
        group = params[cursor : cursor + size]
        cursor += size
        sharded = [p for p in group if isinstance(p, DTensor)]
        plain = [p for p in group if not isinstance(p, DTensor)]
        kinds = [kind for kind in (sharded, plain) if kind] or [[]]
        mixed |= len(kinds) > 1
        for kind in kinds:
            out_params.extend(kind)
            out_sizes.append(len(kind))
            out_lrs.append(lr)
    return (out_params, out_sizes, out_lrs) if mixed else None


def _migrate_previous_layout_state(
    state_dict, optimizer, previous_params, previous_sizes, previous_lrs
):
    saved_groups = state_dict.get("param_groups") or []
    saved_sizes = [len(g["params"]) for g in saved_groups]
    if saved_sizes != list(previous_sizes):
        split = _split_layout(previous_params, previous_sizes, previous_lrs)
        if split is None or saved_sizes != split[1]:
            return None
        previous_params, previous_sizes, previous_lrs = split
    saved_ids = [i for g in saved_groups for i in g["params"]]
    new_index_of_param = {
        id(param): index
        for index, param in enumerate(p for g in optimizer.param_groups for p in g["params"])
    }
    if not (len(set(saved_ids)) == len(new_index_of_param) == len(previous_params)):
        return None
    param_of_saved_id = dict(zip(saved_ids, previous_params))
    saved_index_of_param = {
        id(param_of_saved_id[i]): index
        for index, group in enumerate(saved_groups)
        for i in group["params"]
    }
    try:
        remapped_state = {
            new_index_of_param[id(param_of_saved_id[saved_id])]: value
            for saved_id, value in state_dict["state"].items()
        }
    except KeyError:
        return None

    cursor, migrated_groups, scheduler_indices = 0, [], []
    for group in optimizer.param_groups:
        base_lr = group.get("initial_lr", group["lr"])
        indices = [saved_index_of_param[id(param)] for param in group["params"]]
        index = next((i for i in indices if previous_lrs[i] == base_lr), indices[0])
        saved = saved_groups[index]
        progress = saved["lr"] / previous_lrs[index] if previous_lrs[index] else 1.0
        migrated = {key: value for key, value in saved.items() if key != "params"}
        migrated.update(lr = base_lr * progress, weight_decay = group["weight_decay"])
        if "initial_lr" in migrated:
            migrated["initial_lr"] = base_lr
        migrated[_EMBEDDING_SPLIT_MARKER] = group[_EMBEDDING_SPLIT_MARKER]
        migrated["params"] = list(range(cursor, cursor + len(group["params"])))
        migrated_groups.append(migrated)
        scheduler_indices.append(index)
        cursor += len(group["params"])
    return {"state": remapped_state, "param_groups": migrated_groups}, scheduler_indices


def _unsloth_base_optimizer(optimizer):
    seen = 0
    while optimizer is not None and seen < 8:
        if "_unsloth_group_roles" in optimizer.__dict__:
            return optimizer
        optimizer = getattr(optimizer, "optimizer", None)
        seen += 1
    return None


def _install_legacy_scheduler_resume(scheduler, optimizer):
    built = _unsloth_base_optimizer(optimizer)
    if built is None:
        return scheduler
    roles = built._unsloth_group_roles
    base = type(scheduler)
    if getattr(base, "_unsloth_legacy_resume", False):
        return scheduler

    # On the subclass, not the instance: attrs enter state_dict, which torch.save can't pickle.
    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        indices = getattr(built, "_unsloth_previous_group_indices", None)
        if indices is not None:
            for key in ("base_lrs", "_last_lr", "min_lrs", "max_lrs", "_init_lrs"):
                state_dict.pop(key, None)
            if "lr_lambdas" in state_dict:
                saved = state_dict["lr_lambdas"]
                state_dict["lr_lambdas"] = [saved[i] for i in indices]
            base.load_state_dict(self, state_dict)
            self._last_lr = [group["lr"] for group in self.optimizer.param_groups]
            return
        if not getattr(built, "_unsloth_loaded_legacy", False):
            return base.load_state_dict(self, state_dict)
        for key in ("base_lrs", "_last_lr", "min_lrs"):
            saved = state_dict.get(key)
            if isinstance(saved, list) and len(saved) == len(_LEGACY_ROLE_ORDER):
                by_role = dict(zip(_LEGACY_ROLE_ORDER, saved))
                state_dict[key] = [by_role[role] for role in roles]
        return base.load_state_dict(self, state_dict)

    scheduler.__class__ = type(
        base.__name__,
        (base,),
        {"load_state_dict": load_state_dict, "_unsloth_legacy_resume": True},
    )
    return scheduler


def _install_legacy_resume(
    optimizer,
    group_roles = (),
    legacy_params = None,
    legacy_sizes = None,
    previous_layouts = None,
):
    optimizer._unsloth_group_roles = list(group_roles)
    original = optimizer.load_state_dict

    def migrate(state_dict):
        saved = state_dict.get("param_groups") or []
        marker = saved[0].get(_EMBEDDING_SPLIT_MARKER) if saved else None
        previous = None
        if previous_layouts and marker in previous_layouts:
            previous = _migrate_previous_layout_state(
                state_dict, optimizer, *previous_layouts[marker]
            )
        optimizer._unsloth_previous_group_indices = None
        if previous is not None:
            state_dict, optimizer._unsloth_previous_group_indices = previous
            print("Unsloth: remapping checkpoint optimizer groups for embedding_learning_rate.")
            optimizer._unsloth_loaded_legacy = False
            return state_dict
        migrated = None
        if legacy_params is not None and marker is None:
            migrated = _migrate_legacy_optimizer_state(
                state_dict, optimizer, legacy_params, legacy_sizes, group_roles
            )
        # transformers loads the optimizer first, so this is what the scheduler hook reads.
        optimizer._unsloth_loaded_legacy = migrated is not None
        if migrated is not None:
            if [len(group["params"]) for group in saved] != [
                len(group["params"]) for group in optimizer.param_groups
            ]:
                print(
                    f"Unsloth: remapping {len(saved)} optimizer parameter group(s) from a "
                    f"checkpoint saved before weight decay was split out onto "
                    f"{len(optimizer.param_groups)}."
                )
            state_dict = migrated
        return state_dict

    # @wraps keeps the signature _takes_move_to_device checks for move_to_device.
    @wraps(original)
    def load_state_dict(state_dict, *args, **kwargs):
        return original(migrate(state_dict), *args, **kwargs)

    # portable_resume converts a backend switch itself and needs the remap without the native load.
    optimizer._unsloth_migrate_legacy_state = migrate
    optimizer.load_state_dict = load_state_dict
