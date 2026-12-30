# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# PEFT's ParamWrapper (target_parameters, fused MoE experts) raises for any lora_dropout != 0.

__all__ = ["lora_config_dropout", "drop_blocked_expert_targets", "expert_targets_not_excluded"]


def lora_config_dropout(
    lora_dropout,
    target_parameters,
    notice = True,
):
    if not target_parameters or not lora_dropout:
        return lora_dropout
    if notice:
        print(
            f"Unsloth: lora_dropout = {lora_dropout} is not supported with MoE expert LoRA "
            "(target_parameters); training with lora_dropout = 0."
        )
    return 0.0


# LoRA options PEFT's ParamWrapper rejects outright.
_PARAM_WRAPPER_BLOCKERS = (
    "use_dora",
    "lora_bias",
    "fan_in_fan_out",
    "velora_config",
    "kasa_config",
)
_MOE_MLP_LEAVES = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3"))

# The Linear layers each stacked weight was built from: excluding all of them excludes the stack.
_STACKED_FROM = {
    "gate_up_proj": (("gate_proj", "up_proj"), ("w1", "w3")),
    "down_proj": (("w2",),),
}


def _string_targets_as_names(model, target_modules, target_parameters):
    import re

    if target_modules.lower() == "all-linear":
        from peft import LoraConfig
        from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

        linear = set(
            _maybe_include_all_linear_layers(
                LoraConfig(target_modules = "all-linear"), model
            ).target_modules
        )
        match = lambda name: name in linear or name.rsplit(".", 1)[-1] in linear
    else:
        match = lambda name: re.fullmatch(target_modules, name) is not None
    stacks = {
        name.rpartition(".")[0]
        for name, _ in model.named_parameters()
        if any(name == t or name.endswith("." + t) for t in target_parameters)
    }
    return [
        name for name, _ in model.named_modules() if name and name not in stacks and match(name)
    ]


def expert_targets_not_excluded(model, target_parameters, exclude_modules):
    """PEFT asks exclude_modules about modules only, so name the expert weights it leaves; None if it leaves none."""
    if not exclude_modules or not target_parameters:
        return target_parameters
    import re

    if isinstance(exclude_modules, str):
        excluded = re.compile(exclude_modules).fullmatch
    else:
        endings = tuple("." + name for name in exclude_modules)
        excluded = lambda name: name in exclude_modules or name.endswith(endings)

    def left_out(owner, name):
        return excluded(owner) or any(
            all(excluded(f"{owner}.{part}") for part in parts)
            for parts in ((name,), *_STACKED_FROM.get(name, ()))
        )

    # On a wrapped model the tensor sits under PEFT's base_layer; name it as PEFT stored it.
    owners = [
        (module_name.replace(".base_layer", ""), param_name)
        for module_name, module in model.named_modules()
        if module_name
        for param_name, _ in module.named_parameters(recurse = False)
    ]
    kept = []
    for target in target_parameters:
        paths = [
            (owner, name)
            for owner, name in owners
            if f"{owner}.{name}" == target or f"{owner}.{name}".endswith("." + target)
        ]
        left = [f"{owner}.{name}" for owner, name in paths if not left_out(owner, name)]
        # The short name reaches every layer: keep it unless a layer has to stay out.
        kept += [target] if len(left) == len(paths) else left
    return kept or None


def drop_blocked_expert_targets(
    model,
    target_modules,
    target_parameters,
    lora_kwargs,
    user_given = False,
):
    """Drops MoE expert targets that exclude_modules names, and all if a LoRA option has no ParamWrapper form.

    Explicit target_parameters stay as they are, and raise for such an option.
    """
    if not user_given:
        target_parameters = expert_targets_not_excluded(
            model, target_parameters, lora_kwargs.get("exclude_modules")
        )
    blockers = [
        f"{key} = {lora_kwargs[key]!r}" if isinstance(lora_kwargs[key], bool) else f"{key} set"
        for key in _PARAM_WRAPPER_BLOCKERS
        if lora_kwargs.get(key)
    ]
    if not blockers or not target_parameters:
        return target_modules, target_parameters
    names = ", ".join(blockers)
    if user_given:
        raise ValueError(
            f"Unsloth: {names} cannot apply to the stacked MoE expert weights target_parameters = "
            f"{list(target_parameters)}: PEFT's expert LoRA has no such variant. Drop target_parameters to "
            f"train only the other layers with it, or drop {names} to train the experts."
        )
    if isinstance(target_modules, str):
        # PEFT resolves a regex or "all-linear" back onto the expert stacks too, so pin the Linear modules.
        target_modules = _string_targets_as_names(model, target_modules, target_parameters)
    if isinstance(target_modules, (list, tuple, set)):
        leaves = _MOE_MLP_LEAVES.intersection(target_modules)
        if leaves:
            live = sorted(
                {
                    ".".join(name.split(".")[-2:])
                    for name, _ in model.named_modules()
                    if name.rsplit(".", 1)[-1] in leaves
                }
            )
            target_modules = [t for t in target_modules if t not in leaves] + live
        if not target_modules:
            raise ValueError(
                f"Unsloth: {names} cannot apply to the stacked MoE expert weights {list(target_parameters)}, "
                f"and target_modules names nothing else to train. Drop {names} to train the experts, or add "
                "attention modules."
            )
    print(
        f"Unsloth: {names} cannot apply to the stacked MoE expert weights {list(target_parameters)} "
        f"(PEFT target_parameters), so they will NOT be trained; the other layers train with it. Drop "
        f"{'it' if len(blockers) == 1 else 'them'} to train the experts too."
    )
    return target_modules, None
