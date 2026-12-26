# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

__all__ = ["compute_device", "compute_parameter"]


def compute_parameter(*modules):
    """The first parameter on a GPU, looking through `modules` in order; without one the first loaded parameter, or None.

    The first parameter does not say where a model runs. An offloaded input embedding is the first one and sits in
    host RAM, the int8 LoRA base keeps a layer's 16-bit weight there, and weights not loaded here are on meta."""
    fallback = None
    for module in modules:
        for parameter in module.parameters():
            place = parameter.device.type
            if place not in ("cpu", "meta"):
                return parameter
            if fallback is None or (place == "cpu" and fallback.device.type == "meta"):
                fallback = parameter
    return fallback


def compute_device(*modules):
    """Device the `modules` run on, or None. If the model may span GPUs, pass the input embedding first."""
    parameter = compute_parameter(*modules)
    return None if parameter is None else parameter.device
