# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

__all__ = ["compute_device", "compute_parameter"]


def compute_parameter(*modules):
    """First GPU parameter across `modules` in order, else the first loaded one, or None. The first
    parameter alone can mislead: an offloaded input embedding sits in host RAM, as does a
    layer's 16-bit weight in the int8 LoRA base, and weights not loaded here are on meta.
    """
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
    """Device `modules` run on, or None. If the model may span GPUs, pass the input embedding first."""
    parameter = compute_parameter(*modules)
    return None if parameter is None else parameter.device
