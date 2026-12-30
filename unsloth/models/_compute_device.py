# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

__all__ = ["compute_device", "compute_parameter"]


def compute_parameter(*modules):
    """First parameter may be offloaded or meta."""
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
    """If model may span GPUs, pass input embedding first."""
    parameter = compute_parameter(*modules)
    return None if parameter is None else parameter.device
