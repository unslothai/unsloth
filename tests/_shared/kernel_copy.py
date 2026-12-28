# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Loads a second copy of a kernel file for a test."""

import importlib.util
from unittest import mock

import torch


def load_kernel_copy(path, name):
    """The copy's ops get names of their own: registering a name again frees the op the first module still calls."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)

    def renamed(register):
        return lambda op, *args, **kwargs: register(
            op.replace("unsloth::", f"{name}::"), *args, **kwargs
        )

    library = torch.library
    with (
        mock.patch.object(library, "custom_op", renamed(library.custom_op)),
        mock.patch.object(library, "register_autograd", renamed(library.register_autograd)),
    ):
        spec.loader.exec_module(module)
    return module
