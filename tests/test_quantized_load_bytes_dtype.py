# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The size estimate of a whole 4-bit load counts dense weights in the dtype that the load gives them."""

import importlib.metadata
import types

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("transformers")

V5 = int(importlib.metadata.version("transformers").partition(".")[0]) >= 5
NORM = 1024


def _estimates(folder, **kwargs):
    from unsloth.models.fsdp2_load import quantized_load_bytes
    from unsloth.models.pp_load import _quantized_load_bytes

    path = folder / "model.safetensors"
    save_file({"model.norm.weight": torch.zeros(NORM)}, str(path))
    index = {"model.norm.weight": str(path)}
    return quantized_load_bytes(index, kwargs), _quantized_load_bytes(str(folder), kwargs)


@pytest.mark.parametrize(
    "asked, in_config, width",
    [
        (torch.float32, None, 4),
        (torch.bfloat16, torch.float32, 2),
        (None, torch.bfloat16, 2),
        # Only Transformers 5 loads in the dtype of the config when none is asked for.
        (None, torch.float32, 4 if V5 else 2),
        (None, None, 2),
    ],
)
def test_dense_weights_are_counted_in_the_dtype_of_the_load(tmp_path, asked, in_config, width):
    config = types.SimpleNamespace(dtype = in_config)
    assert _estimates(tmp_path, dtype = asked, config = config) == (NORM * width, NORM * width)
