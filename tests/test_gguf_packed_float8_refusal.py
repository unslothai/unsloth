# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""`gguf_packed = True` with the fp8 / int8 LoRA base (float8_training, load_in_8bit = "int8"): refused before the
load, since both re-quantize a 16-bit base and a packed load keeps the GGUF blocks as its base. Before, the load
ran and get_peft_model then skipped every GGUF Linear as ineligible and said training stays in 16 bit."""

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _packed_linear(rows = 64, cols = 256):
    t = ref.GGML_TYPE_IDS["Q8_0"]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(0).integers(
        0, 256, size = (rows * cols // elems, size), dtype = np.uint8
    )
    raw[:, 0:2] = np.array([1e-3], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.bfloat16)


@pytest.mark.parametrize("float8_training", ["int8_lora", "int8_lora_rotated", "fp8", True])
def test_float8_training_is_refused_before_the_load(float8_training):
    kwargs = {"gguf_packed": True, "gguf_file": "a.gguf", "float8_training": float8_training}
    with pytest.raises(NotImplementedError, match = "load_in_8bit = 'int8'") as error:
        gp.check_gguf_packed_request(kwargs)
    assert "without `gguf_packed`" in str(error.value)


@pytest.mark.parametrize("float8_training", [None, False])
def test_no_float8_training_still_loads(monkeypatch, float8_training):
    monkeypatch.setattr(gp, "gguf_packed_supported", lambda: None)
    kwargs = {"gguf_packed": True, "gguf_file": "a.gguf", "float8_training": float8_training}
    assert gp.check_gguf_packed_request(kwargs) is True


def test_a_dense_gguf_load_keeps_float8_training():
    # Without gguf_packed the GGUF is dequantized to 16-bit, which the fp8 / int8 base can run on.
    kwargs = {"gguf_file": "a.gguf", "float8_training": "int8_lora"}
    assert gp.check_gguf_packed_request(kwargs) is False
    assert kwargs["float8_training"] == "int8_lora"


def test_load_in_8bit_int8_reaches_the_refusal():
    # The from_pretrained decorator turns load_in_8bit = "int8" into float8_training = "int8_lora" first.
    from unsloth.models.onthefly_quant import resolve_int8_8bit

    arguments = {
        "model_name": "repo",
        "load_in_8bit": "int8",
        "kwargs": {"gguf_file": "a.gguf", "gguf_packed": True},
    }
    assert resolve_int8_8bit(arguments, "kwargs") == "int8"
    with pytest.raises(NotImplementedError, match = "gguf_packed"):
        gp.check_gguf_packed_request(dict(arguments["kwargs"]))


def test_env_int8_sees_a_packed_base_as_quantized_without_decoding_it(monkeypatch):
    from unsloth.models.float8_training import _loaded_base_kind

    model = nn.Sequential(_packed_linear(), nn.Linear(64, 64, dtype = torch.bfloat16))

    def no_decode(*args, **kwargs):
        raise AssertionError("the packed weight was decoded")

    monkeypatch.setattr(gp.UnslothGGUFLinear, "dequantize_weight", no_decode)
    assert _loaded_base_kind(model) == "quantized"


def test_auto_load_in_8bit_keeps_a_packed_gguf_off_the_int8_base(monkeypatch):
    # load_in_8bit = True is promoted to the int8 base only where it can run; a packed GGUF base cannot.
    from unsloth.models import onthefly_quant as oq

    for name in (
        "_int8_auto_device_reason",
        "_int8_auto_config_reason",
        "_int8_auto_memory_reason",
    ):
        monkeypatch.setattr(oq, name, lambda *args, **kwargs: None)
    packed = {
        "model_name": "repo",
        "load_in_8bit": True,
        "kwargs": {"gguf_file": "a.gguf", "gguf_packed": True},
    }
    assert oq.resolve_int8_8bit(packed, "kwargs") == "bnb"
    assert "float8_training" not in packed["kwargs"]
    dense = {"model_name": "repo", "load_in_8bit": True, "kwargs": {"gguf_file": "a.gguf"}}
    assert oq.resolve_int8_8bit(dense, "kwargs") == "int8"
