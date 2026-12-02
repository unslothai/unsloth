# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""A packed GGUF base decodes its whole weight on every `.weight` read: the per-projection decode checks,
the generic decode-graph fingerprint and the LoRA fold check must never read it."""

import numpy as np
import pytest
import torch
from torch import nn

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _packed(
    name = "Q4_K",
    rows = 64,
    cols = 256,
    seed = 0,
):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size = (rows * cols // elems, size), dtype = np.uint8)
    raw[:, 0:4] = np.array([0.01, 0.01], dtype = np.float16).view(np.uint8)
    packed = torch.from_numpy(raw.reshape(rows, ref.row_bytes(t, cols)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, cols, rows, compute_dtype = torch.float32)


@pytest.fixture
def decoded(monkeypatch):
    """Bytes of 16-bit (here fp32) weight decoded through UnslothGGUFLinear.dequantize_weight."""
    count = {"bytes": 0, "calls": 0}
    original = gp.UnslothGGUFLinear.dequantize_weight

    def counting(self, dtype = None):
        out = original(self, dtype)
        count["calls"] += 1
        count["bytes"] += out.numel() * out.element_size()
        return out

    monkeypatch.setattr(gp.UnslothGGUFLinear, "dequantize_weight", counting)
    return count


def _lora_tree(base):
    peft = pytest.importorskip("peft")
    tree = nn.Sequential()
    tree.add_module("proj", base)
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["proj"])
    return peft.get_peft_model(tree, config)


def test_counter_sees_a_weight_read(decoded):
    module = _packed()
    module.weight
    assert decoded["calls"] == 1 and decoded["bytes"] == 64 * 256 * 4


def test_has_packed_qweight_does_not_decode_the_packed_base(decoded):
    from unsloth.kernels import utils as K

    module = _packed()
    tree = _lora_tree(module)
    proj = tree.base_model.model.proj
    decoded.update(bytes = 0, calls = 0)  # PEFT's own setup reads the weight once
    for _ in range(4):  # once per decode token
        assert K._has_packed_qweight(proj) is False
        assert K._has_packed_qweight(module) is False
    assert decoded["bytes"] == 0, decoded
    # Other bases keep their answers: a dense Linear runs the fast path, a qweight-only base its own forward.
    assert K._has_packed_qweight(nn.Linear(4, 4)) is False

    class QWeightOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("qweight", torch.zeros(2, 2, dtype = torch.int32))

    assert K._has_packed_qweight(QWeightOnly()) is True


def test_generic_decode_graph_fingerprint_does_not_decode(decoded, monkeypatch):
    from unsloth.models import _generic_decode_graphs as GG

    class _Backend(GG._BACKEND):
        device_type = "cpu"

    monkeypatch.setattr(GG, "_BACKEND", _Backend)
    monkeypatch.setattr(GG, "_param_devices", lambda model: {torch.device("cpu")})
    tree = _lora_tree(_packed())

    class Quantized(nn.Linear):
        pass

    quant = Quantized(4, 4)
    quant.weight.quant_state = type("QS", (), {"absmax": torch.ones(1)})()
    tree.add_module("quant", quant)
    decoded.update(bytes = 0, calls = 0)
    fp = GG._fingerprint(tree)
    assert fp is not None
    assert decoded["bytes"] == 0, decoded
    # A non-packed weight's quant state is still keyed.
    assert (id(quant.weight.quant_state), quant.weight.quant_state.absmax.data_ptr()) in fp
    # The packed bytes are keyed through the parameters.
    packed = tree.base_model.model.proj.base_layer.weight_packed
    assert (packed.data_ptr(), packed.dtype, tuple(packed.shape)) in fp


def test_lora_fold_check_does_not_decode(decoded):
    from unsloth.models import _lora_fold_generate as F

    tree = _lora_tree(_packed())
    decoded.update(bytes = 0, calls = 0)
    reason, targets = F.fold_refusal(tree)
    assert reason == "unsupported_layer" and targets is None
    assert decoded["bytes"] == 0, decoded
