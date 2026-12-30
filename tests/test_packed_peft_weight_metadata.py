# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys
import threading

import pytest
import torch
from torch import nn

peft = pytest.importorskip("peft")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KINDS = ("gguf", "mxfp4")
ROWS, COLS = 64, 256


def _linear(kind, seed):
    if kind == "gguf":
        from test_gguf_packed_lora import _blocks

        from unsloth.kernels import gguf_reference as ref
        from unsloth.models import gguf_packed as gp

        return gp.UnslothGGUFLinear.from_packed(
            _blocks("Q4_K", ROWS, COLS, seed),
            ref.GGML_TYPE_IDS["Q4_K"],
            COLS,
            ROWS,
            compute_dtype = torch.float32,
        )
    from unsloth.models.mxfp4_compressed_linear import make_mxfp4_packed_linear

    module = make_mxfp4_packed_linear(COLS, ROWS, dtype = torch.float32)
    g = torch.Generator().manual_seed(seed)
    module.weight_packed.data = torch.randint(
        0, 256, module.weight_packed.shape, generator = g, dtype = torch.uint8
    )
    module.weight_scale.data = torch.randint(
        120, 126, module.weight_scale.shape, generator = g, dtype = torch.uint8
    )
    return module


class _Block(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.q_proj, self.v_proj = _linear(kind, 1), _linear(kind, 2)

    def forward(self, x):
        return self.q_proj(x) + self.v_proj(x)


def _config(**kw):
    return peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], **kw)


def _count_decodes(monkeypatch, module):
    cls, decodes = type(module), []
    real = cls.dequantize_weight
    monkeypatch.setattr(
        cls, "dequantize_weight", lambda self, *a, **k: decodes.append(self) or real(self, *a, **k)
    )
    return decodes


def _swap_out(module):
    held = [(p, p.data) for p in module.parameters()]
    for p, data in held:
        p.data = torch.empty(0, dtype = data.dtype, device = data.device)

    def swap_in():
        for p, data in held:
            p.data = data

    return swap_in


@pytest.mark.parametrize("kind", KINDS)
def test_get_peft_model_decodes_no_packed_weight(monkeypatch, kind):
    block = _Block(kind)
    decodes = _count_decodes(monkeypatch, block.q_proj)
    model = peft.get_peft_model(block, _config())
    assert len(decodes) == 0
    layer = model.base_model.model.q_proj
    assert (layer.in_features, layer.out_features) == (COLS, ROWS)
    assert block.q_proj.get_base_layer().weight.abs().sum() > 0 and len(decodes) == 1


@pytest.mark.parametrize("how", ("add_adapter", "load_adapter"))
@pytest.mark.parametrize("kind", KINDS)
def test_adapter_added_while_a_layer_is_swapped_out_trains(tmp_path, kind, how):
    model = peft.get_peft_model(_Block(kind), _config())
    if how == "load_adapter":
        other = peft.get_peft_model(_Block(kind), _config())
        nn.init.normal_(other.base_model.model.v_proj.lora_B["default"].weight)
        other.save_pretrained(str(tmp_path))
    layer = model.base_model.model.v_proj
    swap_in = _swap_out(layer.get_base_layer())
    if how == "add_adapter":
        model.add_adapter("second", _config())
    else:
        model.load_adapter(str(tmp_path), "second", is_trainable = True)
        saved = other.base_model.model.v_proj.lora_B["default"].weight
        assert torch.equal(layer.lora_B["second"].weight, saved)
    assert {p.device.type for n, p in model.named_parameters() if "second" in n} == {"cpu"}
    model.set_adapter("second")
    swap_in()
    model(torch.randn(2, 3, COLS)).square().sum().backward()
    assert layer.lora_B["second"].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", KINDS)
def test_fp8_peft_patches_do_not_read_a_packed_weight(monkeypatch, kind):
    from peft.tuners.tuners_utils import BaseTunerLayer

    from unsloth.models import loader_utils

    name = "_move_adapter_to_device_of_base_layer"
    # Self-assignment so monkeypatch restores this hook at teardown, undoing the fp8 patch below.
    monkeypatch.setattr(BaseTunerLayer, name, getattr(BaseTunerLayer, name))
    loader_utils._patch_peft_adapter_dtype_for_fp8()
    block = _Block(kind)
    decodes = _count_decodes(monkeypatch, block.q_proj)
    assert not loader_utils._patch_peft_for_native_fp8(block)
    model = peft.get_peft_model(block, _config())
    assert len(decodes) == 0
    _swap_out(model.base_model.model.v_proj.get_base_layer())
    model.add_adapter("second", _config())
    assert {p.device.type for n, p in model.named_parameters() if "second" in n} == {"cpu"}


@pytest.mark.parametrize("kind", KINDS)
def test_dora_still_reads_the_real_weight(kind):
    model = peft.get_peft_model(_Block(kind), _config(use_dora = True))
    layer = model.base_model.model.q_proj
    magnitude = layer.lora_magnitude_vector["default"].weight
    norm = layer.get_base_layer().dequantize_weight().norm(dim = 1)
    assert norm.min() > 0
    torch.testing.assert_close(magnitude.detach(), norm)


class _DtypeBlock(_Block):
    """Reads a projection's dtype off its weight, as Gemma 4's MLP does."""

    def forward(self, x):
        x = x.to(self.q_proj.weight.dtype)
        return torch.tanh(self.q_proj(x)) * self.v_proj(x)


@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_recompute_in_autograd_thread_runs_the_forward_graph(kind, monkeypatch):
    # CUDA's backward, and with it the recompute, runs in a thread of its own, where the readers' thread-local is unset.
    from torch._dynamo.backends.debugging import aot_eager_decomp_partition

    from unsloth.models import mxfp4_compressed_linear

    monkeypatch.setattr(mxfp4_compressed_linear, "_LUT_CACHE", {})
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return aot_eager_decomp_partition(gm, inputs)

    model = peft.get_peft_model(_DtypeBlock(kind), _config())
    torch._dynamo.reset()
    run = torch.compile(model.base_model.model.forward, backend = backend)
    errors = []

    def backward(loss):
        try:
            loss.backward()
        except Exception as e:
            errors.append(e)

    try:
        for _ in range(2):
            x = torch.randn(2, 3, COLS, requires_grad = True)
            loss = torch.utils.checkpoint.checkpoint(run, x, use_reentrant = False).square().sum()
            compiled = len(graphs)
            thread = threading.Thread(target = backward, args = (loss,))
            thread.start()
            thread.join()
            assert not errors
            assert len(graphs) == compiled > 0
    finally:
        torch._dynamo.reset()
    assert x.grad.abs().sum() > 0
