# SPDX-License-Identifier: AGPL-3.0-or-later
"""Block CUDA graphs must skip bitsandbytes 8-bit layers (#22204): unsloth_zoo runs them eagerly
behind a graph break and they reassign weight.data each call, so with graphs on the next graphed
region raised "storage data ptrs are not allocated in pool" on the third training step."""

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._block_compile as bc


class _Linear8bitLt(torch.nn.Linear):
    pass


_Linear8bitLt.__name__ = "Linear8bitLt"


class _Layer(torch.nn.Module):
    def __init__(self, proj):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = proj


def _real_bnb():
    bnb = pytest.importorskip("bitsandbytes")
    if getattr(bnb, "__unsloth_shim__", False):
        pytest.skip("the bitsandbytes shim has no 8-bit layers")
    return bnb


def _real_int8_linear():
    bnb = _real_bnb()
    return bnb.nn.Linear8bitLt(8, 8, bias = False, has_fp16_weights = False)


@pytest.mark.parametrize("make", [lambda: _Linear8bitLt(8, 8), _real_int8_linear])
def test_auto_mode_keeps_graphs_off_for_an_8bit_block(make):
    layer = _Layer(make())
    hidden = torch.zeros(1, 4, 8)
    assert bc._auto_call_reason(layer, hidden, (), {}) == "8-bit layer"


def test_a_tensor_parallel_block_never_takes_graphs(monkeypatch):
    layer = _Layer(torch.nn.Linear(8, 8))
    layer.mlp._unsloth_tp_kind = "mlp"  # what apply_tensor_parallel leaves on a split module
    assert bc._auto_call_reason(layer, torch.zeros(1, 4, 8), (), {}) == "tensor parallel"
    seen = []
    monkeypatch.setattr(bc, "_rank0_note", lambda key, message: seen.append(message))
    assert bc._graphs_unsafe_tensor_parallel(layer)  # UNSLOTH_BLOCK_CUDAGRAPHS=1 asks for them
    assert len(seen) == 1 and "UNSLOTH_BLOCK_CUDAGRAPHS=1 is ignored" in seen[0]


def test_the_tensor_parallel_check_walks_a_block_once_per_set_of_weights(monkeypatch):
    layer, walks = _Layer(torch.nn.Linear(8, 8)), []
    modules = layer.modules
    monkeypatch.setattr(layer, "modules", lambda: walks.append(1) or modules(), raising = False)
    assert not any(bc._graphs_unsafe_tensor_parallel(layer) for _ in range(5)) and len(walks) == 1
    layer.mlp.weight = torch.nn.Parameter(torch.zeros(4, 8))  # the split registers new weights
    layer.mlp._unsloth_tp_kind = "mlp"
    assert bc._graphs_unsafe_tensor_parallel(layer, note = False)


def test_a_16bit_block_may_still_take_graphs():
    layer = _Layer(torch.nn.Linear(8, 8))
    hidden = torch.zeros(1, 4, 8)
    assert bc._auto_call_reason(layer, hidden, (), {}) is None


def test_the_scan_never_calls_a_weight_property():
    class _Packed(torch.nn.Module):
        @property
        def weight(self):
            raise AssertionError("weight property dequantizes")

    layer = _Layer(_Packed())
    hidden = torch.zeros(1, 4, 8)
    assert bc._auto_call_reason(layer, hidden, (), {}) is None


def test_an_int8params_weight_alone_marks_the_block():
    bnb = _real_bnb()
    proj = torch.nn.Module()
    proj.weight = bnb.nn.Int8Params(torch.zeros(8, 8), requires_grad = False)
    layer = _Layer(proj)
    hidden = torch.zeros(1, 4, 8)
    assert bc._auto_call_reason(layer, hidden, (), {}) == "8-bit layer"


def test_native_fsdp2_does_not_keep_gathered_weights_for_an_8bit_block():
    from unsloth.models import fsdp2_native
    assert fsdp2_native._block_never_graphed(_Layer(_Linear8bitLt(8, 8)))
    assert not fsdp2_native._block_never_graphed(_Layer(torch.nn.Linear(8, 8)))


def _unsloth_quantized_base(state_cls_name):
    """A LoRA base as Unsloth's int8 / fp8 attach leaves it: a plain Linear (the 16-bit master stays the
    weight Parameter) with the quantized state in __dict__["_unsloth_fp8_lora"]. The state is built without
    __init__ (that quantizes on the GPU); the scan must decide from the module alone."""
    if state_cls_name == "Int8LoRABaseState":
        from unsloth.kernels.int8_lora import Int8LoRABaseState as cls
    else:
        from unsloth.kernels.fp8_lora import Fp8LoRABaseState as cls
    proj = torch.nn.Module()
    proj.base_layer = torch.nn.Linear(8, 8, bias = False)
    proj.base_layer.__dict__["_unsloth_fp8_lora"] = object.__new__(cls)
    return proj


@pytest.mark.parametrize("state", ["Int8LoRABaseState", "Fp8LoRABaseState"])
def test_unsloth_int8_and_fp8_lora_bases_are_not_refused(state):
    # load_in_8bit = "int8" / the GeForce automatic int8 base / fp8 LoRA: auto mode times these like
    # 16-bit LoRA (measured: RTX 4090 int8 LoRA takes graphs, LR 0 losses bitwise equal).
    layer = _Layer(_unsloth_quantized_base(state))
    hidden = torch.zeros(1, 4, 8)
    assert not bc._graphs_unsafe_int8(layer, note = False)
    assert bc._auto_call_reason(layer, hidden, (), {}) is None


def test_an_int8_tensor_weight_is_not_bitsandbytes():
    # Only bitsandbytes types are matched, never a dtype: an int8 Parameter alone is not LLM.int8.
    proj = torch.nn.Module()
    proj.weight = torch.nn.Parameter(torch.zeros(8, 8, dtype = torch.int8), requires_grad = False)
    layer = _Layer(proj)
    hidden = torch.zeros(1, 4, 8)
    assert bc._auto_call_reason(layer, hidden, (), {}) is None


def test_the_bitsandbytes_note_points_to_the_unsloth_int8_base(monkeypatch):
    seen = []
    monkeypatch.setattr(bc, "_rank0_note", lambda key, message: seen.append((key, message)))
    assert bc._graphs_unsafe_int8(_Layer(_Linear8bitLt(8, 8)))
    assert seen and seen[0][0] == "int8"
    assert "bitsandbytes" in seen[0][1] and "load_in_8bit = 'int8'" in seen[0][1]
