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
    # Layers that are not split keep their graphs, asked once per layer.
    for plain in [_Layer(torch.nn.Linear(8, 8)) for _ in range(3)]:
        assert bc._auto_call_reason(plain, torch.zeros(1, 4, 8), (), {}) is None
        monkeypatch.setattr(plain, "modules", None)
        assert not bc._graphs_unsafe_tensor_parallel(plain)
    assert len(seen) == 1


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


def _lora_layer(four, dora):
    peft = pytest.importorskip("peft")
    layer = _Layer(torch.nn.Linear(8, 8, bias = False))
    layer = peft.get_peft_model(
        layer, peft.LoraConfig(target_modules = ["down_proj"], r = 2, use_dora = dora)
    ).base_model.model
    if four:  # what a loaded Params4bit carries
        layer.mlp.down_proj.base_layer.weight.quant_state = object()
    return layer


@pytest.mark.parametrize("four, dora", [(True, True), (True, False), (False, True), (False, False)])
def test_only_dora_on_4bit_weights_never_takes_graphs(four, dora, monkeypatch):
    from unsloth.models import fsdp2_native

    layer, hidden, notes = _lora_layer(four, dora), torch.zeros(1, 4, 8), []
    want = "DoRA on 4-bit weights" if four and dora else None
    assert bc._auto_call_reason(layer, hidden, (), {}) == want
    assert fsdp2_native._block_never_graphed(layer) == bool(want)
    monkeypatch.setattr(bc, "_rank0_note", lambda key, message: notes.append(key))
    monkeypatch.setattr(layer, "modules", None)  # asked once per layer
    assert bc._graphs_unsafe_dora(layer) == bool(want)  # UNSLOTH_BLOCK_CUDAGRAPHS=1 asks here
    assert notes == (["dora"] if want else [])


def test_a_block_used_before_it_has_adapters_is_asked_again():
    peft = pytest.importorskip("peft")
    layer = _Layer(torch.nn.Linear(8, 8, bias = False))
    layer.mlp.down_proj.weight.quant_state = object()
    assert not bc._graphs_unsafe_dora(layer)
    config = peft.LoraConfig(target_modules = ["down_proj"], r = 2, use_dora = True)
    assert bc._graphs_unsafe_dora(peft.get_peft_model(layer, config).base_model.model)
