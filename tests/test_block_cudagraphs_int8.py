# SPDX-License-Identifier: AGPL-3.0-or-later
"""Block CUDA graphs must skip bitsandbytes 8-bit layers (#22204): unsloth_zoo runs them eagerly
behind a graph break and they reassign weight.data each call, so with graphs on the next graphed
region raised "storage data ptrs are not allocated in pool" on the third training step."""

import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._block_compile as bc

# Unsloth sets UNSLOTH_COMPILE_DISABLE=1 on a host without Triton or a C++ compiler (Windows): no block is wrapped there.
needs_block_compile = pytest.mark.skipif(
    not bc._enabled(), reason = "block compile is off on this host (UNSLOTH_COMPILE_DISABLE)"
)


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


def _lora_layer(base, dora):
    peft = pytest.importorskip("peft")
    layer = _Layer(torch.nn.Linear(8, 8, bias = False))
    layer = peft.get_peft_model(
        layer, peft.LoraConfig(target_modules = ["down_proj"], r = 2, use_dora = dora)
    )
    _pack(layer.base_model.model.mlp.down_proj.base_layer, base)
    return layer


def _pack(linear, base):
    """The marks each loader leaves on a packed linear."""
    if base == "bnb-4bit":
        linear.weight.quant_state = types.SimpleNamespace(quant_type = "nf4")
    elif base in ("gguf", "nvfp4"):  # the weight itself is a property that unpacks these blocks
        del linear._parameters["weight"]
        packed = torch.zeros(8, 8, dtype = torch.uint8)
        linear.weight_packed = torch.nn.Parameter(packed, requires_grad = False)
    elif base == "fp8":
        weight = torch.zeros(8, 8, dtype = torch.float8_e4m3fn)
        linear.weight = torch.nn.Parameter(weight, requires_grad = False)
    elif base == "int8":
        linear.__dict__["_unsloth_fp8_lora"] = object()


@pytest.mark.parametrize("dora", [True, False])
@pytest.mark.parametrize("base", ["bnb-4bit", "gguf", "nvfp4", "fp8", "int8", "16-bit"])
def test_only_dora_on_packed_weights_never_takes_graphs(base, dora, monkeypatch):
    monkeypatch.setattr(bc, "_cut_graphs_keep_results", lambda: True)
    from unsloth.models import fsdp2_native

    layer, notes = _lora_layer(base, dora).base_model.model, []
    want = "DoRA on packed weights" if dora and base not in ("bnb-4bit", "16-bit") else None
    assert bc._auto_call_reason(layer, torch.zeros(1, 4, 8), (), {}) == want
    assert fsdp2_native._block_never_graphed(layer) == bool(want)
    monkeypatch.setattr(bc, "_rank0_note", lambda key, message: notes.append((key, message)))
    assert bc._graphs_unsafe_dora(layer) == bool(want)  # UNSLOTH_BLOCK_CUDAGRAPHS=1 asks here
    assert [key for key, _ in notes] == (["dora"] if want else [])
    assert all("UNSLOTH_BLOCK_CUDAGRAPHS=1 is ignored" in message for _, message in notes)


def test_dora_counts_only_while_it_is_the_active_adapter():
    import peft

    model = _lora_layer("gguf", True)
    layer = model.base_model.model
    assert bc._graphs_unsafe_dora(layer, note = False)
    model.add_adapter("plain", peft.LoraConfig(target_modules = ["down_proj"], r = 2))
    model.set_adapter("plain")
    assert not bc._graphs_unsafe_dora(layer, note = False)
    model.set_adapter("default")
    assert bc._graphs_unsafe_dora(layer, note = False)


def test_a_block_used_before_it_has_adapters_is_asked_again():
    peft = pytest.importorskip("peft")
    layer = _Layer(torch.nn.Linear(8, 8, bias = False))
    _pack(layer.mlp.down_proj, "int8")
    assert not bc._graphs_unsafe_dora(layer)
    config = peft.LoraConfig(target_modules = ["down_proj"], r = 2, use_dora = True)
    assert bc._graphs_unsafe_dora(peft.get_peft_model(layer, config).base_model.model)


@pytest.mark.parametrize("answer", [True, False, None])
def test_4bit_dora_takes_graphs_only_with_a_zoo_that_keeps_cut_graphs_right(answer, monkeypatch):
    """None: an unsloth_zoo from before the fix, without the module."""
    from unsloth.models import fsdp2_native

    name, notes = "unsloth_zoo.inductor_partition_outputs", []
    module = types.ModuleType(name)
    module.patch_inductor_partition_outputs = lambda: answer
    monkeypatch.setitem(sys.modules, name, None if answer is None else module)
    monkeypatch.setattr(bc, "_rank0_note", lambda key, message: notes.append(message))
    bc._cut_graphs_keep_results.cache_clear()
    try:
        layer = _lora_layer("bnb-4bit", True).base_model.model
        assert bc._graphs_unsafe_dora(layer) is not bool(answer)
        assert fsdp2_native._block_never_graphed(layer) is not bool(answer)
        assert ["newer unsloth_zoo" in n for n in notes] == ([] if answer else [True])
        assert bc._graphs_unsafe_dora(_lora_layer("gguf", True).base_model.model)
        assert not bc._graphs_unsafe_dora(_lora_layer("bnb-4bit", False).base_model.model)
    finally:
        bc._cut_graphs_keep_results.cache_clear()


@needs_block_compile
def test_forced_graphs_run_a_packed_dora_block_without_them(monkeypatch):
    """The compiled block itself, with UNSLOTH_BLOCK_CUDAGRAPHS=1: which copy a call takes."""
    monkeypatch.setattr(bc, "_cut_graphs_keep_results", lambda: True)
    ran = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"
        return lambda *args, **kw: (ran.append(tag), fn(*args, **kw))[1]

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_enabled", lambda: True)  # off on Windows without Triton
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    for base, dora in (("fp8", True), ("fp8", False), ("bnb-4bit", True)):

        class Block(_Layer):
            def forward(self, hidden_states, **kwargs):
                return hidden_states

        Block.__name__ = f"Block{len(base)}{int(dora)}DecoderLayer"
        bc._wrap(Block, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
        block = Block(_lora_layer(base, dora).base_model.model.mlp.down_proj)
        with torch.no_grad():
            block(torch.zeros(1, 4, 8))
        assert ran.pop() == ("plain" if dora and base == "fp8" else "graphs")


@pytest.mark.parametrize(
    "kind, dora, cast",
    [("Linear4bit", True, True), ("Linear4bit", False, False), ("Linear", True, False)],
)
def test_blocks_after_the_first_get_16bit_input_with_4bit_dora(kind, dora, cast):
    """PEFT's bitsandbytes DoRA leaves float32 behind; its 16-bit layers and plain LoRA do not."""
    layer = _lora_layer("bnb-4bit" if kind == "Linear4bit" else "16-bit", dora).base_model.model
    proj = layer.mlp.down_proj
    proj.__class__ = type(kind, (type(proj),), {})
    hidden = torch.zeros(1, 4, 8, requires_grad = True)
    assert bc._dora_block_input(layer, hidden) is hidden  # no autocast: PEFT casts back by itself
    with torch.autocast("cpu", torch.float16):
        assert bc._dora_block_input(layer, hidden) is hidden
    with torch.autocast("cpu", torch.bfloat16):
        out = bc._dora_block_input(layer, hidden)
    assert out.dtype is (torch.bfloat16 if cast else torch.float32)
    out.sum().backward()
    assert hidden.grad is not None and hidden.grad.dtype is torch.float32


def test_a_dora_adapter_added_later_on_another_layer_is_seen():
    peft = pytest.importorskip("peft")
    layer = _Layer(torch.nn.Linear(8, 8, bias = False))
    layer.mlp.up_proj = torch.nn.Linear(8, 8, bias = False)
    for linear in (layer.mlp.down_proj, layer.mlp.up_proj):
        _pack(linear, "int8")
    model = peft.get_peft_model(layer, peft.LoraConfig(target_modules = ["down_proj"], r = 2))
    block = model.base_model.model
    assert not bc._graphs_unsafe_dora(block)
    model.add_adapter("dora", peft.LoraConfig(target_modules = ["up_proj"], r = 2, use_dora = True))
    model.set_adapter("dora")
    assert bc._graphs_unsafe_dora(block)


@needs_block_compile
def test_a_chain_of_lora_blocks_keeps_graphs_on_every_layer(monkeypatch):
    ran = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"
        return lambda *args, **kw: (ran.append(tag), fn(*args, **kw))[1]

    class ChainDecoderLayer(_Layer):
        def forward(self, hidden_states, **kwargs):
            return hidden_states + 1

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_enabled", lambda: True)  # off on Windows without Triton
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    bc._wrap(ChainDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    bases = ["bnb-4bit", "gguf", "nvfp4", "fp8", "int8", "16-bit"]
    blocks = [
        ChainDecoderLayer(_lora_layer(base, False).base_model.model.mlp.down_proj) for base in bases
    ]
    for _ in range(3):
        hidden = torch.zeros(1, 4, 8)
        with torch.no_grad():
            for block in blocks:
                hidden = block(hidden)
        assert hidden.eq(len(blocks)).all()
    assert len(ran) >= 3 * len(blocks) and set(ran) == {"graphs"}
