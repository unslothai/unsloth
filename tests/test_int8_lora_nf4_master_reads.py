# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")
peft = pytest.importorskip("peft")

from unsloth.kernels import int8_lora
from unsloth.kernels import utils as kutils


def _dequantize_cpu(W, quant_state, **kwargs):
    from bitsandbytes.functional import dequantize_4bit
    return dequantize_4bit(W, quant_state)


def _qlora_proj(
    seed = 22682,
    out = 256,
    inp = 256,
):
    from bitsandbytes.functional import quantize_4bit
    from bitsandbytes.nn import Linear4bit, Params4bit

    torch.manual_seed(seed)
    dense = torch.randn(out, inp, dtype = torch.bfloat16) * 0.05
    packed, qs = quantize_4bit(dense, quant_type = "nf4", compress_statistics = False)
    base = Linear4bit(inp, out, bias = False, quant_type = "nf4", compute_dtype = torch.bfloat16)
    base.weight = Params4bit(
        packed,
        requires_grad = False,
        quant_state = qs,
        quant_type = "nf4",
        bnb_quantized = True,
        module = base,
    )
    base.quant_state = qs

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = base

        def forward(self, x):
            return self.proj(x)

    model = peft.get_peft_model(Wrap(), peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["proj"]))
    proj = model.base_model.model.proj
    with torch.no_grad():
        proj.lora_B["default"].weight.normal_(std = 0.02)
    return model, proj


def _attach_cpu_state(base, model = None):
    from bitsandbytes.functional import dequantize_4bit

    weight = base.weight
    master = dequantize_4bit(weight, weight.quant_state)
    N, K = master.shape
    state = object.__new__(int8_lora.Int8NF4BaseState)
    state.quant_state = weight.quant_state
    state.dtype = master.dtype
    state.device = master.device
    state.shape = (N, K)
    state.wq, state.ws = int8_lora.quantize_weight(master)
    state.wqt = None
    state.scaling = "int8_rotated"
    state.offloaded = True
    state.quantizations = 1
    state.proxy = torch.zeros((K,), dtype = master.dtype).as_strided((N, K), (0, 1))
    state._key = state._weight_key(weight)
    base.__dict__["_unsloth_fp8_lora"] = state
    if model is not None:
        from unsloth.models.float8_training import _fp8_lora_owner
        _fp8_lora_owner(model).__dict__["_unsloth_fp8_lora_bases"] = (base,)
    return state


@pytest.fixture
def cpu_dequant(monkeypatch):
    monkeypatch.setattr(kutils, "_fast_dequantize_bnb", _dequantize_cpu)


def test_legacy_merge_after_conversion_is_bitwise_the_unconverted_merge(cpu_dequant):
    from unsloth import save

    _, proj = _qlora_proj()
    with torch.no_grad():
        reference, _ = save._merge_lora(proj, "proj.weight")
    state = _attach_cpu_state(proj.base_layer)
    W, W_quant, *_ = kutils.get_lora_parameters(proj)
    assert W is state.proxy and W_quant is state
    with torch.no_grad():
        converted, _ = save._merge_lora(proj, "proj.weight")
    assert converted.dtype == reference.dtype
    assert torch.equal(converted, reference)
    approx = state._dense(None)
    assert not torch.equal(
        approx, kutils.fast_dequantize(proj.base_layer.weight, proj.base_layer.weight.quant_state)
    )


def test_master_lora_parameters_skip_the_proxy(cpu_dequant):
    _, proj = _qlora_proj()
    state = _attach_cpu_state(proj.base_layer)
    W, W_quant, A, B, s, bias = kutils.get_lora_master_parameters_bias(proj)
    assert W is proj.base_layer.weight and W_quant is proj.base_layer.weight.quant_state
    assert A is proj.lora_A["default"].weight and s == proj.scaling["default"]
    W, W_quant, *_ = kutils.get_lora_parameters_bias(proj)
    assert W is state.proxy and W_quant is state


def _tiny_llama_qlora():
    from bitsandbytes.functional import quantize_4bit
    from bitsandbytes.nn import Linear4bit, Params4bit
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(22682)
    config = LlamaConfig(
        vocab_size = 128,
        hidden_size = 256,
        intermediate_size = 384,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        tie_word_embeddings = False,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    old = model.model.layers[0].self_attn.q_proj
    packed, qs = quantize_4bit(old.weight.detach(), quant_type = "nf4", compress_statistics = False)
    base = Linear4bit(256, 256, bias = False, quant_type = "nf4", compute_dtype = torch.bfloat16)
    base.weight = Params4bit(
        packed,
        requires_grad = False,
        quant_state = qs,
        quant_type = "nf4",
        bnb_quantized = True,
        module = base,
    )
    base.quant_state = qs
    model.model.layers[0].self_attn.q_proj = base
    model.is_loaded_in_4bit = True
    model = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    )
    proj = model.base_model.model.model.layers[0].self_attn.q_proj
    with torch.no_grad():
        proj.lora_B["default"].weight.normal_(std = 0.02)
    return model, proj


def _saved(directory):
    import glob

    from safetensors.torch import load_file

    out = {}
    for f in sorted(glob.glob(str(directory / "*.safetensors"))):
        out.update(load_file(f))
    return out


def test_legacy_merged_save_after_conversion_is_bitwise_the_unconverted_save(cpu_dequant, tmp_path):
    from unsloth.save import unsloth_save_pretrained_merged

    model, proj = _tiny_llama_qlora()
    options = dict(
        save_method = "merged_16bit",
        push_to_hub = False,
        temporary_location = str(tmp_path / "scratch"),
        safe_serialization = None,  # the default writes pytorch_model.bin with two CPU cores or fewer
    )
    unsloth_save_pretrained_merged(model, str(tmp_path / "plain"), **options)
    _attach_cpu_state(proj.base_layer)
    unsloth_save_pretrained_merged(model, str(tmp_path / "converted"), **options)
    plain, converted = _saved(tmp_path / "plain"), _saved(tmp_path / "converted")
    key = "model.layers.0.self_attn.q_proj.weight"
    assert key in plain and plain.keys() == converted.keys()
    for name in plain:
        assert torch.equal(plain[name], converted[name]), name


def _two_converted_layers(monkeypatch):
    """Two converted 4-bit bases with their masters "in host RAM"; a copy stands in for the GPU copy on CPU."""
    from unsloth.models import float8_training as f8t

    monkeypatch.setattr(
        f8t, "_master_needs_move", lambda host, state: state.offloaded, raising = False
    )
    monkeypatch.setattr(f8t, "_master_to_device", lambda host, state: host.clone(), raising = False)
    model, first = _qlora_proj(seed = 1)
    _, second = _qlora_proj(seed = 2)
    model.base_model.model.add_module("other", second)
    states = []
    for proj in (first, second):
        states.append(_attach_cpu_state(proj.base_layer))
    from unsloth.models.float8_training import _fp8_lora_owner

    _fp8_lora_owner(model).__dict__["_unsloth_fp8_lora_bases"] = (
        first.base_layer,
        second.base_layer,
    )
    return model, (first.base_layer, second.base_layer), states


def test_generic_merge_brings_one_master_at_a_time_to_the_gpu(cpu_dequant, tmp_path, monkeypatch):
    """save_pretrained_merged / push_to_hub_merged / GGUF onto the live 4-bit base (unsloth_zoo's dequant merge
    base): zoo decodes one layer at a time, and only that layer's master is on the GPU while it does."""
    import unsloth_zoo.saving_utils as zoo_saving

    from unsloth import save

    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    model, bases, states = _two_converted_layers(monkeypatch)
    hosts = [base.weight.data for base in bases]
    seen = []

    def reader(module):
        seen.append(
            tuple(base.weight.data_ptr() != host.data_ptr() for base, host in zip(bases, hosts))
        )
        return "decoded"

    monkeypatch.setattr(zoo_saving, "dequantize_module_weight", reader)

    def merge(*args, **kwargs):
        seen.append(
            tuple(base.weight.data_ptr() != host.data_ptr() for base, host in zip(bases, hosts))
        )
        for base in bases:
            assert zoo_saving.dequantize_module_weight(base) == "decoded"
        raise RuntimeError("stop after the merge call")

    monkeypatch.setattr(zoo_saving, "merge_and_overwrite_lora", merge)
    with pytest.raises(RuntimeError, match = "stop after the merge call"):
        save.unsloth_generic_save(
            model, None, str(tmp_path / "out"), save_method = "merged_16bit", push_to_hub = False
        )
    # (is each layer's master on the GPU): none outside a read, only the layer being read inside one.
    assert seen == [(False, False), (True, False), (False, True)]
    # Back in host RAM in the same host tensors, still attached, and zoo's reader is its own again.
    for base, host, state in zip(bases, hosts, states):
        assert (
            base.weight.data_ptr() == host.data_ptr()
            and base.__dict__["_unsloth_fp8_lora"] is state
        )
        assert state._key == state._weight_key(base.weight)
    assert zoo_saving.dequantize_module_weight is reader


def test_masters_resident_without_a_zoo_reader_round_trip(cpu_dequant, monkeypatch):
    import unsloth_zoo.saving_utils as zoo_saving

    from unsloth.models.float8_training import int8_nf4_masters_resident

    monkeypatch.delattr(zoo_saving, "dequantize_module_weight", raising = False)
    model, bases, states = _two_converted_layers(monkeypatch)
    hosts = [base.weight.data for base in bases]
    with int8_nf4_masters_resident(model):
        assert all(base.weight.data_ptr() != host.data_ptr() for base, host in zip(bases, hosts))
    assert all(base.weight.data_ptr() == host.data_ptr() for base, host in zip(bases, hosts))
    W, W_quant, *_ = kutils.get_lora_parameters_bias(model.base_model.model.proj)
    assert W is states[0].proxy and W_quant is states[0]


def test_cleanup_puts_every_master_back_and_keeps_the_exports_error(cpu_dequant, monkeypatch):
    import unsloth_zoo.saving_utils as zoo_saving

    from unsloth.models.float8_training import int8_nf4_masters_resident

    monkeypatch.delattr(zoo_saving, "dequantize_module_weight", raising = False)
    model, bases, states = _two_converted_layers(monkeypatch)
    hosts = [base.weight.data for base in bases]
    # The last layer's cleanup fails first (cleanup runs in reverse).
    broken = states[1]

    def key(weight):
        raise MemoryError("host allocation failed")

    broken.__dict__["_weight_key"] = key
    with pytest.raises(RuntimeError, match = "export failed") as raised:
        with int8_nf4_masters_resident(model):
            raise RuntimeError("export failed")
    assert [b.weight.data_ptr() for b in bases] == [h.data_ptr() for h in hosts]
    notes = getattr(raised.value, "__notes__", [])
    assert not hasattr(raised.value, "add_note") or any(
        "host allocation failed" in n for n in notes
    )
    # Without an export error the cleanup error surfaces.
    with pytest.raises(MemoryError):
        with int8_nf4_masters_resident(model):
            pass
    assert bases[0].weight.data_ptr() == hosts[0].data_ptr()


def test_a_merge_and_unload_inside_keeps_its_merged_weight(cpu_dequant, monkeypatch):
    import unsloth_zoo.saving_utils as zoo_saving

    from unsloth.models.float8_training import int8_nf4_masters_resident

    monkeypatch.delattr(zoo_saving, "dequantize_module_weight", raising = False)
    model, bases, states = _two_converted_layers(monkeypatch)
    hosts = [base.weight.data for base in bases]
    with int8_nf4_masters_resident(model):
        bases[0].__dict__.pop("_unsloth_fp8_lora")  # what merge_and_unload's detach leaves
        merged = bases[0].weight.data_ptr()
    assert bases[0].weight.data_ptr() == merged != hosts[0].data_ptr()
    assert bases[1].weight.data_ptr() == hosts[1].data_ptr()


def test_master_read_never_detaches_the_int8_state(cpu_dequant, monkeypatch):
    """A forward running beside a legacy merge still finds the state (it calls state.refresh)."""
    _, proj = _qlora_proj()
    state = _attach_cpu_state(proj.base_layer)
    packed_base = kutils._packed_base
    seen = []

    def watch(base_layer):
        seen.append(base_layer.__dict__.get("_unsloth_fp8_lora") is state)
        return packed_base(base_layer)

    monkeypatch.setattr(kutils, "_packed_base", watch)
    W, W_quant, *_ = kutils.get_lora_master_parameters_bias(proj)
    assert seen and all(seen)
    assert W is proj.base_layer.weight and W_quant is proj.base_layer.weight.quant_state


def test_generic_merge_from_the_16bit_checkpoint_leaves_masters_in_host_ram(
    cpu_dequant, tmp_path, monkeypatch
):
    import unsloth_zoo.saving_utils as zoo_saving

    from unsloth import save

    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "original")
    model, proj = _qlora_proj()
    state = _attach_cpu_state(proj.base_layer, model)
    seen = []

    def merge(*args, **kwargs):
        seen.append(state.offloaded)
        raise RuntimeError("stop after the merge call")

    monkeypatch.setattr(zoo_saving, "merge_and_overwrite_lora", merge)
    monkeypatch.setattr(type(state), "restore", lambda self, module: pytest.fail("restored"))
    with pytest.raises(RuntimeError, match = "stop after the merge call"):
        save.unsloth_generic_save(
            model, None, str(tmp_path / "out"), save_method = "merged_16bit", push_to_hub = False
        )
    assert seen == [True]


def test_overlapping_exports_keep_the_lazy_reader_until_the_last_one_ends(monkeypatch):
    import unsloth_zoo.saving_utils as zoo_saving
    from unsloth.models import float8_training as f8t

    def reader(module, *args, **kwargs):
        return "decoded"

    monkeypatch.setattr(zoo_saving, "dequantize_module_weight", reader)
    first = f8t.int8_nf4_masters_resident(None)
    second = f8t.int8_nf4_masters_resident(None)
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    # The second export is still decoding: its layers must still go through the wrapper.
    assert getattr(zoo_saving.dequantize_module_weight, "_unsloth_lazy_master", False)
    second.__exit__(None, None, None)
    assert zoo_saving.dequantize_module_weight is reader
