# SPDX-License-Identifier: AGPL-3.0-only
from tests.python._kernel_utils_functions import load_function


def _load_function(name):
    namespace = {"getattr": getattr, "_FP8_WEIGHT_DTYPES": (), "_FSDP2_QLORA_PREPARED": True}
    return load_function(name, namespace)


class _Obj:
    pass


def _make_disabled_block_fp8_proj(block_size):
    weight = _Obj()
    weight.quant_state = _Obj()
    base_layer = _Obj()
    base_layer.weight = weight
    base_layer.quant_method = "fp8"
    base_layer.block_size = block_size
    base_layer.bias = None
    proj = _Obj()
    proj.base_layer = base_layer
    proj.merged = True
    proj.disable_adapters = True
    return proj, weight.quant_state


def test_bias_variant_propagates_fp8_block_size_on_disabled_path():
    get_lora_parameters_bias = _load_function("get_lora_parameters_bias")

    proj, weight_scale = _make_disabled_block_fp8_proj([64, 128])
    get_lora_parameters_bias(proj)

    assert getattr(weight_scale, "block_size", [128, 128]) == [64, 128]


def _make_decompressed_merged_proj():
    weight = _Obj()
    weight.dtype = "bfloat16"
    base_layer = _Obj()
    base_layer.weight = weight
    base_layer.quant_method = "fp8"
    base_layer.block_size = [128, 128]
    base_layer.bias = None
    proj = _Obj()
    proj.base_layer = base_layer
    proj.merged = True
    proj.disable_adapters = True
    return proj


def test_bias_variant_keeps_none_quant_state_for_decompressed_layer():
    get_lora_parameters_bias = _load_function("get_lora_parameters_bias")

    W, W_quant = get_lora_parameters_bias(_make_decompressed_merged_proj())[:2]

    assert W_quant is None
    assert getattr(W, "block_size", None) == [128, 128]
