# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A dequantizing FP8 load (CPU, or a GPU below sm_89) runs fused MoE experts through a converter chain whose
Fp8Dequantize keys its output by source pattern and passes unscaled tensors through in the checkpoint dtype.
A float32 load of a checkpoint with bf16 expert stacks kept them bf16 (mixed-dtype model; its own save then
reloaded as float32 and the logits moved by 2.5e-4). The cast must reach those tensors too."""

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_import_fixes():
    # By path: importing the unsloth package needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        "unsloth_import_fixes_fp8_chain_under_test", _REPO_ROOT / "unsloth" / "import_fixes.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import_fixes = _load_import_fixes()


class _Experts(torch.nn.Module):
    def __init__(self, dtype = torch.float32):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.zeros(2, 8, 4, dtype = dtype))
        self.norm = torch.nn.Parameter(torch.zeros(4))


def _op(outputs):
    class Op:
        def convert(self, input_dict, **kwargs):
            return {k: list(v) if isinstance(v, list) else v for k, v in outputs.items()}

    import_fixes._cast_fp8_dequantize_to_model_dtype(Op)
    return Op()


def test_chain_output_keyed_by_source_pattern_takes_the_layer_dtype():
    stack = [torch.randn(4, 4, dtype = torch.bfloat16) for _ in range(2)]
    out = _op({"experts.*.gate_proj.weight": stack}).convert(
        {}, full_layer_name = "gate_up_proj", model = _Experts()
    )
    got = out["experts.*.gate_proj.weight"]
    assert isinstance(got, list) and len(got) == 2
    assert all(t.dtype == torch.float32 for t in got)
    assert all(torch.equal(a.float(), b) for a, b in zip(stack, got))


def test_named_output_keeps_every_list_element():
    out = _op(
        {"norm": [torch.ones(4, dtype = torch.bfloat16), torch.ones(4, dtype = torch.bfloat16)]}
    ).convert({}, model = _Experts())
    assert [t.dtype for t in out["norm"]] == [torch.float32, torch.float32]


def test_one_byte_layer_dtype_is_not_a_cast_target():
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        pytest.skip("no float8 dtype")
    stack = [torch.randn(4, 4, dtype = torch.bfloat16)]
    out = _op({"experts.*.gate_proj.weight": stack}).convert(
        {}, full_layer_name = "gate_up_proj", model = _Experts(fp8)
    )
    assert out["experts.*.gate_proj.weight"][0].dtype == torch.bfloat16


def test_transformers_fp8_dequantize_chain():
    fp8_integration = pytest.importorskip("transformers.integrations.finegrained_fp8")
    op_cls = getattr(fp8_integration, "Fp8Dequantize", None)
    if (
        op_cls is None
        or not hasattr(op_cls, "_dequantize_one")
        or not hasattr(torch, "float8_e4m3fn")
    ):
        pytest.skip("transformers without the chained Fp8Dequantize")

    class Dequantize(op_cls):
        pass

    import_fixes._cast_fp8_dequantize_to_model_dtype(Dequantize)
    op = Dequantize(hf_quantizer = None)
    plain = [torch.randn(8, 4, dtype = torch.bfloat16) for _ in range(2)]
    scaled = [torch.randn(8, 4).to(torch.float8_e4m3fn) for _ in range(2)]
    scales = [torch.ones(1, 1) for _ in range(2)]
    out = op.convert(
        {
            "experts.*.up_proj.weight": plain,
            "experts.*.gate_proj.weight": scaled,
            "experts.*.gate_proj.weight_scale_inv": scales,
        },
        full_layer_name = "gate_up_proj",
        model = _Experts(),
    )
    assert [t.dtype for t in out["experts.*.up_proj.weight"]] == [torch.float32] * 2
    assert [t.dtype for t in out["experts.*.gate_proj.weight"]] == [torch.float32] * 2
    assert torch.equal(out["experts.*.up_proj.weight"][0], plain[0].float())
