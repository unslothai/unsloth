# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torch 2.16's Dynamo cannot hash torchao's TorchAODType (its metaclass overrides __getattribute__), a key of the
dtype tables every fake quantizer reads: each QAT layer broke its compiled graph."""

import copy

import pytest
import torch

pytest.importorskip("torchao")
pytest.importorskip("unsloth_zoo")

from torchao.quantization.quant_primitives import _DTYPE_TO_BIT_WIDTH, TorchAODType

from unsloth.models import _qat_fp8_ste as ste
from unsloth.models._utils import _prepare_model_for_qat

TORCH_216 = tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 16)


@pytest.mark.parametrize("scheme", ["int4", "int8"])
def test_qat_layer_trains_in_one_graph(scheme):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 256, bias = False))
    try:
        _prepare_model_for_qat(model, scheme)
    except (ImportError, ValueError) as error:
        pytest.skip(f"{scheme}: {error}")
    eager, x = copy.deepcopy(model), torch.randn(2, 256)
    torch._dynamo.reset()
    compiled = torch.compile(model, backend = "aot_eager", fullgraph = True)
    for m in (compiled, eager):
        m(x).square().sum().backward()
    assert model[0].weight.grad.abs().sum() > 0
    torch.testing.assert_close(model[0].weight.grad, eager[0].weight.grad)


def test_only_the_warning_goes_away():
    changed = "__getattribute__" in type(TorchAODType).__dict__
    first = ste.keep_qat_dtype_tables_traceable()
    assert first == (TORCH_216 and changed)
    assert ste.keep_qat_dtype_tables_traceable() is False  # idempotent
    assert _DTYPE_TO_BIT_WIDTH[TorchAODType.INT4] == 4
    assert TorchAODType["INT4"] is TorchAODType.INT4 and len(list(TorchAODType)) == 7
