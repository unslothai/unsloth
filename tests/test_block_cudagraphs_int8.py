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
