# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CPU checks for the opt-in memory-efficient packed block route (UNSLOTH_PACKED_BLOCK_EFFICIENT)."""

import types

import pytest
import torch

from unsloth.utils import attention_dispatch as AD

KEY = (0, torch.float16, 64, 4, 2)


@pytest.fixture
def efficient_env(monkeypatch):
    monkeypatch.setattr(AD, "_PACKED_EFFICIENT_OK", {})
    monkeypatch.setattr(AD, "_PACKED_BLOCK_PREP", [None])
    monkeypatch.delenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", raising = False)
    return monkeypatch


def test_efficient_opt_in_is_read_on_every_call(efficient_env):
    # Off first: nothing is cached, so opting in later in the same process still probes.
    assert AD._packed_efficient_ok_eager(*KEY) is False
    assert KEY not in AD._PACKED_EFFICIENT_OK
    # A cached True verdict does not outlive the kill switch.
    AD._PACKED_EFFICIENT_OK[KEY] = True
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    assert AD._packed_efficient_ok_eager(*KEY) is True
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "0")
    assert AD._packed_efficient_ok_eager(*KEY) is False


def test_efficient_route_honours_a_disabled_mem_efficient_backend(efficient_env):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    AD._PACKED_EFFICIENT_OK[KEY] = True
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
        assert AD._packed_efficient_ok_eager(*KEY) is False
    assert AD._packed_efficient_ok_eager(*KEY) is True


def test_efficient_probe_does_not_cache_an_oom(efficient_env):
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    efficient_env.setattr(AD, "_EFFICIENT_OPS", object())

    def oom(*a, **k):
        raise torch.OutOfMemoryError("simulated")

    efficient_env.setattr(torch, "Generator", oom)
    assert AD._packed_efficient_ok_eager(*KEY) is False
    assert KEY not in AD._PACKED_EFFICIENT_OK


class _CudaLooking(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _layer():
    config = types.SimpleNamespace(num_attention_heads = 4, num_key_value_heads = 2)
    layer = torch.nn.Module()
    layer.self_attn = types.SimpleNamespace(config = config, head_dim = 16, attention_dropout = 0.0)
    return layer.train()


@pytest.mark.parametrize("total, compiled", [(1, False), (2, True)])
def test_one_token_rows_keep_the_stock_forward(efficient_env, total, compiled):
    """A 1-token row would get a max_seqlen 2 carrier, which the mem-efficient backward rejects
    (Invalid max_seqlen_k:2): it must keep the stock forward."""
    efficient_env.setattr(AD, "_packed_block_kernel", lambda layer, hidden: True)
    hidden = torch.zeros(1, total, 64, dtype = torch.float16).as_subclass(_CudaLooking)
    lengths = torch.tensor([total])
    out = AD.prepare_packed_block(_layer(), hidden, {"packed_seq_lengths": lengths})
    assert (out is not None) == compiled


def test_prepare_cache_rechecks_the_efficient_policy(efficient_env):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    verdicts = []

    def kernel(layer, hidden):
        verdicts.append(AD._packed_efficient_ok_eager(*KEY))
        return verdicts[-1]

    efficient_env.setattr(AD, "_packed_block_kernel", kernel)
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "1")
    AD._PACKED_EFFICIENT_OK[KEY] = True
    hidden = torch.zeros(1, 8, 64, dtype = torch.float16).as_subclass(_CudaLooking)
    lengths = torch.tensor([3, 5])
    layer = _layer()
    assert AD.prepare_packed_block(layer, hidden, {"packed_seq_lengths": lengths}) is not None
    # Same lengths tensor: a cache hit must not skip a changed policy.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
        assert AD.prepare_packed_block(layer, hidden, {"packed_seq_lengths": lengths}) is None
    efficient_env.setenv("UNSLOTH_PACKED_BLOCK_EFFICIENT", "0")
    assert AD.prepare_packed_block(layer, hidden, {"packed_seq_lengths": lengths}) is None
