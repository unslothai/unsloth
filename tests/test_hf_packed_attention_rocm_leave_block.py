# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm varlen that disagrees with its fake kernel must leave the compiled block, not go dense."""

import os
import sys
import types

import pytest
import torch

import unsloth.utils.hf_packed_attention as hpa

# Each checkout tests its own tree, not an installed unsloth.
assert os.path.realpath(hpa.__file__).startswith(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))) + os.sep
), hpa.__file__


def _block_causal(lengths):
    total = sum(lengths)
    mask = torch.zeros(total, total, dtype = torch.bool)
    start = 0
    for n in lengths:
        mask[start : start + n, start : start + n] = torch.ones(n, n, dtype = torch.bool).tril()
        start += n
    return mask[None, None]


def _layer(n_heads = 4, head_dim = 16):
    config = types.SimpleNamespace(
        _attn_implementation = "sdpa", num_attention_heads = n_heads, num_key_value_heads = n_heads
    )
    attention = types.SimpleNamespace(config = config, head_dim = head_dim, num_key_value_groups = 1)
    return types.SimpleNamespace(self_attn = attention)


@pytest.fixture
def routes(monkeypatch):
    calls = {"dense": 0, "eager_wrapper": 0, "torch_varlen": 0}

    def dense(module, q, k, v, mask, **kwargs):
        calls["dense"] += 1
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask = mask)
        return out.transpose(1, 2), None

    def torch_varlen(q, k, v, cu_q, cu_k, max_q, max_k, scale, window_size, **kwargs):
        calls["torch_varlen"] += 1
        return q * scale

    monkeypatch.setattr(hpa, "_ORIG_SDPA", [dense])
    monkeypatch.delenv("UNSLOTH_HF_PACKED_VARLEN", raising = False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(hpa, "_torch_varlen", lambda device: torch_varlen)
    monkeypatch.setattr(hpa, "_hip_window_ok", lambda device, window: True)
    monkeypatch.setattr(hpa, "_sdpa_policy_requested", lambda *args: False)
    monkeypatch.setattr(hpa, "_sdpa_requested", lambda *args: False)
    monkeypatch.setattr(hpa, "_static_window", lambda *args: None)
    monkeypatch.setattr(hpa, "_leaves_block", lambda *args: False)
    monkeypatch.setattr(hpa, "_BLOCK_PREP", {})
    import unsloth.utils.flash_impl as flash_impl

    monkeypatch.setattr(flash_impl, "flash_impl_allows", lambda *args: True)
    real_eager = hpa._sdpa_packed_varlen_eager

    def eager_wrapper(*args, **kwargs):
        calls["eager_wrapper"] += 1
        return real_eager(*args, **kwargs)

    monkeypatch.setattr(hpa, "_sdpa_packed_varlen_eager", eager_wrapper)
    return calls


def _prepare(lengths, dtype = torch.bfloat16):
    mask, psl = _block_causal(lengths), torch.tensor(lengths, dtype = torch.int32)
    hidden = torch.randn(1, sum(lengths), 8, dtype = dtype)
    before = hpa.HF_PACKED_ATTENTION_STATS["compiled"]
    varlen = hpa.block_varlen_kwargs(
        _layer(), hidden, {"packed_seq_lengths": psl, "attention_mask": mask}
    )
    return varlen, hpa.HF_PACKED_ATTENTION_STATS["compiled"] - before, mask, psl


def test_rocm_fake_kernel_mismatch_leaves_the_block_for_eager_varlen(monkeypatch, routes):
    monkeypatch.setattr(torch.version, "hip", "7.13")
    monkeypatch.setattr(hpa, "_varlen_in_graph", lambda *args: False)
    lengths = [3, 5]
    varlen, compiled, mask, psl = _prepare(lengths)
    assert varlen == hpa._LEAVE_BLOCK
    assert compiled == 0
    module = types.SimpleNamespace(is_causal = True, num_key_value_groups = 1, training = True)
    torch._dynamo.reset()
    monkeypatch.setattr(hpa, "IN_COMPILED_BLOCK", [True])
    fn = torch.compile(
        lambda q: hpa._sdpa_packed_varlen(
            module, q, q, q, mask, packed_seq_lengths = psl, **{hpa.BLOCK_VARLEN_KWARG: varlen}
        )[0],
        backend = "eager",
    )
    fn(torch.randn(1, 4, sum(lengths), 16, dtype = torch.bfloat16))
    torch._dynamo.reset()
    assert routes["eager_wrapper"] == 1
    assert routes["torch_varlen"] == 1
    assert routes["dense"] == 0


@pytest.mark.parametrize(
    "hip, in_graph",
    [(None, False), (None, True), ("7.13", True)],
)
def test_other_builds_keep_the_in_graph_route(monkeypatch, routes, hip, in_graph):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(hpa, "_varlen_in_graph", lambda *args: in_graph)
    varlen, compiled, _, _ = _prepare([3, 5])
    assert isinstance(varlen, tuple)
    assert compiled == 1


def test_rocm_fp32_rows_keep_the_in_graph_route(monkeypatch, routes):
    monkeypatch.setattr(torch.version, "hip", "7.13")
    monkeypatch.setattr(hpa, "_varlen_in_graph", lambda *args: False)
    varlen, compiled, _, _ = _prepare([3, 5], dtype = torch.float32)
    assert isinstance(varlen, tuple)
    assert compiled == 1


def _keep(lengths, window):
    total = sum(lengths)
    rows = torch.arange(total)
    return _block_causal(lengths)[0, 0] & (rows[None, :] > rows[:, None] - (window or total))


@pytest.fixture
def tiled(monkeypatch, routes):
    """The kernel module with a CPU stand-in that reads the same key ranges; the card's check has passed."""
    kernels = types.ModuleType(hpa._LH_MODULE)
    calls = []

    def attention(q, k, v, lo, hi, scale):
        cols = torch.arange(q.shape[2])
        keep = (cols[None] >= lo[0][:, None]) & (cols[None] <= hi[0][:, None])
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask = keep, scale = scale)
        return out.transpose(1, 2)

    kernels.large_head_attention = attention
    monkeypatch.setitem(sys.modules, hpa._LH_MODULE, kernels)
    monkeypatch.setattr(torch.version, "hip", "7.14")
    monkeypatch.setattr(hpa, "_varlen_in_graph", lambda *args: False)
    monkeypatch.setattr(hpa, "_TILED_ROWS_MIN", 4)

    def ready(device_index, dtype, head_dim):
        calls.append(head_dim)
        return head_dim == 16

    monkeypatch.setattr(hpa, "_tiled_rows_eager", ready)
    monkeypatch.setattr(hpa, "_tiled_rows_probe", ready)
    return calls


@pytest.mark.parametrize("window", [None, 3])
def test_radeon_rows_stay_in_the_block_on_the_tiled_kernel(monkeypatch, routes, tiled, window):
    lengths = [3, 5, 1]
    monkeypatch.setattr(hpa, "_static_window", lambda *args: window)
    monkeypatch.setattr(hpa, "_mask_is_block_causal", lambda *args: True)
    monkeypatch.setattr(hpa, "_torch_varlen", lambda device: None)  # not needed for these rows
    varlen, compiled, mask, psl = _prepare(lengths)
    assert isinstance(varlen, tuple) and compiled == 1
    module = types.SimpleNamespace(is_causal = True, num_key_value_groups = 1, training = True)
    q = torch.randn(1, 4, sum(lengths), 16)
    want = torch.nn.functional.scaled_dot_product_attention(
        q, q, q, attn_mask = _keep(lengths, window)
    ).transpose(1, 2)
    torch._dynamo.reset()
    fn = torch.compile(
        lambda q: hpa._sdpa_packed_varlen(
            module, q, q, q, mask, packed_seq_lengths = psl, **{hpa.BLOCK_VARLEN_KWARG: varlen}
        )[0],
        backend = "eager",
        fullgraph = True,
    )
    assert torch.allclose(fn(q), want, atol = 1e-6)
    torch._dynamo.reset()
    # Outside a block the same rows take the same kernel.
    out = hpa._sdpa_packed_varlen(module, q, q, q, mask, packed_seq_lengths = psl)[0]
    assert torch.allclose(out, want, atol = 1e-6)
    assert routes == {"dense": 0, "eager_wrapper": 0, "torch_varlen": 0}


@pytest.mark.parametrize("arch, takes", [("gfx1201", True), ("gfx1151", True), ("gfx1100", False)])
def test_every_layer_of_a_chain_takes_the_tiled_kernel(monkeypatch, routes, tiled, arch, takes):
    """The real choice, compiled and not: full and sliding layers in turn, rows of several lengths."""
    from torch._dynamo.testing import CompileCounterWithBackend
    from unsloth.kernels import rocm_attention as ra

    calls = []

    @torch.library.custom_op("unsloth_test::tiled_calls", mutates_args = ())
    def count(x: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return x.clone()

    count.register_fake(torch.clone)
    kernels = sys.modules[hpa._LH_MODULE]
    attention = kernels.large_head_attention
    kernels.large_head_attention = lambda *args: count(attention(*args))
    props = types.SimpleNamespace(gcnArchName = arch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    monkeypatch.delenv(ra._ENV, raising = False)
    monkeypatch.setattr(ra, "_ARCH_OK", {})
    monkeypatch.setattr(ra, "_KERNELS", [kernels])
    monkeypatch.setattr(ra, "_self_check", lambda *args: True)
    ready = lambda index, dtype, head_dim: ra.packed_rows_ready(0, dtype, head_dim)
    monkeypatch.setattr(hpa, "_tiled_rows_eager", ready)
    monkeypatch.setattr(hpa, "_tiled_rows_probe", hpa._constant_probe(ready))
    monkeypatch.setattr(hpa, "_TILED_ROWS_MIN", 32)
    monkeypatch.setattr(hpa, "_torch_varlen", lambda device: None)
    monkeypatch.setattr(hpa, "_static_window", lambda module, *args: module.sliding_window)

    layers = [_layer(head_dim = 64) for _ in range(4)]
    for index, layer in enumerate(layers):
        vars(layer.self_attn).update(is_causal = True, sliding_window = (None, 7)[index % 2])
    counter = CompileCounterWithBackend("eager")

    def run(layer, q, mask, psl, varlen):
        kwargs = {"packed_seq_lengths": psl, hpa.BLOCK_VARLEN_KWARG: varlen}
        return hpa._sdpa_packed_varlen(layer.self_attn, q, q, q, mask, **kwargs)[0]

    torch._dynamo.reset()
    compiled = [
        torch.compile(lambda *args, layer = layer: run(layer, *args), backend = counter, dynamic = True)
        for layer in layers
    ]
    for lengths in ([33, 9, 5], [20, 21], [50, 3, 4, 7]):
        q = torch.randn(1, 4, sum(lengths), 64, dtype = torch.bfloat16)
        psl = torch.tensor(lengths, dtype = torch.int32)
        for layer, block in zip(layers, compiled):
            mask = _keep(lengths, layer.self_attn.sliding_window)[None, None]
            kwargs = {"packed_seq_lengths": psl, "attention_mask": mask}
            hidden = torch.empty(1, sum(lengths), 8, dtype = torch.bfloat16)
            varlen = hpa.block_varlen_kwargs(layer, hidden, kwargs)
            before = len(calls)
            outs = block(q, mask, psl, varlen), run(layer, q, mask, psl, None)
            assert len(calls) - before == (2 if takes else 0)
            want = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask = mask)
            for out in outs:
                assert torch.allclose(out, want.transpose(1, 2), atol = 0.05)
    # The dense stand-in counts its calls, which alone recompiles it.
    assert not takes or counter.frame_count <= len(layers)
    torch._dynamo.reset()


@pytest.mark.parametrize("change", ["short row", "head size", "dropout", "sdpa asked for"])
def test_other_radeon_rows_keep_their_route(monkeypatch, routes, tiled, change):
    layer = _layer(head_dim = 32 if change == "head size" else 16)
    if change == "short row":
        monkeypatch.setattr(hpa, "_TILED_ROWS_MIN", 32)
    if change == "dropout":
        layer.self_attn.attention_dropout, layer.self_attn.training = 0.1, True
    if change == "sdpa asked for":
        monkeypatch.setattr(hpa, "_sdpa_policy_requested", lambda *args: True)
    mask, psl = _block_causal([3, 5]), torch.tensor([3, 5], dtype = torch.int32)
    varlen = hpa.block_varlen_kwargs(
        layer,
        torch.randn(1, 8, 8, dtype = torch.bfloat16),
        {"packed_seq_lengths": psl, "attention_mask": mask},
    )
    assert varlen == (None if change in ("dropout", "sdpa asked for") else hpa._LEAVE_BLOCK)


def test_torchs_own_math_path_does_not_stop_the_tiled_kernels(monkeypatch):
    """torch takes math for head size 512 on Radeon; a caller who turns its fast kernels off still gets SDPA."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    monkeypatch.setattr(
        hpa, "_SDPA_MATH", [int(SDPBackend.MATH), lambda *a: (True, int(SDPBackend.MATH))]
    )
    shape = (torch.device("cpu"), torch.bfloat16, 512, 16, 4)
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]):
        assert hpa._sdpa_policy_requested(*shape)
        assert not hpa._sdpa_policy_requested(*shape, True)
    with sdpa_kernel(SDPBackend.MATH):
        assert hpa._sdpa_policy_requested(*shape, True)
