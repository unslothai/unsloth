# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm: flex_attention training calls are padded to whole 128-token blocks, so rows share kernels."""

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._utils as u


_OWN_KERNEL = u._earns_own_kernel


class _Module(torch.nn.Module):
    is_causal = True


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.13.99004", raising = False)
    monkeypatch.delenv(u._ROCM_WHOLE_BLOCK_ENV_VAR, raising = False)
    monkeypatch.setattr(u, "_rocm_short_rows_to_sdpa", lambda: False)
    monkeypatch.setattr(u, "_flex_tuned_bwd_device_ok", lambda: False)
    monkeypatch.setattr(u, "_flex_small_smem_device_ok", lambda: False)
    monkeypatch.setattr(u, "_flex_call_needs_backward", lambda *a: True)
    # Most tests look at the padding itself, so every length but a repeated one is padded.
    monkeypatch.setattr(u, "_earns_own_kernel", lambda lengths_seen, key: False)
    return monkeypatch


def _mask(kind, length):
    from torch.nn.attention.flex_attention import create_block_mask

    row = torch.arange(length)
    padding = {
        "right padded": torch.stack((row < length, row < length // 3)),
        "left padded": torch.stack((row >= 0, row >= length - length // 3)),
    }.get(kind)
    document = (row >= length // 2).long()

    def mask_mod(b, h, q, kv):
        mask = q >= kv
        if padding is not None:
            return mask & padding[b, kv]
        if kind == "packed":
            return mask & (document[q] == document[kv])
        if kind == "sliding":
            return mask & (q - kv < 40)
        return mask

    return create_block_mask(mask_mod, 2, None, length, length, device = "cpu")


def _inputs(length, head_dim = 256):
    torch.manual_seed(0)
    return [torch.randn(2, heads, length, head_dim) for heads in (4, 2, 2)]


def _recorder():
    calls = []

    def flex(
        module,
        query,
        key,
        value,
        attention_mask = None,
        scaling = None,
        **kwargs,
    ):
        calls.append((query.shape[2], attention_mask))
        return query.transpose(1, 2), query[..., 0]

    return u._wrap_flex_attention_forward(flex), calls


def _dense_attention(query, key, value, mask, scale):
    """Differentiable reference of flex_attention over a BlockMask (eager CPU flex has no backward)."""
    q_len, kv_len = mask.seq_lengths
    visible = u._dense_block_mask(mask, query.shape[0], q_len, kv_len, "cpu")
    visible = visible.expand(query.shape[0], 1, q_len, kv_len)
    listed = torch.zeros((query.shape[0], 1, q_len, kv_len), dtype = torch.bool)
    for counts, blocks, full in (
        (mask.kv_num_blocks, mask.kv_indices, False),
        (mask.full_kv_num_blocks, mask.full_kv_indices, True),
    ):
        counts, blocks = (t.expand(query.shape[0], *t.shape[1:]) for t in (counts, blocks))
        for b in range(query.shape[0]):
            for row in range(counts.shape[2]):
                for col in blocks[b, 0, row, : counts[b, 0, row]].tolist():
                    tile = (
                        b,
                        0,
                        slice(row * 128, row * 128 + 128),
                        slice(col * 128, col * 128 + 128),
                    )
                    listed[tile] = True if full else visible[tile]
    repeat = query.shape[1] // key.shape[1]
    key, value = (t.repeat_interleave(repeat, dim = 1) for t in (key, value))
    score = (query @ key.transpose(-1, -2) * scale).masked_fill(~listed, float("-inf"))
    weights = torch.where(listed.any(-1, keepdim = True), score, 0.0).softmax(-1)
    return (weights * listed) @ value


@pytest.mark.parametrize("length", [129, 300, 383])
@pytest.mark.parametrize("kind", ["causal", "right padded", "left padded", "packed", "sliding"])
def test_padding_changes_neither_output_nor_gradients(rocm, kind, length):
    def flex(
        module,
        query,
        key,
        value,
        attention_mask = None,
        scaling = None,
        **kwargs,
    ):
        lengths.append(query.shape[2])
        return _dense_attention(query, key, value, attention_mask, scaling).transpose(1, 2), None

    lengths, results = [], []
    wrapped = u._wrap_flex_attention_forward(flex)
    for forward in (flex, wrapped):
        inputs = [t.requires_grad_() for t in _inputs(length)]
        out = forward(_Module(), *inputs, _mask(kind, length), scaling = 0.05)[0]
        (out * torch.linspace(-1, 1, out.numel()).view_as(out)).sum().backward()
        results.append([out.detach()] + [t.grad for t in inputs])
    assert lengths == [length, -(-length // 128) * 128]
    assert all(torch.isfinite(t).all() for t in results[0])
    for expected, got in zip(*results):
        torch.testing.assert_close(got, expected, atol = 1e-5, rtol = 1e-4)


@pytest.mark.parametrize("kind", ["right padded", "packed"])
def test_real_flex_accepts_the_padded_mask(rocm, kind):
    from torch.nn.attention.flex_attention import flex_attention

    def flex(
        module,
        query,
        key,
        value,
        attention_mask = None,
        scaling = None,
        **kwargs,
    ):
        out = flex_attention(
            query, key, value, block_mask = attention_mask, scale = scaling, enable_gqa = True
        )
        return out.transpose(1, 2), None

    wrapped = u._wrap_flex_attention_forward(flex)
    q, k, v = _inputs(300)
    expected = flex(None, q, k, v, _mask(kind, 300), 0.05)[0]
    out = wrapped(_Module(), q, k, v, _mask(kind, 300), 0.05)[0]
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(out, expected, atol = 1e-5, rtol = 1e-4)


def test_lengths_of_one_block_count_reach_flex_with_equal_shapes(rocm):
    wrapped, calls = _recorder()
    for length in (513, 600, 640):
        q, k, v = _inputs(length)
        out, logsumexp = wrapped(_Module(), q, k, v, _mask("packed", length), scaling = 0.05)
        torch.testing.assert_close(out, q.transpose(1, 2))
        assert logsumexp.shape == (2, 4, length)
    assert [length for length, _ in calls] == [640] * 3
    assert {mask.seq_lengths for _, mask in calls} == {(640, 640)}
    assert len({tuple(mask.kv_indices.shape) for _, mask in calls}) == 1
    assert calls[0][1].mask_mod.__code__ is calls[1][1].mask_mod.__code__


def test_layers_share_one_padded_mask(rocm):
    wrapped, calls = _recorder()
    mask = _mask("sliding", 300)
    for _ in range(2):
        wrapped(_Module(), *_inputs(300), attention_mask = mask, scaling = 0.05)
    assert calls[0][1] is calls[1][1] is not mask
    assert mask.seq_lengths == (300, 300)


def _train(
    wrapped,
    calls,
    lengths,
    layers = 2,
    copied = False,
):
    """The length flex got in each step, with a fresh mask per step as the model builds it."""
    reached = []
    for length in lengths:
        mask, start = _mask("sliding", length), len(calls)
        for _ in range(layers):
            layer_mask = (
                mask.to("cpu") if copied else mask
            )  # accelerate copies it before each layer
            wrapped(_Module(), *_inputs(length, 129), layer_mask, scaling = 0.05)
        assert len({got for got, _ in calls[start:]}) == 1, "the layers of one step disagree"
        reached.append(calls[-1][0])
    return reached


@pytest.fixture
def counting(rocm):
    rocm.setattr(u, "_earns_own_kernel", _OWN_KERNEL)
    rocm.setattr(u, "_ROCM_OWN_KERNEL_MASKS", 6)
    rocm.setattr(u, "_ROCM_FREQUENT_MASKS", 2)
    rocm.setattr(u, "_ROCM_FREQUENT_SHARE", 1 / 4)


def test_one_repeated_length_is_never_padded(counting):
    assert _train(*_recorder(), [300] * 8) == [300] * 8


@pytest.mark.parametrize("copied", [False, True], ids = ["one GPU", "split over GPUs"])
def test_a_frequent_length_gets_its_own_kernel_soon(counting, copied):
    wrapped, calls = _recorder()
    reached = _train(wrapped, calls, [300, 310, 310, 310, 310], layers = 3, copied = copied)
    assert reached == [300, 384, 384, 310, 310]
    assert len({id(mask) for length, mask in calls if length == 384}) == 2, "one mask per step"


def test_the_padded_mask_is_freed_with_its_step(rocm):
    import gc
    import weakref

    wrapped, calls = _recorder()
    mask = _mask("causal", 300)
    gc.disable()
    try:
        wrapped(_Module(), *_inputs(300), mask, scaling = 0.05)
        padded = weakref.ref(calls.pop()[1])
        assert padded() is not None
        del mask
        assert padded() is None
    finally:
        gc.enable()


def test_a_rare_length_stays_padded_until_it_returned_often(counting):
    others = list(range(130, 160))
    lengths = [300] + others + [310] * 8
    assert _train(*_recorder(), lengths, layers = 1) == [300] + [256] * 30 + [384] * 6 + [310] * 2


def test_other_calls_keep_their_length(rocm):
    wrapped, calls = _recorder()
    wrapped(_Module(), *_inputs(256), _mask("sliding", 256), scaling = 0.05)  # whole blocks already
    wrapped(_Module(), *_inputs(300, 64), _mask("sliding", 300), scaling = 0.05)
    wrapped(_Module(), *_inputs(300), _mask("sliding", 300), softcap = 30.0)
    rocm.setattr(u, "_ROCM_WHOLE_BLOCK_MAX_MASK_BYTES", 2 * 384 * 384 - 1)
    wrapped(_Module(), *_inputs(300), _mask("sliding", 300), scaling = 0.05)
    rocm.setattr(u, "_ROCM_WHOLE_BLOCK_MAX_MASK_BYTES", 2 * 384 * 384)
    rocm.setattr(u, "_flex_call_needs_backward", lambda *a: False)
    wrapped(_Module(), *_inputs(300), _mask("sliding", 300), scaling = 0.05)
    assert [length for length, _ in calls] == [256, 300, 300, 300, 300]


@pytest.mark.parametrize("case", ["nvidia", "switched off"])
def test_nothing_is_padded_elsewhere(rocm, case):
    if case == "nvidia":
        rocm.setattr(torch.version, "hip", None, raising = False)
    else:
        rocm.setenv(u._ROCM_WHOLE_BLOCK_ENV_VAR, "0")
    wrapped, calls = _recorder()
    wrapped(_Module(), *_inputs(300), _mask("sliding", 300), scaling = 0.05)
    assert calls[0][0] == 300
