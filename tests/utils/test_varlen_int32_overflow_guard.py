# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""flash-attn 2 varlen backward indexes dq_accum with int32 and faults at 2**31 elements."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.utils import attention_dispatch as ad


_MEASURED = [
    (16, 128, 1, 8129),
    (16, 96, 1, 10838),
    (16, 64, 1, 16257),
    (16, 128, 4, 7944),
]


@pytest.mark.parametrize("n_heads, head_dim, doc_len, last_ok", _MEASURED)
def test_guard_matches_the_measured_crash_threshold(n_heads, head_dim, doc_len, last_ok):
    """Predicted limit must sit within one document of the observed one, never above it."""

    def trips(n_docs):
        return ad._varlen_backward_overflows_int32(n_docs, n_docs * doc_len, n_heads, head_dim)

    assert not trips(last_ok // 2)
    assert not trips(last_ok - 2)
    assert trips(last_ok + 1)
    assert trips(last_ok * 2)


def test_head_dim_is_rounded_up_to_a_multiple_of_32():
    # head_dim 96 rounds to 96, not 128, which is why that case lands at 10838 not 8129.
    assert ad._varlen_backward_dq_accum_elements(1, 0, 1, 96) == 128 * 96
    assert ad._varlen_backward_dq_accum_elements(1, 0, 1, 100) == 128 * 128
    assert ad._varlen_backward_dq_accum_elements(1, 0, 1, 64) == 128 * 64


def test_empty_partition_never_trips():
    assert not ad._varlen_backward_overflows_int32(0, 0, 16, 128)


def _context(
    n_docs,
    total_q,
    requires_grad,
    n_heads = 16,
    head_dim = 128,
):
    lengths = torch.zeros(n_docs, dtype = torch.int32)
    return ad.AttentionContext(
        bsz = 1,
        q_len = total_q,
        kv_seq_len = total_q,
        n_heads = n_heads,
        head_dim = head_dim,
        requires_grad = requires_grad,
        seq_info = (lengths, torch.zeros(n_docs + 1, dtype = torch.int32), 1),
        attention_mask = None,
        causal_mask = None,
    )


def _run(
    monkeypatch,
    backend,
    n_docs,
    requires_grad,
    guard_disabled = False,
    softcap = None,
):
    """Drive run_attention with every real kernel stubbed, and report which branch it took."""
    taken = {}

    def _fake_xformers(*args, **kwargs):
        taken["backend"] = ad.XFORMERS
        return torch.zeros((1, 4, 16, 128))

    def _fake_flash_varlen(*args, **kwargs):
        taken["backend"] = ad.FLASH_VARLEN
        return torch.zeros_like(args[0])

    def _fake_sdpa(*args, **kwargs):
        taken["backend"] = ad.SDPA
        return torch.zeros((1, 16, 4, 128))

    monkeypatch.setattr(ad, "xformers_attention", _fake_xformers, raising = False)
    monkeypatch.setattr(ad, "flash_attn_varlen_func", _fake_flash_varlen, raising = False)
    monkeypatch.setattr(ad, "scaled_dot_product_attention", _fake_sdpa, raising = False)
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: object())
    monkeypatch.setattr(ad, "build_sdpa_packed_attention_mask", lambda *a, **k: None)
    monkeypatch.setattr(ad, "_VARLEN_INT32_GUARD_DISABLED", guard_disabled)
    monkeypatch.setattr(ad, "HAS_FLASH_ATTENTION", True)
    ad._VARLEN_INT32_WARNED[0] = False

    # Half precision: an fp32 model runs in SDPA whatever the backend.
    q = torch.zeros((1, 16, 4, 128), dtype = torch.bfloat16, requires_grad = requires_grad)
    kwargs = {"softcap": softcap} if softcap is not None else None
    config = ad.AttentionConfig(
        backend = backend,
        n_kv_heads = 16,
        n_groups = 1,
        flash_varlen_kwargs = kwargs,
        flash_dense_kwargs = kwargs,
    )
    ad.run_attention(config = config, context = _context(n_docs, 4, requires_grad), Q = q, K = q, V = q)
    return taken.get("backend")


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_VARLEN])
def test_oversized_partition_falls_back_to_sdpa(monkeypatch, backend):
    # Flash varlen normally splits the row first (test_varlen_int32_split.py); without the split it falls back too.
    monkeypatch.setattr(ad, "_VARLEN_INT32_SPLIT_DISABLED", True)
    assert _run(monkeypatch, backend, n_docs = 20000, requires_grad = True) == ad.SDPA


# 8129 documents at 16 heads / head_dim 128 is the last count that ran.
@pytest.mark.parametrize("backend", [ad.XFORMERS])
def test_softcapped_model_raises_instead_of_silently_dropping_the_softcap(monkeypatch, backend):
    """Softcapped models must raise, not fall back to SDPA, which has no softcap and gives wrong logits."""
    with pytest.raises(RuntimeError) as excinfo:
        _run(monkeypatch, backend, n_docs = 20000, requires_grad = True, softcap = 50.0)
    message = str(excinfo.value)
    assert "softcap=50.0" in message
    assert "Pack fewer documents per row" in message


def test_softcapped_flash_varlen_splits_instead_of_raising(monkeypatch):
    """Flash varlen runs whole-document groups under the limit (test_varlen_int32_split.py)."""
    assert (
        _run(monkeypatch, ad.FLASH_VARLEN, n_docs = 20000, requires_grad = True, softcap = 50.0)
        == ad.FLASH_VARLEN
    )


@pytest.mark.parametrize("backend", [ad.XFORMERS])
def test_softcap_of_none_or_zero_still_falls_back(monkeypatch, backend):
    """Only a real softcap blocks the fallback; every other model keeps the rescue."""
    assert _run(monkeypatch, backend, n_docs = 20000, requires_grad = True, softcap = 0.0) == ad.SDPA


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_VARLEN])
def test_softcapped_model_under_the_bound_is_untouched(monkeypatch, backend):
    """A softcapped model that does not overflow must keep its fast kernel, not raise."""
    assert _run(monkeypatch, backend, n_docs = 64, requires_grad = True, softcap = 50.0) == backend


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_VARLEN])
def test_padded_tail_segment_counts_toward_the_bound(monkeypatch, backend):
    # The tail is the 8128th segment, putting dq_accum at exactly 2**31 elements.
    from unsloth.utils import packing as packing_utils

    n_docs, total = 8127, 8192
    assert not ad._varlen_backward_overflows_int32(n_docs, total, 16, 128)
    assert ad._varlen_backward_overflows_int32(n_docs + 1, total, 16, 128)

    packing_utils.clear_packed_caches()
    taken = []
    monkeypatch.setattr(
        ad, "xformers_attention", lambda *a, **k: taken.append(ad.XFORMERS), raising = False
    )
    monkeypatch.setattr(
        ad, "flash_attn_varlen_func", lambda *a, **k: taken.append(ad.FLASH_VARLEN), raising = False
    )
    monkeypatch.setattr(
        ad,
        "scaled_dot_product_attention",
        lambda Q, *a, **k: taken.append(ad.SDPA) or torch.zeros_like(Q),
    )
    monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: object())
    monkeypatch.setattr(ad, "build_sdpa_packed_attention_mask", lambda *a, **k: None)
    monkeypatch.setattr(ad, "_VARLEN_INT32_GUARD_DISABLED", False)
    monkeypatch.setattr(ad, "_VARLEN_INT32_SPLIT_DISABLED", True)
    monkeypatch.setattr(ad, "HAS_FLASH_ATTENTION", True)
    ad._VARLEN_INT32_WARNED[0] = False

    context = _context(n_docs, total, True)
    context.seq_info = (
        torch.ones(n_docs, dtype = torch.int32),
        torch.arange(n_docs + 1, dtype = torch.int32),
        1,
    )
    q = torch.zeros((1, 16, total, 128), dtype = torch.bfloat16, requires_grad = True)
    config = ad.AttentionConfig(backend = backend, n_kv_heads = 16, n_groups = 1)
    ad.run_attention(config = config, context = context, Q = q, K = q, V = q)
    # Per segment SDPA (#12740): 8127 one-token docs and padded tail, two calls, never varlen.
    assert taken and set(taken) == {ad.SDPA}


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_VARLEN])
def test_normal_partition_keeps_the_fast_backend(monkeypatch, backend):
    assert _run(monkeypatch, backend, n_docs = 64, requires_grad = True) == backend


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_VARLEN])
def test_forward_only_is_never_downgraded(monkeypatch, backend):
    """Inference allocates no dq_accum and never faulted (20000 documents ran clean), so the
    guard must not cost generation anything."""
    assert _run(monkeypatch, backend, n_docs = 20000, requires_grad = False) == backend


@pytest.mark.parametrize("backend", [ad.XFORMERS, ad.FLASH_VARLEN])
def test_gradient_checkpointing_picks_the_same_backend_in_both_passes(monkeypatch, backend):
    """Forward and recompute must pick the same backend; tensor-only keys let them differ."""

    def go(grad_enabled):
        with torch.set_grad_enabled(grad_enabled):
            taken = {}

            def _fake_xformers(*a, **k):
                taken["b"] = ad.XFORMERS
                return torch.zeros((1, 4, 16, 128))

            def _fake_flash_varlen(*a, **k):
                taken["b"] = ad.FLASH_VARLEN
                return torch.zeros((4, 16, 128))

            def _fake_sdpa(*a, **k):
                taken["b"] = ad.SDPA
                return torch.zeros((1, 16, 4, 128))

            monkeypatch.setattr(ad, "xformers_attention", _fake_xformers, raising = False)
            monkeypatch.setattr(ad, "flash_attn_varlen_func", _fake_flash_varlen, raising = False)
            monkeypatch.setattr(ad, "scaled_dot_product_attention", _fake_sdpa, raising = False)
            monkeypatch.setattr(ad, "build_xformers_block_causal_mask", lambda *a, **k: object())
            monkeypatch.setattr(ad, "build_sdpa_packed_attention_mask", lambda *a, **k: None)
            monkeypatch.setattr(ad, "_VARLEN_INT32_GUARD_DISABLED", False)
            monkeypatch.setattr(ad, "_VARLEN_INT32_SPLIT_DISABLED", True)
            monkeypatch.setattr(ad, "HAS_FLASH_ATTENTION", True)
            ad._VARLEN_INT32_WARNED[0] = False
            q = torch.zeros((1, 16, 4, 128), dtype = torch.bfloat16)
            ctx = _context(20000, 4, requires_grad = True)
            ad.run_attention(
                config = ad.AttentionConfig(backend = backend, n_kv_heads = 16, n_groups = 1),
                context = ctx,
                Q = q,
                K = q,
                V = q,
            )
            return taken.get("b")

    assert go(False) == go(True) == ad.SDPA


def test_guard_can_be_disabled_by_env(monkeypatch):
    assert (
        _run(monkeypatch, ad.XFORMERS, n_docs = 20000, requires_grad = True, guard_disabled = True)
        == ad.XFORMERS
    )


def test_guard_warns_once_naming_the_cost(capsys):
    ad._VARLEN_INT32_WARNED[0] = False
    ad._warn_varlen_int32_overflow_once(ad.XFORMERS, 20000, 20000, 2**32)
    first = capsys.readouterr().out
    assert "illegal memory access" in first
    assert "SDPA" in first
    assert "20000 documents" in first
    ad._warn_varlen_int32_overflow_once(ad.XFORMERS, 20000, 20000, 2**32)
    assert capsys.readouterr().out == ""
