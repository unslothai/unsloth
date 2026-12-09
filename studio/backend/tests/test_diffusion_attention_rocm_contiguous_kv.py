# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm contiguous k/v wrapper (gfx1151 L2 rule, discrete RDNA byte floor). CPU tensors stand in for the card (table
key is None on CPU)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers.models.attention_dispatch import (  # noqa: E402
    AttentionBackendName,
    _AttentionBackendRegistry,
)

from core.inference import diffusion_attention as da  # noqa: E402

TARGET = SimpleNamespace(device = "cuda", torch_device = "cuda:0", ordinal = 0)


@pytest.fixture
def registry(monkeypatch):
    backends = _AttentionBackendRegistry._backends
    monkeypatch.setitem(
        backends, AttentionBackendName.NATIVE, backends[AttentionBackendName.NATIVE]
    )
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {})
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_BYTES", {}, raising = False)
    monkeypatch.delenv(da.ROCM_CONTIGUOUS_KV_ENV, raising = False)
    return backends


def _fake_card(
    monkeypatch,
    arch = "gfx1151",
    rocm = True,
    l2 = 2 * 1024 * 1024,
):
    monkeypatch.setattr(da, "_is_cuda_rocm", lambda target: rocm)
    monkeypatch.setattr(da, "_rocm_gfx_arch", lambda target: arch)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(L2_cache_size = l2)
    )


@pytest.mark.parametrize(
    "arch, rocm",
    [("gfx1200", True), ("gfx1030", True), ("gfx942", True), ("gfx1100", False), ("", False)],
)
def test_other_gpus_keep_the_stock_native_backend(registry, monkeypatch, arch, rocm):
    _fake_card(monkeypatch, arch = arch, rocm = rocm)
    native = registry[AttentionBackendName.NATIVE]
    assert da.install_rocm_contiguous_kv(TARGET) is False
    assert registry[AttentionBackendName.NATIVE] is native


def test_kill_switch(registry, monkeypatch):
    _fake_card(monkeypatch)
    monkeypatch.setenv(da.ROCM_CONTIGUOUS_KV_ENV, "0")
    native = registry[AttentionBackendName.NATIVE]
    assert da.install_rocm_contiguous_kv(TARGET) is False
    assert registry[AttentionBackendName.NATIVE] is native


def test_installs_once_on_gfx1151(registry, monkeypatch):
    _fake_card(monkeypatch)
    native = registry[AttentionBackendName.NATIVE]
    assert da.install_rocm_contiguous_kv(TARGET) is True
    wrapped = registry[AttentionBackendName.NATIVE]
    assert wrapped is not native and wrapped.__wrapped__ is native
    assert da.install_rocm_contiguous_kv(TARGET) is True
    assert registry[AttentionBackendName.NATIVE] is wrapped
    assert da._ROCM_CONTIGUOUS_KV_L2 == {0: 2 * 1024 * 1024}


def test_size_gate_matches_one_head_of_strided_kv_against_l2(monkeypatch):
    l2 = 1 << 16
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {None: l2})
    d = 32
    edge = l2 // (2 * d * 4)  # fp32 k + v of one head exactly fill L2
    at = torch.zeros(1, edge, 2, d)
    over = torch.zeros(1, edge + 1, 2, d)
    assert not da._rocm_contiguous_kv_wanted(at, at)
    assert da._rocm_contiguous_kv_wanted(over, over)
    dense = over.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    assert not da._rocm_contiguous_kv_wanted(dense, dense)
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {5: l2})
    assert not da._rocm_contiguous_kv_wanted(over, over)  # no L2 entry: not gfx1151


def test_wrapper_hands_sdpa_contiguous_kv_and_keeps_outputs(registry, monkeypatch):
    _fake_card(monkeypatch)
    da.install_rocm_contiguous_kv(TARGET)
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {None: 1 << 12})
    wrapped = registry[AttentionBackendName.NATIVE]
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(*args, **kwargs):
        seen.append((kwargs["key"].is_contiguous(), kwargs["value"].is_contiguous()))
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 64, 2, 16, generator = g) for _ in range(3))
    ref = wrapped.__wrapped__(q, k, v)
    assert seen.pop() == (False, False)
    assert torch.equal(wrapped(query = q, key = k, value = v), ref)
    assert seen.pop() == (True, True)
    assert torch.equal(wrapped(q, k, v), ref)  # positional, as Studio's dispatch guards call it
    assert seen.pop() == (True, True)
    small = (t[:, :8] for t in (q, k, v))
    wrapped(*small)
    assert seen.pop() == (False, False)


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1201"])
def test_discrete_rdna_installs_with_the_byte_floor(registry, monkeypatch, arch):
    _fake_card(monkeypatch, arch = arch)
    native = registry[AttentionBackendName.NATIVE]
    assert da.install_rocm_contiguous_kv(TARGET) is True
    assert registry[AttentionBackendName.NATIVE].__wrapped__ is native
    assert da._ROCM_CONTIGUOUS_KV_BYTES == {0: da.ROCM_CONTIGUOUS_KV_MIN_BYTES[arch]}
    assert da._ROCM_CONTIGUOUS_KV_L2 == {}  # the L2 rule stays gfx1151's


def test_discrete_rdna_kill_switch(registry, monkeypatch):
    _fake_card(monkeypatch, arch = "gfx1100")
    monkeypatch.setenv(da.ROCM_CONTIGUOUS_KV_ENV, "off")
    native = registry[AttentionBackendName.NATIVE]
    assert da.install_rocm_contiguous_kv(TARGET) is False
    assert registry[AttentionBackendName.NATIVE] is native
    assert da._ROCM_CONTIGUOUS_KV_BYTES == {}


def test_measured_floors():
    assert da.ROCM_CONTIGUOUS_KV_MIN_BYTES["gfx1100"] == (60 * 1024**2, 0)
    assert da.ROCM_CONTIGUOUS_KV_MIN_BYTES["gfx1201"] == (136 * 1024**2, 8 * 1024)
    assert "gfx1151" not in da.ROCM_CONTIGUOUS_KV_MIN_BYTES


def test_gfx1151_keeps_the_l2_rule(registry, monkeypatch):
    _fake_card(monkeypatch, arch = "gfx1151", l2 = 1 << 16)
    assert da.install_rocm_contiguous_kv(TARGET) is True
    assert da._ROCM_CONTIGUOUS_KV_BYTES == {}
    assert da._ROCM_CONTIGUOUS_KV_L2 == {0: 1 << 16}


def test_byte_gate_counts_k_plus_v_against_the_floor(monkeypatch):
    k = torch.zeros(1, 64, 2, 16)  # fp32 k or v: 8 KiB, k + v 16 KiB
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {})
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_BYTES", {None: (16 * 1024, 0)})
    assert da._rocm_contiguous_kv_wanted(k, k)
    assert not da._rocm_contiguous_kv_wanted(k[:, :63], k[:, :63])
    dense = k.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    assert not da._rocm_contiguous_kv_wanted(dense, dense)
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_BYTES", {5: (16 * 1024, 0)})
    assert not da._rocm_contiguous_kv_wanted(k, k)  # no entry for this card


@pytest.mark.parametrize(
    "heads, wanted", [(32, True), (64, True), (16, False), (24, False), (40, False), (48, False)]
)
def test_gfx1201_copies_only_power_of_two_strides_of_8_kib_and_up(monkeypatch, heads, wanted):
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {})
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_BYTES", {None: (1, 8 * 1024)})
    k = torch.zeros(1, 4, heads, 128, dtype = torch.bfloat16)  # token stride heads * 256 bytes
    assert da._rocm_contiguous_kv_wanted(k, k) is wanted


def test_gfx1201_floor_matches_the_measured_onset(monkeypatch):
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_L2", {})
    monkeypatch.setattr(
        da, "_ROCM_CONTIGUOUS_KV_BYTES", {None: da.ROCM_CONTIGUOUS_KV_MIN_BYTES["gfx1201"]}
    )
    below = torch.empty(
        1, 8192, 32, 128, dtype = torch.bfloat16, device = "meta"
    )  # 128 MiB k + v: no gain
    over = torch.empty(1, 9216, 32, 128, dtype = torch.bfloat16, device = "meta")  # 144 MiB: 1.7x
    assert not da._rocm_contiguous_kv_wanted(below, below)
    assert da._rocm_contiguous_kv_wanted(over, over)


def test_discrete_rdna_wrapper_copies_large_kv_only(registry, monkeypatch):
    _fake_card(monkeypatch, arch = "gfx1100")
    da.install_rocm_contiguous_kv(TARGET)
    monkeypatch.setattr(da, "_ROCM_CONTIGUOUS_KV_BYTES", {None: (2 * 64 * 2 * 16 * 4, 0)})
    wrapped = registry[AttentionBackendName.NATIVE]
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(*args, **kwargs):
        seen.append((kwargs["key"].is_contiguous(), kwargs["value"].is_contiguous()))
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 64, 2, 16, generator = g) for _ in range(3))
    ref = wrapped.__wrapped__(q, k, v)
    assert seen.pop() == (False, False)
    assert torch.equal(wrapped(q, k, v), ref)
    assert seen.pop() == (True, True)
    wrapped(*(t[:, :32] for t in (q, k, v)))
    assert seen.pop() == (False, False)
