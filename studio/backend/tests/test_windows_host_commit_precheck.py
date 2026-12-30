# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import re
import sys

import pytest

from core.inference import diffusion_memory
import core.inference.llama_cpp as llama_cpp_module
from core.inference.llama_cpp import LlamaCppBackend

_REAL_COMMIT_READER = llama_cpp_module._windows_host_commit_headroom_mib

_GB = 1024**3
_MIB = 1024
_message = LlamaCppBackend._windows_host_commit_refusal_message

_CARD = [(0, 30 * _MIB)]


def _backend(
    model_gb = 70.0,
    kv_gb = 8.0,
    context_length = 262144,
    seen = None,
):
    backend = object.__new__(LlamaCppBackend)
    swa = backend._seen_swa_full = []
    backend._gguf_read_bytes = lambda _path: int(model_gb * _GB)
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend.probe_server_capabilities = lambda *a, **k: {}

    def kv(
        n_ctx,
        cache_type = None,
        **kwargs,
    ):
        if seen is not None:
            seen.append((n_ctx, cache_type, kwargs.get("n_parallel")))
        swa.append(kwargs.get("swa_full"))
        backend._seen_shape = kwargs
        return int(kv_gb * _GB) if n_ctx else 0

    backend._estimate_kv_cache_bytes = kv
    backend._context_length = context_length
    backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 0)
    return backend


def _cmd(*extra):
    return ["llama-server", "-m", "model.gguf", "-c", "262144", *extra]


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")


class TestMessage:
    def test_fits_under_both_limits(self):
        assert _message(10 * _GB, 64 * _MIB, 40 * _MIB) is None

    def test_commit_headroom_is_the_binding_limit(self):
        msg = _message(40 * _GB, 64 * _MIB, 20 * _MIB)
        assert msg is not None
        assert "commit" in msg and "40 GB" in msg and "18 GB" in msg
        assert "smaller or more quantized GGUF" in msg and "shorter context" in msg

    def test_available_ram_is_the_binding_limit(self):
        msg = _message(40 * _GB, 20 * _MIB, 64 * _MIB)
        assert msg is not None and "system RAM" in msg

    def test_unknown_readings_never_refuse(self):
        assert _message(400 * _GB, None, None) is None

    def test_nothing_private_never_refuses(self):
        assert _message(0, 1, 1) is None

    def test_boundary_keeps_the_headroom(self):
        assert _message(18 * _GB, 64 * _MIB, 20 * _MIB) is None
        assert _message(19 * _GB, 64 * _MIB, 20 * _MIB) is not None


class TestPreLaunch:
    @pytest.fixture(autouse = True)
    def _discrete_cards_only(self, monkeypatch):
        """The cards are mocked, so live probes must not claim the host's real integrated or unified GPU."""
        monkeypatch.setattr(
            LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set())
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
        )

    def test_unmapped_spill_past_commit_headroom_is_refused(self, windows):
        msg = _backend()._windows_host_commit_refusal(
            _cmd("--no-mmap", "--n-cpu-moe", "40"),
            _CARD,
            {},
            avail_mib = 96 * _MIB,
            commit_headroom_mib = 24 * _MIB,
        )
        assert msg is not None and "commit" in msg

    def test_same_load_with_more_commit_goes_ahead(self, windows):
        assert (
            _backend()._windows_host_commit_refusal(
                _cmd("--no-mmap", "--n-cpu-moe", "40"),
                _CARD,
                {},
                avail_mib = 96 * _MIB,
                commit_headroom_mib = 80 * _MIB,
            )
            is None
        )

    def test_fake_commit_headroom_is_read_when_not_passed(self, windows, monkeypatch):
        monkeypatch.setattr(diffusion_memory, "_windows_commit_headroom_mib", lambda: 8 * _MIB)
        # conftest stubs the module-level reader, so restore the real one.
        monkeypatch.setattr(
            llama_cpp_module, "_windows_host_commit_headroom_mib", _REAL_COMMIT_READER
        )
        msg = _backend()._windows_host_commit_refusal(
            _cmd("--no-mmap"), _CARD, {}, avail_mib = 96 * _MIB
        )
        assert msg is not None and "commit" in msg

    def test_mapped_spill_charges_no_commit(self, windows):
        assert (
            _backend(kv_gb = 0)._windows_host_commit_refusal(
                _cmd(), _CARD, {}, avail_mib = 4 * _MIB, commit_headroom_mib = 4 * _MIB
            )
            is None
        )

    def test_host_kv_counts_even_when_weights_are_mapped(self, windows):
        msg = _backend(kv_gb = 24)._windows_host_commit_refusal(
            _cmd("--no-kv-offload"),
            _CARD,
            {},
            avail_mib = 96 * _MIB,
            commit_headroom_mib = 16 * _MIB,
        )
        assert msg is not None

    def test_layer_split_puts_its_share_of_kv_on_the_host(self, windows):
        # 40 of 70 GB spill, so about 18 GB of the 32 GB cache sits in host RAM.
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 16 * _MIB)
        assert _backend(kv_gb = 32)._windows_host_commit_refusal(_cmd(), _CARD, {}, **kwargs)
        assert (
            _backend(kv_gb = 32)._windows_host_commit_refusal(
                _cmd("--n-cpu-moe", "40"), _CARD, {}, **kwargs
            )
            is None
        )

    def test_lazy_tables_neither_spill_nor_pull_kv_to_the_host(self, windows):
        # 100 GB of the 120 GB file is lazy-mapped tables, leaving 20 GB resident.
        backend = _backend(model_gb = 120, kv_gb = 32)
        backend._lazy_read_host_bytes = lambda *a, **k: 100 * _GB
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 8 * _MIB)
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), _CARD, {}, **kwargs) is None
        backend._lazy_read_host_bytes = lambda *a, **k: 0
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), _CARD, {}, **kwargs)

    @pytest.mark.parametrize(
        "env",
        [
            {"LLAMA_ARG_CPU_MOE": "1"},
            {"LLAMA_ARG_N_CPU_MOE": "40"},
            {"LLAMA_ARG_OVERRIDE_TENSOR": "exps=CPU"},
        ],
    )
    def test_expert_placement_from_the_environment_counts_too(self, windows, env):
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 16 * _MIB)
        assert _backend(kv_gb = 32)._windows_host_commit_refusal(_cmd(), _CARD, env, **kwargs) is None

    def test_kv_settings_come_from_argv_then_the_environment(self, windows):
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 96 * _MIB)
        env = {
            "LLAMA_ARG_CTX_SIZE": "32768",
            "LLAMA_ARG_CACHE_TYPE_K": "q8_0",
            "LLAMA_ARG_CACHE_TYPE_V": "q8_0",
            "LLAMA_ARG_N_PARALLEL": "4",
        }
        seen = []
        base = ["llama-server", "-m", "model.gguf", "--no-kv-offload"]
        _backend(seen = seen)._windows_host_commit_refusal(base, _CARD, env, **kwargs)
        assert seen[-1] == (32768, "q8_0", 4)
        _backend(seen = seen)._windows_host_commit_refusal(
            [*base, "-c", "8192", "-ctk", "f16", "-np", "2"], _CARD, env, **kwargs
        )
        assert seen[-2:] == [(8192, "f16", 2), (8192, "q8_0", 2)]

    def test_k_and_v_are_priced_at_their_own_types(self, windows):
        backend = _backend()
        backend._kv_lora_rank = None
        per_axis = {"f16": 32 * _GB, "q4_0": 9 * _GB}
        backend._estimate_kv_cache_bytes = lambda n_ctx, cache_type = None, **k: per_axis[cache_type]
        cmd = ["llama-server", "-m", "model.gguf", "--no-kv-offload", "-c", "8192", "-ctk", "q4_0"]
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 26 * _MIB)
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None
        cmd_f16 = ["llama-server", "-m", "model.gguf", "--no-kv-offload", "-c", "8192"]
        assert backend._windows_host_commit_refusal(cmd_f16, _CARD, {}, **kwargs)
        # MLA caches K only, so V's type does not enter.
        backend._kv_lora_rank = 512
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None

    @pytest.mark.parametrize(
        "extra, env",
        [
            (("-ngl", "1"), {}),
            (("--n-gpu-layers", "0"), {}),
            ((), {"LLAMA_ARG_N_GPU_LAYERS": "1"}),
        ],
    )
    def test_a_hand_set_layer_count_caps_the_vram_credit(self, windows, extra, env):
        backend = _backend(model_gb = 20, kv_gb = 0)
        backend._n_layers = 40
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 12 * _MIB)
        cmd = _cmd("--no-mmap", *extra)
        assert backend._windows_host_commit_refusal(cmd, _CARD, env, **kwargs)
        cmd = _cmd("--no-mmap", "-ngl", "-1")
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), _CARD, {}, **kwargs) is None

    def test_a_zero_expert_count_places_nothing_on_the_cpu(self, windows):
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 16 * _MIB)
        backend = _backend(kv_gb = 32)
        assert backend._windows_host_commit_refusal(_cmd("--n-cpu-moe", "0"), _CARD, {}, **kwargs)
        cmd = _cmd("--n-cpu-moe", "40")
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None

    def test_a_layer_count_keeps_host_kv_beside_experts_on_the_cpu(self, windows):
        backend = _backend(model_gb = 20, kv_gb = 32)
        backend._n_layers = 40
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 24 * _MIB)
        cmd = _cmd("--cpu-moe", "-ngl", "4")
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs)
        assert backend._windows_host_commit_refusal(_cmd("--cpu-moe"), _CARD, {}, **kwargs) is None

    def test_mixed_cache_types_follow_the_key_and_value_widths(self, windows):
        backend = _backend()
        backend._kv_lora_rank = None
        backend._kv_key_length, backend._kv_value_length = 192, 128
        per_axis = {"f16": 32 * _GB, "q4_0": 9 * _GB}
        backend._estimate_kv_cache_bytes = lambda n_ctx, cache_type = None, **k: per_axis[cache_type]
        cmd = ["llama-server", "-m", "model.gguf", "--no-kv-offload", "-c", "8", "-ctv", "q4_0"]
        # 0.6 * 32 + 0.4 * 9 = 22.8 GB: fits 26 GB of headroom, not 24.
        assert (
            backend._windows_host_commit_refusal(
                cmd, _CARD, {}, avail_mib = 96 * _MIB, commit_headroom_mib = 26 * _MIB
            )
            is None
        )
        assert backend._windows_host_commit_refusal(
            cmd, _CARD, {}, avail_mib = 96 * _MIB, commit_headroom_mib = 24 * _MIB
        )

    @pytest.mark.parametrize(
        "types, fits, refused",
        [
            # With the indexer at q8_0 this is 17.44 GB; averaging K and V would give 18.38 GB.
            (("-ctk", "q8_0"), 19.5, 19),
            # 19.31 GB with the indexer at f16; averaging would price 18.38 GB.
            (("-ctv", "q8_0"), 22, 21),
        ],
    )
    def test_mixed_cache_types_price_the_indexer_at_the_key_type(
        self, windows, types, fits, refused
    ):
        backend = _backend()
        backend._kv_lora_rank = None
        backend._kv_key_length, backend._kv_value_length = 256, 256
        attention = {"f16": 20 * _GB, "q8_0": int(10.625 * _GB)}
        indexer = {"f16": 4 * _GB, "q8_0": int(2.125 * _GB)}
        backend._estimate_kv_cache_bytes = (
            lambda n_ctx, cache_type = None, **k: attention[cache_type] + indexer[cache_type]
        )
        backend._indexer_kv_bytes = lambda n_ctx, cache_type_kv = None, **k: indexer[cache_type_kv]
        cmd = ["llama-server", "-m", "model.gguf", "--no-kv-offload", "-c", "8", *types]
        refusal = backend._windows_host_commit_refusal
        assert (
            refusal(cmd, _CARD, {}, avail_mib = 96 * _MIB, commit_headroom_mib = int(fits * _MIB))
            is None
        )
        assert refusal(cmd, _CARD, {}, avail_mib = 96 * _MIB, commit_headroom_mib = int(refused * _MIB))

    @pytest.mark.parametrize(
        "extra, env, want",
        [((), {}, False), (("--swa-full",), {}, True), ((), {"LLAMA_ARG_SWA_FULL": "1"}, True)],
    )
    def test_full_swa_reaches_the_kv_estimate(self, windows, extra, env, want):
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 96 * _MIB)
        backend = _backend()
        cmd = _cmd("--no-kv-offload", *extra)
        backend._windows_host_commit_refusal(cmd, _CARD, env, **kwargs)
        assert backend._seen_swa_full[-1] is want

    def test_cache_shape_reaches_the_kv_estimate(self, windows):
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 96 * _MIB)
        backend = _backend()
        extra = ("--no-kv-offload", "-ub", "256", "-b", "256", "--kv-unified", "-fa", "off")
        backend._windows_host_commit_refusal(_cmd(*extra), _CARD, {}, **kwargs)
        shape = backend._seen_shape
        assert shape["n_ubatch"] == 256
        assert shape["kv_unified"] is True and shape["flash_attn"] is False
        env = {"LLAMA_ARG_UBATCH": "128", "LLAMA_ARG_FLASH_ATTN": "off"}
        backend._windows_host_commit_refusal(_cmd("--no-kv-offload"), _CARD, env, **kwargs)
        assert backend._seen_shape["n_ubatch"] == 128
        assert backend._seen_shape["flash_attn"] is False

    @pytest.mark.parametrize(
        "extra, env",
        [(("--cpu-moe",), {}), ((), {"LLAMA_ARG_CPU_MOE": "1"}), (("--n-cpu-moe", "40"), {})],
    )
    def test_cpu_pinned_experts_take_no_vram_credit(self, windows, extra, env):
        backend = _backend(model_gb = 20, kv_gb = 0)
        backend._n_layers = 40
        backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 16 * _GB)
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 8 * _MIB)
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap", *extra), _CARD, env, **kwargs)
        assert backend._windows_host_commit_refusal(_cmd(*extra), _CARD, env, **kwargs) is None

    def test_cpu_experts_and_a_layer_count_take_their_union(self, windows):
        # The 32 GB of pinned experts plus half of the other 8 GB stay on the CPU.
        backend = _backend(model_gb = 40, kv_gb = 0)
        backend._n_layers = 40
        backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 32 * _GB)
        cmd = _cmd("--no-mmap", "--cpu-moe", "-ngl", "20")
        kwargs = dict(avail_mib = 96 * _MIB)
        assert backend._windows_host_commit_refusal(
            cmd, _CARD, {}, commit_headroom_mib = 37 * _MIB, **kwargs
        )
        assert (
            backend._windows_host_commit_refusal(
                cmd, _CARD, {}, commit_headroom_mib = 39 * _MIB, **kwargs
            )
            is None
        )

    def test_pinned_experts_in_cpu_layers_are_not_counted_twice(self, windows):
        # The pinned experts are already in the CPU half, so the CPU keeps 20 GB, not 28.
        backend = _backend(model_gb = 40, kv_gb = 0)
        backend._n_layers = 40
        backend._gguf_tensor_scan = lambda _path: ("qwen3moe", {}, 32 * _GB)
        cmd = _cmd("--no-mmap", "-ngl", "20", "--n-cpu-moe", "20")
        kwargs = dict(avail_mib = 96 * _MIB)
        assert (
            backend._windows_host_commit_refusal(
                cmd, _CARD, {}, commit_headroom_mib = 23 * _MIB, **kwargs
            )
            is None
        )
        assert backend._windows_host_commit_refusal(
            cmd, _CARD, {}, commit_headroom_mib = 21 * _MIB, **kwargs
        )

    @pytest.mark.parametrize(
        "pagefile, refused",
        [(None, True), (("system", 0), True), (("system", 12 * _MIB), False)],
    )
    def test_page_file_growth_counts_as_free_commit(self, windows, monkeypatch, pagefile, refused):
        state = pagefile and llama_cpp_module._WindowsPagefile(*pagefile)
        monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: state)
        monkeypatch.setattr(
            llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 30 * _MIB
        )
        msg = _backend(kv_gb = 0)._windows_host_commit_refusal(
            _cmd("--no-mmap"), _CARD, {}, avail_mib = 96 * _MIB
        )
        assert bool(msg) is refused

    def test_page_file_growth_does_not_raise_the_ram_limit(self, windows, monkeypatch):
        state = llama_cpp_module._WindowsPagefile("system", 64 * _MIB)
        monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: state)
        monkeypatch.setattr(
            llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 30 * _MIB
        )
        msg = _backend(kv_gb = 0)._windows_host_commit_refusal(
            _cmd("--no-mmap"), _CARD, {}, avail_mib = 41 * _MIB
        )
        assert msg and "system RAM" in msg

    def test_a_looped_model_places_weights_by_physical_layers(self, windows):
        # 24 physical layers visited twice (48 cache slots): -ngl 25 offloads every weight.
        backend = _backend(model_gb = 20, kv_gb = 8)
        backend._n_layers, backend._n_weight_layers = 48, 24
        cmd = _cmd("--no-mmap", "-ngl", "25")
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 4 * _MIB)
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None
        cmd = _cmd("--no-mmap", "-ngl", "12")
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs)

    def test_an_unloaded_mtp_head_is_not_priced(self, windows):
        # llama.cpp skips the 3 GB NextN head without draft-mtp.
        backend = _backend(model_gb = 40, kv_gb = 0)
        backend._unloaded_nextn_bytes = lambda _path: 3 * _GB
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 10 * _MIB)
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), _CARD, {}, **kwargs) is None
        cmd = _cmd("--no-mmap", "--spec-type", "draft-mtp")
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs)

    def test_flash_attention_off_does_not_price_v_twice(self, windows):
        # The estimator floors V at f16 when flash attention is off.
        backend = _backend()
        backend._kv_lora_rank = None
        per_axis = {"f16": 32 * _GB, "q4_0": int(20.5 * _GB)}
        backend._estimate_kv_cache_bytes = lambda n_ctx, cache_type = None, **k: per_axis[cache_type]
        cmd = ["llama-server", "-m", "m.gguf", "--no-kv-offload", "-c", "8", "-fa", "off"]
        cmd += ["-ctk", "q4_0", "-ctv", "f16"]
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 24 * _MIB)
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None

    def test_host_kv_share_follows_the_layers_that_allocate_cache(self, windows):
        # The last 15 of 35 layers share KV, and -ngl 15 offloads only those.
        backend = _backend(model_gb = 20, kv_gb = 20)
        backend._n_layers, backend._shared_kv_layers = 35, 15
        backend._kv_layer_weights = lambda *a, **k: []
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 16 * _MIB)
        cmd = _cmd("-ngl", "15")
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs)
        backend._kv_layer_weights = lambda *a, **k: [0] * 20 + [1] * 15
        assert backend._windows_host_commit_refusal(cmd, _CARD, {}, **kwargs) is None
        assert backend._windows_host_kv_share(20 / 35, 35, 8, {}) == 0

    def test_integrated_or_unified_gpus_are_left_alone(self, windows, monkeypatch):
        kwargs = dict(avail_mib = 4 * _MIB, commit_headroom_mib = 4 * _MIB)
        backend = _backend()
        cards = [(0, 8 * _MIB), (1, 8 * _MIB)]
        monkeypatch.setattr(
            LlamaCppBackend, "_integrated_cuda_probe_is_free", staticmethod(lambda: False)
        )
        monkeypatch.setattr(LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: {1}))
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
        )
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), cards, {}, **kwargs) is None
        monkeypatch.setattr(
            LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set())
        )
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), cards, {}, **kwargs)

    def test_layers_without_kv_heads_hold_no_host_kv(self, windows):
        backend = _backend(model_gb = 20, kv_gb = 24)
        backend._n_layers, backend._n_kv_heads_by_layer = 4, [0, 0, 8, 4]
        backend._kv_layer_weights = lambda *a, **k: []
        assert backend._windows_host_kv_share(0.5, 4, 8, {}) == 0
        kwargs = dict(avail_mib = 96 * _MIB, commit_headroom_mib = 8 * _MIB)
        assert backend._windows_host_commit_refusal(_cmd("-ngl", "2"), _CARD, {}, **kwargs) is None
        backend._n_kv_heads_by_layer = [8, 4, 0, 0]
        assert backend._windows_host_commit_refusal(_cmd("-ngl", "2"), _CARD, {}, **kwargs)

    def test_recurrent_state_follows_its_own_layers(self, windows):
        # Jamba-like: the attention layer and only one of three recurrent layers are on the CPU.
        backend = _backend(model_gb = 20, kv_gb = 16)
        backend._n_layers, backend._n_kv_heads_by_layer = 4, [0, 8, 0, 0]
        backend._kv_layer_weights = lambda *a, **k: []
        backend._rollback_state_bytes = lambda n_parallel = 1: 12 * _GB  # 4 GB per recurrent layer
        kwargs = dict(avail_mib = 96 * _MIB)
        cmd = _cmd("-ngl", "2")
        assert (
            backend._windows_host_commit_refusal(
                cmd, _CARD, {}, commit_headroom_mib = 11 * _MIB, **kwargs
            )
            is None
        )
        assert backend._windows_host_commit_refusal(
            cmd, _CARD, {}, commit_headroom_mib = 9 * _MIB, **kwargs
        )

    def test_model_that_fits_the_card_is_never_refused(self, windows):
        assert (
            _backend(model_gb = 20)._windows_host_commit_refusal(
                _cmd("--no-mmap"), _CARD, {}, avail_mib = 1 * _MIB, commit_headroom_mib = 1 * _MIB
            )
            is None
        )

    def test_unread_gpu_probe_and_unified_memory_are_left_alone(self, windows):
        kwargs = dict(avail_mib = 4 * _MIB, commit_headroom_mib = 4 * _MIB)
        backend = _backend()
        assert backend._windows_host_commit_refusal(_cmd("--no-mmap"), [], {}, **kwargs) is None
        assert (
            backend._windows_host_commit_refusal(
                _cmd("--no-mmap"), _CARD, {}, shared_gpu_ids = [0], **kwargs
            )
            is None
        )

    @pytest.mark.parametrize("platform", ["linux", "darwin"])
    def test_other_platforms_are_unchanged(self, monkeypatch, platform):
        monkeypatch.setattr(sys, "platform", platform)
        assert (
            _backend()._windows_host_commit_refusal(
                _cmd("--no-mmap", "--no-kv-offload"),
                _CARD,
                {},
                avail_mib = 1 * _MIB,
                commit_headroom_mib = 1 * _MIB,
            )
            is None
        )

    def test_unreadable_model_never_refuses(self, windows):
        backend = _backend()

        def boom(_path):
            raise OSError("unreadable")

        backend._gguf_read_bytes = boom
        assert (
            backend._windows_host_commit_refusal(
                _cmd("--no-mmap"), _CARD, {}, avail_mib = 1 * _MIB, commit_headroom_mib = 1 * _MIB
            )
            is None
        )


def test_load_model_refuses_before_the_spawn():
    src = inspect.getsource(LlamaCppBackend.load_model)
    check = src.rindex("self._windows_host_commit_refusal(")
    assert check < src.index("launched_with_mmproj = ")
    assert check < src.index("_last_spawn_cmd = list(cmd)")
    assert src.index("self._page_an_oversized_unmapped_load(") < check


class TestWayOut:
    """Before a refusal: a q8_0 KV cache where that fits, else the context and page file that would."""

    def _run(
        self,
        monkeypatch,
        room_gb,
        *extra,
        free_mib = 8 * _MIB,
        others_mib = 0,
        env = None,
        ctx = 524288,
        head_dim = 128,
        sidecar_gb = 0,
        ram_gb = 64,
        commit_gap_mib = 0,
        card_mib = None,
        shared = (),
        own_cache_ram = True,
    ):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(
            LlamaCppBackend, "_integrated_cuda_gpu_ids", staticmethod(lambda: set())
        )
        monkeypatch.setattr(
            LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set())
        )
        backend = _backend(model_gb = 16)
        backend._amd_others_fit_mib = others_mib
        backend._context_length = 524288
        backend._kv_key_length = backend._kv_value_length = head_dim
        backend._gguf_read_bytes = lambda path, **_: int(
            (16 if path == "model.gguf" else sidecar_gb) * _GB
        )
        backend._windows_commit_room_mib = lambda: int(room_gb * _MIB)
        backend._estimate_compute_buffer_bytes = lambda **k: 0
        backend._compute_buffer_ctx_bytes = lambda *a, **k: 0
        sizes = {"q8_0": 17, None: 32, "f16": 32}
        backend._estimate_kv_cache_bytes = lambda n, kind = None, **k: int(
            sizes[kind] * _GB * n / 524288
        )
        cmd = [
            "llama-server",
            "-m",
            "model.gguf",
            "-c",
            str(ctx),
            "--flash-attn",
            "on",
            "--fit",
            "on",
        ]
        cmd += extra
        env = env or {}

        def refusal(argv, child_env):
            return backend._windows_host_commit_refusal(
                argv,
                [(0, free_mib)],
                child_env,
                avail_mib = int(ram_gb * _MIB),
                commit_headroom_mib = int(room_gb * _MIB),
            )

        refused = refusal(cmd, env)
        way_out = backend._windows_commit_way_out(
            cmd,
            [(0, free_mib)],
            env,
            refusal,
            avail_mib = int(ram_gb * _MIB),
            commit_gap_mib = commit_gap_mib,
            card_mib = card_mib,
            integrated_gpu_ids = shared,
            own_cache_ram = own_cache_ram,
        )
        self.load_note = backend._load_commit_note
        return way_out, refused

    def test_a_smaller_kv_cache_starts_where_f16_is_refused(self, monkeypatch):
        (cmd, note), refused = self._run(monkeypatch, 23, ram_gb = 17.8)
        assert refused and cmd[-4:] == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        assert "524,288-token context" in note and "q8_0" in note

    @pytest.mark.parametrize(
        "extra, env",
        [
            (("--cache-type-k", "f16"), {}),
            ((), {"LLAMA_ARG_CACHE_TYPE_V": "f16"}),
            (("--flash-attn", "off"), {}),
        ],
    )
    def test_a_kv_type_the_user_set_stays(self, monkeypatch, extra, env):
        (cmd, note), _ = self._run(monkeypatch, 23, *extra, ram_gb = 17.8, env = env)
        assert cmd is None and "tokens would fit" in note

    @pytest.mark.parametrize(
        "extra, env, head_dim",
        [
            (("--split-mode", "tensor"), {}, 128),
            ((), {"LLAMA_ARG_SPLIT_MODE": "tensor"}, 128),
            (("--no-kv-offload",), {}, 128),
            ((), {}, 100),
        ],
    )
    def test_q8_0_is_not_used_where_the_planner_would_not(self, monkeypatch, extra, env, head_dim):
        (cmd, _), refused = self._run(
            monkeypatch, 23, *extra, ram_gb = 17.8, env = env, head_dim = head_dim
        )
        assert refused and cmd is None

    @pytest.mark.parametrize("flag", ["--mmproj", "--model-draft"])
    def test_the_projector_and_the_drafter_count_too(self, monkeypatch, flag):
        assert self._run(monkeypatch, 23, flag, "side.gguf", ram_gb = 17.8)[0][0] is not None
        assert (
            self._run(monkeypatch, 23, flag, "side.gguf", ram_gb = 17.8, sidecar_gb = 2)[0][0] is None
        )

    def test_the_context_llama_cpp_reads_is_the_one_named(self, monkeypatch):
        assert "524,288-token" in self._run(monkeypatch, 23, ctx = 0, ram_gb = 17.8)[0][1]
        (cmd, note), _ = self._run(monkeypatch, 17, "-c", "524288", ctx = 8192)
        assert cmd is None and "context of 262,144 tokens would fit" in note

    @pytest.mark.parametrize(
        "mode, card_gb, ram_gb, need_gb",
        [((), 8, 17.8, 22.3), (("--load-mode", "none"), 4, 35, 34.9)],
    )
    def test_what_the_card_cannot_take_counts_in_ram(
        self, monkeypatch, mode, card_gb, ram_gb, need_gb
    ):
        for room, fits in ((need_gb - 0.2, False), (need_gb + 0.2, True)):
            (cmd, _), refused = self._run(
                monkeypatch, room, *mode, free_mib = card_gb * _MIB, ram_gb = ram_gb
            )
            # Below that a launch without memory mapping is mapped, which leaves the weights in the file.
            in_ram = cmd is not None and (not mode or "none" in cmd)
            assert refused and in_ram is fits

    def test_what_the_card_cannot_take_must_fit_in_free_ram(self, monkeypatch):
        for ram, fits in ((12, False), (15.2, False), (15.6, True)):
            (cmd, _), refused = self._run(monkeypatch, 40, ram_gb = ram)
            assert refused and (cmd is not None) is fits

    @pytest.mark.parametrize("layers, fits", [("99", False), ("8", True)])
    def test_without_fit_the_card_must_hold_the_layers_asked_for(self, monkeypatch, layers, fits):
        monkeypatch.setattr(LlamaCppBackend, "_n_layers", 32, raising = False)
        card = {"free_mib": (4 if layers == "99" else 12) * _MIB, "ram_gb": 20}
        extra = ("--fit", "off", "-ngl", layers)
        (cmd, note), refused = self._run(monkeypatch, 40, *extra, **card)
        assert refused and (cmd is not None) is fits and "page file" not in note

    def test_beside_another_model_the_kv_cache_stays_f16(self, monkeypatch):
        monkeypatch.setattr(LlamaCppBackend, "_other_servers_running", lambda self: True)
        assert self._run(monkeypatch, 23, ram_gb = 17.8)[0][0] is None

    def test_the_switch_keeps_f16(self, monkeypatch):
        monkeypatch.setenv(llama_cpp_module._KV_STEP_ENV, "off")
        assert self._run(monkeypatch, 23, ram_gb = 17.8)[0][0] is None

    def test_the_card_memory_counts_too(self, monkeypatch):
        (cmd, note), refused = self._run(monkeypatch, 17)
        assert refused and cmd is None
        assert "context of 262,144 tokens would fit" in note and "Virtual memory" in note
        fit = ("--fit-target", str(8 * _MIB + 1024))
        assert self._run(monkeypatch, 17, *fit, others_mib = 8 * _MIB)[0] == (None, note)
        assert self._run(monkeypatch, 17, *fit, commit_gap_mib = 8 * _MIB)[0] == (None, note)

    def test_the_context_named_starts_and_fits(self, monkeypatch):
        named = 0
        for room in range(6, 34):
            (cmd, note), refused = self._run(monkeypatch, room)
            tokens = re.search(r"context of ([\d,]+) tokens would fit", note)
            if not refused or not tokens:
                continue
            named += 1
            ctx = int(tokens[1].replace(",", ""))
            (cmd, note), refused = self._run(monkeypatch, room, ctx = ctx)
            assert note == "" if cmd is None else "q8_0" in cmd
            assert cmd is not None or refused is None
        assert named

    def test_the_page_file_named_is_enough(self, monkeypatch):
        named = 0
        for room in range(6, 34):
            for card in (None, {0: 16 * _MIB}):
                (_cmd_q8, note), refused = self._run(monkeypatch, room, card_mib = card)
                more = re.search(r"by about (\d+) GB, under", note)
                if not refused or not more:
                    continue
                named += 1
                free = (card or {0: 8 * _MIB})[0]
                (cmd, note), refused = self._run(monkeypatch, room + int(more[1]), free_mib = free)
                assert note == "" if cmd is None else "q8_0" in cmd
                assert cmd is not None or refused is None
        assert named

    def test_a_launch_that_only_passes_the_check_of_the_ram(self, monkeypatch):
        (cmd, note), refused = self._run(monkeypatch, 17, ctx = 262144)
        assert refused is None and cmd[-4:] == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        assert "262,144-token context" in note
        assert self.load_note == ""
        # Where nothing smaller fits, it starts as before, and a failure can say what is missing.
        kv = ("--cache-type-k", "f16")
        (cmd, note), refused = self._run(monkeypatch, 17, *kv, ctx = 262144)
        assert refused is None and cmd is None
        assert self.load_note.startswith("This load needs about 4.4 GB more than Windows had left.")
        assert "A context of 131,072 tokens would fit. Or " in self.load_note
        assert re.search(r"by about \d+ GB, under", self.load_note)
        # Over by less than 640 MiB: f16 may well load, so it stays.
        for room, stepped in ((21.6, False), (21, False), (20.5, True)):
            (cmd, _), refused = self._run(monkeypatch, room, ctx = 262144)
            assert refused is None and (cmd is not None) is stepped, room
        assert self._run(monkeypatch, 17, ctx = 262144, shared = {0}) == ((None, ""), None)

    def test_other_models_hold_all_the_commit_and_ram_is_short(self, monkeypatch):
        (cmd, note), refused = self._run(monkeypatch, -1, ram_gb = 3)
        assert refused and cmd is None and "page file" not in note

    def test_a_larger_page_file_is_no_advice_where_ram_is_short(self, monkeypatch):
        assert "page file" in self._run(monkeypatch, 17)[0][1]
        assert "page file" not in self._run(monkeypatch, 17, ram_gb = 12)[0][1]

    def _unmapped(
        self,
        monkeypatch,
        room_gb,
        *extra,
        moe_flags = (),
        **k,
    ):
        """The launch of _run with --load-mode none, a 16 GB model, 4 GB of KV cache and a 4 GB card."""
        monkeypatch.setattr(LlamaCppBackend, "_moe_cache_flags", list(moe_flags), raising = False)
        k = {"ctx": 65536, "own_cache_ram": False, "free_mib": 4 * _MIB, **k}
        return self._run(monkeypatch, room_gb, "--load-mode", "none", *extra, **k)[0]

    def test_the_file_is_mapped_where_a_smaller_kv_cache_is_not_enough(self, monkeypatch):
        cmd, note = self._unmapped(monkeypatch, 16)
        assert "none" not in cmd and "--cache-type-k" not in cmd
        assert note == llama_cpp_module._COMMIT_MAPPED_NOTE
        assert cmd[-2:] == ["--cache-ram", "5095"]

    def test_both_steps_together(self, monkeypatch):
        cmd, note = self._unmapped(monkeypatch, 26, ctx = 524288)
        assert "none" not in cmd and "q8_0" in cmd
        cmd, note_q8 = self._unmapped(monkeypatch, 36, ctx = 524288, ram_gb = 40)
        assert "none" in cmd and "q8_0" in cmd and "mapping" not in note_q8
        assert note.startswith(llama_cpp_module._COMMIT_MAPPED_NOTE) and "q8_0" in note

    def test_a_prompt_cache_the_user_set_stays(self, monkeypatch):
        assert "--cache-ram" not in self._unmapped(monkeypatch, 16, own_cache_ram = True)[0]
        cmd, _ = self._unmapped(monkeypatch, 16, "--cache-ram", "8000")
        assert cmd[-2:] == ["--cache-ram", "5095"] and cmd.count("--cache-ram") == 1

    def test_a_chosen_mode_stays_where_the_load_starts(self, monkeypatch):
        """Over the commit, but the check of the RAM lets it start: only a failure names the way out."""
        cmd, note = self._unmapped(monkeypatch, 18)
        assert cmd is None
        assert (
            "more than Windows had left. It would fit with Mmap/Mlock set to mmap."
            in self.load_note
        )

    def test_a_mode_from_the_environment_is_dropped_too(self, monkeypatch):
        env = {"LLAMA_ARG_LOAD_MODE": "none"}
        cmd, note = self._run(monkeypatch, 16, ctx = 65536, env = env, free_mib = 4 * _MIB)[0]
        assert cmd and note == llama_cpp_module._COMMIT_MAPPED_NOTE and env == {}

    def test_an_expert_cache_goes_only_where_studio_added_it(self, monkeypatch):
        own = ("--moe-cache-mib", "auto")
        cmd, note = self._unmapped(monkeypatch, 16, *own, moe_flags = own)
        assert "--moe-cache-mib" not in cmd and note == llama_cpp_module._COMMIT_MAPPED_NOTE
        assert self._unmapped(monkeypatch, 16, "--moe-cache-mib", "4096")[0] is None

    def test_beside_another_model_nothing_changes(self, monkeypatch):
        monkeypatch.setattr(LlamaCppBackend, "_other_servers_running", lambda self: True)
        cmd, note = self._unmapped(monkeypatch, 16)
        assert cmd is None and "page file" in note

    def test_without_a_reading_nothing_is_advised(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        backend = _backend()
        backend._windows_commit_room_mib = lambda: None
        assert backend._windows_commit_way_out(_cmd(), _CARD, {}, lambda argv, env: "no") == (
            None,
            "",
        )

    @pytest.mark.parametrize("mode", ["system", "custom", "none"])
    def test_a_page_file_that_windows_manages_is_not_suggested_again(self, monkeypatch, mode):
        state = llama_cpp_module._WindowsPagefile(mode, 0)
        monkeypatch.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: state)
        note = self._run(monkeypatch, 17)[0][1]
        assert ("let Windows manage" in note) is (mode != "system")
        assert "raise" in note and "Virtual memory" in note
