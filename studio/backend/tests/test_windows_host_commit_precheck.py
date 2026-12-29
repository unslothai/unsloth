# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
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
        # 40 GB in RAM; 30 GB of commit is free now and Windows can add 12 GB.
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
