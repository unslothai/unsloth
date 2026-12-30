# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

_GEMMA3_PATTERN = [(i + 1) % 6 != 0 for i in range(18)]


def _probe(
    pattern,
    *,
    n_layers = None,
    swa = 512,
    **attrs,
) -> LlamaCppBackend:
    probe = LlamaCppBackend(manages_processes = False)
    probe._n_layers = n_layers or len(pattern)
    probe._sliding_window_pattern = pattern
    probe._sliding_window = swa
    probe._n_kv_heads = 1
    probe._n_heads = 4
    probe._kv_key_length = 256
    probe._kv_value_length = 256
    for key, value in attrs.items():
        setattr(probe, key, value)
    return probe


def _runtime(n_ctx = 4096):
    return SimpleNamespace(
        n_ctx = n_ctx,
        swa_full = False,
        n_parallel = 1,
        kv_unified = True,
        n_ubatch = 512,
        cache_type_kv = None,
        flash_attn = True,
    )


class TestKvGpuShare:
    def test_mixed_swa_layers_weight_by_cells(self):
        probe = _probe(_GEMMA3_PATTERN)
        assert probe._kv_gpu_share(0, 4096) == 0.0
        # -ngl 1 is the output layer only; -ngl 19 (and beyond) is every repeating layer.
        assert probe._kv_gpu_share(1, 4096) == 0.0
        assert probe._kv_gpu_share(19, 4096) == 1.0
        assert probe._kv_gpu_share(999, 4096) == 1.0
        # -ngl 9: layers 10..17 on the GPU, 6 SWA (1 unit) + 2 full (4 units) of 15 + 12.
        assert probe._kv_gpu_share(9, 4096) == pytest.approx(14 / 27)

    def test_shared_kv_tail_holds_no_cache(self):
        probe = _probe([False] * 12, swa = 1024, _shared_kv_layers = 6)
        probe._sliding_window_pattern = [True] + [False] * 11
        assert probe._kv_gpu_share(7, 4096) == 0.0
        assert probe._kv_gpu_share(13, 4096) == 1.0

    def test_layers_without_attention_hold_no_cache(self):
        probe = _probe(None, n_layers = 4, _n_kv_heads_by_layer = [0, 8, 0, 8])
        assert probe._kv_gpu_share(2, 4096) == 0.5
        probe._n_kv_heads_by_layer = [8, 8, 0, 0]
        assert probe._kv_gpu_share(3, 4096) == 0.0

    def test_loop_slots_sit_with_their_physical_layer(self):
        pattern = [True, True, False, True, True, False]
        probe = _probe(pattern, _n_weight_layers = 4, _loop_start = 1, _loop_end = 3)
        probe._architecture = "inkling2_loop"
        assert probe._kv_gpu_share(3, 4096) == pytest.approx(9 / 12)

    def test_scalar_heads_shared_kv_tail(self):
        probe = _probe(None, n_layers = 12, _shared_kv_layers = 6)
        assert probe._kv_gpu_share(7, 4096) == 0.0
        assert probe._kv_gpu_share(8, 4096) == pytest.approx(1 / 6)
        probe._shared_kv_layers = 12
        assert probe._kv_gpu_share(12, 4096) == 0.0
        assert probe._kv_gpu_share(13, 4096) == 1.0

    def test_target_kv_leaves_the_nextn_block_out(self):
        probe = _probe(
            None,
            n_layers = 5,
            _n_kv_heads_by_layer = [0, 0, 0, 8, 8],
            _ssm_inner_size = 64,
            _full_attention_interval = 4,
            _nextn_predict_layers = 1,
        )
        assert probe._kv_gpu_share(2, 4096) == 0.0
        assert probe._kv_gpu_share(3, 4096) == 1.0

    def test_recurrent_state_follows_its_own_layers(self, monkeypatch):
        probe = _probe(None, n_layers = 4, _n_kv_heads_by_layer = [0, 0, 0, 8])
        monkeypatch.setattr(probe, "_rollback_state_bytes", lambda n_parallel = 1: 100)
        assert probe._kv_gpu_share(2, 4096, kv_bytes = 400) == pytest.approx(0.75)
        assert probe._kv_gpu_share(3, 4096, kv_bytes = 400) == pytest.approx((300 + 100 / 3) / 400)
        assert probe._kv_gpu_share(2, 4096) == 1.0

    def test_per_head_widths_pad_v_without_flash_attn(self):
        probe = _probe(None, n_layers = 2, swa = 0, _n_kv_heads_by_layer = [8, 2])
        assert probe._kv_gpu_share(2, 4096) == pytest.approx(2 / 10)
        assert probe._kv_gpu_share(2, 4096, flash_attn = False) == pytest.approx(10 / 26)
        widths = probe._kv_head_layer_widths([8, 2], flash_attn = False)
        cells = 4096
        assert sum(widths) * cells == probe._estimate_kv_cache_bytes(4096, flash_attn = False)

    def test_interval_hybrid_recurrent_layers_take_no_padded_v(self):
        probe = _probe(
            None,
            n_layers = 4,
            swa = 0,
            _n_kv_heads_by_layer = [0, 0, 0, 8],
            _ssm_inner_size = 64,
            _full_attention_interval = 4,
        )
        assert probe._kv_gpu_share(2, 4096, flash_attn = False) == 1.0
        assert probe._kv_gpu_share(2, 4096) == 1.0
        assert probe._kv_gpu_share(1, 4096, flash_attn = False) == 0.0

    def test_nemotron_ffn_only_layers_are_not_recurrent(self, monkeypatch):
        probe = _probe(
            None,
            n_layers = 4,
            _n_kv_heads_by_layer = [0, 0, 8, 0],
            _feed_forward_length_by_layer = [0, 21504, 0, 0],
            _architecture = "nemotron_h_moe",
        )
        monkeypatch.setattr(probe, "_rollback_state_bytes", lambda n_parallel = 1: 100)
        assert probe._kv_gpu_share(2, 4096, kv_bytes = 400) == pytest.approx(0.5 * 100 / 400)
        probe._architecture = "qwen3"
        assert probe._kv_gpu_share(2, 4096, kv_bytes = 400) == pytest.approx(100 / 3 / 400)

    def test_scalar_head_hybrid_uses_the_attention_interval(self):
        probe = _probe(None, n_layers = 8, _ssm_inner_size = 64, _full_attention_interval = 4)
        assert probe._kv_gpu_share(5, 4096) == 0.5

    def test_unweighable_header_is_none(self):
        probe = _probe(None, n_layers = 12)
        assert probe._kv_gpu_share(6, 4096) is None


class TestRouteKvShare:
    def test_weighted_share_replaces_the_layer_fraction(self):
        import routes.inference as ri

        probe = _probe(_GEMMA3_PATTERN)
        fraction = ri._gguf_offloaded_layer_fraction("manual", 9, 18, device_pin_governs = True)
        assert fraction == pytest.approx(9 / 19)
        share = ri._gguf_gpu_kv_share(probe, fraction, 18, _runtime(), 1)
        assert share == pytest.approx(14 / 27)

    def test_flash_attn_state_reaches_the_split(self):
        import routes.inference as ri

        seen = {}

        class _Probe:
            def _kv_gpu_share(self, gpu_layers, n_ctx, **kw):
                seen.update(kw, gpu_layers = gpu_layers)
                return 0.25

        runtime = _runtime()
        runtime.flash_attn = False
        assert ri._gguf_gpu_kv_share(_Probe(), 9 / 19, 18, runtime, 123) == 0.25
        assert seen["flash_attn"] is False and seen["kv_bytes"] == 123 and seen["gpu_layers"] == 9

    def test_falls_back_to_the_layer_fraction(self):
        import routes.inference as ri

        fraction = 6 / 13
        assert (
            ri._gguf_gpu_kv_share(_probe(None, n_layers = 12), fraction, 12, _runtime(), 1)
            == fraction
        )

        class _Broken:
            def _kv_gpu_share(self, *a, **k):
                raise RuntimeError("unread header")

        assert ri._gguf_gpu_kv_share(_Broken(), fraction, 12, _runtime(), 1) == fraction
        assert ri._gguf_gpu_kv_share(_Broken(), 0.0, 12, _runtime(), 1) == 0.0
        assert ri._gguf_gpu_kv_share(_Broken(), 1.0, 12, _runtime(), 1) == 1.0

    def test_the_breakdown_prices_the_weighted_share(self, tmp_path):
        import importlib.util
        import routes.inference as ri

        spec = importlib.util.spec_from_file_location(
            "_kv_gguf_writer", Path(__file__).resolve().parent / "test_kv_cache_estimation.py"
        )
        writer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(writer)
        shape = {
            "context_length": 32768,
            "block_count": 18,
            "embedding_length": 640,
            "attention.head_count": 4,
            "attention.head_count_kv": 1,
            "attention.key_length": 256,
            "attention.value_length": 256,
            "attention.sliding_window": 512,
            "attention.sliding_window_pattern": 6,
        }
        fields = {"general.architecture": "gemma3"}
        fields.update({f"gemma3.{k}": v for k, v in shape.items()})
        path = tmp_path / "gemma3-shaped.gguf"
        path.write_bytes(writer._make_gguf_bytes("gemma3", fields))
        config = SimpleNamespace(
            identifier = "local",
            gguf_file = str(path),
            is_gguf = True,
            gguf_variant = None,
            gguf_mmproj_file = None,
            gguf_mtp_file = None,
            gguf_dspark_file = None,
            gguf_dflash_file = None,
        )
        ri._estimate_files_cache.clear()
        ri._estimate_config_cache.clear()

        def gpu_bytes(ngl):
            return ri._gguf_memory_breakdown(
                config, str(path), n_ctx = 4096, gpu_memory_mode = "manual", gpu_layers = ngl
            ).gpu_bytes

        runtime = ri._gguf_runtime_bytes(str(path), 4096, None, 1, None, False)
        kv_gpu = runtime.kv_bytes - runtime.kv_checkpoint_bytes
        # -ngl 9 keeps 13 of 27 KV units (SWA 1, full 4) off the GPU, not 10 of 19 layers.
        assert gpu_bytes(19) - gpu_bytes(9) == pytest.approx(kv_gpu * 13 / 27, abs = 1024)
