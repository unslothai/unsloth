# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Drafterless speculative decoding (--spec-default / ngram-mod) is not free on the GPU.

Current llama-server reserves the target's output rows at slots * (n_max + 1)
(server_output_limits), and ngram-mod drafts up to 64 tokens, so once the speculative context
initialises a third sched_reserve grows the compute buffer by about 256 vocab-wide rows. On an
RTX 3070 (7861 MiB free) Qwen3.5-4B UD-Q4_K_XL with --fit off, f16 K/V and -c 131072 loaded
2766.74 MiB of weights, 4096 MiB KV, 201 MiB RS and a 396.31 MiB compute buffer, then the third
reserve asked 643.55 MiB and cudaMalloc failed. The same card loaded q8_0 K/V at -c 195584 with
the compute buffer at 1018.01 MiB in all three reserves (the logits rows reuse the f16 K/V copy a
quantized cache makes) and 437 MiB left free.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import _discrete_linux_host, _pinned_host_ram  # noqa: F401, E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
VOCAB = 248320
# nvidia-smi on the Vast RTX 3070 fixtures: total 8192 MiB, free 7861 / 7839 MiB.
FREE_3070 = (7861, 7839)
TOTAL_3070 = 8192

# Measured on llama.cpp b13171 (CUDA, sm_86), --parallel 4 --kv-unified -fa on -ub 512.
WEIGHTS_MIB = 2766.74
RS_MIB = 201.0
# Device memory past the logged buffers (CUDA context, cuBLAS workspace): 7425 MiB used vs 7232.7 logged.
RUNTIME_MIB = 192.3
F16_KV_BYTES_PER_CELL = 8 * 4 * (256 + 256) * 2  # 8 attention layers, 4 KV heads, K+V 256 each
Q8_KV_BYTES_PER_CELL = F16_KV_BYTES_PER_CELL * 34 // 64
KQ_MASK_BYTES_PER_CELL = 512 * 2
DEQUANT_BYTES_PER_CELL = 4 * (256 + 256) * 2
# Compute buffer phases past the mask: the output phase (4 rows 268.3 MiB, 260 rows 515.5 MiB) and
# the attention phase over a quantized cache (its f16 copy plus 63 MiB).
OUTPUT_PHASE_MIB = 268.3
SPEC_ROWS_MIB = 247.2
ATTN_PHASE_REST_MIB = 63.0


def _measured_device_mib(ctx: int, kv_type, spec: bool) -> float:
    """What llama.cpp b13171 allocates on the 3070 for this plan (reproduces all three logs)."""
    quant = kv_type == "q8_0"
    kv = ctx * (Q8_KV_BYTES_PER_CELL if quant else F16_KV_BYTES_PER_CELL) / MIB
    output_phase = OUTPUT_PHASE_MIB + (SPEC_ROWS_MIB if spec else 0.0)
    attention_phase = (ctx * DEQUANT_BYTES_PER_CELL / MIB if quant else 0.0) + ATTN_PHASE_REST_MIB
    compute = ctx * KQ_MASK_BYTES_PER_CELL / MIB + max(output_phase, attention_phase)
    return WEIGHTS_MIB + kv + RS_MIB + compute + RUNTIME_MIB


def test_measured_model_reproduces_the_3070_logs():
    # The f16 131072 load that OOMed, and the q8_0 195584 load that ran with 437 MiB free.
    assert _measured_device_mib(131072, None, True) == pytest.approx(7899.6, abs = 1)
    assert _measured_device_mib(195584, "q8_0", True) == pytest.approx(7425, abs = 1)
    assert _measured_device_mib(131072, None, True) > FREE_3070[0]


def _qwen35_4b(backend):
    backend._architecture = "qwen35"
    backend._context_length = 262144
    backend._n_layers = 32
    backend._n_heads = 16
    backend._n_kv_heads = 4
    backend._embedding_length = 2560
    backend._feed_forward_length = 9216
    backend._kv_key_length = 256
    backend._kv_value_length = 256
    backend._full_attention_interval = 4
    backend._ssm_conv_kernel = 4
    backend._ssm_group_count = 16
    backend._ssm_inner_size = 4096
    backend._ssm_state_size = 128
    backend._ssm_time_step_rank = 32
    backend._vocab_size = VOCAB
    backend._supports_reasoning = True
    return backend


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch, _discrete_linux_host):
    for name in (
        "UNSLOTH_KV_STEP",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_CTX_SIZE",
        "LLAMA_ARG_SPEC_TYPE",
    ):
        monkeypatch.delenv(name, raising = False)


def _backend(tmp_path):
    return _qwen35_4b(LlamaCppBackend())


def test_ngram_verify_rows_follow_the_output_limit():
    backend = _qwen35_4b(LlamaCppBackend())
    rows = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 64)
    # 4 slots x 65 verified tokens = 260 rows, 4 of which the plain plan already held.
    assert rows == pytest.approx(VOCAB * 4 * (260 - 4) * backend._COMPUTE_BUFFER_SAFETY, rel = 1e-6)
    assert rows / MIB >= SPEC_ROWS_MIB
    # Capped at the micro-batch, as llama.cpp reserves min(n_ubatch, n_outputs_max).
    capped = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 16, spec_draft_n_max = 64)
    assert capped == pytest.approx(
        VOCAB * 4 * (512 - 16) * backend._COMPUTE_BUFFER_SAFETY, rel = 1e-6
    )
    assert backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4) == 0
    # Older llama.cpp builds already reserve a row per micro-batch token.
    backend._reserves_micro_batch_outputs = True
    assert backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 64) == 0


def test_rows_add_to_f16_compute_and_reuse_the_quantized_kv_copy():
    backend = _qwen35_4b(LlamaCppBackend())
    rows = backend._spec_verify_output_bytes(n_ubatch = 512, n_parallel = 4, spec_draft_n_max = 64)
    kw = dict(n_parallel = 4, flash_attn = True)
    f16 = backend._compute_buffer_ctx_bytes(131072, 512, None, **kw)
    f16_spec = backend._compute_buffer_ctx_bytes(131072, 512, None, spec_rows_bytes = rows, **kw)
    assert f16_spec - f16 == rows
    q8 = backend._compute_buffer_ctx_bytes(195584, 512, "q8_0", **kw)
    q8_spec = backend._compute_buffer_ctx_bytes(195584, 512, "q8_0", spec_rows_bytes = rows, **kw)
    assert q8_spec == q8
    # A short quantized context whose f16 copy is smaller than the rows pays the excess.
    small = backend._compute_buffer_ctx_bytes(16384, 512, "q8_0", **kw)
    small_spec = backend._compute_buffer_ctx_bytes(16384, 512, "q8_0", spec_rows_bytes = rows, **kw)
    assert small_spec - small == rows - 16384 * DEQUANT_BYTES_PER_CELL
    # A layer split keeps the rows on top: the copy is per device, the logits on the last one.
    split = backend._compute_buffer_ctx_bytes(195584, 512, "q8_0", layer_split = True, **kw)
    split_spec = backend._compute_buffer_ctx_bytes(
        195584, 512, "q8_0", layer_split = True, spec_rows_bytes = rows, **kw
    )
    assert split_spec - split == rows


def _plan(
    tmp_path,
    free_mib,
    speculative_type = "auto",
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = [(0, free_mib, TOTAL_3070)])
    backend._get_gguf_size_bytes = lambda _path: 2912109728
    backend._read_gguf_metadata = lambda _path: _qwen35_4b(backend)
    del backend._can_estimate_kv  # the real check, from the dims above
    caps = {
        **backend.probe_server_capabilities(),
        "supports_kv_unified": True,
        "supports_flash_attn": True,
        "supports_ngram_mod": True,
        "ngram_mod_flavor": "new",
    }
    backend.probe_server_capabilities = lambda _binary = None: caps
    result = placement._launch(
        backend,
        gguf,
        model_identifier = "unsloth/Qwen3.5-4B-GGUF",
        n_ctx = 0,
        n_parallel = 4,
        speculative_type = speculative_type,
    )
    cmd = result["cmd"]

    def flag(name):
        return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None

    return cmd, int(flag("-c")), flag("--cache-type-k"), flag("--cache-type-v")


@pytest.mark.parametrize("free_mib", FREE_3070)
def test_spec_default_plan_fits_the_3070(tmp_path, free_mib):
    cmd, ctx, k, v = _plan(tmp_path, free_mib)

    assert "--spec-default" in cmd, cmd
    assert cmd[cmd.index("--fit") + 1] == "off", cmd
    assert k == v, cmd
    assert _measured_device_mib(ctx, k, spec = True) <= free_mib, (ctx, k, cmd)


def test_both_3070_fixtures_plan_the_same_launch(tmp_path):
    plans = [_plan(tmp_path / str(free), free)[1:] for free in FREE_3070]

    (ctx_a, k_a, _), (ctx_b, k_b, _) = plans
    assert k_a == k_b, plans
    # 22 MiB apart buys at most about a thousand q8_0 cells, never a different KV regime.
    assert abs(ctx_a - ctx_b) <= 2048, plans


def test_without_speculative_decoding_the_rows_are_not_charged(tmp_path):
    _, ctx_off, k_off, _ = _plan(tmp_path / "off", FREE_3070[0], speculative_type = "off")
    _, ctx_on, k_on, _ = _plan(tmp_path / "on", FREE_3070[0])

    assert _measured_device_mib(ctx_off, k_off, spec = False) <= FREE_3070[0]
    if k_off == k_on:
        assert ctx_off > ctx_on
