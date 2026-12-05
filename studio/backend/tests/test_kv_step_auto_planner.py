# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Studio-sized GPU load steps the KV cache f16 -> q8_0 -> q4_0 before it shrinks the context."""

from __future__ import annotations

import dataclasses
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
GIB = 1024**3
TARGET = lc._KV_STEP_AUTO_TARGET_CTX
# 64 layers x 8 KV heads x 128 dims, K and V: 256 KiB a token at f16, so 32 GiB at 131072 tokens,
# 17 GiB at q8_0 and 9 GiB at q4_0.
_DENSE = dict(n_layers = 64, n_kv = 8, head = 128)
_CARD = [(0, 48_000, 49_152)]


@pytest.fixture(autouse = True)
def _clean_kv_env(monkeypatch, _discrete_linux_host):
    for name in (
        "UNSLOTH_KV_STEP",
        "LLAMA_ARG_CACHE_TYPE_K",
        "LLAMA_ARG_CACHE_TYPE_V",
        "LLAMA_ARG_FLASH_ATTN",
        "LLAMA_ARG_NO_KV_OFFLOAD",
        "LLAMA_ARG_KV_OFFLOAD",
        "LLAMA_ARG_CTX_SIZE",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 256 * 1024)
    )


def _dense_backend(
    tmp_path,
    *,
    weights_gib: float,
    native_ctx: int = TARGET,
    architecture: str = "llama",
    head: int = 128,
):
    tmp_path.mkdir(parents = True, exist_ok = True)
    backend, gguf = placement._backend(tmp_path, vulkan = False, memory = _CARD)
    backend._get_gguf_size_bytes = lambda _path: int(weights_gib * GIB)

    def read(_path):
        backend._architecture = architecture
        backend._context_length = native_ctx
        backend._n_layers = _DENSE["n_layers"]
        backend._n_heads = 32
        backend._n_kv_heads = _DENSE["n_kv"]
        backend._embedding_length = 4096
        backend._kv_key_length = head
        backend._kv_value_length = head

    backend._read_gguf_metadata = read
    del backend._can_estimate_kv  # the real check, from the dims above
    backend._compute_buffer_ctx_bytes = lambda *_a, **_k: 0
    backend._estimate_compute_buffer_bytes = lambda **_k: 1
    return backend, gguf


def _plan(
    tmp_path,
    weights_gib,
    *,
    n_ctx = 0,
    backend_kwargs = None,
    **load_kwargs,
):
    backend, gguf = _dense_backend(tmp_path, weights_gib = weights_gib, **(backend_kwargs or {}))
    cmd = placement._launch(backend, gguf, n_ctx = n_ctx, **load_kwargs)["cmd"]
    return backend, cmd


def _flag(cmd, name):
    return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None


def _ctx(cmd) -> int:
    return int(_flag(cmd, "-c"))


def _kv(cmd):
    return _flag(cmd, "--cache-type-k"), _flag(cmd, "--cache-type-v")


def _strip_port(cmd):
    """The argv without the per-run values: model path, port and API key file."""
    per_run = {"-m", "--port", "--api-key-file"}
    return [tok for i, tok in enumerate(cmd) if not (i and cmd[i - 1] in per_run)]


# --- the stepping order -------------------------------------------------------------------------


def test_f16_reaching_the_target_keeps_the_launch_unchanged(tmp_path, monkeypatch):
    _, cmd = _plan(tmp_path / "on", 2)
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, off = _plan(tmp_path / "off", 2)

    assert _kv(cmd) == (None, None), cmd
    assert _ctx(cmd) == TARGET
    assert _strip_port(cmd) == _strip_port(off)


@pytest.mark.parametrize(
    "weights_gib,expected",
    [(20, "q8_0"), (30, "q4_0")],
    ids = ["f16_short_q8_fits", "q8_short_q4_fits"],
)
def test_a_short_context_steps_the_kv_type_and_keeps_the_target(tmp_path, weights_gib, expected):
    _, cmd = _plan(tmp_path, weights_gib)

    assert _kv(cmd) == (expected, expected), cmd
    assert _ctx(cmd) >= TARGET, cmd
    assert _flag(cmd, "--fit") == "off", cmd


def test_q4_still_short_keeps_q4_and_shrinks_the_context(tmp_path, monkeypatch):
    _, cmd = _plan(tmp_path / "on", 40)
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, off = _plan(tmp_path / "off", 40)

    assert _kv(cmd) == ("q4_0", "q4_0"), cmd
    assert _ctx(off) < _ctx(cmd) < TARGET, (cmd, off)


def test_the_kill_switch_keeps_f16_and_the_old_context_cut(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, cmd = _plan(tmp_path, 20)

    assert _kv(cmd) == (None, None), cmd
    assert _ctx(cmd) < TARGET, cmd


def test_auto_aims_at_the_capped_target_not_the_native_length(tmp_path):
    # Native 262144 does not fit at f16, but 131072 does: Auto keeps f16 and its own fit.
    _, cmd = _plan(tmp_path, 2, backend_kwargs = dict(native_ctx = 2 * TARGET))

    assert _kv(cmd) == (None, None), cmd
    assert TARGET <= _ctx(cmd) < 2 * TARGET, cmd


def test_an_explicit_context_steps_instead_of_offloading(tmp_path, monkeypatch):
    _, cmd = _plan(tmp_path / "on", 20, n_ctx = TARGET)
    monkeypatch.setenv("UNSLOTH_KV_STEP", "off")
    _, off = _plan(tmp_path / "off", 20, n_ctx = TARGET)

    assert _kv(cmd) == ("q8_0", "q8_0") and _ctx(cmd) == TARGET, cmd
    assert _flag(cmd, "--fit") == "off", cmd
    # Without the step the requested context is kept and layers offload.
    assert _kv(off) == (None, None) and _ctx(off) == TARGET and _flag(off, "--fit") == "on", off


def test_a_step_that_buys_no_context_is_not_taken(tmp_path):
    # The weights alone overflow the card: every type lands on the same offload context.
    _, cmd = _plan(tmp_path, 60)

    assert _kv(cmd) == (None, None), cmd
    assert _ctx(cmd) == lc._AUTO_OFFLOAD_CTX, cmd


# --- the user's KV type is never overridden ----------------------------------------------------


@pytest.mark.parametrize(
    "load_kwargs,env",
    [
        (dict(cache_type_kv = "f16"), {}),
        (dict(extra_args = ["--cache-type-k", "f16"]), {}),
        (dict(extra_args = ["-ctv", "f16"]), {}),
        ({}, {"LLAMA_ARG_CACHE_TYPE_K": "f16"}),
        ({}, {"LLAMA_ARG_CACHE_TYPE_V": "q8_0"}),
    ],
    ids = ["field", "extras_k", "extras_v", "env_k", "env_v"],
)
def test_a_user_kv_type_is_never_stepped(tmp_path, monkeypatch, load_kwargs, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _, cmd = _plan(tmp_path, 30, **load_kwargs)

    assert "q4_0" not in cmd, cmd
    assert _kv(cmd)[0] in (None, "f16") and _kv(cmd)[1] in (None, "f16"), cmd
    assert _ctx(cmd) < TARGET, cmd


def test_a_field_type_is_launched_as_asked(tmp_path):
    _, cmd = _plan(tmp_path, 30, cache_type_kv = "q8_0")
    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert _ctx(cmd) < TARGET, cmd


def test_flash_attention_off_keeps_f16(tmp_path):
    _, cmd = _plan(tmp_path, 20, extra_args = ["--flash-attn", "off"])
    assert _kv(cmd) == (None, None), cmd


def test_a_host_kv_cache_keeps_f16(tmp_path):
    _, cmd = _plan(tmp_path, 20, extra_args = ["--no-kv-offload"])
    assert _kv(cmd) == (None, None), cmd


def test_a_head_width_q4_blocks_do_not_divide_keeps_f16(tmp_path):
    _, cmd = _plan(tmp_path, 20, backend_kwargs = dict(head = 80 + 8))
    assert _kv(cmd) == (None, None), cmd


# --- per-family q4_0 gate --------------------------------------------------------------------------


def test_a_gated_family_stops_at_q8_then_shrinks(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_KV_STEP_Q4_BLOCKED_ARCHS", frozenset({"llama"}))
    _, cmd = _plan(tmp_path / "gated", 30)
    _, other = _plan(tmp_path / "other", 30, backend_kwargs = dict(architecture = "qwen3"))

    assert _kv(cmd) == ("q8_0", "q8_0"), cmd
    assert _ctx(cmd) < TARGET, cmd
    assert _kv(other) == ("q4_0", "q4_0") and _ctx(other) >= TARGET, other


def test_the_gate_table_starts_empty():
    assert lc._KV_STEP_Q4_BLOCKED_ARCHS == frozenset()
    assert lc._kv_step_types_for("gemma4") == ("q8_0", "q4_0")


# --- decision helpers ----------------------------------------------------------------------------


def test_the_pick_takes_the_first_type_reaching_the_target():
    reach = {None: 100, "q8_0": 200, "q4_0": 400}
    seen = []

    def at(kv_type):
        seen.append(kv_type)
        return reach[kv_type]

    assert lc._kv_step_pick(at, 150, ("q8_0", "q4_0"))[0] == "q8_0"
    assert seen == [None, "q8_0"]
    assert lc._kv_step_pick(at, 100, ("q8_0", "q4_0"))[0] is None
    assert lc._kv_step_pick(at, 999, ("q8_0", "q4_0")) == (
        "q4_0",
        [("f16", 100), ("q8_0", 200), ("q4_0", 400)],
    )
    # Equal context: the lighter type is kept.
    flat = lambda _t: 8192
    assert lc._kv_step_pick(flat, 131072, ("q8_0", "q4_0"))[0] is None
    # A type that loses context (a quantized-KV compute path) is never preferred.
    dip = {None: 100, "q8_0": 90, "q4_0": 120}
    assert lc._kv_step_pick(dip.get, 999, ("q8_0", "q4_0"))[0] == "q4_0"
    dip = {None: 100, "q8_0": 90, "q4_0": 95}
    assert lc._kv_step_pick(dip.get, 999, ("q8_0", "q4_0"))[0] is None


def test_the_target_context():
    assert lc._kv_step_target_ctx(32768, 1 << 20) == 32768
    assert lc._kv_step_target_ctx(0, 1 << 20) == TARGET
    assert lc._kv_step_target_ctx(0, 65536) == 65536
    assert lc._kv_step_target_ctx(0, 0) == 0


@pytest.mark.parametrize("value", ["off", "OFF", "0", "false", "no", "disabled"])
def test_the_kill_switch_values(value):
    assert not lc._kv_step_enabled({"UNSLOTH_KV_STEP": value})
    assert lc._kv_step_enabled({})
    assert lc._kv_step_enabled({"UNSLOTH_KV_STEP": "auto"})


def test_user_owned_kv_type_sources():
    owned = lc._kv_step_user_owned
    assert not owned(None, None, {})
    assert not owned("bogus", None, {})  # never emitted, so unset
    assert owned("f16", None, {})
    assert owned(None, ["-ctk", "q8_0"], {})
    assert owned(None, ["--cache-type-v=f16"], {})
    assert owned(None, None, {"LLAMA_ARG_CACHE_TYPE_V": "f16"})
    assert not owned(None, None, {"LLAMA_ARG_CACHE_TYPE_K": "  "})


# --- KV bytes per type, per architecture path -----------------------------------------------------


def _bare(**attrs) -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    for name in (
        "_context_length",
        "_n_layers",
        "_n_kv_heads",
        "_n_heads",
        "_embedding_length",
        "_kv_key_length",
        "_kv_value_length",
        "_kv_lora_rank",
        "_sliding_window",
        "_sliding_window_pattern",
        "_ssm_inner_size",
        "_ssm_state_size",
        "_ssm_group_count",
        "_ssm_conv_kernel",
        "_full_attention_interval",
        "_key_length_mla",
        "_n_kv_heads_by_layer",
        "_kv_key_length_swa",
        "_kv_value_length_swa",
        "_indexer_key_length",
        "_compress_ratios",
        "_shared_kv_layers",
        "_nextn_predict_layers",
        "_architecture",
        "_kda_head_dim",
    ):
        setattr(backend, name, None)
    for name, value in attrs.items():
        setattr(backend, name, value)
    return backend


Q8 = 34 / 32
Q4 = 18 / 32
CTX = 65536


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_gqa_kv_bytes_follow_the_ggml_block_size(kv_type, bpe):
    b = _bare(_n_layers = 32, _n_heads = 32, _n_kv_heads = 8, _kv_key_length = 128, _kv_value_length = 128)
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == int(CTX * 32 * 8 * 256 * bpe)
    assert b._estimate_kv_cache_bytes(CTX, "f16") == CTX * 32 * 8 * 256 * 2


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_mla_prices_one_quantized_latent_and_no_v(kv_type, bpe):
    b = _bare(
        _n_layers = 61,
        _n_heads = 128,
        _n_kv_heads = 1,
        _kv_lora_rank = 512,
        _key_length_mla = 64,
        _kv_key_length = 576,
        _kv_value_length = 512,
    )
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == int(61 * CTX * 576 * bpe)
    assert b._kv_step_head_dims_ok()


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_hybrid_quantizes_only_the_attention_layers(kv_type, bpe):
    # Qwen3.5-style: 40 layers, one full-attention layer in 4; the recurrent state stays f32.
    b = _bare(
        _n_layers = 40,
        _n_heads = 16,
        _n_kv_heads = 2,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _ssm_inner_size = 4096,
        _ssm_state_size = 128,
        _ssm_group_count = 16,
        _ssm_conv_kernel = 4,
        _full_attention_interval = 4,
    )
    recurrent = b._mamba_recurrent_state_bytes(1)
    assert recurrent > 0
    attn = 10 * CTX * 2 * 512
    assert b._estimate_kv_cache_bytes(CTX, "f16") == attn * 2 + recurrent
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == int(attn * bpe) + recurrent


def test_hybrid_indexer_keys_follow_the_k_type():
    b = _bare(
        _architecture = "qwen4exp",
        _n_layers = 40,
        _n_heads = 16,
        _n_kv_heads = 2,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _ssm_inner_size = 4096,
        _ssm_state_size = 128,
        _ssm_group_count = 16,
        _ssm_conv_kernel = 4,
        _full_attention_interval = 4,
        _indexer_key_length = 128,
        _compress_ratios = [4],
    )
    recurrent = b._mamba_recurrent_state_bytes(1)
    attn = 10 * 2 * 512
    indexer = 10 * 128 * 2
    assert b._estimate_kv_cache_bytes(CTX, "q4_0") == int(CTX * (attn + indexer) * Q4) + recurrent


@pytest.mark.parametrize("kv_type,bpe", [("q8_0", Q8), ("q4_0", Q4)])
def test_swa_quantizes_both_the_window_and_the_global_layers(kv_type, bpe):
    pattern = [i % 6 != 5 for i in range(30)]  # five sliding layers, then one global
    b = _bare(
        _n_layers = 30,
        _n_heads = 16,
        _n_kv_heads = 8,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _kv_key_length_swa = 128,
        _kv_value_length_swa = 128,
        _sliding_window = 1024,
        _sliding_window_pattern = pattern,
    )
    f16 = b._estimate_kv_cache_bytes(CTX, "f16")
    assert b._estimate_kv_cache_bytes(CTX, kv_type) == pytest.approx(f16 * bpe / 2, rel = 1e-6)


def test_the_draft_kv_stays_at_its_own_type():
    # llama.cpp sizes every draft context from -ctkd/-ctvd (f16 by default), never from -ctk/-ctv;
    # the main step emits no draft type, so the draft price must not move with it.
    b = _bare(
        _n_layers = 41,
        _n_heads = 16,
        _n_kv_heads = 2,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _nextn_predict_layers = 1,
    )
    draft = b._mtp_draft_kv_bytes(CTX)
    assert draft == CTX * 2 * 512 * 2
    import inspect

    assert "cache_type_kv" not in inspect.signature(LlamaCppBackend._mtp_draft_kv_bytes).parameters


def test_head_dims_gate():
    assert _bare(_n_layers = 1, _kv_key_length = 128, _kv_value_length = 128)._kv_step_head_dims_ok()
    assert not _bare(_n_layers = 1, _kv_key_length = 80, _kv_value_length = 80)._kv_step_head_dims_ok()
    assert not _bare(
        _n_layers = 1,
        _kv_key_length = 256,
        _kv_value_length = 256,
        _kv_key_length_swa = 72,
    )._kv_step_head_dims_ok()
    # Legacy: embed // heads.
    assert _bare(_n_layers = 1, _embedding_length = 4096, _n_heads = 32)._kv_step_head_dims_ok()
    assert not _bare(_n_layers = 1)._kv_step_head_dims_ok()


# --- the stepped type is reported as Auto, never as a user choice -----------------------------------


def _runtime(backend) -> dict:
    from routes.inference import _llama_runtime_fields
    return _llama_runtime_fields(backend)


def test_a_stepped_type_is_reported_as_auto_with_the_applied_type_beside_it(tmp_path):
    backend, cmd = _plan(tmp_path, 20)
    assert _kv(cmd) == ("q8_0", "q8_0"), cmd

    assert backend.cache_type_kv is None
    assert backend.effective_cache_type_kv == "q8_0"
    assert backend.cache_type_kv_auto_stepped is True
    fields = _runtime(backend)
    # The frontend echoes cache_type_kv into the next load: it must stay the request.
    assert fields["cache_type_kv"] is None
    assert fields["effective_cache_type_kv"] == "q8_0"
    assert fields["cache_type_kv_auto_stepped"] is True


@pytest.mark.parametrize(
    "weights_gib,load_kwargs,requested,effective",
    [(2, {}, None, None), (30, dict(cache_type_kv = "q8_0"), "q8_0", "q8_0")],
    ids = ["f16_auto", "user_q8"],
)
def test_an_unstepped_load_reports_its_own_type(
    tmp_path, weights_gib, load_kwargs, requested, effective
):
    backend, _cmd = _plan(tmp_path, weights_gib, **load_kwargs)
    fields = _runtime(backend)
    assert fields["cache_type_kv"] == requested
    assert fields["effective_cache_type_kv"] == effective
    assert fields["cache_type_kv_auto_stepped"] is False


def test_the_same_settings_again_reuse_the_stepped_server(tmp_path):
    backend, _cmd = _plan(tmp_path, 20)
    # What the UI sends back after this load: the reported (requested) type.
    again = dataclasses.replace(backend.last_load_intent, cache_type_kv = backend.cache_type_kv)
    assert backend._runtime_matches_intent(again, None)
    # Asking for the stepped type by hand is a different request.
    pinned = dataclasses.replace(backend.last_load_intent, cache_type_kv = "q8_0")
    assert not backend._runtime_matches_intent(pinned, None)


def test_a_reload_with_the_reported_settings_still_steps(tmp_path):
    first, _cmd = _plan(tmp_path / "first", 30)
    assert first.effective_cache_type_kv == "q4_0"
    _second, cmd = _plan(tmp_path / "second", 30, cache_type_kv = first.cache_type_kv)
    assert _kv(cmd) == ("q4_0", "q4_0"), cmd


def test_the_kv_step_prefers_a_type_that_keeps_the_floor_on_the_gpu():
    # Qwen3.8-27B on a 15 GB T4: f16 reaches the 32K floor only by spilling (MTP off, 6.8 tok/s),
    # q8_0 still spills (8.7), q4_0 holds 32K on the GPU with MTP (13.1, 8K f16 with MTP: 14.2).
    plans = {None: 32768, "q8_0": 32768, "q4_0": 36864}
    spills = {None: True, "q8_0": True, "q4_0": False}
    pick = lambda **kw: lc._kv_step_pick(  # noqa: E731
        plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get, **kw
    )
    assert pick(resident_floor = 32768)[0] == "q4_0"
    # Without the reasoning floor the resident type must keep the pick's own context: here it does.
    assert pick()[0] == "q4_0"
    # A resident type under the floor never wins over the spilled plan.
    plans["q4_0"] = 24576
    assert pick(resident_floor = 32768)[0] is None
    # No spill information: today's pick.
    assert lc._kv_step_pick(plans.get, 131072, ("q8_0", "q4_0"))[0] is None


def test_the_kv_step_keeps_a_pick_that_does_not_spill():
    plans = {None: 65536, "q8_0": 131072, "q4_0": 131072}
    spills = {None: True, "q8_0": False, "q4_0": False}
    # q8_0 reaches the target on the GPU: the plain pick already, unchanged.
    assert lc._kv_step_pick(plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get)[0] == "q8_0"
    # A target reached by f16 on the GPU is never stepped.
    spills[None] = False
    plans[None] = 131072
    assert lc._kv_step_pick(plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get)[0] is None


def test_a_non_reasoning_model_never_trades_context_for_residency():
    # Without the floor, a resident type must keep the spilled pick's context.
    plans = {None: 131072, "q8_0": 98304, "q4_0": 120000}
    spills = {None: True, "q8_0": False, "q4_0": False}
    assert lc._kv_step_pick(plans.get, 131072, ("q8_0", "q4_0"), spills_at = spills.get)[0] is None
