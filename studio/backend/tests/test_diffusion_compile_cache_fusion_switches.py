# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Switches read after compile_cache.begin() (run_speed_layer's installs and patch stages, the first trace) are
invisible to the module tree, so the key has to carry them. Each keys apart exactly when its reader leaves its default;
an unset or default value keeps today's key byte for byte."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from core.inference import diffusion_compile_cache as cc  # noqa: E402
from core.inference import diffusion_convrot_quant as cq  # noqa: E402
from core.inference import diffusion_dynamic_text as dyn  # noqa: E402
from core.inference import diffusion_flux_convrot_fused as fused  # noqa: E402
from core.inference import diffusion_int8_cutlass as cut  # noqa: E402
from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_merged_quant_linear as mql  # noqa: E402
from core.inference import diffusion_moss_fused as moss  # noqa: E402
from core.inference import diffusion_native_w8a8_cuda as native  # noqa: E402
from core.inference import diffusion_qwenimage21_dense_fused as q21_dense  # noqa: E402
from core.inference import diffusion_qwenimage21_fused as q21_fused  # noqa: E402
from core.inference import diffusion_qwenimage21_qkrope as q21_qkrope  # noqa: E402
from core.inference import diffusion_zimage_fused as zimage  # noqa: E402
from core.inference.diffusion_autoopt import patches  # noqa: E402

_FP_KW = dict(
    family = "flux.3",
    dtype = "torch.bfloat16",
    attention_backend = "_native_cudnn",
    compile_kwargs = {"fullgraph": True, "dynamic": True, "mode": "default"},
)


def _slice_fix_on():
    # install_slice_identity_fix's own gate, before it touches Dynamo
    import os
    return (os.environ.get(dyn.SLICE_IDENTITY_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _mlp_fast_actq_on():
    # diffusion_int8_fused.install's read (it stores the result in a global for the traced forward)
    import os

    from core.inference import diffusion_int8_fused as i8f
    return (os.environ.get(i8f.MLP_FAST_ACT_QUANT_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _patch_kill(name):
    return lambda: patches._env_off(name)


# name -> the reader's own decision for the current environment
_READERS = {
    "UNSLOTH_DIFFUSION_MERGED_QUANT_LINEARS": mql._mode,
    "UNSLOTH_DIFFUSION_SHARED_FP8_ACT_QUANT": mql.shared_disabled,
    "UNSLOTH_DIFFUSION_FLUX_CONVROT_FUSED": fused.flux_convrot_fused_disabled,
    "UNSLOTH_DIFFUSION_FLUX3_SPAN_FUSED": fused.span_single_enabled,
    "UNSLOTH_DIFFUSION_FLUX3_FUSED_QKV": fused.fused_qkv_disabled,
    "UNSLOTH_DIFFUSION_FLUX1_GELU_FUSED": lambda: cq._env_mode(cq.GELU_FUSED_ENV),
    "UNSLOTH_DIFFUSION_Q21_CONVROT_FUSED": q21_fused.q21_convrot_fused_disabled,
    "UNSLOTH_DIFFUSION_Q21_DENSE_FUSED": q21_dense.disabled,
    "UNSLOTH_QWEN21_FUSED_QKROPE": q21_qkrope.enabled,
    "UNSLOTH_DIFFUSION_ZIMAGE_SWIGLU": zimage.zimage_swiglu_disabled,
    "UNSLOTH_DIFFUSION_MOSS_FUSED": moss.moss_fused_disabled,
    "UNSLOTH_DIFFUSION_MOSS_FUSED_QKV": lambda: moss._off(moss.MOSS_FUSED_QKV_ENV),
    "UNSLOTH_DIFFUSION_MOSS_SHARED_QKV": lambda: moss._off(moss.MOSS_SHARED_QKV_ENV),
    # moss_fused reads off words, situ_arch_ok reads force: together the tri-state
    "UNSLOTH_DIFFUSION_MOSS_SITU_FUSED": lambda: (
        moss._off(moss.MOSS_SITU_FUSED_ENV),
        cq._env_mode(cq.SITU_FUSED_ENV) == "force",
    ),
    "UNSLOTH_DIFFUSION_MOSS_QK_ROPE": lambda: moss._on(moss.MOSS_QK_ROPE_ENV),
    "UNSLOTH_DIFFUSION_INT8_MLP_FAST_ACT_QUANT": _mlp_fast_actq_on,
    "UNSLOTH_DIFFUSION_INT8_SWIGLU_STREAMED": gemm.swiglu_streamed_enabled,
    "UNSLOTH_DIFFUSION_INT8_ROTQUANT_H16": lambda: cq._env_mode(cq.INT8_ROTQUANT_H16_ENV),
    "UNSLOTH_DIFFUSION_INT8_ROTQUANT_SWIGLU": lambda: cq._env_mode(cq.INT8_ROTQUANT_SWIGLU_ENV),
    "UNSLOTH_DIFFUSION_INT8_ROTQUANT_PRODUCER": lambda: cq._env_mode(cq.INT8_ROTQUANT_PRODUCER_ENV),
    "UNSLOTH_DIFFUSION_INT8_CUTLASS": cut.mode,
    "UNSLOTH_DIFFUSION_INT8_CUTLASS_TRACED": cut.traced_disabled,
    "UNSLOTH_NATIVE_INT8_ROTQ": native.disabled,
    "UNSLOTH_NATIVE_INT8_GEMM": native.gemm_disabled,
    "UNSLOTH_DIFFUSION_SLICE_IDENTITY_FIX": _slice_fix_on,
    **{
        name: _patch_kill(name)
        for name in (
            "UNSLOTH_DIFFUSION_PATCH_EAGER_FUSIONS",
            "UNSLOTH_DIFFUSION_PATCH_ARCH_FUSIONS",
            "UNSLOTH_DIFFUSION_PATCH_FLUX2_ROPE",
            "UNSLOTH_DIFFUSION_PATCH_QWENIMAGE21_REAL_ROPE",
            "UNSLOTH_DIFFUSION_PATCH_QWENIMAGE_REAL_ROPE",
            "UNSLOTH_DIFFUSION_PATCH_ZIMAGE_FUSED",
            "UNSLOTH_DIFFUSION_PATCH_QWENIMAGE21_FUSED",
            "UNSLOTH_DIFFUSION_PATCH_QWENIMAGE21_DENSE_FUSED",
            "UNSLOTH_DIFFUSION_PATCH_QWENIMAGE21_QKROPE",
            "UNSLOTH_DIFFUSION_PATCH_FLUX_CONVROT_FUSED",
            "UNSLOTH_DIFFUSION_PATCH_MOSS_FUSED",
        )
    },
}
_VALUES = (
    "",
    " ",
    "0",
    "off",
    "OFF",
    "false",
    "no",
    "none",
    "1",
    "on",
    "true",
    "yes",
    "force",
    "auto",
    "junk",
    " Off ",
)


def _model():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64, bias = False), nn.LayerNorm(64))
    return m.to(torch.bfloat16)


def _key(m):
    return cc.cache_key(
        cc.environment_fingerprint(),
        cc.model_fingerprint(transformer = m, quant = "fp8", **_FP_KW),
    )


@pytest.fixture(autouse = True)
def _clean_switches(monkeypatch):
    for name in cc._GRAPH_SWITCHES:
        monkeypatch.delenv(name, raising = False)


def test_every_post_begin_patch_switch_is_keyed():
    """Both switches of each patch installed after begin() (pre_int8 / pre_compile), and the registry kill switch of
    every patch whose own switch is keyed, so a new patch cannot slip past the key."""
    missing = []
    for spec in patches.specs():
        post_begin = spec.stage in ("pre_int8", "pre_compile")
        for name in (spec.env, spec.kill_env):
            if (
                name
                and (post_begin or spec.env in cc._GRAPH_SWITCHES)
                and name not in cc._GRAPH_SWITCHES
            ):
                missing.append((spec.stage, spec.name, name))
    assert missing == []
    assert set(_READERS) <= set(cc._GRAPH_SWITCHES)


@pytest.mark.parametrize("name", sorted(_READERS))
def test_the_key_moves_exactly_when_the_reader_leaves_its_default(monkeypatch, name):
    reader = _READERS[name]
    m = _model()
    k0, default = _key(m), reader()
    keys_by_state: dict = {}
    for value in _VALUES:
        monkeypatch.setenv(name, value)
        state, key = reader(), _key(m)
        assert (key == k0) is (state == default), (name, value, state)
        assert (name in cc.graph_switches()) is (state != default), (name, value)
        keys_by_state.setdefault(state, set()).add(key)
    # every reader state has one key, and different states never share one
    assert all(len(keys) == 1 for keys in keys_by_state.values()), keys_by_state
    flat = [next(iter(keys)) for keys in keys_by_state.values()]
    assert len(set(flat)) == len(flat)


def test_every_switch_unset_or_at_its_default_keeps_the_default_key(monkeypatch):
    m = _model()
    k0 = _key(m)
    fp0 = cc.model_fingerprint(transformer = m, quant = "fp8", **_FP_KW)
    assert "switches" not in fp0
    for name in _READERS:
        monkeypatch.setenv(name, cc._GRAPH_SWITCHES[name].partition(":")[2])
    assert cc.graph_switches() == {}
    assert _key(m) == k0
    assert cc.model_fingerprint(transformer = m, quant = "fp8", **_FP_KW) == fp0


def test_a_default_bundle_is_a_miss_for_a_switched_run_and_survives_it(monkeypatch, tmp_path):
    """The kill-switch arm neither loads nor overwrites the default bundle."""
    store: dict = {"loaded": []}
    monkeypatch.setattr(
        torch.compiler, "save_cache_artifacts", lambda: (b"artifacts", object()), raising = False
    )
    monkeypatch.setattr(
        torch.compiler,
        "load_cache_artifacts",
        lambda data: store["loaded"].append(data) or object(),
        raising = False,
    )
    monkeypatch.setenv(cc._ENV_DIR, str(tmp_path))
    monkeypatch.setenv(cc._ENV_MODE, "1")
    default = cc.begin(transformer = _model(), quant = "fp8", **_FP_KW)
    assert default is not None and not default.hit
    assert cc.save(default) is True
    cc.restore(default)
    for name in _READERS:
        monkeypatch.setenv(name, "1" if cc._GRAPH_SWITCHES[name] == "flag:off" else "0")
        off = cc.begin(transformer = _model(), quant = "fp8", **_FP_KW)
        assert off is not None and not off.hit and off.key != default.key, name
        cc.restore(off)
        monkeypatch.delenv(name)
    assert store["loaded"] == []
    again = cc.begin(transformer = _model(), quant = "fp8", **_FP_KW)
    assert again is not None and again.hit and again.key == default.key
    cc.restore(again)
