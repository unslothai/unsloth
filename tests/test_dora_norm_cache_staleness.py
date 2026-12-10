# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import runpy
import sys
import warnings

import pytest
import torch

peft = pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora import dora as peft_dora  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def dora_mod(monkeypatch):
    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    monkeypatch.delenv("UNSLOTH_DORA_FACTORED_NORM", raising = False)
    monkeypatch.delenv("UNSLOTH_DORA_NORM_CACHE", raising = False)
    mod = _load("_unsloth_kernels_dora_staleness")
    assert mod.patch_peft_dora_factored_norm()
    assert mod._NORM_CACHE
    yield mod


def _layer(base = None):
    torch.manual_seed(14)
    if base is None:
        base = torch.nn.Linear(24, 16, dtype = torch.bfloat16)
    model = get_peft_model(
        torch.nn.Sequential(base),
        LoraConfig(
            r = 4,
            lora_alpha = 8,
            use_dora = True,
            target_modules = ["0"],
            init_lora_weights = False,
        ),
        autocast_adapter_dtype = False,
    )
    return model.base_model.model[0].eval()


def _fresh(mod, layer, x):
    mod._NORM_CACHE = False
    try:
        return layer(x)
    finally:
        mod._NORM_CACHE = True


@pytest.mark.parametrize("tracer", ["jit", "make_fx"])
def test_trace_on_a_warm_cache_records_the_norm(dora_mod, tracer):
    mod = dora_mod
    layer = _layer()
    x = torch.randn(3, 24, dtype = torch.bfloat16)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layer(x)
        hits = mod.STATS["norm_cached"]
        if tracer == "jit":
            traced = torch.jit.trace(layer, (x,), check_trace = False)
        else:
            from torch.fx.experimental.proxy_tensor import make_fx
            traced = make_fx(layer)(x)
        assert mod.STATS["norm_cached"] == hits
        layer.lora_B["default"].weight.mul_(2)
        expected = _fresh(mod, layer, x)
        assert torch.equal(traced(x), expected)


def test_vmap_over_the_base_weight(dora_mod):
    mod = dora_mod
    w = torch.randn(4, 6, dtype = torch.bfloat16)
    a = torch.randn(2, 6, dtype = torch.bfloat16)
    b = torch.randn(4, 2, dtype = torch.bfloat16)
    ws = torch.stack([w, 2 * w])
    out = torch.vmap(lambda wi: mod._dora_weight_norm(wi, a, b, wi, 1.0, torch.float32))(ws)
    ref = torch.stack([mod.factored_dora_weight_norm(wi, a, b, 1.0, torch.float32) for wi in ws])
    assert torch.equal(out, ref)
    assert not mod._NORM_ENTRIES


@pytest.mark.skipif(getattr(torch, "float8_e4m3fn", None) is None, reason = "torch without float8")
@pytest.mark.parametrize("scale_name", ["weight_scale_inv", "weight_scale"])
def test_fp8_scale_only_reload_invalidates_the_norm(dora_mod, scale_name):
    mod = dora_mod
    from unsloth.models import loader_utils

    fp8_linear = runpy.run_path(os.path.join(_ROOT, "tests", "test_dora_native_fp8.py"))[
        "_FP8Linear"
    ]
    base = fp8_linear(48, 32, (16, 16), scale_name = scale_name, per_row = scale_name == "weight_scale")
    assert loader_utils._patch_peft_for_native_fp8(torch.nn.Sequential(base))
    layer = _layer(base)
    x = torch.randn(2, 48, dtype = torch.bfloat16)
    base_layer = layer.get_base_layer()
    with torch.no_grad():
        layer(x)
        version = base_layer.weight._version
        base_layer.load_state_dict(
            {scale_name: getattr(base_layer, scale_name) * 1.5}, strict = False
        )
        assert base_layer.weight._version == version
        assert torch.equal(layer(x), _fresh(mod, layer, x))
        hits = mod.STATS["norm_cached"]
        layer(x)
        assert mod.STATS["norm_cached"] == hits + 1


def test_cache_off_installs_no_optimizer_hook(monkeypatch):
    from torch.optim import optimizer as optim_mod

    monkeypatch.setenv("UNSLOTH_DORA_NORM_CACHE", "0")
    off = _load("_unsloth_kernels_dora_hook_off")
    assert off._NORM_CACHE is False
    hooks = list(getattr(optim_mod, "_global_optimizer_post_hooks", {}).values())
    assert off._count_optimizer_step not in hooks


def test_inference_scale_bypasses_the_cache(dora_mod):
    mod = dora_mod
    torch.manual_seed(3)
    w, a, b = torch.randn(16, 24), torch.randn(4, 24), torch.randn(16, 4)
    with torch.inference_mode():
        scale = torch.ones(1)
    base = torch.nn.Module()
    base.weight = torch.nn.Parameter(w, requires_grad = False)
    base.weight_scale_inv = scale
    out = mod._dora_weight_norm(w, a, b, base, 1.0, torch.float32)
    assert torch.equal(out, mod.factored_dora_weight_norm(w, a, b, 1.0, torch.float32))


def test_explicit_invalidation_after_an_unversioned_write(dora_mod):
    # A .data write skips the version counter, so the cache key misses it; only the epoch catches it.
    mod = dora_mod
    layer = _layer()
    x = torch.randn(3, 24, dtype = torch.bfloat16)
    lora_B = layer.lora_B["default"].weight
    with torch.no_grad():
        layer(x)
        version = lora_B._version
        lora_B.data.mul_(3.0)
        assert lora_B._version == version
        stale = layer(x)
        fresh = _fresh(mod, layer, x)
        assert not torch.equal(stale, fresh)
        mod.invalidate_dora_norm_cache()
        computed = mod.STATS["norm"]
        assert torch.equal(layer(x), fresh)
        assert mod.STATS["norm"] == computed + 1
        hits = mod.STATS["norm_cached"]
        layer(x)
        assert mod.STATS["norm_cached"] == hits + 1


def test_frozen_base_norm_reused_within_a_step_and_evicted(dora_mod, monkeypatch):
    import gc

    mod = dora_mod
    torch.manual_seed(21)
    base = torch.nn.Module()
    base.weight = torch.nn.Parameter(torch.randn(32, 24, dtype = torch.bfloat16), requires_grad = False)
    lora_a = torch.nn.Parameter(torch.randn(4, 24, dtype = torch.bfloat16))
    lora_b = torch.nn.Parameter(torch.randn(32, 4, dtype = torch.bfloat16))

    calls = 0
    orig_vnorm = torch.linalg.vector_norm

    def counting_vnorm(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_vnorm(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "vector_norm", counting_vnorm)
    for _ in range(5):
        mod._OPTIMIZER_STEPS += 1
        for _ in range(2):
            with torch.no_grad():
                lora_a.mul_(1.05)
            got = mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 2.0, torch.bfloat16)
            monkeypatch.setattr(torch.linalg, "vector_norm", orig_vnorm)
            ref = mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 2.0, torch.bfloat16)
            monkeypatch.setattr(torch.linalg, "vector_norm", counting_vnorm)
            assert torch.equal(got, ref)
    assert calls == 5

    bw_id = id(base.weight)
    assert bw_id in mod._BASE_NORM_ENTRIES
    cached_copy = mod._BASE_NORM_ENTRIES[bw_id][3].clone()
    _ = mod.factored_dora_weight_norm(
        base.weight, lora_a, lora_b, 2.0, torch.bfloat16, base_norm = mod._BASE_NORM_ENTRIES[bw_id][3]
    )
    assert torch.equal(mod._BASE_NORM_ENTRIES[bw_id][3], cached_copy)

    del base
    gc.collect()
    assert bw_id not in mod._BASE_NORM_ENTRIES


def test_unversioned_write_to_frozen_base_is_seen_after_an_optimizer_step(dora_mod):
    mod = dora_mod
    torch.manual_seed(25)
    base = torch.nn.Module()
    base.weight = torch.nn.Parameter(torch.randn(16, 24, dtype = torch.bfloat16), requires_grad = False)
    lora_a = torch.nn.Parameter(torch.randn(4, 24, dtype = torch.bfloat16))
    lora_b = torch.nn.Parameter(torch.randn(16, 4, dtype = torch.bfloat16))
    mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16)
    version = base.weight._version
    base.weight.data.mul_(3.0)
    assert base.weight._version == version
    mod._OPTIMIZER_STEPS += 1
    assert torch.equal(
        mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16),
        mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 1.0, torch.bfloat16),
    )


def test_unfrozen_base_weight_bypasses_base_norm_cache(dora_mod, monkeypatch):
    mod = dora_mod
    torch.manual_seed(22)
    base = torch.nn.Module()
    base.weight = torch.nn.Parameter(torch.randn(16, 24, dtype = torch.bfloat16), requires_grad = True)
    lora_a = torch.nn.Parameter(torch.randn(4, 24, dtype = torch.bfloat16))
    lora_b = torch.nn.Parameter(torch.randn(16, 4, dtype = torch.bfloat16))

    calls = 0
    orig_vnorm = torch.linalg.vector_norm

    def counting_vnorm(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_vnorm(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "vector_norm", counting_vnorm)
    for _ in range(3):
        mod._OPTIMIZER_STEPS += 1
        base.weight.data.mul_(1.1)
        got = mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16)
        monkeypatch.setattr(torch.linalg, "vector_norm", orig_vnorm)
        ref = mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 1.0, torch.bfloat16)
        monkeypatch.setattr(torch.linalg, "vector_norm", counting_vnorm)
        assert torch.equal(got, ref)
    assert calls == 3
    assert id(base.weight) not in mod._BASE_NORM_ENTRIES


def test_refrozen_base_does_not_reuse_a_pre_unfreeze_norm(dora_mod):
    mod = dora_mod
    torch.manual_seed(24)
    w = torch.nn.Parameter(torch.randn(16, 24, dtype = torch.bfloat16), requires_grad = False)
    a = torch.randn(4, 24, dtype = torch.bfloat16)
    b = torch.randn(16, 4, dtype = torch.bfloat16)
    mod._dora_weight_norm(w, a, b, w, 1.0, torch.bfloat16)
    assert id(w) in mod._BASE_NORM_ENTRIES
    w.requires_grad_(True)
    mod._OPTIMIZER_STEPS += 1
    mod._dora_weight_norm(w, a, b, w, 1.0, torch.bfloat16)
    w.data.mul_(3.0)
    w.requires_grad_(False)
    mod._OPTIMIZER_STEPS += 1
    got = mod._dora_weight_norm(w, a, b, w, 1.0, torch.bfloat16)
    assert torch.equal(got, mod.factored_dora_weight_norm(w, a, b, 1.0, torch.bfloat16))


def test_base_norm_cache_invalidation_and_kill_switch(dora_mod, monkeypatch):
    mod = dora_mod
    torch.manual_seed(23)
    base = torch.nn.Module()
    base.weight = torch.nn.Parameter(torch.randn(16, 24, dtype = torch.bfloat16), requires_grad = False)
    base.weight_scale_inv = torch.ones(1)
    lora_a = torch.nn.Parameter(torch.randn(4, 24, dtype = torch.bfloat16))
    lora_b = torch.nn.Parameter(torch.randn(16, 4, dtype = torch.bfloat16))

    _ = mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16)
    base.weight.mul_(1.5)
    mod._OPTIMIZER_STEPS += 1
    assert torch.equal(
        mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16),
        mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 1.0, torch.bfloat16),
    )
    base.weight_scale_inv.mul_(2.0)
    mod._OPTIMIZER_STEPS += 1
    assert torch.equal(
        mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16),
        mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 1.0, torch.bfloat16),
    )
    ver = base.weight._version
    base.weight.data.mul_(0.5)
    assert base.weight._version == ver
    mod.invalidate_dora_norm_cache()
    mod._OPTIMIZER_STEPS += 1
    assert torch.equal(
        mod._dora_weight_norm(base.weight, lora_a, lora_b, base, 1.0, torch.bfloat16),
        mod.factored_dora_weight_norm(base.weight, lora_a, lora_b, 1.0, torch.bfloat16),
    )
    monkeypatch.setenv("UNSLOTH_DORA_BASE_NORM_CACHE", "0")
    off = _load("_unsloth_kernels_dora_base_norm_off")
    assert off._BASE_NORM_CACHE is False
