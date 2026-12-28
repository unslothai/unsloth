# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""UNSLOTH_FP4_CACHE=1 on CPU with plain transformers: a repeat load reads the same weights back bitwise."""

import glob
import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load(rel, name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


oq = _load("unsloth/models/onthefly_quant.py", "_g_onthefly_quant")
_LINEARS = 14  # 2 layers x (q, k, v, o, gate, up, down)


class _Routed(torch.nn.Linear):
    pass


@pytest.fixture
def cpu_hook(monkeypatch, tmp_path):
    if not oq._install_hooks():
        pytest.skip(
            reason = "transformers without _load_pretrained_model: no load hook to cache through"
        )
    monkeypatch.setattr(oq, "_QUANT_DEVICES", ("cuda", "xpu", "cpu"))
    monkeypatch.setattr(
        oq, "_routed_linear_parts", lambda: (_Routed, lambda: None, lambda self, x: x)
    )
    monkeypatch.setattr(oq, "_skip_names", lambda: ["lm_head", "mlp.gate", "router"])
    monkeypatch.setattr(oq, "_architecture_skips", lambda config: [])
    monkeypatch.setattr(oq, "_FP4_CACHE_WARNED", set())
    monkeypatch.setenv("UNSLOTH_FP4_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_FP4_CACHE_DIR", str(tmp_path / "fp4_cache"))
    calls = [0]
    from unsloth.kernels import fp4_quantize as fq

    quantize = fq.fp4_quantize_weight

    def counting(
        weight,
        fmt,
        method = None,
    ):
        calls[0] += 1
        return quantize(weight, fmt, method)

    monkeypatch.setattr(fq, "fp4_quantize_weight", counting)
    return calls


@pytest.fixture
def tiny_dense(tmp_path):
    import _onthefly_fp4_case as case
    return case.build(str(tmp_path / "dense"))


def _packed(fmt, path):
    from transformers import AutoModelForCausalLM

    oq.onthefly_fp4_stats(reset = True)
    with oq.onthefly_fp4_loading(fmt):
        model = AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16)
    out = {}
    for name, module in model.named_modules():
        if type(module) is _Routed:
            out[name] = [module.weight_packed, module.weight_scale, module.weight_global_scale]
    return out, oq.onthefly_fp4_stats()


def _equal(a, b):
    assert a.keys() == b.keys() and len(a) == _LINEARS
    for name in a:
        for x, y in zip(a[name], b[name]):
            assert x.dtype == y.dtype and torch.equal(x.reshape(-1), y.reshape(-1)), name


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_second_load_reads_the_cache_bitwise(cpu_hook, tiny_dense, fmt, tmp_path):
    calls = cpu_hook
    first, s1 = _packed(fmt, tiny_dense)
    assert calls[0] == _LINEARS
    assert (s1["cache_hits"], s1["cache_misses"], s1["cache_writes"]) == (0, _LINEARS, _LINEARS)
    assert len(glob.glob(str(tmp_path / "fp4_cache" / "*" / "part-*.safetensors"))) == 1
    second, s2 = _packed(fmt, tiny_dense)
    assert calls[0] == _LINEARS
    assert (s2["cache_hits"], s2["cache_misses"], s2["cache_writes"]) == (_LINEARS, 0, 0)
    assert s2["linear"] == _LINEARS
    _equal(first, second)


def test_formats_and_methods_do_not_share_entries(cpu_hook, tiny_dense, monkeypatch):
    _packed("nvfp4", tiny_dense)
    _, s = _packed("mxfp4", tiny_dense)
    assert s["cache_hits"] == 0
    monkeypatch.setenv("UNSLOTH_NVFP4_WEIGHT_QUANT", "max6")
    _, s = _packed("nvfp4", tiny_dense)
    assert s["cache_hits"] == 0


def test_changed_checkpoint_is_requantized(cpu_hook, tiny_dense):
    from transformers import AutoModelForCausalLM

    calls = cpu_hook
    _packed("nvfp4", tiny_dense)
    model = AutoModelForCausalLM.from_pretrained(tiny_dense, dtype = torch.bfloat16)
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight.mul_(2)
    model.save_pretrained(tiny_dense)
    before = calls[0]
    fresh = AutoModelForCausalLM.from_pretrained(tiny_dense, dtype = torch.bfloat16)  # noqa: F841
    got, s = _packed("nvfp4", tiny_dense)
    assert s["cache_hits"] == 0 and calls[0] - before == _LINEARS


def test_stale_entry_fails_the_content_guard(cpu_hook, tiny_dense, monkeypatch):
    # Same identity, different weights: an in-place edit the identity cannot see.
    calls = cpu_hook
    _packed("nvfp4", tiny_dense)
    real_get = oq._FP4CacheParts.get

    def get(self, name, weight):
        if name == "model.layers.0.self_attn.q_proj":
            weight = weight.clone()
            weight[0, 0] += 1.0
        return real_get(self, name, weight)

    monkeypatch.setattr(oq._FP4CacheParts, "get", get)
    before = calls[0]
    _, s = _packed("nvfp4", tiny_dense)
    assert s["cache_stale"] == 1 and s["cache_hits"] == _LINEARS - 1 and calls[0] - before == 1
    assert s["cache_writes"] == 1


def test_explicit_state_dict_is_never_cached(cpu_hook, tiny_dense, tmp_path):
    from transformers import AutoConfig, AutoModelForCausalLM

    calls = cpu_hook
    config = AutoConfig.from_pretrained(tiny_dense)
    config._commit_hash = "0" * 40  # a Hub config: repo + commit would otherwise key the cache
    dense = AutoModelForCausalLM.from_pretrained(tiny_dense, dtype = torch.bfloat16)
    cls, sd = type(dense), dense.state_dict()
    for _ in range(2):
        oq.onthefly_fp4_stats(reset = True)
        with oq.onthefly_fp4_loading("nvfp4"):
            cls.from_pretrained(None, config = config, state_dict = sd, dtype = torch.bfloat16)
        s = oq.onthefly_fp4_stats()
        assert s["linear"] == _LINEARS and s["cache_hits"] == s["cache_writes"] == 0
    assert calls[0] == 2 * _LINEARS
    assert not os.path.exists(tmp_path / "fp4_cache")


def test_kill_switch_never_touches_disk(cpu_hook, tiny_dense, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_FP4_CACHE", "0")
    calls = cpu_hook
    _packed("nvfp4", tiny_dense)
    _, s = _packed("nvfp4", tiny_dense)
    assert calls[0] == 2 * _LINEARS and s["cache_hits"] == s["cache_writes"] == 0
    assert not os.path.exists(tmp_path / "fp4_cache")


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FP4_CACHE", raising = False)
    assert oq._fp4_cache_enabled() is False


def test_corrupt_part_warns_once_and_quantizes(cpu_hook, tiny_dense, tmp_path, capsys):
    calls = cpu_hook
    first, _ = _packed("nvfp4", tiny_dense)
    (part,) = glob.glob(str(tmp_path / "fp4_cache" / "*" / "part-*.safetensors"))
    with open(part, "r+b") as f:
        f.seek(0)
        f.write(b"\xff" * 64)
    before = calls[0]
    second, s = _packed("nvfp4", tiny_dense)
    assert calls[0] - before == _LINEARS and s["cache_hits"] == 0
    assert "FP4 conversion cache" in capsys.readouterr().out
    _equal(first, second)
    _, s = _packed("nvfp4", tiny_dense)
    assert s["cache_hits"] == _LINEARS


def test_truncated_tensor_data_falls_back(cpu_hook, tiny_dense, tmp_path):
    calls = cpu_hook
    first, _ = _packed("nvfp4", tiny_dense)
    (part,) = glob.glob(str(tmp_path / "fp4_cache" / "*" / "part-*.safetensors"))
    size = os.path.getsize(part)
    with open(part, "r+b") as f:
        f.truncate(size // 2)
    before = calls[0]
    second, s = _packed("nvfp4", tiny_dense)
    assert calls[0] - before == _LINEARS
    _equal(first, second)
