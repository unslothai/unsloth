# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Blocks with softcapped attention (Gemma-2) keep Inductor's Python wrapper: under the C++ wrapper they
grew allocated memory every step until out of memory. CPU only: torch.compile is faked and the module is
loaded by file path."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_CPP_WRAPPER",
        "UNSLOTH_BLOCK_CPP_WRAPPER_AFTER",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS", "0")


def _load():
    spec = importlib.util.spec_from_file_location("_u_block_compile_softcap", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod._install_cpp_wrapper_param_fix = lambda: True
    mod._cpp_wrapper_steps_left = lambda: 10**6
    mod._CPP_WRAPPER_REASON = None
    mod._CPP_WRAPPER_AFTER = 0
    return mod


def _run(monkeypatch, softcap, name):
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        cpp = bool((kwargs.get("options") or {}).get("cpp_wrapper"))
        probe = getattr(fn, "__name__", "") == "_cpp_wrapper_probe_fn"

        def compiled(*args, **kw):
            calls.append("probe" if probe else "cpp" if cpp else "python")
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = type(name, (torch.nn.Module,), {})

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.proj = torch.nn.Linear(8, 8)
        self.self_attn = types.SimpleNamespace(
            config = types.SimpleNamespace(attn_logit_softcapping = softcap)
        )

    cls.__init__ = __init__
    cls.forward = (
        lambda self, hidden_states, attention_mask = None: self.proj(hidden_states) + hidden_states
    )
    M._wrap(cls, dict(M._COMPILE_OPTIONS))
    layer = cls()
    with torch.no_grad():
        for _ in range(4):
            layer(torch.randn(2, 4, 8))
    return M, calls


def test_softcapped_attention_keeps_the_python_wrapper(monkeypatch, capsys):
    M, calls = _run(monkeypatch, 50.0, "Gemma2DecoderLayer")
    assert calls and set(calls) == {"python"}, calls
    assert M.CPP_WRAPPER_STATS["regions"] == 0
    assert "softcapped attention" in capsys.readouterr().out


def test_attention_without_softcap_still_switches(monkeypatch):
    M, calls = _run(monkeypatch, None, "Gemma3DecoderLayer")
    assert "cpp" in calls, calls
    assert M.CPP_WRAPPER_STATS["regions"] == 1


def test_a_softcapped_layer_never_reuses_the_class_region(monkeypatch):
    """Same class, uncapped layer builds the shared C++ region first: the capped layer still runs Python."""
    M = _load()
    calls = []

    def fake_compile(fn, **kwargs):
        cpp = bool((kwargs.get("options") or {}).get("cpp_wrapper"))
        probe = getattr(fn, "__name__", "") == "_cpp_wrapper_probe_fn"

        def compiled(*args, **kw):
            calls.append("probe" if probe else "cpp" if cpp else "python")
            return fn(*args, **kw)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    cls = type("MixedDecoderLayer", (torch.nn.Module,), {})

    def __init__(self, softcap):
        torch.nn.Module.__init__(self)
        self.proj = torch.nn.Linear(8, 8)
        self.self_attn = types.SimpleNamespace(
            config = types.SimpleNamespace(attn_logit_softcapping = softcap)
        )

    cls.__init__ = __init__
    cls.forward = lambda self, hidden_states, attention_mask = None: (
        self.proj(hidden_states) + hidden_states
    )
    M._wrap(cls, dict(M._COMPILE_OPTIONS))
    plain_layer, capped_layer = cls(None), cls(50.0)
    with torch.no_grad():
        for _ in range(3):
            plain_layer(torch.randn(2, 4, 8))
        assert "cpp" in calls, calls
        del calls[:]
        for _ in range(3):
            capped_layer(torch.randn(2, 4, 8))
    assert calls and set(calls) == {"python"}, calls
