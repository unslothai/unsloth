# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Packed GDN: fla's fwd / bwd signature is read once per function, not on every layer call."""

import importlib.util
import os
import sys

import pytest

torch = pytest.importorskip("torch")

_PATH = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models", "_gdn_op.py")


def _load():
    spec = importlib.util.spec_from_file_location("_ugdn_sigcache._gdn_op", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_varlen_kwargs_reads_each_signature_once(monkeypatch):
    mod = _load()
    calls = []
    real = mod.inspect.signature

    def counting(fn, *args, **kwargs):
        calls.append(fn)
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(mod.inspect, "signature", counting)

    def fwd(
        q,
        k,
        v,
        cu_seqlens = None,
    ):  # an fla build without chunk_indices
        return q

    def bwd(
        q,
        do,
        cu_seqlens = None,
    ):
        return q

    cu = torch.tensor([0, 3, 8], dtype = torch.int32)
    for _ in range(5):
        assert mod._varlen_kwargs(fwd, cu) == {"cu_seqlens": cu}
        assert mod._varlen_kwargs(bwd, cu) == {"cu_seqlens": cu}
        assert mod._varlen_kwargs(fwd, None) == {}
    assert calls == [fwd, bwd], calls
