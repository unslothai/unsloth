# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""diffusion_native_w8a8_cuda's load-time probe verdicts (rotation + quant tiles, RMSNorm prologue, native-epilogue
GEMM, residual / GELU folds, sm_120 TMA tile and its folds) persist per card (diffusion_probe_cache): a returning
process arms the same routes without one probe launch; an UNSLOTH_NATIVE_INT8_* or TMA switch flip, a source change or
the cache off switch re-probes, and an out-of-memory probe is never stored. CPU only (card, kernels and launches faked)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_convrot_quant as cq
from core.inference import diffusion_int8_gemm as g8
from core.inference import diffusion_native_w8a8_cuda as mod
from core.inference import diffusion_probe_cache as pc

_ROTQ = ((128, 32, 8, 3), ((1, 2048, (64, 32, 4, 2)),))
_GEMM_CFG = (128, 128, 64, 8, 4, 4)
_TMA = (128, 128, 64, 8, 4, 4)
_ENVS = (
    "UNSLOTH_NATIVE_INT8_ROTQ",
    "UNSLOTH_NATIVE_INT8_ROTQ_SHARE",
    "UNSLOTH_NATIVE_INT8_GEMM",
    "UNSLOTH_NATIVE_INT8_FUSE_GELU",
    "UNSLOTH_NATIVE_INT8_FUSE_NORM",
    "UNSLOTH_NATIVE_INT8_FUSE_RESIDUAL",
    "UNSLOTH_DIFFUSION_INT8_GEMM_TMA",
    "UNSLOTH_DIFFUSION_INT8_ROTQUANT",
    "UNSLOTH_DIFFUSION_INT8_GEMM",
    "UNSLOTH_DIFFUSION_PROBE_CACHE",
)


def _fresh_state() -> dict:
    return {
        "devices": {},
        "on": {},
        "tiles": {},
        "op": None,
        "calls": 0,
        "logged": set(),
        "gemm": {},
        "gemm_cfg": {},
        "res": {},
        "act": {},
        "tma": {},
        "tma_res": {},
        "tma_act": {},
        "pro": {},
    }


@pytest.fixture
def card(monkeypatch, tmp_path):
    for name in _ENVS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    import core.inference.rocm_bf16 as rb

    monkeypatch.setattr(rb, "is_rocm_torch", lambda t: False)
    monkeypatch.setattr(cq, "_triton_ok", lambda: True)
    monkeypatch.setattr(cq, "_kernels", lambda: object())
    monkeypatch.setattr(cq, "rotquant_mode", lambda: "auto")
    monkeypatch.setattr(cq, "rotq_k_tiles", lambda cap: _ROTQ[1])
    monkeypatch.setattr(cq, "_ROTQ_CONFIG", {(12, 0): _ROTQ[0]})
    for name in ("_op", "_norm_op", "_gemm_op", "_gemm_res_op", "_gemm_gelu_op"):
        monkeypatch.setattr(mod, name, lambda: object())
    monkeypatch.setattr(g8, "_kernels", lambda: object())
    monkeypatch.setattr(g8, "_triton_version_ok", lambda version = None: True)
    monkeypatch.setattr(g8, "device_config", lambda index: _GEMM_CFG)
    monkeypatch.setattr(g8, "tma_config", lambda cap: _TMA if g8.tma_enabled() else None)
    monkeypatch.setattr(g8, "_cfg_extra", lambda index = None: {"libdevice": "x", "ptxas": "13.0"})
    monkeypatch.setattr(pc, "_cache_file", lambda: tmp_path / "diffusion_quant_probe.json")
    # the real env part of the key: every UNSLOTH_NATIVE_INT8_* / UNSLOTH_DIFFUSION_* switch set in the environment
    monkeypatch.setattr(
        pc, "fingerprint", lambda c: {"card": c, "uuid": "GPU-t", "env": pc._env_switches()}
    )

    state = {"runs": [], "oom": set()}

    def counted(name, result):
        def probe(*a, **k):
            state["runs"].append(name)
            if name in state["oom"]:
                raise torch.OutOfMemoryError("CUDA out of memory (faked)")
            return result() if callable(result) else result

        return probe

    monkeypatch.setattr(mod, "_probe", counted("rotq", lambda: _ROTQ))
    monkeypatch.setattr(
        mod, "_pro_probe", counted("pro", lambda: {"norm": mod.fold_enabled("norm")})
    )
    monkeypatch.setattr(mod, "_res_probe", counted("res", True))
    monkeypatch.setattr(mod, "_act_probe", counted("act", True))
    monkeypatch.setattr(mod, "_tma_probe", counted("tma", _TMA))
    monkeypatch.setattr(
        mod, "_tma_fold_probe", counted("tma_fold", lambda: mod._STATE["tma"].get(0) is not None)
    )
    out = torch.zeros(2, 2, dtype = torch.bfloat16)

    def cases(index):
        state["runs"].append("gemm")
        a = torch.zeros(2, 2, dtype = torch.int8)
        yield a, a, torch.ones(2, 1), torch.ones(2), None, _GEMM_CFG

    def launch(*a, **k):
        state["runs"].append("gemm_launch")
        return out

    monkeypatch.setattr(mod, "_gemm_probe_cases", cases)
    monkeypatch.setattr(g8, "_launch", launch)
    monkeypatch.setattr(mod, "reference_gemm", lambda *a, **k: out)
    monkeypatch.setattr(mod, "_STATE", _fresh_state())
    if hasattr(mod, "_SOURCE_DIGEST"):
        monkeypatch.setattr(mod, "_SOURCE_DIGEST", [])
    return state


def _new_process(monkeypatch, state):
    monkeypatch.setattr(mod, "_STATE", _fresh_state())
    if hasattr(mod, "_SOURCE_DIGEST"):
        monkeypatch.setattr(mod, "_SOURCE_DIGEST", [])
    state["runs"].clear()


def _armed() -> dict:
    s = mod._STATE
    return {
        k: dict(s[k])
        for k in (
            "devices",
            "on",
            "tiles",
            "gemm",
            "gemm_cfg",
            "res",
            "act",
            "tma",
            "tma_res",
            "tma_act",
            "pro",
        )
    }


def _load(monkeypatch, state) -> tuple:
    _new_process(monkeypatch, state)
    assert mod.prepare(torch.device("cuda", 0))
    mod._tma_load_retry(0)
    return list(state["runs"]), _armed()


def test_returning_process_arms_every_route_without_probing(monkeypatch, card):
    runs1, armed1 = _load(monkeypatch, card)
    assert {"rotq", "pro", "gemm", "res", "act", "tma", "tma_fold"} <= set(runs1)
    assert (
        armed1["tma"] == {0: _TMA}
        and armed1["tma_res"] == {0: True}
        and armed1["tma_act"] == {0: True}
    )
    assert armed1["res"] == {0: True} and armed1["act"] == {0: True} and armed1["gemm"] == {0: True}
    runs2, armed2 = _load(monkeypatch, card)
    assert runs2 == []  # no probe, no case built, no launch
    assert armed2 == armed1


def test_mismatch_verdicts_persist_too(monkeypatch, card):
    monkeypatch.setattr(mod, "_res_probe", lambda index: card["runs"].append("res") or False)
    runs1, armed1 = _load(monkeypatch, card)
    assert "res" in runs1 and armed1["res"] == {}
    runs2, armed2 = _load(monkeypatch, card)
    assert runs2 == [] and armed2 == armed1


@pytest.mark.parametrize(
    "name,value",
    [
        ("UNSLOTH_NATIVE_INT8_ROTQ", "1"),
        ("UNSLOTH_NATIVE_INT8_ROTQ_SHARE", "0"),
        ("UNSLOTH_NATIVE_INT8_GEMM", "1"),
        ("UNSLOTH_NATIVE_INT8_FUSE_GELU", "1"),
        ("UNSLOTH_NATIVE_INT8_FUSE_NORM", "1"),
        ("UNSLOTH_NATIVE_INT8_FUSE_RESIDUAL", "1"),
        ("UNSLOTH_DIFFUSION_INT8_GEMM_TMA", "1"),
    ],
)
def test_switch_flip_reprobes(monkeypatch, card, name, value):
    _load(monkeypatch, card)
    assert _load(monkeypatch, card)[0] == []  # stored
    monkeypatch.setenv(name, value)
    runs, armed = _load(monkeypatch, card)
    assert {"rotq", "gemm", "tma"} <= set(runs)
    assert armed["tma"] == {0: _TMA}


def test_tma_switch_off_drops_the_stored_tile(monkeypatch, card):
    _load(monkeypatch, card)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_GEMM_TMA", "0")
    runs, armed = _load(monkeypatch, card)
    assert "tma" not in runs and armed["tma"] == {0: None}
    assert armed["tma_res"] == {0: False} and armed["tma_act"] == {0: False}


def test_source_change_reprobes(monkeypatch, card):
    digest = ["a"]
    monkeypatch.setattr(pc.Namespace, "_source_digest", lambda self: digest[0])
    _load(monkeypatch, card)
    assert _load(monkeypatch, card)[0] == []
    digest[0] = "b"  # any edit to the persisted sources
    runs, _ = _load(monkeypatch, card)
    assert {"rotq", "pro", "gemm", "res", "act", "tma", "tma_fold"} <= set(runs)


def test_sources_cover_the_probed_kernels():
    assert {
        "diffusion_native_w8a8_cuda.py",
        "diffusion_int8_gemm.py",
        "diffusion_convrot_quant.py",
    } <= set(mod.PERSIST_SOURCES)
    assert "UNSLOTH_NATIVE_INT8" in pc._ENV_PREFIXES


def test_cache_off_switch_reprobes(monkeypatch, card):
    _load(monkeypatch, card)
    assert _load(monkeypatch, card)[0] == []
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROBE_CACHE", "0")
    runs, _ = _load(monkeypatch, card)
    assert {"rotq", "pro", "gemm", "res", "act", "tma", "tma_fold"} <= set(runs)


def test_out_of_memory_tma_probe_is_not_stored_and_retries_once_per_load(monkeypatch, card):
    card["oom"].add("tma")
    _new_process(monkeypatch, card)
    assert mod.prepare(torch.device("cuda", 0))
    assert card["runs"].count("tma") == 1 and 0 not in mod._STATE["tma"]
    mod._tma_load_retry(0)  # the load's one retry, still short of memory
    assert card["runs"].count("tma") == 2 and 0 not in mod._STATE["tma"]
    assert mod.prepare(
        torch.device("cuda", 0)
    )  # every Linear's constructor calls it: no retry there
    assert card["runs"].count("tma") == 2  # once per load, not per Linear
    # the rest of the card's verdicts are stored; the TMA ones are not
    card["oom"].clear()
    runs, armed = _load(monkeypatch, card)
    assert runs.count("tma") == 1 and armed["tma"] == {0: _TMA}
    assert "rotq" not in runs and "gemm" not in runs and "res" not in runs
    runs, _ = _load(monkeypatch, card)
    assert runs == []


def test_faulted_fold_probe_is_not_stored(monkeypatch, card):
    """A probe that caught its own error (compile failure, out of memory) and said False is no verdict."""

    def res_probe(index):
        card["runs"].append("res")
        try:
            raise torch.OutOfMemoryError("CUDA out of memory (faked)")
        except Exception as exc:  # noqa: BLE001 - what _res_probe's own except does
            getattr(mod, "_fault", lambda e: None)(exc)
            return False

    monkeypatch.setattr(mod, "_res_probe", res_probe)
    _, armed = _load(monkeypatch, card)
    assert armed["res"] == {}
    runs, _ = _load(monkeypatch, card)
    assert runs == ["res"]  # everything else read back; the faulted verdict probed again


def test_real_res_probe_counts_its_own_out_of_memory_as_a_fault(monkeypatch):
    before = getattr(mod, "_FAULTS", [0])[0]

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (faked)")

    monkeypatch.setattr(torch, "randint", oom)
    monkeypatch.setattr(mod, "_STATE", _fresh_state())
    assert mod._res_probe(0) is False
    assert mod._act_probe(0) is False
    assert mod._FAULTS[0] == before + 2
