# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm setup-OOM host-RAM guard and whole-module fallback refusal. CPU only: meta tensors stand in for the card's weights."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_memory as dm  # noqa: E402

GIB = 1024
GUARD_ENV = "UNSLOTH_DIFFUSION_ROCM_SETUP_OOM_HOST_GUARD"


class _OOM(RuntimeError):
    pass


_OOM.__name__ = "OutOfMemoryError"


def _card_module(mib: int) -> torch.nn.Module:
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(
        torch.empty(mib * 1024 * 1024 // 2, dtype = torch.bfloat16, device = "meta"),
        requires_grad = False,
    )
    return m


def _pipe(dit_mib: int = 12 * GIB, te_mib: int = 2 * GIB):
    dit, te = _card_module(dit_mib), _card_module(te_mib)
    calls = []
    pipe = types.SimpleNamespace(
        transformer = dit,
        text_encoder = te,
        components = {"transformer": dit, "text_encoder": te, "scheduler": object()},
        enable_model_cpu_offload = lambda **kw: calls.append(kw),
    )
    return pipe, calls


def _plan():
    return dm.MemoryPlan(
        requested_mode = "auto",
        offload_policy = dm.OFFLOAD_GROUP,
        vae_tiling = False,
        vae_slicing = True,
        device_memory = None,
        estimates = {"safe_device_budget_mib": 22000},
        reasons = ("flat",),
        stream_text_encoders = True,
        stream_transformer = False,
    )


@pytest.fixture
def rocm_host(monkeypatch):
    # a memory limit of the machine that runs the tests must not replace the reading below
    monkeypatch.setenv(dm.PIN_CREDIT_MAPPED_ENV, "0")
    monkeypatch.setattr(dm, "is_rocm_torch", lambda *a, **k: True)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 15 * GIB)
    monkeypatch.setattr(dm, "keep_cpu_weights_on_offload", lambda pipe, logger: 0)
    for env in (
        GUARD_ENV,
        "UNSLOTH_DIFFUSION_ROCM_WHOLE_PAGEABLE_GUARD",
        "UNSLOTH_DIFFUSION_WHOLE_MODULE_OFFLOAD",
    ):
        monkeypatch.delenv(env, raising = False)

    def set_avail(mib):
        monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: mib)

    set_avail(700)
    return set_avail


def _oom_setup(monkeypatch, retry_ok = True):
    calls = []

    def fake_apply(pipe, device, logger, **kw):
        calls.append(kw)
        if len(calls) == 1:
            dm._set_group_offload_failure(pipe, _OOM("HIP error: out of memory"))
            return False
        return retry_ok

    monkeypatch.setattr(dm, "_apply_group_offload", fake_apply)
    monkeypatch.setattr(dm, "_pipe_denoisers_hold_torchao", lambda pipe: False)
    return calls


def _no_d2h(monkeypatch):
    copied = []
    monkeypatch.setattr(dm, "_return_module_tensors", lambda module, onload: copied.append(module))
    return copied


def test_guard_env_name():
    assert dm.SETUP_OOM_ROCM_HOST_GUARD_ENV == GUARD_ENV


def test_off_host_mib_counts_only_weights_off_the_cpu():
    dit = _card_module(64)
    te = torch.nn.Linear(1024, 1024, bias = False)
    assert dm._off_host_mib([("transformer", dit), ("text_encoder", te)]) == 64


def test_setup_oom_on_a_short_rocm_host_refuses_instead_of_copying_back(monkeypatch, rocm_host):
    calls = _oom_setup(monkeypatch)
    copied = _no_d2h(monkeypatch)
    pipe, whole = _pipe()
    with pytest.raises(
        RuntimeError, match = "moving the 14336 MiB of weights already on the GPU back"
    ):
        dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
    assert copied == [] and whole == [] and len(calls) == 1


def test_setup_oom_retry_still_runs_where_the_host_has_room(monkeypatch, rocm_host):
    rocm_host(64 * GIB)
    calls = _oom_setup(monkeypatch)
    copied = _no_d2h(monkeypatch)
    pipe, _ = _pipe()
    policy, _ = dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
    assert policy == dm.OFFLOAD_GROUP and len(copied) == 2 and len(calls) == 2
    assert dm.applied_plan(pipe, None).estimates["setup_oom_retry"]


def test_setup_oom_guard_is_rocm_only(monkeypatch, rocm_host):
    monkeypatch.setattr(dm, "is_rocm_torch", lambda *a, **k: False)
    _oom_setup(monkeypatch)
    copied = _no_d2h(monkeypatch)
    pipe, _ = _pipe()
    policy, _ = dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
    assert policy == dm.OFFLOAD_GROUP and len(copied) == 2


@pytest.mark.parametrize("value", ["0", "off", "false", "no"])
def test_setup_oom_guard_kill_switch(monkeypatch, rocm_host, value):
    monkeypatch.setenv(GUARD_ENV, value)
    _oom_setup(monkeypatch)
    copied = _no_d2h(monkeypatch)
    pipe, _ = _pipe()
    policy, _ = dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
    assert policy == dm.OFFLOAD_GROUP and len(copied) == 2


def test_whole_module_fallback_refused_where_the_pageable_guard_declines(monkeypatch, rocm_host):
    # the retry is allowed (guard off) but fails again, so the caller reaches the whole-module fallback
    monkeypatch.setenv(GUARD_ENV, "0")
    _oom_setup(monkeypatch, retry_ok = False)
    _no_d2h(monkeypatch)
    pipe, whole = _pipe()
    with pytest.raises(
        RuntimeError, match = "whole-module fallback would upload the 12288 MiB denoiser"
    ):
        dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
    assert whole == []


def test_whole_module_fallback_kept_with_room_or_switches(monkeypatch, rocm_host):
    monkeypatch.setenv(GUARD_ENV, "0")
    _oom_setup(monkeypatch, retry_ok = False)
    _no_d2h(monkeypatch)
    rocm_host(96 * GIB)
    pipe, whole = _pipe()
    policy, _ = dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
    assert policy == dm.OFFLOAD_MODEL and len(whole) == 1
    rocm_host(700)
    for env, value in (
        (dm.WHOLE_MODULE_ROCM_PAGEABLE_ENV, "0"),
        (dm.WHOLE_MODULE_OFFLOAD_ENV, "1"),
    ):
        monkeypatch.setenv(env, value)
        _oom_setup(monkeypatch, retry_ok = False)
        pipe, whole = _pipe()
        policy, _ = dm.apply_memory_plan(pipe, _plan(), device = "cuda:0")
        assert policy == dm.OFFLOAD_MODEL and len(whole) == 1
        monkeypatch.delenv(env)


class _Wrapper:
    device = torch.device("meta")

    def __init__(self, qdata, scale):
        self.qdata, self.scale = qdata, scale

    def __tensor_flatten__(self):
        return ["qdata", "scale"], None


class _Holder:
    def __init__(self, t):
        self._t = t

    def parameters(self):
        return iter([self._t])

    def buffers(self):
        return iter([])


def test_off_host_mib_judges_torchao_wrappers_by_their_inner_tensors():
    on_host = _Wrapper(torch.empty(8 * 1024 * 1024, dtype = torch.int8), torch.empty(4))
    on_card = _Wrapper(
        torch.empty(8 * 1024 * 1024, dtype = torch.int8, device = "meta"), torch.empty(4)
    )
    assert dm._off_host_mib([("transformer", _Holder(on_host))]) == 0
    assert dm._off_host_mib([("transformer", _Holder(on_card))]) == 8


@pytest.mark.skipif(
    not (torch.cuda.is_available() and getattr(torch.version, "hip", None)),
    reason = "needs a ROCm device",
)
def test_real_rocm_weights_on_the_card_are_counted_and_refused(monkeypatch):
    m = torch.nn.Linear(4096, 4096, bias = False, dtype = torch.bfloat16).to("cuda")
    pipe = types.SimpleNamespace(components = {"transformer": m})
    assert dm.is_rocm_torch(torch)
    assert dm._off_host_mib(dm._setup_oom_retry_modules(pipe)) == 32
    monkeypatch.delenv(GUARD_ENV, raising = False)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 15 * GIB)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 4 * GIB)
    assert "Refusing the load" in dm._rocm_setup_oom_host_refusal(pipe)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 14 * GIB)
    assert dm._rocm_setup_oom_host_refusal(pipe) is None


class _HostTensor:
    device = torch.device("cpu")

    def __init__(self, mib, pinned):
        self._n, self._pinned = mib * 1024 * 1024, pinned

    def is_pinned(self):
        return self._pinned

    def numel(self):
        return self._n

    def element_size(self):
        return 1


def test_the_fallback_budget_skips_weights_a_partial_setup_already_pinned():
    assert dm._unpinned_mib([("transformer", _Holder(_HostTensor(64, pinned = True)))]) == 0
    assert dm._unpinned_mib([("transformer", _Holder(_HostTensor(64, pinned = False)))]) == 64
    assert dm._unpinned_mib([("transformer", _card_module(32))]) == 32
