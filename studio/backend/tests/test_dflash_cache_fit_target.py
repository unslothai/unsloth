# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A DFlash sidecar beside the expert cache on one CUDA card keeps at least 1024 MiB VRAM free (--fit-target).

The launch-plan golden cannot show the raise: its stub llama.cpp does not size the drafter in its own fit, so Studio adds
a reserve and the target is already 1518. The plans below use a llama.cpp that does."""

from __future__ import annotations

import os
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(TESTS), TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as L  # noqa: E402

DRAFT = ["--model-draft", "dflash-Qwen4-35B-A3B-Q8_0.gguf", "--spec-type", "draft-dflash"]
CACHE = ["--moe-cache-mib", "auto"]


def _cmd(
    ft = "512",
    np = "2",
    draft = DRAFT,
    cache = CACHE,
    fit = "on",
):
    head = ["llama-server", "-m", "m.gguf", "--parallel", np, "-c", "65536"]
    return head + ["--fit", fit, "--fit-target", ft, *draft, *cache]


def _target(cmd):
    return cmd[cmd.index("--fit-target") + 1]


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.delenv(L._DFLASH_CACHE_FIT_TARGET_ENV, raising = False)
    b = L.LlamaCppBackend.__new__(L.LlamaCppBackend)
    b._detected_gpu_count = 1
    monkeypatch.setattr(
        L.LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, binary = None: "cuda"
    )
    monkeypatch.setattr(L, "_bundled_hip_backend", lambda *_a: False)
    return b


@pytest.mark.parametrize("np", ["1", "2", "4"])
@pytest.mark.parametrize(
    "have, want",
    # The 16 GB and 24 GB plans; a larger margin stays.
    [("512", "1024"), ("736", "1024"), ("1024", "1024"), ("1518", "1518")],
)
def test_dflash_beside_the_cache_keeps_1024_free(backend, have, want, np):
    planned = _cmd(have, np)
    out = backend._device_fit_target_argv(planned, {}, (0,))
    assert out == _cmd(want, np)
    # The plan that the retries rebuild from stays as it was.
    assert planned == _cmd(have, np)


@pytest.mark.parametrize(
    "cmd",
    [
        _cmd(draft = []),
        _cmd(draft = ["--spec-type", "draft-mtp"]),
        _cmd(draft = ["--model-draft", "mtp.gguf", "--spec-type", "draft-mtp"]),
        _cmd(cache = []),
        _cmd(cache = ["--moe-cache-mib", "0"]),
        _cmd(fit = "off"),
    ],
)
def test_other_plans_keep_their_target(backend, cmd):
    assert backend._device_fit_target_argv(cmd, {}, (0,)) == cmd


def test_a_user_target_wins(backend):
    cmd = _cmd()
    assert backend._device_fit_target_argv(cmd, {}, (0,), ["--fit-target", "512"]) == cmd


def test_only_one_cuda_card(backend, monkeypatch):
    cmd = _cmd()
    assert backend._device_fit_target_argv(cmd, {}, (0, 1)) == cmd
    assert _target(backend._device_fit_target_argv(cmd, {}, None)) == "1024"
    backend._detected_gpu_count = 2
    assert backend._device_fit_target_argv(cmd, {}, None) == cmd
    monkeypatch.setattr(
        L.LlamaCppBackend, "_mtp_draft_gpu_backend", lambda self, binary = None: "vulkan"
    )
    assert backend._device_fit_target_argv(cmd, {}, (0,)) == cmd


def test_the_load_after_an_oom_keeps_its_larger_margin(backend, monkeypatch):
    grown = L._grown_oom_device_margin_mib(1024)
    assert grown == 2048
    monkeypatch.setattr(L, "_oom_margins_for_child", lambda *_a: {0: grown})
    backend._gpu_oom_recovery = (0, {0: grown}, 1024.0)
    out = backend._device_fit_target_argv(_cmd(), {}, (0,))
    assert _target(out).split(",")[0] == "2048"


@pytest.mark.parametrize(
    "raw, want", [("0", "512"), ("off", "512"), ("768", "768"), ("junk", "1024")]
)
def test_switch(backend, monkeypatch, raw, want):
    monkeypatch.setenv(L._DFLASH_CACHE_FIT_TARGET_ENV, raw)
    assert _target(backend._device_fit_target_argv(_cmd(), {}, (0,))) == want


IQ3_16 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g4|r32|auto"
Q4_24 = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r32|auto"
Q4_24_ONE_SLOT = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r32|c32k_txt"
Q4_16_MTP = "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|auto"
CELLS = [IQ3_16, Q4_24, Q4_24_ONE_SLOT, Q4_16_MTP]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_plans(tmp_path):
    ladder = {"LAUNCH_PLAN_FIT_LADDER": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [(CELLS, {}, ladder), (CELLS, {L._DFLASH_CACHE_FIT_TARGET_ENV: "0"}, ladder)],
    )
    for cid, slots, before in (
        (IQ3_16, "2", range(512, 513)),
        (Q4_24, "2", range(700, 800)),
        (Q4_24_ONE_SLOT, "1", range(700, 800)),
    ):
        argv0, argv = off[cid][2], on[cid][2]
        assert H.flag(argv, "--spec-type") == "draft-dflash" and "--model-draft" in argv
        assert H.flag(argv, "--parallel") == slots and H.flag(argv, "--moe-cache-mib") == "auto"
        planned = H.flag(argv0, "--fit-target")
        assert int(planned) in before, off[cid][1]
        # Only the target changes.
        want = list(argv0)
        want[want.index("--fit-target") + 1] = "1024"
        assert argv == want, on[cid][1]
        for key in ("env_added", "retry_env_added"):
            env0, env1 = (
                {k: v for k, v in side[cid][0][key].items() if k != L._DFLASH_CACHE_FIT_TARGET_ENV}
                for side in (off, on)
            )
            assert env1 == env0, (cid, key)
    assert "spec=mtp" in on[Q4_16_MTP][1] and "np=2" in on[Q4_16_MTP][1]
    assert on[Q4_16_MTP][2] == off[Q4_16_MTP][2], (on[Q4_16_MTP][1], off[Q4_16_MTP][1])


@pytest.mark.parametrize(
    "platform, total, free, want",
    [
        ("win32", 16303, 15200, 0),
        ("win32", 16303, 14400, 88),
        ("win32", 16303, 14000, 488),
        ("win32", 24564, 14000, 0),  # measured on 16 GB cards only
        ("win32", 0, 14000, 0),
        ("linux", 16303, 14000, 0),  # llama.cpp reads the real free memory
    ],
)
def test_windows_does_not_plan_memory_that_other_programs_hold(
    backend, monkeypatch, platform, total, free, want
):
    monkeypatch.setattr(L.sys, "platform", platform)
    extra = L._win_dflash_fit_extra_mib(total, free)
    assert extra == want
    # Two cards in the PC: the child gets what its own card needs.
    backend._win_dflash_fit_extra = {0: extra, 1: 7}
    assert _target(backend._device_fit_target_argv(_cmd("2048"), {}, (0,))) == str(2048 + want)
    assert _target(backend._device_fit_target_argv(_cmd("2048"), {}, None)) == str(2048 + want)
    assert _target(backend._device_fit_target_argv(_cmd("2048"), {}, (1,))) == "2055"
    mtp = _cmd("2048", draft = ["--spec-type", "draft-mtp"])
    assert backend._device_fit_target_argv(mtp, {}, (0,)) == mtp
    assert backend._device_fit_target_argv(_cmd("2048"), {}, (0,), ["--fit-target", "2048"]) == (
        _cmd("2048")
    )


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_16gb_windows_card_keeps_the_prompt_step_with_less_free_memory(tmp_path):
    """The DFlash draft runs at its own ubatch, so its price no longer refuses --ubatch-size 1024."""
    cells = [f"cuda-win|qwen4_35b_a3b_iq3xxs|v16|g4|r64|free{f}" for f in (14900, 15400)]
    profiles = {f"free{f}": {"free_mib": f} for f in (14900, 15400)}
    (plans,) = H.plan_variants(tmp_path, [(cells, {})], profiles)
    names = ("-c", "--parallel", "--ubatch-size", "--spec-type", "--moe-cache-mib")
    for cell in cells:
        flags = [H.flag(plans[cell][2], name) for name in names]
        assert flags == ["65536", "2", "1024", "draft-dflash", "auto"], cell
