# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Expert-cache launches of newer llama.cpp builds that lend the KV tail, or run Qwen4 MTP, get 160 MiB more --fit-target."""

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

LINE = b"%s: %s: moved %zu layers (%s) to the compute buffer, %d slots, for ubatches of up to %u tokens\n"
MTP = ("--spec-type", "draft-mtp")
CACHE = ("--moe-cache-mib", "auto")


def _cmd(
    ft = "512",
    spec = MTP,
    cache = CACHE,
    fit = "on",
):
    return ["llama-server", "-m", "m.gguf", "--fit", fit, "--fit-target", ft, *spec, *cache]


def _binary(tmp_path, line = LINE):
    (tmp_path / "libllama.so").write_bytes(b"\x7fELF\0" + line + b"\0")
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n")
    return str(server)


LEND = {"LLAMA_KV_LEND": "20480"}
DFLASH = ("--spec-type", "draft-dflash", "--model-draft", "d.gguf")


def _raise(
    tmp_path,
    cmd,
    env,
    arch,
    line = LINE,
):
    return L._cache_fit_target_argv(cmd, env, _binary(tmp_path, line), arch)


@pytest.mark.parametrize(
    "have, want, env, arch",
    [
        ("512", "672", {}, "qwen4exp"),
        ("512", "672", LEND, "gemma4"),
        ("736", "896", LEND, "nemochonk"),
        ("978", "1024", LEND, "nemochonk"),
    ],
)
def test_raises_the_target(tmp_path, have, want, env, arch):
    assert _raise(tmp_path, _cmd(have), env, arch) == _cmd(want)


@pytest.mark.parametrize(
    "cmd, env, arch",
    [
        (_cmd("736"), {}, "qwen4exp"),
        (_cmd("1024"), LEND, "gemma4"),
        (_cmd("1536"), LEND, "gemma4"),
        (_cmd(spec = ()), {}, "qwen4exp"),
        (_cmd(spec = DFLASH), {}, "qwen4exp"),
        (_cmd(), {}, "gemma4"),
        (_cmd(), {"LLAMA_KV_LEND": "0"}, "gemma4"),
        (_cmd(), {}, None),
        (_cmd(cache = ()), LEND, "gemma4"),
        (_cmd(cache = ("--moe-cache-mib", "0")), LEND, "gemma4"),
        (_cmd(fit = "off"), LEND, "gemma4"),
    ],
)
def test_other_launches_stay(tmp_path, cmd, env, arch):
    assert _raise(tmp_path, cmd, env, arch) is None


@pytest.mark.parametrize("arch, env", [("qwen4exp", {}), ("gemma4", LEND)])
def test_older_builds_stay(tmp_path, arch, env):
    assert _raise(tmp_path, _cmd(), env, arch, b"x") is None


MOVED = "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r32|{}"
SAME = [
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v24|g4|r32|{}",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r32|{}",
    "cuda-win|qwen4_35b_a3b_iq3xxs|v12|g4|r32|{}",
    "rocm-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r32|{}",
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_launch_plans(tmp_path):
    cells = [c.format(p) for c in (MOVED, *SAME) for p in ("auto", "borrow")]
    plans = H.plan_variants(tmp_path, [(cells, {}, {})], {"borrow": {"borrow_lib": True}})[0]
    old, new = (plans[MOVED.format(p)][2] for p in ("auto", "borrow"))
    assert H.flag(old, "--spec-type") == "draft-mtp" and H.flag(old, "--moe-cache-mib") == "auto"
    assert H.flag(old, "--fit-target") == "512"
    # Only the target changes.
    old[old.index("--fit-target") + 1] = "672"
    assert new == old
    for c in SAME:
        assert plans[c.format("borrow")][2] == plans[c.format("auto")][2]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_text_only_retry_is_raised_too(tmp_path):
    cells = [MOVED.format("borrow"), "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|borrow"]
    profile = {"borrow": {"borrow_lib": True, "pin_oi_lib": True}}
    retry = {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"}
    plans = H.plan_variants(tmp_path, [(cells, {}, retry)], profile)[0]
    for c in cells:
        row = plans[c][0]
        assert row["retry_via_start"]
        assert [H.flag(row[k], "--fit-target") for k in ("argv", "retry_argv")] == ["672"] * 2
