# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from utils.inductor_pool_env import (
    QUIESCE_ENV,
    default_quiesce_env,
    python_has_pool_refork_hang,
)

BACKEND = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "version, affected",
    [
        ((3, 10, 14), True),
        ((3, 11, 9), True),
        ((3, 12, 0), True),
        ((3, 12, 3), True),
        ((3, 12, 7), True),
        ((3, 12, 8), False),
        ((3, 12, 13), False),
        ((3, 13, 0), True),
        ((3, 13, 1), False),
        ((3, 13, 12), False),
        ((3, 14, 0), False),
    ],
)
def test_version_gate(version, affected):
    assert python_has_pool_refork_hang(version, "linux") is affected
    assert python_has_pool_refork_hang(version, "darwin") is affected
    assert python_has_pool_refork_hang(version, "win32") is False


def test_sets_zero_only_on_affected():
    env = {}
    assert default_quiesce_env(env, (3, 12, 3), "linux") is True
    assert env == {QUIESCE_ENV: "0"}
    env = {}
    assert default_quiesce_env(env, (3, 12, 8), "linux") is False
    assert env == {}
    env = {}
    assert default_quiesce_env(env, (3, 12, 3), "win32") is False
    assert env == {}


@pytest.mark.parametrize("value", ["1", "0", " true "])
def test_explicit_value_wins(value):
    env = {QUIESCE_ENV: value}
    assert default_quiesce_env(env, (3, 12, 3), "linux") is False
    assert env == {QUIESCE_ENV: value}


def test_main_sets_it_before_torch():
    src = (BACKEND / "main.py").read_text(encoding = "utf-8")
    call = src.index("_default_quiesce_env()")
    for needle in ("\nimport torch", "\nfrom torch", "\n    import torch"):
        pos = src.find(needle)
        assert pos == -1 or pos > call, needle


def test_probe_cache_key_ignores_it():
    from core.inference import diffusion_probe_cache as pc
    assert QUIESCE_ENV in pc._ENV_IGNORED


def test_inductor_reads_the_env_name():
    torch = pytest.importorskip("torch")
    del torch
    code = textwrap.dedent(
        """
        import torch, torch._inductor.config as c
        print(torch.__version__)
        print(getattr(c, "quiesce_async_compile_pool", "absent"))
        """
    )
    env = dict(os.environ, **{QUIESCE_ENV: "0"})
    out = subprocess.run(
        [sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 120
    )
    assert out.returncode == 0, out.stderr
    version, value = out.stdout.strip().splitlines()[-2:]
    if value == "absent":
        # Older Inductor (e.g. torch 2.6) has no such option and ignores the env; from 2.10 it must exist.
        major, minor = (int(p) for p in version.split(".")[:2])
        assert (major, minor) < (2, 10), f"torch {version} lost quiesce_async_compile_pool"
        pytest.skip(f"torch {version} predates quiesce_async_compile_pool")
    assert value == "False"


@pytest.mark.skipif(sys.platform == "win32", reason = "fork only")
def test_gate_matches_this_interpreter():
    """Stdlib repro of pytorch#200848."""
    code = textwrap.dedent(
        """
        import concurrent.futures as cf, multiprocessing as mp, multiprocessing.util as mpu, os, sys
        ctx = mp.get_context("fork")
        old = cf.ProcessPoolExecutor(2, mp_context=ctx)
        old.submit(int).result()
        mpu.Finalize(None, old.shutdown, exitpriority=sys.maxsize)
        old.shutdown(wait=False)
        old._shutdown_lock.acquire()
        old = None
        new = cf.ProcessPoolExecutor(2, mp_context=ctx)
        try:
            new.submit(os.getpid).result(timeout=5)
            print("ok", flush=True)
        except cf.TimeoutError:
            print("lost", flush=True)
        for p in mp.active_children():
            p.kill()
        os._exit(0)
        """
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output = True, text = True, timeout = 60
    )
    assert out.returncode == 0 and out.stdout.strip() in ("ok", "lost"), out
    lost = out.stdout.strip() == "lost"
    assert lost is python_has_pool_refork_hang(sys.version_info[:3], sys.platform), out
