# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU single-token MUL_MAT_ID local input prep pin (#654) for AMD x86_64 Qwen4 Q4 CPU-expert launches."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

CMD = [
    "llama-server",
    "-m",
    "Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
    "--parallel",
    "1",
    "--spec-type",
    "none",
    "--fit",
    "on",
    "--fit-target",
    "512",
]
PIN = {"GGML_CPU_MMID_LOCAL": "1"}


@pytest.fixture
def select(tmp_path):
    (tmp_path / "libggml-cpu-zen4.so").write_bytes(b"x\0GGML_CPU_MMID_LOCAL\0")

    def choose(
        *,
        cmd = CMD,
        env = None,
        qwen4_q4 = True,
        gpu_backend = "cuda",
        single_gpu = True,
        cpu_vendor = "AuthenticAMD",
        switch = None,
    ):
        return lc._qwen4_cpu_mmid_local_env(
            cmd,
            {} if env is None else env,
            qwen4_q4 = qwen4_q4,
            gpu_backend = gpu_backend,
            single_gpu = single_gpu,
            lib_dir = tmp_path,
            cpu_vendor = cpu_vendor,
            switch_env = {} if switch is None else {lc._QWEN4_CPU_MMID_LOCAL_ENV: switch},
        )

    return choose


def test_default_on_amd_qwen4_q4_and_composes_without_mutating_env(select):
    env = {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}
    assert select(env = env) == {**env, **PIN}
    assert env == {"GGML_OP_OFFLOAD_MIN_BATCH": "48"}


def test_accepts_plain_libggml_cpu_and_static_binary_markers(select, tmp_path):
    (tmp_path / "libggml-cpu-zen4.so").unlink()
    assert select() is None
    (tmp_path / "libggml-cpu.so").write_bytes(b"x\0GGML_CPU_MMID_LOCAL\0")
    assert select() == PIN
    (tmp_path / "libggml-cpu.so").write_bytes(b"x\0")
    assert select() is None
    (tmp_path / "llama-server").write_bytes(b"ELF\0GGML_CPU_MMID_LOCAL\0")
    assert select() == PIN


@pytest.mark.parametrize("switch", ["0", "off", "false"])
def test_kill_switch(select, switch):
    assert select(switch = switch) is None


@pytest.mark.parametrize("switch", ["", "1", "on", "true", "auto"])
def test_non_off_switch_keeps_pin(select, switch):
    assert select(switch = switch) == PIN


def test_kill_switch_reads_process_env(tmp_path, monkeypatch):
    (tmp_path / "libggml-cpu-zen4.so").write_bytes(b"x\0GGML_CPU_MMID_LOCAL\0")
    monkeypatch.delenv(lc._QWEN4_CPU_MMID_LOCAL_ENV, raising = False)

    def run():
        return lc._qwen4_cpu_mmid_local_env(
            CMD,
            {},
            qwen4_q4 = True,
            gpu_backend = "cuda",
            single_gpu = True,
            lib_dir = tmp_path,
            cpu_vendor = "AuthenticAMD",
        )

    assert run() == PIN
    monkeypatch.setenv(lc._QWEN4_CPU_MMID_LOCAL_ENV, "0")
    assert run() is None


@pytest.mark.parametrize("vendor", ["GenuineIntel", "", "ARM", "CentaurHauls"])
def test_non_amd_vendors_skipped(select, vendor):
    assert select(cpu_vendor = vendor) is None


def test_linux_x86_cpu_vendor_parses_cpuinfo(tmp_path, monkeypatch):
    info = tmp_path / "cpuinfo"
    info.write_text(
        "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7402P\n",
        encoding = "utf-8",
    )
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.os, "uname", lambda: type("U", (), {"machine": "x86_64"})())
    assert lc._linux_x86_cpu_vendor(info) == "AuthenticAMD"
    info.write_text("processor\t: 0\nvendor_id\t: GenuineIntel\n", encoding = "utf-8")
    assert lc._linux_x86_cpu_vendor(info) == "GenuineIntel"
    monkeypatch.setattr(lc.os, "uname", lambda: type("U", (), {"machine": "aarch64"})())
    assert lc._linux_x86_cpu_vendor(info) == ""
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert lc._linux_x86_cpu_vendor(info) == ""
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.setattr(lc.os, "uname", lambda: type("U", (), {"machine": "x86_64"})())
    assert lc._linux_x86_cpu_vendor(tmp_path / "missing") == ""


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified"])
def test_non_cuda_backends_skipped(select, backend):
    assert select(gpu_backend = backend) is None


def test_multi_gpu_other_model_and_non_linux_skipped(select, monkeypatch):
    assert select(single_gpu = False) is None
    assert select(qwen4_q4 = False) is None
    monkeypatch.setattr(lc.sys, "platform", "win32")
    assert select() is None


@pytest.mark.parametrize(
    "cmd",
    [
        [*CMD, "--moe-cache-mib", "auto"],
        [*CMD, "--moe-cache-mib=auto"],
        [*CMD, "--parallel", "2"],
        [
            a
            for i, a in enumerate(CMD)
            if a != "--parallel" and (i == 0 or CMD[i - 1] != "--parallel")
        ],
        [*CMD, "--spec-type", "draft-mtp"],
        [*CMD, "--spec-type", "ngram-mod"],
        [
            a
            for i, a in enumerate(CMD)
            if a != "--spec-type" and (i == 0 or CMD[i - 1] != "--spec-type")
        ],
    ],
)
def test_other_graphs_skipped(select, cmd):
    assert select(cmd = cmd) is None


@pytest.mark.parametrize(
    "env",
    [
        {"GGML_CPU_MMID_LOCAL": ""},
        {"GGML_CPU_MMID_LOCAL": "0"},
        {"GGML_CPU_MMID_LOCAL": "1"},
        {"GGML_CPU_MMID_LOCAL": "trace"},
        {"GGML_CPU_TILED_MM_FORCE": ""},
        {"GGML_CPU_TILED_MM_FORCE": "0"},
        {"GGML_CPU_TILED_MM_FORCE": "1"},
        {"GGML_BACKEND_PATH": "/tmp/custom"},
        {"LLAMA_ARG_MOE_CACHE_MIB": "auto"},
        {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"},
    ],
)
def test_inherited_env_owns_the_setting(select, env):
    assert select(env = env) is None
