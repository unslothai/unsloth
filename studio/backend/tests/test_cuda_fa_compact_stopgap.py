# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGML_CUDA_FA_COMPACT_CHUNKS=0 stopgap: only NVIDIA CUDA launches of cuda12 fork prebuilts that carry pin #568."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.inference.llama_cpp as lc  # noqa: E402

ENV = lc._CUDA_FA_COMPACT_CHUNKS_ENV
SWITCH = lc._CUDA_FA_COMPACT_STOPGAP_SWITCH
BASE = {"PATH": "/usr/bin"}


def _marker(
    tag: str,
    flavor: str = "cuda12-older",
    os_part: str = "linux-x64",
    ext: str = "tar.gz",
) -> dict:
    return {
        "release_tag": tag,
        "published_repo": "unslothai/llama.cpp",
        "asset": f"app-{tag}-{os_part}-{flavor}.{ext}",
        "backend": "cuda",
    }


def _run(
    marker,
    env = None,
    backend = "cuda",
    switch_env = None,
):
    return lc._cuda_fa_compact_off_env(
        dict(BASE if env is None else env),
        gpu_backend = backend,
        marker = marker,
        switch_env = {} if switch_env is None else switch_env,
    )


AFFECTED_TAGS = [
    "b13121-mix-284758d",
    "b13121-mix-3cb2ae4",
    "b13146-mix-b2e591c",
    "b13171-mix-fb9792b",
    "b13171-mix-b01aa90",
    "b13171-mix-e627525",
]


@pytest.mark.parametrize("tag", AFFECTED_TAGS)
@pytest.mark.parametrize(
    "flavor,os_part,ext",
    [
        ("cuda12-older", "linux-x64", "tar.gz"),
        ("cuda12-newer", "linux-x64", "tar.gz"),
        ("cuda12-portable", "linux-x64", "tar.gz"),
        ("cuda12-legacy", "linux-x64", "tar.gz"),
        ("cuda12-older", "windows-x64", "zip"),
        ("cuda12-portable", "windows-x64", "zip"),
    ],
)
def test_affected_cuda12_tag_gets_the_env(tag, flavor, os_part, ext):
    out = _run(_marker(tag, flavor, os_part, ext))
    assert out == {**BASE, ENV: "0"}


def test_later_unlisted_fork_release_counts_as_affected_until_a_fix_is_recorded(monkeypatch):
    marker = _marker("b13200-mix-abcdef0")
    assert _run(marker) == {**BASE, ENV: "0"}
    monkeypatch.setattr(lc, "_FA_COMPACT_FIXED_FROM_BUILD", 13200)
    assert _run(marker) is None
    assert _run(_marker("b13199-mix-abcdef0")) == {**BASE, ENV: "0"}


@pytest.mark.parametrize("flavor", ["cuda13-older", "cuda13-newer", "cuda13-portable"])
@pytest.mark.parametrize("tag", AFFECTED_TAGS)
def test_cuda13_bundle_is_left_alone(tag, flavor):
    assert _run(_marker(tag, flavor)) is None
    assert _run(_marker(tag, flavor, "windows-x64", "zip")) is None
    assert _run(_marker(tag, "cuda13-portable", "linux-arm64")) is None


@pytest.mark.parametrize(
    "tag", ["b13099-mix-fd2a566", "b13075-mix-55ce265", "b13042-mix-589382b", "b12966-mix-e49c75f"]
)
def test_older_release_without_the_pin_is_left_alone(tag):
    assert _run(_marker(tag)) is None


def test_upstream_plain_tag_is_left_alone():
    assert _run(_marker("b13171")) is None


@pytest.mark.parametrize("name", [ENV, ENV.lower()])
@pytest.mark.parametrize("value", ["1", "0", "", "2"])
def test_user_value_is_preserved(name, value):
    env = {**BASE, name: value}
    assert _run(_marker("b13171-mix-b01aa90"), env = env) is None


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switch(value):
    assert _run(_marker("b13171-mix-b01aa90"), switch_env = {SWITCH: value}) is None


def test_kill_switch_reads_process_env_by_default(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    out = lc._cuda_fa_compact_off_env(
        dict(BASE), gpu_backend = "cuda", marker = _marker("b13171-mix-b01aa90")
    )
    assert out is None
    monkeypatch.setenv(SWITCH, "1")
    out = lc._cuda_fa_compact_off_env(
        dict(BASE), gpu_backend = "cuda", marker = _marker("b13171-mix-b01aa90")
    )
    assert out == {**BASE, ENV: "0"}


@pytest.mark.parametrize("backend", ["rocm", "vulkan", "metal", "sycl", "unified", "cpu", ""])
def test_non_nvidia_backend_is_left_alone(backend):
    assert _run(_marker("b13171-mix-b01aa90"), backend = backend) is None


@pytest.mark.parametrize(
    "asset",
    [
        "app-b13171-mix-b01aa90-linux-x64-rocm-gfx1151.tar.gz",
        "app-b13171-mix-b01aa90-linux-x64-vulkan.tar.gz",
        "app-b13171-mix-b01aa90-linux-x64-cpu.tar.gz",
    ],
)
def test_non_cuda_bundle_is_left_alone(asset):
    marker = {"release_tag": "b13171-mix-b01aa90", "asset": asset}
    assert _run(marker) is None


@pytest.mark.parametrize(
    "marker",
    [
        None,
        {},
        "not a dict",
        {"release_tag": "b13171-mix-b01aa90"},
        {"asset": "app-b13171-mix-b01aa90-linux-x64-cuda12-older.tar.gz"},
        {"release_tag": 13171, "asset": "app-b13171-mix-b01aa90-linux-x64-cuda12-older.tar.gz"},
        {"release_tag": "something-else", "asset": "app-x-linux-x64-cuda12-older.tar.gz"},
    ],
)
def test_missing_or_unknown_marker_does_nothing(marker):
    assert _run(marker) is None


def _binary(root: Path) -> str:
    bin_dir = root / "build" / "bin"
    bin_dir.mkdir(parents = True)
    binary = bin_dir / "llama-server"
    binary.write_text("", encoding = "utf-8")
    return str(binary)


def test_marker_read_from_disk(tmp_path):
    binary = _binary(tmp_path)
    (tmp_path / "UNSLOTH_PREBUILT_INFO.json").write_text(
        json.dumps(_marker("b13146-mix-b2e591c", "cuda12-newer")), encoding = "utf-8"
    )
    marker = lc._read_llama_install_marker(binary)
    assert _run(marker) == {**BASE, ENV: "0"}


def test_no_marker_on_disk_does_nothing(tmp_path):
    marker = lc._read_llama_install_marker(_binary(tmp_path))
    assert marker is None
    assert _run(marker) is None


def test_no_binary_reads_no_marker():
    assert lc._read_llama_install_marker(None) is None
    assert lc._read_llama_install_marker("") is None


def test_every_load_model_spawn_gets_the_stopgap():
    """The attempt loop and the mmproj text-only retry (which spawns from the base env) both reach the stopgap."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(lc.LlamaCppBackend.load_model)))
    calls = [
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert calls.count("_cuda_fa_compact_off_env") >= 2
    retry_envs = [
        n.args[1]
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "_start_llama_process"
    ]
    assert retry_envs
    assert all(not (isinstance(a, ast.Name) and a.id == "env") for a in retry_envs)
