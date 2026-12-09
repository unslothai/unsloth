# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import shutil
import stat
import subprocess

import pytest

_RUN_SH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "docker",
    "run.sh",
)

pytestmark = pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None,
    reason = "POSIX shell required",
)

_LEAKS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "XDG_CACHE_HOME",
    "TRITON_CACHE_DIR",
    "UNSLOTH_WORKDIR",
    "UNSLOTH_MODELS_DIR",
    "UNSLOTH_LMSTUDIO_DIR",
    "UNSLOTH_OLLAMA_DIR",
    "UNSLOTH_HERMES_DIR",
    "OLLAMA_MODELS",
    "HERMES_HOME",
)


def _mounts(tmp_path, **env_extra):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok = True)
    argv_log = tmp_path / "argv"
    docker = bindir / "docker"
    docker.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > ' + str(argv_log) + "\n")
    docker.chmod(docker.stat().st_mode | stat.S_IEXEC)

    env = {k: v for k, v in os.environ.items() if k not in _LEAKS}
    env.update(
        PATH = f"{bindir}:/usr/bin:/bin",
        HOME = str(tmp_path / "home"),
        UNSLOTH_GPUS = "none",
        UNSLOTH_OLLAMA_DIR = "none",
        **env_extra,
    )
    env.pop("PWD", None)
    proc = subprocess.run(
        [shutil.which("bash"), _RUN_SH, "true"],
        cwd = tmp_path,
        env = env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert proc.returncode == 0, proc.stderr
    argv = argv_log.read_text().splitlines()
    return {
        spec.removesuffix(":ro").rsplit(":", 1)[1]: spec.removesuffix(":ro").rsplit(":", 1)[0]
        for flag, spec in zip(argv, argv[1:])
        if flag == "-v"
    }


@pytest.mark.parametrize("workdir", ["project", "./project", "project/", "ABS"])
def test_workdir_is_bind_mounted_from_the_host_folder(tmp_path, workdir):
    project = tmp_path / "project"
    project.mkdir()
    if workdir == "ABS":
        workdir = str(project)

    source = _mounts(tmp_path, UNSLOTH_WORKDIR = workdir)["/workspace/host"]

    assert source.startswith("/")
    assert os.path.realpath(source) == os.path.realpath(project)


def test_relative_cache_dirs_are_bind_mounted_from_the_host(tmp_path):
    mounts = _mounts(tmp_path, HF_HOME = "hf", TRITON_CACHE_DIR = "triton")

    for target, name in (
        ("/workspace/.cache/huggingface", "hf"),
        ("/workspace/.cache/triton", "triton"),
    ):
        assert mounts[target].startswith("/")
        assert os.path.realpath(mounts[target]) == os.path.realpath(tmp_path / name)
