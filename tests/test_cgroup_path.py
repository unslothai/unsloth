# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The readers of a container's limits find its group when /sys/fs/cgroup is not mounted from the top of the tree, or
shows the host's tree (docker run -v /sys/fs/cgroup:/sys/fs/cgroup)."""

import ast
import builtins
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason = "Linux mount paths")
ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def _load(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name.replace(".", "/") + ".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A group with 8 GiB (6 used) and 2 CPUs. ``tree(kind)`` returns its /proc/self/cgroup and mounted root."""
    # The package itself is not imported: its start would patch transformers for the tests after this one.
    monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
    helper = _load(monkeypatch, "unsloth._cgroup_path")
    root = Path(os.path.realpath(tmp_path)) / "cg"

    def build(kind):
        base, member, group = {
            "part of the tree": ("/tenant", "/tenant/job", "job"),
            "tree of the host": ("/../..", "/", "system.slice/docker-1.scope"),
        }[kind]
        folder = root / group
        folder.mkdir(parents = True)
        for name, text in (
            ("memory.max", 8 * GIB),
            ("memory.current", 6 * GIB),
            ("cpu.max", "200000 100000"),
            ("cgroup.procs", f"0\n{os.getpid()}"),
        ):
            (folder / name).write_text(f"{text}\n")
        (tmp_path / "cgroup").write_text(f"0::{member}\n")
        (tmp_path / "mountinfo").write_text(f"36 30 0:30 {base} {root} rw - cgroup2 cgroup2 rw\n")
        monkeypatch.setattr(helper, "PROC_SELF_MOUNTINFO", str(tmp_path / "mountinfo"))
        return str(tmp_path / "cgroup"), str(root)

    return build


KINDS = pytest.mark.parametrize("kind", ["part of the tree", "tree of the host"])


@KINDS
def test_async_checkpoint_room(tree, monkeypatch, kind):
    module = _load(monkeypatch, "unsloth.models._async_checkpoint")
    assert module._cgroup_headroom(*tree(kind)) == 2 * GIB


@KINDS
def test_memory_report(tree, monkeypatch, kind):
    module = _load(monkeypatch, "unsloth.utils.run_report")
    assert module._cgroup_memory(*tree(kind)) == (8 * GIB, 2 * GIB)


@KINDS
def test_cuda_build_threads(tree, monkeypatch, kind):
    module = _load(monkeypatch, "unsloth._cuda_build_threads")
    proc, root = tree(kind)
    assert module._cpu_quota(root, proc) == 2.0


def test_fsdp2_merged_save_room(tree, monkeypatch):
    """This reader has fixed paths, so its files are read through ``open`` of the module."""
    module = _load(monkeypatch, "unsloth.models.fsdp2_save")
    proc, root = tree("part of the tree")
    info = Path(proc).with_name("mountinfo")
    info.write_text("36 30 0:30 /tenant /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n")
    real_realpath = os.path.realpath
    monkeypatch.setattr(
        os.path,
        "realpath",
        lambda p, **kw: p if str(p).startswith("/sys/fs") else real_realpath(p, **kw),
    )

    def fake_open(path, *args, **kwargs):
        path = str(path).replace("/proc/self/cgroup", proc).replace("/sys/fs/cgroup", root)
        return builtins.open(path, *args, **kwargs)

    monkeypatch.setattr(module, "open", fake_open, raising = False)
    assert module._cgroup_available_bytes() == 2 * GIB


def test_studio_has_the_same_rule():
    """Studio's backend cannot import this package, so it carries a copy of the function."""

    def shape(path):
        body = ast.parse((ROOT / path).read_text(encoding = "utf-8")).body
        function = next(n for n in body if getattr(n, "name", "") == "cgroup_path_in_mount")
        return ast.dump(function)

    assert shape("unsloth/_cgroup_path.py") == shape("studio/backend/utils/host_memory.py")
