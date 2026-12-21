# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""OpenMP / MKL pools default to a cgroup CPU quota below the visible CPUs (a container's --cpus): OpenMP sizes its
pool by the cores it sees, and 128 threads on a 4-CPU quota turn a 1 ms CPU op into ~0.2 s."""

import pytest

import utils.cpu_threads as cpu_threads
from utils.cpu_threads import configure_cpu_threads


@pytest.fixture
def host(monkeypatch):
    def set_host(cpus, quota):
        monkeypatch.setattr(cpu_threads, "_usable_cpus", lambda: cpus)
        monkeypatch.setattr(cpu_threads, "_cpu_quota_cpus", lambda: quota)
        monkeypatch.setattr(cpu_threads, "_openblas_memory_headroom", lambda: None)
        monkeypatch.setattr(cpu_threads, "_linux_physical_cores", lambda *a, **k: None)

    return set_host


def test_quota_below_visible_cpus_sizes_openmp_and_mkl(host):
    host(255, 4)
    env = {}
    configure_cpu_threads(env)
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"


@pytest.mark.parametrize("quota", [None, 255, 512])
def test_no_quota_or_a_quota_at_the_core_count_leaves_openmp_alone(host, quota):
    host(255, quota)
    env = {}
    configure_cpu_threads(env)
    assert "OMP_NUM_THREADS" not in env and "MKL_NUM_THREADS" not in env


@pytest.mark.parametrize("quota, want", [(3, "3"), (30, "8")])
def test_openblas_default_never_exceeds_the_quota(host, quota, want):
    host(255, quota)
    env = {}
    configure_cpu_threads(env)
    assert env["OPENBLAS_NUM_THREADS"] == want


@pytest.mark.parametrize("user", ["OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_a_users_own_pool_size_keeps_both_pools(host, user):
    # torch reads MKL_NUM_THREADS over OMP_NUM_THREADS: seeding the other would override the user's count.
    host(255, 4)
    env = {user: "1"}
    configure_cpu_threads(env)
    assert env == {user: "1", "OPENBLAS_NUM_THREADS": "4"}


@pytest.mark.parametrize("quota, seeded", [(48, False), (40, True)])
def test_a_quota_above_the_physical_cores_leaves_torchs_default(host, monkeypatch, quota, seeded):
    # 48 cores / 96 threads: torch already runs 48, so a 48-CPU quota must not raise it.
    host(96, quota)
    monkeypatch.setattr(cpu_threads, "_linux_physical_cores", lambda *a, **k: 48)
    env = {}
    configure_cpu_threads(env)
    assert ("OMP_NUM_THREADS" in env) is seeded


def test_cgroup_v1_walks_this_cgroups_cpu_path(tmp_path):
    root = tmp_path / "cpu,cpuacct"
    leaf = root / "system.slice" / "job.service"
    leaf.mkdir(parents = True)
    for d, q in ((root, "-1"), (root / "system.slice", "-1"), (leaf, "200000")):
        (d / "cpu.cfs_quota_us").write_text(q + "\n")
        (d / "cpu.cfs_period_us").write_text("100000\n")
    proc = tmp_path / "cgroup"
    proc.write_text("5:memory:/x\n3:cpu,cpuacct:/system.slice/job.service\n0::/\n")
    assert cpu_threads._cgroup_v1_cpu_quota((str(root),), str(proc)) == pytest.approx(2.0)
    # A namespaced mount shows the host path in /proc/self/cgroup but only its own cgroup at the root.
    proc.write_text("3:cpu,cpuacct:/docker/abc\n")
    (root / "cpu.cfs_quota_us").write_text("300000\n")
    assert cpu_threads._cgroup_v1_cpu_quota((str(root),), str(proc)) == pytest.approx(3.0)


def test_unsloth_cpu_threads_still_decides(host):
    host(255, 4)
    env = {"UNSLOTH_CPU_THREADS": "12"}
    configure_cpu_threads(env)
    assert env["OMP_NUM_THREADS"] == "12"


def test_an_unreadable_quota_never_breaks_startup(monkeypatch):
    def boom():
        raise RuntimeError("no cgroup")

    monkeypatch.setattr(cpu_threads, "_cpu_quota_cpus", boom)
    monkeypatch.setattr(cpu_threads, "_openblas_memory_headroom", lambda: None)
    env = {}
    configure_cpu_threads(env)
    assert "OMP_NUM_THREADS" not in env


@pytest.mark.parametrize(
    "quota, period, want",
    [
        ("3060000", "100000", 30.6),
        ("400000", "100000", 4.0),
        ("50000", "100000", 0.5),
        ("-1", "100000", None),
    ],
)
def test_cgroup_v1_cfs_quota(tmp_path, quota, period, want):
    (tmp_path / "cpu.cfs_quota_us").write_text(quota + "\n")
    (tmp_path / "cpu.cfs_period_us").write_text(period + "\n")
    got = cpu_threads._cgroup_v1_cpu_quota((str(tmp_path / "missing"), str(tmp_path)))
    assert got == pytest.approx(want) if want is not None else got is None


def test_cgroup_v2_takes_the_tightest_level(tmp_path):
    leaf = tmp_path / "a" / "b"
    leaf.mkdir(parents = True)
    (tmp_path / "a" / "cpu.max").write_text("250000 100000\n")
    (leaf / "cpu.max").write_text("max 100000\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/a/b\n")
    assert cpu_threads._cgroup_v2_cpu_quota(str(tmp_path), str(proc)) == pytest.approx(2.5)
    (tmp_path / "a" / "cpu.max").write_text("max 100000\n")
    assert cpu_threads._cgroup_v2_cpu_quota(str(tmp_path), str(proc)) is None


@pytest.mark.parametrize(
    "v2, v1, want",
    [(30.6, None, 30), (None, 30.6, 30), (0.5, None, 1), (6.0, 2.0, 6), (None, None, None)],
)
def test_quota_is_floored_to_whole_cpus_and_prefers_v2(monkeypatch, v2, v1, want):
    # The Vast RTX 4090 box: cgroup v1, cfs 3060000 / 100000 = 30.6 CPUs, 255 visible -> 30 threads.
    monkeypatch.setattr(cpu_threads.sys, "platform", "linux")
    monkeypatch.setattr(cpu_threads, "_cgroup_v2_cpu_quota", lambda: v2)
    monkeypatch.setattr(cpu_threads, "_cgroup_v1_cpu_quota", lambda: v1)
    assert cpu_threads._cpu_quota_cpus() == want


def test_torch_reads_the_fitted_pool_size():
    """End to end: configured before torch loads (as run.py / main.py do), torch's intra-op pool is sized as if the
    quota had been exported as OMP / MKL_NUM_THREADS."""
    pytest.importorskip("torch")
    import subprocess
    import sys
    from pathlib import Path

    report = (
        "import os, torch\n"
        "print('POOLS', os.environ.get('OMP_NUM_THREADS'), os.environ.get('MKL_NUM_THREADS'))\n"
        "print('THREADS', torch.get_num_threads())\n"
    )
    configured = (
        "import utils.cpu_threads as c\n"
        "c._cpu_quota_cpus = lambda: 3\n"
        "c._usable_cpus = lambda: 255\n"
        "c._linux_physical_cores = lambda *a, **k: None\n"
        "c.configure_cpu_threads()\n"
    ) + report
    env = {
        k: v
        for k, v in __import__("os").environ.items()
        if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "UNSLOTH_CPU_THREADS")
    }

    def run(code, extra):
        r = subprocess.run(
            [sys.executable, "-c", code],
            cwd = str(Path(__file__).resolve().parent.parent),
            env = {**env, **extra},
            capture_output = True,
            text = True,
            timeout = 240,
        )
        assert r.returncode == 0, r.stdout[-1000:] + r.stderr[-2000:]
        return r.stdout.splitlines()

    lines = run(configured, {})
    assert "POOLS 3 3" in lines, lines
    # torch itself may run fewer than 3: with MKL, at most one thread per physical core (a 2-core CI runner gives
    # 2). The reference is torch given the same pools by hand, so the check holds on any runner.
    reference = run(report, {"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3"})
    threads = [line for line in lines if line.startswith("THREADS")]
    assert threads == [line for line in reference if line.startswith("THREADS")], (lines, reference)
