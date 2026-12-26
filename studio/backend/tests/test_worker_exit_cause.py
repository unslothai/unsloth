# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from utils import host_memory, worker_exit_cause as wec  # noqa: E402
from utils.worker_stderr import unexpected_exit_message  # noqa: E402

if sys.platform == "win32":
    pytest.skip("reads Linux cgroups and kernel logs", allow_module_level = True)

SIGKILL = -signal.SIGKILL


def _v2(
    tmp_path,
    events: "str | None",
    rel = "/user.slice/studio.scope",
):
    root = tmp_path / "cg"
    directory = root / rel.lstrip("/")
    directory.mkdir(parents = True)
    if events is not None:
        (directory / "memory.events").write_text(events)
    proc = tmp_path / "self_cgroup"
    proc.write_text(f"0::{rel}\n")
    return str(root), str(proc), directory


def _events(oom_kill: int, group: int = 0) -> str:
    return f"low 0\nhigh 0\nmax 12\noom 3\noom_kill {oom_kill}\noom_group_kill {group}\n"


def test_v2_counter_increment_is_a_delta(tmp_path):
    root, proc, directory = _v2(tmp_path, _events(2))
    before = wec.oom_kill_counters(root, proc)
    assert before == {"v2:oom_kill": 2, "v2:oom_group_kill": 0}
    (directory / "memory.events").write_text(_events(3))
    assert wec.oom_kill_delta(before, wec.oom_kill_counters(root, proc)) == 1


def test_v2_group_kill_alone_counts(tmp_path):
    root, proc, directory = _v2(tmp_path, _events(0, 0))
    before = wec.oom_kill_counters(root, proc)
    (directory / "memory.events").write_text(_events(0, 1))
    assert wec.oom_kill_delta(before, wec.oom_kill_counters(root, proc)) == 1


def test_v2_no_increment(tmp_path):
    root, proc, _ = _v2(tmp_path, _events(5))
    before = wec.oom_kill_counters(root, proc)
    assert wec.oom_kill_delta(before, wec.oom_kill_counters(root, proc)) == 0


def test_missing_memory_events_is_unknown(tmp_path):
    root, proc, _ = _v2(tmp_path, None)
    assert wec.oom_kill_counters(root, proc) is None
    assert wec.oom_kill_delta(None, {"v2:oom_kill": 1}) is None
    assert wec.oom_kill_delta({"v2:oom_kill": 1}, None) is None


def test_missing_proc_self_cgroup_is_unknown(tmp_path):
    assert wec.oom_kill_counters(str(tmp_path), str(tmp_path / "absent")) is None


def test_only_own_cgroup_is_read_not_ancestors(tmp_path):
    root, proc, _ = _v2(tmp_path, None)
    (Path(root) / "user.slice" / "memory.events").write_text(_events(9))
    assert wec.oom_kill_counters(root, proc) is None


def test_escaping_cgroup_path_is_refused(tmp_path):
    root, proc, _ = _v2(tmp_path, _events(1))
    Path(proc).write_text("0::/../../etc\n")
    assert wec.oom_kill_counters(root, proc) is None


@pytest.mark.parametrize("base, member", [("/tenant", "/tenant/job"), ("/..", "/")])
def test_counters_when_the_mount_is_not_the_top_of_our_tree(tmp_path, monkeypatch, base, member):
    root, proc, directory = _v2(tmp_path, _events(3), rel = "/job")
    (directory / "cgroup.procs").write_text(f"{os.getpid()}\n")
    Path(proc).write_text(f"0::{member}\n")
    info = tmp_path / "mountinfo"
    info.write_text(f"36 30 0:30 {base} {os.path.realpath(root)} rw - cgroup2 cgroup2 rw\n")
    monkeypatch.setattr(host_memory, "PROC_SELF_MOUNTINFO", str(info), raising = False)
    assert wec.oom_kill_counters(root, proc) == {"v2:oom_kill": 3, "v2:oom_group_kill": 0}


def test_cgroup_v1_oom_control(tmp_path):
    root = tmp_path / "cg"
    directory = root / "memory" / "docker" / "abc"
    directory.mkdir(parents = True)
    (directory / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 4\n")
    proc = tmp_path / "self_cgroup"
    proc.write_text(
        "12:cpu,cpuacct:/docker/abc\n9:memory:/docker/abc\n1:name=systemd:/docker/abc\n"
    )
    before = wec.oom_kill_counters(str(root), str(proc))
    assert before == {"v1:oom_kill": 4}
    (directory / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 5\n")
    assert wec.oom_kill_delta(before, wec.oom_kill_counters(str(root), str(proc))) == 1


def test_cgroup_v1_without_oom_kill_counter_is_unknown(tmp_path):
    root = tmp_path / "cg"
    directory = root / "memory" / "docker" / "abc"
    directory.mkdir(parents = True)
    (directory / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\n")
    proc = tmp_path / "self_cgroup"
    proc.write_text("9:memory:/docker/abc\n")
    assert wec.oom_kill_counters(str(root), str(proc)) is None


def test_v1_and_v2_samples_never_compare():
    assert wec.oom_kill_delta({"v1:oom_kill": 1}, {"v2:oom_kill": 5}) is None


XID_79 = "NVRM: Xid (PCI:0000:3b:00): 79, pid=4242, name=python, GPU has fallen off the bus."
XID_OTHER_CARD = "NVRM: Xid (PCI:0000:af:00): 13, pid=777, name=other, Graphics Exception"
XID_NO_PID = (
    "NVRM: Xid (PCI:0000:3b:00): 48, An uncorrectable double bit error (DBE) has been detected"
)
XID_MIG = "NVRM: Xid (PCI:0000:3b:00 GPU-I:05): 31, pid=4242, Ch 00000010, intr 10000000. MMU Fault"


def test_parse_xid_lines():
    event = wec.parse_xid_line("host kernel: " + XID_79, 100.0)
    assert (event.code, event.pci, event.pid, event.context) == (79, (0, "3B:00"), 4242, "")
    event = wec.parse_xid_line(XID_NO_PID, 1.0)
    assert (event.code, event.pid) == (48, None)
    event = wec.parse_xid_line(XID_MIG, 1.0)
    assert (event.code, event.pci, event.context) == (31, (0, "3B:00"), "GPU-I:05")
    assert wec.parse_xid_line("NVRM: GPU at PCI:0000:3b:00: GPU-1234", 1.0) is None
    assert wec.parse_xid_line("random line", 1.0) is None


def test_parse_journal_and_dmesg_timestamps():
    journal = "1700000000.250000 host kernel: " + XID_79 + "\n-- No entries --\n"
    assert wec.parse_kernel_log(journal) == [(1700000000.25, "host kernel: " + XID_79)]
    dmesg = "[  120.500000] " + XID_79 + "\nnot a record\n"
    assert wec.parse_kernel_log(dmesg, boot_epoch = 1000.0) == [(1120.5, XID_79)]


def test_xid_time_and_pci_filter():
    start, end = 1000.0, 2000.0
    lines = [
        (900.0, XID_79),
        (1500.0, XID_79),
        (1500.5, XID_79),  # duplicate record
        (1600.0, XID_OTHER_CARD),
        (1700.0, XID_NO_PID),
        (2100.0, XID_NO_PID.replace("48", "94")),
    ]
    ours = {(0, "3B:00")}
    events = wec.xid_events(lines, start = start, end = end, gpus = ours)
    assert [(e.code, e.pid) for e in events] == [(79, 4242), (48, None)]
    unfiltered = wec.xid_events(lines, start = start, end = end, gpus = None)
    assert [e.code for e in unfiltered] == [79, 13, 48]


def test_normalize_pci_matches_nvidia_smi_and_xid_spellings():
    assert wec.normalize_pci("00000000:3B:00.0") == (0, "3B:00")
    assert wec.normalize_pci("0000:3b:00") == (0, "3B:00")
    assert wec.normalize_pci("garbage") is None


def test_oom_killed_pid_lines():
    lines = [
        (1500.0, "Out of memory: Killed process 4242 (python) total-vm:1kB"),
        (1500.0, "oom-kill:constraint=CONSTRAINT_NONE,task=python,pid=5151,uid=1000"),
        (10.0, "Out of memory: Killed process 6000 (python)"),
    ]
    assert wec.oom_killed_pids(lines, start = 1000.0, end = 2000.0) == {4242, 5151}


def _baseline(counters, gpu_ids = None):
    return wec.ExitBaseline(started_at = time.time() - 60, oom_counters = counters, gpu_ids = gpu_ids)


def _explain(
    baseline,
    exitcode,
    after,
    lines = (),
    pid = 4242,
    gpus = None,
):
    return wec.explain_worker_exit(
        baseline,
        pid,
        exitcode,
        counters = lambda: after,
        kernel_log = lambda start: list(lines),
        gpu_bus_ids = lambda ids: gpus,
        ram_summary = lambda: "0.3 GiB available of 31.2 GiB now",
    )


def test_sigkill_with_oom_increment_names_host_ram():
    cause = _explain(_baseline({"v2:oom_kill": 0}), SIGKILL, {"v2:oom_kill": 1})
    assert cause.startswith("The OS killed training because it ran out of memory")
    assert "an out-of-memory kill in Studio's memory cgroup" in cause
    assert "0.3 GiB available of 31.2 GiB now" in cause
    message = unexpected_exit_message(4242, SIGKILL, "", cause)
    assert message == ("Training process exited unexpectedly (pid=4242, exitcode=-9). " + cause)


def test_kernel_log_naming_the_worker_pid_attributes_without_cgroup():
    now = time.time()
    lines = [(now - 5, "Out of memory: Killed process 4242 (python)")]
    cause = _explain(_baseline(None), SIGKILL, None, lines)
    assert "ran out of memory (the kernel log names this process)" in cause


def test_oom_increment_without_sigkill_is_not_attributed():
    assert _explain(_baseline({"v2:oom_kill": 0}), 1, {"v2:oom_kill": 1}) == ""


def test_sigkill_without_oom_evidence_is_unchanged():
    assert _explain(_baseline({"v2:oom_kill": 2}), SIGKILL, {"v2:oom_kill": 2}) == ""
    assert _explain(_baseline(None), SIGKILL, None) == ""
    message = unexpected_exit_message(4242, SIGKILL, "", "")
    assert message == "Training process exited unexpectedly (pid=4242, exitcode=-9)"


def test_no_baseline_is_silent():
    assert _explain(None, SIGKILL, {"v2:oom_kill": 9}) == ""


def test_xid_on_worker_gpu_is_reported_and_other_cards_are_not():
    now = time.time()
    lines = [(now - 5, "host kernel: " + XID_79), (now - 4, XID_OTHER_CARD)]
    cause = _explain(_baseline(None, [0]), SIGKILL, None, lines, gpus = {(0, "3B:00")})
    assert "The NVIDIA driver reported Xid 79 on GPU 0000:3B:00" in cause
    assert "pid 4242" in cause
    assert "Xid 13" not in cause
    assert "host RAM" not in cause


def test_unreadable_kernel_log_falls_back_silently():
    def refuse(start):
        raise PermissionError("dmesg: read kernel buffer failed")

    cause = wec.explain_worker_exit(
        _baseline({"v2:oom_kill": 0}),
        4242,
        1,
        counters = lambda: {"v2:oom_kill": 0},
        kernel_log = refuse,
    )
    assert cause == ""


def test_run_quietly_returns_none_for_refused_or_missing(monkeypatch):
    assert wec._run_quietly(["definitely-not-a-binary-xyz"]) is None
    assert wec._run_quietly(["false"]) is None


def test_traceback_line_and_cause_together():
    cause = _explain(_baseline({"v2:oom_kill": 0}), SIGKILL, {"v2:oom_kill": 1})
    message = unexpected_exit_message(7, SIGKILL, "Fatal Python error: Segmentation fault\n", cause)
    assert message.startswith(
        "Training process exited unexpectedly (pid=7, exitcode=-9): "
        "Fatal Python error: Segmentation fault. The OS killed training"
    )


@pytest.mark.skipif(sys.platform.startswith("linux"), reason = "non-Linux behaviour")
def test_off_linux_nothing_is_sampled():
    assert wec.capture_baseline([0]) is None
    assert wec.oom_kill_counters() is None


def test_off_linux_nothing_is_sampled_simulated(monkeypatch):
    monkeypatch.setattr(wec.sys, "platform", "win32")
    assert wec.capture_baseline([0]) is None
    assert wec.oom_kill_counters() is None
    monkeypatch.setattr(wec.sys, "platform", "darwin")
    assert wec.capture_baseline([0]) is None


def test_cause_after_a_crash_line_ending_in_a_period():
    message = unexpected_exit_message(7, SIGKILL, "Fatal Python error: Aborted.\n", "Cause.")
    assert "Aborted.." not in message
    assert message.endswith("Fatal Python error: Aborted. Cause.")


def test_run_quietly_keeps_only_the_tail(monkeypatch):
    monkeypatch.setattr(wec, "_KERNEL_LOG_MAX_BYTES", 1000)
    out = wec._run_quietly(["sh", "-c", "head -c 200000 /dev/zero | tr '\\0' a; printf END"])
    assert out is not None and len(out) == 1000 and out.endswith("aEND")


def test_run_quietly_gives_up_on_a_slow_reader(monkeypatch):
    monkeypatch.setattr(wec, "_KERNEL_LOG_TIMEOUT_S", 0.3)
    assert wec._run_quietly(["sh", "-c", "printf x; sleep 5"]) is None


def test_gpu_bus_ids_join_through_cuda_ordinals_not_smi_rows():
    devices = [("00000000:51:00.0", False, 0, "a"), ("00000000:62:00.0", False, 0, "b")]
    got = wec._gpu_bus_ids([2], parent_ids = lambda: [5, 2], cuda_devices = lambda: devices)
    assert got == {(0, "62:00")}


def test_gpu_bus_ids_mig_slices_share_the_parent_card():
    devices = [("00000000:51:00.0", False, 0, "mig0"), ("00000000:51:00.0", False, 0, "mig1")]
    got = wec._gpu_bus_ids([1], parent_ids = lambda: [0, 1], cuda_devices = lambda: devices)
    assert got == {(0, "51:00")}


def test_gpu_bus_ids_unknown_when_the_join_is_not_certain():
    one = [("00000000:51:00.0", False, 0, "a")]
    assert wec._gpu_bus_ids([0], parent_ids = lambda: [0, 1], cuda_devices = lambda: one) is None
    assert wec._gpu_bus_ids([3], parent_ids = lambda: [0], cuda_devices = lambda: one) is None
    assert wec._gpu_bus_ids([0], parent_ids = lambda: [0], cuda_devices = lambda: [None]) is None
    assert wec._gpu_bus_ids([0], parent_ids = lambda: [0], cuda_devices = lambda: None) is None
