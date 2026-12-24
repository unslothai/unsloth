# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from auth import storage as auth_storage
from core import colab_launcher as cl
from core.inference import linked_instances
from storage import colab_sessions_db, credential_secrets, linked_instances_db

_REAL_DETECT = cl.detect_runner
NL = chr(10)
REMOTE_KEY = "sk-unsloth-" + "b" * 32
TUNNEL = "https://quiet-otter.trycloudflare.com"
READY_PROBE = "UNSLOTH_PROBE uv=yes\nUNSLOTH_PROBE cli=/root/.local/bin/colab\nUNSLOTH_PROBE auth=oauth2\nUNSLOTH_PROBE sessions_rc=0\n[colab] No active sessions found on server."


@pytest.fixture(autouse = True)
def isolated_databases(tmp_path, monkeypatch):
    studio_db = tmp_path / "studio.db"
    monkeypatch.setattr(auth_storage, "DB_PATH", tmp_path / "auth.db")
    monkeypatch.setattr(auth_storage, "_credential_encryption_key_cache", None)
    for module in (credential_secrets, linked_instances_db):
        monkeypatch.setattr(module, "studio_db_path", lambda: studio_db)
        monkeypatch.setattr(module, "ensure_dir", lambda p: p.mkdir(parents = True, exist_ok = True))
        monkeypatch.setattr(module, "_schema_ready", set())
    monkeypatch.setattr(
        credential_secrets,
        "get_or_create_credential_encryption_key",
        auth_storage.get_or_create_credential_encryption_key,
    )
    monkeypatch.setattr(linked_instances, "_catalog_cache", {})
    monkeypatch.setattr(cl, "detect_runner", lambda: cl.Runner("native"))
    monkeypatch.setattr(cl, "_job", None)
    yield studio_db


class FakeColab:
    """Stands in for bash + the colab CLI; answers by what the script asks for."""

    def __init__(
        self,
        *,
        probe = READY_PROBE,
        new = (0, "[colab] Session READY."),
        install = None,
        start = None,
    ):
        self.probe = probe
        self.new = new
        self.install = install if install is not None else (0, "Installing...\n" + cl.INSTALL_OK)
        self.start = (
            start
            if start is not None
            else (
                0,
                "booting\n" + cl.LINK_MARKER + json.dumps({"url": TUNNEL, "api_key": REMOTE_KEY}),
            )
        )
        self.calls: list[tuple[str, str]] = []
        self.stop_rc = (0, "[colab] Session terminated.")
        self.status_rc = (0, "[colab] Session 'x' not found.")
        self.sessions = (0, "[colab] No active sessions found on server.")
        self.on_new = None
        self.on_install = None
        self.on_start = None
        self.start_timed_out = False

    def __call__(
        self,
        runner,
        script,
        *,
        stdin = None,
        timeout,
        on_line = None,
        cancel = None,
    ):
        if script == cl.PROBE_SCRIPT:
            kind, (rc, out) = "probe", (0, self.probe)
        elif " new " in script:
            kind, (rc, out) = "new", self.new
            if self.on_new:
                self.on_new(cancel)
        elif " stop " in script:
            kind, (rc, out) = "stop", self.stop_rc
        elif " status " in script:
            kind, (rc, out) = "status", self.status_rc
        elif script.endswith(" sessions"):
            kind, (rc, out) = "sessions", self.sessions
        elif stdin and cl.INSTALL_OK.split()[0] in stdin and "setup.sh" in stdin:
            kind, (rc, out) = "install", self.install
            if self.on_install:
                self.on_install(cancel)
        elif stdin and "UNSLOTH_LINK" in stdin:
            kind, (rc, out) = "start", self.start
            if self.on_start:
                self.on_start(cancel)
                if self.start_timed_out:
                    self.calls.append((kind, script))
                    return cl.ShellResult(-1, "", True)
        elif script.startswith("rm -f ") and "colab-cli/history" in script:
            kind, (rc, out) = "forget", (0, "")
        else:
            raise AssertionError(f"unexpected script: {script[:80]}")
        self.calls.append((kind, script))
        for line in out.splitlines():
            if on_line:
                on_line(line)
        return cl.ShellResult(rc, out)

    def kinds(self) -> list[str]:
        return [k for k, _ in self.calls]


def _job(name = "colab-l4", gpu = "L4") -> cl.LaunchJob:
    return cl.LaunchJob(id = "j", name = name, gpu = gpu, session = f"unsloth-{name}")


def test_parse_link_reads_the_marker_line():
    out = "noise\n" + cl.LINK_MARKER + json.dumps({"url": TUNNEL, "api_key": REMOTE_KEY}) + "\nmore"
    assert cl.parse_link(out) == {"url": TUNNEL, "api_key": REMOTE_KEY}


@pytest.mark.parametrize(
    "out, needle",
    [
        ("no marker here", "never reported"),
        (cl.LINK_MARKER + "{not json", "never reported"),
        (
            cl.LINK_MARKER + json.dumps({"error": "RuntimeError: tunnel " + REMOTE_KEY}),
            "did not start",
        ),
        (
            cl.LINK_MARKER + json.dumps({"url": "http://x.trycloudflare.com", "api_key": "k"}),
            "incomplete",
        ),
        (cl.LINK_MARKER + json.dumps({"url": TUNNEL}), "incomplete"),
    ],
)
def test_parse_link_failures(out, needle):
    with pytest.raises(cl.LaunchError) as err:
        cl.parse_link(out)
    assert needle in str(err.value)
    assert REMOTE_KEY not in str(err.value)


def test_status_not_found_exits_zero_but_is_not_alive():
    assert not cl.session_alive("[colab] Session 'unsloth-colab-l4' not found.", "unsloth-colab-l4")
    assert cl.session_alive(
        "[unsloth-colab-l4] https://x.colab.dev | Hardware: L4 | Shape: STANDARD | Variant: GPU",
        "unsloth-colab-l4",
    )


@pytest.mark.parametrize(
    "probe, state, setup_has",
    [
        (
            "UNSLOTH_PROBE cli=missing",
            "missing_cli",
            "curl -LsSf https://astral.sh/uv/install.sh | sh",
        ),
        (
            "UNSLOTH_PROBE uv=yes\nUNSLOTH_PROBE cli=/c\nUNSLOTH_PROBE auth=none",
            "signed_out",
            "colab --auth oauth2 sessions",
        ),
        (
            "UNSLOTH_PROBE cli=/c\nUNSLOTH_PROBE auth=oauth2\nUNSLOTH_PROBE sessions_rc=1\nAborted.",
            "signed_out",
            "colab --auth oauth2 sessions",
        ),
        (
            "UNSLOTH_PROBE cli=/c\nUNSLOTH_PROBE kernel_client=bad",
            "kernel_client",
            "jupyter-kernel-client",
        ),
        ("", "unsupported", "wsl --install -d Ubuntu-24.04"),
        (READY_PROBE, "ready", None),
    ],
)
def test_capability_states(monkeypatch, probe, state, setup_has):
    monkeypatch.setattr(cl, "run_shell", FakeColab(probe = probe))
    cap = cl.capability(cl.Runner("wsl", "Ubuntu-24.04"))
    assert cap["state"] == state
    assert cap["ready"] is (state == "ready")
    assert cap["runner"] == "wsl" and cap["distro"] == "Ubuntu-24.04"
    if setup_has:
        assert any(setup_has in c for c in cap["setup"])
    else:
        assert cap["setup"] == [] and cap["auth"] == "oauth2"


def test_capability_with_uv_skips_the_uv_installer(monkeypatch):
    monkeypatch.setattr(
        cl, "run_shell", FakeColab(probe = "UNSLOTH_PROBE uv=yes\nUNSLOTH_PROBE cli=missing")
    )
    assert cl.capability()["setup"] == [
        "uv tool install google-colab-cli --with keyrings.alt",
        "colab --auth oauth2 sessions",
    ]


def test_no_wsl_on_windows_is_unsupported(monkeypatch):
    monkeypatch.setattr(cl.sys, "platform", "win32")
    monkeypatch.setattr(cl.shutil, "which", lambda name: None)
    monkeypatch.setattr(cl, "detect_runner", _REAL_DETECT)
    assert cl.detect_runner() is None
    cap = cl.capability()
    assert cap["state"] == "unsupported" and cap["setup"][0].startswith("wsl --install")
    # Pasted into the same Windows terminal: everything after the install runs in the new distro.
    rest = cap["setup"][1:]
    assert rest and all(c.startswith('wsl -d Ubuntu-24.04 -- bash -lc "') for c in rest)
    assert any("curl -LsSf https://astral.sh/uv/install.sh | sh" in c for c in rest)
    assert all(c.count('"') == 2 and "$" not in c for c in rest)


@pytest.mark.parametrize("how", ["timeout", "cancel"])
def test_a_killed_start_step_still_drops_the_cli_history(monkeypatch, how):
    fake = FakeColab()
    job = _job()
    if how == "timeout":
        fake.start_timed_out = True
        fake.on_start = lambda cancel: None
    else:
        fake.on_start = lambda cancel: job.cancel.set()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(job)
    assert job.state == ("failed" if how == "timeout" else "cancelled")
    kinds = fake.kinds()
    assert kinds[kinds.index("start") + 1] == "forget" and kinds[-1] == "stop"


def test_colab_flags_are_global_and_auth_is_passed():
    script = cl._colab("unsloth-a", "oauth2", "exec", "-s", "unsloth-a")
    colab_part = script.split("&& ", 1)[1]
    assert colab_part.startswith(
        "colab --config ~/.config/unsloth-studio/colab/unsloth-a.json --auth oauth2 exec"
    )
    assert "--env" not in script


def test_launch_links_the_vm_and_never_exposes_the_key(monkeypatch):
    fake = FakeColab()
    stages = []
    real = fake.__call__

    def spy(runner, script, **kw):
        stages.append(job.stage)
        return real(runner, script, **kw)

    monkeypatch.setattr(cl, "run_shell", spy)
    job = _job()
    cl._run_job(job)

    assert job.state == "ready" and job.stage == "ready", job.error
    assert fake.kinds() == ["probe", "new", "install", "start", "forget"]
    assert stages == ["allocating", "allocating", "installing", "starting", "ready"]
    new_script = fake.calls[1][1]
    assert "new -s unsloth-colab-l4 --gpu L4" in new_script
    assert fake.calls[4][1] == "rm -f ~/.config/colab-cli/history/unsloth-colab-l4.jsonl"

    instance = linked_instances_db.get_instance_by_name("colab-l4")
    assert instance["base_url"] == TUNNEL and job.instance_id == instance["id"]
    assert linked_instances_db.get_api_key(instance["id"]) == REMOTE_KEY
    record = colab_sessions_db.get("unsloth-colab-l4")
    assert (
        record["instance_id"] == instance["id"]
        and record["gpu"] == "L4"
        and record["auth"] == "oauth2"
    )

    public = json.dumps(job.public())
    assert REMOTE_KEY not in public and "sk-unsloth-" not in public
    assert not any(line.startswith("UNSLOTH_LINK") for line in job.log)
    assert "api_key" not in json.dumps(cl.list_sessions())


def test_a_key_in_ordinary_output_is_redacted(monkeypatch):
    fake = FakeColab(install = (0, f"echo {REMOTE_KEY}\n" + cl.INSTALL_OK))
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    cl._run_job(job)
    assert REMOTE_KEY not in json.dumps(job.public())


def test_install_that_exits_zero_without_the_marker_fails_and_stops_the_vm(monkeypatch):
    fake = FakeColab(
        install = (0, "Traceback (most recent call last):\nCalledProcessError: git clone")
    )
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    cl._run_job(job)
    assert job.state == "failed" and "Installing Unsloth Studio" in job.error
    assert "git clone" in job.error
    assert fake.kinds() == ["probe", "new", "install", "stop"]
    assert colab_sessions_db.get(job.session) is None
    assert linked_instances_db.list_instances() == []


def test_capacity_error_names_the_gpu_and_stops(monkeypatch):
    fake = FakeColab(new = (1, "HTTP 412 Precondition Failed: TooManyAssignments"))
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job(gpu = "H100", name = "colab-h100")
    cl._run_job(job)
    assert job.state == "failed" and "no H100" in job.error
    assert fake.kinds()[-1] == "stop"


def test_start_error_is_reported_and_stops(monkeypatch):
    fake = FakeColab(
        start = (
            0,
            cl.LINK_MARKER
            + json.dumps({"error": "RuntimeError: the Cloudflare tunnel did not produce a URL"}),
        )
    )
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    cl._run_job(job)
    assert job.state == "failed" and "Cloudflare tunnel" in job.error
    assert fake.kinds()[-1] == "stop" and linked_instances_db.list_instances() == []


def test_not_signed_in_fails_before_allocating(monkeypatch):
    fake = FakeColab(probe = "UNSLOTH_PROBE cli=/c\nUNSLOTH_PROBE auth=none")
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    cl._run_job(job)
    assert job.state == "failed" and "not signed in" in job.error
    assert job.setup == ["colab --auth oauth2 sessions"]
    assert fake.kinds() == ["probe"]
    assert colab_sessions_db.list_all() == []


def test_cancel_during_install_stops_the_vm(monkeypatch):
    fake = FakeColab()
    job = _job()
    fake.on_install = lambda cancel: job.cancel.set()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(job)
    assert job.state == "cancelled"
    assert fake.kinds() == ["probe", "new", "install", "stop"]
    assert colab_sessions_db.list_all() == []


@pytest.mark.parametrize("install_fails", [False, True])
def test_a_launch_whose_vm_could_not_be_stopped_says_so(monkeypatch, install_fails):
    fake = FakeColab(**({"install": (0, "setup.sh failed")} if install_fails else {}))
    job = _job()
    if not install_fails:
        fake.on_install = lambda cancel: job.cancel.set()
    monkeypatch.setattr(cl, "run_shell", fake)

    def stop(*args, **kwargs):
        raise cl.LaunchError("network down")

    monkeypatch.setattr(cl, "_stop_session", stop)
    cl._run_job(job)
    # The dialog shows "The VM was stopped." for a cancelled launch.
    assert job.state == "failed" and "Could not stop" in job.error
    assert ("Installing" in job.error) is install_fails and len(cl.list_sessions()) == 1


def test_stop_removes_the_link_and_the_record(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(_job())
    cl.stop_session("unsloth-colab-l4")
    assert fake.kinds()[-1] == "stop"
    assert linked_instances_db.list_instances() == [] and cl.list_sessions() == []


def test_a_failed_stop_keeps_the_record_only_while_status_shows_the_vm(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(_job())

    fake.stop_rc = (1, "ConnectionError: network down")
    fake.status_rc = (
        0,
        "[unsloth-colab-l4] https://x.colab.dev | Hardware: L4 | Shape: STANDARD | Variant: GPU",
    )
    with pytest.raises(cl.LaunchError):
        cl.stop_session("unsloth-colab-l4")
    assert len(cl.list_sessions()) == 1 and len(linked_instances_db.list_instances()) == 1

    # `colab status` exits 0 for a missing session; the message, not the code, says it is gone.
    fake.status_rc = (0, "[colab] Session 'unsloth-colab-l4' not found.")
    cl.stop_session("unsloth-colab-l4")
    assert fake.kinds()[-2:] == ["stop", "status"]
    assert cl.list_sessions() == [] and linked_instances_db.list_instances() == []

    with pytest.raises(KeyError):
        cl.stop_session("unsloth-colab-l4")


def test_stop_that_reports_not_found_is_already_stopped(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(_job())
    fake.stop_rc = (1, "[colab] Session 'unsloth-colab-l4' not found.")
    cl.stop_session("unsloth-colab-l4")
    assert fake.kinds()[-1] == "stop" and cl.list_sessions() == []


def test_stop_keeps_the_record_when_the_cli_is_gone(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(_job())
    fake.stop_rc = (127, "bash: line 1: colab: command not found")
    fake.status_rc = (127, "bash: line 1: colab: command not found")
    with pytest.raises(cl.LaunchError):
        cl.stop_session("unsloth-colab-l4")
    assert len(cl.list_sessions()) == 1 and len(linked_instances_db.list_instances()) == 1


def test_start_launch_validates_before_spawning(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    with pytest.raises(ValueError):
        cl.start_launch("V100", "colab-x")
    with pytest.raises(ValueError):
        cl.start_launch("T4", "Bad/Name")
    linked_instances_db.create_instance("taken", "http://127.0.0.1:1", "k")
    with pytest.raises(ValueError):
        cl.start_launch("T4", "taken")
    assert fake.calls == []


def test_start_launch_runs_in_the_background_and_allows_one_at_a_time(monkeypatch):
    gate = threading.Event()
    fake = FakeColab()
    fake.on_install = lambda cancel: gate.wait(5)
    monkeypatch.setattr(cl, "run_shell", fake)
    job = cl.start_launch("t4", "colab-t4")
    assert job["gpu"] == "T4" and job["state"] == "running"
    with pytest.raises(ValueError):
        cl.start_launch("L4", "colab-other")
    gate.set()
    for _ in range(100):
        if cl.current_job()["state"] != "running":
            break
        time.sleep(0.05)
    assert cl.current_job()["state"] == "ready"


def test_vm_scripts_are_valid_python():
    compile(cl.INSTALL_SCRIPT.format(repo = cl.REPO_URL, branch = cl.REPO_BRANCH), "install", "exec")
    start = cl.START_SCRIPT.format(launcher = cl.LAUNCHER_SCRIPT)
    compile(start, "start", "exec")
    compile(cl.LAUNCHER_SCRIPT, "launcher", "exec")
    assert "--env" not in start


def test_a_cancel_while_linking_stops_the_vm_and_drops_the_link(monkeypatch):
    from core.inference import linked_instances as linked

    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    real_normalize = linked.normalize_base_url

    def slow_normalize(url):
        job.cancel.set()
        return real_normalize(url)

    monkeypatch.setattr(linked, "normalize_base_url", slow_normalize)
    cl._run_job(job)
    assert job.state == "cancelled"
    assert fake.kinds()[-1] == "stop"
    assert linked_instances_db.list_instances() == [] and cl.list_sessions() == []


def test_a_cancel_racing_the_ready_transition_never_leaves_a_cancelled_vm_running(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    monkeypatch.setattr(cl, "_job", job)
    real_create = linked_instances_db.create_instance

    def create_then_cancel(*args, **kwargs):
        instance = real_create(*args, **kwargs)
        cl.cancel_launch()
        return instance

    monkeypatch.setattr(cl.linked_instances_db, "create_instance", create_then_cancel)
    cl._run_job(job)
    assert job.state == "cancelled" and fake.kinds()[-1] == "stop"

    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    monkeypatch.setattr(cl.linked_instances_db, "create_instance", real_create)
    job = _job(name = "colab-t4", gpu = "T4")
    monkeypatch.setattr(cl, "_job", job)
    real_add = job.add

    def add_then_cancel(line):
        real_add(line)
        if line.startswith("Linked as"):
            cl.cancel_launch()

    monkeypatch.setattr(job, "add", add_then_cancel)
    cl._run_job(job)
    assert job.state == "ready" and not job.cancel.is_set()
    assert "stop" not in fake.kinds()


@pytest.mark.skipif(shutil.which("bash") is None, reason = "needs bash")
def test_the_probe_reads_a_signed_in_cli_without_gnu_timeout(tmp_path):
    # Stock macOS has no `timeout`; a signed-in CLI must still probe as signed in.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool in ("head", "sed", "tail"):
        real = shutil.which(tool)
        (bindir / tool).write_text(f'#!/bin/sh{NL}exec "{real}" "$@"{NL}')
    (bindir / "colab").write_text(f"#!/bin/sh{NL}echo 'no sessions'{NL}")
    for script in bindir.iterdir():
        script.chmod(0o755)
    out = subprocess.run(
        [shutil.which("bash"), "-c", cl.PROBE_SCRIPT],
        env = {
            "PATH": str(bindir),
            "HOME": str(tmp_path),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        },
        capture_output = True,
        text = True,
        timeout = 60,
    ).stdout
    assert "UNSLOTH_PROBE auth=oauth2" in out
    assert "UNSLOTH_PROBE sessions_rc=0" in out, out


def test_stop_during_the_ready_transition_still_stops_the_vm(monkeypatch):
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    monkeypatch.setattr(cl, "_job", job)
    stopper: list[threading.Thread] = []

    class RacingEvent(threading.Event):
        def is_set(self):
            # Read first, then let the Stop through: the window between the check and ready.
            seen = super().is_set()
            if job.stage == "linking" and not stopper:
                stopper.append(threading.Thread(target = cl.stop_session, args = (job.session,)))
                stopper[0].start()
                stopper[0].join(0.3)
            return seen

    job.cancel = RacingEvent()
    cl._run_job(job)
    stopper[0].join(10)
    assert "stop" in fake.kinds() and cl.list_sessions() == []


def test_a_fresh_uv_is_called_by_path_until_the_terminal_picks_it_up():
    assert cl.setup_commands("missing_cli", has_uv = False) == [
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        "~/.local/bin/uv tool install google-colab-cli --with keyrings.alt",
        "~/.local/bin/colab --auth oauth2 sessions",
    ]
    assert cl.setup_commands("missing_cli", has_uv = True) == [
        "uv tool install google-colab-cli --with keyrings.alt",
        "colab --auth oauth2 sessions",
    ]
    assert cl.setup_commands("signed_out", has_uv = False) == ["colab --auth oauth2 sessions"]


def test_sign_in_names_the_uv_bin_colab_the_probe_found(monkeypatch):
    assert cl.setup_commands("signed_out", cli = "/home/u/.local/bin/colab") == [
        "~/.local/bin/colab --auth oauth2 sessions"
    ]
    assert cl.setup_commands("signed_out", cli = "/usr/bin/colab") == ["colab --auth oauth2 sessions"]
    probe = chr(10).join(
        [
            "UNSLOTH_PROBE uv=yes",
            "UNSLOTH_PROBE cli=/home/u/.local/bin/colab",
            "UNSLOTH_PROBE auth=none",
        ]
    )
    monkeypatch.setattr(cl, "run_shell", FakeColab(probe = probe))
    cap = cl.capability(cl.Runner("native"))
    assert cap["state"] == "signed_out"
    assert cap["setup"] == ["~/.local/bin/colab --auth oauth2 sessions"]


def test_the_kernel_client_repair_brings_uv_when_it_is_missing():
    repair = cl.setup_commands("kernel_client", has_uv = False)
    assert repair[0] == "curl -LsSf https://astral.sh/uv/install.sh | sh"
    assert repair[1].startswith("~/.local/bin/uv tool install --force google-colab-cli --with ")
    assert cl.setup_commands("kernel_client")[0].startswith("uv tool install --force")


@pytest.mark.skipif(shutil.which("bash") is None, reason = "needs bash")
def test_a_colab_in_the_uv_bin_dir_is_found_without_it_on_path(tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    colab = local_bin / "colab"
    colab.write_text(f"#!/bin/sh{NL}echo ok{NL}")
    colab.chmod(0o755)
    bash = shutil.which("bash")
    argv = cl.Runner("native").argv("command -v colab")
    out = subprocess.run(
        [bash, *argv[1:]],
        env = {**os.environ, "HOME": str(tmp_path), "PATH": os.path.dirname(bash)},
        capture_output = True,
        text = True,
        timeout = 60,
    ).stdout
    assert out.strip().endswith(".local/bin/colab"), out


def test_exec_reads_its_code_from_stdin_with_no_positional_argument(monkeypatch):
    # The real `colab exec` takes options only and rejects "-" with "unexpected extra argument".
    fake = FakeColab()
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(_job())
    execs = [
        shlex.split(s.split(" exec ", 1)[1]) for k, s in fake.calls if k in ("install", "start")
    ]
    assert len(execs) == 2
    for args in execs:
        assert args[::2] == ["-s", "--timeout"] and len(args) == 4


SIGN_IN_PROMPT = "Enter the authorization code: "
NO_KEYRING = "Warning: Could not read the OAuth token (No recommended backend was available.)"


def _probe_with_cli(
    tmp_path,
    cli: str,
    *,
    adc: bool = False,
) -> dict:
    """Runs the real probe against a stand-in colab; returns what it reported."""
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents = True)
    colab = local_bin / "colab"
    colab.write_text(f"#!/bin/sh{NL}{cli}{NL}")
    colab.chmod(0o755)
    if adc:
        creds = tmp_path / ".config" / "gcloud" / "application_default_credentials.json"
        creds.parent.mkdir(parents = True)
        creds.write_text("{}")
    env = {k: v for k, v in os.environ.items() if k != "GOOGLE_APPLICATION_CREDENTIALS"}
    out = subprocess.run(
        [shutil.which("bash"), *cl.Runner("native").argv(cl.PROBE_SCRIPT)[1:]],
        env = {**env, "HOME": str(tmp_path)},
        capture_output = True,
        text = True,
        timeout = 60,
    ).stdout
    lines = [l[len(cl.PROBE_MARKER) :] for l in out.splitlines() if l.startswith(cl.PROBE_MARKER)]
    return dict(l.split("=", 1) for l in lines)


@pytest.mark.skipif(shutil.which("bash") is None, reason = "needs bash")
@pytest.mark.parametrize(
    "cli, adc, auth",
    [
        # Signed in through the OS keyring: no token.json anywhere.
        ("echo '[colab] No active sessions found on server.'", False, "oauth2"),
        (f"echo '{SIGN_IN_PROMPT}'; exit 1", False, "none"),
        (f'[ "$2" = adc ] && exit 0; echo "{SIGN_IN_PROMPT}"; exit 1', True, "adc"),
        # The CLI reports unusable ADC and still exits 0.
        (
            '[ "$2" = adc ] && echo "No valid default credentials found." && exit 0; '
            f'echo "{SIGN_IN_PROMPT}"; exit 1',
            True,
            "none",
        ),
    ],
)
def test_the_probe_asks_the_cli_whether_it_is_signed_in(tmp_path, cli, adc, auth):
    facts = _probe_with_cli(tmp_path, cli, adc = adc)
    assert facts["auth"] == auth
    assert facts.get("sessions_rc") == (None if auth == "none" else "0")


@pytest.mark.skipif(shutil.which("bash") is None, reason = "needs bash")
def test_a_machine_without_a_keyring_is_told_how_to_keep_a_sign_in(tmp_path, monkeypatch):
    facts = _probe_with_cli(tmp_path, f"echo '{NO_KEYRING}'; echo '{SIGN_IN_PROMPT}'; exit 1")
    assert facts["keyring"] == "missing"
    # The stand-in is a shell script, so the probe's Python check on it always fails.
    facts = {**facts, "uv": "yes", "kernel_client": "ok"}
    probe = NL.join(f"{cl.PROBE_MARKER}{k}={v}" for k, v in facts.items())
    monkeypatch.setattr(cl, "run_shell", FakeColab(probe = probe))
    cap = cl.capability(cl.Runner("wsl"))
    assert cap["state"] == "signed_out" and "keyring" in cap["message"]
    assert cap["setup"] == [
        "uv tool install --force google-colab-cli --with keyrings.alt",
        "~/.local/bin/colab --auth oauth2 sessions",
    ]


def test_a_cancel_while_allocating_waits_for_the_vm_and_stops_it(monkeypatch):
    fake = FakeColab()
    job = _job()
    monkeypatch.setattr(cl, "_job", job)

    def on_new(cancel):
        assert cancel is None
        cl.cancel_launch()

    fake.on_new = on_new
    monkeypatch.setattr(cl, "run_shell", fake)
    cl._run_job(job)
    assert job.state == "cancelled" and fake.kinds() == ["probe", "new", "stop"]
    assert cl.list_sessions() == []


OTHER_VM = "[?] gpu-l4-other | Hardware: L4 | Shape: Standard | Variant: GPU"
LOST_VM = "[?] gpu-l4-lost | Hardware: L4 | Shape: Standard | Variant: GPU"


def test_a_vm_the_cli_never_saved_keeps_its_record_until_it_is_gone(monkeypatch):
    fake = FakeColab(
        probe = READY_PROBE + NL + OTHER_VM,
        new = (1, "[colab] Allocation request for L4 timed out."),
    )
    fake.stop_rc = (1, "[colab] Session 'unsloth-colab-l4' not found.")
    fake.sessions = (0, OTHER_VM + NL + LOST_VM)
    monkeypatch.setattr(cl, "run_shell", fake)
    job = _job()
    cl._run_job(job)
    assert job.state == "failed" and len(cl.list_sessions()) == 1
    assert "gpu-l4-lost" in job.log[-1] and "gpu-l4-other" not in job.log[-1]

    fake.sessions = (1, "ConnectionError: network down")
    with pytest.raises(cl.LaunchError):
        cl.stop_session(job.session)

    # Only the VM that was already running before the launch is left.
    fake.sessions = (0, OTHER_VM)
    cl.stop_session(job.session)
    assert cl.list_sessions() == []


def test_exit_waits_for_a_failed_launch_to_stop_its_vm(monkeypatch):
    # Teardown runs on a daemon thread, which exit would drop.
    fake = FakeColab(install = (0, "setup.sh failed"))
    stopping, release = threading.Event(), threading.Event()

    def run_shell(runner, script, **kwargs):
        if " stop " in script and " new " not in script:
            stopping.set()
            release.wait(10)
        return fake(runner, script, **kwargs)

    monkeypatch.setattr(cl, "run_shell", run_shell)
    cl.start_launch("L4", "colab-l4")
    assert stopping.wait(10) and cl.current_job()["state"] == "running"
    with pytest.raises(ValueError, match = "already in progress"):
        cl.start_launch("L4", "another")
    threading.Timer(0.3, release.set).start()
    cl._stop_unfinished_launch()
    assert fake.kinds()[-1] == "stop" and cl.list_sessions() == []
    assert cl.current_job()["state"] == "failed"


def test_stopping_the_server_cancels_a_launch_and_exit_still_waits_for_it(monkeypatch):
    # An embedded host outlives its server, so exit alone would leave the launch running.
    fake, installing = FakeColab(), threading.Event()

    def on_install(cancel):
        installing.set()
        cancel.wait(10)

    fake.on_install = on_install
    monkeypatch.setattr(cl, "run_shell", fake)
    cl.start_launch("L4", "colab-l4")
    assert installing.wait(10)
    source = (Path(cl.__file__).parents[1] / "main.py").read_text(encoding = "utf-8")
    assert "_cancel_colab_launch()" in source[source.index("async def lifespan") :]
    cl.cancel_launch()
    cl._stop_unfinished_launch()
    assert fake.kinds()[-1] == "stop" and cl.list_sessions() == []
    assert cl.current_job()["state"] == "cancelled"


@pytest.mark.skipif(shutil.which("bash") is None, reason = "needs bash")
@pytest.mark.parametrize("studio_quit", [True, False])
def test_a_vm_allocated_after_studio_quit_is_stopped(tmp_path, studio_quit):
    bindir = tmp_path / ".local" / "bin"
    bindir.mkdir(parents = True)
    colab, calls, go = bindir / "colab", tmp_path / "calls", tmp_path / "go"
    colab.write_text(
        f"#!/bin/sh{NL}"
        f'case " $* " in *" new "*) while [ ! -e "{go}" ]; do sleep 0.1; done ;; esac{NL}'
        f'echo "$*" >> "{calls}"{NL}'
    )
    colab.chmod(0o755)
    argv = cl.Runner("native").argv(cl._allocate("unsloth-a", "oauth2", "L4"))
    proc = subprocess.Popen(
        [shutil.which("bash"), *argv[1:]],
        stdout = subprocess.PIPE,
        env = {**os.environ, "HOME": str(tmp_path)},
    )
    if studio_quit:
        proc.stdout.close()
    go.touch()
    if not studio_quit:
        proc.stdout.read()
    assert proc.wait(20) == 0
    ran = calls.read_text()
    assert " new " in ran and (" stop " in ran) is studio_quit
