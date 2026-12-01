# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""retry-with-apt-lock.sh clears an apt architecture variant before running the command.

The Ubuntu 26.04 runner image sets APT::Architecture-Variants "amd64v3" (runner-images #15409). The
mirrors publish an update's amd64v3 builds after its baseline ones, so `apt-get install` 404s on
*_amd64v3.deb even after `apt-get update` (krb5 1.22.1-2ubuntu4.1 on 2026-11-30 and 2026-12-01,
pipewire 1.6.2-1ubuntu1.2 on 2026-11-29). These tests run the real helper with `sudo`, `apt-config`
and `apt-get` stubbed on PATH, so nothing touches the host's apt.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / ".github" / "scripts" / "retry-with-apt-lock.sh"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "bash helper")


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text("#!/bin/bash\n" + body, encoding = "utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _run(
    tmp_path: Path,
    dump: str,
    update_fails: int = 0,
    **env,
) -> tuple:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok = True)
    conf_dir = tmp_path / "apt.conf.d"
    conf_dir.mkdir(exist_ok = True)
    conf = conf_dir / "zz-unsloth-ci-baseline-arch"
    calls = tmp_path / "calls.log"

    # sudo runs the command as is; only tee into the real apt.conf.d is swallowed.
    _stub(
        bin_dir,
        "sudo",
        'case "$1" in tee) [ "${2#/etc/apt/apt.conf.d}" != "$2" ] && exec cat > /dev/null ;; esac\nexec "$@"\n',
    )
    # Reports the variant until the helper's #clear file exists, as apt does.
    dump_file = tmp_path / "apt-config.dump"
    dump_file.write_text(dump, encoding = "utf-8")
    _stub(
        bin_dir,
        "apt-config",
        f'if [ -f "{conf}" ]; then echo \'APT::Architecture-Variants "";\'; else cat "{dump_file}"; fi\n',
    )
    # apt-get update fails the first `update_fails` times it runs.
    fails = tmp_path / "update.fails"
    _stub(
        bin_dir,
        "apt-get",
        f'echo "apt-get $*" >> "{calls}"\nn=$(cat "{fails}" 2>/dev/null || echo 0)\n'
        f'[ "$n" -lt {update_fails} ] && {{ echo $((n + 1)) > "{fails}"; exit 100; }}\nexit 0\n',
    )
    _stub(bin_dir, "attempt", f'echo attempt >> "{calls}"\n')
    for name in ("pkill", "fuser", "sleep"):
        _stub(bin_dir, name, "exit 0\n")

    run_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "APT_VARIANT_CONF": str(conf),
        "APT_PREFER_FAST_MIRROR": "0",
        "RUNNER_TEMP": str(tmp_path),
        "RETRY_ATTEMPTS": "1",
        "RETRY_ATTEMPT_TIMEOUT": "30",
        **env,
    }
    proc = subprocess.run(
        ["bash", str(HELPER), "attempt"],
        env = run_env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    log = calls.read_text(encoding = "utf-8").splitlines() if calls.exists() else []
    return proc, log, conf


VARIANT = 'APT::Architectures "amd64";\nAPT::Architecture-Variants "amd64v3";\n'


def test_a_configured_variant_is_cleared_and_the_indexes_refreshed_before_the_command(tmp_path):
    proc, log, conf = _run(tmp_path, VARIANT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert conf.read_text(encoding = "utf-8") == "#clear APT::Architecture-Variants;\n"
    # The refresh must come first: indexes fetched under the variant name its files.
    assert log == ["apt-get update -qq --error-on=any", "attempt"]
    assert "amd64v3 cleared" in proc.stdout


def test_a_second_call_in_the_same_job_does_nothing(tmp_path):
    _run(tmp_path, VARIANT)
    (tmp_path / "calls.log").unlink()
    proc, log, _ = _run(tmp_path, VARIANT)
    assert proc.returncode == 0
    assert log == ["attempt"]


@pytest.mark.parametrize(
    "dump",
    ['APT::Architectures "amd64";\n', 'APT::Architecture-Variants "";\n', ""],
)
def test_no_variant_leaves_apt_alone(tmp_path, dump):
    proc, log, conf = _run(tmp_path, dump)
    assert proc.returncode == 0
    assert not conf.exists()
    assert log == ["attempt"]


def test_the_list_form_is_recognised(tmp_path):
    proc, log, conf = _run(tmp_path, 'APT::Architecture-Variants:: "amd64v3";\n')
    assert conf.exists()
    assert log == ["apt-get update -qq --error-on=any", "attempt"]


def test_a_failed_refresh_restores_the_variant_and_still_runs_the_command(tmp_path):
    # Stale variant indexes with the variant cleared make apt unable to locate any package.
    proc, log, conf = _run(tmp_path, VARIANT, update_fails = 1)
    assert proc.returncode == 0
    assert log == ["apt-get update -qq --error-on=any", "attempt"]
    assert not conf.exists()
    assert "::warning::apt-get update after clearing the variant failed" in proc.stdout
    (tmp_path / "calls.log").unlink()
    _, log, conf = _run(tmp_path, VARIANT)
    assert conf.exists()
    assert log == ["apt-get update -qq --error-on=any", "attempt"]


def test_a_transient_refresh_failure_is_retried(tmp_path):
    proc, log, conf = _run(tmp_path, VARIANT, update_fails = 1, RETRY_ATTEMPTS = "2")
    assert proc.returncode == 0
    assert conf.exists()
    assert log == ["apt-get update -qq --error-on=any"] * 2 + ["attempt"]


def test_the_opt_out_keeps_the_variant(tmp_path):
    proc, log, conf = _run(tmp_path, VARIANT, APT_BASELINE_ARCH = "0")
    assert not conf.exists()
    assert log == ["attempt"]


def test_the_refresh_runs_after_the_fail_fast_options_and_before_the_loop():
    """The extra `apt-get update` must not stall on apt's 120s idle timeout, nor run after the command."""
    source = HELPER.read_text(encoding = "utf-8")
    fail_fast = source.index("\nconfigure_apt_fail_fast\n")
    baseline = source.index("\nuse_baseline_apt_arch\n")
    loop = source.index('for attempt in $(seq 1 "$ATTEMPTS")')
    assert fail_fast < baseline < loop
