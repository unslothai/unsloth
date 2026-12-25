# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

"""Studio prints only the password file path, so studio-password prints the credential itself."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
SCRIPT = DOCKER / "studio_password.sh"
RUN = DOCKER / "studio_run.sh"
LAUNCH = DOCKER / "studio_launch.sh"
SUPERVISORD = DOCKER / "supervisord.conf"
DOCKERFILE = DOCKER / "Dockerfile.studio"

behavioural = pytest.mark.skipif(shutil.which("bash") is None, reason = "needs bash")


def _stub(bin_dir: Path, name: str, body: str) -> None:
    bin_dir.mkdir(exist_ok = True)
    path = bin_dir / name
    path.write_text("#!/usr/bin/env bash\n" + body, encoding = "utf-8")
    path.chmod(0o755)


def _clean_env(bin_dir: Path) -> dict:
    e = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_STUDIO")}
    e["PATH"] = f"{bin_dir}{os.pathsep}" + e["PATH"]
    return e


def _auth_db(
    home: Path,
    *,
    must_change: int | None,
    legacy: bool = False,
) -> None:
    """auth.db as the backend creates it; None = the file exists but no admin row;
    legacy = the schema from before must_change_password existed."""
    auth = home / "auth"
    auth.mkdir(exist_ok = True)
    conn = sqlite3.connect(auth / "auth.db")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS auth_user (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, "
        "password_salt TEXT NOT NULL, password_hash TEXT NOT NULL, jwt_secret TEXT NOT NULL"
        + (")" if legacy else ", must_change_password INTEGER NOT NULL DEFAULT 0)")
    )
    if legacy:
        conn.execute(
            "INSERT INTO auth_user (username, password_salt, password_hash, jwt_secret) "
            "VALUES ('unsloth', 's', 'h', 'j')"
        )
    elif must_change is not None:
        conn.execute(
            "INSERT INTO auth_user (username, password_salt, password_hash, jwt_secret, must_change_password) "
            "VALUES ('unsloth', 's', 'h', 'j', ?)",
            (must_change,),
        )
    conn.commit()
    conn.close()


def _run(
    home: Path,
    *,
    env: dict | None = None,
    wait: str = "3",
    services_up: bool = True,
    curl: str | None = None,
) -> subprocess.CompletedProcess:
    """Run the shipped script against *home*, with curl stubbed: the ready probes
    must never reach a real Studio on the test host."""
    bin_dir = home / "stub-bin"
    _stub(bin_dir, "curl", curl or ("exit 0\n" if services_up else "exit 7\n"))
    _stub(
        bin_dir, "unsloth-studio-run", f'[[ -e "{home / "not-initialized"}" ]] && exit 1\nexit 0\n'
    )
    e = _clean_env(bin_dir)
    e.update(
        UNSLOTH_STUDIO_HOME = str(home),
        UNSLOTH_STUDIO_PASSWORD_WAIT = wait,
        UNSLOTH_STUDIO_READY_WAIT = "2",
        # Colour splits the matched lines; colour has its own test below.
        NO_COLOR = "1",
    )
    e.update(env or {})
    return subprocess.run(["bash", str(SCRIPT)], capture_output = True, text = True, env = e, timeout = 60)


@behavioural
def test_the_generated_password_is_printed_once_studio_writes_it(tmp_path: Path):
    auth = tmp_path / "auth"
    auth.mkdir()

    def _studio_writes_it_later():
        time.sleep(1.0)
        (auth / ".bootstrap_password").write_bytes(b"s3cret pass\n")

    threading.Thread(target = _studio_writes_it_later).start()
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "generated"})
    assert res.returncode == 0, res.stderr
    assert "username: unsloth" in res.stdout
    assert "password: s3cret pass" in res.stdout, res.stdout
    assert "60 minutes" in res.stdout, "the change-it-or-shut-down window is not explained"
    assert "Unsloth container ready" in res.stdout
    assert (
        "Unsloth     http://localhost:8000   username: unsloth   password: s3cret pass"
        in res.stdout
    )


@behavioural
def test_a_stale_file_from_an_interrupted_launch_is_not_printed(tmp_path: Path):
    """The CLI writes the bootstrap file before committing the admin row, so an interrupted launch
    leaves a stale file; the wrapper reads it only once the row exists."""
    auth = tmp_path / "auth"
    auth.mkdir()
    (auth / ".bootstrap_password").write_bytes(b"stale one\n")
    (tmp_path / "not-initialized").touch()

    def _next_launch_replaces_it():
        time.sleep(1.2)
        (auth / ".bootstrap_password").write_bytes(b"fresh one\n")
        (tmp_path / "not-initialized").unlink()

    threading.Thread(target = _next_launch_replaces_it).start()
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "generated"}, wait = "10")
    assert "password: fresh one" in res.stdout, res.stdout
    assert "stale one" not in res.stdout


@behavioural
def test_the_summary_carries_the_jupyter_note_and_port(tmp_path: Path):
    note = tmp_path / "jupyter-note"
    note.write_text("generated password: abc123", encoding = "utf-8")
    env = {
        "UNSLOTH_STUDIO_PASSWORD_STATE": "initial",
        "JUPYTER_PORT": "9999",
        "UNSLOTH_JUPYTER_NOTE_FILE": str(note),
    }
    res = _run(tmp_path, env = env)
    assert (
        "JupyterLab  http://localhost:9999   generated password: abc123" in res.stdout
    ), res.stdout
    assert res.stdout.rstrip().endswith("=" * 72)
    assert not note.exists()
    again = _run(tmp_path, env = env)
    assert (
        "JupyterLab  http://localhost:9999   password set or printed" in again.stdout
    ), again.stdout


@behavioural
def test_services_that_never_answer_are_reported_not_hidden(tmp_path: Path):
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "initial"}, services_up = False)
    assert res.returncode == 0
    assert "startup incomplete" in res.stdout, res.stdout
    assert res.stdout.count("not answering") == 2


@behavioural
def test_the_ready_probes_bypass_a_container_wide_proxy(tmp_path: Path):
    log = tmp_path / "curl.log"
    res = _run(
        tmp_path,
        env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored", "STUB_LOG": str(log)},
        curl = 'echo "$*" >> "$STUB_LOG"\nexit 0\n',
    )
    assert res.returncode == 0, res.stderr
    calls = log.read_text().splitlines()
    assert any(c.endswith("--noproxy * http://127.0.0.1:8000/api/health") for c in calls), calls
    assert any(c.endswith("--noproxy * http://127.0.0.1:8888/login") for c in calls), calls


@behavioural
def test_a_tls_studio_is_probed_and_shown_over_https(tmp_path: Path):
    # The stub answers only the -k HTTPS probe, as an env-TLS Studio would.
    res = _run(
        tmp_path,
        env = {
            "UNSLOTH_STUDIO_PASSWORD_STATE": "stored",
            "UNSLOTH_STUDIO_SSL_CERTFILE": "/certs/full.pem",
            "UNSLOTH_STUDIO_SSL_KEYFILE": "/certs/key.pem",
        },
        curl = '[[ "$1" == -skf && "${@: -1}" == https://127.0.0.1:8000/api/health ]] && exit 0\n'
        '[[ "${@: -1}" == *:8888/* ]] && exit 0\nexit 52\n',
    )
    assert res.returncode == 0, res.stderr
    assert "Unsloth container ready" in res.stdout, res.stdout
    assert "Unsloth     https://localhost:8000" in res.stdout, res.stdout


@behavioural
def test_the_jupyter_tunnel_probe_bypasses_a_container_wide_proxy(tmp_path: Path):
    bin_dir = tmp_path / "stub-bin"
    log = tmp_path / "curl.log"
    _stub(bin_dir, "curl", 'echo "$*" >> "$STUB_LOG"\nexit 0\n')
    _stub(tmp_path / "bin", "cloudflared", 'echo "STUB-CLOUDFLARED $*"\n')
    e = _clean_env(bin_dir)
    e.update(UNSLOTH_JUPYTER_CLOUDFLARE = "1", UNSLOTH_STUDIO_HOME = str(tmp_path), STUB_LOG = str(log))
    res = subprocess.run(
        ["bash", str(DOCKER / "unsloth_jupyter_tunnel.sh")],
        capture_output = True,
        text = True,
        env = e,
        timeout = 60,
    )
    assert res.returncode == 0, res.stderr
    assert "STUB-CLOUDFLARED tunnel" in res.stdout, res.stdout
    assert log.read_text().splitlines() == [
        "-fsS -o /dev/null --noproxy * http://localhost:8888/login"
    ]


@behavioural
def test_a_crlf_file_does_not_leak_the_cr_into_the_credential(tmp_path: Path):
    auth = tmp_path / "auth"
    auth.mkdir()
    (auth / ".bootstrap_password").write_bytes(b"abc\r\n")
    res = _run(tmp_path)
    assert "password: abc   (" in res.stdout, repr(res.stdout)


@behavioural
@pytest.mark.parametrize("value", ["0", "-5", " -1 "])
def test_a_disabled_timeout_drops_the_shutdown_note(tmp_path: Path, value: str):
    auth = tmp_path / "auth"
    auth.mkdir()
    (auth / ".bootstrap_password").write_bytes(b"abc\n")
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT": value})
    assert "Unsloth Studio login -> username: unsloth   password: abc\n" in res.stdout, repr(
        res.stdout
    )
    assert "change it on first sign-in" not in res.stdout


@behavioural
@pytest.mark.parametrize("value", ["abc", "", "  ", "1.5", "- 5", "1 000"])
def test_a_malformed_timeout_keeps_the_note_like_the_backend_does(tmp_path: Path, value: str):
    """bootstrap_timeout.py strips only the surrounding whitespace and falls back
    to 3600 on a typo rather than disabling, so Studio still stops after an hour;
    the note must not vanish. "- 5" and "1 000" are typos, not numbers."""
    auth = tmp_path / "auth"
    auth.mkdir()
    (auth / ".bootstrap_password").write_bytes(b"abc\n")
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT": value})
    assert "60 minutes" in res.stdout, repr(res.stdout)


@behavioural
@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("+0900", "15 minutes"),
        ("30", "30 seconds"),
        ("90", "1 minute 30 seconds"),
        ("61", "1 minute 1 second"),
        ("1_000", "16 minutes 40 seconds"),
    ],
)
def test_the_timeout_is_reported_like_the_backend_formats_it(tmp_path: Path, value: str, text: str):
    auth = tmp_path / "auth"
    auth.mkdir()
    (auth / ".bootstrap_password").write_bytes(b"abc\n")
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_BOOTSTRAP_TIMEOUT": value})
    assert f"stops after {text} with" in res.stdout, repr(res.stdout)


@behavioural
def test_an_initial_password_is_never_echoed(tmp_path: Path):
    res = _run(
        tmp_path,
        env = {
            "UNSLOTH_STUDIO_PASSWORD_STATE": "initial",
            "UNSLOTH_STUDIO_PASSWORD": "hunter22hunter",
        },
    )
    assert res.returncode == 0
    assert "hunter22hunter" not in res.stdout
    assert "from UNSLOTH_STUDIO_PASSWORD" in res.stdout


@behavioural
def test_a_stored_password_is_reported_at_once(tmp_path: Path):
    started = time.monotonic()
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored"}, wait = "600")
    assert time.monotonic() - started < 20
    assert "already set on an earlier boot" in res.stdout, res.stdout
    assert "reset-password" in res.stdout


def _mount_check(home: Path, *mounts: str) -> None:
    source = REPO_ROOT / "studio/backend/utils/docker_data.py"
    table = home / "mountinfo"
    table.write_text(
        "\n".join(["1 0 0:1 / / rw - overlay overlay rw", *mounts]) + "\n", encoding = "utf-8"
    )
    target = home / "src/studio/backend/utils/docker_data.py"
    target.parent.mkdir(parents = True)
    text = source.read_text(encoding = "utf-8")
    assert '"/proc/self/mountinfo"' in text
    target.write_text(text.replace('"/proc/self/mountinfo"', repr(str(table))), encoding = "utf-8")


@behavioural
def test_the_summary_warns_when_the_data_goes_with_the_container(tmp_path: Path):
    _mount_check(tmp_path)
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored"})
    assert res.returncode == 0, res.stderr
    assert "WARNING: accounts, chats, projects and trained models are lost" in res.stdout
    assert f"-v unsloth-studio:{tmp_path}\n" in res.stdout, res.stdout
    assert res.stdout.rstrip().endswith("=" * 72)


@behavioural
def test_the_summary_does_not_warn_when_the_data_is_on_a_volume_or_unknown(tmp_path: Path):
    unknown = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored"})
    volume = "/var/lib/docker/volumes/unsloth-studio/_data"
    _mount_check(tmp_path, f"2 1 8:1 {volume} {os.path.realpath(tmp_path)} rw - ext4 /dev/sda1 rw")
    kept = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored"})
    for res in (unknown, kept):
        assert res.returncode == 0, res.stderr
        assert "Unsloth container ready" in res.stdout
        assert "WARNING" not in res.stdout + res.stderr, res.stdout + res.stderr


@behavioural
def test_the_summary_warns_when_the_models_go_with_the_container(tmp_path: Path):
    (tmp_path / "src/studio/backend").mkdir(parents = True)
    (tmp_path / "unsloth_studio").mkdir()
    _stub(
        tmp_path / "unsloth_studio/bin",
        "python",
        '[[ "$PWD $*" == */src/studio/backend" -m utils.docker_data" ]] || exit 1\n'
        "printf '%s\\n' unsloth-models:/workspace/.cache/huggingface/hub 'unsloth-models-2:/srv/my models/hub'\n",
    )
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored"})
    assert res.returncode == 0, res.stderr
    assert "WARNING: downloaded models are lost when this container is removed." in res.stdout
    assert (
        "add -v unsloth-models:/workspace/.cache/huggingface/hub "
        '-v "unsloth-models-2:/srv/my models/hub" (it starts empty)' in res.stdout
    ), res.stdout
    assert "trained models are lost" not in res.stdout


@behavioural
def test_the_summary_ends_when_the_models_check_hangs(tmp_path: Path):
    (tmp_path / "src/studio/backend").mkdir(parents = True)
    (tmp_path / "unsloth_studio").mkdir()
    _stub(tmp_path / "unsloth_studio/bin", "python", "echo unsloth-models:/models\n")
    # coreutils answers 124 once the time is up.
    _stub(tmp_path / "stub-bin", "timeout", "exit 124\n")
    res = _run(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "stored"})
    assert res.returncode == 0, res.stderr
    assert "WARNING" not in res.stdout
    assert res.stdout.rstrip().endswith("=" * 72)


def _run_wrapper(
    home: Path,
    *,
    args: list[str] = (),
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    bin_dir = home / "bin"
    _stub(bin_dir, "unsloth", 'printf "%s|%s\\n" "${UNSLOTH_STUDIO_PASSWORD:-<unset>}" "$*"\n')
    e = _clean_env(home / "stub-bin")
    (home / "stub-bin").mkdir(exist_ok = True)
    e["UNSLOTH_STUDIO_HOME"] = str(home)
    e["UNSLOTH_STUDIO_INITIAL_PASSWORD_FILE"] = str(home / "initial")
    e.update(env or {})
    return subprocess.run(
        ["bash", str(RUN), *args], capture_output = True, text = True, env = e, timeout = 60
    )


@behavioural
@pytest.mark.parametrize(
    ("db", "stored"),
    [("none", False), ("empty", False), ("seeded", False), ("changed", True), ("legacy", True)],
)
def test_stored_means_an_admin_row_whose_password_was_changed(
    tmp_path: Path, db: str, stored: bool
):
    """A bare auth.db from an interrupted first launch, or a seeded admin row nobody changed, still
    accepts an initial password; only must_change_password=0 counts as stored."""
    if db == "empty":
        _auth_db(tmp_path, must_change = None)
    elif db == "seeded":
        _auth_db(tmp_path, must_change = 1)
    elif db == "changed":
        _auth_db(tmp_path, must_change = 0)
    elif db == "legacy":
        _auth_db(tmp_path, must_change = None, legacy = True)
    res = _run_wrapper(tmp_path, args = ["--stored"])
    assert (res.returncode == 0) is stored, res.stderr


@behavioural
@pytest.mark.parametrize(
    ("db", "initialized"),
    [("none", False), ("empty", False), ("seeded", True), ("changed", True), ("legacy", True)],
)
def test_initialized_means_the_admin_row_is_committed(tmp_path: Path, db: str, initialized: bool):
    if db == "empty":
        _auth_db(tmp_path, must_change = None)
    elif db == "seeded":
        _auth_db(tmp_path, must_change = 1)
    elif db == "changed":
        _auth_db(tmp_path, must_change = 0)
    elif db == "legacy":
        _auth_db(tmp_path, must_change = None, legacy = True)
    res = _run_wrapper(tmp_path, args = ["--initialized"])
    assert (res.returncode == 0) is initialized, res.stderr


@behavioural
def test_a_home_with_uri_characters_still_finds_the_database(tmp_path: Path):
    """The read-only open goes through SQLite's URI syntax, where an unquoted ? or #
    in the path ends the filename early and both checks then see no database."""
    home = tmp_path / "studio?x#y"
    home.mkdir()
    _auth_db(home, must_change = 0)
    assert _run_wrapper(home, args = ["--stored"]).returncode == 0
    assert _run_wrapper(home, args = ["--initialized"]).returncode == 0


@behavioural
def test_the_first_spawn_applies_the_initial_password(tmp_path: Path):
    (tmp_path / "initial").write_text("hunter22hunter", encoding = "utf-8")
    res = _run_wrapper(tmp_path)
    assert res.stdout.strip() == "hunter22hunter|studio -H 0.0.0.0 -p 8000", res.stdout + res.stderr


@behavioural
def test_a_respawn_after_the_password_is_stored_gets_no_initial_password(tmp_path: Path):
    """The file is still there (the launcher writes it once per boot) and even a
    stray UNSLOTH_STUDIO_PASSWORD in the environment must not reach the CLI."""
    (tmp_path / "initial").write_text("hunter22hunter", encoding = "utf-8")
    _auth_db(tmp_path, must_change = 0)
    res = _run_wrapper(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD": "hunter22hunter"})
    assert res.stdout.strip() == "<unset>|studio -H 0.0.0.0 -p 8000", res.stdout + res.stderr


@behavioural
def test_a_respawn_while_the_seeded_password_is_still_active_retries_it(tmp_path: Path):
    (tmp_path / "initial").write_text("hunter22hunter", encoding = "utf-8")
    _auth_db(tmp_path, must_change = 1)
    res = _run_wrapper(tmp_path)
    assert res.stdout.startswith("hunter22hunter|"), res.stdout + res.stderr


@behavioural
def test_the_staged_password_reaches_the_cli_byte_for_byte(tmp_path: Path):
    """A secret injector may append a newline; the CLI, not the wrapper, decides what
    to make of it."""
    (tmp_path / "initial").write_text("hunter22\n", encoding = "utf-8")
    res = _run_wrapper(tmp_path)
    assert res.stdout == "hunter22\n|studio -H 0.0.0.0 -p 8000\n", repr(res.stdout)


@behavioural
def test_no_file_means_no_initial_password(tmp_path: Path):
    res = _run_wrapper(tmp_path, env = {"UNSLOTH_STUDIO_PASSWORD": "hunter22hunter"})
    assert res.stdout.startswith("<unset>|"), res.stdout + res.stderr


def _launcher_banner_block() -> str:
    """The banner decision, verbatim from studio_launch.sh."""
    source = LAUNCH.read_text(encoding = "utf-8")
    start = source.index("INITIAL_FILE=")
    end = source.index('echo "Unsloth Studio  ->', start)
    return source[start:end]


def _banner(tmp_path: Path, *, env_password: str | None, stored: bool) -> dict:
    bin_dir = tmp_path / "stub-bin"
    _stub(
        bin_dir,
        "unsloth-studio-run",
        f'[[ "$1" == --stored ]] && exit {0 if stored else 1}\nexit 0\n',
    )
    initial = tmp_path / "run" / "initial"
    script = (
        "set -euo pipefail\n"
        + _launcher_banner_block()
        + 'printf "%s\\n%s\\n%s\\n" "$STUDIO_NOTE" "${UNSLOTH_STUDIO_PASSWORD:-<unset>}" "$UNSLOTH_STUDIO_PASSWORD_STATE"\n'
    )
    env = _clean_env(bin_dir)
    env["UNSLOTH_STUDIO_HOME"] = str(tmp_path)
    env["UNSLOTH_STUDIO_INITIAL_PASSWORD_FILE"] = str(initial)
    if env_password is not None:
        env["UNSLOTH_STUDIO_PASSWORD"] = env_password
    res = subprocess.run(
        ["bash", "-c", script], capture_output = True, text = True, env = env, timeout = 30
    )
    assert res.returncode == 0, res.stderr
    note, inherited, state = res.stdout.rstrip("\n").split("\n")
    return {
        "note": note,
        "inherited": inherited,
        "state": state,
        "file": initial.read_text(encoding = "utf-8") if initial.exists() else None,
        "mode": (initial.stat().st_mode & 0o777) if initial.exists() else None,
    }


@behavioural
def test_the_initial_password_goes_to_a_private_file_not_supervisord(tmp_path: Path):
    """supervisord keeps its environment for every respawn of the studio program,
    and `unsloth studio` exits 1 when handed an initial password after one is
    stored; a crash or unsloth-studio-update restart then parked Studio in FATAL."""
    got = _banner(tmp_path, env_password = "hunter22hunter", stored = False)
    assert got["inherited"] == "<unset>"
    assert got["file"] == "hunter22hunter"
    assert got["mode"] == 0o600
    assert got["state"] == "initial"
    assert "from UNSLOTH_STUDIO_PASSWORD" in got["note"]


@behavioural
def test_a_stored_password_wins_over_the_env(tmp_path: Path):
    got = _banner(tmp_path, env_password = "hunter22hunter", stored = True)
    assert got["inherited"] == "<unset>"
    assert got["file"] is None
    assert got["state"] == "stored"
    assert "set on an earlier boot" in got["note"]


@behavioural
def test_a_fresh_home_without_the_env_generates(tmp_path: Path):
    got = _banner(tmp_path, env_password = None, stored = False)
    assert got["inherited"] == "<unset>"
    assert got["file"] is None
    assert got["state"] == "generated"
    assert "generated password printed below" in got["note"]


def _launch_jupyter(tmp_path: Path, password: str | None) -> dict:
    """The launcher's JupyterLab parts, verbatim, then what a service started after them inherits."""
    source = LAUNCH.read_text(encoding = "utf-8")
    setup = source[source.index("JUPYTER_CONFIG_DIR=") : source.index("PUBLIC_SSH_KEY=")]
    end = source.index("# UNSLOTH_STUDIO_PASSWORD only sets")
    handover = source[source.rindex("\nfi\n", 0, end) + 4 : end]
    config = tmp_path / "jupyter"
    note = tmp_path / "run/jupyter-note"
    bin_dir = tmp_path / "stub-bin"
    _stub(
        bin_dir,
        "python",
        f'[[ "$1" == -c ]] && exec "{sys.executable}" "$@"\ncat > /dev/null\n'
        'echo "hash of $JUPYTER_PASSWORD"\n',
    )
    env = _clean_env(bin_dir)
    env.pop("JUPYTER_PASSWORD", None)
    env.update(UNSLOTH_SKIP_NOTEBOOK_VIEW = "1", UNSLOTH_JUPYTER_NOTE_FILE = str(note))
    if password is not None:
        env["JUPYTER_PASSWORD"] = password
    script = f"set -euo pipefail\n{setup.replace('/root/.jupyter', str(config))}\n{handover}\nenv\n"
    res = subprocess.run(
        ["bash", "-c", script], capture_output = True, text = True, env = env, timeout = 30
    )
    assert res.returncode == 0, res.stderr
    text = (config / "jupyter_lab_config.py").read_text(encoding = "utf-8")
    return {
        "env": res.stdout,
        "password": text.split('"hash of ', 1)[1].split('"', 1)[0],
        "note": note.read_text(encoding = "utf-8") if note.exists() else None,
        "mode": (note.stat().st_mode & 0o777) if note.exists() else None,
    }


@behavioural
def test_the_generated_jupyter_password_goes_to_a_private_note_not_supervisord(tmp_path: Path):
    got = _launch_jupyter(tmp_path, None)
    assert len(got["password"]) == 16
    assert got["password"] not in got["env"]
    assert got["note"] == f"generated password: {got['password']}"
    assert got["mode"] == 0o600


@behavioural
def test_a_given_jupyter_password_is_used_and_not_passed_on(tmp_path: Path):
    first = _launch_jupyter(tmp_path, "hunter22hunter")
    assert first["password"] == "hunter22hunter"
    assert first["note"] == "password from JUPYTER_PASSWORD env"
    restart = _launch_jupyter(tmp_path, "hunter22hunter")
    assert restart["note"] == "existing jupyter config reused"
    for got in (first, restart):
        assert "hunter22hunter" not in got["env"]


def test_the_image_wires_the_scripts_in():
    conf = SUPERVISORD.read_text(encoding = "utf-8")
    assert "[program:studio-password]" in conf
    block = conf.split("[program:studio-password]", 1)[1].split("[program:", 1)[0]
    assert "autorestart=false" in block and "stdout_logfile=/dev/stdout" in block
    studio = conf.split("[program:studio]", 1)[1].split("[program:", 1)[0]
    assert "command=/usr/local/bin/unsloth-studio-run" in studio
    # Bootstrap timeout exits 0; autorestart=true would restart with the default credential.
    assert "autorestart=unexpected" in studio and "exitcodes=0" in studio
    dockerfile = DOCKERFILE.read_text(encoding = "utf-8")
    # The Studio build uses context ./docker behind a deny-all .dockerignore.
    allow = (DOCKER / ".dockerignore").read_text(encoding = "utf-8").splitlines()
    for script, target in (
        ("studio_password.sh", "unsloth-studio-password"),
        ("studio_run.sh", "unsloth-studio-run"),
    ):
        assert f"COPY {script} /usr/local/bin/{target}" in dockerfile
        assert (
            f"/usr/local/bin/{target}" in dockerfile.split("RUN chmod +x", 1)[1].split("\n\n", 1)[0]
        )
        assert f"!{script}" in allow, f"COPY {script} has no source in the build context"
    launch = LAUNCH.read_text(encoding = "utf-8")
    assert (
        "first-boot password below" not in launch
    ), "the banner promises what Studio no longer prints"
    assert "unset UNSLOTH_STUDIO_PASSWORD" in launch


def test_the_summary_is_coloured_unless_no_color_is_set(tmp_path: Path):
    """The summary block is coloured so it stands out in a long startup log beside supervisord and
    Jupyter lines; NO_COLOR is the documented way to turn colour off."""
    env = {"UNSLOTH_STUDIO_PASSWORD_STATE": "generated"}
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    coloured = _run(a, env = {**env, "NO_COLOR": ""})
    plain = _run(b, env = env)
    assert "\033[1;32m" in coloured.stdout.replace("\x1b", "\033"), coloured.stdout
    assert "\x1b[" not in plain.stdout, plain.stdout
