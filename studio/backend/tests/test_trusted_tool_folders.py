# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Trusted tool folders: read and run there without a prompt, never write, never escape by spelling."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

from core.inference import os_sandbox, tool_path_approval as gate, tools
from state.tool_policy import needs_tool_confirmation
from utils import trusted_tool_folders_settings as trusted
from utils.account_context import OWNER, AccountContext, as_api_caller, bind_account, reset_account


@pytest.fixture
def scratch(linkable_temp_base):
    # Under the home dir: a macOS temp path is a denied system folder, which saving refuses.
    return Path(tempfile.mkdtemp(dir = linkable_temp_base))


@pytest.fixture
def folder(scratch, monkeypatch):
    """A trusted folder holding run.sh, registered as if saved, with the other DB-backed roots empty."""
    tools_dir = scratch / "tools"
    tools_dir.mkdir()
    (tools_dir / "run.sh").write_text("echo hi\n")
    stored = [os.path.realpath(tools_dir)]
    monkeypatch.setattr(trusted, "_stored", lambda: list(stored))
    monkeypatch.setattr(gate, "_studio_db_exists", lambda: True)
    monkeypatch.setattr(gate, "_scan_folder_roots", lambda: ())
    monkeypatch.setattr(gate, "_hf_cache_dirs", lambda: ())
    monkeypatch.setattr(gate, "_silent_roots_cache", None)
    yield tools_dir
    gate._silent_roots_cache = None


def _asks(path, writing = False):
    gate._silent_roots_cache = None
    return gate._path_needs_approval(str(path), writing = writing)


def test_inside_reads_silently_but_writes_still_ask(folder):
    assert _asks(folder / "run.sh") is False
    assert _asks(folder / "sub" / "tool.exe") is False
    assert _asks(folder) is False
    assert _asks(folder / "run.sh", writing = True) is True


def test_a_sibling_sharing_the_prefix_still_asks(folder):
    sibling = folder.parent / (folder.name + "x")
    sibling.mkdir()
    assert _asks(sibling / "run.sh") is True
    assert _asks(str(folder) + "-old/run.sh") is True


def test_dotdot_out_of_the_folder_still_asks(folder):
    (folder.parent / "secret.txt").write_text("s")
    assert _asks(f"{folder}/../secret.txt") is True
    assert _asks(f"{folder}/sub/../../secret.txt") is True


def test_a_symlink_out_of_the_folder_still_asks(folder):
    outside = folder.parent / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s")
    try:
        (folder / "link").symlink_to(outside, target_is_directory = True)
    except OSError:
        pytest.skip("this platform does not allow creating a symlink here")
    assert _asks(folder / "link" / "secret.txt") is True


def test_a_credential_inside_the_folder_still_asks(folder):
    (folder / "sub").mkdir()
    (folder / "sub" / ".git-credentials").write_text("x")
    assert _asks(folder / "sub" / ".git-credentials") is True


@pytest.mark.parametrize(
    "relative", ["sub/.git-credentials", "deep/er/token", ".ssh/config", "a/.env"]
)
def test_a_folder_with_a_nested_credential_is_not_granted(folder, relative):
    # The sandbox binds the folder whole, so a script there could read it without any prompt.
    path = folder / relative
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text("x")
    assert os_sandbox.trusted_tool_folder_roots() == ()
    assert _asks(folder / "run.sh") is True


def test_a_hard_link_to_a_file_elsewhere_is_not_granted(folder):
    secret = folder.parent / "secret.txt"
    secret.write_text("s")
    try:
        os.link(secret, folder / "notes.txt")
    except OSError:
        pytest.skip("this volume does not allow hard links here")
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_a_symlink_to_a_file_elsewhere_is_not_granted(folder):
    secret = folder.parent / "secret.txt"
    secret.write_text("s")
    try:
        os.symlink(secret, folder / "notes.txt")
    except OSError:
        pytest.skip("this volume does not allow symlinks here")
    assert os_sandbox.trusted_tool_folder_roots() == ()


@pytest.mark.skipif(sys.platform != "win32", reason = "junctions are Windows-only")
def test_a_junction_to_a_folder_elsewhere_is_not_granted(folder):
    import _winapi

    outside = folder.parent / "outside"
    outside.mkdir()
    _winapi.CreateJunction(str(outside), str(folder / "alias"))
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_a_symlink_inside_the_folder_is_still_granted(folder):
    try:
        os.symlink(folder / "run.sh", folder / "alias.sh")
    except OSError:
        pytest.skip("this volume does not allow symlinks here")
    assert os_sandbox.trusted_tool_folder_roots() == (os.path.realpath(folder),)


def test_a_folder_too_large_to_check_is_not_granted(folder, monkeypatch):
    monkeypatch.setattr(os_sandbox, "_TRUSTED_FOLDER_SCAN_LIMIT", 3)
    for index in range(4):
        (folder / f"f{index}.txt").write_text("x")
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_the_scan_stops_at_the_cap_inside_one_directory(folder, monkeypatch):
    monkeypatch.setattr(os_sandbox, "_TRUSTED_FOLDER_SCAN_LIMIT", 5)
    for index in range(50):
        (folder / f"f{index}.txt").write_text("x")
    seen = []
    real = gate._references_sensitive_path
    monkeypatch.setattr(gate, "_references_sensitive_path", lambda p: seen.append(p) or real(p))
    assert os_sandbox._holds_a_nested_credential(str(folder)) is True
    assert len(seen) <= 5


def test_a_folder_with_a_credential_at_its_top_is_not_trusted(folder):
    (folder / ".env").write_text("KEY=x")
    assert os_sandbox.trusted_tool_folder_roots() == ()
    assert _asks(folder / "run.sh") is True


def test_the_os_sandbox_grants_the_folder(folder, monkeypatch):
    monkeypatch.setattr(
        "utils.paths.storage_roots.well_known_model_dirs", lambda: (), raising = False
    )
    assert os.path.realpath(folder) in os_sandbox.model_library_roots()


def test_no_folders_is_todays_behaviour(folder, monkeypatch):
    monkeypatch.setattr(trusted, "_stored", lambda: [])
    assert _asks(folder / "run.sh") is True


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows drive, UNC and case spellings")
def test_windows_spellings(folder):
    drive, rest = os.path.splitdrive(str(folder / "run.sh"))
    assert _asks(str(folder / "run.sh").upper()) is False
    assert _asks(str(folder / "run.sh").lower()) is False
    assert _asks((folder / "run.sh").as_posix()) is False
    assert _asks(str(folder / "run.sh").lower(), writing = True) is True
    # Other spellings of the same file are not matched lexically, so they keep asking.
    for spelling in (
        "\\\\?\\" + str(folder / "run.sh"),
        f"\\\\localhost\\{drive[0]}${rest}",
        drive + rest.lstrip("\\"),
        rest,
    ):
        assert _asks(spelling) is True, spelling


# Forward slashes: an unquoted backslash is an escape to Git Bash, so `C:\a\b` runs `C:ab`.
@pytest.mark.parametrize(
    "command",
    ["{t}/run.sh", "bash {t}/run.sh --flag", "php {t}/script.php", "cat {t}/run.sh"],
)
def test_terminal_runs_from_the_folder_without_a_prompt(folder, command):
    command = command.format(t = folder.as_posix())
    gate._silent_roots_cache = None
    assert tools.is_high_risk_tool_call("terminal", {"command": command}) is False
    for mode in ("auto", "off"):
        assert not needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = mode,
            name = "terminal",
            arguments = {"command": command},
            sandbox_level = "low",
        ), mode


@pytest.mark.parametrize(
    "command",
    ["echo x > {t}/run.sh", "cp payload {t}/run.sh", "{t}/../escape.sh", "{t}x/run.sh"],
)
def test_terminal_writes_and_escapes_still_ask(folder, command):
    command = command.format(t = folder.as_posix())
    gate._silent_roots_cache = None
    assert tools.is_high_risk_tool_call("terminal", {"command": command}) is True
    assert needs_tool_confirmation(
        confirm_tool_calls = True,
        bypass_permissions = False,
        permission_mode = "off",
        name = "terminal",
        arguments = {"command": command},
        sandbox_level = "low",
    )


def test_python_runs_from_the_folder_but_writing_there_asks(folder):
    gate._silent_roots_cache = None
    script = (folder / "run.sh").as_posix()
    run = f"import subprocess\nsubprocess.run([{script!r}])"
    write = f"open({script!r}, 'w').write('x')"
    assert tools.is_high_risk_tool_call("python", {"code": run}) is False
    assert tools.is_high_risk_tool_call("python", {"code": write}) is True


@pytest.mark.parametrize(
    "account",
    [as_api_caller(OWNER), AccountContext("acct-1", "alice")],
    ids = ["owner-api-key", "managed-account"],
)
def test_only_the_owners_own_chats_get_the_folders(folder, account):
    token = bind_account(account)
    try:
        assert trusted.trusted_tool_folders_for_caller() == ()
        gate._silent_roots_cache = None
        command = f"{folder.as_posix()}/run.sh"
        assert tools.is_high_risk_tool_call("terminal", {"command": command}) is True
    finally:
        reset_account(token)
        gate._silent_roots_cache = None


def test_runtime_reads_fail_closed(monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError("database is locked")

    monkeypatch.setattr("storage.studio_db.get_app_setting", broken)
    with pytest.raises(OSError):
        trusted.get_trusted_tool_folders()
    assert trusted.trusted_tool_folders_for_caller() == ()


class TestSaving:
    @pytest.fixture(autouse = True)
    def store(self, monkeypatch):
        saved = {}
        monkeypatch.setattr(
            "storage.studio_db.upsert_app_settings", lambda values, **_: saved.update(values)
        )
        return saved

    def test_stores_the_real_path_once(self, scratch, store):
        real = scratch / "real"
        real.mkdir()
        spellings = [str(real), f"{scratch}/real/../real/", f"  {real}  "]
        try:
            (scratch / "alias").symlink_to(real, target_is_directory = True)
            spellings.append(str(scratch / "alias"))
        except OSError:
            pass
        assert trusted.set_trusted_tool_folders(spellings) == [os.path.realpath(real)]
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == [os.path.realpath(real)]

    def test_empty_list_clears(self, store):
        assert trusted.set_trusted_tool_folders([]) == []
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == []

    @pytest.mark.parametrize(
        "value",
        [
            "relative/tools",
            os.path.abspath(os.sep),
            os.path.expanduser("~"),
            os.path.dirname(os.path.expanduser("~")),
            "/definitely/not/here",
        ],
        ids = ["relative", "fs-root", "home", "homes-parent", "missing"],
    )
    def test_refused(self, value, store):
        with pytest.raises(ValueError):
            trusted.set_trusted_tool_folders([value])
        assert store == {}

    def test_refuses_the_studio_home_and_its_ancestors(self, scratch, monkeypatch, store):
        home = scratch / "studio-home"
        home.mkdir()
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
        for value in (home, scratch):
            with pytest.raises(ValueError, match = "Unsloth"):
                trusted.set_trusted_tool_folders([str(value)])
        assert store == {}

    @pytest.mark.parametrize("name", [".env", "token", ".git-credentials", "sub/.ssh/id_rsa"])
    def test_refuses_a_folder_the_sandbox_would_not_grant(self, scratch, store, name):
        folder = scratch / "tools"
        (folder / name).parent.mkdir(parents = True)
        (folder / name).write_text("x")
        with pytest.raises(ValueError, match = "credential"):
            trusted.set_trusted_tool_folders([str(folder)])
        assert store == {}

    @pytest.mark.skipif(sys.platform not in ("darwin", "win32"), reason = "case-insensitive volumes")
    def test_refuses_the_studio_home_in_another_case(self, scratch, monkeypatch, store):
        home = scratch / "studio-home"
        (home / "auth").mkdir(parents = True)
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(home))
        with pytest.raises(ValueError, match = "Unsloth"):
            trusted.set_trusted_tool_folders([str(scratch / "STUDIO-HOME")])
        assert os_sandbox.grantable_trusted_roots((str(scratch / "STUDIO-HOME"),)) == ()
        assert store == {}

    def test_refuses_a_file(self, scratch, store):
        path = scratch / "tool.sh"
        path.write_text("x")
        with pytest.raises(ValueError):
            trusted.set_trusted_tool_folders([str(path)])

    def test_refuses_a_non_list(self, store):
        with pytest.raises(ValueError):
            trusted.set_trusted_tool_folders("/opt/tools")


class TestRoute:
    @pytest.fixture
    def build(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        import routes.settings as settings

        state = {"folders": []}
        monkeypatch.setattr(settings, "get_trusted_tool_folders", lambda: list(state["folders"]))

        def _set(value):
            if any(not item.startswith("/") for item in value):
                raise ValueError("Folder 1 is not an absolute path.")
            state["folders"] = list(value)
            return list(value)

        monkeypatch.setattr(settings, "set_trusted_tool_folders", _set)

        def make(account, via_api_key = False):
            app = FastAPI()
            app.include_router(settings.router)

            async def subject():
                token = bind_account(account)
                try:
                    yield account.username
                finally:
                    reset_account(token)

            app.dependency_overrides[settings.get_current_subject] = subject
            app.dependency_overrides[settings.authenticated_via_api_key] = lambda: via_api_key
            return TestClient(app, raise_server_exceptions = False)

        return make, state

    def test_owner_saves_and_reads(self, build):
        make, state = build
        with make(OWNER) as client:
            put = client.put("/trusted-tool-folders", json = {"folders": ["/opt/tools"]})
            assert put.status_code == 200, put.text
            assert client.get("/trusted-tool-folders").json() == {"folders": ["/opt/tools"]}

    def test_an_unreadable_store_is_an_error_not_an_empty_list(self, build, monkeypatch):
        import routes.settings as settings

        make, _ = build

        def broken():
            raise OSError("database is locked")

        monkeypatch.setattr(settings, "get_trusted_tool_folders", broken)
        with make(OWNER) as client:
            assert client.get("/trusted-tool-folders").status_code == 500

    def test_a_refused_folder_is_a_400_with_the_reason(self, build):
        make, state = build
        with make(OWNER) as client:
            put = client.put("/trusted-tool-folders", json = {"folders": ["tools"]})
        assert put.status_code == 400
        assert "absolute" in put.json()["detail"]
        assert state["folders"] == []

    @pytest.mark.parametrize(
        "account, via_api_key",
        [(AccountContext("a" * 32, "alice"), False), (OWNER, True)],
        ids = ["managed-account", "owner-api-key"],
    )
    def test_only_the_owners_ui_session_may_read_or_write(self, build, account, via_api_key):
        make, state = build
        state["folders"] = ["/opt/saved"]
        with make(account, via_api_key) as client:
            put = client.put("/trusted-tool-folders", json = {"folders": ["/opt/tools"]})
            get = client.get("/trusted-tool-folders")
        assert put.status_code == 403, put.text
        assert get.status_code == 403, get.text
        assert state["folders"] == ["/opt/saved"]


@pytest.mark.skipif(sys.platform != "win32", reason = "junctions are Windows-only")
def test_a_junction_is_caught_without_direntry_is_junction(folder, monkeypatch):
    # Python 3.11 DirEntry has no is_junction; the junction then reads as a plain directory.
    import _winapi

    outside = folder.parent / "outside"
    outside.mkdir()
    _winapi.CreateJunction(str(outside), str(folder / "alias"))
    real_scandir = os.scandir

    class _Entry:
        def __init__(self, entry):
            self._entry = entry
            self.name, self.path = entry.name, entry.path

        def is_symlink(self):
            return self._entry.is_symlink()

        def is_dir(self, *, follow_symlinks = True):
            return self._entry.is_dir(follow_symlinks = follow_symlinks)

        def is_file(self, *, follow_symlinks = True):
            return self._entry.is_file(follow_symlinks = follow_symlinks)

    class _Listing:
        def __init__(self, path):
            self._it = real_scandir(path)

        def __enter__(self):
            return (_Entry(entry) for entry in self._it)

        def __exit__(self, *exc):
            self._it.close()

    monkeypatch.setattr(os_sandbox.os, "scandir", _Listing)
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_a_saved_folder_swapped_for_a_link_is_not_granted(folder, scratch):
    elsewhere = scratch / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "run.sh").write_text("echo hi\n")
    moved = scratch / "moved"
    folder.rename(moved)
    try:
        os.symlink(elsewhere, folder, target_is_directory = True)
    except OSError:
        pytest.skip("this volume does not allow symlinks here")
    assert os_sandbox.trusted_tool_folder_roots() == ()
    assert _asks(folder / "run.sh") is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "bubblewrap plan is Linux-only")
def test_bwrap_binds_a_trusted_folder_under_tmp_after_the_tmpfs(monkeypatch, tmp_path):
    from core.inference import sandbox_linux
    from core.inference.os_sandbox import ToolLaunchPlan

    if sandbox_linux.shutil.which("bwrap") is None:
        pytest.skip("needs bubblewrap")
    root = tempfile.mkdtemp(dir = "/tmp")
    monkeypatch.setattr(sandbox_linux, "model_library_roots", lambda: (root,))
    workdir = tmp_path / "work"
    workdir.mkdir()
    launch = sandbox_linux.prepare(
        ToolLaunchPlan(argv = ("/bin/true",), workdir = str(workdir), env = {"PATH": "/usr/bin"})
    )
    try:
        argv = list(launch.argv)
        tmpfs = max(i for i, a in enumerate(argv) if a == "/tmp" and argv[i - 1] == "--tmpfs")
        binds = [i for i in range(len(argv) - 2) if argv[i + 1] == root and argv[i + 2] == root]
        assert binds and all(i > tmpfs for i in binds), argv
    finally:
        launch.cleanup()
        os.rmdir(root)


def test_a_cached_verdict_follows_a_new_credential(folder):
    assert os_sandbox.trusted_tool_folder_roots() == (os.path.realpath(folder),)
    (folder / "sub").mkdir()
    (folder / "sub" / ".env").write_text("KEY=x")
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_a_cached_verdict_follows_a_new_hard_link(folder):
    assert os_sandbox.trusted_tool_folder_roots() == (os.path.realpath(folder),)
    try:
        os.link(folder / "run.sh", folder.parent / "alias.sh")
    except OSError:
        pytest.skip("this volume does not allow hard links here")
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_a_warm_gate_stops_trusting_a_folder_swapped_for_a_link(folder, scratch, monkeypatch):
    # A stable db revision, so only the swap itself can end the cached trust.
    monkeypatch.setattr(gate, "_studio_db_revision", lambda identity = (): 0)
    gate._silent_roots_cache = None
    assert gate._path_needs_approval(str(folder / "run.sh")) is False
    elsewhere = scratch / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "run.sh").write_text("echo other\n")
    folder.rename(scratch / "moved")
    try:
        os.symlink(elsewhere, folder, target_is_directory = True)
    except OSError:
        pytest.skip("this volume does not allow symlinks here")
    # No cache reset: the swap alone has to end the trust.
    assert gate._path_needs_approval(str(folder / "run.sh")) is True


@pytest.mark.parametrize("relative", ["auth/session.json", "deep/auth/x"])
def test_a_folder_holding_what_the_gate_calls_a_credential_is_not_granted(folder, relative):
    path = folder / relative
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text("x")
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_a_concurrent_api_key_build_keeps_the_owners_swap_check(folder, scratch, monkeypatch):
    import threading

    monkeypatch.setattr(gate, "_studio_db_revision", lambda identity = (): 0)
    gate._silent_roots_cache = None
    inside, release = threading.Event(), threading.Event()
    real_build = gate._build_silent_roots

    # The owner's build finishes, then waits before its allowlist is cached.
    def owner_build_waits():
        roots = real_build()
        if threading.current_thread().name == "owner":
            inside.set()
            release.wait(10)
        return roots

    monkeypatch.setattr(gate, "_build_silent_roots", owner_build_waits)

    def owner():
        token = bind_account(OWNER)
        try:
            gate._silent_roots()
        finally:
            reset_account(token)

    def api_key():
        token = bind_account(as_api_caller(OWNER))
        try:
            gate._silent_roots_cache = None
            gate._silent_roots()
        finally:
            reset_account(token)

    owner_thread = threading.Thread(target = owner, name = "owner")
    owner_thread.start()
    assert inside.wait(10)
    api_thread = threading.Thread(target = api_key, name = "api")
    api_thread.start()
    api_thread.join(10)
    release.set()
    owner_thread.join(10)
    assert os.path.realpath(folder) in gate._silent_roots_cache[4]


@pytest.mark.skipif(sys.platform != "win32", reason = "case-insensitive Windows paths")
def test_a_mixed_case_auth_folder_is_not_granted(folder):
    path = folder / "Auth" / "session.json"
    path.parent.mkdir()
    path.write_text("x")
    assert os_sandbox.trusted_tool_folder_roots() == ()


@pytest.mark.skipif(sys.platform != "win32", reason = "backslash entry paths")
def test_a_github_token_under_windows_separators_is_not_granted(folder):
    path = folder / ".config" / "gh" / "hosts.yml"
    path.parent.mkdir(parents = True)
    path.write_text("oauth_token: x")
    assert os_sandbox.trusted_tool_folder_roots() == ()


def test_the_scan_reads_windows_separators_as_the_gate_does(folder, monkeypatch):
    # Entry paths as Windows spells them; the gate's `.config/gh` pattern needs `/` inside.
    rows = ((str(folder) + "\\.config\\gh\\hosts.yml", "hosts.yml", None, 1),)
    monkeypatch.setattr(os_sandbox, "_tree_fingerprint", lambda _folder: rows)
    os_sandbox._nested_credential_verdicts.clear()
    assert os_sandbox._holds_a_nested_credential(str(folder)) is True


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason = "POSIX permissions, which root ignores"
)
def test_a_subtree_that_cannot_be_listed_is_not_granted(folder):
    hidden = folder / "private"
    hidden.mkdir()
    (hidden / ".env").write_text("KEY=x")
    hidden.chmod(0o111)
    try:
        assert os_sandbox.trusted_tool_folder_roots() == ()
    finally:
        hidden.chmod(0o755)


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows reserved device names")
def test_a_plain_file_named_nul_is_still_granted(folder):
    # Git Bash `> nul` leaves a real file of that name.
    with open("\\\\?\\" + str(folder / "nul"), "w") as handle:
        handle.write("")
    assert os_sandbox.trusted_tool_folder_roots() == (os.path.realpath(folder),)


class TestAlwaysAllowFromAnApproval:
    """A read approval's "Always allow reading this folder" appends that folder, through the same checks."""

    @pytest.fixture(autouse = True)
    def store(self, monkeypatch):
        key = trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY
        saved = {key: []}
        # Runs once per write, before the compare: a second approval saving in between.
        saved["race"] = lambda: None

        def compare_and_set(setting, expected, value, **_):
            saved["race"]()
            if saved[setting] != expected:
                return False
            saved[setting] = list(value)
            return True

        monkeypatch.setattr(
            "storage.studio_db.get_app_setting", lambda setting, fallback = None: list(saved[setting])
        )
        monkeypatch.setattr("storage.studio_db.compare_and_set_app_setting", compare_and_set)
        return saved

    def test_a_concurrent_addition_is_kept(self, scratch, store):
        key = trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY
        mine, theirs = scratch / "mine", scratch / "theirs"
        mine.mkdir()
        theirs.mkdir()
        raced = []

        def other_approval_saves_first():
            if not raced:
                raced.append(True)
                store[key] = [*store[key], os.path.realpath(theirs)]

        store["race"] = other_approval_saves_first
        _, folders = trusted.add_trusted_tool_folders_for([str(mine)])
        assert folders == [os.path.realpath(theirs), os.path.realpath(mine)]
        assert store[key] == folders

    def test_a_file_trusts_its_own_folder_and_keeps_the_others(self, scratch, store):
        first, second = scratch / "first", scratch / "second"
        first.mkdir()
        second.mkdir()
        (second / "notes.txt").write_text("hi\n")
        trusted.add_trusted_tool_folders_for([str(first)])
        added, folders = trusted.add_trusted_tool_folders_for([str(second / "notes.txt")])
        assert added == [os.path.realpath(second)]
        assert folders == [os.path.realpath(first), os.path.realpath(second)]
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == folders

    def test_adding_a_trusted_folder_again_changes_nothing(self, scratch, store):
        tools_dir = scratch / "tools"
        tools_dir.mkdir()
        (tools_dir / "run.sh").write_text("echo hi\n")
        trusted.add_trusted_tool_folders_for([str(tools_dir)])
        _, folders = trusted.add_trusted_tool_folders_for([str(tools_dir / "run.sh")])
        assert folders == [os.path.realpath(tools_dir)]

    @pytest.mark.skipif(sys.platform == "win32", reason = "Windows drops a trailing space from names")
    def test_a_folder_named_with_a_trailing_space_is_refused_not_retargeted(self, scratch, store):
        # Settings trims saved lines, so trusting it would later swap it for "reports".
        named = scratch / "reports "
        named.mkdir()
        (named / "a.txt").write_text("hi\n")
        (scratch / "reports").mkdir()
        for path in (named, named / "a.txt"):
            with pytest.raises(ValueError, match = "starts or ends with a space"):
                trusted.add_trusted_tool_folders_for([str(path)])
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == []

    def test_a_missing_path_never_falls_back_to_its_parent(self, scratch, store):
        with pytest.raises(ValueError, match = "does not exist"):
            trusted.add_trusted_tool_folders_for([str(scratch / "gone" / "notes.txt")])
        with pytest.raises(ValueError, match = "does not exist"):
            trusted.add_trusted_tool_folders_for([str(scratch) + "/reports "])
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == []

    def test_a_folder_holding_a_credential_is_refused(self, scratch, store):
        secret = scratch / "secret"
        secret.mkdir()
        (secret / ".env").write_text("TOKEN=x\n")
        (secret / "notes.txt").write_text("hi\n")
        with pytest.raises(ValueError, match = "cannot be trusted"):
            trusted.add_trusted_tool_folders_for([str(secret / "notes.txt")])
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == []

    @pytest.mark.parametrize(
        "value",
        ["", "relative/notes.txt", os.path.join(os.path.expanduser("~"), "notes.txt")],
        ids = ["empty", "relative", "a-file-in-home"],
    )
    def test_refused(self, value, store):
        with pytest.raises(ValueError):
            trusted.add_trusted_tool_folders_for([value])
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == []

    def test_one_refused_path_saves_none_of_the_others(self, scratch, store):
        good = scratch / "good"
        good.mkdir()
        (good / "a.txt").write_text("hi\n")
        secret = scratch / "secret"
        secret.mkdir()
        (secret / ".env").write_text("TOKEN=x\n")
        (secret / "b.txt").write_text("hi\n")
        with pytest.raises(ValueError, match = "cannot be trusted"):
            trusted.add_trusted_tool_folders_for([str(good / "a.txt"), str(secret / "b.txt")])
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == []

    def test_several_paths_save_their_folders_together(self, scratch, store):
        first, second = scratch / "first", scratch / "second"
        first.mkdir()
        second.mkdir()
        (first / "a.txt").write_text("hi\n")
        added, folders = trusted.add_trusted_tool_folders_for(
            [str(first / "a.txt"), str(first), str(second)]
        )
        assert added == [os.path.realpath(first), os.path.realpath(second)]
        assert store[trusted.TRUSTED_TOOL_FOLDERS_SETTING_KEY] == folders == added
