# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The OS sandbox setup plan: which fixed steps a host needs, and who may run them from Settings."""

import os
import platform
import sys
from types import SimpleNamespace

import pytest

from core.inference import os_sandbox, sandbox_setup_plan as plan_mod
from utils import client_ip

_REAL_BWRAP_STATE = plan_mod._bwrap_state


@pytest.fixture(autouse = True)
def _fresh():
    plan_mod.invalidate()
    plan_mod.forget_elevation()
    yield
    plan_mod.invalidate()
    plan_mod.forget_elevation()


@pytest.fixture
def linux(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("DISPLAY", raising = False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising = False)
    state = {"restricted": False, "blocked": False, "sudo_ok": True, "wsl": False}
    monkeypatch.setattr(plan_mod, "_apparmor_restricts_userns", lambda: state["restricted"])
    monkeypatch.setattr(os_sandbox, "_linux_userns_blocked_by_apparmor", lambda: state["blocked"])
    monkeypatch.setattr(plan_mod, "_APPARMOR_PROFILE", str(tmp_path / "bwrap-userns-restrict"))
    monkeypatch.setattr(plan_mod, "_is_wsl", lambda: state["wsl"])
    monkeypatch.setattr(plan_mod, "_running_as_root", lambda: state["root"])
    state["bwrap"] = None

    def bwrap_state():
        if state["bwrap"] is not None:
            return state["bwrap"]
        return "trusted" if plan_mod.shutil.which("bwrap") else "missing"

    monkeypatch.setattr(plan_mod, "_bwrap_state", bwrap_state)
    state["root"] = False
    state["sudo_checks"] = 0

    def sudo_check(_sudo):
        state["sudo_checks"] += 1
        return state["sudo_ok"]

    monkeypatch.setattr(plan_mod, "_sudo_without_password", sudo_check)
    monkeypatch.setattr(plan_mod, "_trusted_tool", lambda name: plan_mod.shutil.which(name))

    def tool(*names):
        for name in names:
            path = bin_dir / name
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o755)

    state["tool"] = tool
    state["profile"] = tmp_path / "bwrap-userns-restrict"
    return state


UPDATE = ("apt-get", "update")
APT = ("apt-get", "-o", "DPkg::Lock::Timeout=120", "install", "-y")


def _profile_steps(profile):
    return (
        (*APT, "apparmor-profiles"),
        (
            "install",
            "-m",
            "644",
            "/usr/share/apparmor/extra-profiles/bwrap-userns-restrict",
            "/etc/apparmor.d/",
        ),
        ("apparmor_parser", "-r", str(profile)),
    )


@pytest.mark.skipif(os.name == "nt", reason = "resolves POSIX system binary paths")
def test_apt_host_with_the_apparmor_restriction_gets_bwrap_and_the_profile(linux):
    linux["tool"]("apt-get")
    linux["restricted"] = True
    plan = plan_mod.detect(False)
    assert plan.action == plan_mod.LINUX_INSTALL and plan.elevation is None
    # A stale package list failed the install on a real Ubuntu 24.04 host: update first.
    assert plan.steps == (UPDATE, (*APT, "bubblewrap"), *_profile_steps(linux["profile"]))
    update, *rest = ("sudo " + " ".join(step) for step in plan.steps)
    assert plan.manual_command == f"{update}; " + " && ".join(rest)


def test_the_steps_install_what_install_sh_and_the_remediation_name():
    for manager, command in os_sandbox._BWRAP_INSTALL_COMMANDS:
        assert plan_mod._INSTALL_STEPS[manager][-1][-1] == command.split()[-1] == "bubblewrap"
    fix = os_sandbox._BWRAP_APPARMOR_FIX
    assert "apparmor-profiles" in fix and plan_mod._APPARMOR_EXTRA_PROFILE in fix
    assert " ".join(plan_mod._apparmor_load()) in fix


def test_apt_host_without_the_restriction_only_installs_bwrap(linux):
    linux["tool"]("apt-get")
    plan = plan_mod.detect(False)
    assert plan.steps == (UPDATE, (*APT, "bubblewrap"))


@pytest.mark.parametrize(
    "manager,flag",
    [("dnf", "-y"), ("pacman", "--noconfirm"), ("zypper", "--non-interactive"), ("apk", "add")],
)
def test_other_package_managers_install_bwrap_and_never_the_ubuntu_profile(linux, manager, flag):
    linux["tool"](manager)
    linux["restricted"] = True
    plan = plan_mod.detect(False)
    assert plan.steps == plan_mod._INSTALL_STEPS[manager] and len(plan.steps) == 1
    assert plan.steps[0][0] == manager and flag in plan.steps[0]
    assert "apparmor" not in plan.manual_command


def test_pacman_without_databases_fetches_them_first(linux, monkeypatch, tmp_path):
    monkeypatch.setattr(os_sandbox, "_PACMAN_ROOT", str(tmp_path))
    linux["tool"]("pacman")
    plan = plan_mod.detect(False)
    assert plan.steps == (("pacman", "-Sy", "--needed", "--noconfirm", "bubblewrap"),)
    assert plan.manual_command == "sudo pacman -Sy --needed --noconfirm bubblewrap"


def test_installed_but_blocked_bwrap_only_needs_the_profile(linux):
    linux["tool"]("apt-get", "bwrap")
    linux["restricted"] = linux["blocked"] = True
    plan = plan_mod.detect(False)
    assert plan.steps == (UPDATE, *_profile_steps(linux["profile"]))
    assert "bubblewrap" not in plan.manual_command


def test_a_profile_that_is_there_but_not_in_force_is_only_loaded(linux):
    linux["tool"]("apt-get", "bwrap")
    linux["restricted"] = linux["blocked"] = True
    linux["profile"].write_text("profile")
    plan = plan_mod.detect(False)
    assert plan.action == plan_mod.LINUX_INSTALL
    assert plan.steps == (("apparmor_parser", "-r", str(linux["profile"])),)


def test_an_untrusted_bwrap_on_path_still_gets_the_install(linux):
    linux["tool"]("apt-get", "bwrap")
    linux["bwrap"] = "missing"
    plan = plan_mod.detect(False)
    assert plan.action == plan_mod.LINUX_INSTALL
    assert "bubblewrap" in plan.manual_command


def test_a_system_bwrap_shadowed_on_path_is_named_not_reinstalled(linux, monkeypatch):
    linux["tool"]("apt-get", "bwrap")
    linux["bwrap"] = "shadowed"
    monkeypatch.setattr(plan_mod, "trusted_system_binary", lambda name: f"/usr/bin/{name}")
    plan = plan_mod.detect(False)
    assert plan.action is None and plan.manual_command == ""
    assert plan_mod.shutil.which("bwrap") in plan.reason and "/usr/bin" in plan.reason


@pytest.mark.skipif(
    os.name == "nt",
    reason = "the trust check reads POSIX uid and mode bits, which Windows does not have",
)
def test_bwrap_state_follows_the_launchers_trust_check(monkeypatch, tmp_path):
    from core.inference import sandbox_linux

    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(plan_mod, "trusted_system_binary", lambda name: None)
    if os.geteuid() != 0:
        with pytest.raises(Exception):
            sandbox_linux._trusted_bwrap_path()
        assert plan_mod._bwrap_state() == "missing"
    monkeypatch.setattr(plan_mod, "trusted_system_binary", lambda name: "/usr/bin/bwrap")
    if os.geteuid() != 0:
        assert plan_mod._bwrap_state() == "shadowed"


@pytest.mark.parametrize("pinned", [False, True], ids = ["namespace-hidden", "pinned"])
def test_a_refused_bwrap_installing_cannot_fix_gets_no_install(linux, monkeypatch, pinned):
    from core.inference import sandbox_linux

    linux["tool"]("apt-get", "bwrap")
    monkeypatch.setattr(plan_mod, "_bwrap_state", _REAL_BWRAP_STATE)

    def refuse():
        raise sandbox_linux.BwrapUntrustedError(
            f"set {sandbox_linux.BWRAP_PATH_ENV}=/usr/bin/bwrap",
            pinned = pinned,
            hidden_root = not pinned,
        )

    monkeypatch.setattr(sandbox_linux, "_trusted_bwrap_path", refuse)
    plan = plan_mod.detect(False)
    assert plan.action is None and plan.manual_command == ""
    assert sandbox_linux.BWRAP_PATH_ENV in plan.reason
    assert "not installed" not in plan.reason


def test_an_unblocked_host_with_bwrap_needs_nothing(linux):
    linux["tool"]("apt-get", "bwrap")
    linux["restricted"] = True
    plan = plan_mod.detect(False)
    assert plan.action is None and plan.steps == () and plan.reason


def test_an_unknown_package_manager_gets_no_command(linux):
    plan = plan_mod.detect(False)
    assert plan.action is None and plan.manual_command == ""


def test_detection_never_runs_the_elevation_check(linux):
    linux["tool"]("apt-get", "sudo")
    plan_mod.detect(False)
    assert linux["sudo_checks"] == 0


@pytest.mark.skipif(os.name == "nt", reason = "resolves POSIX system binary paths")
def test_passwordless_sudo_is_the_first_choice(linux):
    linux["tool"]("sudo")
    kind, path = plan_mod.linux_elevation()
    assert kind == "sudo" and path.endswith("/sudo")


def test_without_passwordless_sudo_a_desktop_uses_pkexec(linux, monkeypatch):
    linux["tool"]("sudo", "pkexec")
    linux["sudo_ok"] = False
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert plan_mod.linux_elevation()[0] == "pkexec"


def test_without_sudo_or_a_desktop_only_the_command_is_offered(linux, monkeypatch):
    linux["tool"]("apt-get", "sudo", "pkexec")
    linux["sudo_ok"] = False
    monkeypatch.setattr(client_ip, "is_direct_local_request", lambda _request: True)
    assert plan_mod.linux_elevation() == (None, None)
    fields = plan_mod.setup_fields_for(object(), True, available = False)
    assert fields["setup_action"] is None and fields["can_run_setup"] is False
    assert fields["manual_command"].startswith("sudo apt-get update; sudo apt-get")


def test_a_root_process_runs_the_steps_itself_and_shows_them_without_sudo(linux, monkeypatch):
    linux["tool"]("apt-get")
    linux["root"] = True
    monkeypatch.setattr(client_ip, "is_direct_local_request", lambda _request: True)
    assert plan_mod.linux_elevation() == ("root", None)
    assert linux["sudo_checks"] == 0
    fields = plan_mod.setup_fields_for(object(), True, available = False)
    assert fields["can_run_setup"] is True and fields["setup_action"] == plan_mod.LINUX_INSTALL
    assert fields["manual_command"].startswith("apt-get update; apt-get")
    assert "sudo" not in fields["manual_command"]


def test_wsl_never_uses_pkexec(linux, monkeypatch):
    linux["tool"]("sudo", "pkexec")
    linux["sudo_ok"] = False
    linux["wsl"] = True
    monkeypatch.setenv("DISPLAY", ":0")
    assert plan_mod.linux_elevation() == (None, None)


def test_the_elevation_check_is_remembered_until_forced(linux):
    linux["tool"]("sudo")
    plan_mod.linux_elevation()
    plan_mod.linux_elevation()
    assert linux["sudo_checks"] == 1
    plan_mod.linux_elevation(force = True)
    assert linux["sudo_checks"] == 2


@pytest.mark.parametrize("local", [True, False])
def test_nobody_but_the_owner_makes_unsloth_check_sudo(linux, monkeypatch, local):
    linux["tool"]("apt-get", "sudo")
    monkeypatch.setattr(client_ip, "is_direct_local_request", lambda _request: local)
    fields = plan_mod.setup_fields_for(object(), False, available = False)
    assert linux["sudo_checks"] == 0
    assert fields["setup_action"] is None and fields["manual_command"]


@pytest.mark.parametrize(
    "elevation,offered",
    [("root", True), ("sudo", True), ("pkexec", False), (None, False)],
)
def test_a_remote_owner_gets_the_button_only_when_nothing_prompts_here(
    linux, monkeypatch, elevation, offered
):
    # Colab and other proxied hosts: the browser is never local, but root or passwordless sudo asks nobody.
    linux["tool"]("apt-get", "sudo", "pkexec")
    linux["root"] = elevation == "root"
    linux["sudo_ok"] = elevation == "sudo"
    if elevation == "pkexec":
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(client_ip, "is_direct_local_request", lambda _request: False)
    assert plan_mod.linux_elevation(force = True)[0] == elevation
    fields = plan_mod.setup_fields_for(object(), True, available = False)
    assert fields["can_run_setup"] is offered
    assert fields["setup_action"] == (plan_mod.LINUX_INSTALL if offered else None)
    assert fields["setup_blocked"] == (None if offered else "not_local")
    assert plan_mod.remote_start_allowed(plan_mod.LINUX_INSTALL) is offered
    assert plan_mod.remote_start_allowed(plan_mod.WINDOWS_SETUP) is False


def test_a_remote_linux_install_is_never_allowed_off_linux(linux, monkeypatch):
    linux["tool"]("apt-get", "sudo")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert plan_mod.remote_start_allowed(plan_mod.LINUX_INSTALL) is False


def test_elevated_steps_ignore_path_and_untrusted_folders(monkeypatch, tmp_path):
    planted = tmp_path / "planted"
    planted.mkdir()
    (planted / "apt-get").write_text("#!/bin/sh\n")
    (planted / "apt-get").chmod(0o755)
    monkeypatch.setenv("PATH", str(planted))
    monkeypatch.setattr(plan_mod, "SYSTEM_BIN_DIRS", (str(planted),))
    assert plan_mod.trusted_system_binary("apt-get") is None
    with pytest.raises(LookupError):
        plan_mod.elevated_steps([("apt-get", "update")])


@pytest.mark.skipif(not os.path.exists("/usr/bin/env"), reason = "needs a POSIX /usr/bin")
def test_elevated_steps_pin_a_root_owned_system_binary():
    if os.stat("/usr/bin/env").st_uid != 0:
        pytest.skip(
            reason = "the pin only accepts a root-owned binary and this host's /usr/bin/env is not owned by root"
        )
    assert plan_mod.elevated_steps([("env", "true")]) == [
        [os.path.realpath("/usr/bin/env"), "true"]
    ]


def test_a_working_sandbox_needs_nothing(linux):
    linux["tool"]("apt-get", "sudo")
    plan = plan_mod.detect(True)
    assert plan.action is None and plan.steps == () and plan.manual_command == ""


def test_detection_is_cached_until_invalidated(linux):
    linux["tool"]("apt-get", "sudo")
    first = plan_mod.detect(False)
    linux["tool"]("bwrap")
    assert plan_mod.detect(False) is first
    plan_mod.invalidate()
    assert plan_mod.detect(False).steps == ()


@pytest.mark.skipif(
    os.name == "nt",
    reason = "the trust check reads POSIX uid and mode bits, which Windows does not have",
)
def test_untrusted_elevation_tools_are_ignored(monkeypatch, tmp_path):
    fake = tmp_path / "sudo"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    if os.geteuid() != 0:
        assert plan_mod._trusted_tool("sudo") is None


def test_macos_has_nothing_to_install(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    plan = plan_mod.detect(False)
    assert plan.action is None and plan.manual_command == "" and "Seatbelt" in plan.reason


@pytest.fixture
def windows(monkeypatch):
    from core.inference import mxc_policy, mxc_probe, mxc_runtime
    from utils import mxc_isolation_settings

    from core.inference import wsl_host

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(wsl_host, "native_machine", lambda: "x86_64")
    # A supported build whatever the test host runs (Windows Server 2022 CI is build 20348).
    monkeypatch.setattr(
        sys,
        "getwindowsversion",
        lambda: SimpleNamespace(build = plan_mod.MXC_MIN_WINDOWS_BUILD, product_type = 1),
        raising = False,
    )
    state = {
        "installed": True,
        "missing": ("prepare-null-device",),
        "opted_in": False,
        "locked": False,
    }

    def identity():
        if not state["installed"]:
            raise FileNotFoundError("no runtime")
        return "identity"

    monkeypatch.setattr(mxc_runtime, "verified_installation_identity", identity)
    monkeypatch.setattr(mxc_runtime, "selected_pin", lambda: state["pin"])
    state["pin"] = mxc_runtime.LEGACY_PIN
    monkeypatch.setattr(mxc_runtime, "probe_host_prep_steps", lambda **_kw: state["missing"])
    monkeypatch.setattr(mxc_policy, "dacl_fallback_enabled", lambda: state["opted_in"])
    monkeypatch.setattr(
        mxc_isolation_settings, "locked_by_environment", lambda _name: state["locked"]
    )
    monkeypatch.setattr(
        mxc_probe,
        "host_prep_command",
        lambda: ["python", "install_mxc_prebuilt.py", "--prepare-host"],
    )
    # Default: Studio is not elevated and never opens a UAC prompt itself.
    monkeypatch.setattr(mxc_runtime, "process_elevated", lambda: state["elevated"])
    monkeypatch.delenv(mxc_runtime.HOST_PREP_UAC_ENV, raising = False)
    state["elevated"] = False
    monkeypatch.setattr(
        plan_mod, "windows_runtime_install_command", lambda: ["python", "install_mxc_prebuilt.py"]
    )
    return state


@pytest.mark.parametrize("installed", [False, True])
def test_windows_with_the_built_in_container_only_installs_mxc(windows, installed):
    from core.inference import mxc_runtime

    windows["pin"] = mxc_runtime.PRIMARY_PIN
    windows["installed"] = installed
    windows["missing"] = None  # no probe answer must still never add host preparation
    plan = plan_mod.detect(False)
    assert not any("--prepare-host" in step for step in plan.steps)
    assert plan.elevation is None and plan.needs_consent is False
    # windows-setup, the action Chat and Settings already offer, with only the install step: installed but
    # failing, the installer probes 1.1.0 again and moves a PC without the built-in container to 1.0.1.
    assert plan.action == plan_mod.WINDOWS_SETUP
    assert plan.steps == (("python", "install_mxc_prebuilt.py"),)
    assert (
        "live check did not pass" if installed else "MXC runtime is not installed"
    ) in plan.reason


def test_windows_without_the_runtime_installs_without_any_prompt(windows):
    windows["installed"] = False
    plan = plan_mod.detect(False)
    assert plan.action == plan_mod.WINDOWS_SETUP and plan.elevation is None
    assert plan.steps == (("python", "install_mxc_prebuilt.py"),)
    assert plan.needs_consent is True
    assert "MXC runtime is not installed" in plan.reason
    # The administrator step is offered as a command to run, never as a prompt.
    assert "--prepare-host" in plan.manual_command


def test_windows_after_a_reboot_shows_the_admin_command_instead_of_prompting(windows):
    windows["opted_in"] = True
    plan = plan_mod.detect(False)
    assert plan.action is None and plan.steps == ()
    assert plan.elevation == plan_mod.ADMIN_MANUAL
    assert "--prepare-host" in plan.manual_command
    assert plan.reason.startswith("This PC needs its administrator step again after the restart")
    assert "administrator PowerShell" in plan.reason


def test_windows_needing_both_asks_consent_and_names_the_admin_step(windows):
    plan = plan_mod.detect(False)
    assert plan.action == plan_mod.WINDOWS_SETUP and plan.steps == () and plan.needs_consent
    assert plan.elevation is None
    assert "--prepare-host" in plan.manual_command
    assert "administrator PowerShell" in plan.reason


@pytest.mark.parametrize("how", ["elevated", "uac_opt_in"])
def test_windows_runs_the_admin_step_itself_only_without_a_prompt_or_when_opted_back_in(
    windows, monkeypatch, how
):
    from core.inference import mxc_runtime

    if how == "elevated":
        windows["elevated"] = True
    else:
        monkeypatch.setenv(mxc_runtime.HOST_PREP_UAC_ENV, "1")
    windows["installed"] = False
    plan = plan_mod.detect(False)
    assert plan.steps == (
        ("python", "install_mxc_prebuilt.py"),
        ("python", "install_mxc_prebuilt.py", "--prepare-host"),
    )
    assert plan.elevation == (None if how == "elevated" else "uac")


def test_an_admin_only_plan_tells_the_owner_to_run_the_command(windows):
    windows["opted_in"] = True
    fields = plan_mod.setup_fields_for(None, True, available = False)
    assert fields["setup_action"] is None
    assert fields["setup_blocked"] == "no_elevation"
    assert "--prepare-host" in fields["manual_command"]
    assert plan_mod.setup_fields_for(None, False, available = False)["manual_command"] == ""


def test_windows_prepared_but_not_allowed_only_needs_consent(windows):
    windows["missing"] = ()
    plan = plan_mod.detect(False)
    assert plan.action == plan_mod.WINDOWS_SETUP and plan.steps == () and plan.needs_consent
    assert plan.elevation is None


def test_windows_allowed_and_prepared_has_nothing_left(windows):
    windows["missing"] = ()
    windows["opted_in"] = True
    assert plan_mod.detect(False).action is None


def test_windows_opt_in_locked_off_by_the_environment_is_not_offered(windows):
    windows["locked"] = True
    plan = plan_mod.detect(False)
    assert plan.action is None and "UNSLOTH_MXC_ALLOW_DACL_FALLBACK" in plan.reason
    assert "--prepare-host" in plan.manual_command


def test_windows_arm64_is_offered_its_runtime(windows, monkeypatch):
    from core.inference import wsl_host

    windows["installed"] = False
    monkeypatch.setattr(wsl_host, "native_machine", lambda: "arm64")
    assert plan_mod.windows_runtime_unsupported() is None
    assert plan_mod.windows_runtime_plan().action == plan_mod.WINDOWS_RUNTIME


def test_windows_x86_is_not_offered_a_runtime_it_cannot_run(windows, monkeypatch):
    from core.inference import wsl_host

    windows["installed"] = False
    monkeypatch.setattr(wsl_host, "native_machine", lambda: "x86")
    plan = plan_mod.detect(False)
    assert plan.action is None and "ARM64" in plan.reason
    assert plan_mod.windows_runtime_plan().action is None


def test_windows_runtime_only_installs_the_runtime(windows, monkeypatch):
    windows["installed"] = False
    plan = plan_mod.windows_runtime_plan()
    assert plan.action == plan_mod.WINDOWS_RUNTIME and plan.elevation is None
    assert plan.steps == (("python", "install_mxc_prebuilt.py"),)
    windows["installed"] = True
    assert plan_mod.windows_runtime_plan().action is None


def test_both_tools_must_work_before_nothing_is_offered(monkeypatch):
    seen = []

    def snapshot(*, execution_kind, selected_executable):
        seen.append(execution_kind)
        return os_sandbox.SandboxCapability(
            backend = "x",
            available = execution_kind == "python",
            reason = "",
            protection_state = "preview",
            limitations = (),
        )

    monkeypatch.setattr(os_sandbox, "capability_snapshot", snapshot)
    monkeypatch.setattr(os_sandbox, "tool_isolation_target", lambda tool: tool)
    assert plan_mod._os_isolation_available() is False
    assert seen == ["python", "terminal"]


def test_setup_fields_name_the_action_only_for_the_owner_here(linux, monkeypatch):
    linux["tool"]("apt-get", "sudo")
    monkeypatch.setattr(client_ip, "is_direct_local_request", lambda _request: True)
    owner = plan_mod.setup_fields_for(object(), True, available = False)
    assert owner["setup_action"] == plan_mod.LINUX_INSTALL and owner["can_run_setup"] is True
    other = plan_mod.setup_fields_for(object(), False, available = False)
    assert other["setup_action"] is None and other["can_run_setup"] is False
    assert other["manual_command"] == owner["manual_command"] != ""
    linux["sudo_ok"] = False
    linux["tool"]("pkexec")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    plan_mod.forget_elevation()
    monkeypatch.setattr(client_ip, "is_direct_local_request", lambda _request: False)
    remote = plan_mod.setup_fields_for(object(), True, available = False)
    assert remote["setup_action"] is None and remote["manual_command"]


def test_windows_commands_paste_into_windows_powershell():
    steps = (
        (
            r"C:\Users\Jane Doe\python.exe",
            r"C:\Users\Jane Doe\studio\install_mxc_prebuilt.py",
            "--install-dir",
            "x",
        ),
        (r"C:\it's\python.exe", "--prepare-host"),
    )
    assert plan_mod.powershell_command(steps) == (
        "& 'C:\\Users\\Jane Doe\\python.exe' 'C:\\Users\\Jane Doe\\studio\\install_mxc_prebuilt.py' "
        "'--install-dir' 'x'\n& 'C:\\it''s\\python.exe' '--prepare-host'"
    )


@pytest.mark.parametrize(
    "build,ubr,expected",
    [
        (26200, 6584, ("26200.6584", "26200.9278")),  # 25H2 held back by a feature-update policy
        (26100, 9277, ("26100.9277", "26100.9278")),
        (26200, 9278, None),
        (26300, 9549, ("26300.9549", "26300.9550")),
        (26120, 1, None),  # no published floor: say nothing rather than guess
    ],
)
def test_windows_names_the_update_that_adds_the_builtin_container(
    monkeypatch, build, ubr, expected
):
    import types

    from core.inference import mxc_runtime

    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    winreg = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE = object(),
        OpenKey = lambda *_a: Key(),
        QueryValueEx = lambda _key, _name: (ubr, 4),
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        sys,
        "getwindowsversion",
        lambda: types.SimpleNamespace(build = build, product_type = 1),
        raising = False,
    )
    monkeypatch.setitem(sys.modules, "winreg", winreg)
    # Pin the API probe off: a real Windows 11 host's answer would override the build table.
    monkeypatch.setattr(mxc_runtime, "builtin_container_api_present", lambda: False)
    assert plan_mod.windows_builtin_container_update() == expected


def test_windows_builtin_container_hint_is_silent_when_unreadable(monkeypatch):
    import types

    def refuse(*_a):
        raise OSError("access denied")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        sys,
        "getwindowsversion",
        lambda: types.SimpleNamespace(build = 26200, product_type = 1),
        raising = False,
    )
    monkeypatch.setitem(
        sys.modules, "winreg", types.SimpleNamespace(HKEY_LOCAL_MACHINE = 0, OpenKey = refuse)
    )
    assert plan_mod.windows_builtin_container_update() is None
    monkeypatch.setattr(sys, "platform", "linux")
    assert plan_mod.windows_builtin_container_update() is None


@pytest.mark.skipif(sys.platform != "win32", reason = "reads this PC's registry")
def test_windows_builtin_container_hint_reads_this_pc():
    update = plan_mod.windows_builtin_container_update()
    if update is not None:
        current, required = update
        assert current.split(".")[0] == required.split(".")[0]
        assert int(current.split(".")[1]) < int(required.split(".")[1])


def test_windows_server_gets_no_builtin_container_hint(monkeypatch):
    import types

    def refuse(*_a):
        raise AssertionError("the registry is not read on Server")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        sys,
        "getwindowsversion",
        lambda: types.SimpleNamespace(build = 26100, product_type = 3),
        raising = False,
    )
    monkeypatch.setitem(
        sys.modules, "winreg", types.SimpleNamespace(HKEY_LOCAL_MACHINE = 0, OpenKey = refuse)
    )
    assert plan_mod.windows_builtin_container_update() is None


@pytest.mark.parametrize(("elevation", "remote_ok"), [(None, True), ("uac", False)])
def test_a_windows_setup_that_prompts_nothing_also_runs_from_a_remote_owner_session(
    elevation, remote_ok
):
    plan = plan_mod.SetupPlan(platform = "win32", action = plan_mod.WINDOWS_SETUP, elevation = elevation)
    assert plan_mod.can_run_here(plan, owner = True, local = True)
    assert plan_mod.can_run_here(plan, owner = True, local = False) is remote_ok
    assert not plan_mod.can_run_here(plan, owner = False, local = True)
