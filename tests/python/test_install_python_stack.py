"""Tests for install_python_stack._build_uv_cmd torch-backend handling."""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import io
import json
import threading
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from packaging.version import Version


def _shared_setup_1(installs, monkeypatch):
    monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
    monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
    monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
    monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
    monkeypatch.setattr(
        ips,
        "pip_install_try",
        lambda label, *args, **kwargs: installs.append((label, args, kwargs)) or True,
    )


def _shared_setup_2(monkeypatch, probes):
    monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda name: next(probes[name]))
    monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _name: [])
    monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
    monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)


def _shared_setup_3(tmp_path):
    backup = tmp_path / "~nsloth-2026.8.12.dist-info"
    backup.mkdir()
    (backup / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: unsloth\nVersion: 2026.8.12\n", encoding = "utf-8"
    )
    return backup


def _shared_setup_4(monkeypatch, probes):
    monkeypatch.setattr(
        ips.install_manifest,
        "installed_versions",
        lambda name: next(probes[name]),
    )


def _shared_setup_5(tmp_path):
    record = tmp_path / "unsloth-2026.8.12.dist-info"
    record.mkdir()
    (record / "METADATA").write_bytes(b"\xff\xfe")
    (record / "RECORD").write_text("unsloth/gone.py,,\n")
    return record


STUDIO_DIR = Path(__file__).resolve().parents[2] / "studio"
sys.path.insert(0, str(STUDIO_DIR))

import install_python_stack as ips

STACK_SOURCE = (STUDIO_DIR / "install_python_stack.py").read_text(encoding = "utf-8")


# Isolate from a host /etc/pip.conf and from a memoised read poisoned by mocked tests.
@pytest.fixture(autouse = True)
def _hermetic_pinned_pip_config(request):
    ips._PINNED_PIP_CONFIG_LISTING = None
    ips._PINNED_PIP_CONFIG_ATTEMPTS = 2
    if "reads_real_pip_config" in request.keywords:
        yield
    else:
        with mock.patch.object(ips, "_pinned_pip_config_overrides", lambda *a, **k: {}):
            yield
    ips._PINNED_PIP_CONFIG_LISTING = None
    ips._PINNED_PIP_CONFIG_ATTEMPTS = 2


class TestUvOnlyBinaryOnPinnedCommands:
    """uv ignores PIP_ONLY_BINARY, so pinned uv installs must pass --only-binary to enforce it."""

    PINNED = ("torch", "--index-url", "https://pin.example/whl")
    AMD = ("torch", "--index-url", "https://repo.amd.com/rocm/whl/gfx1151/")

    def _uv_cmd(self, args):
        return ips._pinned_cmd_and_env(ips._build_uv_cmd(args))[0]

    def _pip_cmd(self, args):
        return ips._pinned_cmd_and_env(ips._build_pip_cmd(args))[0]

    def test_a_pinned_uv_command_carries_only_binary_as_flags(self):
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":all:"}):
            cmd = self._uv_cmd(self.PINNED)
        assert cmd[-2:] == ["--only-binary", ":all:"]

    def test_each_entry_becomes_its_own_flag(self):
        """uv takes the option repeatably, not comma joined the way pip spells it."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":none:,numpy"}):
            cmd = self._uv_cmd(self.PINNED)
        assert cmd[-4:] == ["--only-binary", ":none:", "--only-binary", "numpy"]

    def test_an_amd_arch_pin_exempts_rocm_on_the_uv_leg(self):
        """Every torch on a gfx* index requires rocm[libraries], published as an sdist alone."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":all:"}):
            cmd = self._uv_cmd(self.AMD)
        assert cmd[-4:] == ["--only-binary", ":all:", "--no-binary", "rocm"]

    def test_an_amd_arch_pip_command_keeps_the_policy_in_env_and_the_exemption_in_argv(self):
        """pip reads PIP_ONLY_BINARY itself; the command line only has to exempt rocm."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":all:"}):
            cmd, env = ips._pinned_cmd_and_env(ips._build_pip_cmd(self.AMD))
        assert "--only-binary" not in cmd
        assert cmd[-2:] == ["--no-binary", "rocm"]
        assert env["PIP_ONLY_BINARY"] == ":all:"

    @pytest.mark.parametrize(
        "index",
        (
            "https://download.pytorch.org/whl/cu128",
            "https://download.pytorch.org/whl/cpu",
            "https://download.pytorch.org/whl/xpu",
            "https://download.pytorch.org/whl/rocm7.2",
            "https://mirror.corp/gfx1151/cu128",
            "https://mirror.corp/gfx-private",
        ),
    )
    @pytest.mark.parametrize("leg", ("uv", "pip"))
    def test_no_other_pin_is_exempted(self, index, leg):
        """Anywhere else the name would only let an index get a build past the policy."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":all:"}):
            args = ("torch", "--index-url", index)
            cmd = self._uv_cmd(args) if leg == "uv" else self._pip_cmd(args)
        assert "--no-binary" not in cmd

    @pytest.mark.parametrize(
        "index",
        (
            "https://mirror.corp/amd/gfx120X-all/",
            "https://mirror.corp/amd/gfx110X-all?token=x",
        ),
    )
    def test_a_mirrored_amd_arch_index_is_exempted_too(self, index):
        """UNSLOTH_AMD_ROCM_MIRROR / UNSLOTH_ROCM_WINDOWS_MIRROR keep the gfx leaf."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":all:"}):
            cmd = self._pip_cmd(("torch", "--index-url", index))
        assert cmd[-2:] == ["--no-binary", "rocm"]

    @pytest.mark.parametrize("policy", ("rocm", ":all:,rocm", ":all:,ROCm"))
    @pytest.mark.parametrize("leg", ("uv", "pip"))
    def test_a_package_the_operator_names_is_not_exempted(self, policy, leg):
        """A command-line --no-binary overrides the operator's own rule for that package."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": policy}):
            cmd = self._uv_cmd(self.AMD) if leg == "uv" else self._pip_cmd(self.AMD)
        assert "--no-binary" not in cmd

    @pytest.mark.reads_real_pip_config
    @pytest.mark.parametrize("installer", ("pip_install", "pip_install_try"))
    def test_the_flag_and_the_environment_can_never_disagree(self, monkeypatch, installer):
        """Both come from one read. A failed read is not memoised, so asking twice let a
        transient miss leave the flag off the argv while the retry put the policy in the
        environment, which uv never reads."""
        answers = iter(({}, {"PIP_ONLY_BINARY": ":all:"}))
        monkeypatch.setattr(ips, "_pinned_pip_config_overrides", lambda *a, **k: next(answers, {}))
        monkeypatch.delenv("PIP_ONLY_BINARY", raising = False)
        monkeypatch.setattr(ips, "USE_UV", True)
        runs = []
        monkeypatch.setattr(
            ips.subprocess,
            "run",
            lambda cmd, **kwargs: runs.append((cmd, kwargs.get("env")))
            or subprocess.CompletedProcess(cmd, 0, b""),
        )
        getattr(ips, installer)("torch", *self.PINNED, constrain = False)
        ((cmd, env),) = runs
        flagged = cmd[cmd.index("--only-binary") + 1] if "--only-binary" in cmd else None
        assert flagged == (env or {}).get("PIP_ONLY_BINARY")

    @pytest.mark.reads_real_pip_config
    def test_the_pip_fallback_runs_with_the_env_its_exemption_came_from(self, monkeypatch):
        """uv fails, so pip_install falls back. Had run() read the config again, a policy that
        appeared on that read would refuse rocm with no exemption on the argv."""
        answers = iter(({}, {}, {"PIP_ONLY_BINARY": ":all:"}))
        monkeypatch.setattr(ips, "_pinned_pip_config_overrides", lambda *a, **k: next(answers, {}))
        monkeypatch.delenv("PIP_ONLY_BINARY", raising = False)
        monkeypatch.setattr(ips, "USE_UV", True)
        runs = []

        def fake_run(cmd, **kwargs):
            runs.append((cmd, kwargs.get("env")))
            return subprocess.CompletedProcess(cmd, 1 if cmd[:1] == ["uv"] else 0, b"")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        ips.pip_install("torch", *self.AMD, constrain = False)
        pip_cmd, pip_env = runs[-1]
        assert pip_cmd[:3] == [sys.executable, "-m", "pip"]
        assert ("--no-binary" in pip_cmd) == bool((pip_env or {}).get("PIP_ONLY_BINARY"))

    def test_a_non_pinned_command_is_left_alone(self):
        """It keeps its config file, so uv applies the operator's policy itself."""
        with mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": ":all:"}):
            assert self._uv_cmd(("torch",)) == ips._build_uv_cmd(("torch",))
            assert self._pip_cmd(("torch",)) == ips._build_pip_cmd(("torch",))

    def test_no_policy_leaves_the_argv_untouched(self):
        """An unconfigured host must run exactly the command main ran, AMD indexes included."""
        env = {k: v for k, v in os.environ.items() if k != "PIP_ONLY_BINARY"}
        with mock.patch.dict(os.environ, env, clear = True):
            for args in (self.PINNED, self.AMD):
                assert self._uv_cmd(args) == ips._build_uv_cmd(args)
                assert self._pip_cmd(args) == ips._build_pip_cmd(args)


class TestBuildUvCmdTorchBackend:
    """Verify _build_uv_cmd only adds --torch-backend when UV_TORCH_BACKEND is set."""

    def _call(self, args: tuple[str, ...] = ()) -> list[str]:
        return ips._build_uv_cmd(args)

    def test_default_no_torch_backend(self):
        """Without UV_TORCH_BACKEND env var, no --torch-backend flag."""
        env = os.environ.copy()
        env.pop("UV_TORCH_BACKEND", None)
        with mock.patch.dict(os.environ, env, clear = True):
            cmd = self._call(("somepackage",))
        assert not any(
            a.startswith("--torch-backend") for a in cmd
        ), f"--torch-backend should not appear by default, got: {cmd}"

    @pytest.mark.parametrize(
        "backend, expected_flag",
        [
            pytest.param("auto", "--torch-backend=auto", id = "uv_torch_backend_auto"),
            pytest.param("cpu", "--torch-backend=cpu", id = "uv_torch_backend_cpu"),
            pytest.param("cpu", "--torch-backend=cpu", id = "uv_torch_backend_kept_for_unpinned"),
        ],
    )
    def test_build_uv_cmd_torch_backend_cases(self, backend, expected_flag):
        with mock.patch.dict(os.environ, {"UV_TORCH_BACKEND": backend}):
            cmd = self._call(("somepackage",))
        assert expected_flag in cmd

    def test_uv_torch_backend_empty(self):
        """UV_TORCH_BACKEND="" (empty string) should NOT add --torch-backend."""
        with mock.patch.dict(os.environ, {"UV_TORCH_BACKEND": ""}):
            cmd = self._call(("somepackage",))
        assert not any(
            a.startswith("--torch-backend") for a in cmd
        ), f"Empty UV_TORCH_BACKEND should not add flag, got: {cmd}"

    def test_uv_torch_backend_skipped_for_pinned_index(self):
        """A pinned-index command must not get --torch-backend, which redirects torch to uv's own index."""
        for pin_flag in ("--index-url", "--default-index"):
            with mock.patch.dict(os.environ, {"UV_TORCH_BACKEND": "cpu"}):
                cmd = self._call(("torch", pin_flag, "https://download.pytorch.org/whl/cu128"))
            assert not any(
                a.startswith("--torch-backend") for a in cmd
            ), f"{pin_flag} command must not carry --torch-backend, got: {cmd}"


class TestUvSafePath:
    """_uv_safe_path hands uv a space-free `-c`/`-r` path (issue #6503)."""

    def test_passthrough_when_no_space(self):
        """A path without a space is returned unchanged on every platform."""
        p = "/tmp/plain/constraints.txt"
        assert ips._uv_safe_path(p) == p

    @pytest.mark.skipif(ips.IS_WINDOWS, reason = "POSIX temp-copy fallback")
    def test_posix_space_path_preserves_relative_requirements(self, tmp_path):
        src = tmp_path / "Open Source" / "constraints.txt"
        src.parent.mkdir(parents = True)
        src.write_text("-r child.txt\n")
        (src.parent / "child.txt").write_text("torch>=2.6\n")

        out = ips._uv_safe_path(str(src))

        assert " " not in out, f"uv-safe path still has a space: {out!r}"
        assert out != str(src)
        assert Path(out).read_text() == "-r child.txt\n"
        assert (Path(out).parent / "child.txt").read_text() == "torch>=2.6\n"

    @pytest.mark.skipif(ips.IS_WINDOWS, reason = "POSIX temp-copy fallback")
    def test_posix_missing_file_falls_back_to_original(self):
        """No file to copy -> return the original path rather than raise."""
        p = "/nonexistent dir/constraints.txt"
        assert ips._uv_safe_path(p) == p


class TestAmdMpsStudioSetup:
    @pytest.mark.parametrize(
        "intel, no_torch, installed, probe_code, expected",
        [
            (True, False, "2.15.0", 0, True),
            (True, False, "2.14.1", 0, True),
            (True, False, "2.2.2", 1, False),
            (True, False, None, 1, False),
            (True, True, "2.15.0", 0, False),
            (False, False, "2.15.0", 0, False),
        ],
    )
    def test_only_patched_intel_torch_opts_in(
        self, monkeypatch, intel, no_torch, installed, probe_code, expected
    ):
        monkeypatch.setattr(ips, "IS_MAC_INTEL", intel)
        monkeypatch.setattr(ips, "NO_TORCH", no_torch)
        monkeypatch.setattr(ips, "_resident_torch_release", lambda: installed)
        with mock.patch.object(ips.subprocess, "run") as probe:
            probe.return_value.returncode = probe_code
            assert ips._has_amd_mps_torch() is expected
        if intel and not no_torch and installed:
            argv = probe.call_args.args[0]
            assert argv[:3] == [sys.executable, "-IB", "-c"]
            assert '"matmul"' in argv[3]
            assert probe.call_args.kwargs["timeout"] == 15
        else:
            probe.assert_not_called()

    def test_pass_combines_exclusions_and_cleans_up_on_failure(self, monkeypatch):
        operator_excludes = "/tmp/operator-excludes.txt"
        monkeypatch.setenv("UV_EXCLUDE", operator_excludes)
        monkeypatch.setattr(ips, "_has_amd_mps_torch", lambda: True)

        with pytest.raises(RuntimeError), ips._preserve_amd_mps_torch():
            setup_excludes = Path(ips._AMD_MPS_EXCLUDES_PATH)
            cmd = ips._build_uv_cmd(("timm",))
            files = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--excludes"]
            assert files == [operator_excludes, str(setup_excludes)]
            assert setup_excludes.read_text().splitlines() == [
                "torch",
                "torchvision",
                "torchaudio",
                "bitsandbytes",
            ]
            raise RuntimeError("setup failed")
        assert not setup_excludes.exists()
        assert "--excludes" not in ips._build_uv_cmd(("timm",))
        assert os.environ["UV_EXCLUDE"] == operator_excludes

    @pytest.mark.parametrize("active, no_torch", [(True, False), (False, True), (False, False)])
    def test_optional_roots_follow_install_mode(self, tmp_path, monkeypatch, active, no_torch):
        monkeypatch.setattr(
            ips, "_AMD_MPS_EXCLUDES_PATH", "/tmp/setup-excludes.txt" if active else None
        )
        monkeypatch.setattr(ips, "NO_TORCH", no_torch)
        monkeypatch.setattr(ips, "IS_WINDOWS", False)
        monkeypatch.setattr(ips, "PLATFORM_LACKS_TORCHCODEC_WHEEL", True)
        monkeypatch.setattr(ips, "_wheelhouse_hosts", lambda name: False)
        monkeypatch.setattr(ips, "_is_win_arm64_interpreter", lambda: False)
        roots = {
            "extras.txt": ["timm", "openai-whisper", "librosa", "torch-stoi", "soundfile"],
            "extras-no-deps.txt": ["torch-c-dlpack-ext", "torchcodec", "spandrel"],
        }
        if active:
            expected = [["timm", "soundfile"], ["spandrel"]]
        elif no_torch:
            expected = [["soundfile"], ["spandrel"]]
        else:
            expected = [roots["extras.txt"], ["torch-c-dlpack-ext", "spandrel"]]
        for (filename, names), kept in zip(roots.items(), expected):
            req = tmp_path / filename
            req.write_text("".join(f"{name}==1\n" for name in names))
            effective, _ = ips._effective_requirements(req)
            assert [line.split("==")[0] for line in effective.read_text().splitlines()] == kept

    @pytest.mark.parametrize("use_uv", [True, False])
    def test_uv_is_required_for_dependency_resolution(self, monkeypatch, use_uv):
        monkeypatch.setattr(ips, "_AMD_MPS_EXCLUDES_PATH", "/tmp/setup-excludes.txt")
        monkeypatch.setattr(ips, "USE_UV", use_uv)
        monkeypatch.setattr(ips, "_count_install_action", lambda: None)
        assert not ips.pip_install_try("extras", "timm", force_pip = True, constrain = False)
        with (
            mock.patch.object(ips, "run") as pip_run,
            mock.patch.object(ips.subprocess, "run") as uv_run,
            pytest.raises(SystemExit) as failed,
        ):
            uv_run.return_value = subprocess.CompletedProcess([], 2, b"resolver failed")
            ips._pip_install_once("extras", "timm", constrain = False)
        pip_run.assert_not_called()
        assert uv_run.call_count == int(use_uv)
        if use_uv:
            assert "--excludes" in uv_run.call_args.args[0]
        assert failed.value.code == (2 if use_uv else 1)


class TestUvSafePathHardening:
    """Edge cases for uv_safe_path + the UV_OVERRIDE channel (issue #6503)."""

    @pytest.mark.skipif(ips.IS_WINDOWS, reason = "POSIX temp-copy fallback")
    def test_tmpdir_with_space_falls_back(self, tmp_path, monkeypatch):
        """A space in the temp root itself -> fall back to the original path."""
        from backend.utils import uv_path_safety as uvps

        spaced = tmp_path / "tmp dir with space"
        spaced.mkdir()
        monkeypatch.setattr(uvps.tempfile, "mkdtemp", lambda *a, **k: str(spaced))
        src = tmp_path / "Open Source" / "constraints.txt"
        src.parent.mkdir(parents = True)
        src.write_text("idna\n")
        assert uvps.uv_safe_path(str(src)) == str(src)

    @pytest.mark.skipif(ips.IS_WINDOWS, reason = "POSIX temp-copy fallback")
    def test_alias_failure_falls_back_to_a_copy(self, tmp_path, monkeypatch):
        """A symlink failure must still hand uv a space-free path, and not orphan the dir."""
        from backend.utils import uv_path_safety as uvps

        src = tmp_path / "Open Source" / "constraints.txt"
        src.parent.mkdir(parents = True)
        src.write_text("idna\n")

        def boom(*a, **k):
            raise OSError("boom")

        monkeypatch.setattr(uvps.os, "symlink", boom)
        out = uvps.uv_safe_path(str(src))

        assert " " not in out
        assert Path(out).read_text() == "idna\n"
        assert str(Path(out).parent) in uvps._UV_SAFE_PATH_TMPDIRS

    @pytest.mark.skipif(ips.IS_WINDOWS, reason = "POSIX temp-copy fallback")
    def test_cleanup_removes_and_clears_registry(self, tmp_path):
        """The atexit-registered cleanup removes the copies and empties the list."""
        from backend.utils import uv_path_safety as uvps

        src = tmp_path / "Open Source" / "constraints.txt"
        src.parent.mkdir(parents = True)
        src.write_text("idna\n")
        out = uvps.uv_safe_path(str(src))
        tmp_dir = Path(out).parents[1]
        assert tmp_dir.is_dir() and str(tmp_dir) in uvps._UV_SAFE_PATH_TMPDIRS

        uvps._cleanup_uv_safe_path_tmpdirs()

        assert not tmp_dir.exists()
        assert uvps._UV_SAFE_PATH_TMPDIRS == []

    @pytest.mark.skipif(ips.IS_WINDOWS, reason = "POSIX temp-copy fallback")
    def test_uv_override_value_is_space_safe(self, tmp_path):
        """The value stored for UV_OVERRIDE must be space-free."""
        from backend.utils import uv_path_safety as uvps

        overrides = tmp_path / "Open Source" / "overrides-darwin-arm64.txt"
        overrides.parent.mkdir(parents = True)
        overrides.write_text("transformers>=4.57.6\n")

        value = uvps.uv_safe_path(overrides)

        assert " " not in value
        assert Path(value).read_text() == "transformers>=4.57.6\n"


class TestUvSafePathWindowsNo8dot3:
    """Windows volumes without 8.3 names (#14487: D:\\Program Files) must still get a space-free path."""

    def _spaced_constraints(self, tmp_path):
        src = tmp_path / "Program Files" / "constraints.txt"
        src.parent.mkdir(parents = True)
        src.write_text("idna<4\n")
        return src

    def test_no_short_name_copies_to_a_space_free_path(self, tmp_path, monkeypatch):
        from backend.utils import uv_path_safety as uvps

        src = self._spaced_constraints(tmp_path)
        monkeypatch.setattr(uvps, "IS_WINDOWS", True)
        monkeypatch.setattr(uvps, "_windows_short_path", lambda s: None, raising = False)
        out = uvps.uv_safe_path(str(src))

        assert " " not in out, f"uv would split this -c path: {out!r}"
        assert Path(out).read_text() == "idna<4\n"
        assert any(out.startswith(d) for d in uvps._UV_SAFE_PATH_TMPDIRS)

    def test_resolving_short_name_is_used_without_a_copy(self, tmp_path, monkeypatch):
        from backend.utils import uv_path_safety as uvps

        src = self._spaced_constraints(tmp_path)
        monkeypatch.setattr(uvps, "IS_WINDOWS", True)
        monkeypatch.setattr(uvps, "_windows_short_path", lambda s: "C:\\PROGRA~1\\constraints.txt")
        before = list(uvps._UV_SAFE_PATH_TMPDIRS)

        assert uvps.uv_safe_path(str(src)) == "C:\\PROGRA~1\\constraints.txt"
        assert uvps._UV_SAFE_PATH_TMPDIRS == before

    def test_spaced_temp_without_short_name_keeps_the_original(self, tmp_path, monkeypatch):
        from backend.utils import uv_path_safety as uvps

        src = self._spaced_constraints(tmp_path)
        spaced_tmp = tmp_path / "First Last" / "Temp"
        spaced_tmp.mkdir(parents = True)
        monkeypatch.setattr(uvps, "IS_WINDOWS", True)
        monkeypatch.setattr(uvps, "_windows_short_path", lambda s: None, raising = False)
        monkeypatch.setattr(uvps.tempfile, "mkdtemp", lambda *a, **k: str(spaced_tmp))

        assert uvps.uv_safe_path(str(src)) == str(src)

    def test_uv_accepts_the_returned_constraint_path(self, tmp_path, monkeypatch):
        """End to end against the real uv. uv < 0.13 cuts a spaced -c path at the space; 0.13 reads it."""
        import shutil
        import subprocess
        import sys

        from backend.utils import uv_path_safety as uvps

        if shutil.which("uv") is None:
            pytest.skip("uv not available")
        src = self._spaced_constraints(tmp_path)
        monkeypatch.setattr(uvps, "IS_WINDOWS", True)
        monkeypatch.setattr(uvps, "_windows_short_path", lambda s: None, raising = False)

        def dry_run(constraint):
            return subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--dry-run",
                    "--offline",
                    "--python",
                    sys.executable,
                    "-c",
                    constraint,
                    "pytest",  # installed wherever this runs, so the offline plan resolves
                ],
                capture_output = True,
                text = True,
            )

        safe = uvps.uv_safe_path(str(src))
        spaced = dry_run(str(src))
        if spaced.returncode != 0:
            assert "File not found" in spaced.stderr, spaced.stderr
            assert str(src).split(" ")[0] in spaced.stderr, spaced.stderr
            if " " in uvps.tempfile.gettempdir():
                pytest.skip("temp dir has a space and no short name: nothing uv < 0.13 can read")
            assert " " not in safe
        accepted = dry_run(safe)
        assert accepted.returncode == 0, accepted.stderr

    @pytest.mark.skipif(not ips.IS_WINDOWS, reason = "real NTFS 8.3 names")
    def test_real_directory_without_a_short_name(self, tmp_path):
        """A real spaced directory whose 8.3 alias was stripped, as on a D: with 8.3 creation off."""
        import subprocess

        from backend.utils import uv_path_safety as uvps

        src = self._spaced_constraints(tmp_path)
        if uvps._windows_short_path(str(src)) is not None:
            # Needs admin (SeRestorePrivilege), which CI runners have.
            subprocess.run(
                ["fsutil", "file", "setshortname", str(src.parent), ""], capture_output = True
            )
        if uvps._windows_short_path(str(src)) is not None:
            pytest.skip("could not remove the 8.3 name on this volume")

        out = uvps.uv_safe_path(str(src))

        assert " " not in out, f"uv would split this -c path: {out!r}"
        assert Path(out).read_text() == "idna<4\n"


class TestPinnedIndexClearsUvEnv:
    """Pinned installs must clear inherited UV_INDEX and UV_EXTRA_INDEX_URL, so the pinned index wins."""

    UV_VARS = ("UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_INDEX", "UV_EXTRA_INDEX_URL")

    def test_pinned_index_url_strips_uv_index_vars(self):
        cmd = [
            "uv",
            "pip",
            "install",
            "--force-reinstall",
            "torch",
            "torchvision",
            "torchaudio",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ]
        with mock.patch.dict(
            os.environ,
            {
                "UV_INDEX": "https://mirror.corp/simple",
                "UV_EXTRA_INDEX_URL": "https://mirror.corp/extra",
                "UV_INDEX_URL": "https://mirror.corp/root",
                "UV_DEFAULT_INDEX": "https://mirror.corp/default",
            },
        ):
            env = ips._install_env_for_cmd(cmd)
        assert env is not None, "a --index-url install must run with a scrubbed env"
        for var in self.UV_VARS:
            assert var not in env, f"{var} must be cleared for a pinned-index install"

    def test_pinned_default_index_strips_uv_index_vars(self):
        # default-index must be gated too, like install.sh and install.ps1 do.
        cmd = ["uv", "pip", "install", "torch", "--default-index", "https://x/cu126"]
        with mock.patch.dict(os.environ, {"UV_INDEX": "https://mirror.corp/simple"}):
            env = ips._install_env_for_cmd(cmd)
        assert env is not None
        assert "UV_INDEX" not in env

    def test_non_pinned_install_keeps_user_mirror(self):
        cmd = ["uv", "pip", "install", "unsloth", "unsloth-zoo"]
        with mock.patch.dict(os.environ, {"UV_INDEX": "https://mirror.corp/simple"}):
            env = ips._install_env_for_cmd(cmd)
        assert env is None, "non-pinned installs must inherit the caller env unchanged"

    def test_scrubbed_env_preserves_other_vars(self):
        cmd = ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
        with mock.patch.dict(
            os.environ,
            {"UV_INDEX": "https://mirror.corp/simple", "PATH_SENTINEL_XYZ": "keepme"},
        ):
            env = ips._install_env_for_cmd(cmd)
        assert env is not None
        assert env.get("PATH_SENTINEL_XYZ") == "keepme", "only uv index vars are removed"

    def test_pinned_cmd_strips_pip_extra_index_url(self):
        """PIP_EXTRA_INDEX_URL is stripped for pinned commands so the pip
        fallback cannot satisfy torch from an inherited extra index."""
        with mock.patch.dict(os.environ, {"PIP_EXTRA_INDEX_URL": "https://mirror/simple"}):
            env = ips._install_env_for_cmd(
                ["pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env is not None and "PIP_EXTRA_INDEX_URL" not in env

    def test_pinned_cmd_strips_uv_torch_backend(self):
        """UV_TORCH_BACKEND is stripped for pinned commands so uv cannot read it
        from the environment and reroute torch off the pinned index."""
        with mock.patch.dict(os.environ, {"UV_TORCH_BACKEND": "cpu"}):
            env = ips._install_env_for_cmd(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env is not None and "UV_TORCH_BACKEND" not in env

    def test_pinned_cmd_disables_uv_config_discovery(self):
        """Found uv.toml/pyproject config outranks the CLI index pin; pinned commands set UV_NO_CONFIG=1."""
        with mock.patch.dict(os.environ, {"UV_CONFIG_FILE": "/etc/uv/uv.toml"}):
            env = ips._install_env_for_cmd(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env is not None
        assert env.get("UV_NO_CONFIG") == "1"
        assert "UV_CONFIG_FILE" not in env

    def test_pinned_cmd_disables_pip_config_files(self):
        """Only devnull reaches a SITE or GLOBAL pip.conf; measured on pip 26.2, naming a real file
        suppresses only the per-user file, so a venv-level no-index still killed the pin."""
        env = ips._install_env_for_cmd(
            ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
        )
        assert env is not None
        assert env.get("PIP_CONFIG_FILE") == os.devnull

    def test_non_pinned_cmd_keeps_uv_config_discovery(self):
        """Non-pinned installs inherit the caller env unchanged, so a user's uv
        configuration still applies to base packages."""
        env = ips._install_env_for_cmd(["uv", "pip", "install", "unsloth"])
        assert env is None


class TestSdistOnlyBuildArgs:
    """Hardened configs must not fail extras; a package-scoped --no-binary exempts only those names."""

    def test_emits_no_binary_for_every_sdist_only_package(self):
        args = ips._sdist_only_build_args(*ips.SDIST_ONLY_PACKAGES)
        for name in ips.SDIST_ONLY_PACKAGES:
            assert ["--no-binary", name] == args[
                args.index(name) - 1 : args.index(name) + 1
            ], f"{name} must be passed as a package-scoped --no-binary, got: {args}"
        assert len(args) == 2 * len(ips.SDIST_ONLY_PACKAGES)

    def test_openai_whisper_is_covered(self):
        """The package named in the issue, and the transitive one behind omegaconf."""
        assert "openai-whisper" in ips.SDIST_ONLY_PACKAGES
        # omegaconf pins antlr4 below the 4.13.2 wheel, so it arrives as an sdist and fails no-build.
        assert "antlr4-python3-runtime" in ips.SDIST_ONLY_PACKAGES

    def test_flags_survive_translation_to_uv(self):
        """uv is the primary path, so the flags must reach _build_uv_cmd intact."""
        cmd = ips._build_uv_cmd(tuple(ips._sdist_only_build_args(*ips.SDIST_ONLY_PACKAGES)))
        for name in ips.SDIST_ONLY_PACKAGES:
            assert name in cmd
        assert cmd.count("--no-binary") == len(ips.SDIST_ONLY_PACKAGES)

    def test_flags_survive_translation_to_pip(self):
        """And the pip FALLBACK must carry them too, for the uv-less/uv-broken case."""
        cmd = ips._build_pip_cmd(tuple(ips._sdist_only_build_args(*ips.SDIST_ONLY_PACKAGES)))
        for name in ips.SDIST_ONLY_PACKAGES:
            assert name in cmd
        assert cmd.count("--no-binary") == len(ips.SDIST_ONLY_PACKAGES)

    @pytest.mark.parametrize(
        "is_macos, version, expected",
        [
            (True, (3, 14, 0), True),
            (True, (3, 13, 12), False),
            (False, (3, 14, 0), False),
            (False, (3, 13, 12), False),
        ],
    )
    def test_mecab_is_exempted_only_where_it_has_no_wheel(self, is_macos, version, expected):
        """MeCab is exempt only on macOS cp314+, where 0.996.5 has no wheel; elsewhere it must stay
        a wheel."""
        with (
            mock.patch.object(ips, "IS_MACOS", is_macos),
            mock.patch.object(sys, "version_info", version),
        ):
            names = ips._extras_sdist_only_packages()
        assert ("MeCab" in names) is expected
        assert set(ips.SDIST_ONLY_PACKAGES) <= set(names)

    def test_the_diffusers_release_is_not_forced_through_a_source_build(self):
        """The pinned release ships wheels, so forcing a source build defeats the pin."""
        pin_lines = (ips.REQ_ROOT / "diffusers-pin.txt").read_text(encoding = "utf-8").splitlines()
        pin_options = [line.split("#", 1)[0].strip() for line in pin_lines]
        assert not any(option.startswith("--no-binary") for option in pin_options)

        tree = ast.parse(Path(ips.__file__).read_text(encoding = "utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "pip_install"):
                continue
            req = next((k for k in node.keywords if k.arg == "req"), None)
            if req is None or "diffusers-pin.txt" not in ast.unparse(req.value):
                continue
            try:
                literal_arguments = [ast.literal_eval(argument) for argument in node.args]
            except (ValueError, TypeError):
                pytest.fail("the diffusers pin options must remain literal and auditable")
            assert all(isinstance(argument, str) for argument in literal_arguments)
            assert not any(argument.startswith("--no-binary") for argument in literal_arguments)
            return
        pytest.fail("no pip_install(req=.../diffusers-pin.txt) call found")

    def test_the_extras_step_actually_passes_them(self):
        """The fix is the extras pip_install call site, which is fatal and must pass the exemptions."""
        tree = ast.parse(Path(ips.__file__).read_text(encoding = "utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "pip_install"):
                continue
            req = next((k for k in node.keywords if k.arg == "req"), None)
            if req is None or "extras.txt" not in ast.unparse(req.value):
                continue
            starred = [ast.unparse(a.value) for a in node.args if isinstance(a, ast.Starred)]
            assert any("_sdist_only_build_args(" in s for s in starred), (
                f"the extras.txt install at line {node.lineno} must splat "
                "_sdist_only_build_args() or a hardened uv.toml fails it again"
            )
            assert any("_extras_sdist_only_packages()" in s for s in starred), (
                "the extras install must use the platform-aware list so the macOS "
                "cp314 MeCab sdist is exempted too"
            )
            return
        pytest.fail("no pip_install(req=.../extras.txt) call found")

    def test_matches_the_ci_nobuild_allowlists(self):
        """Pin the sdist allowlist to CI's clean-machine-assert.sh, or an unaudited package gets
        exempted."""
        repo = Path(ips.__file__).resolve().parents[1]
        shell = (repo / ".github/scripts/clean-machine-assert.sh").read_text(encoding = "utf-8")
        allow = shell[shell.index('_allow="$(printf') :]
        allow = allow[: allow.index("\n")]
        ps1 = (repo / ".github/scripts/assert-nobuild.ps1").read_text(encoding = "utf-8")
        for name in ips.SDIST_ONLY_PACKAGES:
            assert name in allow, f"{name} missing from clean-machine-assert.sh nobuild allowlist"
            assert f"'{name}'" in ps1, f"{name} missing from assert-nobuild.ps1 allowlist"
        # overlay:false releases still need the temporary Diffusers sdist exemption.
        assert "diffusers" in allow
        assert "'diffusers'" in ps1


class TestHardenedPipConfigRelaxation:
    """Shipped requirements are unhashed, so PIP_REQUIRE_HASHES=0 goes in the env to override pip.conf."""

    HOSTILE = {
        "PIP_REQUIRE_HASHES": "1",
        "PIP_ONLY_BINARY": ":all:",
        "UV_NO_BUILD": "1",
        "UV_EXCLUDE_NEWER": "2024-01-01T00:00:00Z",
    }

    def test_uv_commands_are_left_alone(self):
        """uv reads none of the PIP_* vars, and its own no-build is handled by the
        package-scoped --no-binary, so a uv command must still inherit the env
        unchanged -- the mirror contract at test_non_pinned_install_keeps_user_mirror."""
        with mock.patch.dict(os.environ, self.HOSTILE):
            assert ips._install_env_for_cmd(["uv", "pip", "install", "-r", "extras.txt"]) is None

    def test_non_pinned_pip_install_relaxes_hash_mode(self):
        with mock.patch.dict(os.environ, self.HOSTILE):
            env = ips._install_env_for_cmd(["python", "-m", "pip", "install", "-r", "extras.txt"])
        assert env is not None, "the pip fallback must not inherit require-hashes"
        assert env["PIP_REQUIRE_HASHES"] == "0"

    def test_non_pinned_pip_keeps_the_user_mirror_and_binary_policy(self):
        """Only hash mode is relaxed. The mirror stays, and so does only-binary --
        the wheel-less packages are exempted per-package on the command line instead."""
        with mock.patch.dict(
            os.environ,
            dict(self.HOSTILE, PIP_INDEX_URL = "https://mirror.corp/simple"),
        ):
            env = ips._install_env_for_cmd(["python", "-m", "pip", "install", "x"])
        assert env["PIP_INDEX_URL"] == "https://mirror.corp/simple"
        assert env["PIP_ONLY_BINARY"] == ":all:"
        assert "PIP_CONFIG_FILE" not in env, "a non-pinned install must still read pip.conf"
        assert "UV_NO_CONFIG" not in env, "a non-pinned install must still read uv.toml"

    def test_non_install_commands_are_untouched(self):
        """run() routes EVERY command through this helper, not just installs."""
        with mock.patch.dict(os.environ, self.HOSTILE):
            assert ips._install_env_for_cmd(["python", "-m", "pip", "--version"]) is None
            assert ips._install_env_for_cmd(["python", "-m", "ensurepip", "--upgrade"]) is None

    def test_pinned_cmd_clears_hash_mode_only(self):
        """Only hash enforcement is cleared, since unhashed requirements cannot satisfy it; other
        hardening such as only-binary stays, or a compromised mirror could run a source build."""
        with mock.patch.dict(os.environ, self.HOSTILE):
            env = ips._install_env_for_cmd(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env is not None
        for name in ("PIP_REQUIRE_HASHES", "UV_REQUIRE_HASHES"):
            assert name not in env, f"{name} cannot be satisfied by an unhashed pin"
        assert env["PIP_ONLY_BINARY"] == ":all:"
        assert env["UV_NO_BUILD"] == "1"
        assert env["UV_NO_CONFIG"] == "1"

    def test_pinned_cmd_clears_an_upload_cutoff_uv_alone_would_honour(self):
        """Only uv reads it, and pip_install falls back to pip whenever uv fails, so
        honouring it on the uv leg alone lets the fallback install past the cutoff."""
        with mock.patch.dict(os.environ, self.HOSTILE):
            env = ips._install_env_for_cmd(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert "UV_EXCLUDE_NEWER" not in env

    def test_pinned_cmd_clears_forced_source_builds(self):
        """Dropping it is hardening: it would force torch to be BUILT from an sdist the
        pinned index does not serve."""
        with mock.patch.dict(os.environ, {"PIP_NO_BINARY": ":all:", "UV_NO_BINARY": ":all:"}):
            env = ips._install_env_for_cmd(
                ["python", "-m", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env is not None
        assert "PIP_NO_BINARY" not in env and "UV_NO_BINARY" not in env

    LISTING = (
        "global.index-url='https://mirror/simple'\n"
        "global.extra-index-url='https://other/simple'\n"
        "global.no-index='true'\n"
        "global.no-binary=':all:'\n"
        "global.require-hashes='true'\n"
        "install.only-binary=':all:'\n"
        "global.cert='/etc/ssl/corp.pem'\n"
        "global.proxy='http://proxy.corp:3128'\n"
        "global.trusted-host='a.corp\\nb.corp'\n"
        "list.format='columns'\n"
        ":env:.no-binary=':all:'\n"
    )

    def _overrides(
        self,
        listing = None,
        subcommand = "install",
    ):
        return ips._parse_pinned_pip_config(
            (self.LISTING if listing is None else listing).encode(), subcommand
        )

    def test_devnull_gives_the_operators_policy_and_transport_back(self):
        """only-binary is the security half; cert / proxy / trusted-host are the half
        that makes a private index reachable, which devnull alone used to drop."""
        overrides = self._overrides()
        assert overrides["PIP_ONLY_BINARY"] == ":all:"
        assert overrides["PIP_CERT"] == "/etc/ssl/corp.pem"
        assert overrides["PIP_PROXY"] == "http://proxy.corp:3128"
        assert overrides["PIP_TRUSTED_HOST"] == "a.corp b.corp"

    def test_the_pin_and_the_unsatisfiable_policy_never_come_back(self):
        """The pin replaces the source keys, no-binary would force a source build, and
        require-hashes cannot be met. None may come back."""
        overrides = self._overrides()
        for name in (
            "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL",
            "PIP_NO_INDEX",
            "PIP_NO_BINARY",
            "PIP_REQUIRE_HASHES",
        ):
            assert name not in overrides, f"{name} must not survive the pinned scrub"

    def test_options_from_unrelated_sections_are_not_translated(self):
        """`list.format` becoming PIP_FORMAT would apply it to install."""
        assert "PIP_FORMAT" not in self._overrides()

    def test_env_entries_are_skipped(self):
        """The child already inherits them, and re-asserting would undo the scrub."""
        assert "PIP_NO_BINARY" not in self._overrides()

    @pytest.mark.reads_real_pip_config
    @pytest.mark.parametrize(
        "outcome",
        [
            mock.Mock(returncode = 1, stdout = b""),
            mock.Mock(returncode = 0, stdout = None),
            OSError("no pip"),
            subprocess.TimeoutExpired("pip", 60),
        ],
    )
    def test_a_pip_that_cannot_answer_changes_nothing(self, outcome):
        """On the path to every pinned install, so anything but a clean listing has to
        degrade to no overrides."""
        kwargs = (
            {"side_effect": outcome}
            if isinstance(outcome, Exception)
            else {"return_value": outcome}
        )
        with mock.patch.object(ips.subprocess, "run", **kwargs):
            assert ips._pinned_pip_config_overrides() == {}

    @pytest.mark.reads_real_pip_config
    def test_only_a_successful_read_is_cached(self):
        """A transient miss must not cost the operator their cert and proxy for the rest
        of the run."""
        listing = b"global.cert='/etc/ssl/corp.pem'\n"
        with mock.patch.object(ips.subprocess, "run", side_effect = OSError("wedged")):
            assert ips._pinned_pip_config_overrides() == {}
        with mock.patch.object(ips.subprocess, "run") as run:
            run.return_value = mock.Mock(returncode = 0, stdout = listing)
            assert ips._pinned_pip_config_overrides() == {"PIP_CERT": "/etc/ssl/corp.pem"}
            assert run.call_count == 1
        with mock.patch.object(ips.subprocess, "run") as run:
            assert ips._pinned_pip_config_overrides() == {"PIP_CERT": "/etc/ssl/corp.pem"}
            assert run.call_count == 0

    def test_garbage_in_the_listing_is_ignored_not_fatal(self):
        for listing in (
            b"",
            b"not a config listing\n",
            b"global.cert\n",
            b"=\n",
            b"global.cert=<unparseable>\n",
            b"\xff\xfe binary \x00\n",
        ):
            assert ips._parse_pinned_pip_config(listing) == {}

    def test_a_command_section_beats_global_for_a_scalar(self):
        """pip's own precedence for a single-valued option, resolved by position, not by
        the order the listing prints the two lines in."""
        for listing in (
            b"global.timeout='30'\ninstall.timeout='9'\n",
            b"install.timeout='9'\nglobal.timeout='30'\n",
        ):
            assert ips._parse_pinned_pip_config(listing)["PIP_TIMEOUT"] == "9"

    def test_the_section_read_is_the_one_pip_would_apply(self):
        """A PIP_ variable is command-wide, so each pip command must read its own [section] of pip.conf."""
        listing = (
            b"global.timeout='30'\ninstall.only-binary=':all:'\n"
            b"install.timeout='9'\ndownload.timeout='5'\ndownload.cert='/etc/dl.pem'\n"
        )
        for_install = ips._parse_pinned_pip_config(listing, "install")
        assert for_install["PIP_TIMEOUT"] == "9" and for_install["PIP_ONLY_BINARY"] == ":all:"
        assert "PIP_CERT" not in for_install
        for_download = ips._parse_pinned_pip_config(listing, "download")
        assert for_download["PIP_TIMEOUT"] == "5" and for_download["PIP_CERT"] == "/etc/dl.pem"
        assert "PIP_ONLY_BINARY" not in for_download, "an install-only policy is not a download one"
        assert "PIP_FORMAT" not in ips._parse_pinned_pip_config(
            b"list.format='columns'\n", "install"
        )

    @pytest.mark.parametrize(
        "cmd, expected",
        [
            (["python", "-m", "pip", "install", "x", "--index-url", "u"], "install"),
            (["python", "-m", "pip", "download", "x", "--index-url", "u"], "download"),
            (["python", "-m", "pip", "wheel", "x", "--index-url", "u"], "wheel"),
            (["uv", "pip", "install", "x", "--index-url", "u"], "install"),
            (["python", "-m", "pip", "uninstall", "-y", "x"], "install"),
        ],
    )
    def test_the_subcommand_drives_which_section_is_read(self, cmd, expected):
        assert ips._pip_subcommand_of(cmd) == expected

    @pytest.mark.reads_real_pip_config
    def test_the_xpu_download_gets_the_download_section(self):
        """_ensure_xpu_triton's pinned fetch is a `pip download`, so a corporate
        `[download] cert` must reach it rather than an `[install]` one.

        PIP_CERT is cleared first: the caller's environment legitimately wins over the
        re-assertion, so a host that exports one would otherwise make this assert on the
        ambient value and pass or fail for reasons that have nothing to do with sections.
        """
        listing = b"download.cert='/etc/dl.pem'\ninstall.cert='/etc/inst.pem'\n"
        env_without_cert = {k: v for k, v in os.environ.items() if k != "PIP_CERT"}
        with (
            mock.patch.object(ips, "_PINNED_PIP_CONFIG_LISTING", listing),
            mock.patch.dict(os.environ, env_without_cert, clear = True),
        ):
            env = ips._install_env_for_cmd(
                ["python", "-m", "pip", "download", "triton", "--index-url", "https://x/xpu"]
            )
        assert env["PIP_CERT"] == "/etc/dl.pem"

    def test_an_empty_inherited_value_is_not_an_override(self):
        ambient = ""
        """pip ignores an EMPTY environment value and falls through to the config file
        (verified with `pip config debug`), which the pinned branch has just switched off
        with devnull. Treating it as set would lose the operator's cert entirely. Only a
        truly empty value: a whitespace one is a value pip would use, not ours to
        second-guess."""
        with (
            mock.patch.object(
                ips, "_pinned_pip_config_overrides", lambda *a, **k: {"PIP_CERT": "/etc/corp.pem"}
            ),
            mock.patch.dict(os.environ, {"PIP_CERT": ambient}),
        ):
            env = ips._install_env_for_cmd(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env["PIP_CERT"] == "/etc/corp.pem"

    def test_a_repeatable_option_accumulates_across_sections(self):
        """pip accumulates [global] and [install] repeatable options; a section value must not drop
        :all:."""
        listing = b"global.only-binary=':all:'\ninstall.only-binary='numpy'\n"
        assert ips._parse_pinned_pip_config(listing, "install")["PIP_ONLY_BINARY"] == ":all:,numpy"
        certs = b"global.cert='/etc/g.pem'\ninstall.cert='/etc/i.pem'\n"
        assert ips._parse_pinned_pip_config(certs, "install")["PIP_CERT"] == "/etc/i.pem"

    def test_a_non_utf8_listing_is_decoded_the_way_the_child_wrote_it(self, monkeypatch):
        """A piped child writes its locale encoding, the ANSI code page on Windows, so decode it
        with that."""
        path = "C:\\Soci\u00e9t\u00e9\\ca.pem"
        listing = f"global.cert={path!r}\n".encode("cp1252")
        monkeypatch.setattr(ips.locale, "getpreferredencoding", lambda *a: "cp1252")
        assert ips._parse_pinned_pip_config(listing) == {"PIP_CERT": path}
        assert (
            ips._decode_pip_output("cert='/etc/caf\u00e9/ca.pem'".encode())
            == "cert='/etc/caf\u00e9/ca.pem'"
        )
        assert ips._parse_pinned_pip_config(b"global.cert=\xff\xfe\x00") == {}

    @pytest.mark.reads_real_pip_config
    def test_a_wedged_pip_costs_the_run_one_budget_not_one_per_command(self, monkeypatch):
        """Failures are not memoised, so a transient miss cannot cost the operator their cert; a
        wedged pip must spend one timeout budget for the whole run, not one per pinned command."""
        attempts = []

        def always_fails(cmd, **kwargs):
            attempts.append(kwargs.get("timeout"))
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

        monkeypatch.setattr(ips.subprocess, "run", always_fails)
        ips._PINNED_PIP_CONFIG_LISTING = None
        ips._PINNED_PIP_CONFIG_ATTEMPTS = 2
        for _ in range(25):
            assert ips._pinned_pip_config_overrides() == {}
        assert len(attempts) == 2, attempts
        assert set(attempts) == {ips._PINNED_PIP_CONFIG_TIMEOUT}
        assert ips._PINNED_PIP_CONFIG_TIMEOUT * 2 <= 60

    @pytest.mark.reads_real_pip_config
    def test_a_cheap_failure_does_not_spend_the_budget(self, monkeypatch):
        """A fresh venv has no pip at first and that answer is instant, so it must not spend the
        timeout budget, or the cert is lost once pip appears."""
        calls = []

        def missing_then_present(cmd, **kwargs):
            calls.append(1)
            if len(calls) < 8:
                raise OSError("no pip yet")
            return subprocess.CompletedProcess(cmd, 0, b"global.cert='/etc/corp/ca.pem'\n")

        monkeypatch.setattr(ips.subprocess, "run", missing_then_present)
        ips._PINNED_PIP_CONFIG_LISTING = None
        ips._PINNED_PIP_CONFIG_ATTEMPTS = 2
        for _ in range(7):
            assert ips._pinned_pip_config_overrides() == {}
        assert ips._pinned_pip_config_overrides() == {"PIP_CERT": "/etc/corp/ca.pem"}

    @pytest.mark.reads_real_pip_config
    def test_the_read_dictates_the_child_encoding(self, monkeypatch):
        """Sniffing cannot recover an undictated encoding, so the child is told one."""
        seen = {}

        def fake_run(cmd, **kwargs):
            seen.update(kwargs.get("env") or {})
            return subprocess.CompletedProcess(cmd, 0, b"")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        ips._PINNED_PIP_CONFIG_LISTING = None
        ips._PINNED_PIP_CONFIG_ATTEMPTS = 2
        ips._pinned_pip_config_overrides()
        assert seen.get("PYTHONIOENCODING") == "utf-8"

    def test_trusted_host_takes_section_precedence_instead(self):
        """trusted-host takes the section value, not an accumulated list, so a dropped host stays
        untrusted."""
        hosts = b"global.trusted-host='global-a.corp'\ninstall.trusted-host='install-b.corp'\n"
        assert (
            ips._parse_pinned_pip_config(hosts, "install")["PIP_TRUSTED_HOST"] == "install-b.corp"
        )
        many = rb"install.trusted-host='a.corp\nb.corp'"
        assert ips._parse_pinned_pip_config(many, "install")["PIP_TRUSTED_HOST"] == "a.corp b.corp"

    def test_a_reset_entry_keeps_its_order(self):
        """pip applies repeatable options in order, and :none: empties the set, so a re-add must survive."""
        listing = (
            b"global.only-binary='probe-sdist,probe-wheel'\n"
            b"install.only-binary=':none:,probe-sdist'\n"
        )
        assert ips._parse_pinned_pip_config(listing, "install")["PIP_ONLY_BINARY"] == (
            "probe-sdist,probe-wheel,:none:,probe-sdist"
        )

    @pytest.mark.parametrize(
        "listing, expected",
        [
            (
                b"global.cert='C:\\Program  Files\\ca.pem'",
                {"PIP_CERT": "C:\\Program  Files\\ca.pem"},
            ),
            (
                b"global.proxy='http://user:pw@proxy.corp:3128'",
                {"PIP_PROXY": "http://user:pw@proxy.corp:3128"},
            ),
            (rb"global.trusted-host='a.corp\nb.corp'", {"PIP_TRUSTED_HOST": "a.corp b.corp"}),
            # Comma separated, not whitespace: PIP_ONLY_BINARY="a,b" refuses both.
            (rb"global.only-binary='numpy\nscipy'", {"PIP_ONLY_BINARY": "numpy,scipy"}),
            (b"global.only-binary=':all:'", {"PIP_ONLY_BINARY": ":all:"}),
        ],
    )
    def test_each_key_is_joined_the_way_pip_reads_it(self, listing, expected):
        assert ips._parse_pinned_pip_config(listing) == expected

    def test_the_callers_own_environment_wins(self):
        """The re-assertion fills gaps; it never overwrites a variable the caller set."""
        with (
            mock.patch.object(
                ips,
                "_pinned_pip_config_overrides",
                lambda *a, **k: {"PIP_CERT": "/etc/ssl/corp.pem"},
            ),
            mock.patch.dict(os.environ, {"PIP_CERT": "/home/me/mine.pem"}),
        ):
            env = ips._install_env_for_cmd(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env["PIP_CERT"] == "/home/me/mine.pem"

    @pytest.mark.parametrize(
        "configured, exported, expected",
        [
            ("numpy", "scipy", "numpy,scipy"),
            (":all:", ":none:", ":all:,:none:"),
            (":none:", ":all:", ":none:,:all:"),
        ],
    )
    def test_only_binary_from_the_environment_adds_to_the_file(
        self, configured, exported, expected
    ):
        """only-binary accumulates: measured on pip 26.2, the file's entries apply first and the
        environment's after them. Letting the variable replace the file lost the file's rule."""
        with (
            mock.patch.object(
                ips,
                "_pinned_pip_config_overrides",
                lambda *a, **k: {"PIP_ONLY_BINARY": configured},
            ),
            mock.patch.dict(os.environ, {"PIP_ONLY_BINARY": exported}),
        ):
            cmd, env = ips._pinned_cmd_and_env(
                ["uv", "pip", "install", "torch", "--index-url", "https://x/cu128"]
            )
        assert env["PIP_ONLY_BINARY"] == expected
        flags = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--only-binary"]
        assert flags == expected.split(",")

    def test_no_uv_env_var_is_invented_for_a_uv_toml_no_build(self):
        """Measured on uv 0.10.7: UV_NO_BUILD / UV_NO_BINARY / UV_ONLY_BINARY are not uv
        environment variables, so nothing here may pretend to carry a uv.toml no-build
        onto a pinned command."""
        src = STACK_SOURCE
        assert (
            "_uv_config_build_policy" not in src
        ), "re-asserting UV_NO_BUILD would promise a guarantee uv does not honour"
        with mock.patch.dict(os.environ, {"UV_EXCLUDE_NEWER": "2024-01-01T00:00:00Z"}):
            assert ips._install_env_for_cmd(["uv", "pip", "install", "-r", "extras.txt"]) is None

    @pytest.mark.parametrize(
        "cmd",
        [
            ["python", "-m", "pip", "uninstall", "-y", "install"],
            ["python", "-m", "pip", "config", "list"],
            [sys.executable, "/opt/tools/install.py", "--download"],
            ["uv", "pip", "install", "-r", "extras.txt"],
        ],
    )
    def test_only_a_real_pip_install_is_relaxed(self, cmd):
        """Keyed on the pip SUBCOMMAND, not on the word appearing anywhere in argv."""
        with mock.patch.dict(os.environ, self.HOSTILE):
            assert ips._install_env_for_cmd(cmd) is None

    def test_the_parent_environment_is_never_mutated(self):
        """The relaxation is a child-env override. Leaking it into os.environ would
        weaken the user's policy for their own later pip commands in this session."""
        with mock.patch.dict(os.environ, self.HOSTILE):
            ips._install_env_for_cmd(["python", "-m", "pip", "install", "x"])
            ips._install_env_for_cmd(["uv", "pip", "install", "x", "--index-url", "https://y"])
            assert os.environ["PIP_REQUIRE_HASHES"] == "1"
            assert os.environ["UV_NO_BUILD"] == "1"

    @pytest.mark.parametrize(
        "cmd, relaxed",
        [
            ([r"C:\Python313\python.exe", "-m", "pip", "install", "x"], True),
            ([r"C:\venv\Scripts\pip.exe", "install", "x"], True),
            ([r"C:\venv\Scripts\pip3.13.exe", "download", "x"], True),
            ([r"C:\Program Files\venv\Scripts\python.exe", "-m", "pip", "wheel", "x"], True),
            (["/venv/bin/pip", "install", "x"], True),
            (["/venv/bin/pip3", "install", "x"], True),
            (["python", "-m", "pip", "-q", "install", "x"], True),
            (["python", "-m", "pip", "--isolated", "install", "x"], True),
            (["python", "-m", "pip", "uninstall", "-y", "install"], False),
            (["python", "-m", "pip", "show", "wheel"], False),
            (["python", "-m", "pip", "check", "install.txt"], False),
            (["python", "/opt/tools/install.py"], False),
            ([r"C:\tools\installer.exe", "--download"], False),
        ],
    )
    def test_the_subcommand_test_reads_every_platform_spelling(self, cmd, relaxed):
        assert ips._is_pip_subcommand(cmd, ("install", "download", "wheel")) is relaxed

    @pytest.mark.parametrize(
        "cmd",
        [[], [""], ["uv"], ["python"], ["python", "-m"], ["python", "-m", "pip"]],
    )
    def test_a_degenerate_command_never_raises(self, cmd):
        """run() routes EVERY command through this, so a non-command must not IndexError."""
        assert ips._install_env_for_cmd(cmd) is None

    def test_the_pip_fallback_receives_the_relaxation(self):
        """End of the real path: uv fails, pip_install falls back through run(), and
        that pip command is the one #8530 died on."""
        seen: dict = {}

        def _fake_run(label, cmd, *a, **kw):
            seen["env"] = ips._install_env_for_cmd(cmd)
            seen["cmd"] = cmd
            return mock.Mock(returncode = 0, stdout = b"")

        with (
            mock.patch.object(ips, "USE_UV", True),
            mock.patch.object(ips, "subprocess") as sp,
            mock.patch.object(ips, "run", _fake_run),
            mock.patch.dict(os.environ, self.HOSTILE),
        ):
            sp.run.return_value = mock.Mock(returncode = 1, stdout = "")
            sp.PIPE, sp.STDOUT = -1, -2
            ips.pip_install("deps", *ips._sdist_only_build_args(*ips.SDIST_ONLY_PACKAGES))

        assert seen["env"]["PIP_REQUIRE_HASHES"] == "0"
        for name in ips.SDIST_ONLY_PACKAGES:
            assert name in seen["cmd"], "the fallback lost the source-build exemptions"


class TestProgressLineNotes:
    """_progress() leaves the cursor mid-line; print a newline before any message between steps."""

    def _render(
        self,
        emit,
        *,
        columns = "100",
        verbose = False,
        color = False,
    ) -> str:
        buf = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"COLUMNS": columns}),
            mock.patch.object(ips, "VERBOSE", verbose),
            # _HAS_COLOR is resolved at import; pin it so FORCE_COLOR or a tty does not skew asserts.
            mock.patch.object(ips, "_HAS_COLOR", color),
            mock.patch.object(ips, "_TOTAL", 14),
            mock.patch.object(ips, "_STEP", 4),
            mock.patch.object(ips, "_PROGRESS_LINE_ACTIVE", False),
            contextlib.redirect_stdout(buf),
        ):
            emit()
        return buf.getvalue()

    def test_note_does_not_glue_onto_the_progress_bar(self):
        msg = "torch 2.11.0+cu130 detected -- installing torchao==0.17.0"
        out = self._render(lambda: (ips._progress("dependency overrides"), ips._note(msg)))
        bar_lines = [ln for ln in out.split("\n") if "5/14" in ln]
        assert len(bar_lines) == 1, f"expected one bar line, got {bar_lines!r}"
        assert msg not in bar_lines[0], f"note glued onto the bar: {bar_lines[0]!r}"
        assert any(ln.strip() == msg for ln in out.split("\n")), out

    def _heartbeat(self, *, tty: bool, beats: int) -> str:
        seen = threading.Event()
        count = [0]
        real_draw, real_note = ips._draw_progress, ips._note

        def counted(real):
            def wrapper(*args, **kwargs):
                real(*args, **kwargs)
                if threading.current_thread().name == "flash-attn-heartbeat":
                    count[0] += 1
                    if count[0] >= beats:
                        seen.set()

            return wrapper

        def emit():
            ips._progress("flash-attn")
            with ips._install_heartbeat("flash-attn"):
                assert seen.wait(10), "the heartbeat never fired"

        with (
            mock.patch.object(ips, "_stdout_is_tty", return_value = tty),
            mock.patch.object(ips, "_HEARTBEAT_TICK_SECONDS", 0.01),
            mock.patch.object(ips, "_HEARTBEAT_NOTE_SECONDS", 0.01),
            mock.patch.object(ips, "_draw_progress", counted(real_draw)),
            mock.patch.object(ips, "_note", counted(real_note)),
        ):
            return self._render(emit)

    def test_captured_install_gets_a_still_installing_note(self):
        out = self._heartbeat(tty = False, beats = 2)
        notes = [ln.strip() for ln in out.split("\n") if "still installing" in ln]
        assert notes[:2] == ["still installing flash-attn (0 min)"] * 2, out
        bar_lines = [ln for ln in out.split("\n") if "5/14" in ln]
        assert all("still installing" not in ln for ln in bar_lines), bar_lines

    def test_terminal_install_redraws_elapsed_time_on_the_bar_line(self):
        out = self._heartbeat(tty = True, beats = 2)
        assert "\n" not in out, "the heartbeat must stay on the bar line"
        frames = out.split("\r")[1:]
        assert all(" 5/14  flash-attn" in frame for frame in frames), frames
        assert "flash-attn 0:00" in frames[1]
        assert frames[-1].rstrip().endswith("flash-attn")
        assert len(frames[-1]) >= max(len(frame) for frame in frames[1:-1])

    def test_note_aligns_under_the_step_value_column(self):
        out = self._render(lambda: (ips._progress("dependency overrides"), ips._note("hello")))
        note_line = next(ln for ln in out.split("\n") if ln.strip() == "hello")
        assert len(note_line) - len(note_line.lstrip()) == ips._INDENT + ips._COL

    def test_note_without_an_active_bar_prints_on_its_own(self):
        out = self._render(lambda: ips._note("standalone"))
        assert out == f"{' ' * (ips._INDENT + ips._COL)}standalone\n"

    def test_step_still_closes_an_active_bar(self):
        """_step() handed its inline line-break logic to _end_progress_line(); it
        must keep breaking out of the bar."""
        out = self._render(
            lambda: (ips._progress("dependency overrides"), ips._step("deps", "installed"))
        )
        bar_lines = [ln for ln in out.split("\n") if "5/14" in ln]
        assert len(bar_lines) == 1 and "installed" not in bar_lines[0], out

    def test_progress_line_state_is_cleared(self):
        """A stale _PROGRESS_LINE_ACTIVE blank-lines the next note instead of
        closing a bar that is no longer open."""

        def emit():
            ips._progress("dependency overrides")
            ips._note("first")
            assert ips._PROGRESS_LINE_ACTIVE is False
            ips._note("second")

        out = self._render(emit)
        assert "\n\n" not in out, out

    def test_uv_fallback_warning_does_not_glue_onto_the_bar(self):
        """Uses a real producer, not _note(): pip_install() warns on the uv fallback while its step
        bar is open; the first fix pass only converted ' message' call sites and missed it."""
        fake = mock.Mock(returncode = 1, stdout = "uv output")
        with (
            mock.patch.object(ips, "USE_UV", True),
            mock.patch.object(ips, "subprocess") as sp,
            mock.patch.object(ips, "run") as fallback,
        ):
            fallback.return_value = mock.Mock(returncode = 0, stdout = b"")
            sp.run.return_value = fake
            sp.PIPE, sp.STDOUT = -1, -2
            out = self._render(
                lambda: (ips._progress("studio deps"), ips.pip_install("Installing studio deps"))
            )
        assert fallback.called, "expected the pip fallback to run"
        bar_lines = [ln for ln in out.split("\n") if "5/14" in ln]
        assert len(bar_lines) == 1, f"expected one bar line, got {bar_lines!r}"
        assert "uv failed" not in bar_lines[0], f"warning glued onto the bar: {bar_lines[0]!r}"

    def test_no_bare_print_calls(self):
        """The line-close lives in _safe_print(), so a direct print() anywhere in
        the module silently reintroduces the glued-line bug."""
        src = Path(ips.__file__).read_text(encoding = "utf-8")
        tree = ast.parse(src)
        allowed = [
            (n.lineno, n.end_lineno)
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_safe_print"
        ]
        offenders = [
            n.func.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "print"
            and not any(lo <= n.func.lineno <= hi for lo, hi in allowed)
        ]
        assert not offenders, (
            f"install_python_stack.py:{offenders} call print() directly; "
            "use _safe_print() or _note() so an open progress bar line is closed first"
        )

    def test_no_direct_stdout_writes(self):
        """Copying _progress()'s sys.stdout.write idiom elsewhere would glue onto
        the bar again while still passing test_no_bare_print_calls."""
        tree = ast.parse(Path(ips.__file__).read_text(encoding = "utf-8"))
        allowed = [
            (n.lineno, n.end_lineno)
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name in {"_draw_progress", "_end_progress_line"}
        ]
        offenders = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            # `write` only: a flush emits nothing and the installer needs one before spawning a child.
            and n.func.attr == "write"
            and isinstance(n.func.value, ast.Attribute)
            and n.func.value.attr == "stdout"
            and not any(lo <= n.lineno <= hi for lo, hi in allowed)
        ]
        assert not offenders, (
            f"install_python_stack.py:{offenders} write to sys.stdout directly; "
            "only _draw_progress()/_end_progress_line() may, everything else uses _safe_print()"
        )

    def test_no_message_starts_with_a_newline(self):
        """_safe_print() closes the bar itself now, so a message literal still
        opening with \\n emits a second newline and a blank line."""
        tree = ast.parse(Path(ips.__file__).read_text(encoding = "utf-8"))

        def leads_with_newline(node) -> bool:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value.startswith("\n")
            if isinstance(node, ast.JoinedStr) and node.values:
                return leads_with_newline(node.values[0])
            return False

        offenders = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in {"_safe_print", "_note"}
            and n.args
            and leads_with_newline(n.args[0])
        ]
        assert not offenders, (
            f"install_python_stack.py:{offenders} start a message with a newline; "
            "_safe_print() already closes the progress bar line, so this blank-lines the output"
        )

    def test_note_wraps_at_the_value_column_on_a_narrow_terminal(self):
        """Wrapping is all that separates _note() from _safe_print(), and no other
        test makes it wrap: every message fits one line at COLUMNS=100."""
        msg = (
            "AMD GPU detected but ROCm PyTorch could not be auto-installed. Manual install "
            "may be required. See: https://unsloth.ai/docs/get-started/install/amd"
        )
        out = self._render(lambda: ips._note(msg), columns = "60")
        lines = [ln for ln in out.split("\n") if ln.strip()]
        assert len(lines) > 1, f"expected the message to wrap, got {out!r}"
        for line in lines:
            assert len(line) - len(line.lstrip()) == ips._INDENT + ips._COL, repr(line)
        assert " ".join(ln.strip() for ln in lines) == msg
        assert any("https://unsloth.ai/docs" in ln for ln in lines), out

    def test_note_falls_back_to_the_flat_indent_in_verbose_mode(self):
        """Verbose prints no bar and no step line, so the value column would indent
        under nothing while neighbouring messages sit at column 3."""
        out = self._render(lambda: ips._note("hello"), verbose = True)
        assert out == "   hello\n", repr(out)

    def test_note_still_aligns_when_colour_is_on(self):
        """The layout must survive a colour terminal, where every line carries ANSI
        codes that occupy no columns."""
        out = self._render(lambda: ips._note("hello"), color = True)
        assert "\033[" in out, "expected ANSI codes with _HAS_COLOR on"
        plain = re.sub(r"\033\[[0-9;]*m", "", out)
        assert plain == f"{' ' * (ips._INDENT + ips._COL)}hello\n", repr(plain)

    def test_safe_print_to_stderr_survives_a_closed_stdout(self):
        """_safe_print() touches stdout on every call now, so stderr-bound manifest
        errors must not die on an unrelated stdout failure."""
        closed = io.StringIO()
        closed.close()
        err = io.StringIO()
        with (
            mock.patch.object(ips, "VERBOSE", False),
            mock.patch.object(ips, "_PROGRESS_LINE_ACTIVE", True),
            mock.patch.object(ips.sys, "stdout", closed),
        ):
            ips._safe_print("error: boom", file = err)
        assert err.getvalue() == "error: boom\n"

    def test_install_entry_clears_a_stale_progress_line(self):
        """_PROGRESS_LINE_ACTIVE outlives an aborted run, and now every _safe_print()
        reads it, so a stale flag newlines the next run."""
        src = Path(ips.__file__).read_text(encoding = "utf-8")
        fn = next(
            n
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.FunctionDef) and n.name == "install_python_stack"
        )
        assert any(
            isinstance(n, ast.Global) and "_PROGRESS_LINE_ACTIVE" in n.names for n in ast.walk(fn)
        ), "install_python_stack() must declare _PROGRESS_LINE_ACTIVE global"
        assert any(
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_PROGRESS_LINE_ACTIVE" for t in n.targets)
            for n in ast.walk(fn)
        ), "install_python_stack() must reset _PROGRESS_LINE_ACTIVE"


class TestBuildPipCmdUpgradeIntent:
    """pip has no --upgrade-package, so uv's flag must be translated; dropping it made updates no-ops."""

    def test_update_path_keeps_the_upgrade_intent(self):
        cmd = ips._build_pip_cmd(
            ("--no-cache-dir", "--upgrade-package", "unsloth", "--upgrade-package", "unsloth-zoo")
        )
        assert "--upgrade" in cmd
        assert "unsloth" in cmd and "unsloth-zoo" in cmd
        assert "--upgrade-package" not in cmd, "pip does not understand the uv flag"

    def test_torch_is_not_dragged_along(self):
        # only-if-needed is load-bearing: eager would re-resolve the existing torch build.
        cmd = ips._build_pip_cmd(("--upgrade-package", "unsloth"))
        assert cmd[cmd.index("--upgrade-strategy") + 1] == "only-if-needed"

    def test_names_already_present_are_not_duplicated(self):
        cmd = ips._build_pip_cmd(("--no-deps", "--upgrade-package", "unsloth", "unsloth"))
        assert cmd.count("unsloth") == 1

    def test_commands_without_the_flag_are_untouched(self):
        cmd = ips._build_pip_cmd(("--no-cache-dir", "somepackage"))
        assert cmd == [sys.executable, "-m", "pip", "install", "--no-cache-dir", "somepackage"]


class TestDamagedCorePayloadRepair:
    """An upgrade of a distribution already at the wanted version installs nothing: uv audits it and
    pip calls it satisfied, both reading metadata a payload quarantine leaves intact."""

    def test_the_uv_command_targets_only_the_named_package(self):
        cmd = ips._build_uv_cmd(
            ("--no-cache-dir", "--no-deps", "--reinstall-package", "x", "--force-reinstall", "x")
        )
        assert "--reinstall-package" in cmd
        # Not --reinstall: that is the whole environment, torch included.
        assert "--reinstall" not in cmd
        assert "--no-deps" in cmd

    def test_a_plain_force_reinstall_still_becomes_uv_reinstall(self):
        assert "--reinstall" in ips._build_uv_cmd(("--force-reinstall", "x"))

    def test_the_pip_fallback_drops_the_uv_only_flag(self):
        cmd = ips._build_pip_cmd(
            ("--no-cache-dir", "--no-deps", "--reinstall-package", "x", "--force-reinstall", "x")
        )
        assert "--reinstall-package" not in cmd
        assert "--force-reinstall" in cmd and "--no-deps" in cmd
        assert cmd.count("x") == 1
        assert "--upgrade" not in cmd

    def test_a_damaged_package_is_reinstalled(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            ips.install_manifest,
            "damaged_payload_files",
            lambda name, **kwargs: ["gone"] if name == "unsloth-zoo" else [],
        )
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda name: ["1.0"])
        monkeypatch.setattr(ips, "pip_install_try", lambda label, *args: calls.append(args))
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        ips._repair_damaged_core_payload(("unsloth", "unsloth-zoo"))
        assert len(calls) == 1
        assert "--reinstall-package" in calls[0] and calls[0][-1] == "unsloth-zoo"

    def test_a_healthy_tree_runs_nothing(self, monkeypatch):
        monkeypatch.setattr(ips.install_manifest, "damaged_payload_files", lambda *a, **k: [])
        monkeypatch.setattr(
            ips, "pip_install_try", lambda *a, **k: pytest.fail("nothing to repair")
        )
        ips._repair_damaged_core_payload(("unsloth", "unsloth-zoo"))

    def test_a_local_checkout_is_left_alone(self, monkeypatch):
        """Its core packages are an editable overlay, not an index install."""
        monkeypatch.setattr(
            ips.install_manifest,
            "damaged_payload_files",
            lambda *a, **k: pytest.fail("a local checkout must not even be scanned"),
        )
        ips._repair_damaged_core_payload(("unsloth",), local_repo = "/src/unsloth")

    def test_a_scan_that_raises_does_not_stop_the_install(self, monkeypatch):
        def boom(*args, **kwargs):
            raise OSError("unreadable")

        monkeypatch.setattr(ips.install_manifest, "damaged_payload_files", boom)
        monkeypatch.setattr(
            ips, "pip_install_try", lambda *a, **k: pytest.fail("nothing was proven damaged")
        )
        ips._repair_damaged_core_payload(("unsloth",))

    def test_a_repair_that_leaves_the_files_missing_fails(self, monkeypatch, capsys):
        """Otherwise the pass that follows audits the intact metadata as
        satisfied and write_manifest records a success nothing rechecks."""
        monkeypatch.setattr(
            ips.install_manifest, "damaged_payload_files", lambda name, **kwargs: ["gone"]
        )
        monkeypatch.setattr(ips, "pip_install_try", lambda label, *args: False)
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        assert ips._repair_damaged_core_payload(("unsloth",)) is False

    def test_a_reinstall_that_restored_the_files_is_a_success(self, monkeypatch):
        """Judged on the tree, not pip's exit code: uv and pip both exit non-zero
        for reasons that have nothing to do with the payload."""
        seen = {"n": 0}

        def scan(name, **kwargs):
            seen["n"] += 1
            return ["gone"] if seen["n"] == 1 else []

        monkeypatch.setattr(ips.install_manifest, "damaged_payload_files", scan)
        # Stubbed so a source checkout without unsloth installed does not fail on the host.
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda name: ["1.0"])
        monkeypatch.setattr(ips, "pip_install_try", lambda label, *args: False)
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        assert ips._repair_damaged_core_payload(("unsloth",)) is True

    def test_an_absent_distribution_is_refused_after_the_core_phase(self, monkeypatch):
        """SKIP_STUDIO_BASE=1 skips the core phase, so only this check catches unsloth-zoo missing."""
        monkeypatch.setattr(ips.install_manifest, "damaged_payload_files", lambda *a, **k: [])
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda name: [])
        monkeypatch.setattr(ips, "_safe_print", lambda *a, **k: None)
        assert ips._repair_damaged_core_payload(("unsloth",), require_present = True) is False
        assert ips._repair_damaged_core_payload(("unsloth",)) is True

    def test_a_present_distribution_passes_the_presence_check(self, monkeypatch):
        monkeypatch.setattr(ips.install_manifest, "damaged_payload_files", lambda *a, **k: [])
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda name: ["1.0"])
        assert ips._repair_damaged_core_payload(("unsloth",), require_present = True) is True

    def test_the_companion_is_only_for_the_default_install(self):
        assert ips._core_package_names("unsloth") == ("unsloth", "unsloth-zoo")
        assert ips._core_package_names("unsloth-nightly") == ("unsloth-nightly",)

    def test_the_default_is_recognised_however_it_is_spelled(self):
        """verify_install canonicalizes, and the two disagreeing meant the deep
        check scanned zoo, forced a pass, and no repair gate would touch it."""
        for spelling in ("Unsloth", "UNSLOTH", "UnSloth"):
            assert ips._core_package_names(spelling)[1:] == ("unsloth-zoo",), spelling
        assert ips._core_package_names("uns_loth") == ("uns_loth",)

    def test_both_repair_sites_use_that_list(self):
        source = inspect.getsource(ips)
        assert (
            source.count("_repair_damaged_core_payload(\n        _core_package_names")
            + source.count("_repair_damaged_core_payload(_core_package_names")
            == 2
        )
        assert "_repair_damaged_core_payload((package_name" not in source

    def test_the_second_site_runs_before_the_manifest_is_written(self):
        source = inspect.getsource(ips)
        gate = source.rindex("_repair_damaged_core_payload(")
        assert gate < source.index("install_manifest.write_manifest(")

    def test_a_reinstall_that_removed_the_distribution_fails(self, monkeypatch):
        """--force-reinstall uninstalls before it installs, and a failure in
        between leaves nothing: an absent distribution has no RECORD, so the
        payload scan alone would call the repair a success."""
        scans = {"n": 0}

        def scan(name, **kwargs):
            scans["n"] += 1
            return ["gone"] if scans["n"] == 1 else []

        monkeypatch.setattr(ips.install_manifest, "damaged_payload_files", scan)
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda name: [])
        monkeypatch.setattr(ips, "pip_install_try", lambda label, *args: True)
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "_safe_print", lambda *a, **k: None)
        assert ips._repair_damaged_core_payload(("unsloth",)) is False

    def test_the_caller_aborts_the_install(self):
        source = inspect.getsource(ips)
        assert "if not _repair_damaged_core_payload(" in source

    def test_the_repair_runs_before_the_core_phase(self):
        """After it, the upgrade would already have audited the damage as fine."""
        source = inspect.getsource(ips)
        repair = source.index("_repair_damaged_core_payload(_core_package_names")
        core = source.index("# 3. Core packages")
        assert repair < core


class TestDuplicateCoreMetadataRepair:
    def test_an_unrewritable_record_stops_the_repair_before_pip_runs(
        self, tmp_path, monkeypatch, capsys
    ):
        """An unrewritable record stops the repair before pip runs; quarantine hid it and lost the
        evidence."""
        malformed = tmp_path / "unsloth-2026.8.12.dist-info"
        malformed.mkdir()
        (malformed / "METADATA").write_bytes(b"\xff\xfe")
        (malformed / "RECORD").write_text("unsloth/gone.py,,\n")

        monkeypatch.setattr(
            ips.install_manifest, "installed_versions", lambda _n: ["", "2026.8.15"]
        )
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [malformed])
        monkeypatch.setattr(ips.install_manifest, "pip_backup_metadata_paths", lambda _n: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "_rewrite_minimal_metadata", lambda *a, **k: False)

        def refuse(*_a, **_k):
            raise AssertionError("nothing may run once a record is unusable")

        monkeypatch.setattr(ips, "_stage_replacement", refuse)
        monkeypatch.setattr(ips, "_run_ok", refuse)
        monkeypatch.setattr(ips, "pip_install_try", refuse)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert "cannot be read or rewritten" in capsys.readouterr().err
        assert malformed.is_dir()
        assert (malformed / "METADATA").read_bytes() == b"\xff\xfe"

    def test_an_unrecorded_stale_record_fails_closed_even_beside_a_good_one(
        self, tmp_path, monkeypatch, capsys
    ):
        """A RECORD-less stale record must fail closed even beside a good one, or its files stay
        importable."""
        unreadable = tmp_path / "unsloth-2026.8.12.dist-info"
        unreadable.mkdir()
        (unreadable / "METADATA").write_bytes(b"\xff\xfe")

        monkeypatch.setattr(
            ips.install_manifest, "installed_versions", lambda _n: ["", "2026.8.15"]
        )
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [unreadable])
        monkeypatch.setattr(ips.install_manifest, "pip_backup_metadata_paths", lambda _n: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)

        def fake_stage(*_args, **_kwargs):
            raise AssertionError("nothing may be staged once a record is unusable")

        monkeypatch.setattr(ips, "_stage_replacement", fake_stage)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert "cannot be read or rewritten" in capsys.readouterr().err
        assert unreadable.is_dir()

    def test_pips_tilde_backup_is_moved_aside_so_the_loop_can_converge(self, tmp_path, monkeypatch):
        """pip's ~ backup keeps Name: unsloth; pip uninstall skips it as invalid, so move it aside."""
        backup = _shared_setup_3(tmp_path)
        # Two records; one with the backup aside; none after uninstall; the reinstalled one.
        probes = iter((["2026.8.12", "2026.8.15"], ["2026.8.15"], [], ["2026.8.15"]))
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _name: [])
        monkeypatch.setattr(
            ips.install_manifest, "pip_backup_metadata_paths", lambda _name: [backup]
        )
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: True)

        def record_run(_label, _cmd):
            assert not backup.exists()
            return True

        monkeypatch.setattr(ips, "_run_ok", record_run)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is True
        assert not backup.exists()

    def test_a_sole_tilde_backup_is_repaired_by_a_fresh_install(self, tmp_path, monkeypatch):
        """A sole ~ backup from a killed pip gets a fresh install; refusing would abort on a fixable
        state."""
        backup = _shared_setup_3(tmp_path)
        probes = iter((["2026.8.12"], [], ["2026.8.15"]))
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _name: [])
        monkeypatch.setattr(
            ips.install_manifest, "pip_backup_metadata_paths", lambda _name: [backup]
        )
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
        installs = []
        monkeypatch.setattr(
            ips, "pip_install_try", lambda label, *a, **k: installs.append(label) or True
        )
        monkeypatch.setattr(
            ips, "_run_ok", lambda *_a: pytest.fail("nothing is left for pip to uninstall")
        )

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is True
        assert len(installs) == 1
        assert not backup.exists()

    def test_every_duplicate_record_is_uninstalled_before_reinstall(self, monkeypatch):
        probes = {
            "unsloth": iter(
                (
                    ["2026.8.12", "2026.8.15"],
                    ["2026.8.15"],
                    [],
                    ["2026.8.15"],
                )
            ),
            "unsloth-zoo": iter((["2026.8.10"],)),
        }
        installs = []
        invalidations = []
        commands = []

        _shared_setup_4(monkeypatch, probes)
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: invalidations.append(True))
        monkeypatch.setattr(
            ips,
            "_run_ok",
            lambda label, cmd: commands.append((label, cmd)) or True,
        )
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
        monkeypatch.setattr(
            ips,
            "pip_install_try",
            lambda label, *args, **kwargs: installs.append((label, args, kwargs)) or True,
        )

        assert ips._repair_duplicate_core_metadata(("unsloth", "unsloth-zoo")) is True
        assert [command for _label, command in commands] == [
            [sys.executable, "-m", "pip", "uninstall", "-y", "unsloth"],
            [sys.executable, "-m", "pip", "uninstall", "-y", "unsloth"],
        ]
        assert len(installs) == 1
        assert installs[0][1] == (
            "--no-cache-dir",
            "--no-deps",
            "--force-reinstall",
            "--no-index",
            "--find-links",
            "/staged",
            "unsloth",
        )
        assert len(invalidations) == 3

    def test_repair_fails_when_uninstall_does_not_remove_a_record(self, monkeypatch, capsys):
        probes = iter(
            (
                ["2026.8.12", "2026.8.15"],
                ["2026.8.12", "2026.8.15"],
            )
        )
        monkeypatch.setattr(
            ips.install_manifest,
            "installed_versions",
            lambda _name: next(probes),
        )
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
        installs = []
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: installs.append((a, k)))

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert installs == []
        assert "could not remove every metadata record" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "duplicate, overlay_args",
        [
            ("unsloth", ("--no-cache-dir", "--no-deps", "-e", "/src/unsloth")),
            (
                "unsloth-zoo",
                (
                    "--no-cache-dir",
                    "--no-deps",
                    "--force-reinstall",
                    "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo",
                ),
            ),
        ],
    )
    def test_local_repair_restores_only_the_source_it_replaced(
        self, monkeypatch, duplicate, overlay_args
    ):
        probes = {
            name: iter((["old", "new"], ["new"], [], ["new"]) if name == duplicate else (["new"],))
            for name in ("unsloth", "unsloth-zoo")
        }
        installs = []

        _shared_setup_4(monkeypatch, probes)
        _shared_setup_1(installs, monkeypatch)

        assert ips._repair_duplicate_core_metadata(
            ("unsloth", "unsloth-zoo"), local_repo = "/src/unsloth"
        )
        assert len(installs) == 1
        assert installs[0][1] == overlay_args
        assert installs[0][2]["constrain"] is False

    def test_install_pass_hands_local_provenance_to_duplicate_repair(self):
        source = inspect.getsource(ips.install_python_stack)
        assert "local_repo=local_repo" in source.replace(" ", "")

    def test_local_repair_reinstalls_a_custom_package_from_its_normal_source(self, monkeypatch):
        probes = iter((["old", "new"], ["new"], [], ["new"]))
        installs = []

        monkeypatch.setattr(
            ips.install_manifest,
            "installed_versions",
            lambda _name: next(probes),
        )
        _shared_setup_1(installs, monkeypatch)

        assert ips._repair_duplicate_core_metadata(("custom-package",), local_repo = "/src/unsloth")
        assert len(installs) == 1
        assert installs[0][1] == (
            "--no-cache-dir",
            "--no-deps",
            "--force-reinstall",
            "--no-index",
            "--find-links",
            "/staged",
            "custom-package",
        )

    def test_ci_repair_restores_only_the_candidate_unsloth_checkout(self, monkeypatch):
        probes = {
            "unsloth": iter((["old", "new"], ["new"], [], ["new"])),
            "unsloth-zoo": iter((["new"],)),
        }
        installs = []

        _shared_setup_4(monkeypatch, probes)
        _shared_setup_1(installs, monkeypatch)

        assert ips._repair_duplicate_core_metadata(
            ("unsloth", "unsloth-zoo"), ci_source_overlay = "/src/candidate"
        )
        assert len(installs) == 1
        assert installs[0][1] == ("--no-cache-dir", "--no-deps", "-e", "/src/candidate")
        assert installs[0][2]["constrain"] is False

    def test_the_repair_runs_again_before_the_manifest_is_written(self):
        """The first repair pass runs before core packages install, so a superseded record left by
        an upgrade would survive it and write_manifest would record a null version."""
        source = inspect.getsource(ips.install_python_stack)
        first = source.index("_repair_duplicate_core_metadata")
        second = source.index("_repair_duplicate_core_metadata", first + 1)
        manifest = source.index("write_manifest(")
        assert first < second < manifest, (
            "the duplicate-metadata repair must run again after the core-package "
            "install and before the manifest is written"
        )

    def test_staging_relaxes_pip_hash_enforcement(self):
        """Staging relaxes PIP_REQUIRE_HASHES, since pip wheel refuses unpinned names under require-
        hashes."""
        env = ips._install_env_for_cmd(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", "/staged", "unsloth"]
        )
        assert env is not None and env.get("PIP_REQUIRE_HASHES") == "0"

    def _uv_only(self, monkeypatch):
        monkeypatch.setattr(ips, "USE_UV", True)
        for var in (
            "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL",
            "PIP_FIND_LINKS",
            "UV_INDEX",
            "UV_EXTRA_INDEX_URL",
            "UV_INDEX_URL",
            "UV_DEFAULT_INDEX",
            "UV_FIND_LINKS",
            "UV_EXCLUDE_NEWER",
            "UV_INDEX_STRATEGY",
            "UV_NO_BINARY",
            "UV_ONLY_BINARY",
            "PIP_NO_BINARY",
            "PIP_ONLY_BINARY",
            "UV_KEYRING_PROVIDER",
            "PIP_KEYRING_PROVIDER",
        ):
            monkeypatch.delenv(var, raising = False)

    UV_COMPILE_OUT = (
        b"# This file was autogenerated by uv via the following command:\n"
        b"#    uv pip compile --no-deps --emit-index-url -\n"
        b"--index-url https://pypi.org/simple\n"
        b"--extra-index-url https://mirror.corp/simple\n"
        b"--find-links /opt/wheels\n"
        b"\n"
        b"unsloth-zoo==2026.8.15\n"
        b"    # from https://mirror.corp/simple\n"
    )

    def _uv_plan(
        self,
        monkeypatch,
        stdout = None,
        returncode = 0,
    ):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if cmd[:3] == ["uv", "pip", "compile"]:
                return types.SimpleNamespace(
                    returncode = returncode,
                    stdout = self.UV_COMPILE_OUT if stdout is None else stdout,
                    stderr = b"",
                )
            return types.SimpleNamespace(returncode = 1, stdout = b"")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        return calls

    def test_the_replacement_is_the_release_and_index_uv_resolved(self, monkeypatch):
        """uv has no wheel subcommand and its index config cannot be rebuilt, so uv's answer is replayed."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        self._uv_plan(monkeypatch)
        requirement, overrides, _options = ips._uv_staging_plan("unsloth_zoo")
        assert requirement == "unsloth-zoo==2026.8.15"
        assert overrides["PIP_INDEX_URL"] == "https://mirror.corp/simple"
        assert overrides["PIP_EXTRA_INDEX_URL"] == ""
        assert overrides["PIP_FIND_LINKS"] == "/opt/wheels"

    def test_the_plan_asks_uv_about_this_interpreter(self, monkeypatch):
        """Markers and ABI tags come from the interpreter being repaired, not from
        whichever one uv would discover on its own."""
        self._uv_only(monkeypatch)
        calls = self._uv_plan(monkeypatch)
        ips._uv_staging_plan("unsloth-zoo")
        cmd = calls[0][0]
        assert cmd[cmd.index("--python") + 1] == sys.executable
        assert calls[0][1]["input"] == b"unsloth-zoo"

    def test_a_falling_index_aborts_the_repair_rather_than_substituting(self, monkeypatch, capsys):
        """uv fails the compile when a higher-priority index is unreachable, as first-index intends;
        a public release must not stand in for a private one just because its mirror is down."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        self._uv_plan(monkeypatch, returncode = 1)
        assert ips._stage_replacement("unsloth-zoo") is None
        assert "cannot be preserved" in capsys.readouterr().err

    def test_offline_uv_leaves_the_install_alone(self, monkeypatch, capsys):
        """UV_OFFLINE forbids network access and pip has no offline mode, so the
        repair would have to break the policy to proceed."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        monkeypatch.setenv("UV_OFFLINE", "1")

        def fake_run(*args, **kwargs):
            raise AssertionError("nothing may run while uv is offline")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        assert ips._stage_replacement("unsloth-zoo") is None
        assert "UV_OFFLINE" in capsys.readouterr().err

    @pytest.mark.parametrize("value", ("", "0", "false"))
    def test_an_unset_or_disabled_offline_flag_is_not_offline(self, monkeypatch, value):
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_OFFLINE", value)
        assert ips._uv_is_offline() is False

    def test_the_plan_is_skipped_when_uv_is_not_the_package_manager(self, monkeypatch):
        """Plain pip already reads its own configuration, so there is nothing to
        translate and no uv to ask."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", False)
        calls = self._uv_plan(monkeypatch)
        assert ips._stage_replacement("unsloth-zoo") is None
        assert all(cmd[:1] != ["uv"] for cmd, _ in calls)
        assert calls[0][0][-1] == "unsloth-zoo"

    @pytest.mark.parametrize(
        "requirement",
        (
            "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo",
            "https://example.invalid/unsloth_zoo-1.0-py3-none-any.whl",
        ),
    )
    def test_a_direct_reference_is_staged_as_written(self, monkeypatch, requirement):
        """Overlay direct references (git URL or checkout) are their own provenance; uv appends the
        resolved commit, so asking it would never match and abort every local duplicate-zoo
        repair."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        calls = self._uv_plan(monkeypatch)
        assert ips._stage_replacement(requirement) is None
        assert all(cmd[:3] != ["uv", "pip", "compile"] for cmd, _ in calls)
        assert calls[0][0][-1] == requirement

    def test_a_local_checkout_is_a_direct_reference(self, tmp_path):
        assert ips._is_direct_reference(str(tmp_path)) is True
        assert ips._is_direct_reference("unsloth-zoo") is False

    def test_replaying_uv_replaces_pips_candidate_sources(self, monkeypatch):
        """Replaying uv's answer replaces pip's sources; inherited PIP_NO_INDEX or extra index can
        swap them."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        for var, value in (
            ("PIP_NO_INDEX", "1"),
            ("PIP_EXTRA_INDEX_URL", "https://elsewhere/simple"),
            ("PIP_FIND_LINKS", "/tmp/stale-wheels"),
        ):
            monkeypatch.setenv(var, value)
        calls = self._uv_plan(monkeypatch)
        assert ips._stage_replacement("unsloth-zoo") is None
        env = calls[-1][1]["env"]
        # Measured on pip 26.2: an empty value reads as unset.
        assert env["PIP_NO_INDEX"] == ""
        assert env["PIP_EXTRA_INDEX_URL"] == ""
        assert env["PIP_FIND_LINKS"] == "/opt/wheels"
        assert env["PIP_INDEX_URL"] == "https://mirror.corp/simple"
        assert env["PIP_CONFIG_FILE"].endswith("pip.conf")
        assert env["PIP_CONFIG_FILE"] != os.devnull

    def test_no_find_links_survives_when_uv_emitted_none(self, monkeypatch):
        self._uv_only(monkeypatch)
        monkeypatch.setenv("PIP_FIND_LINKS", "/tmp/stale-wheels")
        self._uv_plan(monkeypatch, stdout = b"unsloth-zoo==1.0\n    # from https://m/s\n")
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_FIND_LINKS"] == ""

    def test_pip_transport_settings_survive_the_source_replacement(self, tmp_path, monkeypatch):
        """Only the four source keys are removed from pip.conf; proxy, cert and trusted-host must
        survive."""
        listing = (
            b"global.cert='/etc/ssl/corp.pem'\n"
            b"global.proxy='http://proxy.corp:8080'\n"
            b"global.trusted-host='\\na.corp\\nb.corp'\n"
            b"global.index-url='https://bogus/simple'\n"
            b"global.extra-index-url='https://elsewhere/simple'\n"
            b"global.find-links='/tmp/stale'\n"
            b"global.no-index='true'\n"
            b"install.no-binary='numpy'\n"
            b":env:.config-file='/etc/pip.conf'\n"
        )
        monkeypatch.setattr(
            ips.subprocess,
            "run",
            lambda *a, **k: types.SimpleNamespace(returncode = 0, stdout = listing),
        )
        written = Path(ips._pip_config_without_sources(str(tmp_path))).read_text()
        assert "proxy = http://proxy.corp:8080" in written
        assert "cert = /etc/ssl/corp.pem" in written
        assert "trusted-host =\n    a.corp\n    b.corp" in written
        assert "[install]" in written and "no-binary = numpy" in written
        for dropped in ("index-url", "extra-index-url", "find-links", "no-index"):
            assert dropped not in written, f"{dropped} must not survive"
        assert "config-file" not in written

    def test_an_unreadable_pip_config_yields_an_empty_one(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            ips.subprocess,
            "run",
            lambda *a, **k: types.SimpleNamespace(returncode = 1, stdout = b""),
        )
        assert Path(ips._pip_config_without_sources(str(tmp_path))).read_text() == ""

    def test_uv_artifact_policy_is_replayed_from_its_configuration(self, monkeypatch):
        """A no-binary or only-binary rule must be replayed during repair, or the artifact type
        changes: a wheel downloaded under no-binary, or an sdist built under only-binary."""
        self._uv_only(monkeypatch)
        self._uv_plan(
            monkeypatch,
            stdout = b"--only-binary :all:\nunsloth-zoo==1.0\n    # from https://m/s\n",
        )
        _requirement, _overrides, options = ips._uv_staging_plan("unsloth-zoo")
        assert options == ["--only-binary", ":all:"]

    def test_the_env_spelling_of_the_artifact_policy_is_translated(self, monkeypatch):
        """On uv 0.10.7, --emit-build-options surfaces the policy from uv.toml but not the
        UV_ONLY_BINARY spelling, so that half is translated by hand."""
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_ONLY_BINARY", ":all:")
        monkeypatch.delenv("PIP_ONLY_BINARY", raising = False)
        self._uv_plan(monkeypatch)
        _requirement, overrides, options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_ONLY_BINARY"] == ":all:"
        assert options == []

    def test_an_explicit_pip_artifact_policy_is_left_alone(self, monkeypatch):
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_ONLY_BINARY", ":all:")
        monkeypatch.setenv("PIP_ONLY_BINARY", "numpy")
        self._uv_plan(monkeypatch)
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides.get("PIP_ONLY_BINARY") is None

    def test_the_keyring_provider_is_translated(self, monkeypatch):
        """uv's keyring subprocess provider must be passed to pip too, or pip cannot fetch what uv
        resolved."""
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_KEYRING_PROVIDER", "subprocess")
        monkeypatch.delenv("PIP_KEYRING_PROVIDER", raising = False)
        self._uv_plan(monkeypatch)
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_KEYRING_PROVIDER"] == "subprocess"

    def test_an_explicit_pip_keyring_provider_is_left_alone(self, monkeypatch):
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_KEYRING_PROVIDER", "subprocess")
        monkeypatch.setenv("PIP_KEYRING_PROVIDER", "import")
        self._uv_plan(monkeypatch)
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides.get("PIP_KEYRING_PROVIDER") is None

    def test_the_staging_command_carries_the_build_options(self, monkeypatch):
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        calls = self._uv_plan(
            monkeypatch,
            stdout = b"--only-binary :all:\nunsloth-zoo==1.0\n    # from https://m/s\n",
        )
        assert ips._stage_replacement("unsloth-zoo") is None
        cmd = calls[-1][0]
        assert cmd[cmd.index("--only-binary") + 1] == ":all:"

    @pytest.mark.parametrize(
        "stdout",
        [
            # uv 0.10.7 strips userinfo from `# from`; trusting it hands pip an unauthenticated URL.
            pytest.param(
                b"--index-url https://user:secret@private.corp/simple\n"
                b"unsloth-zoo==1.0\n"
                b"    # from https://private.corp/simple\n",
                id = "the_annotated_index_is_recovered_with_its_credentials",
            ),
            pytest.param(
                b"--index-url https://pypi.org/simple\n"
                b"--extra-index-url https://user:secret@private.corp/simple\n"
                b"unsloth-zoo==1.0\n"
                b"    # from https://private.corp/simple\n",
                id = "an_authenticated_extra_index_is_recovered_too",
            ),
            pytest.param(
                b"--index-url https://private.corp/simple\n"
                b"--extra-index-url https://user:secret@private.corp/simple\n"
                b"unsloth-zoo==1.0\n"
                b"    # from https://private.corp/simple\n",
                id = "the_credentialed_form_wins_over_a_bare_duplicate",
            ),
        ],
    )
    def test_duplicate_core_metadata_repair_cases(self, monkeypatch, stdout):
        self._uv_only(monkeypatch)
        self._uv_plan(monkeypatch, stdout = stdout)
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_INDEX_URL"] == "https://user:secret@private.corp/simple"

    @pytest.mark.parametrize(
        "url, bare",
        (
            ("https://u:p@h/simple", "https://h/simple"),
            ("https://h/simple", "https://h/simple"),
            ("https://h/simple?a=b", "https://h/simple?a=b"),
            ("/local/dir", "/local/dir"),
        ),
    )
    def test_userinfo_is_stripped_without_disturbing_the_rest(self, url, bare):
        assert ips._strip_userinfo(url) == bare

    def test_offline_still_stages_a_local_checkout(self, tmp_path, monkeypatch):
        """A --local checkout needs no network, so UV_OFFLINE does not apply to it; refusing would
        leave the conflict in place and fail the update for no reason."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        monkeypatch.setenv("UV_OFFLINE", "1")
        calls = self._uv_plan(monkeypatch)
        assert ips._stage_replacement(str(tmp_path)) is None
        assert calls and all(cmd[:3] != ["uv", "pip", "compile"] for cmd, _ in calls)
        assert calls[-1][0][-1] == str(tmp_path)

    def test_offline_local_staging_never_reaches_the_index(self, tmp_path, monkeypatch):
        """UV_OFFLINE does not reach pip's isolated build, which still fetches the build backend."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        monkeypatch.setenv("UV_OFFLINE", "1")
        calls = self._uv_plan(monkeypatch)
        assert ips._stage_replacement(str(tmp_path)) is None
        cmd, kwargs = calls[-1]
        assert "--no-build-isolation" in cmd
        assert kwargs["env"]["PIP_NO_INDEX"] == "1"

    def test_online_local_staging_keeps_build_isolation(self, tmp_path, monkeypatch):
        """Isolation is how the pinned build requirements are honoured, so it is only
        given up when the alternative is breaking the no-network policy."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        calls = self._uv_plan(monkeypatch)
        assert ips._stage_replacement(str(tmp_path)) is None
        cmd, kwargs = calls[-1]
        assert "--no-build-isolation" not in cmd
        assert kwargs["env"] is None or kwargs["env"].get("PIP_NO_INDEX") != "1"

    def test_offline_still_refuses_a_git_reference(self, monkeypatch, capsys):
        """A git URL is a network fetch however direct the reference is."""
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        monkeypatch.setenv("UV_OFFLINE", "1")

        def fake_run(*args, **kwargs):
            raise AssertionError("nothing may run while uv is offline")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        assert ips._stage_replacement("unsloth-zoo @ git+https://example/x") is None
        assert "UV_OFFLINE" in capsys.readouterr().err

    def test_a_find_links_origin_does_not_displace_the_real_index(self, monkeypatch):
        """A flat-source file:// URL goes in PIP_FIND_LINKS, never PIP_INDEX_URL, which sdist builds
        need."""
        self._uv_only(monkeypatch)
        self._uv_plan(
            monkeypatch,
            stdout = (
                b"--index-url https://pypi.org/simple\n"
                b"--find-links /opt/wheels\n"
                b"unsloth-zoo==1.0\n"
                b"    # from file:///opt/wheels\n"
            ),
        )
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_INDEX_URL"] == "https://pypi.org/simple"
        assert overrides["PIP_FIND_LINKS"] == "/opt/wheels"

    def test_a_sole_unreadable_record_is_made_uninstallable(self, tmp_path):
        """A sole unreadable record is rewritten, not quarantined, so pip can uninstall it."""
        record = tmp_path / "realpkg-1.2.3.dist-info"
        record.mkdir()
        (record / "METADATA").write_bytes(b"\xff\xfe")
        (record / "RECORD").write_text("realpkg/__init__.py,,\n")

        assert ips._rewrite_minimal_metadata(str(record), "realpkg") is True

        written = (record / "METADATA").read_text()
        assert "Name: realpkg" in written
        assert "Version: 1.2.3" in written

    def test_a_record_without_a_manifest_fails_closed(self, tmp_path):
        """Without a RECORD, neither pip nor this installer knows which files belong to the package,
        so a replacement would leave files the new release drops behind."""
        record = tmp_path / "realpkg-1.2.3.dist-info"
        record.mkdir()
        (record / "METADATA").write_bytes(b"\xff\xfe")
        assert ips._rewrite_minimal_metadata(str(record), "realpkg") is False

    def test_an_unversioned_directory_fails_closed(self, tmp_path):
        record = tmp_path / "realpkg.dist-info"
        record.mkdir()
        (record / "RECORD").write_text("realpkg/__init__.py,,\n")
        assert ips._rewrite_minimal_metadata(str(record), "realpkg") is False

    def test_a_path_object_is_accepted(self, tmp_path):
        """invalid_metadata_paths() returns Path objects; passing str hid an AttributeError on real
        records."""
        record = tmp_path / "realpkg-1.2.3.dist-info"
        record.mkdir()
        (record / "METADATA").write_bytes(b"\xff\xfe")
        (record / "RECORD").write_text("realpkg/__init__.py,,\n")

        assert ips._rewrite_minimal_metadata(record, "realpkg") is True
        assert "Version: 1.2.3" in (record / "METADATA").read_text()

    def test_an_absent_metadata_is_synthesized_not_quarantined(self, tmp_path):
        """A record with no METADATA is synthesized, not quarantined, since quarantine would drop
        its RECORD."""
        record = tmp_path / "realpkg-1.2.3.dist-info"
        record.mkdir()
        (record / "RECORD").write_text("realpkg/__init__.py,,\n")

        quarantine = ips._QuarantinedMetadata()
        assert quarantine.back_up(record / "METADATA") is True
        assert ips._rewrite_minimal_metadata(record, "realpkg") is True
        assert "Name: realpkg" in (record / "METADATA").read_text()

        # A leftover synthetic record would tell the next run there is nothing to repair.
        quarantine.restore()
        assert not (record / "METADATA").exists()

    def test_the_repair_refuses_when_the_only_record_cannot_be_made_usable(
        self, tmp_path, monkeypatch, capsys
    ):
        record = tmp_path / "unsloth-2026.8.12.dist-info"
        record.mkdir()
        (record / "METADATA").write_bytes(b"\xff\xfe")
        probes = iter(([""], []))
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _n: next(probes))
        monkeypatch.setattr(
            ips.install_manifest, "invalid_metadata_paths", lambda _n: [str(record)]
        )
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)

        def fake_stage(*args, **kwargs):
            raise AssertionError("nothing may be staged before the records are usable")

        monkeypatch.setattr(ips, "_stage_replacement", fake_stage)
        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert "Recreate the environment" in capsys.readouterr().err
        assert record.is_dir()

    HASHED_OUT = (
        b"--index-url https://mirror.corp/simple\n"
        b"unsloth-zoo==2026.8.15 \\\n"
        b"    --hash=sha256:aaaa \\\n"
        b"    --hash=sha256:bbbb\n"
        b"    # from https://mirror.corp/simple\n"
    )

    def test_the_resolved_artifact_is_pinned_by_hash(self, monkeypatch):
        """Neither PIP_CONFIG_FILE nor --isolated stops pip reading a site pip.conf; hashes pin the
        artifact."""
        self._uv_only(monkeypatch)
        self._uv_plan(monkeypatch, stdout = self.HASHED_OUT)
        requirement, _overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert requirement.startswith("unsloth-zoo==2026.8.15 \\\n")
        assert "--hash=sha256:aaaa" in requirement
        assert "--hash=sha256:bbbb" in requirement

    def test_a_hashed_requirement_reaches_pip_as_a_file(self, tmp_path):
        """pip only accepts --hash entries from a requirements file."""
        requirement = "unsloth-zoo==1.0 \\\n    --hash=sha256:aaaa"
        args = ips._requirement_args(requirement, str(tmp_path))
        assert args[0] == "-r"
        assert Path(args[1]).read_text().strip() == requirement
        assert Path(args[1]).parent == tmp_path

    def test_an_unhashed_requirement_is_passed_directly(self, tmp_path):
        assert ips._requirement_args("unsloth-zoo", str(tmp_path)) == ["unsloth-zoo"]
        assert list(tmp_path.iterdir()) == []

    def test_a_flat_source_with_no_index_forbids_the_index(self, monkeypatch):
        """Keep PIP_NO_INDEX set when uv emits no index line, or pip falls back to PyPI for the same
        version."""
        self._uv_only(monkeypatch)
        self._uv_plan(
            monkeypatch,
            stdout = (
                b"--find-links /opt/wheels\n"
                b"unsloth-zoo==1.0\n"
                b"    # from file:///opt/wheels\n"
            ),
        )
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_NO_INDEX"] == "1"
        assert overrides["PIP_FIND_LINKS"] == "/opt/wheels"
        assert "PIP_INDEX_URL" not in overrides

    def test_an_emitted_index_still_clears_no_index(self, monkeypatch):
        self._uv_only(monkeypatch)
        monkeypatch.setenv("PIP_NO_INDEX", "1")
        self._uv_plan(monkeypatch)
        _requirement, overrides, _options = ips._uv_staging_plan("unsloth-zoo")
        assert overrides["PIP_NO_INDEX"] == ""

    def test_every_unreadable_record_with_a_manifest_is_made_uninstallable(
        self, tmp_path, monkeypatch
    ):
        """An unreadable record beside a readable one must be made uninstallable or its files stay
        importable."""
        stale = tmp_path / "unsloth-2026.8.12.dist-info"
        stale.mkdir()
        (stale / "METADATA").write_bytes(b"\xff\xfe")
        (stale / "RECORD").write_text("unsloth/gone.py,,\n")
        probes = iter(
            (["", "2026.8.15"], ["2026.8.12", "2026.8.15"], ["2026.8.15"], [], ["2026.8.15"])
        )
        taken = []

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _n: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [str(stale)])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _n: "/staged")
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: True)
        monkeypatch.setattr(
            ips._QuarantinedMetadata, "take", lambda _self, paths: taken.append(paths) or True
        )

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is True
        assert taken == []
        assert "Name: unsloth" in (stale / "METADATA").read_text()

    def test_a_repaired_package_is_not_rolled_back_by_a_later_failure(self, monkeypatch):
        """Give each package its own quarantine, or a later failure restores a stale record over the
        repair."""
        probes = {
            "unsloth": iter((["", "2026.8.15"], ["2026.8.15"], [], ["2026.8.15"])),
            "unsloth-zoo": iter((["", "2026.8.15"],)),
        }
        events = []

        monkeypatch.setattr(
            ips.install_manifest, "installed_versions", lambda name: next(probes[name])
        )
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: True)
        staged = iter(("/staged", None))
        monkeypatch.setattr(ips, "_stage_replacement", lambda _n: next(staged))
        monkeypatch.setattr(
            ips._QuarantinedMetadata, "discard", lambda _self: events.append("discard")
        )
        monkeypatch.setattr(
            ips._QuarantinedMetadata, "restore", lambda _self: events.append("restore")
        )

        assert ips._repair_duplicate_core_metadata(("unsloth", "unsloth-zoo")) is False
        assert events[0] == "discard"
        assert events[-1] == "restore"

    def test_a_direct_reference_pin_is_recognised(self, monkeypatch):
        """uv emits name @ reference for direct overrides, so the name must be split out, not the
        whole line."""
        self._uv_only(monkeypatch)
        self._uv_plan(
            monkeypatch,
            stdout = (
                b"--index-url https://pypi.org/simple\n"
                b"unsloth-zoo @ file:///src/zoo\n"
                b"    # from https://pypi.org/simple\n"
            ),
        )
        requirement, _overrides, _options = ips._uv_staging_plan("unsloth_zoo")
        assert requirement == "unsloth-zoo @ file:///src/zoo"

    @pytest.mark.parametrize(
        "line, name",
        (
            ("six==1.17.0", "six"),
            ("unsloth-zoo @ git+https://example/x", "unsloth-zoo"),
            ("unsloth_zoo @ file:///src", "unsloth_zoo"),
        ),
    )
    def test_the_name_is_taken_from_either_spelling(self, line, name):
        assert ips._requirement_name(line) == name

    def test_the_original_metadata_comes_back_when_the_repair_fails(self, tmp_path):
        """Back up METADATA before rewriting; if staging fails, one readable record would hide the
        repair."""
        record = _shared_setup_5(tmp_path)
        quarantine = ips._QuarantinedMetadata()

        assert quarantine.back_up(str(record / "METADATA")) is True
        assert ips._rewrite_minimal_metadata(str(record), "unsloth") is True
        assert "Name: unsloth" in (record / "METADATA").read_text()

        quarantine.restore()

        assert (record / "METADATA").read_bytes() == b"\xff\xfe"

    def test_a_committed_rewrite_is_not_undone(self, tmp_path):
        record = _shared_setup_5(tmp_path)
        quarantine = ips._QuarantinedMetadata()
        quarantine.back_up(str(record / "METADATA"))
        ips._rewrite_minimal_metadata(str(record), "unsloth")

        quarantine.discard()
        quarantine.restore()

        assert "Name: unsloth" in (record / "METADATA").read_text()

    def test_an_unbackable_metadata_stops_the_repair(self, tmp_path, monkeypatch, capsys):
        """An unbackable METADATA must stop the repair, which otherwise deletes the stale dist-info."""
        record = _shared_setup_5(tmp_path)

        monkeypatch.setattr(
            ips.install_manifest, "installed_versions", lambda _n: ["", "2026.8.15"]
        )
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [record])
        monkeypatch.setattr(ips.install_manifest, "pip_backup_metadata_paths", lambda _n: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips._QuarantinedMetadata, "back_up", lambda _self, _p: False)

        def refuse(*_a, **_k):
            raise AssertionError("nothing may run once a record is unusable")

        monkeypatch.setattr(ips, "_stage_replacement", refuse)
        monkeypatch.setattr(ips, "_run_ok", refuse)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert "cannot be read or rewritten" in capsys.readouterr().err
        assert (record / "METADATA").read_bytes() == b"\xff\xfe"

    def test_an_unresolvable_name_stages_nothing(self, monkeypatch):
        self._uv_only(monkeypatch)
        monkeypatch.setattr(ips, "USE_UV", True)
        self._uv_plan(monkeypatch, stdout = b"--index-url https://pypi.org/simple\n")
        assert ips._uv_staging_plan("unsloth-zoo") is None

    def test_a_pin_for_another_package_is_not_mistaken_for_this_one(self, monkeypatch):
        self._uv_only(monkeypatch)
        self._uv_plan(monkeypatch, stdout = b"unsloth==2026.8.15\n")
        assert ips._uv_staging_plan("unsloth-zoo") is None

    def test_the_uv_upload_cutoff_reaches_pip(self, monkeypatch):
        """UV_EXCLUDE_NEWER must reach pip as --uploaded-prior-to, or staging can pick an excluded
        release."""
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_EXCLUDE_NEWER", "2026-01-01")
        monkeypatch.setattr(ips, "USE_UV", False)
        monkeypatch.setattr(ips, "_pip_supports_upload_cutoff", lambda: True)
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return types.SimpleNamespace(returncode = 1, stdout = b"")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        assert ips._stage_replacement("unsloth") is None
        assert "--uploaded-prior-to" in captured["cmd"]
        assert captured["cmd"][captured["cmd"].index("--uploaded-prior-to") + 1] == "2026-01-01"

    def test_an_unhonourable_cutoff_leaves_the_install_alone(self, monkeypatch, capsys):
        """--uploaded-prior-to only exists from pip 25.3. Staging a newer wheel
        anyway would silently break the policy, so the repair aborts instead, with
        the duplicate still in place and the package still installed."""
        self._uv_only(monkeypatch)
        monkeypatch.setenv("UV_EXCLUDE_NEWER", "2026-01-01")
        monkeypatch.setattr(ips, "USE_UV", False)
        monkeypatch.setattr(ips, "_pip_supports_upload_cutoff", lambda: False)

        def fake_run(*args, **kwargs):
            raise AssertionError("pip must not run when the cutoff cannot be honoured")

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        assert ips._stage_replacement("unsloth") is None
        assert "UV_EXCLUDE_NEWER" in capsys.readouterr().err

    def test_no_cutoff_argument_without_the_variable(self, monkeypatch):
        self._uv_only(monkeypatch)
        assert ips._uv_upload_cutoff_args() == []

    @pytest.mark.parametrize("label", ("_restore_from_staged", "the repair fallback"))
    def test_the_staged_wheel_is_reinstalled_with_pip_not_uv(self, monkeypatch, label):
        """UV_REQUIRE_HASHES would reject the unpinned name after the uninstall
        loop has already removed every record, leaving the package uninstalled.
        The wheel is already built, so pip is both safe and sufficient."""
        installs = []
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(
            ips,
            "pip_install_try",
            lambda _label, *args, **kwargs: installs.append(kwargs) or True,
        )
        if label == "_restore_from_staged":
            ips._restore_from_staged("unsloth", "/staged", removed_any = True)
        else:
            probes = iter((["old", "new"], ["new"], [], ["new"]))
            monkeypatch.setattr(
                ips.install_manifest, "installed_versions", lambda _name: next(probes)
            )
            monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
            monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
            monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
            assert ips._repair_duplicate_core_metadata(("custom-package",))
        assert len(installs) == 1
        assert installs[0].get("force_pip") is True

    def test_ci_overlay_is_wired_into_duplicate_repair(self):
        source = inspect.getsource(ips.install_python_stack).replace(" ", "")
        assert 'os.environ.get("UNSLOTH_CI_SOURCE_OVERLAY","")' in source
        assert "ci_source_overlay=ci_source_overlay" in source

    def test_the_replacement_is_staged_before_any_record_is_removed(self, monkeypatch):
        """The uninstall loop deletes every record, so the replacement must be staged first;
        otherwise an unreachable index leaves the venv with no unsloth to reinstall."""
        probes = iter((["2026.8.12", "2026.8.15"], ["2026.8.15"], [], ["2026.8.15"]))
        order = []

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(
            ips, "_stage_replacement", lambda _name: order.append("stage") or "/staged"
        )
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: order.append("uninstall") or True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: order.append("install") or True)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is True
        # pip removes one record per uninstall invocation.
        assert order == ["stage", "uninstall", "uninstall", "install"]

    def test_repair_leaves_the_install_alone_when_the_replacement_cannot_be_fetched(
        self, monkeypatch, capsys
    ):
        probes = iter((["2026.8.12", "2026.8.15"],))
        removals = []

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: None)
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: removals.append(a) or True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: True)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert removals == []
        assert "could not fetch a replacement" in capsys.readouterr().err

    def test_a_failed_reinstall_reports_instead_of_exiting(self, monkeypatch, capsys):
        probes = iter((["2026.8.12", "2026.8.15"], ["2026.8.15"], []))

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: False)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert "no longer installed" in capsys.readouterr().err

    def test_a_failed_uninstall_reports_instead_of_exiting(self, monkeypatch, capsys):
        probes = iter((["2026.8.12", "2026.8.15"],))

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: "/staged")
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: False)
        installs = []
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: installs.append(a))

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert installs == []
        assert "could not uninstall" in capsys.readouterr().err

    def test_a_rollback_reinstall_keeps_its_own_metadata(self, monkeypatch, tmp_path, capsys):
        """After restoring from the staged wheel, the finally block must not run
        quarantine.restore() over it."""
        record = tmp_path / "unsloth-2026.8.15.dist-info"
        record.mkdir()
        (record / "METADATA").write_bytes(b"\xff\xfe")
        (record / "RECORD").write_text("unsloth/__init__.py,,\n")

        probes = iter((["2026.8.15", "2026.8.15"], ["2026.8.15", "2026.8.15"], ["2026.8.15"]))
        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _n: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [record])
        monkeypatch.setattr(ips.install_manifest, "pip_backup_metadata_paths", lambda _n: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _n: str(tmp_path / "staged"))

        runs = {"n": 0}

        def uninstall(_label, _cmd):
            runs["n"] += 1
            if runs["n"] == 1:
                shutil.rmtree(record)
                return True
            return False

        monkeypatch.setattr(ips, "_run_ok", uninstall)

        def reinstall(*_a, **_k):
            record.mkdir(exist_ok = True)
            (record / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: unsloth\nVersion: 2026.8.15\n", encoding = "utf-8"
            )
            return True

        monkeypatch.setattr(ips, "pip_install_try", reinstall)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert record.is_dir()
        assert (record / "METADATA").read_text().startswith("Metadata-Version")
        assert "Name: unsloth" in (record / "METADATA").read_text()

    def test_a_quarantined_backup_is_restored_when_staging_fails(self, monkeypatch, tmp_path):
        """A ~ backup moved aside must go back if staging fails, or the venv ends worse than it was
        found."""
        backup = _shared_setup_3(tmp_path)
        probes = iter((["2026.8.12", "2026.8.15"], ["2026.8.15"]))

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _n: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _n: [])
        monkeypatch.setattr(ips.install_manifest, "pip_backup_metadata_paths", lambda _n: [backup])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _n: None)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert backup.is_dir()
        assert "Name: unsloth" in (backup / "METADATA").read_text()

    def test_staging_builds_a_wheel_so_the_offline_install_can_work(self):
        """pip download leaves an sdist for a source-only index, and the following --no-index
        install cannot fetch setuptools for its isolated build, so staging must build a wheel."""
        source = inspect.getsource(ips._stage_replacement).replace(" ", "")
        assert '"wheel",\n"--no-deps",' in source
        assert '"--wheel-dir",\nstaging,' in source
        assert '"download"' not in source
        assert 'glob.glob(os.path.join(staging,"*.whl"))' in source

    def test_a_git_overlay_is_staged_before_the_uninstall_loop(self, monkeypatch):
        """A --local overlay pulls unsloth-zoo from git, a network fetch too; skipping its staging
        meant an unreachable GitHub left the package uninstalled."""
        probes = {"unsloth-zoo": iter((["old", "new"], ["new"], [], ["new"]))}
        order = []

        _shared_setup_2(monkeypatch, probes)
        monkeypatch.setattr(
            ips, "_stage_replacement", lambda spec: order.append(("stage", spec)) or "/staged"
        )
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: order.append(("uninstall",)) or True)
        monkeypatch.setattr(
            ips, "pip_install_try", lambda label, *a, **k: order.append(("install",)) or True
        )

        assert ips._repair_duplicate_core_metadata(("unsloth-zoo",), local_repo = "/src/unsloth")
        assert order[0] == ("stage", "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo")
        assert order[1] == ("uninstall",)

    def test_an_editable_overlay_stages_the_checkout(self, monkeypatch):
        probes = {"unsloth": iter((["old", "new"], ["new"], [], ["new"]))}
        staged_for = []

        _shared_setup_2(monkeypatch, probes)
        monkeypatch.setattr(
            ips, "_stage_replacement", lambda spec: staged_for.append(spec) or "/staged"
        )
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: True)

        assert ips._repair_duplicate_core_metadata(("unsloth",), local_repo = "/src/unsloth")
        assert staged_for == ["/src/unsloth"]

    def test_a_failed_overlay_falls_back_to_the_staged_source(self, monkeypatch):
        probes = {"unsloth-zoo": iter((["old", "new"], ["new"], [], ["new"]))}
        installs = []

        _shared_setup_2(monkeypatch, probes)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _spec: "/staged")
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "_overlay_local_core_package", lambda *a, **k: False)
        monkeypatch.setattr(
            ips, "pip_install_try", lambda label, *a, **k: installs.append(a) or True
        )

        assert ips._repair_duplicate_core_metadata(("unsloth-zoo",), local_repo = "/src/unsloth")
        assert installs and "--find-links" in installs[0]

    def test_a_partial_uninstall_restores_the_payload(self, monkeypatch, capsys):
        """The first uninstall deletes the package tree, so a failure on a later one must restore
        the payload rather than leave a dist-info claiming files that are gone."""
        probes = iter((["a", "b", "c"], ["b", "c"]))
        uninstalls = iter([True, False])
        installs = []

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _name: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _spec: "/staged")
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: next(uninstalls))
        monkeypatch.setattr(
            ips, "pip_install_try", lambda label, *a, **k: installs.append(a) or True
        )

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert installs and "--find-links" in installs[0]
        assert "restored unsloth from the staged replacement" in capsys.readouterr().err

    def test_nothing_is_restored_when_no_record_was_removed(self, monkeypatch):
        probes = iter((["a", "b"],))
        installs = []

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips.install_manifest, "invalid_metadata_paths", lambda _name: [])
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _spec: "/staged")
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: False)
        monkeypatch.setattr(ips, "pip_install_try", lambda label, *a, **k: installs.append(a))

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is False
        assert installs == []

    def test_staging_directories_are_cleaned_up(self, monkeypatch, tmp_path):
        staged = tmp_path / "staged"
        staged.mkdir()
        probes = iter((["2026.8.12", "2026.8.15"], ["2026.8.15"], [], ["2026.8.15"]))

        monkeypatch.setattr(ips.install_manifest, "installed_versions", lambda _name: next(probes))
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips.importlib, "invalidate_caches", lambda: None)
        monkeypatch.setattr(ips, "_stage_replacement", lambda _name: str(staged))
        monkeypatch.setattr(ips, "_run_ok", lambda *a, **k: True)
        monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: True)

        assert ips._repair_duplicate_core_metadata(("unsloth",)) is True
        assert not staged.exists()

    def test_normal_local_overlay_still_applies_both_sources(self, monkeypatch):
        installs = []
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(
            ips,
            "pip_install",
            lambda label, *args, **kwargs: installs.append((label, args, kwargs)),
        )

        ips._overlay_local_core_packages("/src/unsloth")

        assert [call[1] for call in installs] == [
            ("--no-cache-dir", "--no-deps", "-e", "/src/unsloth"),
            (
                "--no-cache-dir",
                "--no-deps",
                "--force-reinstall",
                "unsloth-zoo @ git+https://github.com/unslothai/unsloth-zoo",
            ),
        ]
        assert all(call[2]["constrain"] is False for call in installs)


class TestDesktopBackendVersionConstraint:
    """UNSLOTH_DESKTOP_BACKEND_VERSION floors the unsloth upgrade, lowered only for a lagging index (#14031)."""

    @staticmethod
    def _fake_uv(
        have,
        zoo = None,
        floors = None,
    ):
        """uv pip compile over a fake index (unsloth 2026.10.2..have, unsloth-zoo 2026.10.2..zoo);
        each unsloth requires its own zoo unless floors says otherwise; the zoo floor is enforced
        only when the probe resolves dependencies."""
        from packaging.requirements import Requirement

        def releases(top):
            return [f"2026.10.{n}" for n in range(2, 10) if Version(f"2026.10.{n}") <= Version(top)]

        unsloth = releases(have)
        zoos = releases(zoo or have)
        floor_of = {v: (floors or {}).get(v, v) for v in unsloth}

        def run(
            argv,
            input = None,
            **kwargs,
        ):
            assert argv[:3] == ["uv", "pip", "compile"]
            deps = "--no-deps" not in argv
            out = Path(argv[argv.index("--output-file") + 1])
            reqs = {r.name: r.specifier for r in map(Requirement, input.split())}
            u_ok = [v for v in unsloth if v in reqs.get("unsloth", v)]
            z_ok = [v for v in zoos if v in reqs.get("unsloth-zoo", v)]
            picked = {}
            if "unsloth" in reqs:
                for v in sorted(u_ok, key = Version, reverse = True):
                    fit = [z for z in z_ok if not deps or Version(z) >= Version(floor_of[v])]
                    if fit:
                        picked["unsloth"] = v
                        if deps or "unsloth-zoo" in reqs:
                            picked["unsloth-zoo"] = max(fit, key = Version)
                        break
                else:
                    return subprocess.CompletedProcess(argv, 1)
            elif z_ok:
                picked["unsloth-zoo"] = max(z_ok, key = Version)
            else:
                return subprocess.CompletedProcess(argv, 1)
            out.write_text("".join(f"{k}=={v} \\\n" for k, v in picked.items()), encoding = "utf-8")
            return subprocess.CompletedProcess(argv, 0)

        return run

    def _spec(
        self,
        tmp_path,
        env,
        have = "2026.10.3",
        package = "unsloth",
        zoo = None,
        floors = None,
        full = False,
        no_torch = False,
    ):
        with (
            mock.patch.dict(os.environ, env, clear = True),
            mock.patch.object(ips.sys, "prefix", str(tmp_path)),
            mock.patch.object(ips, "USE_UV", True),
            mock.patch.object(ips, "NO_TORCH", no_torch),
            mock.patch.object(
                ips,
                "_uv_config_index_policy",
                return_value = {
                    "unreadable": False,
                    "no_index": None,
                    "extra_indexes": [],
                    "default_index": None,
                },
            ),
            mock.patch.object(
                ips.subprocess, "run", side_effect = self._fake_uv(have, zoo, floors)
            ) as run,
        ):
            specs = ips._desktop_unsloth_spec(package)
            return (specs if full else specs[0]), run.call_count

    def test_spec_includes_floor_when_env_set(self, tmp_path):
        spec, calls = self._spec(
            tmp_path, {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.8.15"}, full = True
        )
        assert spec == ("unsloth>=2026.8.15", "unsloth-zoo>=2026.10.3")
        assert calls == 1, "an index that has the release answers the one probe"

    def test_spec_bare_when_env_unset(self, tmp_path):
        assert self._spec(tmp_path, {}, full = True)[0] == ("unsloth", "unsloth-zoo")
        assert (
            self._spec(tmp_path, {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6"}, package = "x")[0]
            == "x"
        )

    def test_lagging_index_lowers_floor_and_writes_marker(self, tmp_path):
        env = {
            "UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6",
            "UV_DEFAULT_INDEX": "https://feed.example/simple",
        }
        spec, _ = self._spec(tmp_path, env)
        assert spec == "unsloth==2026.10.3"
        marker = json.loads((tmp_path / ips.FEED_CEILING_MARKER).read_text(encoding = "utf-8"))
        assert marker == {"requested": "2026.10.6", "available": "2026.10.3"}

        # Once the index has the release, the floor stays and the marker goes.
        spec, _ = self._spec(tmp_path, env, have = "2026.10.6")
        assert spec == "unsloth>=2026.10.6"
        assert not (tmp_path / ips.FEED_CEILING_MARKER).exists()

    def test_lowered_unsloth_carries_its_zoo_pin(self, tmp_path):
        env = {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6"}
        assert self._spec(tmp_path, env, full = True)[0] == (
            "unsloth==2026.10.3",
            "unsloth-zoo==2026.10.3",
        )

    def test_zoo_behind_requested_unsloth_lowers_to_resolvable_pair(self, tmp_path):
        # unsloth 2026.10.6 is on the index but its zoo floor is not: the requested floor
        # cannot resolve, the 2026.10.3 pair can.
        env = {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6"}
        spec, _ = self._spec(tmp_path, env, have = "2026.10.6", zoo = "2026.10.3", full = True)
        assert spec == ("unsloth==2026.10.3", "unsloth-zoo==2026.10.3")
        marker = json.loads((tmp_path / ips.FEED_CEILING_MARKER).read_text(encoding = "utf-8"))
        assert marker == {"requested": "2026.10.6", "available": "2026.10.3"}

    def test_unsloth_ahead_of_zoo_with_met_floor_is_untouched(self, tmp_path):
        env = {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6"}
        spec, calls = self._spec(
            tmp_path,
            env,
            have = "2026.10.6",
            zoo = "2026.10.3",
            floors = {"2026.10.6": "2026.10.3"},
            full = True,
        )
        assert spec == ("unsloth>=2026.10.6", "unsloth-zoo>=2026.10.3")
        assert calls == 1
        assert not (tmp_path / ips.FEED_CEILING_MARKER).exists()

    def test_lowered_pair_prefers_newest_unsloth_whose_floor_is_met(self, tmp_path):
        env = {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6"}
        spec, _ = self._spec(
            tmp_path,
            env,
            have = "2026.10.6",
            zoo = "2026.10.3",
            floors = {"2026.10.5": "2026.10.3"},
            full = True,
        )
        assert spec == ("unsloth==2026.10.5", "unsloth-zoo==2026.10.3")

    def test_extra_index_beside_pypi_counts(self, tmp_path):
        # first-index: a lagging UV_INDEX mirror shadows PyPI for the packages it carries.
        env = {
            "UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6",
            "UV_INDEX": "https://feed.example/simple",
        }
        assert self._spec(tmp_path, env)[0] == "unsloth==2026.10.3"
        env = {
            "UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6",
            "UV_EXCLUDE_NEWER_PACKAGE": "unsloth=2026-10-09",
        }
        assert self._spec(tmp_path, env)[0] == "unsloth==2026.10.3"

    def test_zoo_lagging_unsloth_caps_the_backend(self, tmp_path):
        env = {
            "UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6",
            "UV_INDEX": "https://feed.example/simple",
        }
        assert self._spec(tmp_path, env, zoo = "2026.10.2", full = True)[0] == (
            "unsloth==2026.10.2",
            "unsloth-zoo==2026.10.2",
        )

    def test_upload_cutoff_alone_counts(self, tmp_path):
        env = {"UNSLOTH_DESKTOP_BACKEND_VERSION": "2026.10.6", "UV_EXCLUDE_NEWER": "2026-10-09"}
        assert self._spec(tmp_path, env)[0] == "unsloth==2026.10.3"

    def test_core_installs_pass_the_zoo_spec(self):
        src = inspect.getsource(ips)
        assert src.count("unsloth_spec, zoo_spec = _desktop_unsloth_spec(package_name)") == 2
        assert src.count("                unsloth_spec,\n                zoo_spec,\n") == 1
        assert src.count("            unsloth_spec,\n            zoo_spec,\n") == 1


class TestRecordlessDistributionRecovery:
    """pip can't uninstall a .dist-info with no RECORD, and nothing clears that state from a reused venv."""

    _PIP_OUTPUT = (
        b"Attempting uninstall: pydantic-core\n"
        b"  Found existing installation: pydantic-core None\n"
        b"error: uninstall-no-record-file\n"
        b"x Cannot uninstall pydantic-core None\n"
        b"|-> The package's contents are unknown: no RECORD file was found for pydantic-core.\n"
    )

    def _site_packages(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ips.sysconfig, "get_path", lambda name: str(tmp_path))
        return tmp_path

    def _write_dist_info(self, root, name, *, record: bool):
        dist_info = root / name
        dist_info.mkdir()
        (dist_info / "METADATA").write_text("Name: x\n", encoding = "utf-8")
        if record:
            (dist_info / "RECORD").write_text("", encoding = "utf-8")
        return dist_info

    def test_the_named_stub_is_cleared(self, tmp_path, monkeypatch):
        root = self._site_packages(tmp_path, monkeypatch)
        stub = self._write_dist_info(root, "pydantic_core-2.46.5.dist-info", record = False)

        cleared = ips._purge_recordless_distributions(self._PIP_OUTPUT)

        assert cleared == ["pydantic_core-2.46.5.dist-info"]
        assert not stub.exists()

    def test_a_complete_install_of_the_same_name_is_left_alone(self, tmp_path, monkeypatch):
        root = self._site_packages(tmp_path, monkeypatch)
        intact = self._write_dist_info(root, "pydantic_core-2.46.5.dist-info", record = True)

        assert ips._purge_recordless_distributions(self._PIP_OUTPUT) == []
        assert intact.exists()

    def test_other_packages_are_never_touched(self, tmp_path, monkeypatch):
        root = self._site_packages(tmp_path, monkeypatch)
        bystander = self._write_dist_info(root, "fastapi-0.121.0.dist-info", record = False)

        assert ips._purge_recordless_distributions(self._PIP_OUTPUT) == []
        assert bystander.exists()

    def test_an_unrelated_failure_clears_nothing(self, tmp_path, monkeypatch):
        root = self._site_packages(tmp_path, monkeypatch)
        stub = self._write_dist_info(root, "pydantic_core-2.46.5.dist-info", record = False)

        assert ips._purge_recordless_distributions(b"ERROR: could not resolve pydantic-core") == []
        assert stub.exists()

    @pytest.mark.parametrize("output", [None, b"", ""])
    def test_no_output_is_not_a_reason_to_delete(self, output, tmp_path, monkeypatch):
        self._site_packages(tmp_path, monkeypatch)
        assert ips._purge_recordless_distributions(output) == []

    def test_the_name_matches_across_dash_and_underscore_spellings(self, tmp_path, monkeypatch):
        root = self._site_packages(tmp_path, monkeypatch)
        stub = self._write_dist_info(root, "pydantic.core-2.46.5.dist-info", record = False)

        assert ips._purge_recordless_distributions(self._PIP_OUTPUT) == [stub.name]
        assert not stub.exists()

    def test_the_fallback_retries_once_after_clearing(self, tmp_path, monkeypatch):
        """The recovery is only worth anything if pip_install actually re-runs."""
        root = self._site_packages(tmp_path, monkeypatch)
        self._write_dist_info(root, "pydantic_core-2.46.5.dist-info", record = False)
        monkeypatch.setattr(ips, "USE_UV", False)
        monkeypatch.setattr(ips, "CONSTRAINTS", tmp_path / "absent.txt")

        attempts = []

        def fake_run(
            label,
            cmd,
            *,
            quiet = True,
            check = True,
            env = None,
        ):
            attempts.append(cmd)
            failed = len(attempts) == 1
            return types.SimpleNamespace(
                returncode = 1 if failed else 0,
                stdout = self._PIP_OUTPUT if failed else b"",
            )

        monkeypatch.setattr(ips, "run", fake_run)
        ips.pip_install("studio deps", "pydantic-core")

        assert len(attempts) == 2 and attempts[0] == attempts[1]

    def test_a_failure_it_cannot_recover_from_still_exits(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ips.sysconfig, "get_path", lambda name: str(tmp_path))
        monkeypatch.setattr(ips, "USE_UV", False)
        monkeypatch.setattr(ips, "CONSTRAINTS", tmp_path / "absent.txt")

        attempts = []

        def fake_run(
            label,
            cmd,
            *,
            quiet = True,
            check = True,
            env = None,
        ):
            attempts.append(cmd)
            return types.SimpleNamespace(returncode = 1, stdout = b"ERROR: no matching distribution")

        monkeypatch.setattr(ips, "run", fake_run)
        with pytest.raises(SystemExit) as excinfo:
            ips.pip_install("studio deps", "pydantic-core")

        assert excinfo.value.code == 1
        assert len(attempts) == 1, "a failure with nothing to clear must not be retried"


class TestExpectedTorchFlavorResolution:
    """Pins the resolution order of the torch flavor inputs, which decides whether a repair fires."""

    _KEYS = (
        "UNSLOTH_EXPECTED_TORCH_TAG",
        "UNSLOTH_TORCH_INSTALL_INDEX_URL",
        "UNSLOTH_TORCH_INDEX_URL",
        "UNSLOTH_TORCH_INDEX_FAMILY",
    )

    @contextlib.contextmanager
    def _env(self, **values):
        """Set the named vars and REMOVE every other one this resolution reads, so an
        ambient pin on the developer's box cannot change the answer."""
        with mock.patch.dict(os.environ, {k: v for k, v in values.items() if v is not None}):
            for key in self._KEYS:
                if values.get(key) is None:
                    os.environ.pop(key, None)
            yield

    def test_the_handover_tag_wins(self):
        with self._env(UNSLOTH_EXPECTED_TORCH_TAG = "cu124"):
            with mock.patch.object(ips, "_RECORDED_TORCH_TAG", "cu128"):
                assert ips._expected_torch_flavor_tag() == "cu124"

    def test_the_handover_tag_is_normalised(self):
        with self._env(UNSLOTH_EXPECTED_TORCH_TAG = " CU128 "):
            assert ips._expected_torch_flavor_tag() == "cu128"

    def test_the_manifest_answers_next(self):
        with self._env():
            with mock.patch.object(ips, "_RECORDED_TORCH_TAG", "cu128"):
                assert ips._expected_torch_flavor_tag() == "cu128"

    def test_a_resolved_cuda_backend_outranks_a_stale_cpu_record(self):
        """A resolved cuda backend outranks a stale CPU record; the wheel's own tag names its index."""
        with self._env():
            with (
                mock.patch.object(ips, "_TORCH_BACKEND", "cuda"),
                mock.patch.object(ips, "_RECORDED_TORCH_TAG", "cpu"),
                mock.patch.object(
                    ips, "_installed_torch_version_label", return_value = "2.9.1+cu128"
                ),
            ):
                assert ips._expected_torch_flavor_tag() == "cu128"
                with (
                    mock.patch.dict(os.environ, {"UNSLOTH_TORCH_BACKEND_SOURCE": "resolved"}),
                    mock.patch.object(ips, "_RECORDED_TORCH_TAG_PINNED", True),
                ):
                    assert ips._expected_torch_flavor_was_pinned("cu128") is False

    def test_a_resolved_cuda_backend_over_a_cpu_wheel_still_reads_the_manifest(self):
        with self._env():
            with (
                mock.patch.object(ips, "_TORCH_BACKEND", "cuda"),
                mock.patch.object(ips, "_RECORDED_TORCH_TAG", "cu124"),
                mock.patch.object(ips, "_installed_torch_version_label", return_value = "2.11.0+cpu"),
            ):
                assert ips._expected_torch_flavor_tag() == "cu124"

    def test_a_gpuless_host_with_nothing_recorded_says_nothing(self):
        # Inventing CUDA expectations from an absent GPU reinstalls CUDA torch on CPU boxes every update.
        with self._env():
            with (
                mock.patch.object(ips, "_RECORDED_TORCH_TAG", None),
                mock.patch.object(ips, "_has_usable_nvidia_gpu", return_value = False),
            ):
                assert ips._expected_torch_flavor_tag() == ""

    def test_a_pin_answers_without_probing_the_gpu(self):
        with self._env(UNSLOTH_TORCH_INDEX_FAMILY = "cu126"):
            with (
                mock.patch.object(ips, "_RECORDED_TORCH_TAG", None),
                mock.patch.object(ips, "_has_usable_nvidia_gpu") as probe,
            ):
                assert ips._expected_torch_flavor_tag() == "cu126"
            probe.assert_not_called()

    def test_a_cpu_pin_resolves_to_cpu_not_to_the_host_gpu(self):
        with self._env(UNSLOTH_TORCH_INDEX_FAMILY = "cpu"):
            with mock.patch.object(ips, "_RECORDED_TORCH_TAG", None):
                assert ips._expected_torch_flavor_tag() == "cpu"

    def test_the_index_url_is_reused_only_for_its_own_family(self):
        # setup.ps1 passes the /cpu index with a rocm tag on AMD Windows; do not repair from it.
        with self._env(UNSLOTH_TORCH_INSTALL_INDEX_URL = "https://mirror.local/whl/cu124/"):
            assert ips._expected_torch_index_url("cu124") == "https://mirror.local/whl/cu124"
        with self._env(UNSLOTH_TORCH_INSTALL_INDEX_URL = "https://download.pytorch.org/whl/cpu"):
            assert ips._expected_torch_index_url("cu124") == f"{ips._PYTORCH_WHL_BASE}/cu124"

    def test_a_credentialed_index_survives_intact(self):
        # Forward the URL as-is: userinfo and token queries cannot be rebuilt from a leaf.
        url = "https://user:tok@mirror.local/whl/cu128?token=abc"
        with self._env(UNSLOTH_TORCH_INSTALL_INDEX_URL = url):
            assert ips._expected_torch_index_url("cu128") == url

    def test_the_pin_supplies_the_index_when_the_setup_script_did_not(self):
        with self._env(UNSLOTH_TORCH_INDEX_URL = "https://mirror.local/whl/cu126"):
            assert ips._expected_torch_index_url("cu126") == "https://mirror.local/whl/cu126"

    def test_the_default_index_is_the_pytorch_mirror(self):
        with self._env():
            assert ips._expected_torch_index_url("cu124") == f"{ips._PYTORCH_WHL_BASE}/cu124"

    def test_no_index_url_is_ever_persisted_by_the_manifest_write(self):
        # The manifest lives in the venv, so a token in a pinned URL must not reach it.
        source = inspect.getsource(ips.install_python_stack)
        assert "expected_torch_tag = _recordable_torch_flavor_tag(torch_flavor_tag)," in source
        assert "torch_index_url" not in source
        helper = inspect.getsource(ips._recordable_torch_flavor_tag)
        assert "return" in helper and "_explicit_torch_index_url()" not in helper


PYPI_SPARE = "pypi|UV_DEFAULT_INDEX=https://m/simple|PIP_INDEX_URL=https://m/simple"
TORCH_SPARE = "torch|UNSLOTH_PYTORCH_MIRROR=https://m/whl"
UNSYNCED_SPARE = "unsynced|UV_DEFAULT_INDEX=https://pypi.org/simple|UV_INDEX=https://m/simple|UV_INDEX_STRATEGY=unsafe-first-match"
TORCH_WHL = "https://download.pytorch.org/whl"
PYPI_DOWN = b"Failed to fetch: `https://pypi.org/simple/foo/`\n  Caused by: operation timed out\n"
TORCH_DOWN = b"HTTP status server error (503) for url (https://download.pytorch.org/whl/cu128/)\n"
NO_VERSION = b"no version of foo==9\nhint: `foo` was found on https://pypi.org/simple\n"
PIN = ("--index-url", "https://proxy.example/simple")
UV_STALL = (
    b"Failed to download `torch==2.9.1`: Failed to download distribution due to network timeout.\n"
)
OTHER_DOWN = b"error sending request for url (https://repo.example/x/): operation timed out\n"
PIP_RESET_NAMES_NO_HOST = (
    b"connection broken by 'ConnectionResetError(54, 'Connection reset by peer')': /simple/\n"
)


class TestMirrorRetry:
    """A transport failure on a default the installer's probe left alone reruns once through its mirror."""

    @pytest.fixture(autouse = True)
    def _spared(self, monkeypatch):
        monkeypatch.setattr(ips, "_PYTORCH_WHL_BASE", TORCH_WHL)
        monkeypatch.setattr(ips, "_step", lambda *a, **k: None)
        monkeypatch.setattr(ips, "USE_UV", True)
        with mock.patch.dict(os.environ):
            for name in ("UV_DEFAULT_INDEX", "PIP_INDEX_URL", "UNSLOTH_PYTORCH_MIRROR"):
                os.environ.pop(name, None)
            os.environ["_UNSLOTH_MIRROR_SPARE"] = f"{PYPI_SPARE} {TORCH_SPARE}"
            yield

    def _runs(self, monkeypatch, ok, failure):
        runs = []

        def fake_run(cmd, **kwargs):
            runs.append((cmd, dict(kwargs.get("env") or os.environ)))
            passed = ok(*runs[-1])
            output = PIP_RESET_NAMES_NO_HOST if "-m" in cmd else failure
            return subprocess.CompletedProcess(cmd, 0 if passed else 1, b"" if passed else output)

        monkeypatch.setattr(ips.subprocess, "run", fake_run)
        return runs

    @pytest.mark.parametrize("installer", ("pip_install", "pip_install_try"))
    @pytest.mark.parametrize("failure", (PYPI_DOWN, UV_STALL))
    def test_pypi_transport_failure_moves_to_the_mirror(self, monkeypatch, installer, failure):
        on_mirror = lambda cmd, env: env.get("UV_DEFAULT_INDEX") == "https://m/simple"
        runs = self._runs(monkeypatch, on_mirror, failure)
        assert getattr(ips, installer)("deps", "foo", constrain = False) in (None, True)
        assert "UV_DEFAULT_INDEX" not in runs[0][1] and on_mirror(*runs[-1])
        assert os.environ["PIP_INDEX_URL"] == os.environ["UV_DEFAULT_INDEX"] == "https://m/simple"
        assert os.environ["_UNSLOTH_MIRROR_SPARE"] == TORCH_SPARE

    @pytest.mark.parametrize("installer", ("pip_install", "pip_install_try"))
    @pytest.mark.parametrize("mirror", ("https://m/whl", None))
    def test_torch_mirror_is_kept_only_when_it_works(self, monkeypatch, installer, mirror):
        ok = lambda cmd, env: mirror is not None and "https://m/whl/cu128" in cmd
        runs = self._runs(monkeypatch, ok, UV_STALL)
        fails = installer == "pip_install" and mirror is None
        result = None
        with pytest.raises(SystemExit) if fails else contextlib.nullcontext():
            result = getattr(ips, installer)(
                "torch", "--index-url", f"{TORCH_WHL}/cu128", constrain = False
            )
        assert result in (None, mirror is not None)
        assert "https://m/whl/cu128" in runs[-1][0]
        assert os.environ["_UNSLOTH_MIRROR_SPARE"] == PYPI_SPARE
        assert os.environ.get("UNSLOTH_PYTORCH_MIRROR") == mirror
        assert ips._PYTORCH_WHL_BASE == (mirror or TORCH_WHL)

    @pytest.mark.parametrize(
        "failure, pin",
        (
            (NO_VERSION, ()),
            (OTHER_DOWN, ()),
            (TORCH_DOWN, ()),
            (PYPI_DOWN, PIN),
            (UV_STALL, ("x @ https://github.com/x/x/archive/main.zip",)),
        ),
    )
    def test_other_failures_are_not_retried(self, monkeypatch, failure, pin):
        runs = self._runs(monkeypatch, lambda cmd, env: False, failure)
        assert not ips.pip_install_try("x", *pin, "foo", constrain = False)
        assert len(runs) == 1
        assert os.environ["_UNSLOTH_MIRROR_SPARE"] == f"{PYPI_SPARE} {TORCH_SPARE}"

    @pytest.mark.parametrize("pin, kept", (((), True), (PIN, False), (("--no-index",), False)))
    def test_a_release_the_mirror_lacks_reruns_with_pypi(self, monkeypatch, pin, kept):
        spare = os.environ["_UNSLOTH_MIRROR_SPARE"] = f"{TORCH_SPARE} {UNSYNCED_SPARE}"
        os.environ["UV_DEFAULT_INDEX"] = mirror = "https://m/simple"
        self._runs(monkeypatch, lambda cmd, env: env.get("UV_INDEX") == mirror, NO_VERSION)
        assert ips.pip_install_try("x", *pin, "foo", constrain = False) is kept
        assert os.environ["UV_DEFAULT_INDEX"] == ("https://pypi.org/simple" if kept else mirror)
        assert os.environ["_UNSLOTH_MIRROR_SPARE"] == (TORCH_SPARE if kept else spare)
