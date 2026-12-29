# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

STUDIO_DIR = Path(__file__).resolve().parents[2] / "studio"
sys.path.insert(0, str(STUDIO_DIR))

import install_python_stack as ips

REQ_ROOT = Path(__file__).resolve().parents[2] / "studio" / "backend" / "requirements"
EXTRAS_TXT = REQ_ROOT / "extras.txt"
EXTRAS_NO_DEPS_TXT = REQ_ROOT / "extras-no-deps.txt"
OVERRIDES_TXT = REQ_ROOT / "overrides.txt"
TRITON_KERNELS_TXT = REQ_ROOT / "triton-kernels.txt"


class TestFilterRequirements:
    def _write_req(self, tmp_path: Path, content: str) -> Path:
        req = tmp_path / "requirements.txt"
        req.write_text(textwrap.dedent(content), encoding = "utf-8")
        return req

    def test_filters_no_torch_packages(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            torchaudio==0.1
            timm>=1.0
            numpy
            torchcodec>=0.1
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == ["numpy"], f"Expected only numpy, got: {non_blank}"

    def test_empty_file(self, tmp_path):
        req = self._write_req(tmp_path, "")
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        content = Path(result).read_text(encoding = "utf-8")
        assert content.strip() == ""

    def test_comments_preserved(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            # torchaudio is needed for audio
            numpy
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert len(non_blank) == 2
        assert non_blank[0].startswith("#")
        assert non_blank[1] == "numpy"

    def test_version_specifiers_filtered(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            torchaudio>=0.1.0
            timm==1.2.3
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == [], f"Expected empty, got: {non_blank}"

    def test_prefix_match_catches_extensions(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            torchaudio-extra
            numpy
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == ["numpy"]

    def test_mixed_case_filtered(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            Timm>=1.0
            TORCHAUDIO
            numpy
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == ["numpy"]

    def test_whitespace_and_blank_lines_preserved(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            numpy

            pandas

        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        content = Path(result).read_text(encoding = "utf-8")
        assert "\n\n" in content or content.count("\n") >= 3

    @pytest.mark.skipif(
        os.geteuid() == 0 if hasattr(os, "geteuid") else True,
        reason = "root ignores directory permissions",
    )
    def test_read_only_requirements_dir_falls_back(self, tmp_path):
        """A root-owned, read-only install tree must not abort the install."""
        req = self._write_req(tmp_path, "numpy\ntorchcodec>=0.1\n")
        tmp_path.chmod(0o555)
        try:
            result = Path(ips._filter_requirements(req, {"torchcodec"}))
        finally:
            tmp_path.chmod(0o755)
        assert result.read_text(encoding = "utf-8").split() == ["numpy"]
        result.unlink()

    def test_stacked_windows_and_no_torch_filters(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            triton_kernels
            torchaudio
            timm
            numpy
        """,
        )
        intermediate = ips._filter_requirements(req, ips.WINDOWS_SKIP_PACKAGES)
        result = ips._filter_requirements(Path(intermediate), ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == [
            "numpy"
        ], f"Expected only numpy after stacked filters, got: {non_blank}"

    def test_vcs_url_with_skip_package_name(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            numpy
            torchaudio @ git+https://github.com/example/torchaudio.git
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == ["numpy"], f"VCS URL line should be filtered, got: {non_blank}"

    def test_env_marker_line_filtered(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            timm>=1.0; python_version>="3.10"
            numpy
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert non_blank == ["numpy"], f"Env marker line should be filtered, got: {non_blank}"

    def test_git_plus_url_not_over_matched(self, tmp_path):
        req = self._write_req(
            tmp_path,
            """\
            git+https://github.com/openenv/OpenEnv.git
            numpy
        """,
        )
        result = ips._filter_requirements(req, ips.NO_TORCH_SKIP_PACKAGES)
        lines = Path(result).read_text(encoding = "utf-8").splitlines()
        non_blank = [l.strip() for l in lines if l.strip()]
        assert len(non_blank) == 2, f"git+ URL should be preserved, got: {non_blank}"


class TestRealRequirementsFiltering:
    @pytest.fixture(autouse = True)
    def _check_req_files(self):
        if not EXTRAS_TXT.is_file():
            pytest.skip("extras.txt not found in repo")
        if not EXTRAS_NO_DEPS_TXT.is_file():
            pytest.skip("extras-no-deps.txt not found in repo")
        self._created = []
        yield
        # Remove only files this test made; other xdist workers read the same directory.
        for path in self._created:
            Path(path).unlink(missing_ok = True)

    def _filter(self, source, packages):
        result = ips._filter_requirements(source, packages)
        self._created.append(result)
        return result

    def _non_blank_non_comment(self, path: Path) -> list[str]:
        lines = path.read_text(encoding = "utf-8").splitlines()
        return [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]

    def test_extras_txt_torch_packages_removed(self):
        result = self._filter(EXTRAS_TXT, ips.NO_TORCH_SKIP_PACKAGES)
        filtered = self._non_blank_non_comment(Path(result))
        original = self._non_blank_non_comment(EXTRAS_TXT)

        for pkg in ips.NO_TORCH_SKIP_PACKAGES:
            assert not any(
                l.lower().startswith(pkg) for l in filtered
            ), f"{pkg} should be removed from extras.txt"

        expected = [
            l
            for l in original
            if not any(l.strip().lower().startswith(p) for p in ips.NO_TORCH_SKIP_PACKAGES)
        ]
        assert filtered == expected, (
            f"Filtered extras.txt should match expected.\n"
            f"Missing: {set(expected) - set(filtered)}\n"
            f"Extra: {set(filtered) - set(expected)}"
        )

    def test_extras_no_deps_txt_torchcodec_removed(self):
        result = self._filter(EXTRAS_NO_DEPS_TXT, ips.NO_TORCH_SKIP_PACKAGES)
        filtered = self._non_blank_non_comment(Path(result))
        original = self._non_blank_non_comment(EXTRAS_NO_DEPS_TXT)

        assert not any(
            l.lower().startswith("torchcodec") for l in filtered
        ), "torchcodec should be removed from extras-no-deps.txt"

        expected = [
            l
            for l in original
            if not any(l.strip().lower().startswith(p) for p in ips.NO_TORCH_SKIP_PACKAGES)
        ]
        assert filtered == expected

    def test_extras_txt_most_packages_preserved(self):
        result = self._filter(EXTRAS_TXT, ips.NO_TORCH_SKIP_PACKAGES)
        filtered_text = Path(result).read_text(encoding = "utf-8").lower()

        must_survive = ["loguru", "einops", "tabulate"]
        for pkg in must_survive:
            if pkg in EXTRAS_TXT.read_text(encoding = "utf-8").lower():
                assert pkg in filtered_text, f"{pkg} should survive NO_TORCH filtering"

    def test_nothing_only_torch_uses_is_left(self):
        left = []
        for source in (EXTRAS_TXT, EXTRAS_NO_DEPS_TXT):
            filtered = self._filter(source, ips.NO_TORCH_SKIP_PACKAGES)
            left += [l.lower() for l in self._non_blank_non_comment(Path(filtered))]
        for pkg in (
            "descript-audio",
            "snac",
            "julius",
            "mecab",
            "uroman",
            "argbind",
            "tensorboard",
            "spandrel",
            "soxr",
            "msgpack",
            "ftfy",
            "openai",
        ):
            assert not any(l.startswith(pkg) for l in left), f"{pkg} runs only with PyTorch"
        # Dictation and audio attachments run without it.
        for pkg in ("av", "soundfile"):
            assert any(l.startswith(pkg) for l in left), f"{pkg} is needed without PyTorch"

    @pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
    def test_only_a_mac_keeps_what_mlx_imports(self, platform):
        code = (
            f"import importlib, sys; sys.path.insert(0, {str(STUDIO_DIR)!r}); "
            f"import install_python_stack as ips; sys.platform = {platform!r}; "
            "importlib.reload(ips); print(sorted(ips.NO_TORCH_SKIP_PACKAGES))"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
        assert out.returncode == 0, out.stderr
        for pkg in ("sentencepiece", "protobuf", "tiktoken"):
            assert (repr(pkg) in out.stdout) == (platform != "darwin"), (platform, pkg)

    @pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
    def test_the_runtime_file_agrees(self, platform):
        """install.sh and install.ps1 hand this file to uv as it is."""
        from packaging.requirements import Requirement

        text = (REQ_ROOT / "no-torch-runtime.txt").read_text(encoding = "utf-8")
        rows = [Requirement(l.split(" #")[0]) for l in text.splitlines() if l and l[0] != "#"]
        machine = "arm64" if platform == "darwin" else "x86_64"
        env = {"sys_platform": platform, "platform_machine": machine, "python_version": "3.13"}
        names = {r.name for r in rows if r.marker is None or r.marker.evaluate(env)}
        kept = {"sentencepiece", "protobuf"} if platform == "darwin" else set()
        assert names & {"sentencepiece", "protobuf"} == kept
        assert {"tokenizers", "regex", "transformers", "lxml"} <= names

    def test_data_recipes_bring_tiktoken(self, monkeypatch):
        monkeypatch.setattr(ips, "NO_TORCH", True)
        source = REQ_ROOT / "single-env" / "data-designer-deps.txt"
        effective, self._created = ips._effective_requirements(source)
        assert any(l.startswith("tiktoken") for l in self._non_blank_non_comment(Path(effective)))

    def test_extras_no_deps_txt_trl_preserved(self):
        result = self._filter(EXTRAS_NO_DEPS_TXT, ips.NO_TORCH_SKIP_PACKAGES)
        filtered_text = Path(result).read_text(encoding = "utf-8").lower()
        assert "trl" in filtered_text, "trl should survive NO_TORCH filtering"


class TestNoTorchConstant:
    @staticmethod
    def _no_manifest():
        """Pins the manifest to unknown so results don't depend on the venv running pytest."""
        return mock.patch.object(
            ips.install_manifest, "recorded_no_torch", lambda *args, **kwargs: None
        )

    def _reimport_no_torch(self) -> bool:
        with self._no_manifest():
            return ips._infer_no_torch()

    @pytest.mark.parametrize(
        "expected_UNSLOTH_NO_TORCH, expected",
        [
            pytest.param("true", True, id = "true_lowercase"),
            pytest.param("1", True, id = "true_one"),
            pytest.param("TRUE", True, id = "true_uppercase"),
            pytest.param("false", False, id = "false_string"),
            pytest.param("0", False, id = "false_zero"),
        ],
    )
    def test_no_torch_constant_cases(self, expected_UNSLOTH_NO_TORCH, expected):
        with mock.patch.dict(os.environ, {"UNSLOTH_NO_TORCH": expected_UNSLOTH_NO_TORCH}):
            assert self._reimport_no_torch() is expected

    def test_not_set(self):
        env = os.environ.copy()
        env.pop("UNSLOTH_NO_TORCH", None)
        with mock.patch.dict(os.environ, env, clear = True):
            assert self._reimport_no_torch() is False

    def test_infer_no_torch_on_intel_mac(self):
        env = os.environ.copy()
        env.pop("UNSLOTH_NO_TORCH", None)
        with (
            mock.patch.dict(os.environ, env, clear = True),
            self._no_manifest(),
            mock.patch.object(ips, "IS_MAC_INTEL", True),
        ):
            assert ips._infer_no_torch() is True

    def test_infer_no_torch_respects_explicit_false_on_intel_mac(self):
        with (
            mock.patch.dict(os.environ, {"UNSLOTH_NO_TORCH": "false"}),
            mock.patch.object(ips, "IS_MAC_INTEL", True),
        ):
            assert ips._infer_no_torch() is False

    def test_infer_no_torch_linux_unset(self):
        env = os.environ.copy()
        env.pop("UNSLOTH_NO_TORCH", None)
        with (
            mock.patch.dict(os.environ, env, clear = True),
            self._no_manifest(),
            mock.patch.object(ips, "IS_MAC_INTEL", False),
        ):
            assert ips._infer_no_torch() is False

    @pytest.mark.parametrize("value", ("1", "true", "TRUE", "yes", "YES", "on", "ON", " true "))
    def test_infer_no_torch_accepts_every_installer_spelling(self, value: str):
        """Must agree with the spellings install.ps1 / install.sh accept."""
        with mock.patch.dict(os.environ, {"UNSLOTH_NO_TORCH": value}):
            assert ips._infer_no_torch() is True

    @pytest.mark.parametrize("recorded", (True, False))
    def test_infer_no_torch_reads_the_manifest_when_env_is_unset(self, recorded: bool):
        """`unsloth studio update` sets no env var, so the venv manifest remembers no-torch."""
        env = os.environ.copy()
        env.pop("UNSLOTH_NO_TORCH", None)
        with (
            mock.patch.dict(os.environ, env, clear = True),
            mock.patch.object(ips.install_manifest, "recorded_no_torch", lambda *a, **k: recorded),
            mock.patch.object(ips, "IS_MAC_INTEL", False),
        ):
            assert ips._infer_no_torch() is recorded

    @pytest.mark.parametrize("value", ("true", "false"))
    def test_infer_no_torch_env_var_beats_the_manifest(self, value: str):
        with (
            mock.patch.dict(os.environ, {"UNSLOTH_NO_TORCH": value}),
            mock.patch.object(
                ips.install_manifest, "recorded_no_torch", lambda *a, **k: value != "true"
            ),
        ):
            assert ips._infer_no_torch() is (value == "true")

    def test_infer_no_torch_treats_empty_as_unset(self):
        """PowerShell deletes a variable assigned "", so it cannot mean "explicit"."""
        with (
            mock.patch.dict(os.environ, {"UNSLOTH_NO_TORCH": ""}),
            mock.patch.object(ips.install_manifest, "recorded_no_torch", lambda *a, **k: True),
        ):
            assert ips._infer_no_torch() is True


class TestIsMacosConstant:
    def test_is_macos_matches_platform(self):
        import sys
        expected = sys.platform == "darwin"
        assert ips.IS_MACOS is expected


class TestInstallPythonStackSubprocessMock:
    @pytest.fixture(autouse = True)
    def _check_req_files(self):
        for f in [EXTRAS_TXT, EXTRAS_NO_DEPS_TXT, OVERRIDES_TXT]:
            if not f.is_file():
                pytest.skip(f"{f.name} not found in repo")

    def _capture_install(
        self,
        no_torch: bool,
        is_macos: bool,
        is_windows: bool,
        *,
        skip_base: bool = True,
    ):
        captured_cmds: list[list[str]] = []

        def mock_run(cmd, **kw):
            captured_cmds.append(list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)])
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        env = {"SKIP_STUDIO_BASE": "1"} if skip_base else {}

        with (
            mock.patch.object(ips, "NO_TORCH", no_torch),
            mock.patch.object(ips, "IS_MACOS", is_macos),
            mock.patch.object(ips, "IS_WINDOWS", is_windows),
            mock.patch.object(ips, "USE_UV", True),
            mock.patch.object(ips, "UV_NEEDS_SYSTEM", False),
            mock.patch.object(ips, "VERBOSE", False),
            mock.patch.object(ips, "_ensure_flash_attn", return_value = None),
            mock.patch.object(ips, "_has_usable_nvidia_gpu", return_value = False),
            mock.patch.object(ips, "_has_rocm_gpu", return_value = False),
            mock.patch("subprocess.run", side_effect = mock_run),
            mock.patch.object(ips, "_bootstrap_uv", return_value = True),
            mock.patch.object(ips, "_torchcodec_blocker", return_value = None),
            # The mocked subprocess writes no wheel metadata, so the no-torch pair probe (#16157) is faked.
            mock.patch.object(ips, "_no_torch_pair", return_value = ("2026.11.1", "2026.11.1", 0)),
            mock.patch.object(ips, "LOCAL_DD_UNSTRUCTURED_PLUGIN", Path("/fake/plugin")),
            mock.patch("pathlib.Path.is_dir", return_value = True),
            mock.patch("pathlib.Path.is_file", return_value = True),
        ):
            with mock.patch.dict(os.environ, env, clear = False):
                ips.install_python_stack()

        return [" ".join(str(c) for c in cmd) for cmd in captured_cmds]

    def test_a_failed_launcher_swap_does_not_fail_the_install(self):
        with (
            mock.patch.object(ips, "_smart_app_control_state", return_value = 1),
            mock.patch.object(ips, "_use_known_launchers", side_effect = TypeError) as swap,
        ):
            self._capture_install(no_torch = True, is_macos = False, is_windows = True)
        swap.assert_called_once()

    def _cmds_contain_file(self, cmds: list[str], filename: str) -> bool:
        return any(filename in cmd for cmd in cmds)

    def _cmds_contain_filtered_file(self, cmds: list[str], filename: str) -> bool:
        prefix = f".{Path(filename).stem}-filtered-"
        return any("-r" in cmd and prefix in cmd for cmd in cmds)

    @pytest.mark.parametrize(
        "no_torch, is_macos, is_windows, filename, message",
        [
            pytest.param(
                True,
                True,
                False,
                "overrides.txt",
                "overrides.txt should be skipped when NO_TORCH=True",
                id = "no_torch_macos_skips_overrides",
            ),
            pytest.param(
                True,
                True,
                False,
                "triton-kernels.txt",
                "triton-kernels.txt should be skipped on macOS",
                id = "no_torch_macos_skips_triton",
            ),
            pytest.param(
                True,
                False,
                True,
                "overrides.txt",
                "overrides.txt should be skipped with NO_TORCH=True on Windows",
                id = "windows_no_torch_skips_overrides",
            ),
            pytest.param(
                True,
                False,
                True,
                "triton-kernels.txt",
                "triton-kernels.txt should be skipped on Windows",
                id = "windows_no_torch_skips_triton",
            ),
            pytest.param(
                False,
                False,
                True,
                "triton-kernels.txt",
                "triton-kernels.txt should be skipped on Windows even without NO_TORCH",
                id = "windows_only_skips_triton",
            ),
        ],
    )
    def test_install_python_stack_subprocess_mock_cases(
        self, no_torch, is_macos, is_windows, filename, message
    ):
        cmds = self._capture_install(no_torch = no_torch, is_macos = is_macos, is_windows = is_windows)
        assert not self._cmds_contain_file(cmds, filename), message

    def test_no_torch_macos_extras_called(self):
        cmds = self._capture_install(no_torch = True, is_macos = True, is_windows = False)
        has_extras = self._cmds_contain_file(
            cmds, "extras.txt"
        ) or self._cmds_contain_filtered_file(cmds, "extras.txt")
        assert has_extras, "extras.txt (or its filtered temp) should be called"

    def test_no_torch_macos_extras_no_deps_called(self):
        cmds = self._capture_install(no_torch = True, is_macos = True, is_windows = False)
        has_extras_nd = self._cmds_contain_file(
            cmds, "extras-no-deps.txt"
        ) or self._cmds_contain_filtered_file(cmds, "extras-no-deps.txt")
        assert has_extras_nd, "extras-no-deps.txt (or its filtered temp) should be called"

    def test_normal_linux_includes_overrides(self):
        cmds = self._capture_install(no_torch = False, is_macos = False, is_windows = False)
        assert any(
            "--reinstall" in cmd for cmd in cmds
        ), "torchao override step (--reinstall) should be called on normal Linux"

    @pytest.mark.parametrize(
        "filename, message",
        [
            pytest.param(
                "triton-kernels.txt",
                "triton-kernels.txt should be called on normal Linux",
                id = "normal_linux_includes_triton",
            ),
            pytest.param(
                "extras.txt",
                "extras.txt should be called on normal Linux",
                id = "normal_linux_includes_extras",
            ),
            pytest.param(
                "extras-no-deps.txt",
                "extras-no-deps.txt should be called on normal Linux",
                id = "normal_linux_includes_extras_no_deps",
            ),
        ],
    )
    def test_install_python_stack_keeps_the_requirements_file(self, filename, message):
        cmds = self._capture_install(no_torch = False, is_macos = False, is_windows = False)
        assert self._cmds_contain_file(cmds, filename), message

    def test_windows_only_includes_overrides(self):
        cmds = self._capture_install(no_torch = False, is_macos = False, is_windows = True)
        assert any(
            "--reinstall" in cmd for cmd in cmds
        ), "overrides step (--reinstall) should be called on Windows when NO_TORCH=False"

    def test_update_path_intel_macos_still_skips_overrides(self):
        cmds = self._capture_install(
            no_torch = True, is_macos = True, is_windows = False, skip_base = False
        )
        assert not self._cmds_contain_file(
            cmds, "overrides.txt"
        ), "overrides.txt should be skipped on Intel Mac even via studio update"

    def test_update_path_intel_macos_still_skips_triton(self):
        cmds = self._capture_install(
            no_torch = True, is_macos = True, is_windows = False, skip_base = False
        )
        assert not self._cmds_contain_file(
            cmds, "triton-kernels.txt"
        ), "triton-kernels.txt should be skipped on macOS even via studio update"

    def test_the_harness_never_writes_the_running_venv_root(self):
        """xdist workers share sys.prefix; a leaked no-torch marker breaks CI."""
        real_root = Path(sys.prefix)
        watched = (
            real_root / ips.install_manifest.MANIFEST_NAME,
            real_root / ips.install_manifest.NO_TORCH_MARKER,
        )
        before = [(p.exists(), p.read_bytes() if p.is_file() else None) for p in watched]

        self._capture_install(no_torch = True, is_macos = False, is_windows = False)

        after = [(p.exists(), p.read_bytes() if p.is_file() else None) for p in watched]
        assert after == before, (
            f"the installer harness wrote {real_root}, which every worker in this run "
            "shares; give install_manifest.venv_root a contained root instead"
        )
        contained = ips.install_manifest.venv_root()
        assert contained != real_root, "venv_root was never contained"
        assert (contained / ips.install_manifest.MANIFEST_NAME).is_file(), (
            "no manifest reached the contained root, so this run proves nothing about "
            "where the installer writes"
        )


class TestOverridesSkip:
    def test_no_torch_guard_exists_in_source(self):
        source = Path(ips.__file__).read_text(encoding = "utf-8")
        assert "if NO_TORCH:" in source, "NO_TORCH guard not found in install_python_stack.py"

    def test_overrides_skipped_when_no_torch(self):
        source = Path(ips.__file__).read_text(encoding = "utf-8")
        overrides_match = re.search(r"if NO_TORCH:.*?overrides", source, re.DOTALL)
        assert overrides_match is not None, "Expected NO_TORCH conditional before overrides install"


class TestInstallShNoTorchFlag:
    @pytest.fixture(autouse = True)
    def _check_install_sh(self):
        install_sh = Path(__file__).resolve().parents[2] / "install.sh"
        if not install_sh.is_file():
            pytest.skip("install.sh not found")
        self.install_sh = install_sh
        self.source = install_sh.read_text(encoding = "utf-8")

    def test_no_torch_flag_in_case_statement(self):
        assert "--no-torch)" in self.source, "--no-torch not found in install.sh flag parser"

    def test_no_torch_flag_variable_initialized(self):
        assert "_NO_TORCH_FLAG=false" in self.source, "_NO_TORCH_FLAG=false not found in install.sh"

    def test_skip_torch_variable_exists(self):
        assert "SKIP_TORCH=false" in self.source, "SKIP_TORCH=false not found in install.sh"
        assert "SKIP_TORCH=true" in self.source, "SKIP_TORCH=true not found in install.sh"

    def test_skip_torch_driven_by_flag_and_mac_intel(self):
        assert "_NO_TORCH_FLAG" in self.source, "_NO_TORCH_FLAG not referenced in SKIP_TORCH logic"
        assert "MAC_INTEL" in self.source, "MAC_INTEL not referenced in SKIP_TORCH logic"

    def test_unsloth_no_torch_uses_skip_torch(self):
        import re
        matches = re.findall(r'UNSLOTH_NO_TORCH="\$(\w+)"', self.source)
        for var in matches:
            assert var == "SKIP_TORCH", f"UNSLOTH_NO_TORCH references ${var} instead of $SKIP_TORCH"

    def test_cpu_hint_message_exists(self):
        assert "No GPU detected" in self.source, "CPU hint message not found in install.sh"
        assert "--no-torch" in self.source, "--no-torch suggestion not found in CPU hint"

    def test_skip_torch_substep_names_the_chat_only_install(self):
        """#21554: Desktop's Chat only box sets UNSLOTH_NO_TORCH, so the substep must say so."""
        assert "--no-torch or Intel Mac" not in self.source
        assert 'substep "skipping PyTorch (Intel Mac x86_64)."' in self.source
        assert 'substep "Chat only (no training) install: skipping PyTorch.' in self.source
        ps1 = (self.install_sh.parent / "install.ps1").read_text(encoding = "utf-8")
        assert "--no-torch flag set" not in ps1
        assert 'substep "Chat only (no training) install: skipping PyTorch.' in ps1

    def test_no_torch_flag_parsing_subprocess(self):
        script = textwrap.dedent("""\
            _NO_TORCH_FLAG=false
            _next_is_package=false
            STUDIO_LOCAL_INSTALL=false
            PACKAGE_NAME="unsloth"
            for arg in "$@"; do
                if [ "$_next_is_package" = true ]; then
                    PACKAGE_NAME="$arg"
                    _next_is_package=false
                    continue
                fi
                case "$arg" in
                    --local) STUDIO_LOCAL_INSTALL=true ;;
                    --package) _next_is_package=true ;;
                    --no-torch) _NO_TORCH_FLAG=true ;;
                esac
            done
            echo "$_NO_TORCH_FLAG"
        """)
        result = subprocess.run(
            ["bash", "-c", script, "_", "--no-torch"],
            capture_output = True,
            text = True,
        )
        assert (
            result.stdout.strip() == "true"
        ), f"Expected _NO_TORCH_FLAG=true, got: {result.stdout.strip()}"

    def test_no_torch_with_local_flag(self):
        script = textwrap.dedent("""\
            _NO_TORCH_FLAG=false
            _next_is_package=false
            STUDIO_LOCAL_INSTALL=false
            PACKAGE_NAME="unsloth"
            for arg in "$@"; do
                if [ "$_next_is_package" = true ]; then
                    PACKAGE_NAME="$arg"
                    _next_is_package=false
                    continue
                fi
                case "$arg" in
                    --local) STUDIO_LOCAL_INSTALL=true ;;
                    --package) _next_is_package=true ;;
                    --no-torch) _NO_TORCH_FLAG=true ;;
                esac
            done
            echo "$_NO_TORCH_FLAG $STUDIO_LOCAL_INSTALL"
        """)
        result = subprocess.run(
            ["bash", "-c", script, "_", "--local", "--no-torch"],
            capture_output = True,
            text = True,
        )
        assert (
            result.stdout.strip() == "true true"
        ), f"Expected 'true true', got: {result.stdout.strip()}"

    def test_cpu_hint_only_when_not_skip_torch(self):
        script = textwrap.dedent("""\
            TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
            SKIP_TORCH=false
            OS="linux"
            case "$TORCH_INDEX_URL" in
                */cpu)
                    if [ "$SKIP_TORCH" = false ] && [ "$OS" != "macos" ]; then
                        echo "HINT_PRINTED"
                    fi
                    ;;
            esac
        """)
        result = subprocess.run(
            ["bash", "-c", script],
            capture_output = True,
            text = True,
        )
        assert "HINT_PRINTED" in result.stdout, "CPU hint should print"

        script2 = script.replace("SKIP_TORCH=false", "SKIP_TORCH=true")
        result2 = subprocess.run(
            ["bash", "-c", script2],
            capture_output = True,
            text = True,
        )
        assert (
            "HINT_PRINTED" not in result2.stdout
        ), "CPU hint should NOT print when SKIP_TORCH=true"


class TestTritonMacosSkip:
    def test_triton_guard_in_source(self):
        source = Path(ips.__file__).read_text(encoding = "utf-8")
        assert (
            "not IS_MACOS" in source
        ), "IS_MACOS guard for triton not found in install_python_stack.py"
        assert (
            "not IS_WINDOWS and not IS_MACOS" in source
        ), "Expected 'not IS_WINDOWS and not IS_MACOS' guard for triton"
