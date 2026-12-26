# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

import unsloth_cli.commands.studio as studio_cli


def _make_venv(
    tmp_path: Path,
    dist: "str | None",
    layout: str = "posix",
    orphans: "tuple[str, ...]" = (),
    torch_needs_rocm: bool = True,
) -> Path:
    venv = tmp_path / "unsloth_studio"
    sp = (
        venv / "lib" / "python3.12" / "site-packages"
        if layout == "posix"
        else venv / "Lib" / "site-packages"
    )
    sp.mkdir(parents = True)
    _torch = sp / "torch-2.11.0.dist-info"
    _torch.mkdir()
    (_torch / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: torch\nVersion: 2.11.0\nRequires-Dist: filelock\n"
        + ("Requires-Dist: rocm[libraries]==7.13.0\n" if torch_needs_rocm else ""),
        encoding = "utf-8",
    )
    for _orphan in orphans:
        (sp / f"rocm_sdk_libraries_{_orphan}-7.12.0.dist-info").mkdir()
    if dist is not None:
        (sp / f"{dist}-7.13.0.dist-info").mkdir()
        _family = dist.replace("rocm_sdk_libraries_", "")
        _meta = sp / "rocm-7.13.0.dist-info"
        _meta.mkdir()
        (_meta / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: rocm\nVersion: 7.13.0\n"
            "Provides-Extra: libraries\n"
            f'Requires-Dist: rocm-sdk-libraries-{_family}==7.13.0; extra == "libraries"\n'
            "Requires-Dist: rocm-sdk-core==7.13.0\n",
            encoding = "utf-8",
        )
    return venv


@pytest.fixture(autouse = True)
def _no_inherited_override(monkeypatch):
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising = False)


class TestOverrideParsing:
    """Must match libhsakmt: sscanf "%u.%u.%u%c" == 3, with the stepping in hex."""

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("11.0.0", "gfx1100"),
            ("11.5.1", "gfx1151"),
            ("10.3.0", "gfx1030"),
            ("9.0.10", "gfx90a"),  # Stepping 10 renders as 'a'.
            ("  11.0.0  ", "gfx1100"),
            ("", None),
            ("garbage", None),
            ("11.0", None),
            ("11.0.0.0", None),
            ("-1.0.0", None),
            ("11.0.16", None),
            ("11.10.0", None),
        ],
    )
    def test_reading(self, value, expected):
        assert studio_cli._hsa_override_gfx_arch(value) == expected

    def test_matches_the_installer_copy(self):
        import importlib.util
        import sys

        path = Path(studio_cli.__file__).resolve().parents[2] / "studio" / "install_python_stack.py"
        # setup.sh runs it by path, so its directory is sys.path[0] there.
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location("_stack_for_7331_cli", path)
        stack = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stack)
        for value in ("11.0.0", "11.5.1", "10.3.0", "9.0.10", "garbage", "", "11.0.16", "11.10.0"):
            assert studio_cli._hsa_override_gfx_arch(value) == stack._hsa_override_gfx_arch(
                value
            ), value


class TestInstalledArchReading:
    @pytest.mark.parametrize("layout", ["posix", "windows"])
    def test_reads_the_per_gfx_distribution(self, tmp_path, layout):
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151", layout)
        assert studio_cli._installed_rocm_single_arch(venv) == "gfx1151"

    def test_generic_index_installs_no_such_distribution(self, tmp_path):
        venv = _make_venv(tmp_path, None)
        assert studio_cli._installed_rocm_single_arch(venv) is None

    def test_missing_venv_is_not_an_error(self, tmp_path):
        assert studio_cli._installed_rocm_single_arch(tmp_path / "absent") is None


class TestClearingTheContradictingOverride:
    def test_the_reported_host(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        assert studio_cli._clear_hsa_override_contradicting_install(venv) == "gfx1151"
        assert "HSA_OVERRIDE_GFX_VERSION" not in os.environ

    def test_override_naming_the_installed_arch_is_left_alone(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.5.1")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        assert studio_cli._clear_hsa_override_contradicting_install(venv) is None
        assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "11.5.1"

    def test_generic_wheels_keep_the_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, None)
        assert studio_cli._clear_hsa_override_contradicting_install(venv) is None
        assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "10.3.0"

    def test_unreadable_value_is_not_ours_to_remove(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "garbage")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        assert studio_cli._clear_hsa_override_contradicting_install(venv) is None
        assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "garbage"

    def test_unset_variable_does_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        assert studio_cli._clear_hsa_override_contradicting_install(venv) is None

    def test_windows_is_untouched(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Windows")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151", "windows")
        assert studio_cli._clear_hsa_override_contradicting_install(venv) is None
        assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"


class TestTheLaunchPathActuallyCallsIt:
    """Must run before os.execvp, Popen and run_server, or the child inherits the override."""

    def test_called_before_every_launch_path(self):
        source = Path(studio_cli.__file__).resolve().read_text(encoding = "utf-8")
        call = source.find("_clear_hsa_override_contradicting_install(")
        call = source.find("_clear_hsa_override_contradicting_install(", call + 1)
        assert call != -1, "the CLI must clear a contradicting override before launching"
        for marker in (
            "os.execvp(str(studio_python), args)",
            "proc = _sp.Popen(",
            "run_server = run_mod.run_server",
        ):
            at = source.find(marker)
            assert at != -1, marker
            assert call < at, f"the clear must precede {marker}"

    def test_it_mutates_the_environment_the_child_inherits(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        studio_cli._clear_hsa_override_contradicting_install(venv)
        assert "HSA_OVERRIDE_GFX_VERSION" not in dict(os.environ)


def test_the_installer_and_the_cli_agree_on_the_spoofable_arches():
    install_sh = (Path(studio_cli.__file__).resolve().parents[2] / "install.sh").read_text(
        encoding = "utf-8"
    )
    assert re.search(r"gfx1151\|gfx1150\|gfx1152", install_sh)


class TestOrphanedRuntimesFromAFamilySwitch:
    """pip leaves superseded runtimes after a family switch, so a glob may read a stale one."""

    def test_the_active_family_wins_over_an_orphan(self, tmp_path):
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151", orphans = ("gfx1100",))
        assert studio_cli._installed_rocm_single_arch(venv) == "gfx1151"

    def test_an_orphan_alone_arbitrates_nothing(self, tmp_path):
        venv = _make_venv(tmp_path, None, orphans = ("gfx1151",))
        assert studio_cli._installed_rocm_single_arch(venv) is None

    def test_switching_to_generic_wheels_keeps_the_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, None, orphans = ("gfx1151",))
        assert studio_cli._clear_hsa_override_contradicting_install(venv) is None
        assert os.environ["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"

    def test_a_multi_arch_family_contradicts_nothing(self, tmp_path):
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx120X-all")
        assert studio_cli._installed_rocm_single_arch(venv) is None

    def test_two_families_named_by_the_metadata_decline(self, tmp_path):
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        _meta = next(venv.rglob("rocm-7.13.0.dist-info")) / "METADATA"
        _meta.write_text(
            _meta.read_text(encoding = "utf-8")
            + 'Requires-Dist: rocm-sdk-libraries-gfx1100==7.13.0; extra == "other"\n',
            encoding = "utf-8",
        )
        assert studio_cli._installed_rocm_single_arch(venv) is None


class TestEveryLaunchEntryPointClearsIt:
    """`unsloth studio run` and `unsloth run` skip the group callback's clear."""

    def test_run_clears_it_itself(self):
        source = Path(studio_cli.__file__).resolve().read_text(encoding = "utf-8")
        _run_at = source.find("\ndef run(\n")
        assert _run_at != -1, "the run command moved"
        assert "_clear_hsa_override_before_launch(" in source[_run_at:], (
            "`unsloth studio run` and the `unsloth run` alias bypass the group "
            "callback's clear, so run() has to perform it itself"
        )

    def test_the_group_callback_uses_the_same_helper(self):
        source = Path(studio_cli.__file__).resolve().read_text(encoding = "utf-8")
        assert (
            source.count("_clear_hsa_override_before_launch(") >= 3
        ), "one definition plus a call from each entry point"

    def test_the_helper_is_idempotent(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        monkeypatch.setattr(studio_cli, "STUDIO_HOME", venv.parent)
        assert studio_cli._clear_hsa_override_before_launch(silent = True) == "gfx1151"
        assert studio_cli._clear_hsa_override_before_launch(silent = True) is None
        assert "HSA_OVERRIDE_GFX_VERSION" not in os.environ

    def test_the_top_level_run_alias_is_the_same_function(self):
        import unsloth_cli
        assert unsloth_cli.studio_run is studio_cli.run


def test_a_rocm_metapackage_orphaned_by_a_switch_to_generic_wheels_arbitrates_nothing(tmp_path):
    from unsloth_cli.commands.studio import _installed_rocm_single_arch

    live = _make_venv(tmp_path / "live", "rocm_sdk_libraries_gfx1151")
    assert _installed_rocm_single_arch(live) == "gfx1151"

    orphaned = _make_venv(
        tmp_path / "orphaned", "rocm_sdk_libraries_gfx1151", torch_needs_rocm = False
    )
    assert _installed_rocm_single_arch(orphaned) is None


class TestPublishingTheArbiterForTheDesktopShellImport:
    """The backend needs the installed arch even with no override; a desktop clear does nothing."""

    def test_the_installed_arch_is_published_even_with_no_override_set(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising = False)
        monkeypatch.delenv(studio_cli.ROCM_INSTALLED_ARCH_ENV, raising = False)
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, "rocm_sdk_libraries_gfx1151")
        monkeypatch.setattr(studio_cli, "STUDIO_HOME", venv.parent)
        monkeypatch.setattr(studio_cli.sys, "prefix", str(venv))
        assert studio_cli._clear_hsa_override_before_launch(silent = True) is None
        assert os.environ[studio_cli.ROCM_INSTALLED_ARCH_ENV] == "gfx1151"

    def test_generic_wheels_publish_nothing_to_arbitrate_with(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising = False)
        monkeypatch.delenv(studio_cli.ROCM_INSTALLED_ARCH_ENV, raising = False)
        monkeypatch.setattr(studio_cli.platform, "system", lambda: "Linux")
        venv = _make_venv(tmp_path, None)
        monkeypatch.setattr(studio_cli, "STUDIO_HOME", venv.parent)
        monkeypatch.setattr(studio_cli.sys, "prefix", str(venv))
        studio_cli._clear_hsa_override_before_launch(silent = True)
        assert studio_cli.ROCM_INSTALLED_ARCH_ENV not in os.environ
