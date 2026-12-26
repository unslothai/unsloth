# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
TAURI = REPO / "studio/src-tauri"


def _resources(config_name: str) -> dict:
    config = json.loads((TAURI / config_name).read_text(encoding = "utf-8"))
    return config.get("bundle", {}).get("resources", {})


def _bundled_resources(platform: str) -> dict:
    merged = dict(_resources("tauri.conf.json"))
    merged.update(_resources(f"tauri.{platform}.conf.json"))
    return merged


def test_tauri_never_overlays_install_python_stack() -> None:
    for platform in ("windows", "linux", "macos"):
        resources = _bundled_resources(platform)
        assert not any(
            "install_python_stack.py" in path for item in resources.items() for path in item
        ), platform

    installer = (REPO / "install.ps1").read_text(encoding = "utf-8")
    assert "Overlay Tauri-bundled studio fixes" not in installer
    assert (
        '"install_python_stack.py" = "Lib\\site-packages\\studio\\install_python_stack.py"'
        not in installer
    )


def test_each_bundle_ships_only_the_installer_it_runs() -> None:
    # The unused installer script tripped antivirus heuristics.
    assert _bundled_resources("windows") == {"../../install.ps1": "install.ps1"}
    assert _bundled_resources("linux") == {"../../install.sh": "install.sh"}
    assert _bundled_resources("macos") == {"../../install.sh": "install.sh"}


def test_no_installer_resource_leaks_through_the_shared_config() -> None:
    assert _resources("tauri.conf.json") == {}


def test_windows_upgrade_removes_the_installer_it_no_longer_ships() -> None:
    # NSIS deletes only manifest entries, so an upgrade would keep install.sh and break RMDir.
    hooks = (REPO / "studio/src-tauri/windows/hooks.nsh").read_text(encoding = "utf-8")
    for macro in ("NSIS_HOOK_PREINSTALL", "NSIS_HOOK_PREUNINSTALL"):
        assert f"!macro {macro}" in hooks, f"hooks.nsh must define {macro}"
        body = hooks.split(f"!macro {macro}", 1)[1].split("!macroend", 1)[0]
        assert (
            'Delete "$INSTDIR\\install.sh"' in body
        ), f"{macro} must remove the install.sh a pre-split release left behind"


def test_update_into_a_read_only_install_dir_relaunches_elevated_once() -> None:
    hooks = (REPO / "studio/src-tauri/windows/hooks.nsh").read_text(encoding = "utf-8")
    body = hooks.split("!macro NSIS_HOOK_PREINSTALL", 1)[1].split("!macroend", 1)[0]
    assert "${If} $UpdateMode = 1" in body
    assert 'ExecShell "runas" "$EXEPATH" "/UNSLOTHRELAUNCH $1 /D=$INSTDIR"' in body
    assert '${GetOptions} $CMDLINE "/UNSLOTHRELAUNCH" $1' in body
    assert body.index("ExecShell") < body.index('Delete "$INSTDIR\\install.sh"')


def test_uninstall_deletes_models_only_when_ticked_and_never_on_update() -> None:
    hooks = (REPO / "studio/src-tauri/windows/hooks.nsh").read_text(encoding = "utf-8")
    body = hooks.split("!macro NSIS_HOOK_POSTUNINSTALL", 1)[1].split("!macroend", 1)[0]
    update_gate = body.index("${If} $UpdateMode <> 1")
    tick_gate = body.index("${If} $DeleteHfCacheCheckboxState = 1")
    delete = body.index("!insertmacro UNSLOTH_DELETE_HF_CACHE")
    assert update_gate < tick_gate < delete < body.index("${ElseIf}", tick_gate)
    assert body.count("UNSLOTH_DELETE_HF_CACHE") == 1
    template = (TAURI / "windows/installer.nsi").read_text(encoding = "utf-8")
    assert "${BM_GETCHECK} 0 0 $DeleteHfCacheCheckboxState" in template
    assert (
        "BM_SETCHECK"
        not in template.split("Function un.ConfirmShow", 1)[1].split("FunctionEnd", 1)[0]
    )


def test_winget_can_uninstall_without_a_window() -> None:
    installer = (TAURI / "windows/installer.nsi").read_text(encoding = "utf-8")
    assert (
        'WriteRegStr SHCTX "${UNINSTKEY}" "QuietUninstallString" '
        '"$\\"$INSTDIR\\uninstall.exe$\\" /S"' in installer
    )
