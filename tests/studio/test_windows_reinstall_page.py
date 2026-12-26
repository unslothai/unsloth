# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which upgrades show the desktop installer's "already installed" page. The page code runs for
real on Windows; only the MSI search and the version compare are replaced by the case under test."""

import itertools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


TEMPLATE = Path(
    os.environ.get("UNSLOTH_TEST_NSIS_TEMPLATE")
    or Path(__file__).resolve().parents[2] / "studio/src-tauri/windows/installer.nsi"
)
MESSAGES = (
    "older unknown alreadyInstalledLong addOrReinstall uninstallApp alreadyInstalled "
    "chooseMaintenanceOption olderOrUnknownVersionInstalled uninstallBeforeInstalling "
    "dontUninstall choowHowToInstall newerVersionInstalled dontUninstallDowngrade"
).split()


def _makensis() -> str | None:
    found = shutil.which("makensis")
    if found or sys.platform != "win32":
        return found
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        candidate = Path(base or "") / "NSIS/makensis.exe"
        if base and candidate.is_file():
            return str(candidate)
    return None


def _page_decision() -> str:
    text = TEMPLATE.read_text(encoding = "utf-8")
    body = text.split("\nFunction PageReinstall\n", 1)[1].split("\nFunctionEnd\n", 1)[0]
    body = body.split("  ; Skip showing the page if passive", 1)[0]
    search = body[body.index("  StrCpy $0 0\n  wix_loop:") : body.index("  wix_loop_done:\n")]
    body = body.replace(search, "  ${IfThen} $WixMode = 1 ${|} Goto compare_version ${|}\n")
    compare = '  nsis_tauri_utils::SemverCompare "${VERSION}" $R0\n  Pop $R0\n'
    assert body.count(compare) == 1
    body = body.replace(compare, "  StrCpy $R0 $Compared\n")
    return re.sub(r"\bAbort\b", "Goto skip_page", body)


@pytest.fixture(scope = "module")
def harness(tmp_path_factory) -> Path:
    makensis = _makensis()
    if makensis is None:
        pytest.skip("makensis not installed")
    out = tmp_path_factory.mktemp("nsis")
    strings = "\n".join(f'LangString {m} ${{LANG_ENGLISH}} "{m}"' for m in MESSAGES)
    script = f"""Unicode true
!include MUI2.nsh
!include FileFunc.nsh
!define VERSION "2.0.0"
!define ALLOWDOWNGRADES "true"
!define UNINSTKEY "Software\\unsloth-reinstall-page-test"
Name "reinstall"
OutFile "{out / 'harness.exe'}"
RequestExecutionLevel user
SilentInstall silent
Var WixMode
Var UpdateMode
Var Compared
!insertmacro MUI_LANGUAGE "English"
{strings}
!macro Flag NAME VAR
  ${{GetOptions}} $CMDLINE "/${{NAME}}" $0
  ${{IfNot}} ${{Errors}}
    StrCpy ${{VAR}} 1
  ${{EndIf}}
!macroend
Function PageReinstall
{_page_decision()}
  StrCpy $R9 "$R1|$R2|$R3"
  Return
  skip_page:
  StrCpy $R9 "skipped"
FunctionEnd
Section
  !insertmacro Flag WIX $WixMode
  !insertmacro Flag UPDATE $UpdateMode
  ${{GetOptions}} $CMDLINE "/COMPARED=" $Compared
  ${{GetOptions}} $CMDLINE "/FOUND" $0
  ${{IfNot}} ${{Errors}}
    WriteRegStr SHCTX "${{UNINSTKEY}}" "UninstallString" "old"
  ${{EndIf}}
  Call PageReinstall
  DeleteRegKey SHCTX "${{UNINSTKEY}}"
  FileOpen $0 "$EXEDIR\\result.txt" w
  FileWrite $0 $R9
  FileClose $0
SectionEnd
"""
    (out / "harness.nsi").write_text(script, encoding = "utf-8")
    subprocess.run([makensis, str(out / "harness.nsi")], check = True)
    return out


SAME = "alreadyInstalledLong|addOrReinstall|uninstallApp"
UPGRADE = "olderOrUnknownVersionInstalled|uninstallBeforeInstalling|dontUninstall"
DOWNGRADE = "newerVersionInstalled|uninstallBeforeInstalling|dontUninstall"


def _expected(found: bool, wix: bool, update: bool, compared: str) -> str:
    if not wix and (not found or update):
        return "skipped"  # first install, or an in-app update
    if compared == "1":
        return UPGRADE if wix else "skipped"  # only an old MSI has to be removed first
    return {"0": SAME, "-1": DOWNGRADE}.get(compared, "skipped")


@pytest.mark.skipif(sys.platform != "win32", reason = "runs the installer page")
@pytest.mark.parametrize(
    "found, wix, update, compared",
    list(itertools.product((True, False), (True, False), (True, False), ("0", "1", "-1", "2"))),
)
def test_reinstall_page_is_shown_only_when_there_is_a_choice(
    harness, found, wix, update, compared
) -> None:
    flags = [f for f, on in (("/FOUND", found), ("/WIX", wix), ("/UPDATE", update)) if on]
    result = harness / "result.txt"
    result.unlink(missing_ok = True)
    subprocess.run([str(harness / "harness.exe"), *flags, f"/COMPARED={compared}"], check = True)
    assert result.read_text(encoding = "utf-8") == _expected(found, wix, update, compared)
