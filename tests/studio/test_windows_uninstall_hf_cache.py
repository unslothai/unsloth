# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
WIN = REPO / "studio/src-tauri/windows"


def _makensis() -> str | None:
    found = shutil.which("makensis")
    if found or sys.platform != "win32":
        return found
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        candidate = Path(base or "") / "NSIS/makensis.exe"
        if base and candidate.is_file():
            return str(candidate)
    return None


def _confirm_page_block() -> tuple[str, str]:
    template = (WIN / "installer.nsi").read_text(encoding = "utf-8")
    start = template.index("Var DeleteAppDataCheckbox\n")
    end = template.index("!insertmacro MUI_UNPAGE_CONFIRM", start)
    lang = next(l for l in template.splitlines() if l.startswith("LangString deleteHfCache"))
    return template[start:end] + "!insertmacro MUI_UNPAGE_CONFIRM\n", lang


@pytest.fixture(scope = "module")
def harness(tmp_path_factory) -> Path:
    makensis = _makensis()
    if makensis is None:
        pytest.skip("makensis not installed")
    out = tmp_path_factory.mktemp("nsis")
    block, lang = _confirm_page_block()
    script = f"""Unicode true
!include MUI2.nsh
!include nsDialogs.nsh
!include FileFunc.nsh
!include WordFunc.nsh
Name "hfcache"
OutFile "{out / 'harness.exe'}"
RequestExecutionLevel user
Var PassiveMode
Var UpdateMode
!include "{WIN / 'hooks.nsh'}"
!insertmacro MUI_PAGE_INSTFILES
{block}
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
LangString deleteAppData ${{LANG_ENGLISH}} "Delete the application data"
{lang}
Function un.SkipIfPassive
  ${{IfThen}} $PassiveMode = 1 ${{|}} Abort ${{|}}
FunctionEnd
Function un.onInit
  ${{GetOptions}} $CMDLINE "/P" $0
  ${{IfNot}} ${{Errors}}
    StrCpy $PassiveMode 1
  ${{EndIf}}
  ${{GetOptions}} $CMDLINE "/UPDATE" $0
  ${{IfNot}} ${{Errors}}
    StrCpy $UpdateMode 1
  ${{EndIf}}
  ${{GetOptions}} $CMDLINE "/TICK" $0
  ${{IfNot}} ${{Errors}}
    StrCpy $DeleteHfCacheCheckboxState 1
  ${{EndIf}}
FunctionEnd
Section
  WriteUninstaller "$EXEDIR\\un.exe"
SectionEnd
Section Uninstall
  ${{GetOptions}} $CMDLINE "/DUMP" $0
  ${{If}} ${{Errors}}
    !insertmacro NSIS_HOOK_POSTUNINSTALL
  ${{Else}}
    !insertmacro UNSLOTH_RESOLVE_HF_CACHE
    FileOpen $1 "$EXEDIR\\resolved.txt" w
    FileWrite $1 "$UnslothHfHub|$UnslothHfXet"
    FileClose $1
  ${{EndIf}}
SectionEnd
"""
    (out / "harness.nsi").write_text(script, encoding = "utf-8")
    flag = "/WX" if sys.platform == "win32" else "-WX"
    subprocess.run([makensis, flag, str(out / "harness.nsi")], check = True)
    return out


def _run(
    harness: Path,
    hf_home: str | None,
    *flags: str,
    profile: str | None = None,
    **extra: str,
) -> None:
    if not (harness / "un.exe").exists():
        subprocess.run([str(harness / "harness.exe"), "/S"], check = True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "HF_XET_CACHE",
            "XDG_CACHE_HOME",
        )
    }
    if hf_home is not None:
        env["HF_HOME"] = hf_home
    env.update(extra)
    if profile is not None:
        env["USERPROFILE"] = profile
    subprocess.run([str(harness / "un.exe"), "/S", *flags, f"_?={harness}"], env = env, check = True)


def _seed(root: Path, home: Path | None = None) -> tuple[Path, dict[str, bool]]:
    home = home or root / "hf"
    hub = home / "hub"
    outside = root / "outside"
    outside.mkdir(parents = True)
    (outside / "keep.txt").write_text("x")
    for name in ("models--a", "datasets--b", "spaces--c", "kernels--d", ".locks", "other"):
        (hub / name).mkdir(parents = True)
        (hub / name / "f").write_text("x")
    (hub / "blobs").mkdir()
    (hub / "blobs" / ".huggingface-shared-blobs").write_text("")
    (hub / "models--file").write_text("x")
    (home / "token").write_text("t")
    (home / "xet" / "chunks").mkdir(parents = True)
    junctions = [(hub / "models--a" / "link", outside), (hub / "models--j", outside)]
    for link, target in junctions:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check = True)
    removed = {n: True for n in ("models--a", "datasets--b", "spaces--c", "kernels--d", ".locks")}
    removed.update({"models--j": True, "blobs": True, "other": False, "models--file": False})
    return home, removed


@pytest.mark.skipif(sys.platform != "win32", reason = "runs the uninstaller")
@pytest.mark.parametrize(
    "flags, deletes", [(("/TICK",), True), ((), False), (("/TICK", "/UPDATE"), False)]
)
def test_uninstall_removes_hf_cache_only_when_ticked(harness, tmp_path, flags, deletes) -> None:
    home, removed = _seed(tmp_path)
    # Forward slashes: NSIS would otherwise act on a different folder.
    _run(harness, home.as_posix(), *flags)
    for name, goes in removed.items():
        assert (home / "hub" / name).exists() != (goes and deletes), name
    assert (home / "xet").exists() != deletes
    assert (home / "token").exists()
    assert (tmp_path / "outside" / "keep.txt").exists()


@pytest.mark.skipif(sys.platform != "win32", reason = "runs the uninstaller")
@pytest.mark.parametrize("name", ["$HFX", "o'c%HFX%", "%%HFX"])
def test_uninstall_skips_paths_ntpath_expands_differently(harness, tmp_path, name) -> None:
    # huggingface_hub would read these literally or differently from ExpandEnvStrings, so neither
    # the literal folder nor the %-expanded one may be touched.
    literal, _ = _seed(tmp_path / name)
    seeded = [literal]
    if "%HFX%" in name:
        seeded.append(_seed(tmp_path / name.replace("%HFX%", "models"))[0])
    _run(harness, str(literal), "/TICK", HFX = "models")
    for home in seeded:
        assert (home / "hub" / "models--a" / "f").exists(), home
        assert (home / "xet").exists(), home


@pytest.mark.skipif(sys.platform != "win32", reason = "runs the uninstaller")
@pytest.mark.parametrize("hf_home, rel", [(None, ".cache/huggingface"), ("~\\hf", "hf")])
def test_uninstall_home_follows_userprofile(harness, tmp_path, hf_home, rel) -> None:
    # Path.home() reads USERPROFILE (here with "/"), not the known-folder profile NSIS calls $PROFILE.
    home, _ = _seed(tmp_path, tmp_path / rel)
    _run(harness, hf_home, "/TICK", profile = tmp_path.as_posix())
    assert not (home / "hub" / "models--a").exists()
    assert not (home / "xet").exists()
    assert (home / "hub" / "other").exists()


@pytest.mark.skipif(sys.platform != "win32", reason = "runs the uninstaller")
def test_uninstall_does_not_expand_a_tilde_a_variable_introduced(harness, tmp_path) -> None:
    # expanduser runs before expandvars, so %HFX% -> "~\\hf" stays relative for huggingface_hub.
    home, _ = _seed(tmp_path, tmp_path / "hf")
    _run(harness, "%HFX%", "/TICK", profile = str(tmp_path), HFX = "~\\hf")
    assert (home / "hub" / "models--a" / "f").exists()


@pytest.mark.skipif(sys.platform != "win32", reason = "runs the uninstaller")
@pytest.mark.parametrize("var", ["HF_HOME", "XDG_CACHE_HOME", "USERPROFILE"])
def test_uninstall_rejects_a_drive_relative_home(harness, tmp_path, var) -> None:
    # huggingface_hub reads "X:" as X:'s current directory; "X:" + "\\hub" would be the drive root.
    _run(harness, None, "/DUMP", **{var: tmp_path.drive})
    assert (harness / "resolved.txt").read_text() == "|"


def test_harness_compiles(harness) -> None:
    assert (harness / "harness.exe").is_file()
