# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
TEMPLATE = REPO / "studio/src-tauri/windows/installer.nsi"

ENV_FORM = '!addplugindir "$%NSISPLUGINS%\\x86-unicode"'
TEMPLATE_FORM = '!addplugindir "{{signed_plugins_path}}"'


@pytest.fixture(scope = "module")
def template() -> str:
    return TEMPLATE.read_text(encoding = "utf-8")


def test_both_signed_plugin_directory_forms_are_present(template: str) -> None:
    assert ENV_FORM in template, "the pinned bundler only exports NSISPLUGINS"
    assert TEMPLATE_FORM in template, "bundler 2.9.3+ only exports signed_plugins_path"


def test_the_template_form_is_guarded(template: str) -> None:
    # Unguarded, unsigned builds give !addplugindir an empty path.
    guard = template.index("{{#if signed_plugins_path}}")
    assert guard < template.index(TEMPLATE_FORM) < template.index("{{/if}}", guard)


def _line_of(template: str, needle: str) -> int:
    lines = template.splitlines()
    return next(i for i, line in enumerate(lines) if line.strip() == needle)


def _signed_dir_lines(template: str) -> dict[str, int]:
    return {
        "env var": _line_of(template, ENV_FORM),
        "template var": _line_of(template, TEMPLATE_FORM),
    }


@pytest.mark.parametrize("form", ["env var", "template var"])
def test_signed_plugin_dir_precedes_every_plugin_use(template: str, form: str) -> None:
    lines = template.splitlines()
    plugin_calls = [
        i
        for i, l in enumerate(lines)
        if "::" in l
        and not l.strip().startswith((";", "#", "!"))
        and any(
            p in l
            for p in ("System::", "nsDialogs::", "StartMenu::", "NSISdl::", "nsis_tauri_utils::")
        )
    ]
    assert plugin_calls, "expected the template to call NSIS plugins"
    assert _signed_dir_lines(template)[form] < min(plugin_calls)


@pytest.mark.parametrize("form", ["env var", "template var"])
def test_includes_come_after_the_signed_plugin_dir(template: str, form: str) -> None:
    mui = _line_of(template, "!include MUI2.nsh")
    assert _signed_dir_lines(template)[form] < mui


def test_the_unsigned_language_plugin_is_packed_only_with_the_language_question(
    template: str,
) -> None:
    lines = [line.strip() for line in template.splitlines()]
    guard = '!if "${DISPLAYLANGUAGESELECTOR}" == "true"'
    for macro in (
        "!insertmacro MUI_RESERVEFILE_LANGDLL",
        "!insertmacro MUI_LANGDLL_DISPLAY",
        "!insertmacro MUI_UNGETLANGUAGE",
    ):
        assert lines.count(macro) == 1
        at = lines.index(macro)
        assert (lines[at - 1], lines[at + 1]) == (guard, "!endif"), macro


def test_the_webview2_setup_runs_from_the_folder_that_nsis_deletes(template: str) -> None:
    code = [line for line in template.splitlines() if not line.strip().startswith((";", "#"))]
    assert not [line for line in code if "$TEMP" in line]
    section = template[template.index("Section WebView2") :]
    assert section.index("InitPluginsDir") < section.index("$PLUGINSDIR\\MicrosoftEdge")
    # Quoted: the folder can hold a space, and Windows would try the part before it first.
    assert """ExecWait '"$6" ${WEBVIEW2INSTALLERARGS} /install' $1""" in section
