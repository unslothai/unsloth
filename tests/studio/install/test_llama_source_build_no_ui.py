# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio's llama.cpp source builds configure llama-server without its embedded web UI.

llama.cpp downloads that UI from a Hugging Face bucket at configure time unless LLAMA_USE_PREBUILT_UI is OFF
(WEBUI before the rename), so one missing upstream asset fails the whole build. Studio has its own UI.
"""

from __future__ import annotations

import re
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
SETUP_SH = (PACKAGE_ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
SETUP_PS1 = (PACKAGE_ROOT / "studio" / "setup.ps1").read_text(encoding = "utf-8")

NO_UI = (
    "-DLLAMA_USE_PREBUILT_UI=OFF",
    "-DLLAMA_BUILD_UI=OFF",
    "-DLLAMA_USE_PREBUILT_WEBUI=OFF",
    "-DLLAMA_BUILD_WEBUI=OFF",
)


def _sh_configured_args():
    """Every -D flag CMAKE_ARGS holds when setup.sh first configures, replaying its assignments in order."""
    configure = re.search(
        r'cmake \$CMAKE_GENERATOR_ARGS -S "\$_BUILD_TMP" -B "\$_BUILD_TMP/build" \$CMAKE_ARGS',
        SETUP_SH,
    )
    assert configure, "the setup.sh llama.cpp configure moved; re-check this guard"
    args: list[str] = []
    for m in re.finditer(
        r'^\s*CMAKE_ARGS="(\$CMAKE_ARGS )?([^"]*)"', SETUP_SH[: configure.start()], re.M
    ):
        if not m.group(1):
            args = []
        args += re.findall(r"-D[A-Za-z0-9_]+=\S+", m.group(2))
    return args


def _sh_fallback_args():
    """CPU fallback configures reuse a copy of CMAKE_ARGS; it must be taken after the UI flags are added."""
    copy = SETUP_SH.index('CPU_FALLBACK_CMAKE_ARGS="$CMAKE_ARGS"')
    flags = SETUP_SH.index("-DLLAMA_USE_PREBUILT_UI=OFF")
    return flags < copy


def _ps1_configured_args():
    run = SETUP_PS1.index("cmake @CmakeArgs")
    start = SETUP_PS1.rindex("$CmakeArgs = @(", 0, run)
    return re.findall(r"\$CmakeArgs \+= '(-D[A-Za-z0-9_]+=[^']*)'", SETUP_PS1[start:run])


def test_setup_sh_configures_without_the_ui():
    args = _sh_configured_args()
    assert "-DLLAMA_BUILD_SERVER=ON" in args
    assert [f for f in NO_UI if f not in args] == []


def test_setup_sh_cpu_fallback_keeps_the_ui_off():
    assert _sh_fallback_args()


def test_setup_ps1_configures_without_the_ui():
    args = _ps1_configured_args()
    assert "-DLLAMA_BUILD_SERVER=ON" in args
    assert [f for f in NO_UI if f not in args] == []


def test_the_readers_see_a_reset_or_a_missing_flag():
    # A later CMAKE_ARGS="..." without the $CMAKE_ARGS prefix starts over and drops the flags.
    global SETUP_SH
    saved = SETUP_SH
    try:
        anchor = "            _TRY_METAL_CPU_FALLBACK=false\n"
        assert anchor in SETUP_SH
        SETUP_SH = SETUP_SH.replace(
            anchor, '            CMAKE_ARGS="-DLLAMA_BUILD_SERVER=ON"\n' + anchor, 1
        )
        assert "-DLLAMA_USE_PREBUILT_UI=OFF" not in _sh_configured_args()
    finally:
        SETUP_SH = saved
