#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# XPU path must not run Python: `import torch` can hang on a wedged driver.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
INSTALL_SH="${1:-$SCRIPT_DIR/../../install.sh}"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

awk '/^_installed_torch_version_for_tag\(\) \{/, /^\}$/' "$INSTALL_SH" > "$WORK/fn.sh"
[ -s "$WORK/fn.sh" ] || { echo "FATAL: _installed_torch_version_for_tag not found in $INSTALL_SH" >&2; exit 1; }
# A lost arm would make every case pass vacuously.
grep -q 'torch/version.py' "$WORK/fn.sh" || { echo "FATAL: extraction lost the disk read" >&2; exit 1; }
grep -q 'import torch' "$WORK/fn.sh" || { echo "FATAL: extraction lost the interpreter read" >&2; exit 1; }

PASS=0
FAIL=0
check() {
    if [ "$2" = "$3" ]; then
        PASS=$((PASS + 1))
    else
        printf '  FAIL  %-42s got=[%s] want=[%s]\n' "$1" "$2" "$3"
        FAIL=$((FAIL + 1))
    fi
}

make_venv() {
    _v="$WORK/venv_$3"
    rm -rf "$_v"
    mkdir -p "$_v/bin"
    if [ -n "$1" ]; then
        mkdir -p "$_v/lib/python$2/site-packages/torch"
        printf "from typing import Optional\n__version__ = '%s'\ndebug = False\n" "$1" \
            > "$_v/lib/python$2/site-packages/torch/version.py"
    fi
    printf '#!/bin/sh\necho INTERPRETER_WAS_LAUNCHED\n' > "$_v/bin/python"
    chmod +x "$_v/bin/python"
    printf '%s' "$_v"
}

probe() {
    (
        VENV_DIR="$1"
        _VENV_PY="$1/bin/python"
        # shellcheck disable=SC1091
        . "$WORK/fn.sh"
        _installed_torch_version_for_tag "$2"
    )
}

echo "the xpu path reads the label off disk, never from the interpreter"
check "xpu wheel"            "$(probe "$(make_venv '2.9.1+xpu' 3.12 a)" xpu)"    "2.9.1+xpu"
check "stale cpu wheel"      "$(probe "$(make_venv '2.9.1+cpu' 3.12 b)" xpu)"    "2.9.1+cpu"
check "untagged wheel"       "$(probe "$(make_venv '2.9.1' 3.12 c)" xpu)"        "2.9.1"
check "no torch installed"   "$(probe "$(make_venv '' 3.12 d)" xpu)"             ""
check "no venv at all"       "$(probe "$WORK/nope" xpu)"                         ""
check "any python minor"     "$(probe "$(make_venv '2.9.1+xpu' 3.10 e)" xpu)"    "2.9.1+xpu"
check "xpu launches nothing" "$(probe "$(make_venv '2.9.1+xpu' 3.12 f)" xpu | grep -c INTERPRETER)" "0"
check "missing torch launches nothing" \
    "$(probe "$(make_venv '' 3.12 g)" xpu | grep -c INTERPRETER)" "0"

echo "every other family keeps the interpreter read it has always used"
for _tag in cu128 cu118 rocm ""; do
    check "tag '${_tag:-<empty>}' still asks python" \
        "$(probe "$(make_venv '2.9.1+cu128' 3.12 h)" "$_tag")" "INTERPRETER_WAS_LAUNCHED"
done

echo "the guard is wired to the helper at BOTH reads"
check "no raw import torch left in the guard" \
    "$(awk '/^# ── Enforce the installed torch flavor matches/, /^fi$/' "$INSTALL_SH" \
        | grep -c 'import torch; print')" "0"
check "helper used twice in the guard" \
    "$(awk '/^# ── Enforce the installed torch flavor matches/, /^fi$/' "$INSTALL_SH" \
        | grep -c '_installed_torch_version_for_tag')" "2"

echo "Results: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] || exit 1
