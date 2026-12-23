#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# A new Linux venv asks for uv's own Python first (it ships Python.h, which Triton needs), then runs the usual request.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_harness.sh"
INSTALL_SH="$SCRIPT_DIR/../../install.sh"
_FN=$(mktemp)
for _f in _uv_venv_managed_linux _uv_venv_requested _python_request _python_skip_applies; do
    sed -n "/^$_f()/,/^}/p" "$INSTALL_SH" >> "$_FN"
done
grep -q '^_uv_venv_managed_linux()' "$_FN" || { echo "  FAIL: _uv_venv_managed_linux not found in install.sh"; exit 1; }

# $1 = shell, $2 = exit code of the managed attempt, $3 = shell code that sets the case up.
_run() {
    env -u UV_PYTHON_PREFERENCE -u UV_MANAGED_PYTHON -u UV_NO_MANAGED_PYTHON -u UV_HTTP_RETRIES "$1" -c '
        set -e
        . "'"$_FN"'"
        OS=linux _USER_PYTHON="" SKIP_TORCH=false PYTHON_SKIP=3.13.8 PYTHON_VERSION=3.13 VENV_DIR=/tmp/venv C_WARN=
        substep() { echo "note"; }
        _run_uv_venv() {
            shift
            case " $* " in
                *" only-managed "*) echo "managed($4,retries=${UV_HTTP_RETRIES:-})"; return '"$2"' ;;
            esac
            echo "usual(retries=${UV_HTTP_RETRIES:-})"
        }
        '"$3"'
        _uv_venv_requested "create venv" && echo "rc=0" || echo "rc=$?"
    ' 2>&1 | tr '\n' ' '
}

for _sh in sh bash; do
    echo "=== new Linux venv under $_sh ==="
    assert_eq "uv's own Python is enough" "managed(--python,retries=1) rc=0 " "$(_run "$_sh" 0 :)"
    assert_eq "without it the usual request runs, retries restored" \
        "managed(--python,retries=1) note usual(retries=) rc=0 " "$(_run "$_sh" 2 :)"
    assert_eq "a retry count from the user stays" \
        "managed(--python,retries=5) note usual(retries=5) rc=0 " "$(_run "$_sh" 2 'export UV_HTTP_RETRIES=5')"
    assert_eq "WSL is Linux" "managed(--python,retries=1) rc=0 " "$(_run "$_sh" 0 'OS=wsl')"
    assert_eq "--python is untouched" "usual(retries=) rc=0 " "$(_run "$_sh" 0 '_USER_PYTHON=3.12')"
    assert_eq "macOS is untouched" "usual(retries=) rc=0 " "$(_run "$_sh" 0 'OS=macos')"
    for _choice in UV_PYTHON_PREFERENCE=system UV_NO_MANAGED_PYTHON=1 UV_MANAGED_PYTHON=1; do
        assert_eq "$_choice is untouched" "usual(retries=) rc=0 " "$(_run "$_sh" 0 "export $_choice")"
    done
done

rm -f "$_FN"
echo ""
echo "Passed: $PASS, Failed: $FAIL"
[ "$FAIL" -eq 0 ]
