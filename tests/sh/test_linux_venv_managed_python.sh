#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# A new Linux venv asks for uv's own Python first (it ships Python.h, which Triton needs), then runs the usual request.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_harness.sh"
INSTALL_SH="$SCRIPT_DIR/../../install.sh"
_WORK=$(mktemp -d)
trap 'rm -rf "$_WORK"' EXIT
mkdir -p "$_WORK/home" "$_WORK/toml/.config/uv"
echo 'python-preference = "only-system"' > "$_WORK/toml/.config/uv/uv.toml"
_FN="$_WORK/fn.sh"
# The installer's own retry default is part of the test: it is exported long before the venv is made.
sed -n '/^_UV_HTTP_RETRIES_USER=/p; /^: "${UV_HTTP_RETRIES:=/p; /^export UV_HTTP_RETRIES$/p' "$INSTALL_SH" > "$_FN"
for _f in _uv_venv_managed_linux _uv_venv_requested _python_request _python_skip_applies \
          _mirror_configured _mirror_uv_project_config; do
    sed -n "/^$_f()/,/^}/p" "$INSTALL_SH" >> "$_FN"
    grep -q "^$_f()" "$_FN" || { echo "  FAIL: $_f not found in install.sh"; exit 1; }
done

# $1 = shell, $2 = exit code of the managed attempt, $3 = shell code that sets the case up, then VAR=value for its environment.
_run() {
    _sh_bin=$1; _managed_rc=$2; _setup=$3
    shift 3
    rm -rf "$_WORK/venv"
    cd "$_WORK/home"
    env -u UV_PYTHON_PREFERENCE -u UV_MANAGED_PYTHON -u UV_NO_MANAGED_PYTHON -u UV_HTTP_RETRIES -u UV_CONFIG_FILE \
        -u XDG_CONFIG_HOME -u XDG_CONFIG_DIRS HOME="$_WORK/home" "$@" "$_sh_bin" -c '
        set -e
        . "'"$_FN"'"
        OS=linux _USER_PYTHON="" SKIP_TORCH=false PYTHON_SKIP=3.13.8 PYTHON_VERSION=3.13 VENV_DIR="'"$_WORK"'/venv" C_WARN=
        substep() { echo "note"; }
        _run_uv_venv() {
            shift
            case " $* " in
                *" only-managed "*)
                    echo "managed($4,retries=$(printenv UV_HTTP_RETRIES))"; mkdir -p "$1/bin"; return '"$_managed_rc"' ;;
            esac
            _had=""; [ ! -e "$1" ] || _had=",venv exists"
            echo "usual(retries=$(printenv UV_HTTP_RETRIES)$_had)"
        }
        '"$_setup"'
        _uv_venv_requested "create venv" && echo "rc=0" || echo "rc=$?"
    ' 2>&1 | tr '\n' ' '
}

for _sh in sh bash; do
    echo "=== new Linux venv under $_sh ==="
    assert_eq "uv's own Python is enough" "managed(--python,retries=1) rc=0 " "$(_run "$_sh" 0 :)"
    assert_eq "without it the usual request runs, with the retries back and no half-made venv" \
        "managed(--python,retries=1) note usual(retries=5) rc=0 " "$(_run "$_sh" 2 :)"
    assert_eq "a directory from before stays" \
        "managed(--python,retries=1) note usual(retries=5,venv exists) rc=0 " "$(_run "$_sh" 2 'mkdir "$VENV_DIR"')"
    assert_eq "a retry count from the user stays" \
        "managed(--python,retries=7) note usual(retries=7) rc=0 " "$(_run "$_sh" 2 : UV_HTTP_RETRIES=7)"
    assert_eq "WSL is Linux" "managed(--python,retries=1) rc=0 " "$(_run "$_sh" 0 'OS=wsl')"
    assert_eq "--python is untouched" "usual(retries=5) rc=0 " "$(_run "$_sh" 0 '_USER_PYTHON=3.12')"
    assert_eq "macOS is untouched" "usual(retries=5) rc=0 " "$(_run "$_sh" 0 'OS=macos')"
    assert_eq "python-preference in uv.toml is untouched" "usual(retries=5) rc=0 " "$(_run "$_sh" 0 : HOME="$_WORK/toml")"
    for _choice in UV_PYTHON_PREFERENCE=system UV_NO_MANAGED_PYTHON=1 UV_MANAGED_PYTHON=1; do
        assert_eq "$_choice is untouched" "usual(retries=5) rc=0 " "$(_run "$_sh" 0 : "$_choice")"
    done
done

echo ""
echo "Passed: $PASS, Failed: $FAIL"
[ "$FAIL" -eq 0 ]
