#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# New Linux cu130 Python 3.13 installs get torch 2.13 (x86_64) or 2.14 (aarch64); existing 2.4-2.14 installs keep theirs.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_harness.sh"
INSTALL_SH="${1:-$SCRIPT_DIR/../../install.sh}"
_FUNC_FILE=$(mktemp)
{
    for fn in _mirror_uv_project_config _mirror_configured _run_bounded _pypi_unsloth_admits_torch _torch_index_url_leaf _cu130_torch213_route _cu130_torch213_platform _cu130_torch213_host_ok _torchaudio_for_torch_minor _torch_release_in_window _previous_torch_pin _dir_has_entries; do
        sed -n "/^${fn}()/,/^}/p" "$INSTALL_SH"
        echo ""
    done
} > "$_FUNC_FILE"
# shellcheck disable=SC1090
. "$_FUNC_FILE"
rm -f "$_FUNC_FILE"
unset UNSLOTH_TORCH_UPGRADE

VENV_DIR=$(mktemp -d)
mkdir -p "$VENV_DIR/bin"
# Answers the GIL probe with $2 (default gil-enabled), the version probe (-c) with $1, and runs
# anything else (the PyPI gate) on a real python.
_stub_python() {
    printf '#!/bin/sh\ncase "$2" in *Py_GIL_DISABLED*) echo %s; exit 0 ;; esac\nif [ "$1" = "-c" ]; then echo %s; else exec python3 "$@"; fi\n' "${2:-gil-enabled}" "$1" > "$VENV_DIR/bin/python"
    chmod +x "$VENV_DIR/bin/python"
}
# The host's glibc minor; empty = not a readable glibc (musl).
GLIBC_MINOR=35
_uv_glibc_minor() { [ -n "$GLIBC_MINOR" ] || return 1; echo "$GLIBC_MINOR"; }
CU130="https://download.pytorch.org/whl/cu130"
_pypi_fixture() {
    printf '{"info": {"requires_dist": ["numpy", "%s", "torchvision"]}}' "$1" > "$VENV_DIR/pypi.json"
    export UNSLOTH_PYPI_JSON_URL="file://$VENV_DIR/pypi.json"
}
_pypi_fixture "torch<2.15.0,>=2.4.0"

echo "=== route: only cu130 + Linux/WSL + x86_64/aarch64 + Python 3.13 ==="
_stub_python 3.13
OS=linux; _ARCH=x86_64
assert_eq "linux x86_64 cu130 py3.13"      "yes" "$(_cu130_torch213_route "$CU130")"
assert_eq "trailing slash and query"       "yes" "$(_cu130_torch213_route "$CU130/?token=x")"
OS=wsl
assert_eq "wsl counts as linux"            "yes" "$(_cu130_torch213_route "$CU130")"
OS=linux
for leaf in cu128 cu126 cu124 cu118 cpu rocm7.2 xpu gfx1151; do
    assert_eq "leaf $leaf stays on the old window" "no" "$(_cu130_torch213_route "https://download.pytorch.org/whl/$leaf")"
done
OS=macos
assert_eq "macOS never"                    "no" "$(_cu130_torch213_route "$CU130")"
OS=linux; _ARCH=aarch64
assert_eq "linux aarch64 cu130 py3.13"     "yes" "$(_cu130_torch213_route "$CU130")"
_ARCH=armv7l
assert_eq "32-bit ARM never"               "no" "$(_cu130_torch213_route "$CU130")"
_ARCH=x86_64
for py in 3.11 3.12 3.14; do
    _stub_python "$py"
    assert_eq "Python $py never (cp313 wheels only)" "no" "$(_cu130_torch213_route "$CU130")"
done
_stub_python 3.13 gil-disabled
assert_eq "free-threaded 3.13 never (no cp313t torch 2.13)" "no" "$(_cu130_torch213_route "$CU130")"
assert_eq "free-threaded 3.13 keeps the preservation window" "yes" "$(_cu130_torch213_platform "$CU130")"
_stub_python 3.13
for minor in 28 31 34; do
    GLIBC_MINOR=$minor
    for arch in x86_64 aarch64; do
        _ARCH=$arch
        assert_eq "glibc 2.$minor $arch never (wheels need 2.35)" "no" "$(_cu130_torch213_route "$CU130")"
        assert_eq "glibc 2.$minor $arch keeps the preservation window" "yes" "$(_cu130_torch213_platform "$CU130")"
    done
done
GLIBC_MINOR=""
assert_eq "musl / unreadable glibc never"  "no" "$(_cu130_torch213_route "$CU130")"
GLIBC_MINOR=39
assert_eq "glibc 2.39 aarch64"             "yes" "$(_cu130_torch213_route "$CU130")"
GLIBC_MINOR=35; _ARCH=x86_64
rm -f "$VENV_DIR/bin/python"
assert_eq "no venv python never"           "no" "$(_cu130_torch213_route "$CU130")"

echo "=== route: only once the PyPI release admits torch 2.13 ==="
_stub_python 3.13
assert_eq "release admits 2.13"            "yes" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.13.0,>=2.4.0"
assert_eq "release still capped below 2.13" "no" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch>=2.4.0"
assert_eq "uncapped release"               "yes" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.15.0,>=2.4.0 ; extra == \\\"x\\\""
assert_eq "extra-only torch is no evidence" "no" "$(_cu130_torch213_route "$CU130")"
export UNSLOTH_PYPI_JSON_URL="http://127.0.0.1:9/unreachable"
assert_eq "unreachable index keeps the old window" "no" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.15.0,>=2.4.0"
assert_eq "UV_EXCLUDE_NEWER keeps the old window" "no" "$(UV_EXCLUDE_NEWER=2026-06-01T00:00:00Z _cu130_torch213_route "$CU130")"
assert_eq "UV_EXCLUDE_NEWER_PACKAGE keeps the old window" "no" "$(UV_EXCLUDE_NEWER_PACKAGE=unsloth=2026-06-01T00:00:00Z _cu130_torch213_route "$CU130")"
assert_eq "empty cutoff is no cutoff" "yes" "$(UV_EXCLUDE_NEWER= _cu130_torch213_route "$CU130")"
for off in 1 true TRUE yes on " 1 "; do
    assert_eq "UV_OFFLINE='$off' keeps the old window" "no" "$(UV_OFFLINE="$off" _cu130_torch213_route "$CU130")"
done
for off in 0 false no ""; do
    assert_eq "UV_OFFLINE='$off' is online" "yes" "$(UV_OFFLINE="$off" _cu130_torch213_route "$CU130")"
done
assert_eq "UV_DEFAULT_INDEX keeps the old window" "no" "$(UV_DEFAULT_INDEX=https://mirror.example/simple _cu130_torch213_route "$CU130")"
assert_eq "UV_INDEX_URL keeps the old window" "no" "$(UV_INDEX_URL=https://mirror.example/simple _cu130_torch213_route "$CU130")"
_UVCFG="$VENV_DIR/uv.toml"; printf '[[index]]\nurl = "https://mirror.example/simple"\ndefault = true\n' > "$_UVCFG"
assert_eq "uv.toml index keeps the old window" "no" "$(UV_CONFIG_FILE="$_UVCFG" _cu130_torch213_route "$CU130")"

echo "=== preservation never waits on PyPI; only a fresh home takes 2.13 ==="
_PRESERVE_BLOCK=$(sed -n '/^_PRESERVE_TORCH_CONSTRAINT="\$TORCH_CONSTRAINT"$/,/^    TORCHVISION_CONSTRAINT="\$_CU130_NEW_INSTALL_VISION"$/p' "$INSTALL_SH"; echo fi)
assert_eq "block found in install.sh" "yes" "$(printf '%s' "$_PRESERVE_BLOCK" | grep -q _CU130_NEW_INSTALL_ROUTE && echo yes)"
substep() { :; }
_CU130_TORCH_CEILING="2.15.0"; _CU130_NEW_INSTALL_TORCH="torch>=2.13.0,<2.14.0"; _CU130_NEW_INSTALL_VISION="torchvision>=0.28.0,<0.29.0"; _CU130_NEW_INSTALL_FLOOR="2.13.0"; SKIP_TORCH=false; TORCH_INDEX_URL="$CU130"; PACKAGE_NAME="unsloth"
_run_block() {  # $1 existing-install flag, $2 previous torch version
    _EXISTING_INSTALL="$1"; _PREV_TORCH_VER="$2"
    TORCH_CONSTRAINT="torch>=2.4,<2.12.0"; TORCHVISION_CONSTRAINT="torchvision>=0.19,<0.27.0"
    eval "$_PRESERVE_BLOCK"
}
for gate in unreachable capped open; do
    case "$gate" in
        unreachable) export UNSLOTH_PYPI_JSON_URL="http://127.0.0.1:9/unreachable" ;;
        capped) _pypi_fixture "torch<2.13.0,>=2.4.0" ;;
        open) _pypi_fixture "torch<2.15.0,>=2.4.0" ;;
    esac
    _run_block true "2.13.0+cu130"
    assert_eq "PyPI $gate: existing 2.13 kept" "torch==2.13.0" "$TORCH_CONSTRAINT"
    assert_eq "PyPI $gate: kept pin falls back to the old default" "torch>=2.4,<2.12.0" "$_PREV_FALLBACK_CONSTRAINT"
    _run_block true "2.11.0+cu130"
    assert_eq "PyPI $gate: existing 2.11 kept" "torch==2.11.0" "$TORCH_CONSTRAINT"
    _run_block true ""
    assert_eq "PyPI $gate: existing home with unreadable torch stays on the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
    _run_block false ""
    want="torch>=2.4,<2.12.0"; [ "$gate" = open ] && want="torch>=2.13.0,<2.14.0"
    assert_eq "PyPI $gate: fresh home default" "$want" "$TORCH_CONSTRAINT"
done
UNSLOTH_TORCH_UPGRADE=1; _run_block true "2.11.0+cu130"; unset UNSLOTH_TORCH_UPGRADE
assert_eq "UNSLOTH_TORCH_UPGRADE=1 moves an existing home to 2.13" "torch>=2.13.0,<2.14.0" "$TORCH_CONSTRAINT"
PACKAGE_NAME="unsloth-fork"; _run_block false ""; PACKAGE_NAME="unsloth"
assert_eq "--package other than unsloth: fresh home keeps the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
assert_eq "--package other than unsloth: window still wide" "torch>=2.4,<2.15.0" "$_PRESERVE_TORCH_CONSTRAINT"
PACKAGE_NAME="Unsloth"; _run_block false ""; PACKAGE_NAME="unsloth"
assert_eq "--package Unsloth is unsloth" "torch>=2.13.0,<2.14.0" "$TORCH_CONSTRAINT"
for gate in unreachable capped; do
    case "$gate" in
        unreachable) export UNSLOTH_PYPI_JSON_URL="http://127.0.0.1:9/unreachable" ;;
        capped) _pypi_fixture "torch<2.13.0,>=2.4.0" ;;
    esac
    UNSLOTH_TORCH_UPGRADE=1
    _run_block true "2.13.0+cu130"
    assert_eq "upgrade with PyPI $gate keeps a resident 2.13" "torch==2.13.0" "$TORCH_CONSTRAINT"
    _run_block true "2.10.0+cu128"
    assert_eq "upgrade with PyPI $gate still moves 2.10 to the default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
    unset UNSLOTH_TORCH_UPGRADE
done
echo "=== Linux aarch64 new installs take torch 2.14; x86_64 stays on 2.13 ==="
_SPEC_BLOCK=$(sed -n '/^_CU130_NEW_INSTALL_TORCH=/,/^_CU130_NEW_INSTALL_FLOOR=/p' "$INSTALL_SH")
assert_eq "spec block found in install.sh" "yes" "$(printf '%s' "$_SPEC_BLOCK" | grep -q 'aarch64' && echo yes)"
_specs_for() {  # $1 OS, $2 arch -> "torch | torchvision | floor"
    (OS="$1"; _ARCH="$2"; eval "$_SPEC_BLOCK"; echo "$_CU130_NEW_INSTALL_TORCH | $_CU130_NEW_INSTALL_VISION | $_CU130_NEW_INSTALL_FLOOR")
}
_OLD_SPECS="torch>=2.13.0,<2.14.0 | torchvision>=0.28.0,<0.29.0 | 2.13.0"
_ARM_SPECS="torch>=2.14.0,<2.15.0 | torchvision>=0.29.0,<0.30.0 | 2.14.0"
assert_eq "linux x86_64 stays on 2.13"  "$_OLD_SPECS" "$(_specs_for linux x86_64)"
assert_eq "wsl x86_64 stays on 2.13"    "$_OLD_SPECS" "$(_specs_for wsl x86_64)"
assert_eq "linux aarch64 takes 2.14"    "$_ARM_SPECS" "$(_specs_for linux aarch64)"
assert_eq "linux arm64 takes 2.14"      "$_ARM_SPECS" "$(_specs_for linux arm64)"
assert_eq "wsl aarch64 takes 2.14"      "$_ARM_SPECS" "$(_specs_for wsl aarch64)"
assert_eq "macOS arm64 is not this route" "$_OLD_SPECS" "$(_specs_for macos arm64)"
assert_eq "the 2.14 window sits under the keep ceiling" "yes" \
    "$(_torch_release_in_window 2.14.1 "torch>=2.4,<$_CU130_TORCH_CEILING")"
_pypi_fixture "torch<2.15.0,>=2.4.0"
OS=linux; _ARCH=aarch64; eval "$_SPEC_BLOCK"
_run_block false ""
assert_eq "aarch64 fresh home takes 2.14" "torch>=2.14.0,<2.15.0" "$TORCH_CONSTRAINT"
assert_eq "aarch64 fresh home takes torchvision 0.29" "torchvision>=0.29.0,<0.30.0" "$TORCHVISION_CONSTRAINT"
for prev in 2.13.0 2.14.1 2.11.0 2.10.0; do
    _run_block true "$prev+cu130"
    assert_eq "aarch64 existing $prev kept" "torch==$prev" "$TORCH_CONSTRAINT"
done
_run_block true ""
assert_eq "aarch64 existing home with unreadable torch stays on the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
UNSLOTH_TORCH_UPGRADE=1; _run_block true "2.13.0+cu130"; unset UNSLOTH_TORCH_UPGRADE
assert_eq "aarch64 UNSLOTH_TORCH_UPGRADE=1 moves 2.13 to 2.14" "torch>=2.14.0,<2.15.0" "$TORCH_CONSTRAINT"
_pypi_fixture "torch<2.14.0,>=2.4.0"
_run_block false ""
assert_eq "aarch64: PyPI release capped below 2.14 keeps the old default" "torch>=2.4,<2.12.0" "$TORCH_CONSTRAINT"
UNSLOTH_TORCH_UPGRADE=1; _run_block true "2.13.0+cu130"; unset UNSLOTH_TORCH_UPGRADE
assert_eq "aarch64: capped PyPI upgrade keeps a resident 2.13" "torch==2.13.0" "$TORCH_CONSTRAINT"
_pypi_fixture "torch<2.15.0,>=2.4.0"
assert_eq "aarch64 route gate asks PyPI for 2.14" "yes" "$(_cu130_torch213_route "$CU130")"
_pypi_fixture "torch<2.14.0,>=2.4.0"
assert_eq "aarch64 route gate closed by a <2.14 cap" "no" "$(_cu130_torch213_route "$CU130")"
OS=linux; _ARCH=x86_64; eval "$_SPEC_BLOCK"
assert_eq "x86_64 route gate still open under a <2.14 cap" "yes" "$(_cu130_torch213_route "$CU130")"
_run_block false ""
assert_eq "x86_64 fresh home still takes 2.13" "torch>=2.13.0,<2.14.0" "$TORCH_CONSTRAINT"
assert_eq "x86_64 fresh home still takes torchvision 0.28" "torchvision>=0.28.0,<0.29.0" "$TORCHVISION_CONSTRAINT"
_pypi_fixture "torch<2.15.0,>=2.4.0"
_stub_python 3.12
_run_block false ""
assert_eq "Python 3.12 keeps the old window" "torch>=2.4,<2.12.0" "$_PRESERVE_TORCH_CONSTRAINT"
_stub_python 3.13
assert_eq "legacy layout records its torch before migrating" "yes" \
    "$(grep -q '"\$STUDIO_HOME"/.venv/lib/python\*/site-packages/torch/version.py' "$INSTALL_SH" && echo yes)"

echo "=== a home with any earlier environment is an existing install ==="
_DETECT_BLOCK=$(awk '/^_EXISTING_INSTALL=false$/{p=1} p&&/^if \[ "\$SKIP_TORCH" = true \] && \[ "\$MAC_INTEL" = true \]/{exit} p' "$INSTALL_SH")
assert_eq "detection block found in install.sh" "yes" "$(printf '%s' "$_DETECT_BLOCK" | grep -q _EXISTING_INSTALL=true && echo yes)"
_detect() (  # $1 home; prints existing flag and recorded torch
    STUDIO_HOME="$1"; VENV_DIR="$1/unsloth_studio"; _STUDIO_HOME_REDIRECT=""; SKIP_TORCH=false
    eval "$_DETECT_BLOCK"
    echo "$_EXISTING_INSTALL $_PREV_TORCH_VER"
)
_H=$(mktemp -d)
assert_eq "empty home is new" "false " "$(_detect "$_H/empty")"
mkdir -p "$_H/dangling/.venv/bin" "$_H/dangling/.venv/lib/python3.13/site-packages/torch"
ln -s /nonexistent/python3 "$_H/dangling/.venv/bin/python"
echo "__version__ = '2.11.0+cu130'" > "$_H/dangling/.venv/lib/python3.13/site-packages/torch/version.py"
assert_eq "legacy .venv with a dangling python keeps its torch" "true 2.11.0" "$(_detect "$_H/dangling" | sed 's/+.*//')"
mkdir -p "$_H/nopython/.venv/lib"
assert_eq "legacy .venv without python or torch is still existing" "true " "$(_detect "$_H/nopython")"
rm -rf "${_H:?}"

echo "=== preservation window keeps every existing 2.4-2.14 release ==="
PRESERVE='torch>=2.4,<2.15.0'
for v in 2.4.0+cu121 2.10.0+cu128 2.11.0+cu130 2.12.1+cu130 2.13.0+cu130 2.14.0+cu130 2.11.0; do
    assert_eq "keeps $v" "torch==${v%%+*}" "$(_previous_torch_pin "$v" "$PRESERVE")"
done
assert_eq "2.15 is outside the window"     "" "$(_previous_torch_pin '2.15.0+cu130' "$PRESERVE")"
assert_eq "nightly never pins"             "" "$(_previous_torch_pin '2.14.0.dev20260801+cu130' "$PRESERVE")"
UNSLOTH_TORCH_UPGRADE=1
assert_eq "UNSLOTH_TORCH_UPGRADE=1 opts out" "" "$(_previous_torch_pin '2.11.0+cu130' "$PRESERVE")"
unset UNSLOTH_TORCH_UPGRADE
# The new-install spec must never be the preservation window: that would upgrade 2.11 users.
assert_eq "new-install spec alone would drop a kept 2.11" "" "$(_previous_torch_pin '2.11.0+cu130' 'torch>=2.13.0,<2.14.0')"
assert_eq "kept pin is evaluated against the preservation window" "yes" \
    "$(grep -q '_prev_pin=$(_previous_torch_pin "$_PREV_TORCH_VER" "$_PRESERVE_TORCH_CONSTRAINT")' "$INSTALL_SH" && echo yes)"
assert_eq "new-install spec is torch 2.13" "yes" \
    "$(grep -q '^_CU130_NEW_INSTALL_TORCH="torch>=2.13.0,<2.14.0"$' "$INSTALL_SH" && echo yes)"

echo "=== torchaudio pairing for a kept minor ==="
assert_eq "2.10 -> 2.10"  "torchaudio==2.10.*" "$(_torchaudio_for_torch_minor 10)"
assert_eq "2.11 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 11)"
assert_eq "2.12 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 12)"
assert_eq "2.13 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 13)"
assert_eq "2.14 -> 2.11"  "torchaudio==2.11.*" "$(_torchaudio_for_torch_minor 14)"
assert_eq "2.9 -> 2.9"    "torchaudio==2.9.*"  "$(_torchaudio_for_torch_minor 9)"

rm -rf "${VENV_DIR:?}"
summary
