#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# A wheel brings finished pages and no frontend/src: whatever the file times say, setup.sh never builds there.
set -u

ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
SETUP_SH="$ROOT/studio/setup.sh"
. "$ROOT/tests/sh/_harness.sh"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# The real decision, from the first test of it to the line before the OXC runtime.
sed -n '/^_FRONTEND_BUILD_MARK=/p' "$SETUP_SH" > "$WORK/decide.sh"
sed -n '/^_packaged_frontend_available() {/,/^}/p' "$SETUP_SH" >> "$WORK/decide.sh"
sed -n '/^_frontend_can_build_in_background() {/,/^}/p' "$SETUP_SH" >> "$WORK/decide.sh"
sed -n '/^if \[ "\${SKIP_STUDIO_FRONTEND:-0}" = "1" \]; then/,/^# OXC validator needs/p' "$SETUP_SH" >> "$WORK/decide.sh"
grep -q '^# OXC validator needs' "$WORK/decide.sh" || { echo "FAIL: frontend decision not found in setup.sh"; exit 1; }

decide() { # tree, STUDIO_LOCAL_INSTALL, CPU threads -> "build|skip foreground|background"
    SCRIPT_DIR="$1/studio" REPO_ROOT="$1" STUDIO_LOCAL_INSTALL="$2" CPUS="$3" bash -c '
        set -euo pipefail
        unset SKIP_STUDIO_FRONTEND STAGE_ROOT UNSLOTH_STUDIO_SERIAL_SETUP UNSLOTH_TAURI_MODE UNSLOTH_TAURI_UPDATE
        step() { :; }
        nproc() { echo "$CPUS"; }
        _is_verbose() { return 1; }
        _usable_ram_mb() { echo 65536; }
        _frontend_proc_id() { echo "1 now"; }
        . "$0"
        _where=foreground
        if _frontend_can_build_in_background; then _where=background; fi
        if [ "$_NEED_FRONTEND_BUILD" = true ]; then echo "build $_where"; else echo "skip $_where"; fi
    ' "$WORK/decide.sh" 2>&1
}
new_tree() { # tree, name in pyproject.toml, "src" for a checkout; dist/ is older than its neighbours
    mkdir -p "$1/studio/frontend/dist"
    printf '<!doctype html>\n' > "$1/studio/frontend/dist/index.html"
    printf '{}\n' > "$1/studio/frontend/package.json"
    printf '[project]\nname = "%s"\n' "$2" > "$1/pyproject.toml"
    touch -t 202501010000 "$1/studio/frontend/dist"
    if [ "${3:-}" = src ]; then
        mkdir -p "$1/studio/frontend/src"
        printf 'export {};\n' > "$1/studio/frontend/src/main.tsx"
    fi
}
MARK=studio/frontend/.unsloth-build.local

echo "== a wheel beside the pyproject.toml of another package =="
WHEEL="$WORK/venv/lib/python3.13/site-packages"
new_tree "$WHEEL" uroman
assert_eq "pages older than their neighbours" "skip background" "$(decide "$WHEEL" 0 16)"
assert_eq "the same with few CPU threads" "skip foreground" "$(decide "$WHEEL" 0 2)"
printf '1 then\n' > "$WHEEL/$MARK"
assert_eq "the mark of a failed build" "skip background" "$(decide "$WHEEL" 0 16)"
assert_eq "the mark, few CPU threads" "skip foreground" "$(decide "$WHEEL" 0 2)"
rm -f "$WHEEL/$MARK" "$WHEEL/studio/frontend/dist/index.html"
touch -t 202501010000 "$WHEEL/studio/frontend/dist"
assert_eq "a wheel without its pages is not called finished" "build background" "$(decide "$WHEEL" 0 16)"

echo "== a checkout decides as before =="
CHECKOUT="$WORK/source"
new_tree "$CHECKOUT" unsloth src
assert_eq "newer sources build" "build background" "$(decide "$CHECKOUT" 1 16)"
assert_eq "newer sources build in PyPI mode" "build background" "$(decide "$CHECKOUT" 0 16)"
touch -t 202601010000 "$CHECKOUT/studio/frontend/dist"
touch -t 202501010000 "$CHECKOUT/studio/frontend/package.json" "$CHECKOUT/studio/frontend/src/main.tsx"
assert_eq "current pages do not build" "skip background" "$(decide "$CHECKOUT" 1 16)"
printf '1 then\n' > "$CHECKOUT/$MARK"
touch -t 202501010000 "$CHECKOUT/$MARK"
assert_eq "the mark of a failed build builds" "build background" "$(decide "$CHECKOUT" 1 16)"

summary
