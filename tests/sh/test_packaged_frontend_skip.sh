#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# pyproject.toml together with frontend/src marks a source tree; a dependency can leave the first one alone.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
SETUP_SH="$ROOT/studio/setup.sh"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

sed -n '/^_packaged_frontend_available() {/,/^}/p' "$SETUP_SH" > "$WORK/helper.sh"
grep -q '^_packaged_frontend_available() {' "$WORK/helper.sh" || {
    echo "FAIL: packaged frontend helper not found"
    exit 1
}
# shellcheck disable=SC1090
. "$WORK/helper.sh"

SCRIPT_DIR="$WORK/site-packages/studio"
REPO_ROOT="$WORK/site-packages"
mkdir -p "$SCRIPT_DIR/frontend/dist"
printf '<!doctype html>\n' > "$SCRIPT_DIR/frontend/dist/index.html"

STUDIO_LOCAL_INSTALL=0
_packaged_frontend_available || {
    echo "FAIL: PyPI install with packaged index should skip the build"
    exit 1
}

STUDIO_LOCAL_INSTALL=1
if _packaged_frontend_available; then
    echo "FAIL: local/source install must retain frontend rebuilds"
    exit 1
fi

unset STUDIO_LOCAL_INSTALL
if _packaged_frontend_available; then
    echo "FAIL: unspecified setup mode must retain frontend rebuilds"
    exit 1
fi

STUDIO_LOCAL_INSTALL=0
rm -f "$SCRIPT_DIR/frontend/dist/index.html"
if _packaged_frontend_available; then
    echo "FAIL: missing packaged index must fall back to a frontend build"
    exit 1
fi
printf '<!doctype html>\n' > "$SCRIPT_DIR/frontend/dist/index.html"

SCRIPT_DIR="$WORK/checkout/studio"
REPO_ROOT="$WORK/checkout"
mkdir -p "$SCRIPT_DIR/frontend/dist" "$SCRIPT_DIR/frontend/src"
printf '<!doctype html>\n' > "$SCRIPT_DIR/frontend/dist/index.html"
printf '[project]\nname = "unsloth"\n' > "$REPO_ROOT/pyproject.toml"

STUDIO_LOCAL_INSTALL=0
if _packaged_frontend_available; then
    echo "FAIL: source checkout in PyPI mode must retain frontend rebuilds"
    exit 1
fi

rm -f "$REPO_ROOT/pyproject.toml"
if ! _packaged_frontend_available; then
    echo "FAIL: packaged layout should skip once no source marker remains"
    exit 1
fi

# The whole decision of setup.sh, on trees with chosen file times.
sed -n '/^_FRONTEND_BUILD_MARK=/p; /^_packaged_frontend_available() {/,/^}/p; /^_frontend_can_build_in_background() {/,/^}/p' "$SETUP_SH" > "$WORK/decide.sh"
sed -n '/^if \[ "\${SKIP_STUDIO_FRONTEND:-0}" = "1" \]; then/,/^fi  # end packaged/p' "$SETUP_SH" >> "$WORK/decide.sh"
grep -q '^fi  # end packaged' "$WORK/decide.sh" || {
    echo "FAIL: frontend decision block not found"
    exit 1
}
decide() { # tree root, mode, CPU threads -> "build" or "skip", and where a build would run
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
    ' "$WORK/decide.sh"
}
check() { # name, expected, actual
    [ "$2" = "$3" ] || {
        echo "FAIL: $1: expected '$2', got '$3'"
        exit 1
    }
    echo "PASS: $1"
}
new_tree() { # root, "src" for a checkout; dist/ is older than its neighbours
    rm -rf "$1"
    mkdir -p "$1/studio/frontend/dist"
    printf '<!doctype html>\n' > "$1/studio/frontend/dist/index.html"
    printf '{}\n' > "$1/studio/frontend/package.json"
    touch -t 202601010000 "$1/studio/frontend/dist"
    [ "${2:-}" != src ] || {
        mkdir -p "$1/studio/frontend/src"
        printf 'export {};\n' > "$1/studio/frontend/src/main.tsx"
    }
}

WHEEL="$WORK/venv/lib/python3.13/site-packages"
for cpus in 2 16; do
    where=background
    [ "$cpus" -ge 4 ] || where=foreground
    new_tree "$WHEEL"
    printf '[project]\nname = "uroman"\n' > "$WHEEL/pyproject.toml"
    check "wheel, stray pyproject.toml, old dist, $cpus threads" "skip $where" "$(decide "$WHEEL" 0 "$cpus")"
    printf '1 then\n' > "$WHEEL/studio/frontend/.unsloth-build.local"
    check "the same with the mark of a failed build, $cpus threads" "skip $where" "$(decide "$WHEEL" 0 "$cpus")"
done

CHECKOUT="$WORK/source"
new_tree "$CHECKOUT" src
printf '[project]\nname = "unsloth"\n' > "$CHECKOUT/pyproject.toml"
check "checkout with newer sources builds in PyPI mode" "build background" "$(decide "$CHECKOUT" 0 16)"
check "checkout with newer sources builds in local mode" "build background" "$(decide "$CHECKOUT" 1 16)"
touch -t 202501010000 "$CHECKOUT/studio/frontend/package.json" "$CHECKOUT/studio/frontend/src/main.tsx"
check "checkout with a current dist does not build" "skip background" "$(decide "$CHECKOUT" 0 16)"
printf '1 then\n' > "$CHECKOUT/studio/frontend/.unsloth-build.local"
touch -t 202501010000 "$CHECKOUT/studio/frontend/.unsloth-build.local"
check "checkout with the mark of a failed build builds" "build background" "$(decide "$CHECKOUT" 0 16)"

echo "All packaged frontend checks passed"
