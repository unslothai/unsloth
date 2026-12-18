#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Guards uv cache co-location: uv hardlinks into the venv only on the same filesystem and copies
# otherwise, so the cache follows STUDIO_HOME unless the caller set UV_CACHE_DIR.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_harness.sh"
INSTALL_SH="$SCRIPT_DIR/../../install.sh"
_FN_FILE=$(mktemp)
_TMP=$(mktemp -d)
trap 'rm -rf "$_FN_FILE" "$_TMP"' EXIT
# The helper first: without it `if !` reads exit 127 as "not writable" and every case passes.
awk '/^_uv_cache_root_is_writable\(\) \{$/,/^\}$/' "$INSTALL_SH" > "$_FN_FILE"
awk '/^# Keep uv.s cache on the same filesystem as the venv it fills\.$/,/^fi$/' \
    "$INSTALL_SH" >> "$_FN_FILE"

if ! grep -q 'UV_CACHE_DIR="\$STUDIO_HOME/cache/uv"' "$_FN_FILE"; then
    echo "FAIL: could not extract the UV_CACHE_DIR block from install.sh"
    exit 1
fi
if ! grep -q '^_uv_cache_root_is_writable() {' "$_FN_FILE"; then
    echo "FAIL: could not extract _uv_cache_root_is_writable from install.sh"
    exit 1
fi

_SH="${BASH:-/bin/bash}"
_run() {
    "$_SH" -c "
        STUDIO_HOME='$1'
        if [ -n '$2' ]; then UV_CACHE_DIR='$2'; export UV_CACHE_DIR; else unset UV_CACHE_DIR; fi
        . '$_FN_FILE'
        printf '%s' \"\${UV_CACHE_DIR:-<unset>}\"
    "
}

echo "=== unset: defaults under STUDIO_HOME ==="
assert_eq "default home"    "$_TMP/studio/cache/uv" "$(_run "$_TMP/studio" '')"
assert_eq "redirected home" "$_TMP/sdcard/unsloth/cache/uv" "$(_run "$_TMP/sdcard/unsloth" '')"

echo "=== the directory is actually created (uv would too, but not before we log) ==="
_run "$_TMP/mk" '' >/dev/null
assert_eq "cache dir created" "yes" "$([ -d "$_TMP/mk/cache/uv" ] && echo yes || echo no)"

echo "=== an uncreatable cache falls back to uv's default, it does not stay exported ==="
# uv aborts on a cache path it cannot create, so a failed mkdir must drop the export.
: > "$_TMP/blocked"
assert_eq "uncreatable cache is dropped" "<unset>" "$(_run "$_TMP/blocked" '')"
mkdir -p "$_TMP/rofile" && : > "$_TMP/rofile/cache"
assert_eq "cache-as-file is dropped"     "<unset>" "$(_run "$_TMP/rofile" '')"
# mkdir -p succeeds on an existing unwritable dir, so writability must be probed.
mkdir -p "$_TMP/leftover/cache/uv" && chmod 500 "$_TMP/leftover/cache/uv"
if [ "$(id -u)" = "0" ]; then
    echo "  SKIP: unwritable-cache case (root writes through the mode bits)"
else
    assert_eq "unwritable existing cache is dropped" "<unset>" "$(_run "$_TMP/leftover" '')"
fi
chmod 700 "$_TMP/leftover/cache/uv"
_run "$_TMP/probe" '' >/dev/null
assert_eq "write probe cleaned up" "" "$(ls -A "$_TMP/probe/cache/uv")"
if command -v uv >/dev/null 2>&1; then
    _uv_rc=$("$_SH" -c "
        STUDIO_HOME='$_TMP/rofile'
        unset UV_CACHE_DIR
        . '$_FN_FILE'
        uv venv '$_TMP/rofile/venv' >/dev/null 2>&1
        printf '%s' \"\$?\"
    ")
    assert_eq "uv still runs after the fallback" "0" "$_uv_rc"
fi

echo "=== a caller-set UV_CACHE_DIR is never overridden ==="
assert_eq "explicit value kept" "/custom/uvcache" "$(_run "$_TMP/studio" '/custom/uvcache')"

echo "=== it is exported, not just assigned (uv runs in child processes) ==="
_exported=$("$_SH" -c "
    STUDIO_HOME='$_TMP/studio'
    unset UV_CACHE_DIR
    . '$_FN_FILE'
    sh -c 'printf %s \"\${UV_CACHE_DIR:-<unset>}\"'
")
assert_eq "visible to child processes" "$_TMP/studio/cache/uv" "$_exported"

echo "=== structural: set before uv is first invoked ==="
_set_line=$(grep -n 'UV_CACHE_DIR="\$STUDIO_HOME/cache/uv"' "$INSTALL_SH" | head -1 | cut -d: -f1)
_uv_line=$(grep -n 'installing uv package manager' "$INSTALL_SH" | head -1 | cut -d: -f1)
assert_eq "precedes uv bootstrap" "yes" \
    "$([ -n "$_set_line" ] && [ -n "$_uv_line" ] && [ "$_set_line" -lt "$_uv_line" ] && echo yes || echo no)"
# First top-level line creating the venv, following wrappers down to `_run_uv_guarded LABEL venv` (#23473).
# Function bodies are skipped: a definition above the cache block runs only when called.
_VENV_SITE_AWK='
function creates(text,   n) {
    if (text ~ /^[[:space:]]*#/ || text ~ /\*" uv venv "\*/) return 0
    if (text ~ /(^|[^[:alnum:]_"`])uv venv([[:space:]]|$)/) return 1
    if (text ~ /(^|[^[:alnum:]_"`\047])_run_uv_guarded[[:space:]]+("[^"]*"|\047[^\047]*\047|[^[:space:]"\047]+)[[:space:]]+venv([[:space:]]|$)/) return 1
    for (n in maker) if (text ~ ("(^|[^[:alnum:]_])" n "([^[:alnum:]_]|$)")) return 1
    return 0
}
{ line[NR] = $0 }
END {
    for (i = 1; i <= NR; i++) {
        if (line[i] !~ /^[A-Za-z_][A-Za-z0-9_]*\(\)[[:space:]]*\{/) continue
        name = line[i]; sub(/\(.*/, "", name)
        j = i
        if (line[i] ~ /\{[[:space:]]*(#.*)?$/ || line[i] !~ /\}[[:space:]]*(#.*)?$/) {
            for (j = i + 1; j < NR && line[j] !~ /^\}/ && line[j] !~ /^[A-Za-z_][A-Za-z0-9_]*\(\)[[:space:]]*\{/; j++) ;
            # A header reaching another header first wraps the script (install.sh _unsloth_main): its body is top level.
            if (line[j] !~ /^\}/) continue
        }
        start[name] = i; stop[name] = j
        for (k = i; k <= j; k++) infn[k] = 1
        i = j
    }
    do {
        grew = 0
        for (name in start) {
            if (name in maker) continue
            for (k = start[name]; k <= stop[name]; k++) {
                t = line[k]
                if (k == start[name]) t = substr(t, index(t, "{") + 1)
                if (creates(t)) { maker[name] = 1; grew = 1; break }
            }
        }
    } while (grew)
    for (i = 1; i <= NR; i++) if (!(i in infn) && creates(line[i])) { print i; exit }
}
'
venv_creation_line() { awk "$_VENV_SITE_AWK" "$1"; }
_venv_line=$(venv_creation_line "$INSTALL_SH")
# Matcher self-checks.
printf '%s\n' '# uv venv in a comment' 'case "$x" in *" uv venv "*) ;; esac' \
    '_make() {' '    _run_uv_guarded "make" venv "$@"' '}' '_outer() {' '    _make "$@"' '}' 'echo set' '_outer here' \
    > "$_TMP/venv_site.sh"
assert_eq "matcher follows a wrapper chain to its call site" "10" "$(venv_creation_line "$_TMP/venv_site.sh")"
printf '%s\n' '_make() {' '    uv venv "$@"' '}' 'echo never called' > "$_TMP/venv_site.sh"
assert_eq "matcher ignores a definition that is never called" "" "$(venv_creation_line "$_TMP/venv_site.sh")"
printf '%s\n' '_main() {' '_run_uv_guarded "early" venv "$@"' '_helper() {' '    :' '}' '}' '_main' > "$_TMP/venv_site.sh"
assert_eq "matcher treats a script-wrapping function body as top level" "2" "$(venv_creation_line "$_TMP/venv_site.sh")"
printf '%s\n' '_run_uv_guarded "repair venv python" python install' "_run_uv_guarded 'create venv' venv x" > "$_TMP/venv_site.sh"
assert_eq "matcher reads quoted labels whole" "2" "$(venv_creation_line "$_TMP/venv_site.sh")"
printf '%s\n' '_make() {  # uses ${VENV_DIR}' '    uv venv x' '}' '_noop() { :; }  # helper' 'uv venv y' > "$_TMP/venv_site.sh"
assert_eq "matcher handles header comments" "5" "$(venv_creation_line "$_TMP/venv_site.sh")"
assert_eq "found the venv creation call" "yes" "$([ -n "$_venv_line" ] && echo yes || echo no)"
assert_eq "precedes venv creation" "yes" \
    "$([ -n "$_set_line" ] && [ -n "$_venv_line" ] && [ "$_set_line" -lt "$_venv_line" ] && echo yes || echo no)"

echo "=== studio/setup.sh sets the SAME cache (it is the standalone update entry point) ==="
# `unsloth studio update` runs studio/setup.sh directly, so it needs the same block.
SETUP_SH="$SCRIPT_DIR/../../studio/setup.sh"
_SETUP_FN=$(mktemp)
trap 'rm -rf "$_FN_FILE" "$_TMP" "$_SETUP_FN"' EXIT
awk '/^# Same uv cache install\.sh chose/,/^fi$/' "$SETUP_SH" > "$_SETUP_FN"
if ! grep -q 'UV_CACHE_DIR="\$STUDIO_HOME/cache/uv"' "$_SETUP_FN"; then
    echo "  FAIL: could not extract the UV_CACHE_DIR block from studio/setup.sh"
    FAIL=$((FAIL + 1))
else
    _run_setup() {
        "$_SH" -c "
            STUDIO_HOME='$1'
            if [ -n '$2' ]; then UV_CACHE_DIR='$2'; export UV_CACHE_DIR; else unset UV_CACHE_DIR; fi
            . '$_SETUP_FN'
            printf '%s' \"\${UV_CACHE_DIR:-<unset>}\"
        "
    }
    assert_eq "setup.sh defaults under STUDIO_HOME" \
        "$_TMP/upd/cache/uv" "$(_run_setup "$_TMP/upd" '')"
    assert_eq "setup.sh matches install.sh for a redirected home" \
        "$_TMP/sdcard/unsloth/cache/uv" "$(_run_setup "$_TMP/sdcard/unsloth" '')"
    assert_eq "setup.sh keeps a caller-set value" \
        "/custom/uvcache" "$(_run_setup "$_TMP/upd" '/custom/uvcache')"
    mkdir -p "$_TMP/updro" && : > "$_TMP/updro/cache"
    assert_eq "setup.sh drops an unusable cache" "<unset>" "$(_run_setup "$_TMP/updro" '')"
fi

echo ""
echo "PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ]
