#!/usr/bin/env bash
# Populate and refresh /workspace/unsloth-notebooks from unslothai/notebooks. The
# user's edits always win: each written file's hash is recorded, and a file whose
# hash differs is left untouched.
#
# Opt-out / tuning (all optional):
#   UNSLOTH_SKIP_NOTEBOOK_SYNC=1      do nothing (no populate, no refresh)
#   UNSLOTH_SKIP_NOTEBOOK_REFRESH=1   populate from the baked template only;
#                                     never touch the network
#   UNSLOTH_KEEP_DELETED_NOTEBOOKS=1  do not restore notebooks the user deleted
#                                     (default: deleted files are healed back)
#   UNSLOTH_KEEP_REMOVED_NOTEBOOKS=1  keep pristine notebooks that upstream deleted
#                                     or renamed (default: they are removed too)
#   UNSLOTH_NOTEBOOKS_DIR=<path>      target dir (default /workspace/unsloth-notebooks)
#   UNSLOTH_NOTEBOOKS_REPO=<url>      source repo (default unslothai/notebooks)
#   UNSLOTH_NOTEBOOK_FETCH_TIMEOUT=N  seconds for each network op (default 60)
#   UNSLOTH_SKIP_NOTEBOOK_VIEW=1      do not build the categorized folder view
#   UNSLOTH_NOTEBOOKS_VIEW_DIR=<path> categorized view dir
#                                     (default "/workspace/Unsloth Notebooks")
#   UNSLOTH_NB_GPU=amd|cuda           force AMD-* notebook visibility (default:
#                                     autodetect; AMD-* shown only on AMD/HIP)
#   UNSLOTH_KEEP_COLAB_INTRO=1        keep the Colab "Run all on Colab" sentence
#                                     (default: strip it for the Docker image)
set -u

TEMPLATE="${UNSLOTH_NOTEBOOKS_TEMPLATE:-/opt/unsloth-notebooks}"
DEST="${UNSLOTH_NOTEBOOKS_DIR:-/workspace/unsloth-notebooks}"
REMOTE="${UNSLOTH_NOTEBOOKS_REPO:-https://github.com/unslothai/notebooks}"
STATE="$DEST/.unsloth_sync_state"
SYNCED="$DEST/.unsloth_sync_commit"
LOCK="$DEST/.unsloth_sync.lock"
PARTIAL="$DEST/.unsloth_sync_partial"
CLEAN="$DEST/.unsloth_sync_clean"
TIMEOUT="${UNSLOTH_NOTEBOOK_FETCH_TIMEOUT:-60}"
LOCK_WAIT="${UNSLOTH_NOTEBOOK_LOCK_TIMEOUT:-600}"

PYBIN="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
_self_dir="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
resolve_helper() {
    if [ -n "$1" ]; then printf '%s' "$1"; return 0; fi
    if command -v "$2" >/dev/null 2>&1; then command -v "$2"; return 0; fi
    [ -n "$_self_dir" ] && [ -f "$_self_dir/$3" ] && printf '%s' "$_self_dir/$3"
    return 0
}
SIG_HELPER="$(resolve_helper "${UNSLOTH_NB_SIG_HELPER:-}" unsloth-nb-content-sig unsloth_nb_content_sig.py)"
VIEW_HELPER="$(resolve_helper "${UNSLOTH_NB_VIEW_HELPER:-}" unsloth-nb-view unsloth_nb_view.py)"
STRIP_HELPER="$(resolve_helper "${UNSLOTH_NB_STRIP_HELPER:-}" unsloth-nb-strip-colab unsloth_nb_strip_colab.py)"

middle_unchanged() {
    case "$1" in *.ipynb) : ;; *) return 1 ;; esac
    [ -n "$PYBIN" ] && [ -n "$SIG_HELPER" ] || return 1
    [ "${UNSLOTH_NOTEBOOK_BODY_AWARE:-1}" = "1" ] || return 1
    [ "$("$PYBIN" "$SIG_HELPER" "$1" "$2" 2>/dev/null)" = "SAME" ] || return 1
    return 0
}

[ "${UNSLOTH_SKIP_NOTEBOOK_SYNC:-0}" = "1" ] && exit 0
[ -d "$TEMPLATE" ] || exit 0

hash_of() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }

own_like_dir() {
    chmod "$(printf '%03o' "$(( 0666 & ~0$(umask) ))")" "$1" 2>/dev/null || true
    chown --reference="$2" "$1" 2>/dev/null || true
    return 0
}

stage_metadata() {
    if [ ! -e "$2" ]; then
        own_like_dir "$1" "$(dirname "$2")"
        return 0
    fi
    chmod --reference="$2" "$1" 2>/dev/null || true
    chown --reference="$2" "$1" 2>/dev/null || true
    return 0
}

cp_keep_meta() {
    if [ -e "$2" ]; then cp "$1" "$2" 2>/dev/null; else cp -a "$1" "$2" 2>/dev/null; fi
}

mkdir_keep_owner() {
    local dir="$1" anchor parent rest cur part
    local -a parts
    [ -d "$dir" ] && return 0
    anchor="$dir"
    while [ ! -d "$anchor" ]; do
        parent="$(dirname "$anchor")"
        [ "$parent" = "$anchor" ] && break
        anchor="$parent"
    done
    mkdir -p "$dir" 2>/dev/null || return 0
    [ -d "$anchor" ] || return 0
    rest="${dir#"$anchor"}"
    cur="$anchor"
    IFS='/' read -r -a parts <<< "$rest"
    for part in ${parts[@]+"${parts[@]}"}; do
        [ -z "$part" ] && continue
        cur="$cur/$part"
        chown --reference="$anchor" "$cur" 2>/dev/null || true
    done
    return 0
}

mkdir_keep_owner "$DEST"
[ -d "$DEST" ] || exit 0

_LOCK_HELD=0
lock_acquire() {
    [ "$_LOCK_HELD" = "1" ] && return 0
    command -v flock >/dev/null 2>&1 || return 0
    { exec 9>>"$LOCK"; } 2>/dev/null || return 0
    flock -w "$LOCK_WAIT" 9 2>/dev/null || return 0
    _LOCK_HELD=1
    return 0
}
lock_release() {
    [ "$_LOCK_HELD" = "1" ] || return 0
    _LOCK_HELD=0
    flock -u 9 2>/dev/null || true
    exec 9>&- 2>/dev/null || true
    return 0
}

nb_gpu_is_amd() {
    case "${UNSLOTH_NB_GPU:-}" in
        amd|AMD|hip|HIP|rocm|ROCm|ROCM) return 0 ;;
        cuda|CUDA|nvidia|NVIDIA|nv|NV) return 1 ;;
    esac
    if command -v nvidia-smi >/dev/null 2>&1 \
       && nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
        return 1
    fi
    if command -v rocm-smi >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

build_categorized_view() {
    [ "${UNSLOTH_SKIP_NOTEBOOK_VIEW:-0}" = "1" ] && return 0
    [ -n "$PYBIN" ] && [ -n "$VIEW_HELPER" ] || return 0
    [ -d "$DEST/nb" ] || return 0
    _view="${UNSLOTH_NOTEBOOKS_VIEW_DIR:-/workspace/Unsloth Notebooks}"
    if nb_gpu_is_amd; then
        "$PYBIN" "$VIEW_HELPER" "$DEST" "$_view" --amd 2>/dev/null || true
    else
        "$PYBIN" "$VIEW_HELPER" "$DEST" "$_view" 2>/dev/null || true
    fi
}

strip_colab_intros() {
    [ "${UNSLOTH_KEEP_COLAB_INTRO:-0}" = "1" ] && return 0
    [ -n "$PYBIN" ] && [ -n "$STRIP_HELPER" ] || return 0
    [ -f "$STATE" ] || return 0
    "$PYBIN" "$STRIP_HELPER" --state "$STATE" --dest "$DEST" 2>/dev/null || true
}

_FINALIZED=0
finalize() {
    [ "$_FINALIZED" = "1" ] && return 0
    _FINALIZED=1
    strip_colab_intros
    build_categorized_view
    return 0
}
trap 'finalize; lock_release' EXIT

lock_acquire

undo_restores() {
    [ "${#RESTORED_PATHS[@]}" -gt 0 ] || return 0
    for _p in "${RESTORED_PATHS[@]}"; do
        rm -f "$_p" 2>/dev/null || true
    done
    RESTORED_PATHS=()
}


record_state() {
    : > "$STATE.tmp" 2>/dev/null || return 0
    ( cd "$DEST" && find . -type f -print0 ) | while IFS= read -r -d '' rel; do
        rel="${rel#./}"
        case "$rel" in
            .unsloth_sync_state|.unsloth_sync_state.tmp|.unsloth_sync_commit) continue ;;
            .unsloth_sync.lock|.unsloth_sync_partial) continue ;;
        esac
        printf '%s  %s\n' "$(hash_of "$DEST/$rel")" "$rel" >> "$STATE.tmp"
    done
    mv "$STATE.tmp" "$STATE" 2>/dev/null || rm -f "$STATE.tmp"
}

# 1) First-boot populate
if [ ! -f "$STATE" ] || [ -f "$PARTIAL" ]; then
    keep_intro=""
    [ "${UNSLOTH_KEEP_COLAB_INTRO:-0}" = "1" ] && keep_intro="--keep-intro"
    if "$PYBIN" "$STRIP_HELPER" --populate "$TEMPLATE" --state "$STATE" --dest "$DEST" $keep_intro; then
        rm -f "$PARTIAL" 2>/dev/null || true
    else
        : > "$PARTIAL" 2>/dev/null || true
        rm -f "$SYNCED" 2>/dev/null || true
    fi
fi

if [ -f "$STATE" ] && [ "${UNSLOTH_KEEP_DELETED_NOTEBOOKS:-0}" != "1" ]; then
    restored=0
    downgraded=0
    RS_TMP="$STATE.tmp"
    rs_ok=1
    RESTORED_PATHS=()
    rm -f "$RS_TMP" 2>/dev/null || true
    if ! : > "$RS_TMP" 2>/dev/null; then
        rs_ok=0
    fi
    # Never replace an unreadable $STATE with an empty one.
    if [ "$rs_ok" = 1 ] && [ ! -r "$STATE" ]; then
        echo "[unsloth-nb] the sync state in $DEST is unreadable; leaving it alone rather than replacing it with an empty one"
        rs_ok=0
    fi
    [ "$rs_ok" = 1 ] && while IFS= read -r line; do
        [ "$rs_ok" = 1 ] || continue
        h="${line%%  *}"; rel="${line#*  }"
        if [ -n "$rel" ] && [ "$rel" != "$line" ] \
           && [ ! -e "$DEST/$rel" ] && [ -f "$TEMPLATE/$rel" ]; then
            mkdir_keep_owner "$DEST/$(dirname "$rel")"
            [ "$restored" -gt 0 ] || rm -f "$CLEAN" 2>/dev/null || true
            new="$(dirname "$DEST/$rel")/.unsloth_nb_new.$$"
            if cp -a "$TEMPLATE/$rel" "$new" 2>/dev/null \
               && own_like_dir "$new" "$(dirname "$DEST/$rel")" \
               && [ ! -e "$DEST/$rel" ] && mv -f "$new" "$DEST/$rel" 2>/dev/null; then
                RESTORED_PATHS+=("$DEST/$rel")
                new_h="$(hash_of "$DEST/$rel")"
                printf '%s  %s\n' "$new_h" "$rel" >> "$RS_TMP" || rs_ok=0
                restored=$((restored + 1))
                [ "$new_h" != "$h" ] && downgraded=$((downgraded + 1))
                continue
            fi
            rm -f "$new" 2>/dev/null || true
        fi
        printf '%s\n' "$line" >> "$RS_TMP" || rs_ok=0
    done < "$STATE"
    if [ "$rs_ok" = 1 ]; then
        mv "$RS_TMP" "$STATE" 2>/dev/null || {
            echo "[unsloth-nb] the sync state could not be published in $DEST; keeping the previous state and dropping the sync marker so the next start retries"
            rm -f "$RS_TMP"
            undo_restores
            rm -f "$SYNCED" 2>/dev/null || true
        }
    else
        echo "[unsloth-nb] the sync state could not be rewritten in $DEST; keeping the previous state and dropping the sync marker so the next start retries"
        rm -f "$RS_TMP"
        undo_restores
        rm -f "$SYNCED" 2>/dev/null || true
    fi
    if [ "$downgraded" -gt 0 ]; then
        rm -f "$SYNCED" 2>/dev/null || true
    fi
    [ "$restored" -gt 0 ] \
        && echo "[unsloth-nb] restored $restored deleted notebook(s) from the baked set ($downgraded needing a refresh)"
fi

[ "${UNSLOTH_SKIP_NOTEBOOK_REFRESH:-0}" = "1" ] && exit 0
command -v git >/dev/null 2>&1 || exit 0
command -v sha256sum >/dev/null 2>&1 || exit 0
if [ "${UNSLOTH_NB_REFRESH_CHILD:-0}" != "1" ]; then
    finalize
    lock_release
    env -u UNSLOTH_STUDIO_PASSWORD -u JUPYTER_PASSWORD \
        UNSLOTH_NB_REFRESH_CHILD=1 "$0" >/dev/null 2>&1 &
    exit 0
fi

# --- refresh child ---
_FINALIZED=1

last="$(cat "$SYNCED" 2>/dev/null || true)"
remote="$(timeout "$TIMEOUT" git ls-remote "$REMOTE" HEAD 2>/dev/null | cut -f1)"
[ -z "$remote" ] && exit 0
[ "$remote" = "$last" ] && exit 0

TMP="$(mktemp -d)"
if ! timeout "$TIMEOUT" git clone -q --depth 1 "$REMOTE" "$TMP" 2>/dev/null; then
    rm -rf "$TMP"; exit 0
fi

if [ -f "$STATE" ] && [ ! -r "$STATE" ]; then
    echo "[unsloth-nb] the sync state in $DEST is unreadable; skipping the refresh rather than republishing it empty"
    rm -rf "$TMP"
    exit 0
fi

declare -A LAST
if [ -f "$STATE" ]; then
    while read -r h p; do
        [ -n "${p:-}" ] && LAST["$p"]="$h"
    done < "$STATE"
fi

TMPSTATE="$STATE.tmp"
rm -f "$TMPSTATE" 2>/dev/null || true
if ! : > "$TMPSTATE" 2>/dev/null; then
    echo "[unsloth-nb] the sync state could not be staged in $DEST; leaving the sync marker so the next start retries"
    rm -rf "$TMP"
    exit 0
fi
updated=0; kept=0; unchanged=0; failed=0
record_tmpstate() {
    printf '%s  %s\n' "$1" "$2" >> "$TMPSTATE"
}

drop_unrecordable() {
    local _d="$DEST/$1"
    [ -e "$_d" ] || return 0
    [ "$(hash_of "$_d")" = "${LAST[$1]:-}" ] || return 0
    rm -f "$_d" 2>/dev/null || true
}

unrecorded() {
    failed=$((failed + 1))
    drop_unrecordable "$1"
}
while IFS= read -r -d '' f; do
    rel="${f#"$TMP"/}"
    case "$rel" in .git|.git/*) continue ;; esac
    dst="$DEST/$rel"
    if [ -e "$dst" ]; then
        rec="${LAST[$rel]:-}"
        if [ -z "$rec" ]; then
            adopted="$(hash_of "$dst")"
            if [ -n "$adopted" ] && [ "$adopted" = "$(hash_of "$f")" ]; then
                record_tmpstate "$adopted" "$rel" || failed=$((failed + 1))
                unchanged=$((unchanged + 1))
                continue
            fi
            kept=$((kept + 1))
            continue
        fi
        if [ -n "$rec" ] && [ "$(hash_of "$dst")" != "$rec" ]; then
            record_tmpstate "$rec" "$rel" || unrecorded "$rel"
            kept=$((kept + 1))
            continue
        fi
        if [ -n "$rec" ] && middle_unchanged "$dst" "$f"; then
            record_tmpstate "$rec" "$rel" || unrecorded "$rel"
            unchanged=$((unchanged + 1))
            continue
        fi
    elif [ -n "${LAST[$rel]:-}" ] && [ "${UNSLOTH_KEEP_DELETED_NOTEBOOKS:-0}" = "1" ]; then
        record_tmpstate "${LAST[$rel]}" "$rel" || unrecorded "$rel"
        kept=$((kept + 1))
        continue
    fi
    mkdir_keep_owner "$(dirname "$dst")"
    # JupyterLab serves $DEST: never copy in place.
    new="$(dirname "$dst")/.unsloth_nb_new.$$"
    if cp -a "$f" "$new" 2>/dev/null; then
        staged="$(hash_of "$new")"
        if [ -e "$dst" ] && [ "$(hash_of "$dst")" != "${LAST[$rel]:-}" ]; then
            rm -f "$new"
            record_tmpstate "${LAST[$rel]:-}" "$rel" || unrecorded "$rel"
            kept=$((kept + 1))
            continue
        fi
        stage_metadata "$new" "$dst"
        if mv -f "$new" "$dst" 2>/dev/null || { rm -f "$new"; cp_keep_meta "$f" "$dst"; }; then
            if record_tmpstate "$staged" "$rel"; then
                updated=$((updated + 1))
            else
                failed=$((failed + 1))
                rm -f "$dst" 2>/dev/null || true
            fi
        else
            record_tmpstate "${LAST[$rel]:-}" "$rel" || drop_unrecordable "$rel"
            failed=$((failed + 1))
        fi
    else
        record_tmpstate "${LAST[$rel]:-}" "$rel" || drop_unrecordable "$rel"
        failed=$((failed + 1))
    fi
done < <(find "$TMP" -type f -print0)

removed=0
if [ "${#LAST[@]}" -gt 0 ]; then
    declare -A CLONED_LOWER=()
    while IFS= read -r -d '' f; do
        p="${f#"$TMP"/}"
        case "$p" in .git|.git/*) continue ;; esac
        CLONED_LOWER["${p,,}"]=1
    done < <(find "$TMP" -type f -print0)
    for rel in "${!LAST[@]}"; do
        [ -e "$TMP/$rel" ] && continue
        [ -n "${CLONED_LOWER[${rel,,}]:-}" ] && continue
        dst="$DEST/$rel"
        [ -f "$dst" ] || continue
        [ -n "${LAST[$rel]}" ] || continue
        [ "$(hash_of "$dst")" = "${LAST[$rel]}" ] || continue
        if [ "${UNSLOTH_KEEP_REMOVED_NOTEBOOKS:-0}" = "1" ]; then
            record_tmpstate "${LAST[$rel]}" "$rel" || failed=$((failed + 1))
            continue
        fi
        if rm -f "$dst" 2>/dev/null; then
            removed=$((removed + 1))
            # rmdir -p would climb out of $DEST.
            d="$(dirname "$dst")"
            [ "$d" != "$DEST" ] && rmdir "$d" 2>/dev/null
        else
            record_tmpstate "${LAST[$rel]}" "$rel" || drop_unrecordable "$rel"
            failed=$((failed + 1))
        fi
    done
    unset CLONED_LOWER
fi

# State must land before the marker.
published=1
[ "$updated" -eq 0 ] || rm -f "$CLEAN" 2>/dev/null || true
mv "$TMPSTATE" "$STATE" 2>/dev/null || { rm -f "$TMPSTATE"; published=0; }
if [ "$failed" -eq 0 ] && [ "$published" -eq 1 ]; then
    { printf '%s\n' "$remote" > "$SYNCED.tmp" && mv -f "$SYNCED.tmp" "$SYNCED"; } 2>/dev/null || {
        rm -f "$SYNCED.tmp" 2>/dev/null || true
        echo "[unsloth-nb] the sync marker could not be written in $DEST; the next start will refresh again"
    }
elif [ "$published" -eq 0 ]; then
    echo "[unsloth-nb] the sync state could not be written; leaving the sync marker so the next start retries"
else
    echo "[unsloth-nb] $failed notebook(s) could not be written; leaving the sync marker so the next start retries"
fi
rm -rf "$TMP"
echo "[unsloth-nb] notebooks refreshed from GitHub: $updated updated, $kept kept (your edits), $unchanged kept (only header/footer changed upstream), $removed removed upstream"
if [ "$updated" -gt 0 ] || [ "$removed" -gt 0 ]; then
    _FINALIZED=0
    finalize
fi
exit 0
