#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# `save` lists what the installer left in ~/.unsloth; `restore` deletes what a phase added since.

set -euo pipefail

root="$HOME/.unsloth"
list="logs/studio-home-as-installed.txt"

# Deep enough for studio/cache/<what>/<answer>, which would spare the next phase a request.
entries() {
  (cd "$root" && find . -mindepth 1 -maxdepth 4 -path './studio/unsloth_studio/*' -prune -o -print) |
    LC_ALL=C sort
}

case "${1:-}" in
  save)
    mkdir -p logs
    entries > "$list"
    grep -qx './studio/unsloth_studio' "$list" || { echo "::error::no Studio under $root to list"; exit 1; }
    echo "[home] $(wc -l < "$list") entries after the install"
    ;;
  restore)
    [ -s "$list" ] || { echo "::error::$list is missing; run '$0 save' right after the install"; exit 1; }
    entries | LC_ALL=C comm -13 "$list" - | while IFS= read -r entry; do
      # Gone with its directory, which sorts first.
      [ -e "$root/$entry" ] || [ -L "$root/$entry" ] || continue
      echo "[home] removing $entry"
      # A server that was just stopped can hold a file for a moment.
      for try in $(seq 1 30); do
        rm -rf "${root:?}/${entry:?}" 2>/dev/null && break
        [ "$try" -lt 30 ] || { echo "::error::$entry is still held open"; exit 1; }
        sleep 1
      done
    done
    ;;
  *) echo "usage: $0 save|restore" >&2; exit 2 ;;
esac
