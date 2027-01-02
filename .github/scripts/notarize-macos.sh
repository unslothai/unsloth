#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Has Apple check a signed .app or .dmg, and attaches the answer to it, so that macOS accepts it offline.
# Needs APPLE_ID, APPLE_PASSWORD and APPLE_TEAM_ID.
set -euo pipefail

target=$1
login=(--apple-id "$APPLE_ID" --password "$APPLE_PASSWORD" --team-id "$APPLE_TEAM_ID")
upload=$target
if [ -d "$target" ]; then
  upload="$RUNNER_TEMP/notarize.zip"
  ditto -c -k --keepParent "$target" "$upload"
fi

status=0
answer=$(xcrun notarytool submit "$upload" "${login[@]}" --output-format json --timeout 30m --wait) || status=$?
printf '%s\n' "$answer"
field() { printf '%s' "$answer" | python3 -c "import json, sys; print(json.load(sys.stdin).get('$1', ''))" 2>/dev/null || true; }
if [ "$status" -ne 0 ] || [ "$(field status)" != Accepted ]; then
  id=$(field id)
  [ -z "$id" ] || xcrun notarytool log "$id" "${login[@]}" >&2 || true
  echo "::error::Apple did not accept $target"
  exit 1
fi

# The answer can take a moment to be available.
for attempt in 1 2 3 4; do
  xcrun stapler staple "$target" && break
  [ "$attempt" -lt 4 ] || exit 1
  sleep $((15 * attempt))
done
xcrun stapler validate "$target"
