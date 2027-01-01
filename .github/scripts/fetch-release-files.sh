#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# fetch-release-files.sh MINUTES FOLDER NAME... : download installers as soon as other jobs of this run have
# signed and uploaded them. Their own checks may still run: publish-release waits for those.

set -uo pipefail
minutes=$1 folder=$2
shift 2
run="repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
started=$(date +%s)

fail() {
  echo "::error::$1"
  exit 1
}

for name in "$@"; do
  case "$name" in
    windows-x64) job='Build Windows (x64)' ;;
    windows-arm64) job='Build Windows (ARM64)' ;;
    windows-universal) job='Package Windows installer' ;;
    *) fail "no job makes $name" ;;
  esac
  failures=0 ask_again_at=0
  while :; do
    now=$(date +%s)
    waited=$(( (now - started) / 60 ))
    [ "$waited" -lt "$minutes" ] || fail "$name did not arrive in $minutes minutes"

    # The repository's API calls are limited, so the job is asked about every two minutes only.
    # Before the file: a job that is done has uploaded it.
    row='' asked=no
    if [ "$now" -ge "$ask_again_at" ]; then
      asked=yes
      if row=$(gh api --paginate "$run/jobs?per_page=100" \
            --jq '.jobs[] | [.name, .status, (.conclusion // "none"), (.started_at // "none")] | @tsv' 2>/dev/null); then
        row=$(printf '%s\n' "$row" | awk -F'\t' -v n="$job" '$1 == n {print; exit}')
        ask_again_at=$(( now + 120 ))
        [ -n "$row" ] || [ "$waited" -lt 15 ] || fail "no job record for '$job'"
      else
        failures=$(( failures + 1 ))
        row=''
      fi
    fi
    IFS=$'\t' read -r _ status conclusion began <<< "${row:-none$'\t'unknown$'\t'none$'\t'none}"
    [ "$status" != completed ] || [ "$conclusion" = success ] || fail "'$job' did not succeed ($conclusion)"

    if uploaded=$(gh api --paginate "$run/artifacts?per_page=100&name=desktop-release-$name" \
          --jq '.artifacts[] | select(.expired | not) | .created_at' 2>/dev/null); then
      uploaded=$(printf '%s\n' "$uploaded" | sort | tail -1)
      if [ -n "$uploaded" ] && [ "$asked" = no ]; then
        ask_again_at=0
        continue
      # A job that runs again signs a new file; one from before its start is the old one.
      elif [ -n "$uploaded" ] && [[ "$status" = in_progress || "$status" = completed ]] && [[ ! "$uploaded" < "$began" ]]; then
        gh run download "$GITHUB_RUN_ID" --repo "$GITHUB_REPOSITORY" --name "desktop-release-$name" --dir "$folder" && break
        failures=$(( failures + 1 )) ask_again_at=0
      elif [ "$status" = completed ]; then
        fail "'$job' succeeded without uploading $name"
      fi
    else
      failures=$(( failures + 1 ))
    fi
    [ "$failures" -lt 20 ] || fail "GitHub's API failed $failures times"

    # No build is done in the first minutes.
    if [ "$waited" -lt 8 ]; then sleep 60; else sleep 20; fi
  done
  echo "$(date -u +%H:%M:%S) $name is here"
done
