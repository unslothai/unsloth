#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Waits until a job of this run succeeds, and fails when it does not. Unlike `needs`, the waiting job
# already has its runner and can do other work first. Needs GH_TOKEN with actions: read.
#   wait-for-job.sh <job name> <minutes>
set -uo pipefail

name=$1
deadline=$(($(date +%s) + $2 * 60))
failures=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  if jobs=$(gh api --paginate "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?per_page=100" \
    --jq '.jobs[] | [.name, .status, (.conclusion // "none")] | @tsv'); then
    failures=0
    case $(printf '%s\n' "$jobs" | awk -F'\t' -v name="$name" '$1 == name {print $2, $3; exit}') in
      "completed success") echo "$name: success"; exit 0 ;;
      completed*) echo "::error::$name did not succeed"; exit 1 ;;
    esac
  else
    failures=$((failures + 1))
    [ "$failures" -lt 10 ] || { echo "::error::cannot read the jobs of this run"; exit 1; }
  fi
  sleep 30
done
echo "::error::$name did not finish in $2 minutes"
exit 1
