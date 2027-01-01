#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Uses an issue, not a pull request, because this repo does not let Actions open pull requests.

set -euo pipefail

subject="${1:?usage: publish-pin-update.sh TITLE NOTES_FILE}"
notes="${2:?usage: publish-pin-update.sh TITLE NOTES_FILE}"

issues="$(gh api "repos/$REPO/issues?state=all&creator=github-actions%5Bbot%5D&per_page=100" \
  --jq '.[] | select(.pull_request == null) | [.number, .state, .title] | @tsv')"
open="$(awk -F '\t' -v s="$subject (" '$2 == "open" && index($3, s) == 1 { print $1; exit }' <<< "$issues")"

if git diff --quiet -- "$PINS"; then
  if [ -n "$open" ] && ! grep -q waits "$CHANGES"; then
    gh issue close "$open" --repo "$REPO" --comment "$BASE has these releases now."
  fi
  exit 0
fi

# A pull request from this branch is being reviewed: what was read must be what gets merged.
# Assigned first: inside the test, a failed lookup would count as "no pull request".
pulls="$(gh pr list --repo "$REPO" --head "$BRANCH" --state open --json isCrossRepository \
  --jq '.[] | select(.isCrossRepository | not)')"
if [ -n "$pulls" ]; then
  echo "A pull request from ${BRANCH} is open; the next update waits for it."
  exit 0
fi

title="$subject ($(paste -sd ';' "$CHANGES" | sed 's/;/, /g'))"
remote="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"
# Kept only as this script leaves it: one commit that changes nothing but the pins.
if git fetch --quiet --depth 1 "$remote" "refs/heads/${BRANCH}" 2>/dev/null \
  && git diff --quiet FETCH_HEAD -- "$PINS" \
  && [ "$(gh api "repos/$REPO/compare/$BASE...$BRANCH" --jq '[.ahead_by, .files[].filename] | join(" ")')" = "1 $PINS" ]; then
  echo "${BRANCH} already pins these releases."
else
  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  git checkout -B "$BRANCH"
  git commit --quiet -m "$title" -- "$PINS"
  git push --force "$remote" "HEAD:refs/heads/${BRANCH}"
fi

# Closed counts too: a maintainer who closed it does not want this release.
if cut -f 3 <<< "$issues" | grep -Fx -- "$title" > /dev/null; then
  echo "There is already an issue for these releases."
  exit 0
fi
body="$(mktemp)"
{
  echo "The scheduled check found newer releases:"
  echo
  sed 's/^/- /' "$CHANGES"
  echo
  echo "The update is ready on the branch \`${BRANCH}\`:"
  echo "[open a pull request for it](https://github.com/${REPO}/compare/${BASE}...${BRANCH}?expand=1)."
  echo
  cat "$notes"
  echo
  echo "This issue closes by itself after the update is merged. Close it to skip these releases."
} > "$body"
if [ -n "$open" ]; then
  gh api --method PATCH "repos/$REPO/issues/$open" -f title="$title" -F body=@"$body" --silent
else
  gh issue create --repo "$REPO" --title "$title" --body-file "$body"
fi
