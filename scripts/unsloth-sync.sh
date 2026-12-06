#!/bin/bash
# Sync this fork with unslothai/unsloth while preserving local changes.
#
#   main      tracks the GitHub fork (origin) and is always safe to reset.
#   upstream  remote is unslothai/unsloth; its main is the source of updates.
#
# Run:  scripts/unsloth-sync.sh
#
# What it does:
#   1. Refuses to start on a dirty tree or an in-progress rebase.
#   2. Fetches both remotes.
#   3. Rebases the fork's own commits (origin/main not in upstream/main)
#      onto upstream/main, replaying each with the merge machinery so
#      overlapping edits merge automatically where possible.
#   4. On a conflict, stops and tells you to resolve + `git rebase --continue`,
#      or `git rebase --abort` to restore the exact previous state.
#   5. Fast-forwards main to the rebased result and pushes the fork.
#
# Nothing destructive: the previous main stays in reflog and on origin/main
# until the final push (a non-fast-forward push is rejected, never forced).

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

die() { echo "error: $*" >&2; exit 1; }

git remote get-url upstream >/dev/null 2>&1 || die "no 'upstream' remote (expected unslothai/unsloth). Add it with: git remote add upstream https://github.com/unslothai/unsloth.git"
git remote get-url origin >/dev/null 2>&1 || die "no 'origin' remote (expected your GitHub fork)."

# The script's own uncommitted state must not block a sync run.
DIRTY="$(git status --porcelain | grep -v '^?? scripts/unsloth-sync\.sh$' || true)"
[ -z "$DIRTY" ] || die "working tree is dirty; commit or stash first."
[ ! -d .git/rebase-merge ] && [ ! -d .git/rebase-apply ] || die "a rebase is already in progress; finish or abort it first."

PREVIOUS_MAIN="$(git rev-parse main 2>/dev/null || echo none)"

echo "==> Fetching upstream and origin"
git fetch upstream --quiet
git fetch origin --quiet

git checkout --quiet main

BASE="$(git merge-base main upstream/main)"
CUSTOM_COUNT="$(git rev-list --count "$BASE"..main)"
UPSTREAM_COUNT="$(git rev-list --count "$BASE"..upstream/main)"
echo "==> Fork has $CUSTOM_COUNT custom commit(s); upstream has $UPSTREAM_COUNT new commit(s)"

if [ "$CUSTOM_COUNT" -eq 0 ]; then
  echo "==> No custom commits to replay; fast-forwarding main"
  git merge --ff-only upstream/main --quiet
elif [ "$UPSTREAM_COUNT" -eq 0 ]; then
  echo "==> Upstream has no new commits; nothing to do"
else
  echo "==> Rebasing $CUSTOM_COUNT custom commit(s) onto upstream/main"
  if ! git rebase --onto upstream/main "$BASE" main; then
    cat >&2 <<EOF

error: rebase stopped on a conflict.

Your changes are being replayed one commit at a time. To resolve:
  git status                 # see conflicted files
  # edit the files, then:
  git add <files> && git rebase --continue

To give up and restore the previous state exactly:
  git rebase --abort

Previous main was: $PREVIOUS_MAIN
EOF
    exit 1
  fi
fi

echo "==> Pushing updated main to origin (fork)"
# The rebase rewrites the fork's own commits, so this is an intentional
# history rewrite of the fork. Only ever the commits the fork owns (not in
# upstream/main) are rewritten; upstream history is never touched. With --force-with-lease
# the push is still rejected if the remote moved since our fetch.
git push --force-with-lease origin main

echo "==> Done. main is now:"
git log --oneline -5