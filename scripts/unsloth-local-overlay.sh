#!/bin/bash
# Re-apply this fork to the desktop Studio backend as an editable overlay, so the
# app's managed repair re-installs THIS code instead of pulling a newer official
# backend from PyPI over it.
#
#   Run after any repair you distrust, or any time the app lost its fork features:
#     scripts/unsloth-local-overlay.sh
#
# Why an editable overlay survives the repair (the version-match trap):
#   On launch the desktop preflight compares the venv's recorded manifest
#   package_version with the installed dist-info version; any mismatch runs the
#   full installer, whose setup.sh then fetches PyPI's latest unsloth whenever
#   the installed version is merely older. A wheel-installed fork (2026.10.11)
#   loses that race to PyPI (2026.12.3) and the fork is gone after one relaunch.
#   An editable install (pip install -e) keeps the version AND, because the
#   CLI's `unsloth studio update` resolves its installer from the editable
#   package root (this checkout), every repair re-runs setup.sh --local, which
#   re-applies this overlay instead of touching the network.
#
# Usage: scripts/unsloth-local-overlay.sh [path-to-checkout]
#   Defaults to the checkout containing this script (run from a worktree or clone).

set -euo pipefail

REPO_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
STUDIO_HOME="${UNSLOTH_STUDIO_HOME:-$HOME/.unsloth/studio}"
VENV="$STUDIO_HOME/unsloth_studio"
PY="$VENV/bin/python"

die() { echo "error: $*" >&2; exit 1; }

[ -x "$PY" ] || die "no studio venv at $VENV (is the desktop app installed?)"
[ -f "$REPO_DIR/studio/setup.sh" ] || die "$REPO_DIR is not an unsloth checkout"
[ -d "$REPO_DIR/studio/frontend/dist" ] || {
    echo "==> Building the frontend (needed: the UI is served from this checkout)"
    (cd "$REPO_DIR/studio/frontend" && npm ci --no-fund --no-audit && npm run build) ||
        die "frontend build failed"
}

echo "==> Quitting the desktop app if it is running"
osascript -e 'tell application "ai.unsloth.studio" to quit' 2>/dev/null || true
# The launch agent relaunches it; stop that too so the overlay is not raced.
RUNNING="$(ps ax -o pid,command | grep '[u]nsloth-studio' | awk '{print $1}' || true)"
[ -z "$RUNNING" ] || kill $RUNNING 2>/dev/null || true
sleep 3

echo "==> Overlaying $REPO_DIR editable into $VENV"
( cd "$REPO_DIR" && \
  STUDIO_LOCAL_INSTALL=1 STUDIO_LOCAL_REPO="$REPO_DIR" \
  "$PY" -m studio.install_python_stack )

# The uninstaller can leave a stub site-packages/studio (backend/core, backend/plugins
# data dirs) whose namespace package shadows the editable finder.
SP="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
if [ -d "$SP/studio" ] && [ ! -f "$SP/studio/__init__.py" ]; then
    echo "==> Removing stub $SP/studio left by the uninstaller"
    rm -rf "$SP/studio"
fi

echo "==> Verifying"
( cd "$REPO_DIR/studio/backend" && "$PY" -c "
import routes.claude_desktop as m
assert 'unsloth' in m.__file__ or m.__file__.startswith('$REPO_DIR'), m.__file__
print('  claude_desktop route:', m.__file__)
" ) || die "verification failed"

echo "==> Restarting the app"
launchctl kickstart -k "gui/$(id -u)/Unsloth" 2>/dev/null || open -a /Applications/Unsloth.app

echo "Done. Settings > Agents should show the Desktop apps section."
