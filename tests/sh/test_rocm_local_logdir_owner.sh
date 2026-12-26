#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# The container later runs a LOG_DIR script as root.
set -u
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
STUB="$(mktemp -d)"; trap 'rm -rf "${STUB:?}"' EXIT
printf '#!/bin/sh\necho REACHED_DOCKER; exit 1\n' > "$STUB/docker"; chmod +x "$STUB/docker"
FOREIGN=/tmp
[[ -O "$FOREIGN" ]] && { echo "SKIP: running as the owner of $FOREIGN"; exit 0; }
out="$(PATH="$STUB:$PATH" bash "$HERE/docker/test_locally-rocm.sh" --skip-build --skip-notebook --log-dir "$FOREIGN" 2>&1)"
if grep -q REACHED_DOCKER <<<"$out"; then echo "FAIL: ran with a foreign-owned LOG_DIR"; exit 1; fi
grep -q "not owned by" <<<"$out" || { echo "FAIL: unexpected output: $out"; exit 1; }
OWN="$STUB/logs"
out="$(PATH="$STUB:$PATH" bash "$HERE/docker/test_locally-rocm.sh" --skip-build --skip-notebook --log-dir "$OWN" 2>&1)"
grep -q REACHED_DOCKER <<<"$out" || { echo "FAIL: own LOG_DIR refused: $out"; exit 1; }
(( (8#$(stat -c %a "$OWN") & 8#022) == 0 )) || { echo "FAIL: own dir writable by others"; exit 1; }
echo PASS
