#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# Runs as root inside a freshly imported WSL2 distro: installs bubblewrap and the Linux sandbox test
# dependencies, then runs the bwrap suites as an unprivileged user, as Studio runs under WSL.
# Usage: sandbox_wsl_leg.sh <checkout path inside WSL> <output dir inside WSL> <test globs...>
set -euo pipefail
src="$1"
out="$2"
shift 2

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates python3 python3-venv bubblewrap
uname -a
echo "max_user_namespaces=$(cat /proc/sys/user/max_user_namespaces 2>/dev/null || echo absent)"
if [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null || echo 0)" = "1" ]; then
  apt-get install -y -qq --no-install-recommends apparmor apparmor-profiles || true
  [ -f /etc/apparmor.d/bwrap-userns-restrict ] || install -m 644 /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/ || true
  apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict || true
fi

id tester >/dev/null 2>&1 || useradd -m -s /bin/bash tester
# Off /mnt: drvfs is not a Linux filesystem, and Studio's sandbox root lives on the distro's ext4.
work=/home/tester/repo
rm -rf "${work:?}"
mkdir -p "$work/studio" "$work/tests"
cp -r "$src/studio/backend" "$work/studio/"
cp -r "$src/tests/_shared" "$work/tests/"
cp "$src/pyproject.toml" "$work/"
chown -R tester:tester "$work"

if su tester -c 'bwrap --ro-bind / / --unshare-user true'; then
  echo "bubblewrap can build a sandbox inside WSL2"
else
  echo "::warning::bubblewrap cannot build a sandbox inside WSL2; the live gate will fail"
fi

# pytest 9.2.0 breaks later monkeypatch undo of torch config; same cap as studio-backend-ci.yml.
su - tester -c "python3 -m venv ~/venv && ~/venv/bin/python -m pip install -q 'pytest<9.2' pytest-timeout structlog filelock psutil huggingface_hub httpx pydantic"

tests="$*"
set +e
su - tester -c "cd $work/studio/backend && shopt -s nullglob && files=($tests) && \
  ~/venv/bin/python -m pytest -o addopts= -p no:cacheprovider -q -rs --timeout=600 \
  --junitxml=$work/sbx-junit.xml \"\${files[@]}\""
rc=$?
set -e
mkdir -p "$out"
cp "$work/sbx-junit.xml" "$out/" || true
exit "$rc"
