#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
# Runs an apt-using command (or playwright install --with-deps) with per-attempt timeouts and retries.
set -uo pipefail

ATTEMPTS="${RETRY_ATTEMPTS:-3}"
ATTEMPT_TIMEOUT="${RETRY_ATTEMPT_TIMEOUT:-480}"
APT_LOCKS="/var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock /var/cache/apt/archives/lock"
APT_TIMEOUT="${APT_ACQUIRE_TIMEOUT:-20}"
APT_RETRIES="${APT_ACQUIRE_RETRIES:-3}"
APT_CONF="/etc/apt/apt.conf.d/99-unsloth-ci-fail-fast"

if [ "$#" -eq 0 ]; then
  echo "::error::retry-with-apt-lock.sh needs a command to run" >&2
  exit 2
fi

have_fuser() { command -v fuser > /dev/null 2>&1; }

# Global, so apt run by `playwright install --with-deps` fails fast too.
configure_apt_fail_fast() {
  [ -d /etc/apt/apt.conf.d ] || return 0
  conf="Acquire::Retries \"${APT_RETRIES}\";
Acquire::http::Timeout \"${APT_TIMEOUT}\";
Acquire::https::Timeout \"${APT_TIMEOUT}\";
Acquire::ftp::Timeout \"${APT_TIMEOUT}\";"
  if ! printf '%s\n' "$conf" | sudo tee "$APT_CONF" > /dev/null 2>&1; then
    echo "::warning::could not write ${APT_CONF}; apt keeps its 120s idle timeout"
    return 0
  fi
  echo "apt configured to fail fast: ${APT_TIMEOUT}s transfer timeout, ${APT_RETRIES} internal retries"
}

held_apt_locks() {
  held=""
  for lock in $APT_LOCKS; do
    [ -e "$lock" ] || continue
    if sudo fuser "$lock" > /dev/null 2>&1; then
      held="$held $lock"
    fi
  done
  printf '%s' "$held"
}

release_apt_locks() {
  if ! have_fuser; then
    echo "::warning::fuser unavailable; cannot wait on the apt locks, retrying blind"
    sleep 15
    return 0
  fi
  for _ in $(seq 1 24); do
    holding="$(held_apt_locks)"
    [ -n "$holding" ] || return 0
    sleep 5
  done
  holding="$(held_apt_locks)"
  [ -n "$holding" ] || return 0
  echo "::warning::still held after 120s, terminating the holders:${holding}"
  for lock in $holding; do
    sudo fuser -k "$lock" > /dev/null 2>&1 || true
  done
  sleep 5
}

# apt fails over only on errors, so a slow mirror never times out (runner-images #14823).
APT_MIRRORS="${APT_MIRRORS_FILE:-/etc/apt/apt-mirrors.txt}"
MIRROR_PROBE_SECONDS="${APT_MIRROR_PROBE_SECONDS:-5}"

mirror_urls() {
  grep -vE '^[[:space:]]*(#|$)' "$APT_MIRRORS" 2> /dev/null | awk '{print $1}'
}

probe_mirror() {
  speed="$(curl -sS -o /dev/null --max-time "$MIRROR_PROBE_SECONDS" -w '%{speed_download}' \
    "${1%/}/dists/${2}/main/binary-${3}/Packages.gz" 2> /dev/null)"
  speed="${speed%%.*}"
  case "$speed" in '' | *[!0-9]*) speed=0 ;; esac
  printf '%s' "$speed"
}

write_mirrors() {
  body=""
  n=0
  for url in "$@"; do
    n=$((n + 1))
    body="${body}${url}	priority:${n}
"
  done
  if ! printf '%s' "$body" | sudo tee "$APT_MIRRORS" > /dev/null 2>&1; then
    echo "::warning::could not rewrite ${APT_MIRRORS}; apt keeps its mirror order"
    return 1
  fi
}

MIRROR_MARKER="${RUNNER_TEMP:-/tmp}/unsloth-apt-mirror-ranked"

prefer_fast_apt_mirror() {
  [ "${APT_PREFER_FAST_MIRROR:-1}" = "1" ] || return 0
  [ -f "$APT_MIRRORS" ] && command -v curl > /dev/null 2>&1 || return 0
  [ -e "$MIRROR_MARKER" ] && return 0
  : > "$MIRROR_MARKER" 2> /dev/null || true
  urls="$(mirror_urls)"
  [ -n "$urls" ] || return 0
  codename="$(. /etc/os-release 2> /dev/null && printf '%s' "${VERSION_CODENAME:-}")"
  arch="$(dpkg --print-architecture 2> /dev/null || echo amd64)"
  [ -n "$codename" ] || return 0
  # Here-strings: under pipefail, `printf | grep -q` can read a match as a miss.
  if grep -q 'archive\.ubuntu\.com/ubuntu' <<< "$urls" \
    && ! grep -qE '^https?://archive\.ubuntu\.com/ubuntu/?$' <<< "$urls"; then
    urls="$(printf '%s\nhttp://archive.ubuntu.com/ubuntu/' "$urls")"
  fi
  ranked=""
  for url in $urls; do
    speed="$(probe_mirror "$url" "$codename" "$arch")"
    echo "apt mirror ${url}: $((speed / 1024)) KB/s"
    ranked="${ranked}${speed} ${url}
"
  done
  # shellcheck disable=SC2046  # one URL per word
  write_mirrors $(printf '%s' "$ranked" | sort -k1,1nr -s | awk '{print $2}') \
    && echo "apt mirror order: $(mirror_urls | tr '\n' ' ')"
}

demote_apt_mirror() {
  [ "${APT_PREFER_FAST_MIRROR:-1}" = "1" ] && [ -f "$APT_MIRRORS" ] || return 0
  urls="$(mirror_urls)"
  [ "$(printf '%s\n' "$urls" | wc -l)" -gt 1 ] || return 0
  first="$(printf '%s\n' "$urls" | head -n 1)"
  # shellcheck disable=SC2046
  write_mirrors $(printf '%s\n' "$urls" | tail -n +2) "$first" \
    && echo "apt mirror ${first} moved last for the retry"
}

# timeout signals only sudo, so an orphaned apt-get keeps the dpkg lock.
stop_orphaned_apt() {
  sudo pkill -TERM -x apt-get > /dev/null 2>&1 || true
  sudo pkill -TERM -x apt > /dev/null 2>&1 || true
  sleep 2
}

# Mirrors publish amd64v3 after baseline, so installs can 404 (runner-images #15409).
APT_VARIANT_CONF="${APT_VARIANT_CONF:-/etc/apt/apt.conf.d/zz-unsloth-ci-baseline-arch}"

use_baseline_apt_arch() {
  [ "${APT_BASELINE_ARCH:-1}" = "1" ] || return 0
  [ -d "$(dirname "$APT_VARIANT_CONF")" ] && command -v apt-config > /dev/null 2>&1 || return 0
  variants="$(apt-config dump 2> /dev/null \
    | sed -n 's/^APT::Architecture-Variants[: ]*"\([^"]\{1,\}\)";$/\1/p' | paste -sd' ')"
  [ -n "$variants" ] || return 0
  # zz- sorts after the image's file, so #clear wins.
  if ! printf '#clear APT::Architecture-Variants;\n' | sudo tee "$APT_VARIANT_CONF" > /dev/null 2>&1; then
    echo "::warning::could not write ${APT_VARIANT_CONF}; apt keeps the ${variants} variant"
    return 0
  fi
  echo "apt architecture variant ${variants} cleared; each attempt refreshes the indexes first until one succeeds"
  BASELINE_REFRESHED="${RUNNER_TEMP:-/tmp}/unsloth-apt-baseline-refreshed.$$"
  rm -f "$BASELINE_REFRESHED"
}

# Runs inside the attempt's timeout so callers' budgets hold; plain update exits 0 on fetch failures.
REFRESH_THEN_RUN='if [ ! -e "$0" ]; then
  if sudo apt-get update -qq --error-on=any; then : > "$0"
  else echo "::warning::apt-get update after clearing the apt architecture variant failed"; fi
fi
exec "$@"'

# A killed attempt can leave dpkg interrupted; repair only after release_apt_locks.
REPAIR_THEN_RUN='if ! sudo dpkg --configure -a; then
  echo "::warning::dpkg --configure -a failed; this attempt may stop at an interrupted dpkg"
fi
exec "$@"'

prefer_fast_apt_mirror
configure_apt_fail_fast
use_baseline_apt_arch

for attempt in $(seq 1 "$ATTEMPTS"); do
  rc=0
  run=("$@")
  if [ -n "${BASELINE_REFRESHED:-}" ]; then
    run=(bash -c "$REFRESH_THEN_RUN" "$BASELINE_REFRESHED" "${run[@]}")
  fi
  if [ "$attempt" -gt 1 ]; then
    run=(bash -c "$REPAIR_THEN_RUN" repair-dpkg "${run[@]}")
  fi
  timeout --signal=TERM --kill-after=30 "$ATTEMPT_TIMEOUT" "${run[@]}" || rc=$?
  if [ "$rc" -eq 0 ]; then
    [ "$attempt" -gt 1 ] && echo "::notice::succeeded on attempt ${attempt}"
    exit 0
  fi

  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    reason="did not finish within ${ATTEMPT_TIMEOUT}s"
  else
    reason="exited with status ${rc}"
  fi
  echo "::warning::attempt ${attempt}/${ATTEMPTS} of '$*' ${reason}"

  [ "$attempt" -ge "$ATTEMPTS" ] && break
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    stop_orphaned_apt
  fi
  demote_apt_mirror
  release_apt_locks
done

if [ -n "${BASELINE_REFRESHED:-}" ] && [ ! -e "$BASELINE_REFRESHED" ]; then
  sudo rm -f "$APT_VARIANT_CONF" > /dev/null 2>&1 || true
  echo "::warning::the baseline index refresh never succeeded; apt keeps the ${variants} variant"
fi
echo "::error::'$*' failed ${ATTEMPTS} times; the attempt warnings above say which way each one went"
exit 1
