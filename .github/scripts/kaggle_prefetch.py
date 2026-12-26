# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Load by path, never with a plain import: both script dirs ship clashing build_kernel.py and report.py."""

from __future__ import annotations

# Sentinel the driver and reporters grep for: one record per repo, on its own line.
PREFETCH_SENTINEL = "KAGGLE_CI_PREFETCH"


def _normalise(repos):
    """A bare string means the whole repo, every quant included; pass patterns for repos with variants."""
    out = []
    for entry in repos:
        if isinstance(entry, str):
            out.append((entry, None))
            continue
        repo, patterns = entry
        out.append((repo, list(patterns) if patterns else None))
    return out


def prefetch_cell(
    repos: list,
    *,
    hf_home: str | None = None,
    attempt_timeout: int = 900,
    total_timeout: int = 1800,
) -> str:
    """Order matters: put the repo with the longest lead time first. hf_home None leaves HF_HOME untouched."""
    # repr(), not json.dumps(): this is Python source, and json's `null` is a NameError at run time.
    return f'''
import json, os, threading, time

_REPOS = {_normalise(repos)!r}
_HF_HOME = {hf_home!r}
_ATTEMPT_TIMEOUT = {attempt_timeout}
_TOTAL_TIMEOUT = {total_timeout}
_DEADLINE = time.time() + _TOTAL_TIMEOUT

if _HF_HOME:
    os.environ["HF_HOME"] = _HF_HOME


def _repo_bytes(repo):
    """Size of THIS repo's directory in the hub cache.

    Measured rather than taken from the return value, because
    `snapshot_download` reports a path and not a transfer size, and a repo that
    was ALREADY warm has to read as zero new bytes rather than as its own size
    or every rerun looks like a full download.

    Scoped to the one repo rather than differencing the whole cache, for two
    reasons. The cheap one: walking a cache holding a 12 GB model, twice per
    repo, is real time charged to the very measurement it is taking. The one
    that matters: the legs are downloading into this same cache CONCURRENTLY,
    so a whole-cache delta silently credits their bytes to this lane and
    reports a download rate the Hub never delivered.

    Counted ONCE per blob. A hub snapshot is a tree of symlinks into `blobs/`,
    so `os.stat` follows the link and the same bytes are then counted again
    under the blob's own name -- roughly 2x, which is not a rounding error in a
    number whose whole purpose is a MB/s rate. `lstat` measures the link
    itself, and the inode set also collapses hardlinks, which is what a
    filesystem without symlink support gives instead.
    """
    root = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    folder = "models--" + repo.replace("/", "--")
    total = 0
    seen = set()
    for dirpath, _dirnames, filenames in os.walk(
        os.path.join(root, "hub", folder), followlinks = False
    ):
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            try:
                info = os.lstat(path)
            except OSError:
                continue
            key = (info.st_dev, info.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += info.st_size
    return total


def _attempt(repo, patterns, disable_xet):
    """One `snapshot_download`, in a thread, under a wall-clock watchdog.

    The watchdog is the point, and it is not the same thing as a retry. Xet
    classifies 408/429/5xx as transient and retries them itself with backoff
    (5 attempts, 3s base, a six-minute cap per delay), so a throttled or
    stalling transfer can sit inside ONE call for many minutes without ever
    raising anything for an ordinary `except` to catch. There are documented
    cases of Xet stalling where classic HTTP ran at line speed. So an attempt
    that stops making progress has to be abandoned on the clock and retried on
    a DIFFERENT transport; retrying the same stalling transport is how a retry
    loop turns into a way to spend the whole session.

    The thread is left running (daemon) rather than killed -- Python cannot
    kill it -- and its bytes are not lost: since huggingface_hub 1.18.0 each
    file lands through a process-unique temporary and an atomic move, and the
    files it already completed stay valid in the cache for the next attempt.
    """
    env_backup = os.environ.get("HF_HUB_DISABLE_XET")
    if disable_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    box = {{}}

    def _run():
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo, allow_patterns=patterns)
            box["ok"] = True
        except BaseException as exc:  # noqa: BLE001
            box["error"] = f"{{type(exc).__name__}}: {{exc}}"

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    budget = min(_ATTEMPT_TIMEOUT, max(1.0, _DEADLINE - time.time()))
    t.join(budget)
    if env_backup is None:
        os.environ.pop("HF_HUB_DISABLE_XET", None)
    else:
        os.environ["HF_HUB_DISABLE_XET"] = env_backup
    if t.is_alive():
        return False, f"no result within {{budget:.0f}}s"
    if box.get("ok"):
        return True, None
    return False, box.get("error", "unknown")


def prefetch_all():
    for repo, patterns in _REPOS:
        started = time.time()
        before = _repo_bytes(repo)
        ok, error, transport, attempts = False, None, None, 0
        # Time inside the attempt that WORKED, separately from the wall clock
        # of the whole repo. They differ by the backoff sleeps and the failed
        # attempts, and conflating them corrupts the one number this lane
        # exists to produce: a run that retried twice would report its 12 GB as
        # having taken 9s longer than it did and understate the achieved rate
        # accordingly. `seconds` is what the SCHEDULE waits for; `download_
        # seconds` is how fast the Hub actually was.
        download_seconds = None
        # Last attempt forces classic HTTP. The first two keep whatever
        # transport the hub chose (Xet when the repo has Xet metadata and
        # hf_xet is installed, which since huggingface_hub 0.32 is the default
        # and is therefore live here whether or not anyone chose it).
        _plan = (False, False, True)
        for _i, disable_xet in enumerate(_plan):
            if time.time() >= _DEADLINE:
                error = "the prefetch budget was spent before this repo"
                break
            attempts += 1
            _t0 = time.time()
            ok, error = _attempt(repo, patterns, disable_xet)
            transport = "http" if disable_xet else "auto"
            if ok:
                download_seconds = round(time.time() - _t0, 1)
                break
            print(f"{PREFETCH_SENTINEL}_RETRY " + json.dumps(
                {{"repo": repo, "attempt": attempts, "error": str(error)[:300]}}),
                flush=True)
            # Backoff only when something will actually follow it. Sleeping
            # after the LAST attempt buys nothing -- there is no retry left to
            # space out -- and it is the difference between this lane giving up
            # in 9s and giving up in 18s, per repo, on the path where the
            # network is already known to be unhappy.
            #
            # Bounded by what is LEFT of the budget too, not just by the curve:
            # a lane already at its deadline that still sleeps 15s is spending
            # session time to accomplish nothing.
            if _i + 1 < len(_plan):
                time.sleep(max(0.0, min(15.0, 3.0 * attempts, _DEADLINE - time.time())))
        seconds = round(time.time() - started, 1)
        moved = max(0, _repo_bytes(repo) - before)
        print(f"{PREFETCH_SENTINEL} " + json.dumps({{
            "repo": repo, "ok": bool(ok), "seconds": seconds,
            "download_seconds": download_seconds, "bytes": moved,
            "mb_per_s": (round(moved / 1e6 / download_seconds, 1)
                         if download_seconds else None),
            # Reported so an over-narrow filter is visible rather than silent.
            # A pattern that matches nothing downloads nothing, reports ok and
            # leaves the payload to fetch the model itself -- a prefetch that
            # looks perfect and does nothing. `bytes` next to `patterns` is
            # what makes that readable in the summary.
            "patterns": patterns,
            "transport": transport, "attempts": attempts,
            "error": None if ok else str(error)[:300],
        }}), flush=True)


# Never raises. A prefetch is an optimisation: the payload that wants the model
# still downloads it for itself, so a failure here costs seconds, and letting
# it propagate would invent a way for the kernel to go red for something that
# is not under test.
try:
    prefetch_all()
except BaseException as exc:  # noqa: BLE001
    print(f"{PREFETCH_SENTINEL}_ABORTED " + json.dumps(
        {{"error": f"{{type(exc).__name__}}: {{exc}}"}}), flush=True)
'''
