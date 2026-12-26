# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Exit 0 with verdict=infra means the test never ran or its result never got back."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import atexit
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gate import GONE_MARKERS  # noqa: E402

API_ROOT = "https://www.kaggle.com/api/v1"
RESULT_PREFIX = "T4_SMOKE_REPORT "


def failed_payload_names(failing: list) -> str:
    return ", ".join(str(r.get("label") or r.get("payload") or "?") for r in failing)


OUTPUT_SUFFIX = "_output.ipynb"

TERMINAL_OK = {"COMPLETE"}
TERMINAL_BAD = {"ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"}

_STATUS_RE = re.compile(r"KernelWorkerStatus\.(?P<status>[A-Z_]+)")

# gate.py's OWN_KERNEL_PREFIX must keep matching SLUG_PREFIX.
SLUG_PREFIX = "unsloth-t4-ci-"

# Read back by the collector; one char each to fit Kaggle's slug limit.
KIND_CODES = {"notebook": "n", "studio": "s"}
CODE_KINDS = {v: k for k, v in KIND_CODES.items()}

# Legacy 8-hex slugs are still ours and must be reaped.
SLUG_SHA_LEN = 12
# Slot 2 is encoded before the uid; absent means slot 1.
CI_SLUG_RE = re.compile(
    r"^(?:(?P<owner>[^/]+)/)?"
    + re.escape(SLUG_PREFIX)
    + r"(?:(?P<kind>[a-z])(?P<sha>[0-9a-f]{8,40})-(?P<slot>[2-9])?(?P<uid>[0-9a-f]{4})"
    r"|(?P<legacy>[0-9a-f]{8}))$"
)


def parse_slug(slug: str) -> dict | None:
    """None if unrecognised: the collector deletes what it matches on a shared account."""
    match = CI_SLUG_RE.match(slug or "")
    if match is None:
        return None
    return {
        "owner": match.group("owner"),
        "kind": CODE_KINDS.get(match.group("kind") or "", None),
        "sha": match.group("sha"),
        "slot": match.group("slot") or "1",
        "legacy": match.group("legacy") is not None,
    }


def slug_name(
    kind: str = "",
    commit_sha: str = "",
    slot: str = "1",
) -> str:
    code = KIND_CODES.get(kind, "")
    sha = (commit_sha or "").strip().lower()[:SLUG_SHA_LEN]
    slot = str(slot or "1").strip()
    mark = slot if len(slot) == 1 and slot in "23456789" else ""
    if code and len(sha) == SLUG_SHA_LEN and all(c in "0123456789abcdef" for c in sha):
        return f"{SLUG_PREFIX}{code}{sha}-{mark}{uuid.uuid4().hex[:4]}"
    return f"{SLUG_PREFIX}{uuid.uuid4().hex[:8]}"


PUSH_ATTEMPTS = 4
PUSH_BACKOFF_SEC = 45

# The workflow's job timeout is derived from this; exceeding it is retryable.
PUSH_SUBPROCESS_TIMEOUT_SEC = 600

# Kaggle returns HTML for 429/503, which the client reports as a JSON decode error.
THROTTLED_PUSH = (
    "expecting value: line 1 column 1",
    "429",
    "too many requests",
    "502",
    "503",
    "service unavailable",
    "bad gateway",
    "timed out",
    "connection reset",
    "connection aborted",
)

CAPACITY_MARKERS = (
    "maximum batch gpu session count",
    "session count of 2 reached",
    "toomanyassignments",
    "precondition failed",
    "412",
    "no accelerator quota",
    "no quota for",
)

# The Kaggle client has no per-call timeout, so this is its only bound.
SOCKET_TIMEOUT_SEC = 120

# Transient 5xx look like permanent refusals, so tolerate several in a row.
MAX_CONSECUTIVE_UNKNOWN = 10

# The job timeout is derived from these; the harness suite recomputes it.
DELETE_ATTEMPTS = 3
DELETE_BACKOFF_SEC = 5
DELETE_SUBPROCESS_TIMEOUT_SEC = 180

# One budget for all evidence, so the job deadline can be derived.
EVIDENCE_BUDGET_SEC = 600
OUTPUT_PAGE_LIMIT = 20
READ_CHUNK_BYTES = 1 << 16


def worst_case_seconds(
    max_wait: int,
    kernels: int,
    dispatch: bool = False,
) -> int:
    """Count every phase: the job deadline and the quota the gate reserves use this."""
    one_delete = DELETE_ATTEMPTS * DELETE_SUBPROCESS_TIMEOUT_SEC + sum(
        DELETE_BACKOFF_SEC * 2**i for i in range(DELETE_ATTEMPTS - 1)
    )
    per_push = (
        PUSH_ATTEMPTS * PUSH_SUBPROCESS_TIMEOUT_SEC
        + sum(PUSH_BACKOFF_SEC * 2**i for i in range(PUSH_ATTEMPTS - 1))
        + (PUSH_ATTEMPTS - 1) * one_delete
    )
    if dispatch:
        # Dispatch exits after pushing, so later phases are not counted.
        return kernels * per_push
    return (
        max(kernels * per_push, max_wait)
        + EVIDENCE_BUDGET_SEC
        + kernels * PUSH_ATTEMPTS * one_delete
    )


_STDOUT_FD = 1

# Once set, stdout writes must neither block nor raise, or kernel cleanup is stranded.
_IN_SIGNAL_HANDLER = False


def _writable(fd: int) -> bool:
    try:
        return bool(select.select([], [fd], [], 0)[1])
    except BaseException:  # noqa: BLE001
        return False


def _line_from_signal(line: str) -> None:
    """In a signal handler, print can raise a reentrant call error or block on a full pipe."""
    if not _writable(_STDOUT_FD):
        return
    try:
        _emit(line)
    except BaseException:  # noqa: BLE001 -- a log line may never decide whether we die
        try:
            os.write(_STDOUT_FD, (line + "\n").encode("utf-8", "replace"))
        except BaseException:  # noqa: BLE001
            pass


def _emit(line: str) -> None:
    print(line, flush = True)


def _write_line(line: str) -> None:
    if not _IN_SIGNAL_HANDLER:
        _emit(line)
        return
    _line_from_signal(line)


def _log(msg: str) -> None:
    _write_line(f"[launch] {msg}")


def _log_from_signal(msg: str) -> None:
    _line_from_signal(f"[launch] {msg}")


def _out(key: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding = "utf-8") as fh:
            if "\n" in value:
                delim = f"ghadelim{uuid.uuid4().hex}"
                fh.write(f"{key}<<{delim}\n{value}\n{delim}\n")
            else:
                fh.write(f"{key}={value}\n")


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return re.sub(r"-{2,}", "-", s)[:50].strip("-")


def _api():
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def username_of(api) -> str | None:
    """Deleting under the wrong account name reaps nothing while the real kernel keeps billing."""
    try:
        return api.config_values.get(api.CONFIG_NAME_USER) or None
    except Exception:  # noqa: BLE001
        return None


# Pushed, undeleted kernels, reclaimed after kill -9; live pids' entries are kept.
INFLIGHT = (
    Path(os.environ.get("UNSLOTH_WORKSPACE") or Path(__file__).resolve().parents[3])
    / "logs"
    / "kaggle_inflight.json"
)


def _inflight_read() -> list[dict]:
    try:
        data = json.loads(INFLIGHT.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _inflight_write(entries: list[dict]) -> None:
    try:
        INFLIGHT.parent.mkdir(parents = True, exist_ok = True)
        INFLIGHT.write_text(json.dumps(entries, indent = 1), encoding = "utf-8")
    except OSError:
        pass


def _inflight_add(slug: str, owner: str | None = None) -> None:
    """Record the owner: a token for one account cannot delete another account's kernel."""
    entries = [e for e in _inflight_read() if e.get("slug") != slug]
    entry = {"slug": slug, "pid": os.getpid(), "at": time.time()}
    owner = owner or (slug.split("/", 1)[0] if "/" in slug else None)
    if owner:
        entry["owner"] = owner
    entries.append(entry)
    _inflight_write(entries)


def _inflight_drop(slug: str) -> None:
    _inflight_write([e for e in _inflight_read() if e.get("slug") != slug])


def _inflight_mark_kept(slug: str) -> None:
    """Without the flag, the next launcher sees a dead owner and deletes the kernel."""
    entries = _inflight_read()
    for entry in entries:
        if entry.get("slug") == slug:
            entry["keep"] = True
    _inflight_write(entries)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, TypeError):
        return True  # unknown: assume alive, deleting is the costly error
    return True


def sweep_orphans(owner: str | None = None) -> list[str]:
    entries = _inflight_read()
    if not entries:
        return []
    keep: list[dict] = []
    reclaimed: list[str] = []
    for entry in entries:
        slug, pid = entry.get("slug"), entry.get("pid")
        if not slug:
            continue
        if entry.get("keep"):
            keep.append(entry)
            continue
        entry_owner = entry.get("owner") or (slug.split("/", 1)[0] if "/" in slug else None)
        if owner and entry_owner and entry_owner != owner:
            keep.append(entry)
            _log(
                f"leaving orphan {slug} filed: it belongs to {entry_owner} and this "
                f"job holds {owner}, so this token cannot delete it"
            )
            continue
        if isinstance(pid, int) and _pid_alive(pid) and pid != os.getpid():
            keep.append(entry)
            continue
        if pid == os.getpid():
            keep.append(entry)
            continue
        try:
            proc = subprocess.run(
                ["kaggle", "kernels", "delete", slug, "-y"],
                capture_output = True,
                text = True,
                timeout = 180,
            )
        except Exception:  # noqa: BLE001
            keep.append(entry)
            continue
        # A nonzero exit does not raise; keep the entry unless the delete succeeded.
        if proc.returncode == 0:
            reclaimed.append(slug)
        else:
            _log(f"could not delete orphan {slug} (rc={proc.returncode}); keeping the record")
            keep.append(entry)
    _inflight_write(keep)
    return reclaimed


def _pushed(ok: bool, reason: str, out: str, attempted: list[str]) -> dict:
    """A failed attempt may still have landed, so its slugs are reported for cleanup."""
    return {"ok": ok, "reason": reason, "detail": out.strip()[:400], "attempts": attempted}


def push(
    notebook: Path,
    user: str,
    kernel_timeout_sec: int,
    accelerator: str = "NvidiaTeslaT4",
    attempted: list[str] | None = None,
    kind: str = "",
    commit_sha: str = "",
    slot: str = "1",
) -> dict:
    """Fresh slug per attempt: re-pushing an id starts a second session while the first runs."""
    attempted = [] if attempted is None else attempted

    def _discard(slug: str) -> None:
        if not delete_kernel(slug):
            _log(f"could not discard the previous push attempt {slug}")

    workdir = Path(tempfile.mkdtemp(prefix = "kaggle-t4-ci-"))
    try:
        out = ""
        for attempt in range(PUSH_ATTEMPTS):
            if attempted:
                _discard(attempted[-1])
            name = slug_name(kind, commit_sha, slot)
            # The slug derives from the title, so assert the round trip.
            title = name.replace("-", " ")
            assert _slugify(title) == name, f"title {title!r} slugifies to {_slugify(title)!r}"
            attempted.append(f"{user}/{name}")

            for stale in workdir.glob("*.ipynb"):
                stale.unlink()
            code_file = workdir / f"{name}.ipynb"
            shutil.copy(notebook, code_file)
            (workdir / "kernel-metadata.json").write_text(
                json.dumps(
                    {
                        "id": f"{user}/{name}",
                        "title": title,
                        "code_file": code_file.name,
                        "language": "python",
                        "kernel_type": "notebook",
                        "is_private": "true",
                        "enable_gpu": "true",
                        "enable_internet": "true",
                        "machine_shape": accelerator,
                        "dataset_sources": [],
                        "competition_sources": [],
                        "kernel_sources": [],
                        "model_sources": [],
                    },
                    indent = 2,
                ),
                encoding = "utf-8",
            )

            try:
                proc = subprocess.run(
                    [
                        "kaggle",
                        "kernels",
                        "push",
                        "-p",
                        str(workdir),
                        "--accelerator",
                        accelerator,
                        "-t",
                        str(kernel_timeout_sec),
                    ],
                    capture_output = True,
                    text = True,
                    timeout = PUSH_SUBPROCESS_TIMEOUT_SEC,
                )
                out = proc.stdout + proc.stderr
            except subprocess.TimeoutExpired:
                # A timed-out push may still have been accepted.
                out = f"push subprocess exceeded {PUSH_SUBPROCESS_TIMEOUT_SEC}s and was killed; timed out"
                _log(f"push timed out after {PUSH_SUBPROCESS_TIMEOUT_SEC}s ({attempted[-1]})")
                _inflight_add(attempted[-1])
            lowered = out.lower()
            if "successfully pushed" in lowered:
                if "does not resolve to the specified id" in lowered:
                    return _pushed(False, "slug_mismatch", out, attempted)
                _inflight_add(attempted[-1])
                return {"ok": True, "slug": attempted[-1], "attempts": attempted}
            if any(m in lowered for m in CAPACITY_MARKERS):
                return _pushed(False, "at_capacity", out, attempted)
            if attempt + 1 == PUSH_ATTEMPTS or not any(m in lowered for m in THROTTLED_PUSH):
                return _pushed(False, "push_failed", out, attempted)
            delay = PUSH_BACKOFF_SEC * (2**attempt)
            _log(
                f"push looks throttled, retrying in {delay}s "
                f"(attempt {attempt + 1}/{PUSH_ATTEMPTS})"
            )
            time.sleep(delay)
        return _pushed(False, "push_failed", out, attempted)
    finally:
        shutil.rmtree(workdir, ignore_errors = True)


def _already_gone(text: str) -> bool:
    return any(marker in text.lower() for marker in GONE_MARKERS)


def delete_kernel(slug: str, deadline: float | None = None) -> bool:
    """ "404 Client Error: Not Found" from kernels delete confirms absence."""
    for attempt in range(DELETE_ATTEMPTS):
        timeout = DELETE_SUBPROCESS_TIMEOUT_SEC
        if deadline is not None:
            left = deadline - time.time()
            if left <= 0:
                _log(
                    f"delete {slug}: budget spent before attempt {attempt + 1}; left for the next pass"
                )
                return False
            timeout = min(timeout, left)
        try:
            proc = subprocess.run(
                ["kaggle", "kernels", "delete", slug, "-y"],
                capture_output = True,
                text = True,
                timeout = timeout,
            )
        except Exception as exc:  # noqa: BLE001
            _log(f"delete {slug} did not run: {type(exc).__name__}")
        else:
            if proc.returncode == 0:
                return True
            detail = " ".join(f"{proc.stdout} {proc.stderr}".split())
            if _already_gone(detail):
                _log(f"delete {slug}: Kaggle says it is not there, so the slot is free")
                return True
            _log(f"delete {slug} exited {proc.returncode}: {detail[:200]}")
        if attempt + 1 < DELETE_ATTEMPTS:
            time.sleep(DELETE_BACKOFF_SEC * (2**attempt))
    return False


def _slugs_filed(entry: dict) -> list[str]:
    """Includes failed attempts, since Kaggle may have accepted them despite an error."""
    filed = [*(entry.get("attempted") or []), entry.get("slug")]
    return list(dict.fromkeys(s for s in filed if s))


def poll(api, slug: str) -> str:
    try:
        raw = str(getattr(api.kernels_status(slug), "status", ""))
    except Exception as exc:  # noqa: BLE001
        _log(f"status unreadable: {type(exc).__name__}")
        return "UNKNOWN"
    match = _STATUS_RE.search(raw)
    return match.group("status") if match else (raw.strip().upper() or "UNKNOWN")


def wait(api, slug: str, poll_every: int, max_wait: int) -> str:
    deadline = time.time() + max_wait
    unknowns = 0
    last = "UNKNOWN"
    while time.time() < deadline:
        state = poll(api, slug)
        if state != last:
            _log(f"state: {state}")
            last = state
        if state in TERMINAL_OK or state in TERMINAL_BAD:
            return state
        if state == "UNKNOWN":
            unknowns += 1
            if unknowns >= MAX_CONSECUTIVE_UNKNOWN:
                return "UNREADABLE"
        else:
            unknowns = 0
        time.sleep(poll_every)
    return "HARNESS_TIMEOUT"


def _bearer() -> str:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN unset; REST path unavailable")
    return token


def _evidence_deadline(deadline: float | None) -> float:
    return time.time() + EVIDENCE_BUDGET_SEC if deadline is None else deadline


def _time_left(deadline: float, timeout: int) -> int | None:
    remaining = int(deadline - time.time())
    if remaining <= 0:
        return None
    return min(timeout, remaining)


def _clamp_socket(resp, seconds: float) -> None:
    """urlopen's timeout is fixed at open, so re-clamp per chunk to respect the deadline."""
    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    setter = getattr(sock, "settimeout", None)
    if setter is None:
        return
    try:
        setter(max(seconds, 1.0))
    except OSError:
        pass


def _read_within(
    resp,
    deadline: float,
    sink = None,
) -> bytes:
    """urlopen's timeout is per socket operation; a trickling server would outlast the budget."""
    reader = getattr(resp, "read1", None) or resp.read
    chunks: list[bytes] = []
    while True:
        left = deadline - time.time()
        if left <= 0:
            raise TimeoutError("the evidence budget expired while reading the response")
        _clamp_socket(resp, left)
        chunk = reader(READ_CHUNK_BYTES)
        if not chunk:
            break
        if sink is None:
            chunks.append(chunk)
        else:
            sink.write(chunk)
    return b"".join(chunks)


def list_outputs(
    slug: str,
    timeout: int = 120,
    deadline: float | None = None,
) -> dict:
    deadline = _evidence_deadline(deadline)
    user, _, name = slug.partition("/")
    params = {"userName": user, "kernelSlug": name}
    files: list[dict] = []
    log = ""
    truncated = True
    for _ in range(OUTPUT_PAGE_LIMIT):
        call_timeout = _time_left(deadline, timeout)
        if call_timeout is None:
            _log(f"evidence budget spent while listing {slug}")
            break
        url = f"{API_ROOT}/kernels/output?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers = {
                "Authorization": f"Bearer {_bearer()}",
                "User-Agent": "unsloth-kaggle-t4-ci/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout = call_timeout) as resp:
                data = json.loads(_read_within(resp, deadline))
        except TimeoutError:
            _log(f"evidence budget spent while reading a page of {slug}")
            break
        files.extend(f for f in data.get("files") or [] if f.get("fileName"))
        log = log or (data.get("log") or "")
        token = data.get("nextPageToken") or ""
        if not (data.get("hasNextPageToken") and token):
            truncated = False
            break
        params = dict(params, pageToken = token)
    return {"files": files, "log": log, "truncated": truncated}


def _dest_name(file_name: str) -> str:
    """Listed names are untrusted: `../` must not escape the output directory on any platform."""
    name = PureWindowsPath(PurePosixPath(file_name).name).name
    return name or PurePosixPath(file_name).name


def fetch_evidence(
    slug: str,
    outdir: Path,
    timeout: int = 300,
    deadline: float | None = None,
) -> dict:
    """Fetch by direct URL: bulk download streams all of /kaggle/working and can break partway."""
    deadline = _evidence_deadline(deadline)
    outdir.mkdir(parents = True, exist_ok = True)
    listing = list_outputs(slug, timeout = min(timeout, 120), deadline = deadline)
    fetched = []
    truncated = bool(listing.get("truncated"))
    for entry in listing["files"]:
        name = _dest_name(entry["fileName"])
        if not name.endswith(OUTPUT_SUFFIX):
            continue
        url = entry.get("url") or entry.get("urlNullable")
        if not url:
            _log(f"{name} was listed without a download URL; evidence incomplete")
            truncated = True
            continue
        call_timeout = _time_left(deadline, timeout)
        if call_timeout is None:
            _log(f"evidence budget spent; {name} and anything after it were not downloaded")
            truncated = True
            break
        dest = outdir / name
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers = {"User-Agent": "unsloth-kaggle-t4-ci/1.0"})
            with urllib.request.urlopen(req, timeout = call_timeout) as resp, part.open("wb") as fh:
                _read_within(resp, deadline, sink = fh)
            # Publish only after it parses: a killed download can leave a plausible-size file.
            json.loads(part.read_text(encoding = "utf-8", errors = "replace"))
            part.replace(dest)
            fetched.append(dest.name)
        except Exception as exc:  # noqa: BLE001
            _log(f"could not fetch {name}: {type(exc).__name__}")
            part.unlink(missing_ok = True)
            truncated = True
    log_path = outdir / "kernel.log"
    if listing.get("log"):
        log_path.write_text(listing["log"], encoding = "utf-8")
    return {
        "notebooks": fetched,
        "log": log_path.name if log_path.exists() else None,
        "truncated": truncated,
    }


def flatten_kernel_log(raw: str) -> str:
    """Kaggle may return a JSON array of records whose boundaries are not line boundaries."""
    try:
        records = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(records, list):
        return raw
    return "".join(r.get("data", "") for r in records if isinstance(r, dict))


def extract_reports(outdir: Path) -> list[dict]:
    reports: list[dict] = []
    seen: set[str] = set()

    def _consume(text: str) -> None:
        for line in text.splitlines():
            if not line.startswith(RESULT_PREFIX):
                continue
            blob = line[len(RESULT_PREFIX) :].strip()
            try:
                parsed = json.loads(blob)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            key = f"{parsed.get('label')}|{parsed.get('model')}"
            if key in seen:
                continue
            seen.add(key)
            reports.append(parsed)

    for nb_path in sorted(outdir.rglob(f"*{OUTPUT_SUFFIX}")):
        try:
            nb = json.loads(nb_path.read_text(encoding = "utf-8", errors = "replace"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(nb, dict):
            continue
        for cell in nb.get("cells") or []:
            if not isinstance(cell, dict):
                continue
            for output in cell.get("outputs") or []:
                if not isinstance(output, dict):
                    continue
                text = output.get("text") or ""
                if isinstance(text, list):
                    text = "".join(str(t) for t in text)
                if not isinstance(text, str):
                    continue
                _consume(text)
    for log_path in sorted(outdir.rglob("kernel.log")):
        raw = log_path.read_text(encoding = "utf-8", errors = "replace")
        _consume(flatten_kernel_log(raw))
    return reports


def _install_release_handlers(release: Callable[[], None]) -> None:
    atexit.register(release)

    def _release_and_die(signum, _frame):
        # First and outside the try: from here on logging must never block.
        global _IN_SIGNAL_HANDLER
        _IN_SIGNAL_HANDLER = True
        # The re-raise in `finally` is mandatory; returning would exit with main()'s code.
        try:
            _log_from_signal(f"received signal {signum}; deleting kernels before exiting")
            release()
        except BaseException as exc:  # noqa: BLE001
            _log_from_signal(f"release() failed under signal {signum}: {type(exc).__name__}: {exc}")
            try:
                release()
            except BaseException as retry_exc:  # noqa: BLE001
                _log_from_signal(
                    f"release() failed again: {type(retry_exc).__name__}: {retry_exc}. "
                    f"The kernels stay in the registry for the next launcher's sweep"
                )
        finally:
            # Die of the original signal: CI reads exit 0 from a cancelled job as completed.
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    for _sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if _sig is None:
            continue
        try:
            signal.signal(_sig, _release_and_die)
        except (ValueError, OSError, AttributeError):
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--notebook",
        required = True,
        action = "append",
        help = "kernel notebook to push. Repeatable: all of them "
        "are pushed before any of them is waited on",
    )
    ap.add_argument(
        "--user",
        default = "",
        help = "Kaggle account to push under. Defaults to the account the token "
        "authenticates as; when given, it must MATCH that account",
    )
    ap.add_argument("--outdir", required = True)
    ap.add_argument(
        "--expect", type = int, default = 2, help = "payload reports this kernel should produce"
    )
    ap.add_argument(
        "--kernel-timeout-sec",
        type = int,
        default = 3600,
        help = "hard ceiling enforced by KAGGLE on the session",
    )
    ap.add_argument(
        "--max-wait",
        type = int,
        default = 4200,
        help = "wall clock this invocation gives the kernels, measured from BEFORE the first push",
    )
    ap.add_argument("--poll-every", type = int, default = 60)
    ap.add_argument(
        "--keep-kernel", action = "store_true", help = "do not delete the kernel after collecting"
    )
    ap.add_argument(
        "--dispatch",
        action = "store_true",
        help = "push and EXIT, without waiting, collecting or deleting. The kernel "
        "is collected later by collect.py, which finds it by its slug",
    )
    ap.add_argument(
        "--commit-sha",
        default = "",
        help = "the commit under test. Written into the slug, which is the only "
        "record a later collector has of what the result is about",
    )
    ap.add_argument(
        "--kind",
        default = "",
        choices = ("", *KIND_CODES),
        help = "which workflow is dispatching, so the collector knows which "
        "commit status context to report the result under",
    )
    ap.add_argument(
        "--slot",
        default = "1",
        choices = tuple("123456789"),
        help = "the workflow's session slot. Written into the slug when it is not 1, "
        "so a retry of a slot-2 run is recognised as the same session and a slot-2 "
        "dispatch beside slot 1 is not",
    )
    ap.add_argument(
        "--deadline-epoch",
        type = int,
        default = 0,
        help = "unix time at which the CALLER is killed. Nothing is pushed unless "
        "worst_case_seconds() still fits before it. 0 disables the check",
    )
    args = ap.parse_args()

    if args.dispatch:
        args.keep_kernel = True
        if not args.commit_sha or not args.kind:
            ap.error(
                "--dispatch requires --commit-sha and --kind: without both, the "
                "kernel runs and no collector can attribute its result"
            )
        # Must be a commit sha, not a ref: slug_name keeps only hex.
        if not re.fullmatch(r"[0-9a-fA-F]{12,40}", args.commit_sha.strip()):
            ap.error(
                f"--commit-sha must be a hex commit id (12 to 40 characters), got "
                f"{args.commit_sha!r}: a ref cannot be written into the slug, so "
                "the kernel's result could never be attributed to a commit"
            )

    socket.setdefaulttimeout(SOCKET_TIMEOUT_SEC)

    outdir = Path(args.outdir)
    outdir.mkdir(parents = True, exist_ok = True)
    result: dict = {
        "verdict": "infra",
        "reason": "",
        "slug": None,
        "kernel_state": None,
        "reports": [],
    }

    def release() -> None:
        if args.keep_kernel:
            for entry in result.get("kernels") or []:
                for slug in _slugs_filed(entry):
                    _inflight_mark_kept(slug)
            return
        leaked: list[str] = []
        for entry in result.get("kernels") or []:
            done = set(entry.get("released_slugs") or [])
            for slug in _slugs_filed(entry):
                if slug in done:
                    continue
                if delete_kernel(slug):
                    done.add(slug)
                    _inflight_drop(slug)
                else:
                    leaked.append(slug)
                    _log(f"could not delete {slug}; it may keep billing")
            entry["released_slugs"] = sorted(done)
            entry["released"] = all(s in done for s in _slugs_filed(entry))
        result["unreleased"] = leaked
        if leaked:
            # The [launch] prefix breaks annotations and print can block in the signal handler.
            _write_line(
                "::warning title=Kaggle kernels may still be running::"
                + ", ".join(leaked)
                + " could not be deleted, so they may keep billing accelerator "
                "quota until they hit their own ceiling. Delete them by hand."
            )

    _install_release_handlers(release)

    def finish(code: int = 0) -> int:
        release()
        (outdir / "launch_result.json").write_text(json.dumps(result, indent = 2), encoding = "utf-8")
        _out("verdict", result["verdict"])
        _out("reason", result["reason"])
        _out("slug", result["slug"] or "")
        _log(f"verdict={result['verdict']} reason={result['reason']}")
        return code

    def window_fits(after: str) -> bool:
        if not args.deadline_epoch:
            return True
        need = worst_case_seconds(args.max_wait, len(args.notebook), dispatch = args.dispatch)
        left = int(args.deadline_epoch - time.time())
        if left >= need:
            _log(f"{left}s left of the job deadline, worst case {need}s ({after})")
            return True
        result["reason"] = (
            f"only {left}s of the job's deadline are left {after} and this launcher "
            f"can take {need}s, so a push now could be killed during cleanup"
        )
        print(
            "::warning title=Stood down before pushing::"
            f"{after} there were {left}s of the job's deadline left and the launcher's "
            f"worst case is {need}s. Pushing now risks the runner being killed while "
            "kernels are still up, which would bill accelerator quota to their own "
            "ceiling. Nothing was pushed and nothing was learned about this change.",
            flush = True,
        )
        return False

    if not window_fits("after the setup steps"):
        return finish()

    try:
        api = _api()
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        result["reason"] = f"kaggle auth failed: {type(exc).__name__}"
        return finish()

    owner = username_of(api)
    if not owner:
        result["reason"] = "could not determine which Kaggle account this token belongs to"
        return finish()
    if args.user and args.user != owner:
        result["reason"] = (
            f"the account selected upstream ({args.user}) is not the account this token "
            f"authenticates as ({owner}); refusing to push, because a kernel pushed "
            "under one name cannot be deleted under the other"
        )
        return finish()
    args.user = owner
    _log(f"authenticated as {owner}")

    for _slug in sweep_orphans(owner):
        _log(f"reclaimed orphaned kernel {_slug} from a killed launcher")
    # Again: authenticate() hits the network and can consume the remaining window.
    if not window_fits("after authenticating"):
        return finish()

    try:
        # One deadline started before the first push: kernels bill from acceptance.
        deadline = time.time() + args.max_wait

        kernels: list[dict] = []
        # release() reads this same list object, so partial pushes stay visible.
        result["kernels"] = kernels
        for notebook in args.notebook:
            _log(f"pushing {notebook} (kernel ceiling {args.kernel_timeout_sec}s)")
            entry = {
                "notebook": notebook,
                "slug": None,
                # Filled by push() in place, so a raise still leaves accepted kernels visible to cleanup.
                "attempted": [],
                "state": None,
                "push_error": None,
            }
            kernels.append(entry)
            pushed = push(
                Path(notebook),
                args.user,
                args.kernel_timeout_sec,
                attempted = entry["attempted"],
                kind = args.kind,
                commit_sha = args.commit_sha,
                slot = args.slot,
            )
            entry["slug"] = pushed.get("slug")
            entry["push_error"] = (
                None if pushed["ok"] else f"{pushed['reason']}: {pushed.get('detail', '')}"
            )
            if pushed["ok"]:
                _log(f"pushed as {pushed['slug']}")
            else:
                _log(f"push failed for {notebook}: {entry['push_error']}")

        live = [k for k in kernels if k["slug"]]
        if not live:
            result["reason"] = "; ".join(k["push_error"] for k in kernels if k["push_error"])
            return finish()
        result["slug"] = live[0]["slug"]

        if args.dispatch:
            result["verdict"] = "dispatched"
            result["dispatched"] = [{"slug": k["slug"], "notebook": k["notebook"]} for k in live]
            result["commit_sha"] = args.commit_sha
            result["kind"] = args.kind
            result["reason"] = (
                f"{len(live)} kernel(s) pushed and left running: "
                + ", ".join(k["slug"] for k in live)
                + f". The result for {args.commit_sha[:8]} will be posted as a commit "
                "status by the collector, not by this job"
            )
            return finish()

        for entry in live:
            remaining = max(0, int(deadline - time.time()))
            entry["state"] = wait(api, entry["slug"], args.poll_every, remaining)
            _log(f"{entry['slug']} terminal state: {entry['state']}")
        result["kernel_state"] = ",".join(k["state"] or "?" for k in live)

        evidence_deadline = time.time() + EVIDENCE_BUDGET_SEC
        for entry in live:
            try:
                entry["evidence"] = fetch_evidence(
                    entry["slug"],
                    outdir / entry["slug"].rsplit("/", 1)[-1],
                    deadline = evidence_deadline,
                )
                _log(f"collected {entry['slug']}: {entry['evidence']}")
            except Exception as exc:  # noqa: BLE001
                entry["evidence"] = None
                entry["collect_error"] = type(exc).__name__
                _log(f"could not collect {entry['slug']}: {type(exc).__name__}")

        reports = extract_reports(outdir)
        result["reports"] = reports
        _log(f"extracted {len(reports)} payload report(s) of {args.expect} expected")

        if not reports:
            result["reason"] = (
                f"kernel(s) ended {result['kernel_state']} but produced no payload "
                f"report; nothing was learned about the code under test"
            )
            return finish()

        failing = [r for r in reports if not r.get("passed")]
        if failing:
            result["verdict"] = "fail"
            result["reason"] = (
                f"{len(failing)} of {len(reports)} payload(s) failed their "
                f"assertions: {failed_payload_names(failing)}"
            )
        elif len(reports) < args.expect:
            result["verdict"] = "partial"
            result["reason"] = (
                f"only {len(reports)} of {args.expect} payload(s) reported back "
                f"(kernel state {result['kernel_state']}); the ones that did, "
                f"passed"
            )
        else:
            result["verdict"] = "pass"
            result["reason"] = f"all {len(reports)} payload(s) passed"

        return finish()
    except BaseException as exc:  # noqa: BLE001
        result["verdict"] = "infra"
        result["reason"] = (
            f"the launcher aborted: {type(exc).__name__}: {str(exc)[:300]}. "
            f"Every kernel it had pushed was deleted on the way out"
        )
        _log(result["reason"])
        code = finish()
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return code


if __name__ == "__main__":
    raise SystemExit(main())
