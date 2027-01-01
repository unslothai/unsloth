# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Benchmark run storage, backed by studio.db. The frontend runs the sweep and posts
the run here as it goes, so a run survives a reload and shows up on every device."""

import asyncio
import contextvars
import threading
import time
from typing import Any, Callable, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import ConfigDict, Field

from auth.authentication import authenticated_via_api_key, get_current_subject
from hub.utils.host_paths import host_paths_visible, redact_host_paths, redact_paths_in_text
from storage.benchmark_runs_db import delete_run, get_run, list_runs, upsert_run
from utils.lazy_model import BaseModel

router = APIRouter()

MAX_RESULTS = 20_000
MAX_RUNS_LISTED = 200
# Renewed every 15 s, but a backgrounded Chrome tab throttles timers to about once a minute,
# so this outlasts a throttled renewal; a closed tab still frees the GPU within a few minutes.
LEASE_TTL_SECONDS = 150

# Serialize a late save with deletion without holding the inference lock during SQLite I/O.
_run_write_lock = threading.Lock()
_lease_lock = threading.Lock()
_lease: Optional[dict[str, Any]] = None
# Admitted loads still running, by lease header: a new lease waits them out.
_loads_in_flight: dict[Optional[str], int] = {}
# A sweep's loads waiting for its own previous work, which hold off a new lease too.
_loads_waiting: dict[str, int] = {}
# Even a completed Chat load supersedes a restore still waiting on detached work.
_chat_load_epoch = 0
# A sweep's own generations still running, by lease header.
_generations_in_flight: dict[str, int] = {}
# Chat turns being set up, before they register as a generation.
_chat_runs_starting: dict[Optional[str], int] = {}
# Bounds the wait for a dropped generation to end; past it the load route answers as usual.
GENERATION_DRAIN_SECONDS = 10.0
# How long a new run waits for a running reply: a just-stopped one takes a moment to end.
LEASE_DRAIN_SECONDS = 3.0


def _redact_run(run: dict[str, Any], *, via_api_key: bool) -> dict[str, Any]:
    """Hide the local GGUF path in `model` and `config.tuneModel` from API-key callers, as inference
    status does, and any path in chat's saved settings (`--model-draft /...` in the extra args) or
    in a row's failure reason.
    The redactor keys on field names it knows, so map them through those and back."""
    if host_paths_visible(via_api_key):
        return run
    config = run.get("config")
    tune = config.get("tuneModel") if isinstance(config, dict) else None
    ids = redact_host_paths(
        {"active_model": run.get("model"), "model_name": tune},
        via_api_key = via_api_key,
    )
    out = dict(run)
    out["model"] = ids["active_model"]
    if isinstance(run.get("base"), list):
        out["base"] = [
            # Whole value: from a path on it is removed, since the joined args lost their
            # boundaries and any token after it could still be part of the path.
            {**b, "value": redact_paths_in_text(b["value"])}
            if isinstance(b, dict) and isinstance(b.get("value"), str)
            else b
            for b in run["base"]
        ]
    if isinstance(run.get("outcomes"), list):
        # A failed load's reason is the server's error, which can name the GGUF path.
        out["outcomes"] = [
            {**o, "reason": redact_paths_in_text(o["reason"])}
            if isinstance(o, dict) and isinstance(o.get("reason"), str)
            else o
            for o in run["outcomes"]
        ]
    if isinstance(config, dict) and "tuneModel" in config:
        out["config"] = {**config, "tuneModel": ids["model_name"]}
    return out


class BenchmarkResult(BaseModel):
    model_config = ConfigDict(extra = "ignore")

    variant: str = Field(max_length = 500)
    rep: int = Field(ge = 0)
    warmup: bool = False
    promptIndex: int = Field(default = 0, ge = 0)
    tps: Optional[float] = None
    promptTps: Optional[float] = None
    promptTokens: Optional[int] = None
    genTokens: Optional[int] = None
    ttftMs: Optional[float] = None
    wallMs: float
    clientTps: Optional[float] = None
    draftN: Optional[int] = None
    draftAccepted: Optional[int] = None
    loadMs: Optional[float] = None
    at: int
    streams: Optional[int] = Field(default = None, ge = 1)
    stream: Optional[int] = Field(default = None, ge = 0)
    turn: Optional[int] = Field(default = None, ge = 0)
    tools: Optional[str] = Field(default = None, max_length = 2000)
    cachedTokens: Optional[int] = None


class BenchmarkRun(BaseModel):
    model_config = ConfigDict(extra = "ignore")

    id: str = Field(max_length = 128)
    kind: Literal["sweep"] = "sweep"
    sweep: str = Field(max_length = 64)
    model: str = Field(max_length = 1000)
    ggufVariant: Optional[str] = Field(default = None, max_length = 200)
    kv: Optional[str] = Field(default = None, max_length = 64)
    context: Optional[int] = None
    config: dict[str, Any]
    meta: dict[str, Any] = Field(default_factory = dict)
    base: list[dict[str, Any]] = Field(default_factory = list, max_length = 200)
    outcomes: list[dict[str, Any]] = Field(default_factory = list, max_length = 2_000)
    results: list[BenchmarkResult] = Field(default_factory = list, max_length = MAX_RESULTS)
    createdAt: int
    finishedAt: Optional[int] = None


@router.get("/runs")
def get_runs(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    return {
        "runs": [
            _redact_run(run, via_api_key = via_api_key) for run in list_runs(limit = MAX_RUNS_LISTED)
        ]
    }


@router.get("/runs/{run_id}")
def get_one(
    run_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code = 404, detail = "Benchmark run not found")
    return _redact_run(run, via_api_key = via_api_key)


@router.put("/runs/{run_id}")
def put_run(
    run_id: str,
    run: BenchmarkRun,
    current_subject: str = Depends(get_current_subject),
    holder: Optional[str] = Header(default = None, alias = "X-Unsloth-Bench-Lease"),
):
    if run.id != run_id:
        raise HTTPException(status_code = 400, detail = "ID mismatch")
    with _run_write_lock:
        if holder is not None and run.kind == "sweep":
            with _lease_lock:
                if not _lease or _lease["holder"] != holder:
                    raise HTTPException(status_code = 409, detail = "The sweep lost its lease.")
                writer = _lease.get("writer")
                if writer and writer.get("deleted"):
                    raise HTTPException(status_code = 409, detail = "This run was deleted.")
                _lease["writer"] = {"key": (current_subject, run_id)}
        return upsert_run(run.model_dump())


@router.delete("/runs/{run_id}", status_code = 204)
def remove_run(run_id: str, current_subject: str = Depends(get_current_subject)):
    with _run_write_lock:
        with _lease_lock:
            writer = _lease and _lease.get("writer")
            if not writer or writer["key"] != (current_subject, run_id):
                writer = None
            elif not writer.get("deleted") and _lease["expires"] > time.monotonic():
                raise HTTPException(status_code = 409, detail = "This benchmark is still running.")
        if not delete_run(run_id):
            raise HTTPException(status_code = 404, detail = "Benchmark run not found")
        if writer:
            # A heartbeat can resume this lease to restore Chat, but cannot revive this run.
            writer["deleted"] = True


class BenchmarkLease(BaseModel):
    holder: str = Field(min_length = 8, max_length = 64, pattern = r"^[A-Za-z0-9_-]+$")
    kind: Literal["sweep", "llama-bench", "evals"] = "sweep"
    # A running sweep's heartbeat, which must not start a lease of its own.
    renew: bool = False


def _held_by_other(holder: Optional[str], now: float) -> bool:
    return bool(_lease and _lease["holder"] != holder and _lease["expires"] > now)


def claim_run_lease(holder: str, kind: str) -> bool:
    """For a run the server drives itself (Evals): held until release_run_lease, no renewals."""
    global _lease
    with _lease_lock:
        if _held_by_other(holder, time.monotonic()) or _loads_pending(holder):
            return False
        _lease = {"holder": holder, "kind": kind, "expires": float("inf"), "outside": 0}
        return True


def release_run_lease(holder: str) -> None:
    global _lease
    with _lease_lock:
        if _lease and _lease["holder"] == holder:
            _lease = None


@router.post("/lease")
async def take_lease(lease: BenchmarkLease, current_subject: str = Depends(get_current_subject)):
    """One benchmark at a time across tabs and devices: each reloads the one llama-server, so a
    second runner would swap settings under the first and credit its rows to the wrong row."""
    deadline = time.monotonic() + LEASE_DRAIN_SECONDS
    while (outside := _claim_lease(lease)) is None:
        if time.monotonic() >= deadline:
            raise HTTPException(
                status_code = 409,
                detail = {
                    "error": "generation_running",
                    "message": "A reply is still being generated. Start the run once it finishes.",
                },
            )
        await asyncio.sleep(0.05)
    return {"ttl": LEASE_TTL_SECONDS, "outside": outside}


def _generations_running() -> int:
    """Generations on this server, counting a request not registered yet but not one an external
    provider answers."""
    from core.inference.llama_keepwarm import other_inference_request_count
    from state import active_generations

    # Of the external ones only a durable run holds a keep-warm count: a request drops its own.
    counted = other_inference_request_count(current_request_counted = False)
    counted -= active_generations.external_durable_count()
    local = active_generations.count(include_external = False)
    return max(counted, local) + sum(_chat_runs_starting.values())


def _claim_lease(lease: BenchmarkLease) -> Optional[int]:
    """The outside generations counted so far, or None while a reply that began before the run is
    still going: it would share the server with the first rows, uncounted."""
    global _lease
    now = time.monotonic()
    with _lease_lock:
        if _held_by_other(lease.holder, now):
            raise HTTPException(
                status_code = 409,
                detail = {
                    "error": "benchmark_running",
                    "kind": _lease["kind"],
                    "message": "Another benchmark is running in another tab or on another device. "
                    "Stop it or let it finish first.",
                },
            )
        if lease.renew and not (_lease and _lease["holder"] == lease.holder):
            raise HTTPException(
                status_code = 409,
                detail = {
                    "error": "lease_lost",
                    "message": "Its hold on the server ran out, so the loaded model may have "
                    "changed since. Run it again.",
                },
            )
        renewing = _lease and _lease["holder"] == lease.holder and _lease["expires"] > now
        if _loads_pending(lease.holder) and not renewing:
            # It passed the fence before this lease existed, or after it expired, and would land mid-run.
            raise HTTPException(
                status_code = 409,
                detail = {
                    "error": "model_loading",
                    "message": "A model is loading or unloading. Start the run once it finishes.",
                },
            )
        # A renewal's run is already sharing: those replies are its own or counted as outside.
        if not renewing and not lease.renew and _generations_running() > 0:
            return None
        outside = _lease["outside"] if _lease and _lease["holder"] == lease.holder else 0
        _lease = {
            "holder": lease.holder,
            "kind": lease.kind,
            "expires": now + LEASE_TTL_SECONDS,
            "outside": outside,
            "writer": _lease.get("writer") if _lease and _lease["holder"] == lease.holder else None,
        }
    return outside


@router.delete("/lease", status_code = 204)
def release_lease(
    holder: str = Query(max_length = 64), current_subject: str = Depends(get_current_subject)
):
    global _lease
    with _lease_lock:
        if _lease and _lease["holder"] == holder:
            _lease = None


def _drafter_source(model: Optional[str]):
    """Resolve one visible snapshot for both probes, even if a load lands during a Hub read."""
    from core.inference import model_slots
    from core.inference.llama_cpp import chat_load_active
    from routes.inference import (
        _benchmark_slot_matches,
        _benchmark_slot_visible,
        get_llama_cpp_backend,
    )

    def source():
        if chat_load_active() or not _benchmark_slot_visible():
            return None
        backend = get_llama_cpp_backend()
        if not backend.is_loaded or getattr(backend, "_native_grant_backed", False):
            return None
        path = getattr(backend, "_gguf_path", None)
        repo = getattr(backend, "_hf_repo", None)
        # The grant flag is published at the end of a load. A native picker grant
        # never authorizes walking an enclosing Hub snapshot, even for the owner.
        if chat_load_active() or getattr(backend, "_native_grant_backed", False):
            return None
        return (path, repo) if _benchmark_slot_visible() else None

    slot = None
    if model and (kept := model_slots.visible()):
        # serving_slot also considers the primary, and None doubles as its no-match result.
        slot = model_slots.serving_slot(model, kept, _benchmark_slot_matches)
    return model_slots.in_slot(slot, source)


def _drafter_offered(path: Optional[str], repo: Optional[str], kind: str) -> Optional[bool]:
    """Whether the loaded model has a DSpark or DFlash sidecar, from its snapshot or the Hub listing,
    without fetching it. None when that can't be told (a loose local file, an unanswered listing)."""
    from core.inference import llama_cpp as lc
    from utils.account_context import current_account

    # Qwen4 ships its DFlash file under MTP/, where any other model's is a weight.
    qwen4 = lc._is_qwen4_family([repo, path])

    def pick(name: str) -> bool:
        if kind == "dspark":
            return lc._is_dspark_drafter_path(name)
        return lc._is_dflash_sidecar_path(name, qwen4)

    if path:
        snap = lc._snapshot_dir_of(path)
        if snap is not None and any(pick(n) for n in lc._gguf_snapshot_files(snap)):
            return True
    if not repo:
        return None
    try:
        # None permits implicit Hub authentication. API keys and managed accounts read anonymously.
        token = None if current_account().is_signed_in_owner else False
        return any(pick(n) for n in lc._companion_repo_files(repo, token))
    except Exception:
        return None


@router.get("/capabilities")
def capabilities(
    drafters: bool = Query(default = False),
    model: Optional[str] = Query(default = None, max_length = 4096),
    current_subject: str = Depends(get_current_subject),
):
    """What the installed llama-server takes that a load's status can't show. The draft KV dtype
    is dropped silently on builds without its flags, so a draft-cache row would chart the default.
    With `drafters`, whether DSpark and DFlash can run on `model` (the primary one by default) as
    loaded, so a row that can't is skipped without loading a server first."""
    from core.inference.llama_cpp import LlamaCppBackend

    try:
        caps = LlamaCppBackend.probe_server_capabilities() or {}
    except Exception:
        caps = {}
    # Unknown (no binary, probe failed) stays None so the runner doesn't skip rows on a guess.
    draft_cache = (
        bool(caps.get("spec_draft_cache_k_flag") and caps.get("spec_draft_cache_v_flag"))
        if caps.get("found")
        else None
    )
    out: dict[str, Any] = {
        "draft_cache_type": draft_cache,
        "ngram_mod_flavor": caps.get("ngram_mod_flavor"),
    }
    if drafters:
        source = _drafter_source(model)
        offered: dict[str, Any] = {}
        for kind in ("dspark", "dflash"):
            if caps.get("found") and not caps.get(f"supports_{kind}"):
                offered[kind] = {"available": False, "reason": "binary"}
                continue
            has = _drafter_offered(*source, kind) if source is not None else None
            offered[kind] = {"available": has, "reason": "sidecar" if has is False else None}
        out["drafters"] = offered
    return out


LEASE_HEADER = b"x-unsloth-bench-lease"
# Compared without a trailing slash. main.py mounts the inference router under /v1 too, and
# /models/* are the llama-server-compatible root routes.
LOAD_PATHS = (
    "/api/inference/load",
    "/api/inference/unload",
    "/v1/load",
    "/v1/unload",
    "/models/load",
    "/models/unload",
)
# Matched by _is_inference_path but only tokenizes, so it takes nothing from the GPU.
_COUNTS_TOKENS = "/count_tokens"
# Chat's durable turn (a thread is open): generates on the same server, outside _is_inference_path.
CHAT_RUN_PATH = "/api/inference/chat-runs"


def _sweep_holds_against(holder: Optional[str]) -> bool:
    return bool(
        _lease
        and _lease["kind"] == "sweep"
        and _lease["expires"] > time.monotonic()
        and holder != _lease["holder"]
    )


def _swap_refusal(holder: Optional[str]) -> Optional[str]:
    """Why this caller may not swap the model now, or None. A sweep's rows and an eval's score both
    belong to the model that was loaded when they started. Call under _lease_lock."""
    if _sweep_holds_against(holder):
        return SWEEP_BUSY_DETAIL
    # A client can take an evals lease too, and its expiry counts as a sweep's does.
    if _lease and _lease["kind"] == "evals" and _held_by_other(holder, time.monotonic()):
        return EVAL_BUSY_DETAIL
    return None


# The lease header of the request being served, for code below the routes.
_request_holder: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "benchmark_request_holder", default = None
)


def _forget_expired_sweep(holder: Optional[str]) -> None:
    """Something else is taking the server after a suspended sweep's lease ran out: its next renewal
    must fail, or its rows would go on under other settings. Call with the lock held."""
    global _lease
    if _lease and _lease["holder"] != holder and _lease["expires"] <= time.monotonic():
        _lease = None


def admit_chat_eviction() -> Callable[[], None]:
    """Called before an image or video model, a training run or a llama.cpp install unloads chat:
    mid-run that would take the server from under a sweep or an eval. Its callers turn the error into a
    refusal. Counted as a load until the returned release runs, so no run starts under the teardown."""
    holder = _request_holder.get()
    admitted, refused = _admit_load(holder)
    if admitted is False:
        from core.inference.gpu_arbiter import SweepRunningError
        raise SweepRunningError(refused)
    return (lambda: _load_done(holder)) if admitted else (lambda: None)


def _holder_is_loading(holder: Optional[str]) -> bool:
    with _lease_lock:
        return holder is not None and _loads_in_flight.get(holder, 0) > 0


def _loads_pending(holder: Optional[str]) -> bool:
    return any(
        n > 0
        for pending in (_loads_in_flight, _loads_waiting)
        for h, n in pending.items()
        if h != holder
    )


def _admit_load(
    holder: Optional[str], *, chat_epoch: Optional[int] = None
) -> tuple[Optional[bool], Optional[str]]:
    """A load reloads the one llama-server, so mid-sweep it would run the next rows under other
    settings, and mid-eval score another model. Checked and counted under one lock, so a lease
    can't slip in between. (False, why) when refused. (None, None): the holder's previous load is
    still running (a stopped variant left detached), so wait for it."""
    global _chat_load_epoch
    with _lease_lock:
        refused = _swap_refusal(holder)
        if refused:
            return False, refused
        if chat_epoch is not None and chat_epoch != _chat_load_epoch:
            return False, "Another model load superseded the benchmark restore."
        if holder is not None and _loads_in_flight.get(holder):
            return None, None
        _forget_expired_sweep(holder)
        if holder is None:
            _chat_load_epoch += 1
        _loads_in_flight[holder] = _loads_in_flight.get(holder, 0) + 1
        return True, None


async def _admit_load_in_turn(holder: Optional[str]) -> Optional[str]:
    """The refusal, or None once admitted. A runner's restore must land after the variant load or
    the reply it abandoned, not race it. A closing tab has let its lease go by then, so the wait
    itself keeps a new run out."""
    if holder is None:
        return _admit_load(holder)[1]
    with _lease_lock:
        if refused := _swap_refusal(holder):
            return refused
        chat_epoch = _chat_load_epoch
        _loads_waiting[holder] = _loads_waiting.get(holder, 0) + 1
    try:
        await _own_generations_done(holder)
        while True:
            admitted, refused = _admit_load(holder, chat_epoch = chat_epoch)
            if admitted is not None:
                return refused
            await asyncio.sleep(0.1)
    finally:
        _step(_loads_waiting, holder, -1)


async def _own_generations_done(holder: Optional[str]) -> None:
    """The load route refuses a load during a generation, and a dropped reply takes a moment to end."""
    deadline = time.monotonic() + GENERATION_DRAIN_SECONDS
    while _generations_in_flight.get(holder) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)


def _step(counts: dict, holder: Optional[str], by: int) -> None:
    with _lease_lock:
        n = counts.get(holder, 0) + by
        if n > 0:
            counts[holder] = n
        else:
            counts.pop(holder, None)


def _load_done(holder: Optional[str]) -> None:
    _step(_loads_in_flight, holder, -1)


SWEEP_BUSY_DETAIL = (
    "A benchmark is running on this model. Stop it on the Benchmarks page or let it finish, "
    "then try again."
)
EVAL_BUSY_DETAIL = SWEEP_BUSY_DETAIL.replace("A benchmark", "An eval", 1)


def admit_swap(request) -> Optional[Callable[[], None]]:
    """A model swap that skips LOAD_PATHS (auto-switch, preview), admitted like a load: 409 while a
    sweep or an eval holds the server, else counted in flight until the returned release runs."""
    if request is None:
        return None
    headers = getattr(request, "headers", None)
    holder = headers.get(LEASE_HEADER.decode()) if headers is not None else None
    admitted, refused = _admit_load(holder)
    if admitted is False:
        raise HTTPException(status_code = 409, detail = refused)
    if admitted is None:
        return None
    return lambda: _load_done(holder)


def note_inference_request(holder: Optional[str]) -> Optional[str]:
    """Count a request that is not the sweep's own while a sweep holds the server, and return the
    holder it counted against. One whose lease ran out counts too: its tab may only be suspended, and
    renews without another check."""
    with _lease_lock:
        if _lease and _lease["kind"] == "sweep" and _lease["holder"] != holder:
            _lease["outside"] += 1
            return _lease["holder"]
    return None


def _uncount_when_refused(send, counted_on: list):
    """A request the route's auth turns away never reached the model."""

    async def checked(message):
        if message.get("type") == "http.response.start" and message.get("status") in (401, 403):
            with _lease_lock:
                if _lease and _lease["holder"] in counted_on:
                    _lease["outside"] -= 1
        await send(message)

    return checked


def _lease_holder() -> Optional[str]:
    with _lease_lock:
        return _lease["holder"] if _lease else None


def _recount_after_body(receive, holder: Optional[str], counted_on: list):
    """A request joins the generation counts once its body is in. A run that took the lease while it
    was still arriving did not see it, so it is counted then."""
    seen = _lease_holder()

    async def counted():
        nonlocal seen
        message = await receive()
        if message.get("type") == "http.request" and not message.get("more_body"):
            now = _lease_holder()
            if now is not None and now != seen:
                counted_on.append(note_inference_request(holder))
            seen = now
        return message

    return counted


class BenchmarkTrafficMiddleware:
    """Pure ASGI: a sweep shares the one llama-server. Other generations during it are counted and
    shown with the run; other loads, which would swap the server under its rows, are refused, as
    they are while an Eval runs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path") or ""
        if scope.get("method") != "POST" or path.rstrip("/") != CHAT_RUN_PATH:
            await self._serve(scope, receive, send, path)
            return
        # Counted before the lease is read, so a new lease sees this turn or this turn sees the lease.
        _step(_chat_runs_starting, None, 1)
        try:
            await self._serve(scope, receive, send, path)
        finally:
            _step(_chat_runs_starting, None, -1)

    async def _serve(self, scope, receive, send, path):
        if scope.get("type") == "http" and scope.get("method") == "POST":
            from core.inference.llama_keepwarm import (
                _carries_bearer_credentials,
                _is_inference_path,
            )

            holder = next(
                (
                    v.decode("latin-1")
                    for k, v in scope.get("headers") or ()
                    if k.lower() == LEASE_HEADER
                ),
                None,
            )
            if holder is not None:
                _request_holder.set(holder)
            # A runner cancelling its own load: waiting for that load to end would defeat the cancel.
            if path.rstrip("/").endswith("/unload") and _holder_is_loading(holder):
                await self.app(scope, receive, send)
                return
            # A suspended tab can resume ahead of its heartbeat. If another load
            # displaced its lease, neither sample the replacement nor restore over it.
            if (
                holder is not None
                and path.rstrip("/") in ("/api/inference/load", "/v1/chat/completions")
                and _carries_bearer_credentials(scope, path)
            ):
                with _lease_lock:
                    current = _lease and _lease["holder"] == holder
                    if current:
                        _lease["expires"] = time.monotonic() + LEASE_TTL_SECONDS
                if not current:
                    from starlette.responses import JSONResponse
                    await JSONResponse({"detail": "The benchmark lost its lease."}, status_code = 409)(
                        scope, receive, send
                    )
                    return
            # Uncredentialed calls go on to the route's own 401.
            if path.rstrip("/") in LOAD_PATHS and _carries_bearer_credentials(scope, path):
                if refused := await _admit_load_in_turn(holder):
                    from starlette.responses import JSONResponse
                    await JSONResponse({"detail": refused}, status_code = 409)(scope, receive, send)
                    return
                # A load still running after its client left (inference's padded answer) keeps
                # counting until it ends, not until the response does.
                from core.inference.llama_keepwarm import detached_work_hold

                refs = [1]

                def release() -> None:
                    with _lease_lock:
                        refs[0] -= 1
                        last = refs[0] == 0
                    if last:
                        _load_done(holder)

                def hold():
                    with _lease_lock:
                        refs[0] += 1
                    return release

                token = detached_work_hold.set(hold)
                try:
                    await self.app(scope, receive, send)
                finally:
                    detached_work_hold.reset(token)
                    release()
                return
            if (_is_inference_path(path) and not path.endswith(_COUNTS_TOKENS)) or path.rstrip(
                "/"
            ) == CHAT_RUN_PATH:
                counted_on = [note_inference_request(holder)]
                receive = _recount_after_body(receive, holder, counted_on)
                send = _uncount_when_refused(send, counted_on)
                if holder is not None:
                    _step(_generations_in_flight, holder, 1)
                    try:
                        await self.app(scope, receive, send)
                    finally:
                        _step(_generations_in_flight, holder, -1)
                    return
        await self.app(scope, receive, send)
