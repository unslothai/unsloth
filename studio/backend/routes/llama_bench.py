# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama-bench on chat's GGUF or a downloaded one. Chat's model is unloaded for the run, so
llama-bench has the GPU to itself, and loaded back by the server afterwards; the finished run is
saved beside the config sweeps as kind "llama-bench"."""

import asyncio
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import Field, field_validator

from auth.authentication import authenticated_via_api_key, get_current_subject
from hub.services.models import account_access
from hub.utils.host_paths import host_paths_visible, redact_host_paths, redact_paths_in_text
from storage.benchmark_runs_db import upsert_run
from utils.lazy_model import BaseModel

router = APIRouter()

KIND = "llama-bench"
# A Stop that terminate() doesn't end within this is killed.
KILL_AFTER_SECONDS = 10
# llama-server's default for the same setting.
FIT_MARGIN_MIB = 1024
# Which GPUs a llama-server uses: its flag, long form and environment variable. llama-bench has the
# same flags but doesn't read the variables.
_PLACEMENT_FLAGS = (
    ("-dev", "--device", "LLAMA_ARG_DEVICE"),
    ("-sm", "--split-mode", "LLAMA_ARG_SPLIT_MODE"),
    ("-mg", "--main-gpu", "LLAMA_ARG_MAIN_GPU"),
    ("-ts", "--tensor-split", "LLAMA_ARG_TENSOR_SPLIT"),
)
_PROGRESS_RE = re.compile(r"^llama-bench: benchmark \d+/\d+: (.+)$")
# Fields worth keeping per row; the full jsonl row carries ~40, mostly echoes of the flags.
_ROW_KEYS = (
    "n_prompt",
    "n_gen",
    "n_depth",
    "avg_ts",
    "stddev_ts",
    "samples_ts",
    "n_gpu_layers",
    "flash_attn",
)
_META_KEYS = (
    "build_commit",
    "build_number",
    "cpu_info",
    "gpu_info",
    "backends",
    "model_type",
    "model_size",
    "model_n_params",
)


class LlamaBenchRequest(BaseModel):
    prompt_tokens: list[int] = Field(default_factory = lambda: [512], max_length = 8)
    gen_tokens: list[int] = Field(default_factory = lambda: [128], max_length = 8)
    depths: list[int] = Field(default_factory = lambda: [0], min_length = 1, max_length = 8)
    repetitions: int = Field(default = 5, ge = 1, le = 20)
    flash_attn: Literal["auto", "on", "off"] = "auto"
    n_gpu_layers: Optional[int] = Field(default = None, ge = 0, le = 999)
    # A downloaded model to measure instead of chat's.
    model: Optional[str] = Field(default = None, max_length = 1000, exclude = True)
    variant: Optional[str] = Field(default = None, max_length = 200, exclude = True)

    @field_validator("prompt_tokens", "gen_tokens", "depths")
    @classmethod
    def _in_range(cls, v: list[int]) -> list[int]:
        if any(n < 0 or n > 262_144 for n in v):
            raise ValueError("token counts must be between 0 and 262144")
        return sorted(set(v))

    def test_count(self) -> int:
        tests = sum(1 for n in self.prompt_tokens if n > 0) + sum(
            1 for n in self.gen_tokens if n > 0
        )
        return tests * len(self.depths)


class _Job:
    def __init__(self, id: str, request: LlamaBenchRequest, model: str, variant: Optional[str]):
        self.id = id
        self.request = request
        self.model = model
        self.variant = variant
        self.status = "running"
        self.stage = "Starting llama-bench"
        self.error: Optional[str] = None
        self.rows: list[dict[str, Any]] = []
        self.meta: dict[str, Any] = {}
        self.log: deque[str] = deque(maxlen = 200)
        self.total = request.test_count()
        self.created_at = int(time.time() * 1000)
        self.finished_at: Optional[int] = None
        self.proc: Optional[subprocess.Popen] = None
        self.cancelled = False
        self.unsaved = False
        # Set when chat's model has to be loaded again by hand.
        self.notice: Optional[str] = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "error": self.error,
            "model": self.model,
            "ggufVariant": self.variant,
            "config": self.request.model_dump(),
            "rows": list(self.rows),
            "meta": dict(self.meta),
            "done": len(self.rows),
            "total": self.total,
            "log": list(self.log)[-40:],
            "createdAt": self.created_at,
            "finishedAt": self.finished_at,
            "unsaved": self.unsaved,
            "notice": self.notice,
        }


def _public(snapshot: Optional[dict[str, Any]], via_api_key: bool) -> Optional[dict[str, Any]]:
    """A local GGUF's model is its absolute path; API-key callers get it redacted, as on /runs.
    llama-bench's own errors name the file too, so the error and log lose their paths as well."""
    if snapshot is None:
        return None
    # The run and the resident model are the owner's; /api/inference/status hides them from
    # managed accounts the same way.
    if account_access.managed_account():
        return None
    if host_paths_visible(via_api_key):
        return snapshot
    ids = redact_host_paths({"active_model": snapshot.get("model")}, via_api_key = via_api_key)
    public = {**snapshot, "model": ids["active_model"]}
    for key in ("error", "notice"):
        if key in public:
            public[key] = redact_paths_in_text(public[key]) or None
    if "log" in public:
        public["log"] = [redact_paths_in_text(line) for line in public["log"]]
    return public


_job: Optional[_Job] = None


def find_llama_bench() -> Optional[Path]:
    """llama-bench ships beside llama-server, in the directory its libraries live in."""
    from core.inference.llama_cpp import LlamaCppBackend, _llama_lib_dir

    server = LlamaCppBackend._find_llama_server_binary()
    if not server:
        return None
    name = "llama-bench.exe" if sys.platform == "win32" else "llama-bench"
    for folder in (_llama_lib_dir(server), Path(server).parent):
        candidate = folder / name
        # A non-executable copy would unload chat's model and then fail to start.
        if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
            return candidate
    return None


def _placement(backend) -> tuple[dict[str, Optional[str]], list[str]]:
    """The GPUs chat's server runs on, as environment and flags; without them llama-bench spreads
    over every GPU. How much goes on them is llama-bench's own fit, which also picks the split, so
    ``-ts`` only counts with GPU layers set by hand. Read before the unload."""
    from core.inference.llama_cpp import _DEVICE_VISIBILITY_ENV, _extra_args_device

    if not backend.is_loaded:
        return {}, []
    launched = getattr(backend, "_process_env", None)
    chat_env = launched[1] if launched else {}
    env = (
        {k: chat_env.get(k) for k in (*_DEVICE_VISIBILITY_ENV, "CUDA_DEVICE_ORDER")}
        if launched
        else {}
    )
    argv = [str(a) for a in getattr(backend, "_launched_argv", None) or ()][1:]
    flags: list[str] = []
    for flag, long, variable in _PLACEMENT_FLAGS:
        value = _extra_args_device(argv, {flag, long}) or chat_env.get(variable)
        if value:
            # llama-bench reads a comma as "run the test once per value", so a list is joined with "/".
            flags += [flag, value.replace(",", "/")]
    return env, flags


def _command(binary: Path, gguf: str, request: LlamaBenchRequest) -> list[str]:
    cmd = [str(binary), "-m", gguf, "-o", "jsonl", "--progress"]
    cmd += ["-p", ",".join(map(str, request.prompt_tokens or [0]))]
    cmd += ["-n", ",".join(map(str, request.gen_tokens or [0]))]
    # -d is newer than the other flags; leave it off unless asked so older builds still run.
    if any(request.depths):
        cmd += ["-d", ",".join(map(str, request.depths))]
    cmd += ["-r", str(request.repetitions)]
    if request.flash_attn != "auto":
        cmd += ["-fa", "1" if request.flash_attn == "on" else "0"]
    if request.n_gpu_layers is not None:
        return [*cmd, "-ngl", str(request.n_gpu_layers)]
    # Without it every layer goes on the GPU, and a model larger than the GPU fails to load.
    return [*cmd, "-fitt", str(FIT_MARGIN_MIB)]


def _without_unknown_fit(cmd: list[str], env: dict[str, str]) -> list[str]:
    """Drop ``-fitt`` for a llama-bench too old to know it, which would quit before measuring.
    Asked with the environment it runs in, since that is where its libraries are found."""
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    if "-fitt" not in cmd:
        return cmd
    try:
        shown = subprocess.run(
            [cmd[0], "--help"],
            capture_output = True,
            stdin = subprocess.DEVNULL,
            env = env,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 15,
            **windows_hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return cmd
    usage = f"{shown.stdout}{shown.stderr}"
    # No usage text says nothing about the flag.
    if "--n-prompt" not in usage or "-fitt" in usage:
        return cmd
    at = cmd.index("-fitt")
    return cmd[:at] + cmd[at + 2 :]


def _row(raw: dict[str, Any]) -> dict[str, Any]:
    row = {k: raw.get(k) for k in _ROW_KEYS}
    row["test"] = (
        f"pp{raw.get('n_prompt')}" if raw.get("n_prompt") else f"tg{raw.get('n_gen')}"
    ) + (f" @ d{raw['n_depth']}" if raw.get("n_depth") else "")
    return row


def _save(job: _Job, status: str) -> None:
    upsert_run(
        {
            "id": job.id,
            "kind": KIND,
            "sweep": KIND,
            "model": job.model,
            "ggufVariant": job.variant,
            "config": job.request.model_dump(),
            "meta": {**job.meta, "status": status, "total": job.total},
            "outcomes": job.rows,
            "results": [],
            "createdAt": job.created_at,
            "finishedAt": job.finished_at,
        }
    )


def _spawn(cmd: list[str], env) -> subprocess.Popen:
    """Tracked like llama-server, so a crash or quit of Unsloth Studio doesn't leave it on the GPU."""
    from utils.process_lifetime import (
        adopt_pid,
        child_popen_kwargs,
        forget_pid,
        is_process_shutting_down,
        spawn_on_lifetime_thread,
    )
    from utils.subprocess_compat import windows_hidden_subprocess_kwargs

    if is_process_shutting_down():
        raise RuntimeError("Unsloth Studio is shutting down")
    proc = spawn_on_lifetime_thread(
        lambda: subprocess.Popen(
            cmd,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            stdin = subprocess.DEVNULL,
            env = env,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            **windows_hidden_subprocess_kwargs(),
            **child_popen_kwargs(),
        )
    )
    adopt_pid(proc.pid)
    # Recheck after adopt_pid: shutdown may have started between the gate and the record.
    if is_process_shutting_down():
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout = 10)
        forget_pid(proc.pid)
        raise RuntimeError("Unsloth Studio is shutting down")
    return proc


def _give_gpu_back(job: _Job, chat, had_model: bool) -> None:
    """Load chat's model again, exactly as it was launched, then let other work have the GPU."""
    from core.inference import gpu_arbiter
    from core.inference.llama_keepwarm import loaded_identity
    from routes.benchmarks import hand_back
    from utils.llama_cpp_update import _reload_after_update

    if chat is None:
        gpu_arbiter.end_benchmark()
        hand_back(job.id)()
        if had_model:
            job.notice = "Load your model in chat again. Unsloth Studio can't reopen it by itself."
        return
    gpu_arbiter.restore_chat_after_benchmark()
    release = hand_back(job.id)
    job.stage = "Loading chat's model back"
    unfinished: list = []
    try:
        error = _reload_after_update(chat, unfinished.append)
        # One that outlasted the wait is still taking memory, and may yet bring the model back.
        if unfinished:
            try:
                unfinished[0].result()
                error = None
            except Exception as exc:
                error = str(exc) or exc.__class__.__name__
    finally:
        gpu_arbiter.end_benchmark()
        release()
    # Another model loaded first is the user's newer choice.
    if error and loaded_identity() is None:
        job.notice = f"Chat's model didn't load back: {error}"[:500]


def _wait_for_chats_memory() -> None:
    """The driver frees a killed server's VRAM a moment later. llama-bench started before that would
    fit fewer layers, or run out of memory."""
    from routes.inference import get_llama_cpp_backend

    backend = get_llama_cpp_backend()
    backend._wait_for_vram_settle(
        since_kill = backend._last_kill_monotonic,
        baseline = backend._last_kill_vram_baseline,
    )


def _run_when_handed(work: queue.SimpleQueue) -> None:
    if (args := work.get()) is not None:
        _run(*args)


def _run(job: _Job, cmd: list[str], placement: dict[str, Optional[str]], chat, had_model) -> None:
    from core.inference.llama_cpp import LlamaCppBackend
    from utils.process_lifetime import forget_pid

    status = "error"
    try:
        env = LlamaCppBackend._llama_server_env_for_binary(cmd[0])
        for name, value in placement.items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = value
        fitted, cmd = cmd, _without_unknown_fit(cmd, env)
        if cmd is not fitted:
            job.log.append(
                "This llama.cpp can't fit a model to the GPU, so every layer goes on it. "
                "Update llama.cpp to measure a larger model."
            )
        if had_model:
            _wait_for_chats_memory()
        job.proc = _spawn(cmd, env)
        if job.cancelled:
            _stop(job.proc)

        def read_stderr(stream) -> None:
            for line in stream:
                line = line.rstrip()
                if not line:
                    continue
                job.log.append(line)
                m = _PROGRESS_RE.match(line)
                if m:
                    job.stage = m.group(1).capitalize()

        reader = threading.Thread(target = read_stderr, args = (job.proc.stderr,), daemon = True)
        reader.start()
        for line in job.proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                raw = json.loads(line)
            except ValueError:
                continue
            if not job.meta:
                job.meta = {k: raw.get(k) for k in _META_KEYS}
            job.rows.append(_row(raw))
        code = job.proc.wait()
        reader.join(timeout = 2)
        if job.cancelled:
            status = "cancelled"
        elif code != 0:
            tail = [l for l in job.log if "error" in l.lower()] or list(job.log)
            job.error = (tail[-1] if tail else f"llama-bench exited with code {code}")[:500]
        else:
            status = "done"
    except Exception as exc:  # the job must end in a terminal state whatever went wrong
        job.error = str(exc)[:500]
        if job.proc is not None and job.proc.poll() is None:
            job.proc.kill()
            job.proc.wait()
    finally:
        if job.proc is not None:
            forget_pid(job.proc.pid)
        job.finished_at = int(time.time() * 1000)
        if job.rows:
            try:
                _save(job, status)
            except Exception as exc:
                # The tab lists saved runs, so it has to be told to keep showing this one.
                job.unsaved = True
                status = "error"
                job.error = job.error or f"Couldn't save the run: {exc}"[:500]
        try:
            _give_gpu_back(job, chat, had_model)
        finally:
            # Last, so a client that sees it terminal finds the run saved and chat's model back.
            job.stage = ""
            job.status = status


def _conflict(detail: str) -> HTTPException:
    return HTTPException(status_code = 409, detail = detail)


def _take_gpu() -> None:
    """Refuse loads from here on, then check what already has the GPU: another model or a training
    run beside llama-bench would change the numbers and take the memory."""
    from core.export import get_export_backend
    from core.inference import gpu_arbiter, model_slots
    from routes.inference import _training_is_active

    try:
        gpu_arbiter.begin_benchmark()
    except gpu_arbiter.RestyleRunningError as exc:
        raise exc.as_http_exception() from exc
    except gpu_arbiter.GpuOwnerBusyError as exc:
        raise _conflict(
            "Another model is loaded beside chat's. Unload it first, so llama-bench has the GPU "
            "to itself."
        ) from exc
    except gpu_arbiter.SegmenterStillRunningError as exc:
        raise _conflict("An image mask is still being made. Try again when it finishes.") from exc
    if model_slots.resident():
        raise _conflict(
            "Several chat models are loaded. Unload the others first, so llama-bench has the GPU "
            "to itself."
        )
    if _training_is_active():
        raise _conflict("Training is running. Start llama-bench once it finishes.")
    export = get_export_backend()
    if export.is_export_active() or (export.current_checkpoint and export.is_worker_alive()):
        raise _conflict("An export is using the GPU. Start llama-bench once it finishes.")


def _target(backend, request: LlamaBenchRequest) -> tuple[str, str, Optional[str]]:
    """The GGUF to measure, with the model and quant it is shown as. A pick is resolved among the
    downloaded models, so a client can't name any other file."""
    from core.inference.llama_cpp import _extra_args_set_any_flag, chat_load_active
    from core.inference.local_model_resolver import resolve_local_gguf_for_switch
    from hub.services.models.ollama import is_ollama_manifest_ref
    from routes.inference import _resolve_target_gguf_file

    if chat_load_active():
        raise _conflict("Wait for Chat to finish loading its model.")
    loaded = backend.is_loaded and backend.gguf_path
    chats = request.model in (None, backend.model_identifier) and (
        request.variant in (None, backend.hf_variant)
    )
    if loaded and chats:
        # The native picker only authorized the original Chat load.
        if getattr(backend, "_native_grant_backed", False):
            raise _conflict(
                "Choose a downloaded GGUF to benchmark. Chat loaded this file with the desktop picker."
            )
        argv = [str(a) for a in getattr(backend, "_launched_argv", None) or ()][1:]
        if _extra_args_set_any_flag(argv, {"--lora", "--lora-scaled", "--ple"}):
            raise _conflict(
                "llama-bench measures a single GGUF, and this model also uses a LoRA adapter or a "
                "separate Engram table."
            )
        target = backend.gguf_path, backend.model_identifier, backend.hf_variant
        if chat_load_active() or getattr(backend, "_native_grant_backed", False):
            raise _conflict("Chat's model changed. Pick a downloaded GGUF to benchmark.")
        return target
    if request.model is None:
        raise _conflict("Load a GGUF model first")
    name = f"{request.model}:{request.variant}" if request.variant else request.model
    found = resolve_local_gguf_for_switch(name)
    try:
        path = found and _resolve_target_gguf_file(found[0], found[1])
    except (OSError, ValueError):  # an Ollama tag removed since the models were listed
        path = None
    if not path:
        raise _conflict("Pick a downloaded GGUF model. llama-bench can't run this one.")
    # An Ollama pick is an internal reference; the run is shown under the tag's own name.
    model = found[2] if is_ollama_manifest_ref(found[0]) else request.model
    return path, model, found[1]


def _owner_only() -> None:
    if account_access.managed_account():
        raise HTTPException(status_code = 403, detail = "llama-bench is for the owner account")


@router.get("/status")
def status(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    # A restore snapshot can reveal whether the owner's model can be reopened.
    # Keep the binary availability signal independent of the owner's model and job.
    if account_access.managed_account():
        return {
            "available": find_llama_bench() is not None,
            "restores": True,
            "model": None,
            "ggufVariant": None,
            "job": None,
        }

    from core.inference.llama_cpp import chat_load_active
    from routes.inference import _llama_status_model_ids, get_llama_cpp_backend
    from utils.llama_cpp_update import _capture_reload_snapshot

    backend = get_llama_cpp_backend()
    job = _job.snapshot() if _job else None
    loaded = not chat_load_active() and backend.is_loaded and bool(backend.gguf_path)
    native = loaded and getattr(backend, "_native_grant_backed", False)
    model = backend.model_identifier if loaded else None
    variant = backend.hf_variant if loaded else None
    if native:
        model, _ = _llama_status_model_ids(backend)
    # A load publishes its grant marker last. Discard a snapshot taken across that change.
    if loaded and (chat_load_active() or native != getattr(backend, "_native_grant_backed", False)):
        loaded, model, variant = False, None, None
    loaded_model = _public({"model": model}, via_api_key)
    return {
        "available": find_llama_bench() is not None,
        # False: chat's model stays unloaded after a run, and the tab says so before it starts.
        "restores": not loaded or _capture_reload_snapshot(backend) is not None,
        "model": loaded_model["model"] if loaded_model else None,
        "ggufVariant": variant if loaded_model else None,
        "job": _public(job, via_api_key),
    }


@router.post("/run")
@account_access.gpu_busy_route
async def run(
    request: LlamaBenchRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    global _job
    _owner_only()
    if request.test_count() == 0:
        raise HTTPException(
            status_code = 400, detail = "Nothing to measure: add a prompt or a generation size"
        )
    binary = find_llama_bench()
    if binary is None:
        raise HTTPException(
            status_code = 409,
            detail = {
                "error": "llama_bench_missing",
                "message": "This llama.cpp install doesn't include llama-bench. It comes with the next "
                "llama.cpp update.",
            },
        )
    from core.inference import gpu_arbiter
    from models.inference import UnloadRequest
    from routes.benchmarks import BenchmarkLease, claim_lease, release_lease
    from routes.inference import (
        _peek_inference_backend,
        _unload_model_impl,
        get_llama_cpp_backend,
    )
    from utils.llama_cpp_update import _capture_reload_snapshot, set_reload_loop

    backend = get_llama_cpp_backend()
    run_id = f"llama-bench-{uuid.uuid4().hex[:12]}"
    # First, and until the run ends: from here on no sweep, chat load or second run can start.
    await claim_lease(BenchmarkLease(holder = run_id, kind = KIND), ttl = float("inf"))
    work: queue.SimpleQueue = queue.SimpleQueue()
    try:
        # Before anything is unloaded: a thread that can't start would never give the GPU back.
        threading.Thread(target = _run_when_handed, args = (work,), daemon = True).start()
        gguf, model, variant = await asyncio.to_thread(_target, backend, request)
        other = _peek_inference_backend()
        if other is not None and other.active_model_name:
            raise _conflict(
                "Chat's model isn't a GGUF, so it can't be loaded back. Unload it first."
            )
        env, placement = _placement(backend)
        cmd = [*_command(binary, gguf, request), *placement]
        await asyncio.to_thread(_take_gpu)
        set_reload_loop(asyncio.get_running_loop())
        chat = _capture_reload_snapshot(backend)
        had_model = backend.is_loaded
        if had_model:
            # The real unload route, so chats still generating refuse it with 409 and keep-warm
            # forgets the model instead of reloading it under llama-bench.
            await _unload_model_impl(
                UnloadRequest(model_path = backend.model_identifier), current_subject
            )
    except BaseException:
        work.put(None)
        gpu_arbiter.end_benchmark()
        release_lease(run_id, current_subject)
        raise
    job = _job = _Job(run_id, request, model, variant)
    work.put((job, cmd, env, chat, had_model))
    return _public(job.snapshot(), via_api_key)


@router.get("/run")
def current(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    if account_access.managed_account():
        return {"job": None}
    job = _job.snapshot() if _job else None
    return {"job": _public(job, via_api_key)}


def _stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    threading.Thread(target = _kill_if_stuck, args = (proc,), daemon = True).start()


def _kill_if_stuck(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout = KILL_AFTER_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()


@router.delete("/run")
def cancel(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
    expected_id: Optional[str] = None,
):
    _owner_only()
    job = _job
    # A delayed stop or auth retry must not stop the next run.
    if expected_id is not None and (job is None or job.id != expected_id):
        raise _conflict("That llama-bench run is no longer current.")
    if job is not None and job.status == "running":
        job.cancelled = True
        if job.proc is not None and job.proc.poll() is None:
            _stop(job.proc)
    return {"job": _public(job.snapshot() if job else None, via_api_key)}
