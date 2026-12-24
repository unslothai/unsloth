# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama-bench on the loaded GGUF. The model is unloaded for the run so llama-bench has the
GPU to itself, and the finished run is saved beside the config sweeps as kind "llama-bench".
The client never names a file: the GGUF is whatever chat has loaded, already resolved."""

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional, Sequence

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from auth.authentication import authenticated_via_api_key, get_current_subject
from hub.services.models import account_access
from hub.utils.host_paths import host_paths_visible, redact_host_paths, redact_paths_in_text
from storage.benchmark_runs_db import upsert_run

router = APIRouter()

KIND = "llama-bench"
# A Stop that terminate() doesn't end within this is killed.
KILL_AFTER_SECONDS = 10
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
    # Chosen by the tab, so it still recognises its run when the answer to the start is lost.
    run_id: Optional[str] = Field(default = None, pattern = r"^llama-bench-[0-9a-f]{12}$", exclude = True)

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
    def __init__(self, request: LlamaBenchRequest, model: str, variant: Optional[str]):
        self.id = request.run_id or f"llama-bench-{uuid.uuid4().hex[:12]}"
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
    if "error" in public:
        public["error"] = redact_paths_in_text(public["error"]) or None
    if "log" in public:
        public["log"] = [redact_paths_in_text(line) for line in public["log"]]
    return public


_lock = threading.Lock()
_job: Optional[_Job] = None


def _refuse_if_running() -> None:
    if _job is not None and _job.status == "running":
        raise HTTPException(status_code = 409, detail = "A llama-bench run is already going")


def _claim_lease(holder: str) -> None:
    """Hold the Benchmarks lease for the whole run, so a config sweep can't start and load a
    model beside it, and a sweep already holding it refuses this run."""
    from routes import benchmarks
    benchmarks.claim_lease(holder, KIND, ttl = float("inf"))


def _lease_until_restored(holder: str) -> None:
    """The tab puts chat's model back under this lease (the job id as its header), then releases
    it; a closed tab's lease lapses like any other."""
    from routes import benchmarks
    benchmarks.extend_lease(holder)


def _release_lease(holder: str) -> None:
    from routes import benchmarks
    benchmarks.drop_lease(holder)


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


class _Placement(NamedTuple):
    """Where chat's llama-server runs the model: its GPU masks and its llama-bench flags."""

    env: dict[str, Optional[str]]
    flags: list[str]


def _launched_with(backend, *flags: str) -> bool:
    """Weights beside the GGUF, from Studio or the user's own llama-server arguments."""
    from core.inference.llama_cpp import _extra_args_set_any_flag

    argv = [str(a) for a in getattr(backend, "_launched_argv", None) or ()][1:]
    return _extra_args_set_any_flag(argv, set(flags))


def _placement(backend, request: LlamaBenchRequest) -> _Placement:
    """Read before the unload. Without it llama-bench spreads over every GPU, whatever chat uses,
    and puts every layer on them, even for a model chat keeps partly in system memory."""
    from core.inference.llama_cpp import (
        _DEVICE_VISIBILITY_ENV,
        _extra_args_device,
        _extra_args_set_any_flag,
    )

    argv = [str(a) for a in getattr(backend, "_launched_argv", None) or ()][1:]
    launched = getattr(backend, "_process_env", None)
    env = (
        {k: launched[1].get(k) for k in (*_DEVICE_VISIBILITY_ENV, "CUDA_DEVICE_ORDER")}
        if launched
        else {}
    )

    flags = []
    # llama-bench reads a comma as "run the test once per value", so lists are joined with "/".
    for flag, names in (
        ("-dev", {"--device", "-dev"}),
        ("-ts", {"--tensor-split", "-ts"}),
        ("-sm", {"--split-mode", "-sm"}),
        ("-mg", {"--main-gpu", "-mg"}),
    ):
        value = _extra_args_device(argv, names)
        if value:
            flags += [flag, value.replace(",", "/")]
    if _extra_args_set_any_flag(argv, {"--no-kv-offload", "-nkvo"}):
        flags += ["-nkvo", "1"]
    if request.n_gpu_layers is not None:
        return _Placement(env, flags)
    fit = (_extra_args_device(argv, {"--fit", "-fit"}) or "").lower() in ("on", "1", "true")
    if fit or _extra_args_set_any_flag(argv, {"--override-tensor", "-ot", "--n-cpu-ffn", "-ncffn"}):
        margins = re.findall(r"\d+", _extra_args_device(argv, {"--fit-target", "-fitt"}) or "")
        return _Placement(env, [*flags, "-fitt", str(max(map(int, margins), default = 1024))])
    layers = _extra_args_device(argv, {"--n-gpu-layers", "--gpu-layers", "-ngl"})
    if layers and layers.isdigit():
        flags += ["-ngl", layers]
    moe = _extra_args_device(argv, {"--n-cpu-moe", "-ncmoe"})
    if _extra_args_set_any_flag(argv, {"--cpu-moe", "-cmoe"}):
        # llama-bench only takes a count; more than any model has means every layer.
        moe = "999"
    if moe and moe.isdigit():
        flags += ["-ncmoe", moe]
    return _Placement(env, flags)


def _command(
    binary: Path,
    gguf: str,
    request: LlamaBenchRequest,
    placement: Sequence[str] = (),
) -> list[str]:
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
        cmd += ["-ngl", str(request.n_gpu_layers)]
    return [*cmd, *placement]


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


def _run(job: _Job, binary: Path, gguf: str, placement: _Placement) -> None:
    from core.inference.llama_cpp import LlamaCppBackend
    from utils.process_lifetime import forget_pid

    status = "error"
    try:
        env = LlamaCppBackend._llama_server_env_for_binary(str(binary))
        for name, value in placement.env.items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = value
        job.proc = _spawn(_command(binary, gguf, job.request, placement.flags), env)
        if job.cancelled:
            job.proc.terminate()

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
        # Before the status turns terminal: the tab puts chat's model back as soon as it sees it.
        _lease_until_restored(job.id)
        job.finished_at = int(time.time() * 1000)
        job.stage = ""
        if job.rows:
            try:
                _save(job, status)
            except Exception as exc:
                # The tab lists saved runs, so it has to be told to keep showing this one.
                job.unsaved = True
                status = "error"
                job.error = job.error or f"Couldn't save the run: {exc}"[:500]
        # Last, so a client that sees it terminal finds the run already saved.
        job.status = status


def _refuse_beside_other_gpu_work() -> None:
    """Another model or a training run on the GPU would change the numbers and take the memory."""
    from core.export import get_export_backend
    from core.inference import gpu_arbiter, model_slots
    from routes.inference import _training_is_active

    if _training_is_active():
        raise HTTPException(
            status_code = 409,
            detail = "Training is running. Start llama-bench once it finishes.",
        )
    export = get_export_backend()
    if export.is_export_active() or (export.current_checkpoint and export.is_worker_alive()):
        raise HTTPException(
            status_code = 409,
            detail = "An export is using the GPU. Start llama-bench once it finishes.",
        )
    decisions = sys.modules.get("core.systemone.laya_runtime")
    if (
        model_slots.resident()
        or any(
            gpu_arbiter.holds(kind)
            for kind in (gpu_arbiter.DIFFUSION, gpu_arbiter.VIDEO, gpu_arbiter.DECISIONS)
        )
        or (decisions is not None and decisions.occupies_gpu())
    ):
        raise HTTPException(
            status_code = 409,
            detail = "Other models are loaded beside chat's. Unload them first, so llama-bench has "
            "the GPU to itself.",
        )


def _owner_only() -> None:
    if account_access.managed_account():
        raise HTTPException(status_code = 403, detail = "llama-bench is for the owner account")


@router.get("/status")
def status(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    from routes.inference import get_llama_cpp_backend

    backend = get_llama_cpp_backend()
    loaded = backend.is_loaded and bool(backend.gguf_path)
    with _lock:
        job = _job.snapshot() if _job else None
    loaded_model = _public({"model": backend.model_identifier if loaded else None}, via_api_key)
    return {
        "available": find_llama_bench() is not None,
        "model": loaded_model["model"] if loaded_model else None,
        "ggufVariant": backend.hf_variant if loaded and loaded_model else None,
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
    _refuse_if_running()
    await asyncio.to_thread(_refuse_beside_other_gpu_work)
    from models.inference import UnloadRequest
    from routes.inference import (
        _peek_inference_backend,
        _unload_model_impl,
        get_llama_cpp_backend,
    )

    backend = get_llama_cpp_backend()
    gguf, model, variant = backend.gguf_path, backend.model_identifier, backend.hf_variant
    if not (backend.is_loaded and gguf and model):
        raise HTTPException(status_code = 409, detail = "Load a GGUF model first")
    if _launched_with(backend, "--lora", "--lora-scaled"):
        raise HTTPException(
            status_code = 409,
            detail = "llama-bench cannot apply a LoRA adapter, so it would measure the base model. "
            "Load a merged GGUF instead.",
        )
    if _launched_with(backend, "--ple"):
        raise HTTPException(
            status_code = 409,
            detail = "llama-bench cannot load a separate Engram table. Choose the built-in Engram "
            "Table in chat's Run Settings and reload the model first.",
        )
    placement = _placement(backend, request)
    with _lock:
        _refuse_if_running()
        job = _Job(request, model, variant)
        _claim_lease(job.id)
        _job = job
    try:
        # The real unload route, so chats still generating refuse it with 409 and keep-warm
        # forgets the model instead of reloading it under llama-bench.
        await _unload_model_impl(UnloadRequest(model_path = model), current_subject)
        # A swap that passed its own lease check first may have loaded a model of either backend.
        other = _peek_inference_backend()
        if backend.is_active or (other is not None and other.active_model_name):
            raise HTTPException(
                status_code = 409,
                detail = "Chat's model changed while the run was starting. Try again.",
            )
        # Again: a load or training start may have passed its own check before the lease was taken.
        await asyncio.to_thread(_refuse_beside_other_gpu_work)
    except BaseException:
        with _lock:
            if _job is job:
                _job = None
        _release_lease(job.id)
        raise
    threading.Thread(target = _run, args = (job, binary, gguf, placement), daemon = True).start()
    return _public(job.snapshot(), via_api_key)


@router.get("/run")
def current(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    with _lock:
        job = _job.snapshot() if _job else None
    return {"job": _public(job, via_api_key)}


def _kill_if_stuck(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout = KILL_AFTER_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()


@router.delete("/run")
def cancel(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    _owner_only()
    with _lock:
        job = _job
    if job is not None and job.status == "running":
        job.cancelled = True
        if job.proc is not None and job.proc.poll() is None:
            job.proc.terminate()
            threading.Thread(target = _kill_if_stuck, args = (job.proc,), daemon = True).start()
    return {"job": _public(job.snapshot() if job else None, via_api_key)}
