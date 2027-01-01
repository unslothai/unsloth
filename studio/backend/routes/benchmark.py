# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Evals routes: lm_eval runs against the loaded GGUF."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

import yaml

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from loggers import get_logger
from utils.utils import safe_error_detail

backend_path = Path(__file__).parent.parent.parent
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

from auth.authentication import (
    authenticated_via_api_key,
    get_current_credential,
    get_current_subject,
)
from hub.utils.host_paths import host_paths_visible, redact_host_paths, redact_paths_in_text
from utils.account_context import AccountContext, current_account
from utils.host_policy import LOOPBACK_FALLBACK_HOST, dial_host
from utils.paths.storage_roots import outputs_root

from models.benchmark import (
    BenchmarkRunRequest,
    BenchmarkRunSummary,
    BenchmarkRunListResponse,
    BenchmarkRunDetail,
    BenchmarkStatusResponse,
    BenchmarkOperationResponse,
    BenchmarkTaskConfigResponse,
    BenchmarkTaskInfo,
    BenchmarkTasksResponse,
    BenchmarkGraphRequest,
    BenchmarkExportRequest,
)

from core.benchmark import (
    resolve_model_details,
    parse_run_summary,
    extract_samples,
    get_benchmark_backend,
    EvalRefused,
)


_CURATED_TASKS: list[BenchmarkTaskInfo] = [
    BenchmarkTaskInfo(
        id = "mmlu",
        name = "MMLU",
        description = "Massive Multitask Language Understanding",
        task_type = "log_likelihood",
    ),
    BenchmarkTaskInfo(
        id = "mmlu_pro",
        name = "MMLU-Pro",
        description = "MMLU-Pro (more challenging MMLU variant)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "gpqa_main_cot_zeroshot",
        name = "GPQA",
        description = "Google Proof Q&A (PhD-level science, CoT zero-shot)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "hellaswag",
        name = "HellaSwag",
        description = "Commonsense reasoning (sentence completion)",
        task_type = "log_likelihood",
    ),
    BenchmarkTaskInfo(
        id = "arc_challenge",
        name = "ARC-Challenge",
        description = "AI2 Reasoning Challenge (challenge split)",
        task_type = "log_likelihood",
    ),
    BenchmarkTaskInfo(
        id = "winogrande",
        name = "WinoGrande",
        description = "Winograd schema coreference",
        task_type = "log_likelihood",
    ),
    BenchmarkTaskInfo(
        id = "gsm8k",
        name = "GSM8K",
        description = "Grade-school math (5-shot, chain-of-thought)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "hendrycks_math",
        name = "MATH",
        description = "Hendrycks MATH (mathematical reasoning)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "ifeval",
        name = "IFEval",
        description = "Instruction Following Evaluation",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "truthfulqa_mc1",
        name = "TruthfulQA MC1",
        description = "Truthfulness & safety (single-true)",
        task_type = "log_likelihood",
    ),
    BenchmarkTaskInfo(
        id = "truthfulqa_mc2",
        name = "TruthfulQA MC2",
        description = "Truthfulness & safety (multi-true)",
        task_type = "log_likelihood",
    ),
    BenchmarkTaskInfo(
        id = "longbench",
        name = "LongBench",
        description = "Long-context understanding (multi-task)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "bbh",
        name = "BBH",
        description = "Big Bench Hard (chain-of-thought few-shot)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "bbh_fewshot",
        name = "BBH (few-shot)",
        description = "Big Bench Hard (few-shot, no CoT)",
        task_type = "generation",
    ),
    BenchmarkTaskInfo(
        id = "bbh_zeroshot",
        name = "BBH (zero-shot)",
        description = "Big Bench Hard (zero-shot, no CoT)",
        task_type = "generation",
    ),
]

_task_cache: list[BenchmarkTaskInfo] | None = None
_task_cache_lock = threading.Lock()


def _build_task_cache() -> list[BenchmarkTaskInfo]:
    curated_map = {t.id: t for t in _CURATED_TASKS}
    try:
        if _lm_eval_available:
            manager = _get_task_manager()
            # A tag only selects tasks and has no score of its own to store.
            tags = set(manager.all_tags)
            all_names = [n for n in manager.all_tasks if n not in tags]
            logger.debug("Loaded %d tasks from lm_eval", len(all_names))
        else:
            logger.warning("lm_eval not available, using curated tasks only")
            all_names = list(curated_map.keys())
    except Exception as e:
        logger.warning(f"Failed to load lm_eval tasks: {e}")
        all_names = list(curated_map.keys())

    seen: set[str] = set()
    for name in all_names:
        if name not in curated_map:
            parent = None
            for t in _CURATED_TASKS:
                if name.startswith(t.id + "_"):
                    parent = t
                    break
            if parent is not None:
                curated_map[name] = BenchmarkTaskInfo(
                    id = name,
                    name = name,
                    description = parent.description,
                    task_type = parent.task_type,
                )
            else:
                curated_map[name] = BenchmarkTaskInfo(id = name, name = name)
        seen.add(name)
    for t in _CURATED_TASKS:
        if t.id not in seen:
            all_names.append(t.id)
    return [curated_map[n] for n in all_names]


def _get_task_cache() -> list[BenchmarkTaskInfo]:
    global _task_cache
    with _task_cache_lock:
        if _task_cache is None:
            try:
                _task_cache = _build_task_cache()
                logger.debug("Task cache built: %d tasks", len(_task_cache))
            except Exception as e:
                logger.error(f"Task cache build failed: {e}", exc_info = True)
                _task_cache = [t for t in _CURATED_TASKS]
        return _task_cache


def _is_registered_task(task: str) -> bool:
    """lm_eval also takes a path to a task YAML, which can import Python: only known names may run."""
    return any(t.id == task for t in _get_task_cache())


_task_mgr_cache = None


def _get_task_manager():
    global _task_mgr_cache
    if _task_mgr_cache is None:
        _task_mgr_cache = _lm_eval_tasks.TaskManager()
    return _task_mgr_cache


try:
    import lm_eval.tasks as _lm_eval_tasks
    _lm_eval_available = True
except ImportError:
    _lm_eval_available = False

router = APIRouter()
logger = get_logger(__name__)


@router.get("/tasks", response_model = BenchmarkTasksResponse)
async def list_benchmark_tasks(current_subject: str = Depends(get_current_subject)):
    """The curated shortlist merged with every lm_eval task."""
    try:
        tasks = await asyncio.to_thread(_get_task_cache)
        return BenchmarkTasksResponse(tasks = tasks)
    except Exception as e:
        logger.error(f"Error listing benchmark tasks: {e}", exc_info = True)
        raise HTTPException(
            status_code = 500,
            detail = "Failed to list benchmark tasks",
        )


@router.get("/task/{task_id}/config", response_model = BenchmarkTaskConfigResponse)
async def get_task_config(task_id: str, current_subject: str = Depends(get_current_subject)):
    """Load a single task's YAML config and return its metadata (num_fewshot, etc.)."""
    if not _lm_eval_available:
        return BenchmarkTaskConfigResponse(task_id = task_id, num_fewshot = None)

    try:
        task_mgr = _get_task_manager()
        idx = task_mgr.task_index.get(task_id)
        if idx is None:
            return BenchmarkTaskConfigResponse(task_id = task_id, num_fewshot = None)

        # task_index entries are dicts or Entry objects depending on the lm_eval version.
        yaml_path = idx.get("yaml_path") if hasattr(idx, "get") else getattr(idx, "yaml_path", None)
        if not yaml_path or yaml_path == -1:
            return BenchmarkTaskConfigResponse(task_id = task_id, num_fewshot = None)

        # lm_eval YAMLs use !function tags; register a no-op constructor for them.
        yaml.add_constructor("!function", lambda loader, node: None, Loader = yaml.FullLoader)
        with open(yaml_path, encoding = "utf-8") as f:
            cfg = yaml.full_load(f)
        if not isinstance(cfg, dict):
            return BenchmarkTaskConfigResponse(task_id = task_id, num_fewshot = None)
        nf = cfg.get("num_fewshot")
        # null: no default, the user can set one. 0: few-shot is disabled.
        if nf is None:
            num_fewshot: int | None = None
        else:
            num_fewshot = int(nf)
        return BenchmarkTaskConfigResponse(task_id = task_id, num_fewshot = num_fewshot)
    except Exception as e:
        logger.warning(f"Failed to load config for task '{task_id}': {e}")
        return BenchmarkTaskConfigResponse(task_id = task_id, num_fewshot = None)


# lm_eval with the gguf backend is not on PyPI yet (EleutherAI/lm-evaluation-harness#4012).
_LM_EVAL_INSTALL_HINT = (
    "lm_eval is not installed. Install it into Unsloth Studio's Python environment with: "
    "pip install 'lm_eval[hf,api] @ git+https://github.com/EleutherAI/lm-evaluation-harness.git"
    "@ad8737ae7fad24cf64e50fc7fc31397bff586b9e'"
)


def _without_api_keys(value: Any) -> Any:
    """Remove keys from older results and nested task metadata before saving or exporting."""
    if isinstance(value, dict):
        return {
            k: ("<redacted>" if k == "api_key" else _without_api_keys(v)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_without_api_keys(v) for v in value]
    return value


def _redact_eval_run(run: dict, *, via_api_key: bool) -> dict:
    """``model`` and ``output_path`` are absolute host paths; API-key callers get
    the same redaction the sweep runs route applies (routes/benchmarks._redact_run)."""
    if host_paths_visible(via_api_key):
        return run
    ids = redact_host_paths({"active_model": run.get("model")}, via_api_key = via_api_key)
    out = dict(run)
    out["model"] = ids["active_model"]
    if out.get("output_path"):
        out["output_path"] = os.path.basename(str(out["output_path"]))
    return out


def _run_hidden_from(backend, viewer: AccountContext) -> bool:
    """The last run can outlive its account, even on a now single-user install."""
    owner = getattr(backend, "_result_account", None)
    return isinstance(owner, AccountContext) and owner.account_id != viewer.account_id


def _gguf_backend_supported() -> bool:
    """PyPI lm_eval (and unsloth[eval]) ships an older ``gguf`` model that
    StudioGGUFLM cannot drive; only the pinned commit has the server-slot API."""
    try:
        from lm_eval.models.gguf import GGUFLM
    except Exception:
        return False
    return hasattr(GGUFLM, "_detect_total_slots") and hasattr(GGUFLM, "_post_with_retries")


def _gguf_model_loaded() -> bool:
    """StudioGGUFLM scores through llama-server's /tokenize, so MLX, safetensors and LoRA loads cannot run."""
    try:
        from routes.inference import get_llama_cpp_backend
        return bool(get_llama_cpp_backend().is_loaded)
    except Exception as e:
        logger.debug("Could not read the llama.cpp backend: %s", e)
        return False


def _requested_model_resident(model: str) -> bool:
    """lm_eval scores whatever llama-server holds, so the run's label must name that model."""
    try:
        from core.inference.openai_auto_download import split_model_ref
        from routes.inference import _llama_status_checkpoint_id, get_llama_cpp_backend

        llama = get_llama_cpp_backend()
        want = model.strip()
        resident = {getattr(llama, "model_identifier", None)}
        try:
            resident.add(_llama_status_checkpoint_id(llama))
        except Exception as e:
            logger.debug("Could not read the loaded GGUF's public id: %s", e)
        resident.discard(None)
        if want in resident:
            return True
        base, variant = split_model_ref(want)
        for held in resident:
            held_base, held_variant = split_model_ref(held)
            loaded_variant = held_variant or getattr(llama, "hf_variant", None)
            if held_base == base and (
                variant is None or (loaded_variant or "").lower() == variant.lower()
            ):
                return True
    except Exception as e:
        logger.debug("Could not compare the requested model with the loaded GGUF: %s", e)
    return False


def _run_model_label(model: str) -> str:
    """A Hub repo holds every quant, so name the loaded one: two quants of a repo stay apart."""
    try:
        from core.inference.openai_auto_download import split_model_ref
        from hub.utils.paths import is_valid_repo_id
        from routes.inference import get_llama_cpp_backend

        base, variant = split_model_ref(model)
        if variant is not None or not is_valid_repo_id(base):
            return model  # already pinned, or a local file whose name carries the quant
        llama = get_llama_cpp_backend()
        loaded = llama.is_loaded and split_model_ref(llama.model_identifier or "")[0] == base
        if loaded and llama.hf_variant:
            return f"{base}:{llama.hf_variant}"
    except Exception as e:
        logger.debug("Could not read the loaded GGUF variant: %s", e)
    return model


def _projector_loaded() -> bool:
    try:
        from routes.inference import get_llama_cpp_backend
        return bool(getattr(get_llama_cpp_backend(), "_is_vision", False))
    except Exception as e:
        logger.debug("Could not read the loaded GGUF's projector: %s", e)
        return False


def _studio_base_url(http_request: Request) -> Optional[str]:
    """The address this server listens on, for lm_eval's requests back to it."""
    from utils.studio_tls import loopback_http_port

    state = http_request.app.state
    # Over TLS, server_port speaks HTTPS only.
    if (loopback := loopback_http_port(state)) is not None:
        return f"http://127.0.0.1:{loopback}"
    port = getattr(state, "server_port", None)
    if not isinstance(port, int) or port <= 0:
        return None
    host = getattr(state, "server_request_host", None)
    if not isinstance(host, str) or not host:
        host = LOOPBACK_FALLBACK_HOST
    return f"http://{dial_host(host)}:{port}"


@router.post("/run", response_model = BenchmarkOperationResponse)
async def run_benchmark(
    request: BenchmarkRunRequest,
    http_request: Request,
    credential: tuple = Depends(get_current_credential),
):
    """Run a benchmark on the specified model using lm_eval."""
    current_subject, generation = credential
    account = current_account()
    backend = get_benchmark_backend()

    api_key_id: int | None = None
    run_seq: int | None = None
    lease_holder: str | None = None
    activity: Any = None
    started = False

    try:
        if not _lm_eval_available or not _gguf_backend_supported():
            raise HTTPException(
                status_code = 400,
                detail = _LM_EVAL_INSTALL_HINT,
            )
        if not await asyncio.to_thread(_is_registered_task, request.task):
            raise HTTPException(status_code = 400, detail = "Unknown benchmark task.")
        # With several models kept loaded, every check below reads the one serving this name.
        from hub.services.models import account_access
        from routes.inference import (
            _benchmark_slot_visible,
            _require_named_model_access,
            _route_to_benchmark_slot,
        )

        # Before anything says whether it is loaded: another account's private model answers 404.
        if account_access.managed_account():
            await _require_named_model_access(request.checkpoint_path, http_request)
        if not await _route_to_benchmark_slot(request.checkpoint_path):
            raise HTTPException(status_code = 404, detail = "Model not found")
        if not _gguf_model_loaded():
            raise HTTPException(
                status_code = 400,
                detail = "Evals score GGUF models only. Load a GGUF model and try again.",
            )
        if not _requested_model_resident(request.checkpoint_path):
            raise HTTPException(
                status_code = 409,
                detail = "The model picked for this eval is not the one loaded. Load it and try again.",
            )

        # Claim synchronously: checking here and claiming later on
        # the executor thread let two concurrent requests both start a run.
        run_seq = backend.try_begin(account, request.run_token)
        if run_seq is None:
            raise HTTPException(
                status_code = 409,
                detail = "A benchmark is already running."
                if backend.is_active()
                else "The stopped benchmark is still finishing. Try again in a moment.",
            )
        # A sweep or llama-bench reloads the one llama-server: the Eval would score its variants.
        from routes.benchmarks import claim_run_lease

        # Secret: a lease holder's loads pass the Eval fence, and run_seq is easy to guess.
        holder = f"evals-{run_seq}-{secrets.token_urlsafe(16)}"
        if not claim_run_lease(holder, "evals"):
            raise HTTPException(
                status_code = 409,
                detail = "Another benchmark is running, or a model is still loading. "
                "Let it finish, then try again.",
            )
        lease_holder = holder

        # A dataset download can outlast the idle-unload TTL with no request to keep the model loaded.
        from core.inference.llama_keepwarm import InferenceActivityReservation

        activity = InferenceActivityReservation()
        activity.reserve()
        await activity.start()
        if not await asyncio.to_thread(_benchmark_slot_visible):
            raise HTTPException(status_code = 404, detail = "Model not found")
        # An unload already past its own checks finished while start() waited.
        if not _gguf_model_loaded() or not _requested_model_resident(request.checkpoint_path):
            raise HTTPException(
                status_code = 409,
                detail = "The model was unloaded before the eval started. Load it and try again.",
            )

        _run_start = time.monotonic()

        ts = time.strftime("%Y%m%d_%H%M%S")
        # The folder name is the run's id: two runs of a task can start within one second.
        run_name = f"benchmark_{request.task}_{ts}_{secrets.token_hex(3)}"
        output_path = str(outputs_root() / "evals" / run_name)

        # Requests carry the quant too: a bare repo id goes to whichever kept quant was used last.
        model_label = _run_model_label(request.checkpoint_path)
        lm_eval_kwargs = resolve_model_details(
            model_label,
            task = request.task,
            server_url = _studio_base_url(http_request),
            batch_size = request.batch_size,
            num_fewshot = request.num_fewshot,
            max_tokens = request.max_tokens,
            has_projector = _projector_loaded(),
        )
        logger.debug(
            "lm_eval.simple_evaluate kwargs:\n%s", json.dumps(lm_eval_kwargs, indent = 2, default = str)
        )

        if lm_eval_kwargs.get("model") == "unsloth-studio-gguf":
            from datetime import datetime, timedelta, timezone
            from auth.storage import CredentialRotated, create_api_key

            # Admission can outlast the session or even the account that requested the run.
            if generation is None:
                raise HTTPException(status_code = 401, detail = "Invalid or expired token")
            expires_at = (datetime.now(timezone.utc) + timedelta(days = 3)).isoformat()
            try:
                raw_key, row = create_api_key(
                    username = current_subject,
                    name = "benchmark-run",
                    expires_at = expires_at,
                    internal = True,
                    expect_gen = generation,
                    account_id = None if account.is_owner else account.account_id,
                )
            except CredentialRotated as exc:
                raise HTTPException(status_code = 401, detail = "Invalid or expired token") from exc
            api_key_id = row["id"]
            lm_eval_kwargs["_api_key"] = raw_key
            logger.info("Minted ephemeral API key for benchmark run")

        loop = asyncio.get_event_loop()
        started = True
        results = await loop.run_in_executor(
            None, lambda: backend.run(lm_eval_kwargs, account, op_seq = run_seq)
        )

        # A cancelled run returns {}; by then a new run may already own the backend.
        if not results or backend.was_cancelled():
            backend._append_log("status", "Benchmark cancelled.")
            return BenchmarkOperationResponse(
                success = False,
                message = "Benchmark cancelled",
                details = {"checkpoint_path": request.checkpoint_path, "cancelled": True},
            )

        if output_path:
            try:
                os.makedirs(output_path, exist_ok = True)
                results_path = os.path.join(output_path, "results.json")
                with open(results_path, "w", encoding = "utf-8") as f:
                    json.dump(_without_api_keys(results), f, indent = 2, default = str)
                backend._append_log("stdout", f"Results saved to {results_path}")
            except Exception as e:
                logger.warning(f"Failed to save benchmark results: {e}")

        try:
            from storage.studio_db import (
                insert_benchmark_run,
                insert_benchmark_samples,
            )
            run_summary = parse_run_summary(
                os.path.basename(output_path) if output_path else f"benchmark_{request.task}",
                results,
                task = request.task,
            )
            if run_summary is not None:
                insert_benchmark_run(
                    id = run_summary["id"],
                    task = run_summary["task"],
                    model = run_summary["model"],
                    metrics = run_summary["metrics"],
                    n_samples = run_summary["n_samples"],
                    output_path = output_path or "",
                    duration_seconds = time.monotonic() - _run_start,
                    num_fewshot = run_summary.get("num_fewshot"),
                )
                backend._append_log("stdout", "Results stored in database")
        except Exception as e:
            logger.error(f"Failed to store benchmark results in DB: {e}", exc_info = True)
            raise HTTPException(
                status_code = 500,
                detail = "The eval finished, but its result could not be saved to History.",
            )
        if run_summary is not None:
            # The score is saved by now; without its samples the run is still worth keeping.
            try:
                samples = extract_samples(results, run_summary["task"])
                if samples:
                    insert_benchmark_samples(run_summary["id"], samples)
            except Exception as e:
                logger.warning(f"Failed to store benchmark samples in DB: {e}")

        task_results = results.get("results", {})
        backend._append_log("stdout", "Results:")
        for task_name, metrics in task_results.items():
            acc = metrics.get("acc,none", metrics.get("acc", "N/A"))
            stderr = metrics.get("acc_stderr,none", None)
            line = f"  {task_name}: acc={acc}" + (f" ± {stderr}" if stderr else "")
            backend._append_log("stdout", line)
        backend._append_log("status", "Benchmark complete.")
        backend.finish(op_seq = run_seq)

        return BenchmarkOperationResponse(
            success = True,
            message = f"Benchmark completed for {request.checkpoint_path}",
            details = {
                "checkpoint_path": request.checkpoint_path,
                "results": task_results,
            },
        )
    except HTTPException:
        raise
    except EvalRefused as e:
        backend._append_log("stderr", f"Error: {e}")
        raise HTTPException(status_code = 400, detail = str(e))
    except Exception as e:
        backend._append_log("stderr", f"Error: {safe_error_detail(e)}")
        logger.error(f"Error running benchmark: {e}", exc_info = True)
        raise HTTPException(
            status_code = 500,
            detail = f"Failed to run benchmark: {safe_error_detail(e)}",
        )
    finally:
        if lease_holder is not None:
            from routes.benchmarks import release_run_lease

            # A stopped run's requests reach the server until its worker returns: hold the lease
            # until then, so no sweep or llama-bench can start under them.
            holder = lease_holder

            def worker_returned() -> None:
                release_run_lease(holder)
                if activity is not None:
                    activity.finish()

            backend.after_worker(worker_returned)
        if run_seq is not None and not started:
            # Refused before lm_eval started (bad request, key minting): free the slot.
            backend.release(run_seq)
        elif run_seq is not None:
            # No-op unless this request's run is still the active one, i.e.
            # lm_eval returned but handling its results raised.
            backend.finish(op_seq = run_seq, error = "Failed to store benchmark results")
        if api_key_id is not None:
            try:
                from auth.storage import revoke_internal_api_key
                revoke_internal_api_key(api_key_id)
                logger.info("Revoked ephemeral benchmark API key")
            except Exception as e:
                logger.warning("Failed to revoke benchmark API key: %s", e)


@router.post("/cancel", response_model = BenchmarkOperationResponse)
async def cancel_benchmark(current_subject: str = Depends(get_current_subject)):
    """Cancel the in-flight benchmark."""
    try:
        backend = get_benchmark_backend()
        if _run_hidden_from(backend, current_account()):
            return BenchmarkOperationResponse(
                success = True,
                message = "No active benchmark to cancel",
                details = {"cancelled": False},
            )
        was_active = backend.cancel()
        return BenchmarkOperationResponse(
            success = True,
            message = "Benchmark cancelled" if was_active else "No active benchmark to cancel",
            details = {"cancelled": was_active},
        )
    except Exception as e:
        logger.error(f"Error cancelling benchmark: {e}", exc_info = True)
        raise HTTPException(
            status_code = 500,
            detail = "Failed to cancel benchmark",
        )


@router.get("/status", response_model = BenchmarkStatusResponse)
async def get_benchmark_status(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Get benchmark backend status."""
    try:
        backend = get_benchmark_backend()
        if _run_hidden_from(backend, current_account()):
            # Busy-ness stays visible so Run reports the 409, nothing else does.
            return BenchmarkStatusResponse(
                is_benchmark_active = backend.is_active(), can_cancel = False
            )
        error = backend.get_last_error()
        if error and not host_paths_visible(via_api_key):
            error = redact_paths_in_text(error)
        return BenchmarkStatusResponse(
            is_benchmark_active = backend.is_active(),
            last_op_status = backend.get_last_op_status(),
            last_op_error = error,
            run_token = backend.get_run_token(),
        )
    except Exception as e:
        logger.error(f"Error getting benchmark status: {e}", exc_info = True)
        raise HTTPException(
            status_code = 500,
            detail = "Failed to get benchmark status",
        )


def _live_progress(backend) -> Optional[dict]:
    """Progress of the run in flight; none while idle, so a stream opened just
    before ``/run`` lands doesn't show the previous run's last count."""
    return backend.get_latest_progress() if backend.is_active() else None


@router.get("/logs/stream")
async def stream_benchmark_logs(
    request: Request,
    since: Optional[int] = Query(
        None,
        description = "Return log entries with seq strictly greater than this cursor.",
    ),
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Eval logs as SSE: `log` lines (id = seq, resumed via `since` or Last-Event-ID),
    `progress` while a run is live, and an idle `heartbeat` carrying {"active"}."""
    backend = get_benchmark_backend()
    viewer = current_account()
    show_paths = host_paths_visible(via_api_key)

    # Resume cursor: explicit `since` wins, then Last-Event-ID on reconnect.
    last_event_id = request.headers.get("last-event-id")
    if since is None and last_event_id is not None:
        try:
            since = int(last_event_id)
        except ValueError:
            pass

    if since is not None:
        cursor = max(0, int(since))
    elif backend.is_active():
        # First connect mid-run: replay the whole current run.
        cursor = backend.get_run_start_seq()
    else:
        # Idle (the stream can open just before /run lands): skip the last run's logs.
        cursor = backend.get_current_log_seq()

    async def event_generator() -> AsyncGenerator[str, None]:
        nonlocal cursor
        yield "retry: 3000\n\n"

        last_yield = time.monotonic()
        last_progress = None
        try:
            while True:
                if await request.is_disconnected():
                    return

                entries, new_cursor = backend.get_logs_since(cursor)
                if entries and _run_hidden_from(backend, viewer):
                    cursor = new_cursor
                    entries = []
                if entries:
                    for entry in entries:
                        line = entry.get("line", "")
                        payload = json.dumps(
                            {
                                "stream": entry.get("stream", "stdout"),
                                "line": line if show_paths else redact_paths_in_text(line),
                                "ts": entry.get("ts"),
                            }
                        )
                        yield _format_sse(
                            payload,
                            event = "log",
                            event_id = int(entry.get("seq", 0)),
                        )
                    cursor = new_cursor
                    last_yield = time.monotonic()
                else:
                    now = time.monotonic()
                    if now - last_yield > 10.0:
                        yield _format_sse(
                            json.dumps({"active": backend.is_active()}),
                            event = "heartbeat",
                            event_id = cursor,
                        )
                        last_yield = now

                progress = _live_progress(backend)
                if (
                    progress is not None
                    and progress != last_progress
                    and not _run_hidden_from(backend, viewer)
                ):
                    last_progress = progress
                    yield _format_sse(json.dumps(progress), event = "progress")

                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            # Client disconnected mid-yield: end cleanly so StreamingResponse finalizes.
            return
        except Exception as exc:
            logger.error("Benchmark log stream failed: %s", exc, exc_info = True)
            try:
                yield _format_sse(
                    json.dumps({"error": safe_error_detail(exc)}),
                    event = "error",
                )
            except Exception:
                pass

    return StreamingResponse(
        event_generator(),
        media_type = "text/event-stream",
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/runs", response_model = BenchmarkRunListResponse)
async def list_benchmark_runs(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """List past benchmark runs, newest first."""
    try:
        from storage.studio_db import list_benchmark_runs as db_list_runs
        runs = db_list_runs()
        return BenchmarkRunListResponse(
            runs = [BenchmarkRunSummary(**_redact_eval_run(r, via_api_key = via_api_key)) for r in runs]
        )
    except Exception as e:
        logger.error(f"Error listing benchmark runs: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to list benchmark runs")


@router.get("/runs/{run_id}", response_model = Optional[BenchmarkRunDetail])
async def get_benchmark_run_detail(
    run_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Get full detail for a single benchmark run, including per-sample results."""
    try:
        from storage.studio_db import get_benchmark_run_detail as db_get_detail

        detail = db_get_detail(run_id)
        if detail is None:
            raise HTTPException(status_code = 404, detail = "Benchmark run not found")
        return BenchmarkRunDetail(**_redact_eval_run(detail, via_api_key = via_api_key))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading benchmark run: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to load benchmark run")


@router.delete("/runs/{run_id}", response_model = BenchmarkOperationResponse)
async def delete_benchmark_run(run_id: str, current_subject: str = Depends(get_current_subject)):
    """Delete a benchmark run and its per-sample data."""
    import shutil
    try:
        from storage.studio_db import get_benchmark_run as db_get_run
        from storage.studio_db import delete_benchmark_run as db_delete_run

        run = db_get_run(run_id)
        if run is None:
            raise HTTPException(status_code = 404, detail = "Benchmark run not found")

        output_path = run.get("output_path")
        if output_path and os.path.isdir(output_path):
            try:
                shutil.rmtree(output_path)
            except Exception as e:
                logger.warning(f"Failed to delete output directory {output_path}: {e}")

        db_delete_run(run_id)
        return BenchmarkOperationResponse(
            success = True,
            message = f"Deleted benchmark run {run_id}",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting benchmark run: {e}", exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to delete benchmark run")


def _format_sse(
    data: str,
    event: str,
    event_id: Optional[int] = None,
) -> str:
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {data}")
    lines.append("")
    lines.append("")
    return "\n".join(lines)


@router.post("/graph")
async def generate_benchmark_graph(
    request: BenchmarkGraphRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Generate a benchmark comparison chart as a PNG image."""
    from fastapi.responses import Response
    from storage.studio_db import get_benchmark_run_detail as db_get_run_detail

    try:
        if len(request.run_ids) < 1:
            raise HTTPException(
                status_code = 400,
                detail = "At least one run ID is required.",
            )

        if request.chart_type not in ("bar", "line", "grouped_bar", "radar"):
            raise HTTPException(
                status_code = 400,
                detail = f"Invalid chart type: {request.chart_type}. Must be 'bar', 'line', 'grouped_bar', or 'radar'.",
            )

        _VALID_THEMES = {
            "light",
            "dark",
            "unsloth-dark",
            "ggplot",
            "fivethirtyeight",
            "bmh",
            "grayscale",
            "seaborn-v0_8",
            "seaborn-v0_8-darkgrid",
        }
        if request.theme not in _VALID_THEMES:
            import matplotlib.style
            if request.theme not in matplotlib.style.available:
                raise HTTPException(
                    status_code = 400,
                    detail = f"Invalid theme: '{request.theme}'. Not a built-in theme or a known matplotlib style.",
                )

        runs = []
        for run_id in request.run_ids:
            run = db_get_run_detail(run_id)
            if run is None:
                raise HTTPException(
                    status_code = 404,
                    detail = f"Benchmark run not found: {run_id}",
                )
            runs.append(_redact_eval_run(run, via_api_key = via_api_key))

        from core.benchmark.graph import generate_chart, has_score

        # A run without this metric has no bar, as in the preview: a 0% would read as its score.
        runs = [run for run in runs if has_score(run, request.metric)]
        if not runs:
            raise HTTPException(
                status_code = 400, detail = "None of the selected runs has a score for this metric."
            )

        if request.chart_type == "radar":
            # generate_chart raises for this, and the catch-all below would hide why.
            n_tasks = len({run.get("task", "???") for run in runs})
            if n_tasks < 3:
                raise HTTPException(
                    status_code = 400,
                    detail = f"Radar charts need at least 3 different tasks, but only {n_tasks} "
                    "have a score. Use a bar or grouped bar chart for fewer tasks.",
                )

        png_bytes = await asyncio.to_thread(
            generate_chart,
            runs = runs,
            chart_type = request.chart_type,
            metric = request.metric,
            width = request.width,
            height = request.height,
            theme = request.theme,
        )

        return Response(
            content = png_bytes,
            media_type = "image/png",
            headers = {
                "Content-Disposition": 'attachment; filename="benchmark-chart.png"',
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating benchmark graph: {e}", exc_info = True)
        raise HTTPException(
            status_code = 500,
            detail = f"Failed to generate chart: {safe_error_detail(e)}",
        )


@router.post("/export")
async def export_benchmark_runs(
    request: BenchmarkExportRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
):
    """Export benchmark runs as JSON with metadata and results.json contents."""
    from fastapi.responses import Response
    from storage.studio_db import get_benchmark_run_detail as db_get_run_detail

    try:
        if len(request.run_ids) < 1:
            raise HTTPException(
                status_code = 400,
                detail = "At least one run ID is required.",
            )

        exported = []
        for run_id in request.run_ids:
            run = db_get_run_detail(run_id)
            if run is None:
                raise HTTPException(
                    status_code = 404,
                    detail = f"Benchmark run not found: {run_id}",
                )

            output_path = run.get("output_path", "")
            results_json = None
            if output_path:
                results_path = os.path.join(output_path, "results.json")
                if os.path.isfile(results_path):
                    try:
                        with open(results_path, "r", encoding = "utf-8") as f:
                            results_json = _without_api_keys(json.load(f))
                    except Exception as e:
                        logger.warning(f"Failed to read results.json for {run_id}: {e}")

            entry = {
                "id": run.get("id"),
                "task": run.get("task"),
                "model": run.get("model"),
                "metrics": run.get("metrics", []),
                "n_samples": run.get("n_samples", 0),
                "num_fewshot": run.get("num_fewshot"),
                "created_at": run.get("created_at"),
                "output_path": output_path,
                "correct_count": run.get("correct_count", 0),
                "total_count": run.get("total_count", 0),
                "samples": run.get("samples", []),
                "results": results_json,
            }
            if not host_paths_visible(via_api_key):
                # results.json repeats the model path throughout its configs.
                entry = _redact_eval_run(entry, via_api_key = via_api_key)
                entry["results"] = None
            exported.append(entry)

        payload = json.dumps(exported, indent = 2, default = str)
        return Response(
            content = payload,
            media_type = "application/json",
            headers = {
                "Content-Disposition": 'attachment; filename="benchmark-export.json"',
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error exporting benchmark runs: {e}", exc_info = True)
        raise HTTPException(
            status_code = 500,
            detail = f"Failed to export runs: {safe_error_detail(e)}",
        )
