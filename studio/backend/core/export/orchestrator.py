# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Same API as ExportBackend; ML runs in a subprocess respawned on transformers version change."""

from core.training.account_jobs import (
    account_process_spec,
    init_job_owner,
    job_control,
    job_read,
    owned_job,
    validate_job_paths,
)
import atexit
import os
import structlog
from collections import deque
from fastapi import HTTPException
from loggers import get_logger
from loggers.job_errors import log_job_error
import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path
from hub.utils.hf_tokens import HfTokenArg
from typing import Any, Deque, Dict, List, Optional, Tuple
from utils.paths import outputs_root

logger = get_logger(__name__)

_CTX = mp.get_context("spawn")

# Max log lines kept per orchestrator (live log panel scrollback); ~1 MB worst-case.
_LOG_BUFFER_MAXLEN = 4000

# Inactivity budget (no log/status line), not a total runtime cap.
_EXPORT_INACTIVITY_TIMEOUT = 3600.0
CHECKPOINT_CHANGED = (
    "The loaded checkpoint changed since this export was requested; nothing was exported."
)
OP_CANCELLED = "Export cancelled"

# Capped outright: teardown chatter would otherwise renew an inactivity timer forever.
_CLEANUP_TIMEOUT = 30.0


def _sweep_reap_staging_of(pid: Optional[int]) -> None:
    """A dead worker cannot remove its temporary folders, a full model each, so this sweeps them."""
    try:
        import psutil
        from core.export.reap import sweep_reap_staging

        # A reaped POSIX child frees its pid: alive again, it may be another Studio's worker.
        if os.name != "nt" and pid is not None and psutil.pid_exists(pid):
            pid = None
        sweep_reap_staging(dead_pid = pid)
    except Exception as exc:  # noqa: BLE001 - cleanup must never block a stop
        logger.warning("Could not sweep REAP staging after the export worker stopped: %s", exc)


def _collect_worker_descendants(proc) -> list:
    """Collect before terminating the worker: children are reparented once it exits."""
    if not isinstance(proc, mp.process.BaseProcess):
        return []
    try:
        from utils.process_lifetime import collect_descendants
        return collect_descendants(proc.pid)
    except Exception as exc:  # noqa: BLE001 - cleanup must never block a stop
        logger.warning("Could not collect the export worker's child processes: %s", exc)
        return []


def _terminate_worker_descendants(descendants) -> None:
    if not descendants:
        return
    try:
        from utils.process_lifetime import terminate_descendants
        terminate_descendants(descendants)
    except Exception as exc:  # noqa: BLE001 - cleanup must never block a stop
        logger.warning("Could not stop the export worker's child processes: %s", exc)


class ExportOrchestrator:
    """Export backend orchestrator, subprocess-based. Same API surface as ExportBackend so
    routes/export.py needs minimal changes."""

    def __init__(self):
        init_job_owner(self, self.is_export_active, self.cancel_export, self._clear_account_result)
        self._proc: Optional[mp.Process] = None
        self._cmd_queue: Any = None
        self._resp_queue: Any = None
        # Serializes export ops so concurrent HTTP requests can't interleave commands.
        self._lock = threading.Lock()

        self.current_checkpoint: Optional[str] = None
        self.is_vision: bool = False
        self.is_peft: bool = False
        self.decision: Optional[Dict[str, Any]] = None

        # Thread-safe ring buffer of worker log lines; powers the export logs SSE endpoint.
        self._log_buffer: Deque[Dict[str, Any]] = deque(maxlen = _LOG_BUFFER_MAXLEN)
        self._log_lock = threading.Lock()
        # Monotonic seq, never reset, so SSE clients have a stable cursor across clear_logs().
        self._log_seq: int = 0
        # SSE defaults its cursor here so a late-connecting client still sees the full run.
        self._run_start_seq: int = 0
        # True while an export op runs; SSE ends the stream 1s after this flips False.
        self._export_active: bool = False
        # Set by cancel_export(), reset per run; tells a user cancel apart from a genuine subprocess crash
        self._cancel_requested: bool = False

        # Lets a client whose POST was cut by a tunnel 524 poll /api/export/status; _op_seq is the monotonic baseline for that
        self._op_lock = threading.Lock()
        self._op_seq: int = 0
        self._active_op_kind: Optional[str] = None
        # Op id for cancel(expected_op_id): stops only that op; ids pre-cancelled are refused.
        self._active_op_id: Optional[str] = None
        self._cancelled_op_ids: set = set()
        self._last_op: Optional[Dict[str, Any]] = None
        self._run: Optional[Dict[str, Any]] = None
        self._runs: Dict[str, Dict[str, Any]] = {}

        atexit.register(self._cleanup)
        logger.info("ExportOrchestrator initialized (subprocess mode)")

    # ------------------------------------------------------------------
    def _clear_account_result(self):
        # Under _account_job_lock: the worker holds the previous account's model; one that will not stop reports busy.
        if not self._shutdown_subprocess():
            raise HTTPException(status_code = 409, detail = {"code": "job_busy", "message": "Busy"})
        self.current_checkpoint = None
        self.is_vision = self.is_peft = False
        self.decision = None
        self._last_op = None
        self._run = None
        self._runs = {}
        self.clear_logs()

    def _append_log(self, entry: Dict[str, Any]) -> None:
        line = entry.get("line")
        if not line:
            return
        with self._log_lock:
            self._log_seq += 1
            self._log_buffer.append(
                {
                    "seq": self._log_seq,
                    "stream": entry.get("stream", "stdout"),
                    "line": line,
                    "ts": entry.get("ts", time.time()),
                }
            )

    def clear_logs(self) -> None:
        """Drops buffered lines but keeps the seq counter running, so clients' stable cursors stay valid."""
        with self._log_lock:
            self._log_buffer.clear()
            self._run_start_seq = self._log_seq

    @job_read(lambda self, cursor: ([], cursor))
    def get_logs_since(self, cursor: int) -> Tuple[List[Dict[str, Any]], int]:
        with self._log_lock:
            new_entries = [entry for entry in self._log_buffer if entry["seq"] > cursor]
        if new_entries:
            return new_entries, new_entries[-1]["seq"]
        return [], cursor

    @job_read(lambda self: 0)
    def get_current_log_seq(self) -> int:
        with self._log_lock:
            return self._log_seq

    @job_read(lambda self: 0)
    def get_run_start_seq(self) -> int:
        with self._log_lock:
            return self._run_start_seq

    def is_export_active(self) -> bool:
        return self._export_active

    def is_worker_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.is_alive()

    def was_cancelled(self) -> bool:
        return self._cancel_requested

    def _record_op_finished(
        self,
        success: bool,
        message: Optional[str],
        output_path: Optional[str],
        *,
        diagnostic: Optional[str] = None,
    ) -> None:
        """Called before _export_active clears, so an inactive op has its result visible."""
        with self._op_lock:
            self._op_seq += 1
            status = "cancelled" if self._cancel_requested else ("success" if success else "error")
            kind, op_id = self._active_op_kind, self._active_op_id
            self._last_op = {
                "seq": self._op_seq,
                "kind": kind,
                "id": op_id,
                "status": status,
                "output_path": output_path if success else None,
                "error": None if success else (message or None),
            }

        # message None: the exception propagates to the route. "" is a detail-less worker failure, still logged.
        if status == "error" and (diagnostic is not None or message is not None):
            operation = f"export.{kind.removeprefix('export_')}" if kind else "export"
            log_job_error(operation, diagnostic or message, op_id)

    @job_read(lambda self: None)
    def get_last_op(self) -> Optional[Dict[str, Any]]:
        with self._op_lock:
            return dict(self._last_op) if self._last_op is not None else None

    @job_read(lambda self: None)
    def get_active_op_kind(self) -> Optional[str]:
        return self._active_op_kind

    @owned_job()
    def start_run(
        self, run_id: str, steps_total: int, summary: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        self._run = {
            "id": run_id,
            "phase": "loading",
            "steps_done": 0,
            "steps_total": steps_total,
            "outputs": [],
            "error": None,
            "summary": summary,
        }
        # Kept by id so a caller that lost its POST still finds its result after a queued run starts.
        self._runs.pop(run_id, None)
        self._runs[run_id] = self._run
        while len(self._runs) > 16:
            self._runs.pop(next(iter(self._runs)))
        return self._run

    @job_read(lambda self, run_id = None: None)
    def get_run(self, run_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return self._runs.get(run_id, self._run) if run_id is not None else self._run

    def _begin_op(self, op_id: Optional[str]) -> bool:
        with self._op_lock:
            if op_id is not None and op_id in self._cancelled_op_ids:
                self._cancelled_op_ids.discard(op_id)
                return False
            # Reset here, before the id is cancellable, so a matching cancel that lands next is never erased.
            self._cancel_requested = False
            self._active_op_id = op_id
            return True

    def _end_op(self) -> None:
        with self._op_lock:
            self._active_op_id = None

    @job_control
    def cancel_export(self, expected_op_id: Optional[str] = None) -> bool:
        """Terminate the in-flight export subprocess immediately.

        An export op holds ``self._lock`` for its whole duration (blocked in
        ``_wait_response``), so we deliberately do NOT take the lock here -- we
        kill the worker process directly, which unblocks that wait and makes the
        in-flight op return a failure the caller surfaces as "cancelled".

        Only the export subprocess is touched; training and inference run in
        their own subprocesses and are left untouched.

        With ``expected_op_id`` only that op is stopped; when another op (or none) is running, the id is
        remembered so the op refuses to start, and False is returned.

        Returns True if a live subprocess was terminated, False if none ran.
        """
        if expected_op_id is None:
            proc = self._proc
            stopped = self._terminate_worker()
            self._sweep_stopped_worker(stopped, proc)
            return stopped
        # Held across the terminate so the op cannot end and another start in between.
        with self._op_lock:
            if self._active_op_id != expected_op_id:
                if len(self._cancelled_op_ids) >= 256:
                    self._cancelled_op_ids.clear()
                self._cancelled_op_ids.add(expected_op_id)
                return False
            proc = self._proc
            stopped = self._terminate_worker()
        # After the lock: the status route takes it on the event loop, and a delete can take seconds.
        self._sweep_stopped_worker(stopped, proc)
        return stopped

    @staticmethod
    def _sweep_stopped_worker(stopped: bool, proc: Any) -> None:
        if stopped and not proc.is_alive():
            _sweep_reap_staging_of(proc.pid)

    def _terminate_worker(self) -> bool:
        self._cancel_requested = True
        proc = self._proc
        if proc is None or not proc.is_alive():
            return False
        logger.info(
            "Export cancel requested: terminating export subprocess (pid=%s)",
            proc.pid,
        )
        descendants = _collect_worker_descendants(proc)
        try:
            proc.terminate()
            proc.join(timeout = 5)
        except Exception:
            pass
        if proc.is_alive():
            logger.warning("Export subprocess survived terminate, killing")
            try:
                proc.kill()
                proc.join(timeout = 3)
            except Exception:
                pass
        _terminate_worker_descendants(descendants)
        return True

    def _spawn_subprocess(self, config: dict) -> None:
        # Export does not evict loaded models; at least free an idle resident H3 sd-server.
        try:
            from core.inference.video_minimax_h3 import release_h3_native_servers
            release_h3_native_servers("export subprocess starting")
        except Exception as exc:  # noqa: BLE001 - never block an export on this
            logger.warning("Could not release the idle video sd-server for export: %s", exc)
        # Inside an op the install aborts on is_export_active(), so do not raise here.
        from utils.transformers_version import sidecar_swap_in_progress

        from utils.transformers_version import sidecar_swap_kind

        _swap_kind = sidecar_swap_kind()
        # A lazy REPAIR has no is_export_active check and may be rebuilding the sidecar now, so always refuse the spawn
        if _swap_kind == "repair" or (_swap_kind is not None and not self._export_active):
            from utils.transformers_version import SidecarSwapInProgress
            raise SidecarSwapInProgress(
                "A transformers installation is replacing the latest sidecar; "
                "retry when it completes."
            )
        from utils.native_path_leases import (
            native_path_secret_removed_for_child_start,
            run_without_native_path_secret,
        )
        from utils.hf_cache_settings import child_environment_for_spawn, get_hf_cache_paths
        from utils.process_lifetime import is_process_shutting_down

        cache_env = get_hf_cache_paths().child_env({})

        # An export admitted before quit can reach here after the shutdown sweep snapshot; the worker would outlive Studio holding the model
        if is_process_shutting_down():
            raise RuntimeError("Unsloth is shutting down; not starting an export subprocess")

        with (
            child_environment_for_spawn(cache_env),
            native_path_secret_removed_for_child_start(),
        ):
            self._cmd_queue = _CTX.Queue()
            self._resp_queue = _CTX.Queue()

            process_args, process_kwargs = account_process_spec(
                "core.export.worker",
                "run_export_process",
                cache_env,
                {
                    "cmd_queue": self._cmd_queue,
                    "resp_queue": self._resp_queue,
                    "config": config,
                },
            )
            # Kept in a local: a concurrent _shutdown_subprocess may clear self._proc mid-start.
            _spawned_proc = _CTX.Process(
                target = run_without_native_path_secret,
                args = process_args,
                kwargs = process_kwargs,
                daemon = True,
            )
            self._proc = _spawned_proc
            _spawned_proc.start()
        from utils.process_lifetime import adopt_pid, forget_pid

        adopt_pid(_spawned_proc.pid)
        # Recheck after recording the pid; reap the worker if a teardown replaced self._proc, since it would then have no owner
        if is_process_shutting_down() or self._proc is not _spawned_proc:
            logger.info("shutdown began during the spawn; stopping the new export subprocess")
            if self._proc is _spawned_proc:
                self._shutdown_subprocess(timeout = 5)
            else:
                try:
                    if _spawned_proc.is_alive():
                        _spawned_proc.terminate()
                    _spawned_proc.join(timeout = 5)
                    if _spawned_proc.is_alive():
                        _spawned_proc.kill()
                        _spawned_proc.join(timeout = 3)
                except Exception:  # noqa: BLE001 - the reap is best-effort
                    logger.warning("could not reap the orphaned export worker", exc_info = True)
                if _spawned_proc.exitcode is not None:
                    _sweep_reap_staging_of(_spawned_proc.pid)
                    forget_pid(_spawned_proc.pid)
                else:
                    logger.warning(
                        "export worker (pid %s) survived the reap; leaving it adopted",
                        _spawned_proc.pid,
                    )
            raise RuntimeError("Unsloth is shutting down; not starting an export subprocess")
        logger.info("Export subprocess started (pid=%s)", _spawned_proc.pid)

    def _shutdown_subprocess(self, timeout: float = 10.0) -> bool:
        """Returns True only once the worker is confirmed dead; if it survives kill the handle is kept, so the pre-swap guard still sees it"""
        if self._proc is None or not self._proc.is_alive():
            if self._proc is not None:
                _sweep_reap_staging_of(self._proc.pid)
            self._proc = None
            return True

        self._drain_queue()

        try:
            self._cmd_queue.put({"type": "shutdown"})
        except (OSError, ValueError):
            pass

        try:
            self._proc.join(timeout = timeout)
        except Exception:
            pass

        if self._proc is not None and self._proc.is_alive():
            logger.warning("Export subprocess did not exit gracefully, terminating")
            descendants = _collect_worker_descendants(self._proc)
            try:
                self._proc.terminate()
                self._proc.join(timeout = 5)
            except Exception:
                pass
            if self._proc is not None and self._proc.is_alive():
                logger.warning("Subprocess still alive after terminate, killing")
                try:
                    self._proc.kill()
                    self._proc.join(timeout = 3)
                except Exception:
                    pass
            _terminate_worker_descendants(descendants)

        if self._proc is not None and self._proc.is_alive():
            # Survived SIGKILL: keep the handle so callers and the pre-swap guard see a live worker.
            logger.error(
                "Export subprocess still alive after terminate/kill; "
                "preserving its handle for the pre-swap liveness check"
            )
            return False

        _sweep_reap_staging_of(self._proc.pid)
        self._proc = None
        self._cmd_queue = None
        self._resp_queue = None
        logger.info("Export subprocess shut down")
        return True

    def _cleanup(self):
        self._shutdown_subprocess(timeout = 5.0)

    def _ensure_subprocess_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def _send_cmd(self, cmd: dict) -> None:
        if self._cmd_queue is None:
            raise RuntimeError("No export subprocess running")
        try:
            self._cmd_queue.put(cmd)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Failed to send command to subprocess: {exc}")

    def _read_resp(self, timeout: float = 1.0) -> Optional[dict]:
        if self._resp_queue is None:
            return None
        try:
            return self._resp_queue.get(timeout = timeout)
        except queue.Empty:
            return None
        except (EOFError, OSError, ValueError):
            return None

    def _wait_response(
        self,
        expected_type: str,
        timeout: float = _EXPORT_INACTIVITY_TIMEOUT,
        max_wait: Optional[float] = None,
    ) -> dict:
        """timeout is inactivity, renewed by each log or status line; max_wait caps total wait for fail-fast ops, since any line renews timeout"""
        started = time.monotonic()
        hard_deadline = None if max_wait is None else started + max_wait

        def renew() -> float:
            extended = time.monotonic() + timeout
            return extended if hard_deadline is None else min(extended, hard_deadline)

        deadline = renew()

        while time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            resp = self._read_resp(timeout = min(remaining, 2.0))

            if resp is None:
                if not self._ensure_subprocess_alive():
                    if self._proc is not None:
                        _sweep_reap_staging_of(self._proc.pid)
                    raise RuntimeError("Export subprocess crashed during wait")
                continue

            rtype = resp.get("type", "")

            if rtype == expected_type:
                return resp

            if rtype == "error":
                error_msg = resp.get("error", "Unknown error")
                raise RuntimeError(f"Subprocess error: {error_msg}")

            if rtype == "log":
                self._append_log(resp)
                deadline = renew()
                continue

            if rtype == "status":
                message = resp.get("message", "")
                # One export_progress log line per phase, as with training/download progress; also shown live
                if message:
                    logger.info("export_progress", phase = message)
                    self._append_log(
                        {
                            "stream": "status",
                            "line": message,
                            "ts": resp.get("ts", time.time()),
                        }
                    )
                deadline = renew()
                continue

            logger.debug(
                "Skipping response type '%s' while waiting for '%s'",
                rtype,
                expected_type,
            )

        if hard_deadline is not None and time.monotonic() >= hard_deadline:
            raise RuntimeError(
                f"Timeout waiting for '{expected_type}' response (gave up after {max_wait}s)"
            )
        raise RuntimeError(
            f"Timeout waiting for '{expected_type}' response (no activity for {timeout}s)"
        )

    def _drain_queue(self) -> list:
        events = []
        if self._resp_queue is None:
            return events
        while True:
            try:
                events.append(self._resp_queue.get_nowait())
            except queue.Empty:
                return events
            except (EOFError, OSError, ValueError):
                return events

    # ------------------------------------------------------------------
    @owned_job()
    def load_checkpoint(
        self,
        checkpoint_path: str,
        max_seq_length: int = 2048,
        load_in_4bit: Optional[bool] = True,
        trust_remote_code: bool = False,
        approved_remote_code_fingerprint: Optional[str] = None,
        hf_token: HfTokenArg = None,
        allow_ambient: bool = True,
        subject: Optional[str] = None,
        base_model: Optional[str] = None,
        op_id: Optional[str] = None,
        offload_layers = "auto",
        adapter_free: bool = False,
        adapter_only: bool = False,
    ) -> Tuple[bool, str]:
        """Load a checkpoint for export.

        Always spawns a fresh subprocess to ensure a clean Python interpreter.
        ``base_model`` pins an already authorized adapter base; the worker then ignores the
        adapter config, which its owner can rewrite after the check.
        ``load_in_4bit = None`` picks 16-bit for an unquantized full fine-tune, else 4-bit.
        ``adapter_only``: only LoRA exports follow, so a plain LoRA needs no base model weights.
        """
        validate_job_paths({"checkpoint_path": checkpoint_path})
        if load_in_4bit is None:
            from utils.models.checkpoints import is_unquantized_full_finetune
            load_in_4bit = not is_unquantized_full_finetune(checkpoint_path, hf_token)
            if not load_in_4bit:
                logger.info(
                    "Full fine-tune checkpoint %s has no quantization_config - "
                    "loading in 16-bit for export",
                    checkpoint_path,
                )
        sub_config = {
            "checkpoint_path": checkpoint_path,
            "base_model": base_model,
            "adapter_free": adapter_free,
            "adapter_only": adapter_only,
            "max_seq_length": max_seq_length,
            "load_in_4bit": load_in_4bit,
            "offload_layers": offload_layers,
            "trust_remote_code": trust_remote_code,
            "approved_remote_code_fingerprint": approved_remote_code_fingerprint,
            "subject": subject,
            "hf_token": hf_token,
            "allow_ambient": allow_ambient,
        }
        from utils.hardware import get_device, gpu_ids_with_torch_kernels

        # Prevent export from sharding onto GPUs with missing kernels (#11870).
        sub_config["resolved_gpu_ids"] = gpu_ids_with_torch_kernels()
        sub_config["device_backend"] = get_device().value

        with self._lock:
            if not self._begin_op(op_id):
                return False, OP_CANCELLED
            # Fresh log buffer so the UI sees only this run's output.
            self.clear_logs()
            self._active_op_kind = "load_checkpoint"
            self._export_active = True
            op_success, op_message = False, None
            try:
                # Sidecar install handshake: we refuse here, or the install sees is_export_active().
                from utils.transformers_version import sidecar_swap_in_progress

                if sidecar_swap_in_progress():
                    from utils.transformers_version import SidecarSwapInProgress
                    op_message = (
                        "A transformers installation is replacing the latest "
                        "sidecar; retry when it completes."
                    )
                    raise SidecarSwapInProgress(op_message)
                if self._ensure_subprocess_alive():
                    if self._shutdown_subprocess() is False:
                        # A survivor of SIGKILL still holds GPU memory; do not spawn a second worker over it.
                        op_message = (
                            "The current export worker did not exit and still holds GPU "
                            "memory; not starting a new checkpoint load over it. Retry shortly."
                        )
                        return False, op_message
                elif self._proc is not None:
                    self._shutdown_subprocess(timeout = 2)

                logger.info("Spawning fresh export subprocess for '%s'", checkpoint_path)
                try:
                    self._spawn_subprocess(sub_config)
                except Exception:
                    # Clear current_checkpoint once the worker is gone, else Export claims a checkpoint that ops reject
                    self.current_checkpoint = None
                    self.is_vision = False
                    self.is_peft = False
                    self.decision = None
                    raise
                # A cancel that landed while the old worker was torn down found nothing to kill: stop the new one.
                if self._cancel_requested:
                    self._shutdown_subprocess(timeout = 5)
                    self.current_checkpoint = None
                    self.is_vision = False
                    self.is_peft = False
                    self.decision = None
                    op_message = OP_CANCELLED
                    return False, OP_CANCELLED

                try:
                    resp = self._wait_response("loaded")
                except RuntimeError as exc:
                    self._shutdown_subprocess(timeout = 5)
                    self.current_checkpoint = None
                    self.is_vision = False
                    self.is_peft = False
                    self.decision = None
                    op_success, op_message = False, str(exc)
                    return False, str(exc)

                if resp.get("success"):
                    self.current_checkpoint = resp.get("checkpoint")
                    self.is_vision = resp.get("is_vision", False)
                    self.is_peft = resp.get("is_peft", False)
                    self.decision = resp.get("decision")
                    logger.info("Checkpoint '%s' loaded in subprocess", checkpoint_path)
                    op_success, op_message = True, resp.get("message", "Loaded successfully")
                    return True, op_message
                else:
                    error = resp.get("message", "Failed to load checkpoint")
                    self.current_checkpoint = None
                    self.is_vision = False
                    self.is_peft = False
                    self.decision = None
                    op_success, op_message = False, error or ""
                    return False, error
            finally:
                self._record_op_finished(op_success, op_message, None)
                self._end_op()
                self._active_op_kind = None
                self._export_active = False

    def export_merged_model(
        self,
        save_directory: str,
        format_type: str = "16-bit (FP16)",
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        private: bool = False,
        compressed_method: Optional[str] = None,
        install_missing_dependencies: bool = False,
        expected_checkpoint: Optional[str] = None,
        op_id: Optional[str] = None,
        reap: Optional[dict] = None,
        qat_scheme: Optional[str] = None,
        qat_distill = None,
    ) -> Tuple[bool, str, Optional[str]]:
        return self._run_export(
            "merged",
            {
                "qat_scheme": qat_scheme,
                "qat_distill": qat_distill,
                "save_directory": save_directory,
                "format_type": format_type,
                "push_to_hub": push_to_hub,
                "repo_id": repo_id,
                "hf_token": hf_token,
                "private": private,
                "compressed_method": compressed_method,
                "install_missing_dependencies": install_missing_dependencies,
                "expected_checkpoint": expected_checkpoint,
                "op_id": op_id,
                "reap": reap,
            },
        )

    def export_base_model(
        self,
        save_directory: str,
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        private: bool = False,
        base_model_id: Optional[str] = None,
        expected_checkpoint: Optional[str] = None,
        op_id: Optional[str] = None,
        reap: Optional[dict] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        return self._run_export(
            "base",
            {
                "save_directory": save_directory,
                "push_to_hub": push_to_hub,
                "repo_id": repo_id,
                "hf_token": hf_token,
                "private": private,
                "base_model_id": base_model_id,
                "expected_checkpoint": expected_checkpoint,
                "op_id": op_id,
                "reap": reap,
            },
        )

    def export_gguf(
        self,
        save_directory: str,
        quantization_method = "Q4_K_M",
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        imatrix_file = None,
        private: bool = False,
        npu_q4nx: bool = False,
        expected_checkpoint: Optional[str] = None,
        op_id: Optional[str] = None,
        reap: Optional[dict] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Export model in GGUF format. `quantization_method` may be a single method or a list."""
        return self._run_export(
            "gguf",
            {
                "save_directory": save_directory,
                "quantization_method": quantization_method,
                "push_to_hub": push_to_hub,
                "repo_id": repo_id,
                "hf_token": hf_token,
                "imatrix_file": imatrix_file,
                "private": private,
                "npu_q4nx": npu_q4nx,
                "expected_checkpoint": expected_checkpoint,
                "op_id": op_id,
                "reap": reap,
            },
        )

    def export_lora_adapter(
        self,
        save_directory: str,
        push_to_hub: bool = False,
        repo_id: Optional[str] = None,
        hf_token: HfTokenArg = None,
        private: bool = False,
        gguf: bool = False,
        gguf_outtype: str = "q8_0",
        adapter_format: Optional[str] = None,
        expected_checkpoint: Optional[str] = None,
        op_id: Optional[str] = None,
    ) -> Tuple[bool, str, Optional[str]]:
        """Export LoRA adapter only (optionally also as a GGUF LoRA file)."""
        return self._run_export(
            "lora",
            {
                "save_directory": save_directory,
                "push_to_hub": push_to_hub,
                "repo_id": repo_id,
                "hf_token": hf_token,
                "private": private,
                "gguf": gguf,
                "gguf_outtype": gguf_outtype,
                "adapter_format": adapter_format,
                "expected_checkpoint": expected_checkpoint,
                "op_id": op_id,
            },
        )

    @owned_job(continuation = True)
    def _run_export(self, export_type: str, params: dict) -> Tuple[bool, str, Optional[str]]:
        """Send an export command and wait for the result.

        Returns ``(success, message, output_path)``. ``output_path`` is the on-disk
        dir the worker wrote to (None if it only pushed to Hub or failed pre-write).
        """
        expected = params.pop("expected_checkpoint", None)
        op_id = params.pop("op_id", None)
        validate_job_paths(params)
        with self._lock:
            if not self._ensure_subprocess_alive():
                message = "No export subprocess running. Load a checkpoint first."
                log_job_error(f"export.{export_type}", message, op_id)
                return False, message, None
            # Checked under the lock the export holds, so no load can slip in before it starts.
            loaded = self.current_checkpoint
            if expected is not None and (
                not loaded or os.path.realpath(loaded) != os.path.realpath(expected)
            ):
                log_job_error(f"export.{export_type}", CHECKPOINT_CHANGED, op_id)
                return False, CHECKPOINT_CHANGED, None
            if not self._begin_op(op_id):
                return False, OP_CANCELLED, None

            self.clear_logs()
            self._active_op_kind = f"export_{export_type}"
            self._export_active = True
            op_success, op_message, op_output_path = False, None, None
            try:
                # Recheck before sending, else an install blocks in cleanup_memory behind a long export op.
                from utils.transformers_version import sidecar_swap_in_progress

                if sidecar_swap_in_progress():
                    from utils.transformers_version import SidecarSwapInProgress
                    op_message = (
                        "A transformers installation is replacing the latest "
                        "sidecar; retry when it completes."
                    )
                    raise SidecarSwapInProgress(op_message)
                cmd = {"type": "export", "export_type": export_type, **params}
                try:
                    self._send_cmd(cmd)
                    # Scaled by quant count: budget is silence and each quant pass emits nothing, since UNSLOTH_ENABLE_LOGGING stays unset; one hour per pass
                    _qm = params.get("quantization_method")
                    _n = len(_qm) if isinstance(_qm, (list, tuple)) and _qm else 1
                    resp = self._wait_response(
                        f"export_{export_type}_done",
                        timeout = _EXPORT_INACTIVITY_TIMEOUT * max(1, _n),
                    )
                    op_success = resp.get("success", False)
                    message = resp.get("message", "")
                    op_message = message or ""
                    op_output_path = resp.get("output_path")
                    return op_success, message, op_output_path
                except RuntimeError as exc:
                    op_success, op_message = False, str(exc)
                    return False, str(exc), None
            finally:
                self._record_op_finished(op_success, op_message, op_output_path)
                self._end_op()
                self._active_op_kind = None
                self._export_active = False

    @job_control
    def cleanup_memory(self) -> bool:
        with self._lock:
            if not self._ensure_subprocess_alive():
                if self._proc is not None:
                    # The worker died on its own (CUDA crash, OOM kill) and left its staging.
                    _sweep_reap_staging_of(self._proc.pid)
                self.current_checkpoint = None
                self.is_vision = False
                self.is_peft = False
                self.decision = None
                return True

            # A cancellation belongs to the preceding operation, never to a fresh cleanup.
            self._begin_op(None)
            self._active_op_kind = "cleanup"
            self._export_active = True
            success = False
            diagnostic = None
            try:
                try:
                    self._send_cmd({"type": "cleanup"})
                    resp = self._wait_response(
                        "cleanup_done",
                        timeout = _CLEANUP_TIMEOUT,
                        max_wait = _CLEANUP_TIMEOUT,
                    )
                    success = resp.get("success", False)
                    if not success:
                        diagnostic = (
                            resp.get("message") or "The export worker could not clean up memory."
                        )
                except RuntimeError as exc:
                    diagnostic = str(exc)

                self._shutdown_subprocess()

                self.current_checkpoint = None
                self.is_vision = False
                self.is_peft = False
                self.decision = None
                return success
            finally:
                self._record_op_finished(success, None, None, diagnostic = diagnostic)
                self._active_op_kind = None
                self._export_active = False

    def scan_checkpoints(self, outputs_dir: Optional[str] = None) -> List[Tuple[str, list]]:
        """Scan for checkpoints — runs locally, no ML imports."""
        outputs_dir = outputs_dir if outputs_dir is not None else str(outputs_root())
        validate_job_paths({"output_dir": outputs_dir})
        from utils.models.checkpoints import scan_checkpoints

        return scan_checkpoints(outputs_dir = outputs_dir)


_export_backend = None


def get_export_backend() -> ExportOrchestrator:
    global _export_backend
    if _export_backend is None:
        _export_backend = ExportOrchestrator()
    return _export_backend
