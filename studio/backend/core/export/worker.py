# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Export subprocess entry point.

Each export session runs in a persistent subprocess (mp spawn), giving a clean
interpreter with no stale module state, which solves transformers version
switching. The subprocess stays alive while a model is loaded, accepting commands
(load, export_*, cleanup, shutdown) via mp.Queue.

Pattern follows core/inference/worker.py and core/training/worker.py.
"""

from __future__ import annotations

from utils.account_context import account_thread
import contextlib
import errno
import structlog
from loggers import get_logger
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

logger = get_logger(__name__)

from utils.code_integrity import failed_import_message
from utils.native_tls import activate_native_tls
from utils.happy_eyeballs import activate_happy_eyeballs

activate_native_tls()
activate_happy_eyeballs()

from utils.hardware import apply_gpu_ids


# Closed during bootstrap to keep import noise out of the export dialog.
_log_forward_gate = threading.Event()


def _setup_log_capture(resp_queue: Any) -> None:
    """Must run before setup_logging and ML imports, or their handlers bypass the capture."""

    try:
        saved_out_fd = os.dup(1)
        saved_err_fd = os.dup(2)
    except OSError:
        return

    try:
        r_out, w_out = os.pipe()
        r_err, w_err = os.pipe()
    except OSError:
        os.close(saved_out_fd)
        os.close(saved_err_fd)
        return

    try:
        os.dup2(w_out, 1)
        os.dup2(w_err, 2)
    except OSError:
        for fd in (saved_out_fd, saved_err_fd, r_out, w_out, r_err, w_err):
            try:
                os.close(fd)
            except OSError:
                pass
        return

    os.close(w_out)
    os.close(w_err)

    try:
        sys.stdout = os.fdopen(1, "w", buffering = 1, encoding = "utf-8", errors = "replace")
        sys.stderr = os.fdopen(2, "w", buffering = 1, encoding = "utf-8", errors = "replace")
    except Exception:
        pass

    def _reader(read_fd: int, stream_name: str, echo_fd: int) -> None:
        buf = bytearray()
        while True:
            try:
                chunk = os.read(read_fd, 4096)
            except OSError as exc:
                if exc.errno == errno.EBADF:
                    break
                continue
            if not chunk:
                break
            try:
                os.write(echo_fd, chunk)
            except OSError:
                pass
            buf.extend(chunk)
            # Split on \r too so tqdm-style progress bars update.
            while True:
                nl = -1
                for i, b in enumerate(buf):
                    if b == 0x0A or b == 0x0D:
                        nl = i
                        break
                if nl < 0:
                    break
                line = bytes(buf[:nl]).decode("utf-8", errors = "replace")
                del buf[: nl + 1]
                if not line:
                    continue
                if not _log_forward_gate.is_set():
                    continue
                try:
                    resp_queue.put_nowait(
                        {
                            "type": "log",
                            "stream": stream_name,
                            "line": line,
                            "ts": time.time(),
                        }
                    )
                except Exception:
                    pass
        if buf and _log_forward_gate.is_set():
            try:
                resp_queue.put_nowait(
                    {
                        "type": "log",
                        "stream": stream_name,
                        "line": bytes(buf).decode("utf-8", errors = "replace"),
                        "ts": time.time(),
                    }
                )
            except Exception:
                pass

    t_out = account_thread(
        target = _reader,
        args = (r_out, "stdout", saved_out_fd),
        daemon = True,
        name = "export-log-stdout",
    )
    t_err = account_thread(
        target = _reader,
        args = (r_err, "stderr", saved_err_fd),
        daemon = True,
        name = "export-log-stderr",
    )
    t_out.start()
    t_err.start()


def _activate_transformers_version(model_name: str, hf_token: str | None = None) -> None:
    """Must run before any ML imports."""
    backend_path = str(Path(__file__).resolve().parent.parent.parent)
    if backend_path not in sys.path:
        sys.path.insert(0, backend_path)

    from utils.transformers_version import activate_transformers_for_subprocess

    activate_transformers_for_subprocess(model_name, hf_token)


@contextlib.contextmanager
def _offline_window_if_unreachable(step = "loading"):
    """Forces HF offline if unreachable, then restores env; after ML imports, env vars alone are too late."""
    from utils.wheel_utils import HF_OFFLINE_AUTO_ENV

    saved: dict[str, str | None] = {}
    saved_marker: list = []
    force_ctx = None
    try:
        from utils.transformers_version import hf_endpoint_unreachable
        from utils.utils import hf_env_offline

        probe_enabled = os.environ.get("UNSLOTH_OFFLINE_PROBE", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        if not hf_env_offline() and probe_enabled and hf_endpoint_unreachable():
            logger.warning("Hugging Face endpoint unreachable; %s offline", step)
            # Marked auto-set so kernel installs from GitHub/PyPI stay allowed while the Hub is down.
            saved_marker.append(os.environ.get(HF_OFFLINE_AUTO_ENV))
            os.environ[HF_OFFLINE_AUTO_ENV] = "1"
            if "huggingface_hub" in sys.modules:
                try:
                    from unsloth.models.loader_utils import _force_hf_offline
                    force_ctx = _force_hf_offline()
                    force_ctx.__enter__()
                except Exception:
                    force_ctx = None
            if force_ctx is None:
                for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                    saved[k] = os.environ.get(k)
                    os.environ[k] = "1"
    except Exception:
        pass
    try:
        yield
    finally:
        if force_ctx is not None:
            try:
                force_ctx.__exit__(None, None, None)
            except Exception:
                pass
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if saved_marker:
            if saved_marker[0] is None:
                os.environ.pop(HF_OFFLINE_AUTO_ENV, None)
            else:
                os.environ[HF_OFFLINE_AUTO_ENV] = saved_marker[0]


def _send_response(resp_queue: Any, response: dict) -> None:
    try:
        resp_queue.put(response)
    except (OSError, ValueError) as exc:
        logger.error("Failed to send response: %s", exc)


def _nemotron_auto_trust(checkpoint_path: str, hf_token) -> bool:
    """Auto-trust only genuine first-party Hub repos, never a local or spoof "unsloth/" name."""
    _NEMOTRON_TRUST_SUBSTRINGS = ("nemotron_h", "nemotron-h", "nemotron-3-nano")
    _cp_lower = str(checkpoint_path).lower()
    if not (
        any(sub in _cp_lower for sub in _NEMOTRON_TRUST_SUBSTRINGS)
        and (_cp_lower.startswith("unsloth/") or _cp_lower.startswith("nvidia/"))
    ):
        return False
    from utils.security.trusted_org import is_trusted_org_repo

    return is_trusted_org_repo(checkpoint_path, hf_token = hf_token)


def _run_export_security_gates(
    targets: list,
    *,
    trust_remote_code: bool,
    hf_token,
    approved_fingerprint,
    resp_queue: Any,
    compute_subdirs: bool = True,
    subject = None,
) -> bool:
    """compute_subdirs=False keeps the gate transformers-free before SSM kernels are installed."""
    from utils.security import evaluate_file_security, load_scan_target

    if compute_subdirs:
        from utils.security import security_load_subdirs

    security_targets: list[str] = []
    consent_load_subdirs: dict[str, tuple] = {}
    for requested_target in dict.fromkeys(t for t in targets if t):
        load_subdirs = security_load_subdirs(requested_target, hf_token) if compute_subdirs else ()
        target, load_subdirs = load_scan_target(requested_target, load_subdirs)
        if target not in consent_load_subdirs:
            security_targets.append(target)
            consent_load_subdirs[target] = ()
        consent_load_subdirs[target] = tuple(
            dict.fromkeys((*consent_load_subdirs[target], *load_subdirs))
        )

    for target in security_targets:
        _fs = evaluate_file_security(
            target,
            hf_token = hf_token,
            load_subdirs = consent_load_subdirs[target],
        )
        if _fs.blocked:
            _send_response(
                resp_queue,
                {
                    "type": "loaded",
                    "success": False,
                    "message": _fs.reason,
                    "error_kind": "malware_blocked",
                    "security": _fs.response_payload(),
                    "ts": time.time(),
                },
            )
            return False

    from core.inference import science_packages

    status = lambda message: _send_response(
        resp_queue, {"type": "status", "message": message, "ts": time.time()}
    )
    refusal = None
    if trust_remote_code:
        from utils.security import evaluate_remote_code_consent_for_targets

        _rc = evaluate_remote_code_consent_for_targets(
            security_targets,
            hf_token = hf_token,
            trust_remote_code = True,
            approved_fingerprint = approved_fingerprint,
            subject = subject,
            load_subdirs_by_target = consent_load_subdirs,
        )
        if _rc.blocked:
            _send_response(
                resp_queue,
                {
                    "type": "loaded",
                    "success": False,
                    "message": _rc.blocked_message("Checkpoint"),
                    "error_kind": "remote_code_blocked",
                    "remote_code": _rc.response_payload(),
                    "ts": time.time(),
                },
            )
            return False
        refusal = science_packages.add_what_model_code_imports(_rc, status)
    refusal = refusal or science_packages.add_what_model_types_import(
        security_targets, hf_token, status
    )
    if refusal:
        _send_response(
            resp_queue,
            {"type": "loaded", "success": False, "message": refusal, "ts": time.time()},
        )
        return False

    return True


def _local_adapter_base(checkpoint_path: str):
    try:
        import json
        cfg = Path(checkpoint_path) / "adapter_config.json"
        if cfg.is_file():
            return (
                json.loads(cfg.read_text(encoding = "utf-8-sig")).get("base_model_name_or_path")
                or None
            )
    except Exception:
        pass
    return None


def _preflight_security_gates(cmd: dict, resp_queue: Any) -> bool:
    """Must stay transformers-free and pass before any SSM kernel is built or installed."""
    checkpoint_path = cmd["checkpoint_path"]
    hf_token = cmd.get("hf_token") or None
    base = cmd.get("base_model") or _local_adapter_base(checkpoint_path)
    if not base:
        try:
            from utils.transformers_version import _remote_lora_base
            base = _remote_lora_base(checkpoint_path, hf_token)
        except Exception as exc:
            logger.debug("Could not resolve the adapter base for the preflight gates: %s", exc)
    trust_remote_code = bool(cmd.get("trust_remote_code")) or _nemotron_auto_trust(
        checkpoint_path, hf_token
    )
    return _run_export_security_gates(
        [checkpoint_path, base],
        trust_remote_code = trust_remote_code,
        hf_token = hf_token,
        approved_fingerprint = cmd.get("approved_remote_code_fingerprint"),
        resp_queue = resp_queue,
        compute_subdirs = False,
        subject = cmd.get("subject"),
    )


def _export_uses_cuda_kernels(device_backend) -> bool:
    """Only CUDA exports provision causal-conv1d and mamba-ssm; ROCm also reports as cuda."""
    return sys.platform != "darwin" and str(device_backend or "") in ("cuda", "rocm")


def _provision_ssm_kernels(
    checkpoint_path: str,
    base_model: str | None,
    hf_token,
    resp_queue: Any,
    device_backend = None,
    trust_remote_code = None,
) -> bool:
    """Must run before the Unsloth import; returns False only for a model that needs mamba-ssm."""
    if not _export_uses_cuda_kernels(device_backend):
        return True
    try:
        from utils.ssm_runtime import provision_ssm_kernels, ssm_probe_identifier
        from utils.transformers_version import _remote_lora_base
    except Exception as exc:
        logger.debug("ssm_runtime unavailable (%s); skipping SSM kernel install", exc)
        return True
    base = base_model
    if not base:
        try:
            base = _remote_lora_base(checkpoint_path, hf_token or None)
        except Exception as exc:
            logger.debug("Could not resolve the adapter base for SSM kernels: %s", exc)
    status = lambda message: _send_response(
        resp_queue, {"type": "status", "message": message, "ts": time.time()}
    )
    try:
        trusted = bool(trust_remote_code) or _nemotron_auto_trust(checkpoint_path, hf_token or None)
        provision_ssm_kernels(
            ssm_probe_identifier(checkpoint_path, base),
            checkpoint_path,
            hf_token or None,
            adapter_base = base,
            trust_remote_code = trusted,
            status_cb = status,
        )
        return True
    except Exception as exc:
        _send_response(
            resp_queue,
            {
                "type": "error",
                "error": (
                    "This model needs SSM kernel libraries (causal-conv1d / mamba-ssm) "
                    f"that could not be installed: {exc}"
                ),
                "ts": time.time(),
            },
        )
        return False


def _handle_load(backend, cmd: dict, resp_queue: Any) -> None:
    from hub.utils.hf_tokens import hf_token_arg

    checkpoint_path = cmd["checkpoint_path"]
    hf_token = hf_token_arg(cmd.get("hf_token"), allow_ambient_token = cmd.get("allow_ambient", True))
    max_seq_length = cmd.get("max_seq_length", 2048)
    load_in_4bit = cmd.get("load_in_4bit", True)
    # bnb 4-bit hits unvalidated expert paths on latest-sidecar checkpoints.
    if load_in_4bit:
        from utils.transformers_version import latest_tier_forces_16bit

        # Plain token: the sentinel reads no cache offline, misses the sidecar and leaves 4-bit on.
        if latest_tier_forces_16bit(checkpoint_path, hf_token or None):
            load_in_4bit = False
            logger.info(
                "Latest-transformers sidecar active for %s - forcing a 16-bit "
                "export load (4-bit is disabled for brand-new architectures)",
                checkpoint_path,
            )
    if load_in_4bit:
        from core.export.export import adapter_rewrites_base
        if adapter_rewrites_base(checkpoint_path, fetch = True, hf_token = hf_token):
            load_in_4bit = False
            logger.info(
                "%s was trained with a residual LoRA init (PiSSA, ...) that is rebuilt from the base "
                "weights on load - loading the base in 16-bit",
                checkpoint_path,
            )
    trust_remote_code = cmd.get("trust_remote_code", False)
    base_model = cmd.get("base_model") or None

    if not trust_remote_code and _nemotron_auto_trust(checkpoint_path, hf_token):
        trust_remote_code = True
        logger.info(
            "Auto-enabled trust_remote_code for Nemotron model: %s",
            checkpoint_path,
        )

    # Scan every load: a poisoned pickle deserializes even with trust_remote_code False.
    requested_security_targets = [checkpoint_path]
    try:
        from utils.models.model_config import get_base_model_from_lora_identifier
        _base = base_model or get_base_model_from_lora_identifier(checkpoint_path, hf_token)
        if _base:
            requested_security_targets.append(_base)
    except Exception as exc:
        logger.debug("Could not resolve LoRA base for malware scan: %s", exc)
    if not _run_export_security_gates(
        requested_security_targets,
        trust_remote_code = trust_remote_code,
        hf_token = hf_token,
        approved_fingerprint = cmd.get("approved_remote_code_fingerprint"),
        resp_queue = resp_queue,
        subject = cmd.get("subject"),
    ):
        return

    try:
        _send_response(
            resp_queue,
            {
                "type": "status",
                "message": f"Loading checkpoint: {checkpoint_path}",
                "ts": time.time(),
            },
        )

        success, message = backend.load_checkpoint(
            checkpoint_path = checkpoint_path,
            max_seq_length = max_seq_length,
            load_in_4bit = load_in_4bit,
            offload_layers = cmd.get("offload_layers", "auto"),
            trust_remote_code = trust_remote_code,
            hf_token = hf_token,
            base_model = base_model,
            adapter_free = bool(cmd.get("adapter_free")),
            adapter_only = bool(cmd.get("adapter_only")),
        )

        _send_response(
            resp_queue,
            {
                "type": "loaded",
                "success": success,
                "message": message,
                "checkpoint": checkpoint_path if success else None,
                "is_vision": backend.is_vision if success else False,
                "is_peft": backend.is_peft if success else False,
                "decision": getattr(backend, "decision", None) if success else None,
                "ts": time.time(),
            },
        )

    except Exception as exc:
        _send_response(
            resp_queue,
            {
                "type": "loaded",
                "success": False,
                "message": str(exc),
                "stack": traceback.format_exc(limit = 20),
                "ts": time.time(),
            },
        )


def _handle_export(backend, cmd: dict, resp_queue: Any) -> None:
    export_type = cmd["export_type"]
    response_type = f"export_{export_type}_done"

    _log_forward_gate.set()

    _phase = {
        "merged": f"Exporting merged model ({cmd.get('format_type', '16-bit (FP16)')})...",
        "gguf": f"Exporting GGUF ({cmd.get('quantization_method', 'Q4_K_M')})...",
        "lora": "Exporting LoRA adapter...",
        "base": "Exporting base model...",
    }.get(export_type, f"Exporting ({export_type})...")
    _send_response(
        resp_queue,
        {"type": "status", "message": _phase, "ts": time.time()},
    )

    output_path: Any = None
    try:
        if export_type != "lora" and getattr(backend, "adapter_only", False):
            _send_response(
                resp_queue,
                {
                    "type": response_type,
                    "success": False,
                    "message": "The LoRA was loaded without its base model. Load the checkpoint "
                    "again to export it in another format.",
                    "output_path": None,
                    "ts": time.time(),
                },
            )
            return
        from core.export.reap import current_reap_key

        reap = cmd.get("reap") if export_type in ("merged", "base", "gguf") else None
        if (
            not reap
            and export_type in ("merged", "base", "gguf")
            and current_reap_key(backend) is not None
        ):
            # A REAP-pruned model must not serve a "no REAP" export; reload it.
            _send_response(
                resp_queue,
                {
                    "type": response_type,
                    "success": False,
                    "message": "This model was pruned with REAP for an earlier export. Load it "
                    "again to export it without pruning.",
                    "output_path": None,
                    "ts": time.time(),
                },
            )
            return
        if (
            reap
            and export_type == "base"
            and (getattr(backend, "is_peft", False) or getattr(backend, "_reap_merged_peft", False))
        ):
            # Merging for REAP would get a LoRA past export_base_model's PEFT refusal.
            reap = None
        if reap:
            from core.export.reap import apply_reap, reap_staging_parent

            _send_response(
                resp_queue,
                {"type": "status", "message": "Pruning experts with REAP...", "ts": time.time()},
            )
            ok, reap_message = apply_reap(
                backend,
                reap,
                reap_staging_parent(cmd.get("save_directory")),
                hf_token = cmd.get("hf_token") or getattr(backend, "_checkpoint_token", None),
            )
            if not ok:
                _send_response(
                    resp_queue,
                    {
                        "type": response_type,
                        "success": False,
                        "message": reap_message,
                        "output_path": None,
                        "ts": time.time(),
                    },
                )
                return
            if reap_message:
                logger.info(reap_message)
        if getattr(backend, "_qat_export_applied", False) and not (
            export_type == "merged" and cmd.get("compressed_method") == "qat"
        ):
            # Re-applying QAT rounded base weights in place; other formats need a fresh load.
            _send_response(
                resp_queue,
                {
                    "type": response_type,
                    "success": False,
                    "message": "This model was prepared for a QAT export. Load it again to export "
                    "it in another format.",
                    "output_path": None,
                    "ts": time.time(),
                },
            )
            return
        backend._local_export_path = None
        if export_type == "merged":
            success, message, output_path = backend.export_merged_model(
                save_directory = cmd.get("save_directory", ""),
                format_type = cmd.get("format_type", "16-bit (FP16)"),
                push_to_hub = cmd.get("push_to_hub", False),
                repo_id = cmd.get("repo_id"),
                hf_token = cmd.get("hf_token"),
                private = cmd.get("private", False),
                compressed_method = cmd.get("compressed_method"),
                install_missing_dependencies = cmd.get("install_missing_dependencies", False),
                qat_scheme = cmd.get("qat_scheme"),
                qat_distill = cmd.get("qat_distill"),
            )
        elif export_type == "base":
            success, message, output_path = backend.export_base_model(
                save_directory = cmd.get("save_directory", ""),
                push_to_hub = cmd.get("push_to_hub", False),
                repo_id = cmd.get("repo_id"),
                hf_token = cmd.get("hf_token"),
                private = cmd.get("private", False),
                base_model_id = cmd.get("base_model_id"),
            )
        elif export_type == "gguf":
            success, message, output_path = backend.export_gguf(
                save_directory = cmd.get("save_directory", ""),
                quantization_method = cmd.get("quantization_method", "Q4_K_M"),
                push_to_hub = cmd.get("push_to_hub", False),
                repo_id = cmd.get("repo_id"),
                hf_token = cmd.get("hf_token"),
                imatrix_file = cmd.get("imatrix_file"),
                private = cmd.get("private", False),
                npu_q4nx = cmd.get("npu_q4nx", False),
            )
        elif export_type == "lora":
            success, message, output_path = backend.export_lora_adapter(
                save_directory = cmd.get("save_directory", ""),
                push_to_hub = cmd.get("push_to_hub", False),
                repo_id = cmd.get("repo_id"),
                hf_token = cmd.get("hf_token"),
                private = cmd.get("private", False),
                gguf = cmd.get("gguf", False),
                gguf_outtype = cmd.get("gguf_outtype", "q8_0"),
                adapter_format = cmd.get("adapter_format"),
            )
        else:
            success, message = False, f"Unknown export type: {export_type}"
        # A failed Hub upload still leaves complete local merged/base files to report.
        local_path = output_path or getattr(backend, "_local_export_path", None)
        if (success or local_path) and export_type in ("merged", "base"):
            from core.export.reap import sync_reap_report
            sync_reap_report(backend, local_path)

        _send_response(
            resp_queue,
            {
                "type": response_type,
                "success": success,
                "message": message,
                "output_path": output_path,
                "ts": time.time(),
            },
        )

    except Exception as exc:
        _send_response(
            resp_queue,
            {
                "type": response_type,
                "success": False,
                "message": str(exc),
                "output_path": None,
                "stack": traceback.format_exc(limit = 20),
                "ts": time.time(),
            },
        )


def _handle_cleanup(backend, resp_queue: Any) -> None:
    try:
        success = backend.cleanup_memory()
        _send_response(
            resp_queue,
            {
                "type": "cleanup_done",
                "success": success,
                "ts": time.time(),
            },
        )
    except Exception as exc:
        _send_response(
            resp_queue,
            {
                "type": "cleanup_done",
                "success": False,
                "message": str(exc),
                "ts": time.time(),
            },
        )


def run_export_process(*, cmd_queue: Any, resp_queue: Any, config: dict) -> None:
    import queue as _queue

    # Capture fds first so child processes inherit the redirected ones.
    _setup_log_capture(resp_queue)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONWARNINGS"] = "ignore"
    os.environ["PYTHONUNBUFFERED"] = "1"
    # load_checkpoint retries itself, with an export's smaller reserve and honouring offload_layers=0.
    os.environ["UNSLOTH_4BIT_AUTO_OFFLOAD"] = "0"
    os.environ.setdefault("TQDM_MININTERVAL", "0.5")

    import warnings
    from loggers.config import LogConfig

    if os.getenv("ENVIRONMENT_TYPE", "production") == "production":
        warnings.filterwarnings("ignore")

    # Keep progress bars on: the only live progress during a long push_to_hub.
    from loggers.config import allow_progress_bars

    allow_progress_bars()
    LogConfig.setup_logging(
        service_name = "unsloth-studio-export-worker",
        env = os.getenv("ENVIRONMENT_TYPE", "production"),
        quiet_progress_bars = False,
    )

    # REAP loads a Hub dataset here, whose card must not name host paths.
    from utils.security.hub_data_files import install as guard_hub_data_files

    guard_hub_data_files()

    apply_gpu_ids(config.get("resolved_gpu_ids"), backend = config.get("device_backend"))

    checkpoint_path = config["checkpoint_path"]

    # Must precede the huggingface_hub import, which latches HF_HUB_DISABLE_IMPLICIT_TOKEN.
    from hub.utils.hf_tokens import apply_token_to_child_env

    if not config.get("allow_ambient", True):
        # The sentinel, not the caller's token: this worker serves whoever exports next.
        apply_token_to_child_env(os.environ, False)

    from utils.transformers_version import remote_lora_base_scope

    with _offline_window_if_unreachable(step = "activating transformers"), remote_lora_base_scope():
        try:
            # Plain token: with the sentinel, the hub cache is refused and a cached model offline gets the default sidecar.
            _activate_transformers_version(checkpoint_path, config.get("hf_token") or None)
        except Exception as exc:
            _send_response(
                resp_queue,
                {
                    "type": "error",
                    "error": f"Failed to activate transformers version: {exc}",
                    "stack": traceback.format_exc(limit = 20),
                    "ts": time.time(),
                },
            )
            return

        # Pre-Unsloth (transformers captures kernel gates); security gates block kernel builds.
        if not _preflight_security_gates(config, resp_queue):
            return
        if not _provision_ssm_kernels(
            checkpoint_path,
            config.get("base_model") or None,
            config.get("hf_token"),
            resp_queue,
            config.get("device_backend"),
            trust_remote_code = config.get("trust_remote_code"),
        ):
            return

    # On Windows, AMD's Triton clang-cl JIT also needs MSVC CRT headers (#7595).
    if sys.platform == "win32":
        from core._msvc_env import gate_torch_compile_on_windows
        gate_torch_compile_on_windows(logger)
    elif sys.platform.startswith("linux"):
        from core._linux_cc import ensure_linux_c_compiler, tell_when_downloading
        ensure_linux_c_compiler(logger)
        tell_when_downloading(
            lambda text: _send_response(
                resp_queue, {"type": "status", "message": text, "ts": time.time()}
            )
        )

    # Before transformers/unsloth_zoo: real torchao shim on Windows ROCm, else the stub.
    from core._torchao_stub import install_torchao_windows_rocm_real_or_stub

    install_torchao_windows_rocm_real_or_stub()

    try:
        _send_response(
            resp_queue,
            {
                "type": "status",
                "message": "Importing Unsloth...",
                "ts": time.time(),
            },
        )

        backend_path = str(Path(__file__).resolve().parent.parent.parent)
        if backend_path not in sys.path:
            sys.path.insert(0, backend_path)

        from utils.hardware import hardware as _hw

        _hw.ensure_hardware_detected()
        # As in training: the CPU backend has no decision models.
        from core.export.decision import decision_kind

        _hw.use_cpu_backend_without_a_gpu(
            keep_allow_cpu = decision_kind(Path(checkpoint_path)) is not None
        )

        from core.import_guards import ensure_real_packages

        ensure_real_packages("unsloth_zoo", "unsloth")

        from core.export.export import ExportBackend

        import transformers

        logger.info("Export subprocess loaded transformers %s", transformers.__version__)

    except Exception as exc:
        _send_response(
            resp_queue,
            {
                "type": "error",
                "error": failed_import_message(exc, "Export"),
                "stack": traceback.format_exc(limit = 20),
                "ts": time.time(),
            },
        )
        return

    try:
        backend = ExportBackend()

        with _offline_window_if_unreachable():
            _handle_load(backend, config, resp_queue)

    except Exception as exc:
        _send_response(
            resp_queue,
            {
                "type": "error",
                "error": f"Failed to initialize export backend: {exc}",
                "stack": traceback.format_exc(limit = 20),
                "ts": time.time(),
            },
        )
        return

    logger.info("Export subprocess ready, entering command loop")

    while True:
        try:
            cmd = cmd_queue.get(timeout = 1.0)
        except _queue.Empty:
            continue
        except (EOFError, OSError):
            logger.info("Command queue closed, shutting down")
            return

        if cmd is None:
            continue

        cmd_type = cmd.get("type", "")
        logger.info("Received command: %s", cmd_type)

        try:
            if cmd_type == "load":
                backend.cleanup_memory()
                # Security gates must precede SSM kernel builds.
                with _offline_window_if_unreachable():
                    with remote_lora_base_scope():
                        if not _preflight_security_gates(cmd, resp_queue):
                            continue
                        if not _provision_ssm_kernels(
                            cmd["checkpoint_path"],
                            cmd.get("base_model") or None,
                            cmd.get("hf_token"),
                            resp_queue,
                            config.get("device_backend"),
                            trust_remote_code = cmd.get("trust_remote_code"),
                        ):
                            continue
                    _handle_load(backend, cmd, resp_queue)

            elif cmd_type == "export":
                # Offline pinning would break a push.
                export_window = (
                    contextlib.nullcontext()
                    if cmd.get("push_to_hub")
                    else _offline_window_if_unreachable(step = "exporting")
                )
                with export_window:
                    _handle_export(backend, cmd, resp_queue)

            elif cmd_type == "cleanup":
                _handle_cleanup(backend, resp_queue)

            elif cmd_type == "status":
                _send_response(
                    resp_queue,
                    {
                        "type": "status_response",
                        "checkpoint": backend.current_checkpoint,
                        "is_vision": backend.is_vision,
                        "is_peft": backend.is_peft,
                        "ts": time.time(),
                    },
                )

            elif cmd_type == "shutdown":
                logger.info("Shutdown command received, cleaning up and exiting")
                try:
                    backend.cleanup_memory()
                except Exception:
                    pass
                _send_response(
                    resp_queue,
                    {
                        "type": "shutdown_ack",
                        "ts": time.time(),
                    },
                )
                return

            else:
                logger.warning("Unknown command type: %s", cmd_type)
                _send_response(
                    resp_queue,
                    {
                        "type": "error",
                        "error": f"Unknown command type: {cmd_type}",
                        "ts": time.time(),
                    },
                )

        except Exception as exc:
            logger.error("Error handling command '%s': %s", cmd_type, exc, exc_info = True)
            _send_response(
                resp_queue,
                {
                    "type": "error",
                    "error": f"Command '{cmd_type}' failed: {exc}",
                    "stack": traceback.format_exc(limit = 20),
                    "ts": time.time(),
                },
            )
