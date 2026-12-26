# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""get_device() blocks until the hardware stage ends, so use asyncio.to_thread."""

from __future__ import annotations

import contextvars
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import threading
import time
from contextlib import contextmanager
from functools import partial, wraps
from importlib._bootstrap import _ModuleLockManager
from typing import Callable, Collection, Optional

from loggers import get_logger

logger = get_logger(__name__)

DISABLE_ENV_VAR = "UNSLOTH_STUDIO_DISABLE_TORCH_WARM"

_start_lock = threading.Lock()
_thread: Optional[threading.Thread] = None
_thread_epoch: Optional[int] = None
_status: dict = {"started": False, "finished": False, "stages": {}}


def _is_extension_module(name: str) -> bool:
    module = sys.modules.get(name)
    origin = getattr(getattr(module, "__spec__", None), "origin", None) or getattr(
        module, "__file__", None
    )
    if not isinstance(origin, str):
        return False
    return origin.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))


_DATASETS_ARROW_EXTENSION_TYPES = tuple(
    f"datasets.features.features.Array{dimensions}DExtensionType" for dimensions in range(2, 6)
)


def _clear_external_import_state(package: str) -> list[str]:
    if package != "datasets":
        return []
    pyarrow = sys.modules.get("pyarrow")
    unregister = getattr(pyarrow, "unregister_extension_type", None)
    if unregister is None:
        return []
    cleared: list[str] = []
    for type_name in _DATASETS_ARROW_EXTENSION_TYPES:
        try:
            unregister(type_name)
        except KeyError:
            continue
        cleared.append(type_name)
    if cleared:
        logger.warning(
            "unregistered %d PyArrow extension type(s) left by the failed %s "
            "import so its modules can be executed again",
            len(cleared),
            package,
        )
    return cleared


def _synchronize_with_imports(fn):
    @wraps(fn)
    def synchronized(package: str):
        with _ModuleLockManager(package):
            return fn(package)

    return synchronized


@_synchronize_with_imports
def purge_partial_import(package: str) -> list:
    """Declines if a leftover submodule is a loaded C extension: re-running its init can std::terminate."""
    if package in sys.modules:
        return []
    prefix = package + "."
    stale = [name for name in list(sys.modules) if name.startswith(prefix)]
    if package in sys.modules:
        logger.info(
            "not purging %s: another importer republished it while collecting its "
            "leftovers, so that import owns them now",
            package,
        )
        return []
    compiled = sorted(name for name in stale if _is_extension_module(name))
    if compiled:
        logger.warning(
            "not purging %s: %d of its submodule(s) are loaded C extensions and "
            "re-importing one aborts the process (%s). The next import will reuse "
            "the cached submodules and may be missing attributes.",
            package,
            len(compiled),
            ", ".join(compiled[:4]),
        )
        return []
    removed = []
    for name in stale:
        if package in sys.modules:
            logger.warning(
                "stopped purging %s partway: another importer republished it. The "
                "submodules already removed will be re-executed by that import.",
                package,
            )
            break
        if sys.modules.pop(name, None) is not None:
            removed.append(name)
    fully_purged = package not in sys.modules and not any(name in sys.modules for name in stale)
    if fully_purged:
        _clear_external_import_state(package)
    if removed:
        logger.warning(
            "purged %d half-imported %s submodule(s) so the next import re-runs clean: %s",
            len(removed),
            package,
            ", ".join(sorted(removed)[:8]),
        )
    return removed


_STAGE_PACKAGE = {
    "hardware": "torch",
    "transformers": "transformers",
    "datasets": "datasets",
}

# Hold the import lock across import and cleanup, or a queued importer sees stale submodules.
_BARE_IMPORT_STAGES = frozenset({"datasets"})


@contextmanager
def _held_import_lock(name: str, package: Optional[str]):
    if package is None or name not in _BARE_IMPORT_STAGES:
        yield
        return
    with _ModuleLockManager(package):
        yield


def _run_stage(name: str, fn) -> None:
    package = _STAGE_PACKAGE.get(name)
    started = time.perf_counter()
    with _held_import_lock(name, package):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - a warm failure must be visible, not fatal
            _status["stages"][name] = {"ok": False, "error": repr(exc)}
            logger.warning("torch warm stage %r failed: %r", name, exc)
            if package:
                purge_partial_import(package)
        else:
            _status["stages"][name] = {
                "ok": True,
                "seconds": round(time.perf_counter() - started, 3),
            }


def _warm_hardware(epoch: Optional[int] = None) -> None:
    from utils.hardware import ensure_hardware_detected
    if ensure_hardware_detected(epoch) != "cuda":
        return
    # MIOpen reads MIOPEN_USER_DB_PATH only on the process's first conv.
    try:
        from core.inference.diffusion_rocm_miopen_db import seed_process as _seed_miopen_db
        _seed_miopen_db(logger = logger)
    except Exception as exc:  # noqa: BLE001 -- MIOpen keeps its own db on failure
        logger.debug("rocm miopen db startup seed skipped: %r", exc)


def _warm_transformers() -> None:
    from utils.models.model_config import _detection_sets
    _detection_sets()
    try:
        importlib.import_module("transformers.models.auto.modeling_auto")
    except Exception as exc:  # noqa: BLE001
        logger.debug("transformers registry import failed in the warm: %r", exc)


def _warm_datasets() -> None:
    importlib.import_module("datasets")


def _warm_inference_backend() -> None:
    from core.inference import get_inference_backend

    get_inference_backend()
    # Must precede _prime_nvlink_topology so the first dynamo import is single-threaded.
    ensure_dynamo_imported()
    _prime_nvlink_topology()


def _prime_nvlink_topology() -> Optional[threading.Thread]:
    """Caches success only: an early miss keeps P2P off."""

    def _probe() -> None:
        try:
            from core.inference.llama_cpp import LlamaCppBackend

            if os.environ.get("UNSLOTH_DISABLE_DC_TUNING") == "1":
                return
            if LlamaCppBackend._p2p_user_opted_out():
                return
            if LlamaCppBackend._effective_gpu_count() < 2:
                return
            if not LlamaCppBackend._all_selected_gpus_match(
                LlamaCppBackend._NVLINK_FABRIC_GPU_RE, None
            ):
                return
            LlamaCppBackend.prime_nvlink_topology()
        except Exception as e:  # noqa: BLE001 -- a warm miss costs latency, never correctness
            logger.debug("NVLink topology prime skipped: %r", e)

    worker = threading.Thread(target = _probe, daemon = True, name = "nvlink-topology-prime")
    worker.start()
    return worker


_dynamo_lock = threading.Lock()
_dynamo_done = False

# Kill switch for the request-side gates only; the gates in front of `import diffusers` stay on.
DYNAMO_GATE_DISABLE_ENV_VAR = "UNSLOTH_STUDIO_DISABLE_DYNAMO_IMPORT_GATE"
DYNAMO_GATE_TIMEOUT_ENV_VAR = "UNSLOTH_STUDIO_DYNAMO_IMPORT_GATE_TIMEOUT"
_DEFAULT_DYNAMO_GATE_TIMEOUT_S = 600.0


def _dynamo_gate_timeout() -> float:
    try:
        value = float(os.environ.get(DYNAMO_GATE_TIMEOUT_ENV_VAR, _DEFAULT_DYNAMO_GATE_TIMEOUT_S))
    except ValueError:
        return _DEFAULT_DYNAMO_GATE_TIMEOUT_S
    return min(value, threading.TIMEOUT_MAX) if value > 0 else _DEFAULT_DYNAMO_GATE_TIMEOUT_S


def gate_torch_stack_import(reason: str, log = None) -> bool:
    """A racing torch._dynamo import can deadlock and leave a half-built module."""
    if _dynamo_done:
        _prime_cuda_driver()
        return True
    if os.environ.get(DYNAMO_GATE_DISABLE_ENV_VAR) == "1":
        _prime_cuda_driver()
        return False
    imported = ensure_dynamo_imported(
        log = log or logger, reason = reason, timeout = _dynamo_gate_timeout()
    )
    _prime_cuda_driver()
    return imported


def _prime_cuda_driver() -> None:
    try:
        from utils.cuda_driver_prime import prime_cuda_driver  # noqa: PLC0415
        prime_cuda_driver()
    except Exception as exc:  # noqa: BLE001 -- never fatal; torch initialises as before
        logger.debug("cuda driver prime skipped: %r", exc)


def ensure_dynamo_imported(
    log = None,
    reason: Optional[str] = None,
    timeout: Optional[float] = None,
) -> bool:
    global _dynamo_done
    if _dynamo_done:
        return True
    if not _dynamo_lock.acquire(blocking = False):
        waited = time.perf_counter()
        if log is not None:
            log.info(
                "%s: waiting for another thread to finish importing torch._dynamo",
                reason or "torch import",
            )
        if not _dynamo_lock.acquire(timeout = -1 if timeout is None else timeout):
            (log or logger).warning(
                "%s: gave up waiting for the torch._dynamo import after %.0fs; continuing "
                "without it (set %s=1 to skip this wait)",
                reason or "torch import",
                time.perf_counter() - waited,
                DYNAMO_GATE_DISABLE_ENV_VAR,
            )
            return False
        if log is not None:
            log.info(
                "%s: torch._dynamo ready after waiting %.1fs",
                reason or "torch import",
                time.perf_counter() - waited,
            )
    try:
        if _dynamo_done:
            return True
        try:
            import torch  # noqa: PLC0415
            import torch._dynamo  # noqa: PLC0415
            import torch._dynamo.utils  # noqa: F401, PLC0415

            from utils.torch_native_fallback import install as _keep_torch_bmm_working  # noqa: PLC0415

            _keep_torch_bmm_working(log)
            # Check the attribute: a cached submodule may be unbound on its parent (the broken state).
            if getattr(torch._dynamo, "utils", None) is None:
                return False
        except Exception as exc:  # noqa: BLE001 -- no torch, or a dynamo that cannot import
            logger.debug("torch._dynamo warm skipped: %r", exc)
            return False
        _dynamo_done = True
        return True
    finally:
        _dynamo_lock.release()


def _heal_kernels_conflict(log) -> None:
    try:
        from utils.kernels_compat import heal_kernels_conflict
    except Exception:  # noqa: BLE001
        return
    heal_kernels_conflict(log or logger)


def close_dynamo_import_window(log) -> bool:
    """Call before importing diffusers, which cannot recover a lost race; wrap this module's import too."""
    _heal_kernels_conflict(log)
    imported = ensure_dynamo_imported(log = log, reason = "diffusers import")
    # `import diffusers` probes CUDA at module level with the GIL held.
    _prime_cuda_driver()
    # Not nested in the dynamo gate: the background import it waits on reaches torch._dynamo.
    claim_media_import_window(log)
    if imported:
        return True
    log.warning(
        "torch._dynamo is not importable in this process; "
        "if this load fails on a dynamo import, restart Unsloth"
    )
    return False


# diffusers and peft are circular: concurrent importers get a partially initialized module.
_media_import_lock = threading.Lock()
_media_import_claimed = False
_media_import_owner: Optional[int] = None


@contextmanager
def background_media_import():
    """Yields False once a load has claimed the window; skip the work then."""
    global _media_import_owner
    _heal_kernels_conflict(None)
    with _media_import_lock:
        _media_import_owner = threading.get_ident()
        try:
            yield not _media_import_claimed
        finally:
            _media_import_owner = None


def claim_media_import_window(log = None) -> bool:
    global _media_import_claimed
    if _media_import_claimed or _media_import_owner == threading.get_ident():
        return True
    if not _media_import_lock.acquire(blocking = False):
        waited = time.perf_counter()
        if log is not None:
            log.info("diffusers import: waiting for the background diffusers import to finish")
        if not _media_import_lock.acquire(timeout = _dynamo_gate_timeout()):
            (log or logger).warning(
                "diffusers import: gave up waiting for the background diffusers import after %.0fs",
                time.perf_counter() - waited,
            )
            return False
        if log is not None:
            log.info(
                "diffusers import: background import finished after waiting %.1fs",
                time.perf_counter() - waited,
            )
    try:
        _media_import_claimed = True
        return True
    finally:
        _media_import_lock.release()


@contextmanager
def hold_media_import_window(reason: str, log = None):
    global _media_import_owner
    if (
        os.environ.get(DYNAMO_GATE_DISABLE_ENV_VAR) == "1"
        or _media_import_owner == threading.get_ident()
    ):
        yield
        return
    held = _media_import_lock.acquire(blocking = False)
    if not held:
        waited = time.perf_counter()
        (log or logger).info("%s: waiting for a background media import to finish", reason)
        held = _media_import_lock.acquire(timeout = _dynamo_gate_timeout())
        if held:
            (log or logger).info(
                "%s: background media import finished after waiting %.1fs",
                reason,
                time.perf_counter() - waited,
            )
        else:
            (log or logger).warning(
                "%s: gave up waiting for the background media import after %.0fs; importing unguarded",
                reason,
                time.perf_counter() - waited,
            )
    if not held:
        yield
        return
    _media_import_owner = threading.get_ident()
    try:
        yield
    finally:
        _media_import_owner = None
        _media_import_lock.release()


_STAGES = (
    ("hardware", _warm_hardware),
    ("inference_backend", _warm_inference_backend),
    ("transformers", _warm_transformers),
    ("datasets", _warm_datasets),
)


def _selected_stage_names(features: Collection[str]) -> set[str]:
    selected = set(features)
    stages = set()
    if selected.intersection({"hardware", "text", "media", "quantization"}):
        stages.add("hardware")
    if selected.intersection({"text", "media", "quantization"}):
        stages.add("inference_backend")  # Dynamo must finish before any compile-stack consumer.
    if "text" in selected:
        stages.add("transformers")
    if "datasets" in selected:
        stages.add("datasets")
    return stages


START_GATE_MAX_WAIT_S = 2.0


def _wait_for_start_gate(gate: Optional[threading.Event]) -> None:
    if gate is None:
        return
    waited = time.perf_counter()
    opened = gate.wait(START_GATE_MAX_WAIT_S)
    logger.info(
        "torch warm leaving its start gate after %.0fms (%s)",
        (time.perf_counter() - waited) * 1000,
        "first response sent" if opened else "no request yet",
    )


def _warm(
    epoch: Optional[int] = None,
    gate: Optional[threading.Event] = None,
    features: Optional[frozenset[str]] = None,
) -> None:
    _wait_for_start_gate(gate)
    started = time.perf_counter()
    if epoch is None:
        epoch = _detection_epoch()
    stages = None if features is None else _selected_stage_names(features)
    warm_quantization = features is None or "quantization" in features
    # Binding the epoch makes a mid-stage shutdown discard this pass, not republish DEVICE.
    with _owning_epoch(epoch):
        for name, fn in _STAGES:
            if stages is not None and name not in stages:
                continue
            if epoch is not None and _detection_epoch() != epoch:
                logger.info("torch warm stopped before %s: its lifespan ended", name)
                return
            # Only the real stage takes the epoch; a patched _STAGES entry is called bare.
            _run_stage(name, partial(fn, epoch) if fn is _warm_hardware else fn)
            if epoch is not None and _detection_epoch() != epoch:
                # Later stages reach get_device(), republishing DEVICE after teardown.
                logger.info("torch warm stopped after %s: its lifespan ended", name)
                return
            if name == "inference_backend" and warm_quantization:
                _kick_early_quant_probe()
    _status["finished"] = True
    _status["seconds"] = round(time.perf_counter() - started, 3)
    logger.info("torch warm finished in %.1fms", (time.perf_counter() - started) * 1000)


@contextmanager
def _owning_epoch(epoch: Optional[int]):
    try:
        from utils.hardware import hardware as _hw
        scope = _hw.owning_detection_epoch(epoch)
    except Exception:
        yield
        return
    with scope:
        yield


def _detection_epoch() -> Optional[int]:
    try:
        from utils.hardware import hardware as _hw
        return _hw.current_detection_epoch()
    except Exception:
        return None


def _warm_after(
    previous: threading.Thread,
    epoch: Optional[int],
    gate: Optional[threading.Event] = None,
    features: Optional[frozenset[str]] = None,
) -> None:
    previous.join()
    _warm(epoch, gate, features)


def start_background_warm(
    gate: Optional[threading.Event] = None, *, features: Optional[Collection[str]] = None
) -> bool:
    global _thread
    if os.environ.get(DISABLE_ENV_VAR) == "1":
        return False
    selection = None if features is None else frozenset(features)
    if selection is not None and not _selected_stage_names(selection):
        return False
    global _thread_epoch
    # Read before start(): reading it in the child would adopt the post-shutdown epoch.
    epoch = _detection_epoch()
    with _start_lock:
        target, args = _warm, (epoch, gate, selection)
        if _thread is not None:
            if _thread_epoch is not None and epoch == _thread_epoch:
                return False
            if _thread.is_alive():
                # A successor joins the stale thread first, keeping one importer.
                target, args = _warm_after, (_thread, epoch, gate, selection)
            else:
                _clear_finished_warm_locked()
        _thread = threading.Thread(
            target = target,
            args = args,
            daemon = True,
            name = "torch-warm",
        )
        _thread_epoch = epoch
        _status["started"] = True
        _thread.start()
        return True


def reset_background_warm() -> bool:
    with _start_lock:
        thread = _thread
        if thread is not None and thread.is_alive():
            return False
        _clear_finished_warm_locked()
        return True


def _clear_finished_warm_locked() -> None:
    """Caller holds _start_lock."""
    global _thread, _thread_epoch
    _thread = None
    _thread_epoch = None
    _status["started"] = False
    _status["finished"] = False
    _status["stages"] = {}
    _status.pop("seconds", None)


DIFFUSERS_PREWARM_DISABLE_ENV_VAR = "UNSLOTH_STUDIO_DISABLE_DIFFUSERS_PREWARM"
DIFFUSERS_PREWARM_MODELS_ENV_VAR = "UNSLOTH_STUDIO_DIFFUSERS_PREWARM_MODELS"
_DIFFUSERS_PREWARM_MODEL_MODULES = ("diffusers.models.transformers",)

# Must equal the catalog's task ids (test_diffusers_prewarm.py), else the gate reads no models and refuses forever.
_VIDEO_TASK = "text-to-video"
_MEDIA_PREWARM_TASKS = ("text-to-image", _VIDEO_TASK)

_diffusers_prewarm_lock = threading.Lock()
_diffusers_prewarmed = False


def _a_local_model_would_load_through_diffusers() -> bool:
    from core.inference.diffusion_engine_router import (  # noqa: PLC0415
        ENGINE_DIFFUSERS,
        predict_engine,
    )
    from core.inference.media_locality import detected_image_family  # noqa: PLC0415
    from core.inference.media_model_index import (  # noqa: PLC0415
        available_media_model_ids,
        resolve_local_media_model,
    )

    # The media index is per account and this thread has none, so it answers for the owner.
    for task in _MEDIA_PREWARM_TASKS:
        for model_id in available_media_model_ids(task):
            pick = resolve_local_media_model(model_id, task = task)
            if pick is None:
                continue
            kind = pick.model_kind or ("gguf" if pick.gguf_filename else None)
            if kind != "gguf":
                return True
            if task == _VIDEO_TASK:
                if _is_native_video_pick(pick):
                    continue
                return True
            family = detected_image_family(pick)
            if family is None:
                return True
            if predict_engine(family, model_kind = "gguf") == ENGINE_DIFFUSERS:
                return True
    return False


def _is_native_video_pick(pick) -> bool:
    from core.inference.video_families import detect_video_family  # noqa: PLC0415
    from core.inference.video_minimax_h3 import is_h3_native  # noqa: PLC0415

    gguf = getattr(pick, "gguf_filename", None)
    for base in (pick.model_path, pick.model_id):
        if not base:
            continue
        # Same order and pair as video.py's _detect_load_family.
        for needle in (base, f"{base}/{gguf}" if gguf else None):
            if not needle:
                continue
            try:
                family = detect_video_family(needle)
            except Exception:  # noqa: BLE001 -- a probe failure must not decide "native"
                continue
            if family is not None:
                return bool(is_h3_native(family, "gguf"))
    # Deliberately does not read a renamed GGUF's general.architecture: file IO on boot.
    return False


EARLY_PROBE_ENV_VAR = "UNSLOTH_DIFFUSION_PROBE_EARLY"


def _early_quant_probe() -> None:
    try:
        from core.inference.diffusion_probe_cache import has_file  # noqa: PLC0415 - stdlib only
        if has_file():
            return
        if not _a_local_model_would_load_through_diffusers():
            return
    except Exception as exc:  # noqa: BLE001 -- a gate that cannot answer means skip, not crash
        logger.debug("early quant smoke probe skipped: %r", exc)
        return
    _prewarm_quant_probe()


def _kick_early_quant_probe() -> Optional[threading.Thread]:
    if os.environ.get(EARLY_PROBE_ENV_VAR, "").strip().lower() in ("0", "false", "no", "off"):
        return None
    thread = threading.Thread(target = _early_quant_probe, name = "early-quant-probe", daemon = True)
    thread.start()
    return thread


def _prewarm_quant_probe() -> None:
    try:
        from core.inference.diffusion_transformer_quant import prewarm_probe_table  # noqa: PLC0415
        started = time.perf_counter()
        if prewarm_probe_table():
            logger.info(
                "quant smoke probe prewarmed in %.0fms; the first quantised load skips it",
                (time.perf_counter() - started) * 1000,
            )
    except Exception as exc:  # noqa: BLE001 -- the load path probes again and reports
        logger.debug("quant smoke probe prewarm skipped: %r", exc)


def prewarm_quant_probe_if_image_models_exist() -> None:
    if os.environ.get(DISABLE_ENV_VAR) == "1":
        return
    try:
        if not _a_local_model_would_load_through_diffusers():
            return
    except Exception as exc:
        logger.debug("quant smoke probe gate unavailable: %r", exc)
        return
    _prewarm_quant_probe()


def prewarm_diffusers_if_image_models_exist(
    *, warm_quantization: bool = True, load_waits: bool = False
) -> bool:
    """``load_waits``: a model that needs diffusers is still downloading, so no local model is asked for."""
    global _diffusers_prewarmed
    if _diffusers_prewarmed:
        return False
    if os.environ.get(DIFFUSERS_PREWARM_DISABLE_ENV_VAR) == "1":
        return False
    # join_background_warm() is True when no worker ran, so check the disable var too.
    if os.environ.get(DISABLE_ENV_VAR) == "1":
        return False
    with _diffusers_prewarm_lock, background_media_import() as window_open:
        if _diffusers_prewarmed:
            return False
        if not window_open:
            logger.debug("diffusers prewarm skipped: a load is importing diffusers")
            return False
        try:
            if not load_waits and not _a_local_model_would_load_through_diffusers():
                logger.debug("diffusers prewarm skipped: no local model routes to diffusers")
                return False
        except Exception as exc:  # noqa: BLE001 -- a gate that cannot answer means skip, not crash
            logger.debug("diffusers prewarm gate unavailable: %r", exc)
            return False

        try:
            # On Windows ROCm diffusers reaches xformers/torchao, which need these distributed stubs.
            from core._torchao_stub import (  # noqa: PLC0415
                alias_torchao_fqn_to_config,
                hide_xformers_built_for_another_torch,
                install_torchao_windows_rocm_stub,
                install_xformers_windows_rocm_stub,
            )
            from core.inference.diffusion_torchao_patches import (  # noqa: PLC0415
                install_torchao_int_mm_patch,
            )

            install_xformers_windows_rocm_stub()
            hide_xformers_built_for_another_torch()
            install_torchao_windows_rocm_stub()
            alias_torchao_fqn_to_config()
            install_torchao_int_mm_patch()
        except Exception as exc:  # noqa: BLE001 -- importing unprotected is the hazard; skip
            logger.debug("diffusers prewarm skipped: stubs unavailable: %r", exc)
            return False

        started = time.perf_counter()
        # The try goes INSIDE each `with`, else a waiter can republish the package before the purge.
        with _ModuleLockManager("diffusers"):
            try:
                import diffusers  # noqa: F401, PLC0415
            except Exception as exc:  # noqa: BLE001 -- the load path imports it again and reports
                logger.debug("diffusers prewarm skipped: %r", exc)
                purge_partial_import("diffusers")
                return False

        # Never nest in the diffusers lock: CPython takes the child lock first.
        with _ModuleLockManager("diffusers.hooks"):
            try:
                import diffusers.hooks  # noqa: F401, PLC0415
            except Exception as exc:  # noqa: BLE001 -- the load path imports it again and reports
                logger.debug("diffusers prewarm skipped: %r", exc)
                purge_partial_import("diffusers.hooks")
                return False

        if os.environ.get(DIFFUSERS_PREWARM_MODELS_ENV_VAR, "").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        ):
            for module_name in _DIFFUSERS_PREWARM_MODEL_MODULES:
                with _ModuleLockManager(module_name):
                    try:
                        importlib.import_module(module_name)
                    except Exception as exc:  # noqa: BLE001 -- the load path imports it again and reports
                        logger.debug("diffusers model prewarm of %s skipped: %r", module_name, exc)
                        purge_partial_import(module_name)
                        break

        try:
            from loggers.config import quiet_third_party_progress_bars  # noqa: PLC0415
            quiet_third_party_progress_bars()
        except Exception as exc:  # noqa: BLE001 -- cosmetic only
            logger.debug("quieting third-party progress bars failed: %r", exc)

        _diffusers_prewarmed = True
        logger.info(
            "diffusers prewarmed in %.0fms; the first image load skips that import",
            (time.perf_counter() - started) * 1000,
        )
    if warm_quantization:
        _prewarm_quant_probe()
    return True


MEDIA_PAGE_WARM_ENV_VAR = "UNSLOTH_STUDIO_MEDIA_PAGE_WARM"
_MEDIA_PAGE_WARM_MIN_FREE_MIB = 4096
_media_page_warm_lock = threading.Lock()
_media_page_warm_thread: Optional[threading.Thread] = None
_media_load_started = False
_media_page_opened = False
# A smaller download ends before the import would.
_IMPORTS_MIN_DOWNLOAD_BYTES = 256 << 20


def warm_media_imports_on_page_open(
    *, to_download: Optional[int] = None, then: Optional[Callable[[], None]] = None
) -> bool:
    """``to_download``: the open page picked a model that still has to download this many bytes; ``then`` runs after
    the import, on its thread."""
    global _media_page_warm_thread, _media_page_opened
    if to_download is None:
        _media_page_opened = True
    elif not _media_page_opened or to_download < _IMPORTS_MIN_DOWNLOAD_BYTES:
        return False
    if _diffusers_prewarmed or _media_import_claimed or _media_load_started:
        return False
    if os.environ.get(MEDIA_PAGE_WARM_ENV_VAR, "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if (
        os.environ.get(DISABLE_ENV_VAR) == "1"
        or os.environ.get(DIFFUSERS_PREWARM_DISABLE_ENV_VAR) == "1"
    ):
        return False
    with _media_page_warm_lock:
        if _media_load_started:
            return False
        if _media_page_warm_thread is not None and _media_page_warm_thread.is_alive():
            return False
        _media_page_warm_thread = threading.Thread(
            # The request's context: local models are listed per account.
            target = contextvars.copy_context().run,
            args = (_warm_media_page, to_download is not None, then),
            name = "media-page-warm",
            daemon = True,
        )
        _media_page_warm_thread.start()
    return True


_media_files_thread: Optional[threading.Thread] = None


def read_last_model_on_page_open(kind: str) -> None:
    from core.inference import page_read_ahead  # noqa: PLC0415

    global _media_files_thread
    if _media_load_started or not page_read_ahead.may_start():
        return
    if _media_files_thread is not None and _media_files_thread.is_alive():
        return
    from utils.account_context import current_account_id  # noqa: PLC0415

    imports = _media_page_warm_thread
    account = str(current_account_id())

    def run() -> None:
        try:
            if imports is not None:
                imports.join(_dynamo_gate_timeout())
            if not _media_load_started:
                page_read_ahead.page_opened(kind, logger, account)
        except Exception as exc:  # noqa: BLE001 - only a hint
            logger.debug("media page read-ahead skipped: %r", exc)

    _media_files_thread = threading.Thread(target = run, name = "media-page-files", daemon = True)
    _media_files_thread.start()


def hand_media_imports_to_load(reason: str, log = None) -> None:
    """Call before a load imports anything, or two threads can get half-initialized modules."""
    from utils.lean_media_imports import install_lean_media_imports  # noqa: PLC0415

    global _media_load_started
    from core.inference import page_read_ahead  # noqa: PLC0415

    page_read_ahead.load_started("video" if reason.startswith("video") else "images")
    # Not in gate_torch_stack_import: training and chat workers reach that one too.
    install_lean_media_imports()
    with _media_page_warm_lock:
        _media_load_started = True
    wait_for_media_imports(reason, log)


def wait_for_media_imports(reason: str, log = None) -> None:
    """Join the import that the page or a download started, stopped loads included: never two importers at once."""
    thread = _media_page_warm_thread
    if thread is None or not thread.is_alive():
        return
    waited = time.perf_counter()
    thread.join(_dynamo_gate_timeout())
    (log or logger).info(
        "%s: waited %.1fs for the diffusers import already running",
        reason,
        time.perf_counter() - waited,
    )


DOWNLOAD_IMPORTS_ENV_VAR = "UNSLOTH_STUDIO_DOWNLOAD_IMPORTS"


def import_beside_download(
    load_progress: Callable[[], dict], then: Optional[Callable[[], None]] = None
) -> None:
    """Import diffusers while a load waits for the network, not after its last byte (27.6 and 45.1 s on two new
    installations with an RTX 3090 Ti). The load calls ``wait_for_media_imports`` before it imports anything itself.
    UNSLOTH_STUDIO_DOWNLOAD_IMPORTS=0 leaves the import to the load. Never raises."""
    global _media_page_warm_thread
    if (
        _diffusers_prewarmed
        or _media_import_claimed
        or not _dynamo_done
        or os.environ.get(DISABLE_ENV_VAR) == "1"
        or os.environ.get(DOWNLOAD_IMPORTS_ENV_VAR, "").strip().lower()
        in ("0", "false", "no", "off")
    ):
        return
    try:
        seen = load_progress()  # the image and the video load name their bytes differently
        missing = (seen.get("bytes_total") or seen.get("expected_bytes") or 0) - (
            seen.get("bytes_downloaded") or seen.get("downloaded_bytes") or 0
        )
        if missing < _IMPORTS_MIN_DOWNLOAD_BYTES or not _early_media_imports_fit():
            return
        # On this thread first: with an older unsloth_zoo the download's own import takes the same window.
        from utils import hf_xet_fallback  # noqa: PLC0415

        hf_xet_fallback._load_shared()
        with _media_page_warm_lock:
            if _media_page_warm_thread is not None and _media_page_warm_thread.is_alive():
                return

            def run() -> None:
                if (
                    prewarm_diffusers_if_image_models_exist(
                        warm_quantization = False, load_waits = True
                    )
                    and then is not None
                ):
                    then()

            thread = threading.Thread(
                target = run,
                name = "media-download-imports",
                daemon = True,
            )
            thread.start()
            _media_page_warm_thread = thread
    except Exception as exc:  # noqa: BLE001 -- the load imports the same modules and reports
        logger.debug("import beside the download skipped: %r", exc)


def _media_stack_installed() -> bool:
    return all(importlib.util.find_spec(name) for name in ("torch", "diffusers"))


def _early_media_imports_fit() -> bool:
    if not _media_stack_installed():
        return False
    from utils.host_memory import usable_host_ram_mib  # noqa: PLC0415

    free = usable_host_ram_mib()
    if free is not None and free < _MEDIA_PAGE_WARM_MIN_FREE_MIB:
        logger.debug("early media imports skipped: %s MiB of RAM free", free)
        return False
    return True


def _warm_media_page(model_comes: bool = False, then: Optional[Callable[[], None]] = None) -> None:
    try:
        if not _early_media_imports_fit():
            return
        from utils.lean_media_imports import install_lean_media_imports  # noqa: PLC0415

        if not model_comes and not _a_local_model_would_load_through_diffusers():
            return
        join_background_warm()
        install_lean_media_imports()
        from core.inference import page_checks_ahead  # noqa: PLC0415

        # A waiting load needs nothing more from this thread, except on a Radeon.
        if _media_load_started and not page_checks_ahead.radeon_loaded():
            return
        if not gate_torch_stack_import("media page", logger):
            return
        finish_checks = page_checks_ahead.start_checks(logger, lambda: _media_load_started)
        if not _media_load_started:
            prewarm_diffusers_if_image_models_exist(warm_quantization = False, load_waits = model_comes)
        if not _media_load_started:
            from core.inference import page_read_ahead  # noqa: PLC0415
            from core.inference.diffusion_rocm_miopen_db import warm_ahead  # noqa: PLC0415

            # Speed turned off by hand keeps MIOpen's own solver tables; the first conv fixes them for the process.
            if not page_read_ahead.last_speed_off():
                warm_ahead(logger = logger)
            if finish_checks is not None:
                finish_checks()
            if then is not None:
                then()
    except Exception as exc:  # noqa: BLE001 -- the load imports the same modules and reports
        logger.debug("media page warm skipped: %r", exc)


def warm_status() -> dict:
    return {
        "started": _status["started"],
        "finished": _status["finished"],
        "alive": bool(_thread is not None and _thread.is_alive()),
        "stages": dict(_status["stages"]),
        "seconds": _status.get("seconds"),
    }


def join_background_warm(timeout: Optional[float] = None) -> bool:
    thread = _thread
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()
