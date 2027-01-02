# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dense embedder facade over config.EMBED_BACKEND (sentence-transformers or llama-server); off GPU
unless asked; backends differ, so switching needs reindex; ST failure falls back to llama-server;
_load_device probes in a child and falls back to CPU without changing the embedding space."""

from __future__ import annotations

from core.training.account_jobs import account_hf_token, account_path, managed_account
import logging
import os
import queue
import re
import sys
import threading
import time
import weakref
from concurrent.futures import Future, wait
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar, copy_context
from functools import lru_cache, wraps
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

from utils.cpu_threads import (
    fit_threads_to_affinity,
    fit_torch_to_physical_cores,
    one_blas_thread,
    runtime_capped_openblas_loaded,
)
from utils.hardware.hardware import DeviceType, get_device
from utils.process_lifetime import forks_wait, let_waiting_forks_in
from utils.transformers_dtype import dtype_kwargs
from utils.utils import hf_env_offline

from . import config

logger = logging.getLogger(__name__)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_lock = threading.Lock()
# HF fast tokenizer isn't thread-safe; separate from _lock so encode never blocks reload.
_compute_lock = threading.Lock()
_model = None
_name: str | None = None
_served_by = threading.local()

# One long-lived torch thread: Windows Intel 2026 OpenMP leaks exited threads' pools (pytorch#200416).
_torch_thread: threading.Thread | None = None
_torch_thread_lock = threading.Lock()
_torch_jobs: queue.SimpleQueue = queue.SimpleQueue()
# Last sign of life of a running encode; inf when idle or loading, as a load may take minutes.
_alive_at = float("inf")


def _note_alive() -> None:
    global _alive_at
    _alive_at = time.monotonic()


def _run_torch_job(jobs: queue.SimpleQueue) -> None:
    # Own frame per job: locals kept across the blocking get would pin an unloaded model.
    global _alive_at
    done, context, fn, args = jobs.get()
    if not done.set_running_or_notify_cancel():
        return
    _alive_at = time.monotonic() if fn is _encode_with else float("inf")
    try:
        done.set_result(context.run(fn, *args))
    except BaseException as exc:  # re-raised in the caller
        done.set_exception(exc)
    finally:
        _alive_at = float("inf")
        del done


def _torch_thread_main(jobs: queue.SimpleQueue) -> None:
    while True:
        _run_torch_job(jobs)


def _on_torch_thread(fn: Callable, *args):
    """Never call while holding _lock: a load on the torch thread takes it."""
    global _torch_thread, _torch_jobs
    if threading.current_thread() is _torch_thread:
        return fn(*args)
    done: Future = Future()
    with _torch_thread_lock:
        if _torch_thread is None or not _torch_thread.is_alive():
            _torch_jobs = queue.SimpleQueue()
            _torch_thread = threading.Thread(
                target = _torch_thread_main, args = (_torch_jobs,), daemon = True, name = "rag-embedder"
            )
            _torch_thread.start()
        _torch_jobs.put((done, copy_context(), fn, args))
    try:
        while not wait([done], timeout = 1.0).done:
            silent = time.monotonic() - _alive_at
            if silent >= config.EMBED_REQUEST_TIMEOUT_S:
                # The thread is kept: a second one could use the model while the first still does.
                done.cancel()
                raise EmbedderTimeoutError(
                    f"the embedding model has not answered for {silent:.0f}s", stopped = True
                )
        return done.result()
    finally:
        del done


_TORCH_DEVICE = {DeviceType.CUDA: "cuda", DeviceType.XPU: "xpu"}


def _device() -> str:
    """CPU by default: an in-process CUDA context is never freed while the backend lives."""
    if config.embed_device_preference() != "gpu":
        return "cpu"
    return _TORCH_DEVICE.get(get_device(), "cpu")


class TorchDeviceUnusableError(RuntimeError):
    """Torch cannot allocate safely on the accelerator or CPU."""


def _load_device() -> str:
    device = _device()
    if device == "cpu":
        return device

    from utils.torch_device_probe import device_can_allocate

    if device_can_allocate(device):
        if device == "cuda":
            import torch

            from utils.rocm_blas_env import protect_torch_matmuls
            protect_torch_matmuls(torch)
        return device
    if device_can_allocate("cpu"):
        logger.warning(
            "torch cannot allocate on %s without crashing; loading the embedding model "
            "on CPU instead. This install's torch build does not match this machine.",
            device,
        )
        return "cpu"
    raise TorchDeviceUnusableError(
        f"torch crashes when allocating on {device}; this install's torch build does "
        "not match this machine"
    )


def _load_dtype(device: str, name: str) -> str:
    if device == "cpu":
        return "float32"
    if not any(m in name.lower() for m in config.FLOAT16_UNSAFE_MODELS):
        return "float16"
    from core.training.diffusion_train_common import (
        native_bf16_supported,
        native_bf16_supported_xpu,
    )

    native = native_bf16_supported_xpu() if device == "xpu" else native_bf16_supported()
    return "bfloat16" if native else "float32"


_torchao_stub_done = False
# Not _lock, which is held across model construction and may download.
_stub_lock = threading.Lock()


def _install_torchao_stub_once() -> None:
    """Stub torchao before sentence-transformers loads, or Windows ROCm aborts."""
    global _torchao_stub_done
    with _stub_lock:
        if _torchao_stub_done:
            return
        _torchao_stub_done = True
        from core._torchao_stub import install_torchao_windows_rocm_stub

        install_torchao_windows_rocm_stub()


class UnsafeEmbeddingModelError(RuntimeError):
    """llama-server fallbacks must re-raise this, not mask a security block."""


class EmbeddingModelDownloadRequiredError(RuntimeError):
    """The picker activated a model whose explicit transfer is still pending."""


# is_download_required_error also matches this in stored errors.
DOWNLOAD_REQUIRED_HINT = "Finish its Settings download before indexing documents."


class EmbedderTimeoutError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        stopped: bool = False,
    ) -> None:
        super().__init__(message)
        self.stopped = stopped


def download_required_message(name: str) -> str:
    return f"Embedding model {name!r} is not downloaded yet. {DOWNLOAD_REQUIRED_HINT}"


def is_download_required_error(error: str | None) -> bool:
    return bool(error) and DOWNLOAD_REQUIRED_HINT in error


def download_required(model_name: str | None = None) -> bool:
    name = model_name or config.effective_embedding_model()
    try:
        from utils.embedding_model_settings import get_stored_download_pending
        if not get_stored_download_pending(name):
            return False
    except Exception:  # old/unavailable settings store
        return False
    try:
        warm(name)
    except EmbeddingModelDownloadRequiredError:
        return True
    except Exception:  # any other load failure stays the per-document error it was
        logger.debug("embedding model %s failed to warm", name, exc_info = True)
    return False


def _ambient_hf_token() -> str | None:
    """The token gets gated repos scanned, not failing open."""
    if managed_account():
        return False
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def _repo_json(name: str, filename: str, token: str | bool | None) -> Any:
    import json

    from utils.paths import is_local_path

    if is_local_path(name):
        from pathlib import Path
        from utils.paths import normalize_path

        path = Path(normalize_path(name)).expanduser() / filename
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding = "utf-8-sig"))
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    from utils.hf_cache_settings import active_hf_hub_cache

    try:
        local = hf_hub_download(
            name,
            filename,
            token = account_hf_token(token),
            cache_dir = active_hf_hub_cache(),
        )
    except EntryNotFoundError:
        return None
    with open(local, encoding = "utf-8-sig") as f:
        return json.load(f)


def _st_module_subdirs(name: str, token: str | None) -> tuple[str, ...]:
    try:
        data = _repo_json(name, "modules.json", token)
        subdirs = []
        for module in data or ():
            sub = str((module or {}).get("path", "")).strip("/")
            if sub:
                subdirs.append(sub)
        return tuple(dict.fromkeys(subdirs))
    except Exception:
        return ()


def _guard_model_security(
    name: str,
    local_only: bool = False,
    display: str | None = None,
) -> None:
    """A poisoned pickle loads regardless of trust_remote_code."""
    try:
        from utils.security import evaluate_file_security, security_load_subdirs

        token = _ambient_hf_token()
        if local_only:
            load_subdirs = ()
        else:
            # Union of load roots: flagged pickles in module dirs still block.
            load_subdirs = tuple(
                dict.fromkeys(
                    (*security_load_subdirs(name, token), *_st_module_subdirs(name, token))
                )
            )
        blocked = evaluate_file_security(
            name, hf_token = token, load_subdirs = load_subdirs, local_only_load = local_only
        ).blocked
    except Exception:
        return
    if blocked:
        reason = (
            "has cached pickle weights that cannot be security-scanned offline and no "
            "safetensors alternative"
            if local_only
            else "is flagged as unsafe by Hugging Face's security scan"
        )
        raise UnsafeEmbeddingModelError(
            f"Embedding model {(display or name)!r} {reason}; refusing to load. "
            "Set a different RAG embedding model."
        )


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _CaptureLoadReport(logging.Filter):
    """transformers >= 5 logs a multi-line ANSI LOAD REPORT; capture it."""

    _SERIOUS = ("MISSING", "MISMATCH", "CONVERSION")
    # Only this legacy BERT buffer is benign; dropping other weights can change retrieval.
    _KNOWN_BENIGN_UNEXPECTED = "embeddings.position_ids"

    def __init__(self) -> None:
        super().__init__()
        self.reports: list[str] = []
        # Loggers are process-global: capture only the opening thread's records.
        self.thread_id = threading.get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        if threading.get_ident() != self.thread_id:
            return True
        try:
            msg = record.getMessage()
        except Exception:  # a broken record must not break loading
            return True
        if "LOAD REPORT" not in msg:
            return True
        self.reports.append(msg)
        return False

    def is_serious(self) -> bool:
        for report in self.reports:
            if any(tag in report for tag in self._SERIOUS):
                return True
            # Skip the trailing Notes: section: its lines look like key rows.
            table = report.split("Notes:", 1)[0]
            for row in table.splitlines():
                if "UNEXPECTED" not in row:
                    continue
                key = _ANSI_RE.sub("", row).split("|", 1)[0].strip()
                if key != self._KNOWN_BENIGN_UNEXPECTED and not key.endswith(
                    "." + self._KNOWN_BENIGN_UNEXPECTED
                ):
                    return True
        return False


_LOAD_REPORT_LOGGERS = (
    "transformers.utils.loading_report",
    "transformers.modeling_utils",
    "transformers.integrations.peft",
)


@contextmanager
def _quiet_transformers_load():
    capture = _CaptureLoadReport()
    attached = []
    for name in _LOAD_REPORT_LOGGERS:
        log = logging.getLogger(name)
        log.addFilter(capture)
        attached.append(log)

    hub_bars_off = None
    try:
        from huggingface_hub.utils import are_progress_bars_disabled
        hub_bars_off = bool(are_progress_bars_disabled())
    except Exception:  # no Hub, or a version without the probe
        hub_bars_off = None

    reenable = False
    hf_logging = None
    try:
        from transformers.utils import logging as hf_logging
        if hasattr(hf_logging, "is_progress_bar_enabled"):
            was_on = bool(hf_logging.is_progress_bar_enabled())
        elif hasattr(hf_logging, "are_progress_bars_disabled"):
            was_on = not bool(hf_logging.are_progress_bars_disabled())
        else:
            was_on = False
        if was_on:
            hf_logging.disable_progress_bar()
            reenable = True
    except Exception:  # older/absent transformers: nothing to disable
        hf_logging = None

    try:
        yield capture
    finally:
        for log in attached:
            log.removeFilter(capture)
        if reenable and hf_logging is not None:
            try:
                hf_logging.enable_progress_bar()
            except Exception:
                pass
            if hub_bars_off:
                try:
                    from huggingface_hub.utils import disable_progress_bars
                    disable_progress_bars()
                except Exception:
                    pass


def _one_line(text: str) -> str:
    plain = _ANSI_RE.sub("", text)
    return " | ".join(part.strip() for part in plain.splitlines() if part.strip())


def _emit_load_reports(report) -> None:
    serious = report.is_serious()
    for text in report.reports:
        if serious:
            logger.warning("embedding model load report: %s", _one_line(text))
        else:
            logger.debug("embedding model load report: %s", _one_line(text))
    report.reports.clear()


def _st_accepts_local_files_only(st_cls) -> bool:
    try:
        import inspect
        return "local_files_only" in inspect.signature(st_cls.__init__).parameters
    except Exception:
        return False


_ST_PACKAGE_PREFIX = "sentence_transformers."
_ST_GATE_MARKER = "_unsloth_custom_module_gate"


def _refuse_custom_module(
    class_ref,
    model_name_or_path,
    trust_remote_code,
    prefix = _ST_PACKAGE_PREFIX,
) -> None:
    if (
        isinstance(class_ref, str)
        and not class_ref.startswith(prefix)
        and model_name_or_path is not None
        and not trust_remote_code
    ):
        raise ValueError(
            f"The model {model_name_or_path} references the module class {class_ref!r}, which is not "
            "part of Sentence Transformers. Importing it executes third-party code, so Unsloth refuses "
            "to load it as an embedding model."
        )


def _gate_st_custom_modules() -> None:
    """Backports ST 6.0's trust gate for repo-hosted classes."""
    try:
        import inspect
        import sentence_transformers as st
        from packaging.version import Version

        if Version(st.__version__).major >= 6:
            return
        from sentence_transformers import SentenceTransformer
    except Exception:
        return
    owner = next(
        (c for c in SentenceTransformer.__mro__ if "_load_module_class_from_ref" in vars(c)),
        None,
    )
    if owner is not None:
        original = vars(owner)["_load_module_class_from_ref"]
        if not getattr(original, _ST_GATE_MARKER, False):
            signature = inspect.signature(original)

            def _load_module_class_from_ref(self, *args, **kwargs):
                bound = signature.bind_partial(self, *args, **kwargs).arguments
                _refuse_custom_module(
                    bound.get("class_ref"),
                    bound.get("model_name_or_path"),
                    bound.get("trust_remote_code"),
                )
                return original(self, *args, **kwargs)

            setattr(_load_module_class_from_ref, _ST_GATE_MARKER, True)
            _load_module_class_from_ref.__wrapped__ = original
            setattr(owner, "_load_module_class_from_ref", _load_module_class_from_ref)
    # Before 6.0, Router, Dense and WordEmbeddings import config paths past both resolvers.
    for module_path, prefix, where in (
        ("sentence_transformers.models.Router", _ST_PACKAGE_PREFIX, "behind this Router"),
        ("sentence_transformers.models.Dense", "torch.", "in a Dense module"),
        (
            "sentence_transformers.models.WordEmbeddings",
            _ST_PACKAGE_PREFIX,
            "in a WordEmbeddings module",
        ),
    ):
        try:
            import importlib

            module = importlib.import_module(module_path)
            original_from_string = getattr(module, "import_from_string", None)
            if original_from_string is None or getattr(
                original_from_string, _ST_GATE_MARKER, False
            ):
                continue

            def import_from_string(
                dotted_path,
                *args,
                _original = original_from_string,
                _prefix = prefix,
                _where = where,
                **kwargs,
            ):
                _refuse_custom_module(dotted_path, _where, False, prefix = _prefix)
                return _original(dotted_path, *args, **kwargs)

            setattr(import_from_string, _ST_GATE_MARKER, True)
            import_from_string.__wrapped__ = original_from_string
            module.import_from_string = import_from_string
        except Exception:
            pass
    try:
        import sys
        from sentence_transformers.util import misc
    except Exception:
        return
    original_import = getattr(misc, "import_module_class", None)
    if original_import is None or getattr(original_import, _ST_GATE_MARKER, False):
        return

    def import_module_class(
        class_ref,
        model_name_or_path = None,
        *args,
        **kwargs,
    ):
        _refuse_custom_module(class_ref, model_name_or_path, kwargs.get("trust_remote_code"))
        return original_import(class_ref, model_name_or_path, *args, **kwargs)

    setattr(import_module_class, _ST_GATE_MARKER, True)
    import_module_class.__wrapped__ = original_import
    for module in list(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("sentence_transformers")
            and getattr(module, "import_module_class", None) is original_import
        ):
            setattr(module, "import_module_class", import_module_class)


def _route_linears_through_onednn(model) -> int:
    try:
        import torch

        if not getattr(torch.version, "hip", None) or not torch.backends.mkldnn.is_available():
            return 0
        # On Linux only repo.amd.com's ROCm wheels lack MKL.
        on_linux = sys.platform.startswith("linux") and not torch.backends.mkl.is_available()
        if not on_linux and not runtime_capped_openblas_loaded():
            return 0
        linears = [
            m
            for m in model.modules()
            if type(m) is torch.nn.Linear
            and m.weight.device.type == "cpu"
            and m.weight.dtype == torch.float32
        ]
        if not linears:
            return 0

        class OneDnnLinear(torch.nn.Linear):
            def forward(self, x):
                return torch.ops.mkldnn._linear_pointwise(x, self.weight, self.bias, "none", [], "")

        probe = linears[0]
        with torch.inference_mode():
            x = torch.randn(2, 5, probe.in_features)
            expected = torch.nn.functional.linear(x, probe.weight, probe.bias)
            got = OneDnnLinear.forward(probe, x)
        if got.shape != expected.shape or not torch.allclose(got, expected, rtol = 1e-4, atol = 1e-5):
            return 0
    except Exception:  # the stock path is always correct
        return 0
    for module in linears:
        module.__class__ = OneDnnLinear
    logger.info(
        "embedding model: %d Linear layers run in oneDNN (ROCm OpenBLAS is slow on CPU)",
        len(linears),
    )
    return len(linears)


def _before_layer(*_) -> None:
    let_waiting_forks_in()
    _note_alive()


def _let_forks_wait(model) -> None:
    for module in model.modules() if hasattr(model, "modules") else ():
        if type(module).__name__ == "ModuleList":
            for layer in module:
                layer.register_forward_pre_hook(_before_layer)
    forward = getattr(model, "forward", None)
    if forward is None or getattr(getattr(model, "device", None), "type", "cpu") != "cpu":
        return

    @wraps(forward)
    def gated(*args, **kwargs):
        with forks_wait():
            return forward(*args, **kwargs)

    model.forward = gated


def _get(model_name: str | None = None):
    account_path(model_name, reference = True)
    name = model_name or config.effective_embedding_model()
    with _lock:
        if _model is not None and _name == name:
            return _model
    return _on_torch_thread(_load, name)


def _load(name: str):
    global _model, _name
    try:
        from utils.embedding_model_settings import get_stored_download_pending
        download_pending = get_stored_download_pending(name)
    except Exception:  # old/unavailable settings store
        download_pending = False
    offline = hf_env_offline()
    # Security gate gets offline, not local_only, else it rejects .bin-only repos online.
    local_only = offline or download_pending
    with _lock:
        if _model is None or _name != name:
            device = _load_device()
            _install_torchao_stub_once()
            import torch  # noqa: F401  without it, stop before transformers loads its native files
            from sentence_transformers import SentenceTransformer
            from utils.hf_cache_settings import active_hf_hub_cache
            from utils.torch_native_fallback import install as _keep_torch_bmm_working

            _keep_torch_bmm_working()
            from utils.transformers_backports import (
                restore_adapter_loading,
                restore_torch_jit_script,
            )

            restore_torch_jit_script()
            restore_adapter_loading()

            _gate_st_custom_modules()
            from utils.security import st_config_args

            st_config_args.install()

            logger.info("loading embedding model %s on %s", name, device)
            st_kwargs = dict(
                device = device,
                cache_folder = active_hf_hub_cache(),
                model_kwargs = dtype_kwargs(_load_dtype(device, name)),
            )
            if managed_account():
                st_kwargs["token"] = False
            load_target = name
            from utils.paths import is_local_path
            from utils.utils import cached_st_source, hf_cache_snapshot_dir

            # A local folder with a Hub-like name must not load Hub weights.
            st_source = None if is_local_path(name) else cached_st_source(name)
            if not local_only and st_source is not None:
                # Load the cached snapshot so ST cannot fetch a newer revision.
                load_target = str(st_source[1])
            if local_only:
                if download_pending and st_source is None:
                    raise EmbeddingModelDownloadRequiredError(download_required_message(name))
                snapshot = st_source[1] if st_source else hf_cache_snapshot_dir(name)
                if snapshot is not None:
                    load_target = str(snapshot)
                elif download_pending:
                    raise EmbeddingModelDownloadRequiredError(download_required_message(name))
                elif _st_accepts_local_files_only(SentenceTransformer):
                    st_kwargs["local_files_only"] = True
            # Scan once load_target is final, so the loaded commit is scanned.
            _guard_model_security(load_target, offline, display = name)
            with _quiet_transformers_load() as report:
                try:
                    try:
                        _model = SentenceTransformer(load_target, **st_kwargs)
                    except Exception as exc:  # e.g. CUDA OOM beside a resident chat model
                        # Retry on CPU first: llama-server fallback changes the embedding space.
                        if device == "cpu" or config.embed_device_requires_gpu():
                            raise
                        logger.warning(
                            "loading embedding model %s on %s failed (%s); retrying on CPU",
                            name,
                            device,
                            exc,
                        )
                        st_kwargs["device"] = "cpu"
                        st_kwargs["model_kwargs"] = dtype_kwargs(_load_dtype("cpu", name))
                        _model = SentenceTransformer(load_target, **st_kwargs)
                finally:
                    _emit_load_reports(report)
            fit_torch_to_physical_cores()
            _model._linears_in_onednn = _route_linears_through_onednn(_model) > 0
            _let_forks_wait(_model)
            _name = name
            if download_pending:
                # Clear after construction only: a failed load must not let the fallback fetch the GGUF.
                try:
                    from utils.embedding_model_settings import clear_stored_download_pending
                    clear_stored_download_pending(name)
                except Exception:  # a settings write must not fail a load
                    pass
        return _model


@lru_cache(maxsize = 1)
def _inference_ctx_factory():
    try:
        import torch
        return torch.inference_mode
    except Exception:  # torch may be missing or broken
        from contextlib import nullcontext
        return nullcontext


def _inference_ctx():
    return _inference_ctx_factory()()


def _encode_with(model, texts: list[str], normalize: bool):
    # Affinity narrowed mid-index must reach this thread's pool (#14313).
    fit_threads_to_affinity()
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    try:
        # Only then: Linear layers left in OpenBLAS need its threads.
        blas = one_blas_thread if getattr(model, "_linears_in_onednn", False) else nullcontext
        with _inference_ctx(), blas():
            return model.encode(
                texts,
                normalize_embeddings = normalize,
                convert_to_numpy = True,
                show_progress_bar = False,
            )
    finally:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _st_encode(
    texts: list[str],
    *,
    model_name: str | None = None,
    normalize: bool = True,
):
    with _compute_lock:
        # ST encode failed after load: use llama-server so later encodes share one vector space.
        out = _on_torch_thread(_encode_with, _get(model_name), texts, normalize)
    if hasattr(out, "astype"):
        out = out.astype("float32", copy = False)
    return out


def encode_resident_local(texts: list[str]):
    """Encode with the already-loaded local SentenceTransformers model, or not at all.

    For private text (saved memories). Returns ``(vectors, identity)`` or None.
    Never loads, downloads, warms, falls back, restarts, or uses a connection or
    llama-server backend; a model switched or released mid-call discards the
    result instead of retrying elsewhere.
    """
    try:
        configured = config.effective_embedding_model()
    except Exception:  # noqa: BLE001 - unknown configuration means unavailable
        return None
    if not configured or config.is_connection_model(configured):
        return None
    backend = _backend
    if backend is not None and type(backend) is not _SentenceTransformersBackend:
        return None
    with _compute_lock:
        with _lock:
            model, name = _model, _name
        if model is None or name != configured or _backend is not backend:
            return None
        fit_threads_to_affinity()
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        try:
            with _inference_ctx():
                out = model.encode(
                    texts,
                    normalize_embeddings = True,
                    convert_to_numpy = True,
                    show_progress_bar = False,
                )
        finally:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
        with _lock:
            if _model is not model or _name != name or _backend is not backend:
                return None
    if hasattr(out, "astype"):
        out = out.astype("float32", copy = False)
    return out, f"st:{name}:normalized"


def _st_dim(model_name: str | None = None) -> int:
    with _compute_lock:
        return _get(model_name).get_sentence_embedding_dimension()


def _st_max_tokens(model_name: str | None = None) -> int | None:
    with _compute_lock:
        model = _get(model_name)
        limit = getattr(model, "max_seq_length", None)
        if not limit:
            return None
        tokenizer = getattr(model, "tokenizer", None)
        specials = getattr(tokenizer, "num_special_tokens_to_add", None)
        reserved = int(specials()) if callable(specials) else 0
        prompts = getattr(model, "prompts", None) or {}
        prompt = prompts.get(getattr(model, "default_prompt_name", None))
        if prompt and tokenizer is not None:
            reserved += len(tokenizer.encode(prompt, add_special_tokens = False))
        return max(1, int(limit) - reserved)


_ST_COUNT_CACHE_SIZE = 4096


def _st_token_counter(model_name: str | None = None) -> Callable[[str], int]:
    """Read the tokenizer per call under _compute_lock; never cache it past unload."""
    counts: dict[str, int] = {}
    counted_by: list = [None]

    def _count_many(texts) -> list[int]:
        texts = list(texts)
        out = [0] * len(texts)
        # Release the lock between batches so a query encode never waits out a whole document.
        for start in range(0, len(texts), _ST_COUNT_BATCH):
            with _compute_lock:
                tok = _get(model_name).tokenizer
                owner = counted_by[0]
                if owner is None or owner() is not tok:
                    counts.clear()
                    try:
                        counted_by[0] = weakref.ref(tok)
                    except TypeError:
                        counted_by[0] = None
                memoize = counted_by[0] is not None
                misses: dict[str, list[int]] = {}
                loose: list[int] = []
                for i in range(start, min(start + _ST_COUNT_BATCH, len(texts))):
                    t = texts[i]
                    memo = memoize and type(t) is str
                    known = counts.get(t) if memo else None
                    if known is not None:
                        out[i] = known
                    elif memo:
                        misses.setdefault(t, []).append(i)
                    else:
                        loose.append(i)
                if not misses and not loose:
                    if os.environ.get("TOKENIZERS_PARALLELISM") != "false":
                        os.environ["TOKENIZERS_PARALLELISM"] = "false"
                    continue
                keys = list(misses)
                os.environ["TOKENIZERS_PARALLELISM"] = "true"
                try:
                    lengths = _encoded_lengths(tok, keys + [texts[i] for i in loose])
                finally:
                    os.environ["TOKENIZERS_PARALLELISM"] = "false"
                for key, n in zip(keys, lengths):
                    for i in misses[key]:
                        out[i] = n
                    if len(counts) >= _ST_COUNT_CACHE_SIZE:
                        counts.pop(next(iter(counts)))
                    counts[key] = n
                for i, n in zip(loose, lengths[len(keys) :]):
                    out[i] = n
        return out

    def _count(t: str) -> int:
        return _count_many((t,))[0]

    _count.many = _count_many
    return _count


_ST_COUNT_BATCH = 256


def _encoded_lengths(tok, texts: list) -> list[int]:
    if len(texts) > 1 and getattr(tok, "is_fast", False) is True:
        ids = tok(
            texts,
            add_special_tokens = False,
            return_attention_mask = False,
            return_token_type_ids = False,
        )["input_ids"]
        if len(ids) == len(texts):
            return [len(row) for row in ids]
    return [len(tok.encode(t, add_special_tokens = False)) for t in texts]


def _release_st_model() -> bool:
    global _model, _name
    with _compute_lock:
        with _lock:
            released = _model is not None
            _model = None
            _name = None
    if released:
        # Gated: clear_gpu_cache() runs hardware detection if none ran yet.
        try:
            from utils import hardware
            if hardware.hardware.DEVICE is not None:
                hardware.clear_gpu_cache()
        except Exception as e:  # freeing is best effort
            logger.debug("GPU cache clear after embedder release failed: %s", e)
    return released


class _SentenceTransformersBackend:
    def encode(
        self,
        texts,
        *,
        model_name = None,
        normalize = True,
    ):
        try:
            return _st_encode(texts, model_name = model_name, normalize = normalize)
        except (
            UnsafeEmbeddingModelError,
            EmbeddingModelDownloadRequiredError,
            EmbedderTimeoutError,
        ):
            raise
        except Exception as st_err:  # runtime ST/CUDA encode failure
            fallback = _switch_to_llama_fallback(st_err, model_name)
            if fallback is None:
                raise
            _served_by.backend = fallback
            return fallback.encode(texts, model_name = model_name, normalize = normalize)

    def token_counter(self, *, model_name = None):
        return _st_token_counter(model_name)

    def dim(self, *, model_name = None):
        return _st_dim(model_name)

    def max_tokens(self, *, model_name = None):
        return _st_max_tokens(model_name)

    def warm(self, *, model_name = None):
        _get(model_name)


_backend_lock = threading.Lock()
_backend = None
_backend_key: str | None = None
# Read without _backend_lock: model loads hold it.
_forced_backends: dict[str, str] = {}

_ST_ALIASES = frozenset({"sentence-transformers", "sentence_transformers", "st"})
_LLAMA_ALIASES = frozenset(
    {"llama-server", "llama_server", "llama", "llama.cpp", "llamacpp", "gguf"}
)
_AUTO_ALIASES = frozenset({"auto", ""})


def _resolve_auto() -> str:
    from core.inference.llama_cpp import LlamaCppBackend

    global _gpu_found_key
    key = _gpu_probe_key(LlamaCppBackend)
    if key == _gpu_found_key:
        return "sentence-transformers"
    binary = key[1]
    # Unfiltered probe: the llama.cpp ROCm arch gate (#7624) does not apply to PyTorch.
    if LlamaCppBackend._get_gpu_free_memory(binary = binary):
        if _gpu_probe_key(LlamaCppBackend) == key:
            _gpu_found_key = key
        return "sentence-transformers"
    return "llama-server" if binary else "sentence-transformers"


_gpu_found_key: tuple | None = None


def _gpu_probe_key(llama_cpp_backend) -> tuple:
    binary = llama_cpp_backend._find_llama_server_binary()
    try:
        st = os.stat(binary) if binary else None
        binary_id = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) if st else None
    except OSError:
        binary_id = None
    return (
        llama_cpp_backend._get_gpu_free_memory,
        binary,
        binary_id,
        frozenset(os.environ.items()),
    )


_resident_hardware: tuple[object, str] | None = None
_hardware_probe = threading.local()


def _resident_hardware_choice() -> str:
    held = _resident_hardware
    if held is not None and _backend is not None and held[0] is _backend:
        return held[1]
    _hardware_probe.choice = _resolve_auto()
    return _hardware_probe.choice


def _keep_hardware_choice(backend) -> None:
    global _resident_hardware
    choice = getattr(_hardware_probe, "choice", None)
    if choice is not None:
        _resident_hardware = (backend, choice)


def _model_is_local_gguf(model: str | None) -> bool:
    if not model:
        return False
    try:
        from utils.paths import is_local_path

        if not is_local_path(model):
            return False
        from core.rag.embed_llama_server import LlamaServerBackend

        return LlamaServerBackend._resolve_local_gguf(model) is not None
    except Exception:  # filesystem oddity is not a llama signal
        return False


def _model_names_gguf_repo(model: str | None) -> bool:
    if not model:
        return False
    try:
        from utils.paths import is_local_path
        if is_local_path(model):
            return False
    except Exception:  # unparseable path is not a repo id either
        return False
    # Must match config's predicate used by gguf_repo_candidates.
    return config._names_gguf(model.strip().rstrip("/").rsplit("/", 1)[-1])


# Exact ids: fine-tunes may lack GGUF.
_LLAMA_SERVER_PREFERRED_MODELS = frozenset(
    {"unsloth/embeddinggemma-300m", "unsloth/embeddinggemma-2"}
)


def _plan_prefers_llama_server(model: str) -> bool:
    """Picker plan only: runtime follows the saved record, keeping an env model's embedding space."""
    if model.strip().rstrip("/").lower() not in _LLAMA_SERVER_PREFERRED_MODELS:
        return False
    if model == config.effective_embedding_model():
        return False
    if config.gguf_repo_is_explicit() or config.embed_device_preference() != "auto":
        return False
    try:
        from utils.embedding_model_settings import get_stored_backend
        return not get_stored_backend(model)
    except Exception:  # store unavailable: keep the hardware plan
        return False


def _resolve_auto_for_model(model_name: str | None = None) -> str:
    model = model_name or config.effective_embedding_model()
    if _model_is_local_gguf(model):
        return "llama-server"
    try:
        from utils.embedding_model_settings import get_stored_backend
        stored = get_stored_backend(model)
    except Exception:  # store unavailable: fall back to hardware
        stored = None
    if stored:
        key = stored.strip().lower()
        if key in _ST_ALIASES or key in _LLAMA_ALIASES:
            return key
    if _model_names_gguf_repo(model):
        return "llama-server"
    return _resident_hardware_choice()


def sentence_transformers_runtime_available() -> bool:
    try:
        _load_device()
        # Not under _lock: _get holds it across a whole model download.
        _install_torchao_stub_once()
        import torch  # noqa: F401
        from sentence_transformers import SentenceTransformer

        return callable(SentenceTransformer)
    except Exception as exc:  # any failed runtime import selects the fallback
        logger.debug("sentence-transformers runtime preflight failed: %s", exc)
        return False


def _llama_server_runtime_available() -> bool:
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        return bool(LlamaCppBackend._find_llama_server_binary())
    except Exception:  # an unavailable fallback cannot be planned
        return False


_ST_LOAD_PREFLIGHT_TIMEOUT_S = 5.0
_st_unloadable_proofs: ContextVar[set[str] | None] = ContextVar(
    "st-unloadable-proofs", default = None
)


@contextmanager
def st_load_proof_scope():
    marker = _st_unloadable_proofs.set(set()) if _st_unloadable_proofs.get() is None else None
    try:
        yield
    finally:
        if marker is not None:
            _st_unloadable_proofs.reset(marker)


def sentence_transformers_known_unloadable(model_name: str) -> bool:
    proofs = _st_unloadable_proofs.get()
    return proofs is not None and model_name in proofs


def sentence_transformers_can_load(model_name: str, token: str | bool | None = None) -> bool:
    if sentence_transformers_known_unloadable(model_name):
        return False
    if _st_load_preflight(model_name, token):
        return True
    proofs = _st_unloadable_proofs.get()
    if proofs is not None:
        proofs.add(model_name)
    return False


def _st_load_preflight(model_name: str, token: str | bool | None = None) -> bool:
    try:
        from sentence_transformers.util import import_from_string
        from utils.utils import call_with_deadline

        def _metadata():
            modules = _repo_json(model_name, "modules.json", token)
            config_files = ["config.json"] if modules is None else []
            for module in modules or ():
                ref = str((module or {}).get("type", ""))
                if ref.rsplit(".", 1)[-1] != "Transformer":
                    continue
                path = str((module or {}).get("path", "")).strip("/")
                filename = f"{path}/config.json" if path else "config.json"
                if filename not in config_files:
                    config_files.append(filename)
            return modules, {
                filename: _repo_json(model_name, filename, token) for filename in config_files
            }

        modules, model_configs = call_with_deadline(
            _metadata,
            _ST_LOAD_PREFLIGHT_TIMEOUT_S,
            name = "embed-st-load-preflight",
        )
        for module in modules or ():
            ref = str((module or {}).get("type", ""))
            if not ref.startswith(_ST_PACKAGE_PREFIX):
                continue
            try:
                import_from_string(ref)
            except ImportError:
                return False
        for model_config in model_configs.values():
            model_type = (model_config or {}).get("model_type")
            if isinstance(model_type, str):
                # CONFIG_MAPPING has runtime-registered types; auto_map needs trust_remote_code.
                from transformers import CONFIG_MAPPING
                if model_type not in CONFIG_MAPPING:
                    return False
    except Exception as exc:  # offline, gated, missing or malformed: no proof either way
        logger.debug("sentence-transformers load preflight for %s failed: %s", model_name, exc)
    return True


def resolved_backend_for_model(model_name: str, token: str | bool | None = None) -> str:
    if config.is_connection_model(model_name):
        return "connection"
    raw = _raw_backend()
    forced = _forced_backends.get(model_name)
    key = forced or (_resolve_auto_for_model(model_name) if raw in _AUTO_ALIASES else raw)
    if key in _ST_ALIASES and _llama_server_runtime_available():
        use_llama = (
            (raw in _AUTO_ALIASES and _plan_prefers_llama_server(model_name))
            or not sentence_transformers_runtime_available()
            # An unloadable ST plan's pending marker blocks the llama fallback's GGUF.
            or (raw in _AUTO_ALIASES and not sentence_transformers_can_load(model_name, token))
        )
        if use_llama:
            key = "llama-server"
    if key in _LLAMA_ALIASES:
        return "llama-server"
    if key in _ST_ALIASES:
        return "sentence-transformers"
    raise ValueError(
        f"Unknown RAG_EMBED_BACKEND={config.EMBED_BACKEND!r}; expected "
        "'auto', 'sentence-transformers' or 'llama-server'"
    )


def _try_make_llama_backend():
    from core.inference.llama_cpp import LlamaCppBackend

    if not LlamaCppBackend._find_llama_server_binary():
        return None
    from .embed_llama_server import LlamaServerBackend

    return LlamaServerBackend()


def _build_st_backend_or_fallback(model_name: str | None = None):
    backend = _SentenceTransformersBackend()
    try:
        backend.warm(model_name = model_name)
        return backend
    except (UnsafeEmbeddingModelError, EmbeddingModelDownloadRequiredError):
        raise
    except Exception as st_err:  # any ST/torch import or load failure
        fallback = _try_make_llama_backend()
        if fallback is None:
            raise
        logger.warning(
            "sentence-transformers embedder unavailable (%s); falling back to the "
            "llama-server GGUF embedder",
            st_err,
        )
        return fallback


def _switch_to_llama_fallback(err, model_name: str | None = None):
    global _backend, _backend_key
    failed_model = model_name or config.effective_embedding_model()
    old = None
    with _backend_lock:
        if not isinstance(_backend, _SentenceTransformersBackend):
            return _backend
        fallback = _try_make_llama_backend()
        if fallback is None:
            return None
        logger.warning(
            "sentence-transformers encode failed (%s); switching to the llama-server "
            "embedder for the rest of this process. Reindex any knowledge base that "
            "was already embedded with sentence-transformers.",
            err,
        )
        old, _backend = _backend, fallback
        _forced_backends[failed_model] = "llama-server"
        _backend_key = _backend_cache_key(_raw_backend(), "llama-server")
    _dispose_replaced_backend(old, fallback)
    return fallback


def _raw_backend() -> str:
    return (config.EMBED_BACKEND or "auto").strip().lower()


def sentence_transformers_fallback_allowed(model_name: str | None = None) -> bool:
    raw = _raw_backend()
    model = model_name or config.effective_embedding_model()
    if _forced_backends.get(model) in _LLAMA_ALIASES:
        return False
    return raw in _AUTO_ALIASES or raw in _ST_ALIASES


def _current_backend_key() -> str:
    raw = _raw_backend()
    model = config.effective_embedding_model()
    return _backend_cache_key(raw, _backend_choice(raw, model, _forced_backends.get(model)))


def _backend_cache_key(raw: str, key: str) -> str:
    return f"{raw}\x00{key}"


def _dispose_replaced_backend(old, new = None) -> None:
    if old is None or old is new:
        return
    if isinstance(old, _SentenceTransformersBackend):
        # ST wrappers share one model; clearing it would drop the warmed replacement's.
        if not isinstance(new, _SentenceTransformersBackend):
            _release_st_model()
        return
    shutdown = getattr(old, "_shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:  # replacement is already selected
            logger.warning("replaced embedding backend shutdown failed", exc_info = True)


def _backend_choice(
    raw: str,
    model: str,
    forced: str | None = None,
) -> str:
    if config.is_connection_model(model):
        return "connection"
    return forced or (_resolve_auto_for_model(model) if raw in _AUTO_ALIASES else raw)


def _is_connection_backend(backend) -> bool:
    try:
        from .embed_connection import ConnectionEmbeddingBackend
    except Exception:  # connection plumbing import must never block
        return False
    return isinstance(backend, ConnectionEmbeddingBackend)


def _get_backend(model_name: str | None = None):
    """Use the job's pinned model_name: a live Settings change would mislabel vectors."""
    global _backend, _backend_key
    raw = _raw_backend()
    old = None
    new = None
    with _backend_lock:
        model = model_name or config.effective_embedding_model()
        forced = _forced_backends.get(model)
        # Required: other probes resolve auto outside this lock and would keep a stale answer.
        _hardware_probe.choice = None
        key = _backend_choice(raw, model, forced)
        if _backend is not None and _backend_key == _backend_cache_key(raw, key):
            _keep_hardware_choice(_backend)
            return _backend
        old = _backend
        if key == "connection":
            from .embed_connection import ConnectionEmbeddingBackend
            new = ConnectionEmbeddingBackend()
        elif key in _ST_ALIASES:
            new = _build_st_backend_or_fallback(model)
        elif key in _LLAMA_ALIASES:
            from .embed_llama_server import LlamaServerBackend
            new = LlamaServerBackend()
        else:
            raise ValueError(
                f"Unknown RAG_EMBED_BACKEND={config.EMBED_BACKEND!r}; expected "
                "'auto', 'sentence-transformers' or 'llama-server'"
            )
        _backend = new
        _keep_hardware_choice(new)
        if key in _ST_ALIASES and _is_llama_backend(new):
            key = "llama-server"
            _forced_backends[model] = key
        _backend_key = _backend_cache_key(raw, key)
    # A llama shutdown can wait on an encode, so dispose outside the lock.
    _dispose_replaced_backend(old, new)
    return new


def _reset_backend() -> None:
    global _backend, _backend_key, _resident_hardware, _gpu_found_key
    with _backend_lock:
        _forced_backends.clear()
        _backend = None
        _backend_key = None
        _resident_hardware = None
        _gpu_found_key = None


def backend_is_loaded(model_name: str | None = None) -> bool:
    """Lock-free: load locks span whole model loads and would stall status."""
    backend = _backend
    if backend is None:
        if model_name is None:
            return _model is not None
        return _model is not None and _name == model_name
    if model_name is None:
        if _is_llama_backend(backend):
            try:
                return bool(backend._process_alive())
            except Exception:  # a status probe must never block settings
                return False
        return True
    if isinstance(backend, _SentenceTransformersBackend):
        return _model is not None and _name == model_name
    if _is_connection_backend(backend):
        return config.is_connection_model(model_name)
    if _is_llama_backend(backend):
        try:
            if not backend._process_alive():
                return False
            return backend._model_repo == config.effective_gguf_repo_for_embedding_model(model_name)
        except Exception:  # a status probe must never block settings
            return False
    return False


def release_backend() -> bool:
    global _backend, _backend_key, _resident_hardware, _gpu_found_key
    with _backend_lock:
        _forced_backends.clear()
        backend, _backend, _backend_key = _backend, None, None
        _resident_hardware = None
        _gpu_found_key = None
    if backend is None:
        return _release_st_model()
    _dispose_replaced_backend(backend)
    return True


def active_backend_is_llama(model_name: str | None = None) -> bool:
    try:
        with _backend_lock:
            backend = _backend
        if backend is not None:
            try:
                from .embed_llama_server import LlamaServerBackend
            except Exception:  # llama plumbing import must never block
                return False
            return isinstance(backend, LlamaServerBackend)
        raw = (config.EMBED_BACKEND or "auto").strip().lower()
        key = _backend_choice(raw, model_name or config.effective_embedding_model())
        return key in _LLAMA_ALIASES
    except Exception:  # a backend probe must never block saving
        return False


def batches_across_documents(model_name: str | None = None) -> bool:
    """Whether documents should share encode calls; not on CPU sentence-transformers (padding, #16715)."""
    if active_backend_is_llama(model_name) or config.is_connection_model(
        model_name or config.effective_embedding_model()
    ):
        return True
    model = _model
    device = getattr(model, "device", None) if model is not None else None
    return (str(device) if device is not None else _device()).split(":")[0] != "cpu"


def _llama_pooling(name: str, served = None) -> str | None:
    try:
        from .embed_llama_server import LlamaServerBackend, _gguf_pooling
    except Exception:  # llama plumbing import must never block
        return None
    # The running server's file wins: a moved HF cache leaves it serving the old path.
    backend = served if served is not None else _backend
    desired = config.effective_gguf_repo_for_embedding_model(name)
    if isinstance(backend, LlamaServerBackend):
        path, repo, captured, alive = backend.pooling_identity_snapshot()
    else:
        path, repo, captured, alive = None, None, None, False
    if path and repo == desired:
        if served is not None or alive:
            pooling = captured or _gguf_pooling(path)
        elif os.path.isfile(path):
            pooling = _gguf_pooling(path)
        else:
            pooling = LlamaServerBackend.cached_pooling(name)
    else:
        pooling = LlamaServerBackend.cached_pooling(name)
    if pooling is None:
        # "unresolved" matches no stored row, so dedupe never takes forced-CLS vectors as current.
        return "unresolved"
    return None if pooling == "cls" else pooling


def _identity(
    is_llama: bool,
    name: str,
    served = None,
    served_identity: tuple[str | None, str | None] | str | None = None,
) -> str:
    if config.is_connection_model(name):
        from .embed_connection import connection_identity
        return connection_identity(
            name, served_identity if isinstance(served_identity, str) else None
        )
    if is_llama:
        if served_identity is None:
            repo = config.effective_gguf_repo_for_embedding_model(name)
            pooling = _llama_pooling(name, served)
        else:
            repo, captured_pooling = served_identity
            pooling = None if captured_pooling == "cls" else captured_pooling
        return config.embedding_identity(
            "llama-server",
            name,
            gguf_repo = repo,
            pooling = pooling,
        )
    return config.embedding_identity("sentence-transformers", name)


def _identity_backend_is_llama(name: str) -> bool:
    try:
        raw = _raw_backend()
        with _backend_lock:
            backend = _backend
            cached_key = _backend_key
        resolved = _backend_choice(raw, name, _forced_backends.get(name))
        expected_key = _backend_cache_key(raw, resolved)
        if backend is None or cached_key == expected_key:
            return active_backend_is_llama(name)
        return resolved in _LLAMA_ALIASES
    except Exception:  # identity prediction must not block ingestion
        return active_backend_is_llama(name)


def embedding_identity(model_name: str | None = None) -> str:
    name = model_name or config.effective_embedding_model()
    return _identity(_identity_backend_is_llama(name), name)


def _is_llama_backend(backend) -> bool:
    try:
        from .embed_llama_server import LlamaServerBackend
    except Exception:  # llama plumbing import must never block
        return False
    return isinstance(backend, LlamaServerBackend)


def encode_with_identity(
    texts: list[str],
    *,
    model_name: str | None = None,
    normalize: bool = True,
    prompt_tokens: int | None = None,
):
    """Take identity from the vectors' own encode: a concurrent swap could mislabel them."""
    from core.inference import usage_cap

    _served_by.backend = None
    _served_by.llama_identity = None
    name = model_name or config.effective_embedding_model()
    local = bool(texts) and not config.is_connection_model(name)
    meter = (
        usage_cap.ModelCall(usage_cap.LOCAL, {"prompt": texts})
        if local and usage_cap.enabled()
        else nullcontext()
    )
    with meter as call:
        vectors = encode(texts, model_name = model_name, normalize = normalize)
        if call and prompt_tokens:
            call.read({"usage": {"prompt_tokens": prompt_tokens}})
    if local:
        from storage.api_usage_db import note_app_usage
        tokens = prompt_tokens or usage_cap._estimate_input({"prompt": texts})[0]
        note_app_usage("/v1/embeddings", name, {"prompt_tokens": tokens})
    served = getattr(_served_by, "backend", None)
    served_identity = getattr(_served_by, "llama_identity", None)
    if served is None:
        return vectors, embedding_identity(name)
    return vectors, _identity(_is_llama_backend(served), name, served, served_identity)


def media_embedding_possible(model_name: str | None = None) -> bool:
    name = model_name or config.effective_embedding_model()
    return _backend_choice(_raw_backend(), name, _forced_backends.get(name)) in _LLAMA_ALIASES


def encode_media_with_identity(images: list[bytes], *, model_name: str | None = None):
    from core.inference import usage_cap
    from .media import MediaEmbeddingUnsupported

    name = model_name or config.effective_embedding_model()
    if _backend_choice(_raw_backend(), name, _forced_backends.get(name)) not in _LLAMA_ALIASES:
        raise MediaEmbeddingUnsupported()
    meter = usage_cap.ModelCall(usage_cap.LOCAL, {"prompt": images}) if images else nullcontext()
    with meter:
        backend = _get_backend(model_name)
        if not _is_llama_backend(backend):
            raise MediaEmbeddingUnsupported()
        try:
            vectors = backend.encode_media(images, model_name = model_name)
        except RuntimeError:
            if not getattr(backend, "_closed", False):
                raise
            replacement = _get_backend(model_name)
            if replacement is backend or not _is_llama_backend(replacement):
                raise
            backend = replacement
            vectors = backend.encode_media(images, model_name = model_name)
        if images:
            from storage.api_usage_db import note_app_usage
            tokens = usage_cap._estimate_input({"prompt": images})[0]
            note_app_usage("/v1/embeddings", name, {"prompt_tokens": tokens})
        return vectors, _identity(True, name, backend, backend.served_embedding_identity())


_CHEAP_LOAD_FREE_MIB = 4096


def _cheap_to_load(
    name: str,
    in_process: bool,
    any_memory: bool = False,
) -> bool:
    from utils import host_memory

    device = config.embed_device_preference()
    if not in_process:
        from utils.hardware import is_apple_silicon
        from utils.models.model_config import colocated_split_shards

        from .embed_llama_server import LlamaServerBackend

        weights = LlamaServerBackend.cached_model_path(name)
        if weights is None:
            return False
        # Apple's GPU shares the RAM checked below.
        if device != "cpu" and not is_apple_silicon():
            if device == "gpu" or LlamaServerBackend._gpu_available():
                return False
        files, complete = colocated_split_shards(Path(weights))
        if not complete:
            return False
    else:
        if device == "gpu":
            return False
        from utils.paths import is_local_path
        from utils.utils import cached_st_source, is_st_weight_name

        source = (name, name) if is_local_path(name) else cached_st_source(name)
        if source is None:
            return False
        folder = Path(source[1]).expanduser()
        files = [path for path in folder.rglob("*") if is_st_weight_name(path.name)]
        if not files:
            return False
    if any_memory:
        return True
    # Twice the files: CPU widens a half-precision checkpoint to float32.
    needed = _CHEAP_LOAD_FREE_MIB + 2 * (sum(path.stat().st_size for path in files) >> 20)
    readings = [host_memory.system_available_mib(), host_memory.usable_host_ram_mib()]
    if sys.platform == "win32":
        # Windows refuses allocations past the commit limit, despite free RAM.
        commit = host_memory.windows_commit_mib()
        readings.append(commit[0] if commit else None)
    return all(free is not None and free >= needed for free in readings)


def _import_st_in_background(cancelled: Callable[[], bool]) -> bool:
    """Imports ST in the media window so media loads wait only for the step in flight; import races can't pin llama."""
    from utils import torch_warmup

    torch_warmup.join_background_warm()
    if not torch_warmup.gate_torch_stack_import("embedder warm-up", logger):
        return False
    with torch_warmup.background_media_import() as window_open:
        if not window_open and "sentence_transformers" not in sys.modules:
            return False
        try:
            _install_torchao_stub_once()
            if cancelled():
                return False
            import_module("torch")
            import_module("transformers.modeling_utils")
            if cancelled():
                return False
            import_module("sentence_transformers")
        except Exception as exc:  # the embedder's own load reports it
            logger.debug("sentence-transformers warm-up import failed: %r", exc)
            return False
    return not cancelled()


def warm(model_name: str | None = None) -> None:
    _get_backend(model_name).warm(model_name = model_name)


def warm_if_cheap(
    model_name: str | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    any_memory: bool = False,
) -> bool:
    """Never a remote embedder: it is billed and is sent the text."""
    name = model_name or config.effective_embedding_model()
    if config.is_connection_model(name):
        return False
    if backend_is_loaded(name):
        return True
    try:
        # Looked up, not imported: the import alone takes seconds.
        in_process = (
            not _identity_backend_is_llama(name) and find_spec("sentence_transformers") is not None
        )
        if not _cheap_to_load(name, in_process, any_memory):
            return False
        if in_process and not _import_st_in_background(cancelled):
            return False
        if cancelled():
            return False
        if in_process:
            # Not `warm`: on a failure it falls back to llama-server, which may download or take VRAM.
            _st_encode(["x"], model_name = name)
        else:
            warm(name)
    except EmbedderTimeoutError:
        raise
    except Exception:  # unknown is not cheap
        logger.debug("early embedder load failed for %s", name, exc_info = True)
        return False
    return True


def encode(
    texts: list[str],
    *,
    model_name: str | None = None,
    normalize: bool = True,
):
    backend = _get_backend(model_name)
    _served_by.backend = backend
    _served_by.llama_identity = None
    try:
        vectors = backend.encode(texts, model_name = model_name, normalize = normalize)
        served = getattr(_served_by, "backend", None) or backend
        _served_by.llama_identity = getattr(served, "served_embedding_identity", lambda: None)()
        return vectors
    except RuntimeError:
        if not (_is_llama_backend(backend) and getattr(backend, "_closed", False)):
            raise
    replacement = _get_backend(model_name)
    if replacement is backend:
        raise RuntimeError("llama-server embedding backend was unloaded")
    _served_by.backend = replacement
    vectors = replacement.encode(texts, model_name = model_name, normalize = normalize)
    _served_by.llama_identity = getattr(replacement, "served_embedding_identity", lambda: None)()
    return vectors


def dim(model_name: str | None = None) -> int:
    return _get_backend(model_name).dim(model_name = model_name)


def max_tokens(model_name: str | None = None) -> int | None:
    return _get_backend(model_name).max_tokens(model_name = model_name)


def clip_to_limit(text: str, count, limit: int | None) -> tuple[str, bool]:
    if not limit or count(text) <= limit:
        return text, False
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo], True


def clip_many_to_limit(texts, count, limit: int | None) -> list[tuple[str, bool]]:
    texts = list(texts)
    if not limit or getattr(count, "many", None) is None or len(texts) < 2:
        return [clip_to_limit(t, count, limit) for t in texts]
    out = [(t, False) for t in texts]
    bounds = {
        i: [0, len(t)] for i, (t, n) in enumerate(zip(texts, _many(count, texts))) if n > limit
    }
    active = list(bounds)
    while active:
        mids = [(bounds[i][0] + bounds[i][1] + 1) // 2 for i in active]
        for i, mid, n in zip(
            active, mids, _many(count, [texts[i][:m] for i, m in zip(active, mids)])
        ):
            if n <= limit:
                bounds[i][0] = mid
            else:
                bounds[i][1] = mid - 1
        active = [i for i in active if bounds[i][0] < bounds[i][1]]
    for i, (lo, _) in bounds.items():
        out[i] = (texts[i][:lo], True)
    return out


def chunk_tokens(model_name: str | None = None) -> int:
    limit = max_tokens(model_name)
    return min(config.CHUNK_TOKENS, limit) if limit else config.CHUNK_TOKENS


def token_counter(model_name: str | None = None) -> Callable[[str], int]:
    backend = _get_backend(model_name)
    state = (backend, backend.token_counter(model_name = model_name))
    counter_lock = threading.Lock()

    def _served(use):
        nonlocal state
        served_backend, served_count = state
        try:
            return use(served_count)
        except RuntimeError:
            if not (
                _is_llama_backend(served_backend) and getattr(served_backend, "_closed", False)
            ):
                raise
        with counter_lock:
            if state[0] is served_backend:
                replacement = _get_backend(model_name)
                if replacement is served_backend:
                    raise RuntimeError("llama-server embedding backend was unloaded")
                state = (
                    replacement,
                    replacement.token_counter(model_name = model_name),
                )
            retry = state[1]
        return use(retry)

    def _count(text: str) -> int:
        return _served(lambda count: count(text))

    def _count_many(texts) -> list[int]:
        texts = list(texts)
        return _served(lambda count: _many(count, texts))

    if getattr(state[1], "many", None) is not None:
        _count.many = _count_many
    return _count


def _many(count, texts: list) -> list[int]:
    many = getattr(count, "many", None)
    return list(many(texts)) if many is not None else [count(t) for t in texts]
