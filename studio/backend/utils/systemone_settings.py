# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Installation-wide settings for the Decision API (/v1/systemone). Environment variables win."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

ENABLED_KEY = "systemone_enabled"
MODEL_KEY = "systemone_model"
DEVICE_KEY = "systemone_device"
BACKEND_KEY = "systemone_backend"
NATIVE_CTX_KEY = "systemone_native_ctx"
# {"name": <connection>, "input_modalities": [...]}: the owner's claim, Studio cannot probe a remote server.
CONNECTION_MODALITIES_KEY = "systemone_connection_modalities"
DEFAULT_MODEL = "laya-multilingual"
DEVICES = ("cpu", "gpu")
BACKENDS = ("auto", "llama.cpp", "mlx", "pytorch")
DEFAULT_NATIVE_CTX = 16384
INPUT_MODALITIES = ("text", "image")
# -c / -b / -ub of the llama.cpp decision server; compute memory grows with it (~0.24 MiB GPU per token).
NATIVE_CTX_RANGE = (512, 65536)

ENV_DISABLE = "UNSLOTH_SYSTEMONE_DISABLE"
ENV_MODEL = "UNSLOTH_SYSTEMONE_MODEL"
ENV_DEVICE = "UNSLOTH_SYSTEMONE_DEVICE"


def _owner_setting(key: str) -> Any:
    # Installation-wide: a managed account's API key must see the owner's switch, not its own database.
    from storage.studio_db import get_app_setting
    from utils.account_context import OWNER, bind_account, reset_account

    token = bind_account(OWNER)
    try:
        return get_app_setting(key, None)
    except Exception:
        return None
    finally:
        reset_account(token)


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def enabled_locked() -> bool:
    return _env(ENV_DISABLE) == "1"


def model_locked() -> bool:
    return bool(_env(ENV_MODEL))


def device_locked() -> bool:
    return bool(_env(ENV_DEVICE))


def runtime_unavailable_reason() -> str | None:
    # The vendored laya needs Python 3.10+ and torch (absent on --no-torch).
    if sys.version_info < (3, 10):
        return "The Decision API needs Python 3.10 or newer."
    try:
        from importlib.util import find_spec
        if find_spec("torch") is None:
            return "The Decision API needs PyTorch, which this Unsloth install does not include."
    except Exception:
        pass
    return None


def llama_cpp_only(name: Any) -> bool:
    """A catalog entry served without PyTorch: a GGUF by llama.cpp, an MLX-only entry by unsloth-zoo's MLX engine."""
    from core.systemone.catalog import CHECKPOINTS

    entry = CHECKPOINTS.get(name)
    return getattr(entry, "layout", None) == "gguf" or getattr(entry, "backend", None) == "mlx"


def get_enabled() -> bool:
    if enabled_locked():
        return False
    return _owner_setting(ENABLED_KEY) is True


def get_model() -> str:
    if model_locked():
        return _env(ENV_MODEL)
    from core.systemone.catalog import CHECKPOINTS, fine_tune, parse_connection

    stored = _owner_setting(MODEL_KEY)
    if stored in CHECKPOINTS or parse_connection(stored):
        return stored
    if isinstance(stored, str) and fine_tune(stored) is not None:
        return stored
    return DEFAULT_MODEL


def get_device() -> str:
    if device_locked():
        return "gpu" if _env(ENV_DEVICE).lower() in ("gpu", "auto") else "cpu"
    stored = _owner_setting(DEVICE_KEY)
    if stored in DEVICES:
        return stored
    from utils.hardware.hardware import DeviceType, get_device as detected_device

    # Only where unloading gives all of Laya's memory back: its own process, or MLX.
    gpu = (DeviceType.CUDA, DeviceType.XPU, DeviceType.MLX)
    return "gpu" if detected_device() in gpu else "cpu"


def device_chosen() -> bool:
    """Whether a device is stored or pinned; unset, Clef takes the GPU."""
    return device_locked() or _owner_setting(DEVICE_KEY) in DEVICES


def clef_device() -> str:
    """Where a llama.cpp Clef runs: the chosen device, else the GPU when there is one (CPU needs ~22 GB RAM)."""
    if device_chosen():
        return get_device()
    return "gpu" if gpu_available() else "cpu"


def get_backend() -> str:
    stored = _owner_setting(BACKEND_KEY)
    return stored if stored in BACKENDS else "auto"


def _valid_ctx(value: Any) -> bool:
    low, high = NATIVE_CTX_RANGE
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def get_native_ctx() -> int:
    stored = _owner_setting(NATIVE_CTX_KEY)
    return stored if _valid_ctx(stored) else DEFAULT_NATIVE_CTX


def _normalized(values: list[str]) -> list[str]:
    return [m for m in INPUT_MODALITIES if m == "text" or m in values]


def connection_input_modalities(name: str) -> list[str]:
    stored = _owner_setting(CONNECTION_MODALITIES_KEY)
    if not isinstance(stored, dict) or stored.get("name") != name:
        return ["text"]
    declared = stored.get("input_modalities")
    return _normalized(declared) if isinstance(declared, list) else ["text"]


def _validated_modalities(values: Any) -> list[str]:
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError("input_modalities must be a list of modality names.")
    if unknown := sorted(set(values) - set(INPUT_MODALITIES)):
        raise ValueError(
            f"Unknown Decision API input modality: {', '.join(unknown)}. "
            f"Supported: {', '.join(INPUT_MODALITIES)}."
        )
    if "text" not in values:
        raise ValueError('input_modalities must include "text".')
    return _normalized(values)


def validate(
    *,
    enabled: bool | None = None,
    model: str | None = None,
    device: str | None = None,
    backend: str | None = None,
    native_ctx: int | None = None,
    input_modalities: list[str] | None = None,
) -> dict[str, Any]:
    from core.systemone.catalog import (
        CHECKPOINTS,
        CLEF_NEEDS_GPU_SETTING,
        clef_unsupported_reason,
        decision_connections,
        default_checkpoint,
        fine_tune,
        parse_connection,
        resolve,
    )

    values: dict[str, Any] = {}
    if enabled is not None:
        if enabled_locked():
            raise ValueError(f"The Decision API is turned off by {ENV_DISABLE}.")
        values[ENABLED_KEY] = bool(enabled)
    if model is not None:
        if model_locked():
            raise ValueError(f"The Decision API model is set by {ENV_MODEL}.")
        connection = parse_connection(model)
        tuned = None if model in CHECKPOINTS else fine_tune(model)
        if tuned is not None:
            # Stored under the prefix for the folder's layout, whichever one the caller used.
            model = tuned.name
        if (
            model not in CHECKPOINTS
            and tuned is None
            and not (
                connection
                and any(
                    row["id"] == connection.provider_id and connection.model in models
                    for row, models in decision_connections()
                )
            )
        ):
            raise ValueError(f"Unknown Decision API model: {model}")
        values[MODEL_KEY] = model
    if device is not None:
        if device_locked():
            raise ValueError(f"The Decision API device is set by {ENV_DEVICE}.")
        if device not in DEVICES:
            raise ValueError("Device must be cpu or gpu.")
        values[DEVICE_KEY] = device
    if backend is not None:
        if backend not in BACKENDS:
            raise ValueError("Runtime must be auto, llama.cpp, mlx or pytorch.")
        values[BACKEND_KEY] = backend
    if native_ctx is not None:
        if not _valid_ctx(native_ctx):
            low, high = NATIVE_CTX_RANGE
            raise ValueError(f"The llama.cpp context must be {low} to {high} tokens.")
        values[NATIVE_CTX_KEY] = native_ctx
    serving = enabled if enabled is not None else model is not None and get_enabled()
    name = get_model() if model is None else model
    if input_modalities is not None:
        declared = _validated_modalities(input_modalities)
        if parse_connection(name) is None:
            raise ValueError(
                "Input modalities are declared only for a Decision API connection; "
                "a built-in model's are read from the checkpoint."
            )
        values[CONNECTION_MODALITIES_KEY] = {"name": name, "input_modalities": declared}
    elif model is not None and parse_connection(name) is None:
        values[CONNECTION_MODALITIES_KEY] = {}
    local = parse_connection(name) is None and not llama_cpp_only(name)
    if serving and local and (reason := runtime_unavailable_reason()):
        raise ValueError(reason)
    # PyTorch Clef has no CPU path, so it is refused with a CPU device, sent now or saved before.
    active = enabled if enabled is not None else get_enabled()
    chooses = any(value is not None for value in (enabled, model, device, backend))
    if active and local and chooses:
        from core.systemone.laya_runtime import native_ready

        # A model pinned by path is known only to default_checkpoint().
        chosen = default_checkpoint() if model is None else resolve(name)
        if (
            getattr(chosen, "layout", None) == "clef"
            # A d1 fine-tune is a Clef layout only MLX serves, so no PyTorch device rule applies.
            and chosen.backend == "pytorch"
            and (backend or get_backend()) in ("auto", "pytorch")
            and (device or (get_device() if device_chosen() else "gpu")) != "gpu"
            and clef_unsupported_reason(wait = False) is None
            and not native_ready(chosen, backend)
        ):
            raise ValueError(CLEF_NEEDS_GPU_SETTING)
    return values


def save(values: dict[str, Any]) -> None:
    from storage.studio_db import upsert_app_settings
    if values:
        upsert_app_settings(values)


def gpu_available() -> bool:
    try:
        from utils.hardware.hardware import DeviceType, get_device as detected_device
        if detected_device() in (DeviceType.CUDA, DeviceType.XPU, DeviceType.MLX):
            return True
    except Exception:
        pass
    if runtime_unavailable_reason() is None:
        return False
    return _llama_cpp_has_gpu()


_LLAMA_GPU_CACHE: list = []  # [(monotonic time, (binary, mtime), answer)]
_LLAMA_GPU_REFRESH = threading.Lock()


def _llama_cpp_has_gpu() -> bool:
    """Asks llama-server for its GPUs without torch; past 60 s, answers from cache and re-probes in the background."""
    try:
        from core.systemone.native_worker import resolve_binary

        binary = resolve_binary()
        if not binary:
            return False
        key = (binary, os.stat(binary).st_mtime_ns)
        if _LLAMA_GPU_CACHE and _LLAMA_GPU_CACHE[0][1] == key:
            checked, _, answer = _LLAMA_GPU_CACHE[0]
            if time.monotonic() - checked >= 60 and _LLAMA_GPU_REFRESH.acquire(blocking = False):
                threading.Thread(target = _refresh_llama_gpu, args = (binary, key), daemon = True).start()
            return answer
        return _probe_llama_gpu(binary, key)
    except Exception:
        return False


def _probe_llama_gpu(binary: str, key: tuple) -> bool:
    from core.inference.llama_cpp import LlamaCppBackend

    # The binary's own devices: a CPU-only build exposes none even with a GPU present.
    answer = bool(
        LlamaCppBackend._enumerated_gpu_devices(
            binary, LlamaCppBackend._llama_server_env_for_binary(binary)
        )
    )
    _LLAMA_GPU_CACHE[:] = [(time.monotonic(), key, answer)]
    return answer


def _refresh_llama_gpu(binary: str, key: tuple) -> None:
    try:
        _probe_llama_gpu(binary, key)
    except Exception:
        pass
    finally:
        _LLAMA_GPU_REFRESH.release()
