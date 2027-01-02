# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RTX 50 with driver 615 or newer rebuilds the GPU code of PyTorch's CUDA 13.0 build at first use. A child does it while the model downloads."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Callable, Optional

from . import diffusion_vae_prebuild as prebuild
from .rocm_bf16 import is_rocm_torch

ENV = "UNSLOTH_DIFFUSION_DRIVER_CACHE"
# CUDA version of driver 615; drivers of CUDA 13.2 (595) run the code as it ships.
_MIN_DRIVER_CUDA = 13040
_MARKER_DIR = "unsloth_torch_ops"
_OPS_VERSION = 1


def _cache_root() -> str:
    return (os.environ.get("CUDA_CACHE_PATH") or "").strip()


def _driver_cuda() -> int:
    """13040 = CUDA 13.4. PyTorch itself has no question for it any more."""
    from .diffusion_probe_cache import _driver_identity

    found = re.match(r"cuda(\d+)", _driver_identity(False) or "")
    return int(found.group(1)) if found else 0


def needed(index: int) -> bool:
    if (os.environ.get(ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not _cache_root() or (os.environ.get("CUDA_CACHE_DISABLE") or "").strip() == "1":
        return False
    import torch

    if is_rocm_torch(torch) or not torch.cuda.is_available() or torch.version.cuda != "13.0":
        return False
    return _driver_cuda() >= _MIN_DRIVER_CUDA and torch.cuda.get_device_capability(index)[0] == 12


def _marker(index: int) -> Optional[str]:
    """Inside the driver's cache folder, so that clearing one clears both."""
    import hashlib

    import torch

    from .diffusion_probe_cache import _driver_identity

    driver = _driver_identity(False)
    if driver is None:
        return None
    capability = torch.cuda.get_device_capability(index)
    key = repr((_OPS_VERSION, str(torch.__version__), driver, capability))
    name = hashlib.sha256(key.encode()).hexdigest()[:32]
    return os.path.join(_cache_root(), _MARKER_DIR, name + ".done")


def build_beside_download(
    index: int,
    downloading: Callable[[], Optional[bool]],
    logger: Any = None,
) -> Optional[Callable[[], bool]]:
    """Returns "still to come or running", or None when this card needs nothing."""
    try:
        if not prebuild.enabled() or not needed(index):
            return None
    except Exception as exc:  # noqa: BLE001 - a prebuild, never a failed load
        if logger is not None:
            logger.info("diffusion.driver_cache: skipped (%r)", exc)
        return None
    stop = threading.Event()

    def run() -> None:
        try:
            began = time.monotonic()
            while not (now := downloading()):
                late = time.monotonic() - began > prebuild._DOWNLOAD_START_S
                if now is False or late or stop.wait(0.5):
                    return
            marker = _marker(index)
            if marker is None or os.path.exists(marker):
                return
            t0 = time.perf_counter()
            job = {"name": "PyTorch", "device": int(index), "owner": "download", "marker": marker}
            with prebuild._STARTING:
                if stop.is_set() or not prebuild._spawn(
                    job, None, target = (__name__, "_child_entry")
                ):
                    return
            while prebuild._running("download"):
                if stop.wait(0.25) or downloading() is False:
                    prebuild.cancel_all("download")
                    return
            if logger is not None and os.path.exists(marker):
                logger.info(
                    "diffusion.driver_cache: PyTorch's GPU code ready in %.1f s beside the download",
                    time.perf_counter() - t0,
                )
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.debug("diffusion.driver_cache: nothing built beside the download: %r", exc)
        finally:
            with prebuild._LIVE_LOCK:
                if stop in prebuild._WAITING:
                    prebuild._WAITING.remove(stop)

    with prebuild._LIVE_LOCK:
        prebuild._WAITING.append(stop)
    thread = threading.Thread(target = run, name = "unsloth-driver-cache-beside-download", daemon = True)
    thread.start()
    return thread.is_alive


def _operations(torch: Any, device: str) -> list:
    """One small call for each group of GPU code that an image model's first picture touches."""
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    g = torch.Generator(device).manual_seed(0)
    half = torch.bfloat16
    x = torch.zeros(64, 64, device = device)
    h = x.to(half)
    n = torch.arange(64, device = device)
    m = x > 0
    im = torch.zeros(1, 4, 16, 16, device = device)
    kernel = torch.zeros(4, 4, 3, 3, device = device)
    q = torch.zeros(1, 4, 64, 16, device = device, dtype = half)

    def attention(backend: Any, mask: Any = None) -> Any:
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, q, q, attn_mask = mask)

    def set_rows() -> None:
        y = x.clone()
        y[n[:4]] = 1.0
        y[m] = 0.0
        y.scatter_(0, n[None], x)

    return [
        lambda: torch.randn(64, 64, device = device, generator = g),
        lambda: torch.randn(64, 64, device = device, generator = g, dtype = half),
        lambda: torch.randint(0, 9, (64,), device = device, generator = g),
        lambda: x @ x,
        lambda: h @ h,
        lambda: torch.bmm(h[None], h[None]),
        lambda: F.linear(h, h, h[0]),
        lambda: x.to(torch.float16),
        lambda: x.to(torch.int8),
        lambda: x.to(torch.int8).to(half),
        lambda: im.clamp(0, 1).mul(255).round().to(torch.uint8),
        lambda: x + 1,
        lambda: h * 1.5 + h,
        lambda: x / (x + 1),
        lambda: -x,
        lambda: n * 2 + 1,
        lambda: n // 3,
        lambda: m & m,
        lambda: ~m,
        lambda: torch.where(m, x, x + 1),
        lambda: x.masked_fill(m, 1.0),
        lambda: torch.cat([x, x], 1),
        lambda: torch.stack([h, h]),
        lambda: x[n[:4]],
        lambda: x[m],
        lambda: x.gather(0, n[None]),
        lambda: x.index_select(0, n[:4]),
        set_rows,
        lambda: x.sum(),
        lambda: m.sum(),
        lambda: n.cumsum(0),
        lambda: x.mean(0),
        lambda: h.mean(-1, keepdim = True),
        lambda: x.amax(0),
        lambda: x.aminmax(),
        lambda: n.max(),
        lambda: x.norm(),
        lambda: x.std(),
        lambda: m.any(),
        lambda: m.all(),
        lambda: m.nonzero(),
        lambda: x.isfinite().all(),
        lambda: x.cumsum(0),
        lambda: x.sort(0),
        lambda: x.topk(3),
        lambda: x.argmax(-1),
        lambda: h.softmax(-1),
        lambda: F.silu(h),
        lambda: F.gelu(h),
        lambda: F.gelu(h, approximate = "tanh"),
        lambda: F.relu(x),
        lambda: h.sigmoid(),
        lambda: h.tanh(),
        lambda: x.exp(),
        lambda: (x + 1).log(),
        lambda: x.cos() + x.sin(),
        lambda: x.pow(3),
        lambda: torch.pow(10000.0, x),
        lambda: (x + 1).rsqrt(),
        lambda: (x + 1).sqrt(),
        lambda: (x + 1).reciprocal(),
        lambda: x.clamp(-1, 1),
        lambda: x.round(),
        lambda: torch.addcmul(x, x, x),
        lambda: torch.lerp(x, x, 0.5),
        lambda: torch.polar(x, x),
        lambda: torch.outer(x[0], x[0]),
        lambda: F.layer_norm(h, (64,)),
        lambda: F.rms_norm(h, (64,)),
        lambda: F.group_norm(im, 2),
        lambda: F.group_norm(im.to(half), 2),
        lambda: F.conv2d(im, kernel),
        lambda: F.conv2d(im.to(half), kernel.to(half)),
        lambda: F.interpolate(im, scale_factor = 2),
        lambda: F.interpolate(im, scale_factor = 2, mode = "bilinear"),
        lambda: F.pad(im, (1, 1, 1, 1), mode = "reflect"),
        lambda: F.pad(im, (1, 1, 1, 1)),
        lambda: F.embedding(n[:4], x),
        lambda: F.dropout(x, 0.5),
        lambda: x.roll(1, 0),
        lambda: x.tril(),
        lambda: torch.allclose(x, x),
        lambda: attention(SDPBackend.CUDNN_ATTENTION),
        lambda: attention(SDPBackend.FLASH_ATTENTION),
        lambda: attention(SDPBackend.EFFICIENT_ATTENTION),
        lambda: attention(SDPBackend.EFFICIENT_ATTENTION, m[:, :]),
        lambda: attention(SDPBackend.MATH),
    ]


def _child_entry(job: dict) -> None:
    import torch

    torch.cuda.set_device(job["device"])
    with torch.inference_mode():
        for operation in _operations(torch, f"cuda:{job['device']}"):
            try:
                operation()
            except Exception:  # noqa: BLE001 - one operation less is built ahead
                pass
    torch.cuda.synchronize()
    os.makedirs(os.path.dirname(job["marker"]), exist_ok = True)
    with open(job["marker"], "w", encoding = "utf-8") as f:
        f.write(str(torch.__version__) + "\n")
