# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Persistent sd-server; ready on 200 from GET /v1/models (not capabilities, which can block);
routes POST /sdcpp/v1/img_gen and POST /sdcpp/v1/vid_gen; import-light, no torch/diffusers/PIL"""

from __future__ import annotations

import atexit
import base64
import logging
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

import httpx

from core.inference.sd_cpp_args import SdCppModelFiles, build_sd_cpp_server_command
from core.inference.sd_cpp_engine import (
    NATIVE_GENERATION_TIMEOUT_S,
    SdCppCancelled,
    _diagnostic_tail,
    _sd_cpp_command_for_log,
    _sd_cpp_command_summary,
    _verbose_native_logs,
    binary_accelerator,
    iter_sd_cpp_records,
    runtime_env,
)
from core.inference.sd_cpp_lora_copies import KeptLoraCopies
from utils.native_path_leases import child_env_without_native_path_secret
from utils.process_lifetime import (
    adopt_pid,
    child_popen_kwargs,
    forget_pid,
    is_process_shutting_down,
)
from utils.subprocess_compat import windows_hidden_subprocess_kwargs

logger = logging.getLogger(__name__)

# "server gone / connection refused": not-ready while polling, fatal mid-request.
_TRANSPORT_ERRORS = (
    httpx.ConnectError,
    httpx.ReadError,
    httpx.RemoteProtocolError,
    httpx.WriteError,
)

# Port binds only after the model loads; the capabilities endpoint can block.
_READY_PATH = "/v1/models"
_IMG_GEN_PATH = "/sdcpp/v1/img_gen"
_VID_GEN_PATH = "/sdcpp/v1/vid_gen"
_JOBS_PATH = "/sdcpp/v1/jobs"
_CAPABILITIES_PATH = "/sdcpp/v1/capabilities"

# Compute-buffer lines excluded: they vary per generation, params stay until exit.
_TOTAL_PARAMS_VRAM_RE = re.compile(
    r"total params memory size\s*=\s*[0-9.]+\s*MB\s*\(\s*VRAM\s+([0-9]+(?:\.[0-9]+)?)\s*MB\b",
    re.IGNORECASE,
)

# sd.cpp auto-fit device line "[I]  CUDA0  <card>  free N MiB, budget M MiB"; the RAM "params budget" line won't match.
_AUTO_FIT_DEVICE_FREE_RE = re.compile(
    r"^\[I\]\s+(\S+)\s.*\bfree\s+([0-9]+)\s*MiB,\s*budget\s+[0-9]+\s*MiB\b"
)

# Its line per module: "[I]  DiT  params N MiB, compute reserve M MiB -> compute MTL0, params MTL0" (or cpu, disk).
_AUTO_FIT_MODULE_RE = re.compile(r"-> compute (\S+), params (\S+)")

# Short of RAM, a CPU decode drops the model first; the next request reads it from disk again.
_MODEL_DROPPED_RE = re.compile(r"\breleased \S+ MB of idle weights from RAM before VAE decoding\b")

_TERMINAL_OK = "completed"
_TERMINAL_FAIL = "failed"
_TERMINAL_CANCELLED = "cancelled"

# Grace for the best-effort native cancel; uncapped, a lost cancel holds the generate lock.
_CANCEL_GRACE_S = 5.0


# Floor between a log line and the next poll; caps log-driven polling at 50/s.
_LOG_WAKE_FLOOR_S = 0.02


class _LogPacedWait:
    """Sleeps ``interval`` between polls; a server log line cuts it short and starts polls at ``floor``,
    doubling back to ``interval``. sd-server logs just before a status flip or port bind, not at it.
    HTTP status stays the only source of truth."""

    def __init__(
        self,
        wake: Optional[threading.Event],
        interval: float,
        floor: float = _LOG_WAKE_FLOOR_S,
    ) -> None:
        self._wake = wake
        self._interval = max(0.0, float(interval))
        self._floor = max(0.0, min(float(floor), self._interval))
        self._follow: Optional[float] = None
        if wake is not None:
            wake.clear()

    def wait(self) -> None:
        if self._wake is None or self._floor <= 0.0:
            time.sleep(self._interval)
            return
        if self._follow is None:
            woke = self._wake.wait(self._interval)
        else:
            woke = self._wake.wait(self._follow)
        if woke:
            self._wake.clear()
            time.sleep(self._floor)
            self._wake.clear()
            self._follow = self._floor
            return
        if self._follow is not None:
            nxt = self._follow * 2.0
            self._follow = nxt if nxt < self._interval else None


def _socket_owner_is_always_named() -> bool:
    """Windows names every socket's owner: an unnamed one there is a psutil quirk (#15022)."""
    return sys.platform == "win32"


def _has_ancestor(
    pid: int,
    ancestor_pid: int,
    *,
    max_depth: int = 8,
) -> bool:
    """Walks ancestors, since the listener may be a wrapper or shell child of our spawned process."""
    try:
        import psutil
        proc = psutil.Process(pid)
        for _ in range(max_depth):
            proc = proc.parent()
            if proc is None:
                return False
            if proc.pid == ancestor_pid:
                return True
    except Exception:  # noqa: BLE001 -- gone / no permission: treat as unknown
        return False
    return False


class SdCppServerUnsupported(RuntimeError):
    """The sd-server has no route / mode for this job kind; nothing ran, so the caller can fall back to sd-cli."""


class SdCppLatentFormatError(RuntimeError):
    """A completed ``output_latent`` job whose latents this client cannot use; the render can be redone as PNG."""


def _route_unsupported(status_code: int, text: str, kind: str) -> bool:
    # 404: no route in this build; 400 "does not support": the loaded model lacks the mode (runtime.cpp).
    if status_code == 404:
        return True
    return status_code == 400 and f"does not support {kind}" in (text or "")


class SdCppServer:
    """A resident ``sd-server`` subprocess plus the HTTP client that drives it."""

    def __init__(
        self,
        binary: str,
        *,
        host: str = "127.0.0.1",
    ) -> None:
        self.binary = binary
        self.host = host
        self.port: Optional[int] = None
        self._process: Optional[subprocess.Popen] = None
        self._resident_params_vram_gb: Optional[float] = None
        self._planned_free_vram_mib: dict[str, int] = {}
        self._weights_on_device: Optional[bool] = None
        self.model_dropped = False  # by the last request, for its decode
        # Bounded tail buffer shared by the drain thread (appends) and readers (diagnostics).
        self._tail: deque[str] = deque(maxlen = 200)
        self._lines_seen = 0
        self._stdout_thread: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.Lock()
        # Set lock-free by stop() so a blocking start()/readiness wait bails promptly.
        self._abort = threading.Event()
        # Set during a generation so the stdout drain feeds the step-progress callback.
        self._step_listener: Optional[Callable[[str], None]] = None
        # Set by the stdout drain on every line (and at EOF) so readiness / job polls run sooner.
        self._log_wake = threading.Event()
        # trust_env=False: loopback-only client must not route through HTTP(S)_PROXY.
        self._client = httpx.Client(timeout = 30.0, trust_env = False)
        self._scratch_dir: Optional[str] = None
        self.lora_copies = KeptLoraCopies()
        self._vid_gen_features: Optional[dict] = None
        self._img_gen_features: dict = {}
        self._vid_gen_output_formats: tuple[str, ...] = ()
        self._vid_gen_defaults: dict = {}
        self._stopped = False
        # This client ended a healthy process to stop a job: the backend may start it again.
        self.ended_for_job = False
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def lora_dir(self) -> Optional[str]:
        """Server rescans this dir per request; refer staged files via lora, not prompt tags."""
        return self._scratch_dir

    def vid_gen_accepts(self, features: tuple[str, ...]) -> bool:
        """Read once per server, idle only (capabilities can block behind a job); older builds get False."""
        if not features:
            return True
        caps = self._vid_gen_capabilities()
        if caps is None:
            return False
        return all(caps[0].get(key) is True for key in features)

    def img_gen_accepts(self, features: tuple[str, ...]) -> bool:
        """``vid_gen_accepts`` for img_gen features (same once-per-server read); older builds get False."""
        if not features:
            return True
        if self._vid_gen_capabilities() is None:
            return False
        return all(self._img_gen_features.get(key) is True for key in features)

    def vid_gen_output_formats(self) -> tuple[str, ...]:
        """The vid_gen ``output_format`` values this server writes (same once-per-server read); () when unknown."""
        caps = self._vid_gen_capabilities()
        return () if caps is None else caps[1]

    def vid_gen_defaults(self) -> dict:
        """The vid_gen request fields this server lists with their defaults (same read); {} when unknown."""
        return {} if self._vid_gen_capabilities() is None else self._vid_gen_defaults

    def _vid_gen_capabilities(self) -> Optional[tuple[dict, tuple[str, ...]]]:
        """(vid_gen features, vid_gen output formats), read once; None when the read failed (retried next call)."""
        if self._vid_gen_features is None:
            try:
                resp = self._client.get(f"{self.base_url}{_CAPABILITIES_PATH}", timeout = 10.0)
                data = resp.json() if resp.status_code == 200 else {}
            except (*_TRANSPORT_ERRORS, httpx.TimeoutException, ValueError):
                return None
            data = data if isinstance(data, dict) else {}
            modes = data.get("features_by_mode")
            caps = modes.get("vid_gen") if isinstance(modes, dict) else None
            img_caps = modes.get("img_gen") if isinstance(modes, dict) else None
            self._img_gen_features = img_caps if isinstance(img_caps, dict) else {}
            formats = data.get("output_formats_by_mode")
            formats = formats.get("vid_gen") if isinstance(formats, dict) else None
            defaults = data.get("defaults_by_mode")
            defaults = defaults.get("vid_gen") if isinstance(defaults, dict) else None
            self._vid_gen_defaults = defaults if isinstance(defaults, dict) else {}
            self._vid_gen_features = caps if isinstance(caps, dict) else {}
            self._vid_gen_output_formats = tuple(
                f for f in (formats if isinstance(formats, list) else ()) if isinstance(f, str)
            )
        return self._vid_gen_features, self._vid_gen_output_formats

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @staticmethod
    def _find_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def start(
        self,
        files: SdCppModelFiles,
        *,
        vae_format: Optional[str] = None,
        offload: Optional[list[str]] = None,
        native_speed: Optional[str] = None,
        threads: Optional[int] = None,
        env: Optional[dict[str, str]] = None,
        startup_timeout: float = 600.0,
        extra_args: Optional[list[str]] = None,
        rng: Optional[str] = None,
        metal_vae_conv_direct: bool = False,
    ) -> None:
        """Spawns the server and blocks until ready under the lifecycle lock; extra_args go last so they win, which pins the CPU-backend restart off the GPU."""
        with self._lifecycle_lock:
            # A stop() that raced in before the lock already closed the client; do not leak a process.
            if self._stopped or self._abort.is_set():
                raise SdCppCancelled("sd-server start was cancelled before launch.")
            self._abort.clear()
            port = self._find_free_port()
            # empty scratch dir for sd-server's LoRA/upscaler/embeddings scans (errors if missing)
            self._scratch_dir = tempfile.mkdtemp(prefix = "sdcpp_dirs_")
            cmd = build_sd_cpp_server_command(
                self.binary,
                files,
                host = self.host,
                port = port,
                vae_format = vae_format,
                offload = list(offload or []),
                native_speed = native_speed,
                threads = threads,
                scratch_dir = self._scratch_dir,
                verbose = True,  # sd-server prints the per-step sampling lines we parse
                extra_args = list(extra_args or []),
                accelerator = binary_accelerator(self.binary),
                rng = rng,
                metal_vae_conv_direct = metal_vae_conv_direct,
            )
            run_env = runtime_env(self.binary, child_env_without_native_path_secret())
            if files.clip_l:
                # FLUX.1 CLIP-L leaves a null encoder param; sd.cpp's LoRA cond-cache check segfaults on it.
                run_env.setdefault("SD_COND_CACHE_STRICT", "1")
            if env:
                run_env.update(env)
            if _verbose_native_logs():
                logger.info("starting sd-server: %s", " ".join(_sd_cpp_command_for_log(cmd)))
            else:
                logger.info(
                    "starting sd-server: %s",
                    _sd_cpp_command_summary(cmd, default_mode = "server"),
                )
            # Clear in place; reassigning [] would drop the maxlen bound and grow unbounded.
            self._tail.clear()
            self._resident_params_vram_gb = None
            self._planned_free_vram_mib = {}
            self._weights_on_device = None
            self.model_dropped = False
            self._spawn_error: Optional[Exception] = None
            spawned = threading.Event()

            # Spawn in the drain thread: PR_SET_PDEATHSIG is bound to the creating thread on Linux.
            def _own_process() -> None:
                # Nothing in _graceful_shutdown unloads this engine, so gate every spawn on shutdown.
                if is_process_shutting_down():
                    self._spawn_error = RuntimeError(
                        "Unsloth is shutting down; not starting sd-server"
                    )
                    spawned.set()
                    return
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout = subprocess.PIPE,
                        stderr = subprocess.STDOUT,
                        text = True,
                        encoding = "utf-8",
                        errors = "replace",
                        env = run_env,
                        **windows_hidden_subprocess_kwargs(),
                        **child_popen_kwargs(),
                    )
                except Exception as exc:  # noqa: BLE001 -- surface the spawn failure to start()
                    self._spawn_error = exc
                    spawned.set()
                    return
                self._process = proc
                self.port = port
                adopt_pid(proc.pid)  # so a global shutdown sweep also reaps it
                # Recheck after recording: covers the window between the gate and adopt_pid.
                if is_process_shutting_down():
                    logger.info("shutdown began during the spawn; killing the new sd-server")
                    try:
                        proc.kill()
                        proc.wait(timeout = 5)
                    except Exception:  # noqa: BLE001 - the reap is best-effort
                        pass
                    # Keep the record if kill/wait raised: it is the last thing that could reap the child.
                    if proc.poll() is not None:
                        forget_pid(proc.pid)
                    else:
                        logger.warning(
                            "sd-server pid %s survived the shutdown kill; leaving it adopted",
                            proc.pid,
                        )
                    self._process = None
                    self._spawn_error = RuntimeError(
                        "Unsloth is shutting down; not starting sd-server"
                    )
                    spawned.set()
                    return
                spawned.set()
                self._drain_stdout(proc)
                try:
                    proc.wait(timeout = 5)
                except Exception:  # noqa: BLE001
                    pass
                # Nobody stops a server that exited by itself.
                self.lora_copies.close()

            self._stdout_thread = threading.Thread(
                target = _own_process, daemon = True, name = "sd-server-owner"
            )
            self._stdout_thread.start()
            spawned.wait()
            if self._spawn_error is not None:
                self._dispose()
                raise RuntimeError(f"failed to spawn sd-server: {self._spawn_error}")
            if not self._wait_ready(startup_timeout):
                tail = _diagnostic_tail(self._tail, keep = 30)
                aborted = self._abort.is_set()
                self._kill_locked()
                self._dispose()
                if aborted:
                    raise SdCppCancelled("sd-server startup was cancelled.")
                raise RuntimeError("sd-server failed to become ready. Last output:\n" + tail[:2000])

    def _wait_ready(
        self,
        timeout: float,
        interval: float = 0.5,
    ) -> bool:
        """A 200 is a true ready signal: upstream binds the port only after the model has loaded."""
        deadline = time.monotonic() + timeout
        url = f"{self.base_url}{_READY_PATH}"
        pacer = _LogPacedWait(getattr(self, "_log_wake", None), interval)
        while time.monotonic() < deadline:
            # stop() sets _abort so the wait bails early instead of holding the load for startup_timeout.
            if self._abort.is_set():
                logger.info("sd-server startup aborted before ready")
                return False
            if not self.is_alive():
                code = None if self._process is None else self._process.returncode
                logger.error("sd-server exited early during load (code %s)", code)
                return False
            try:
                # Connection: close keeps a probe answered by a squatter out of the generation pool.
                resp = self._client.get(url, headers = {"Connection": "close"}, timeout = 2.0)
                if resp.status_code == 200 and self._port_is_ours():
                    return True
            except (*_TRANSPORT_ERRORS, httpx.TimeoutException):
                pass
            pacer.wait()
        logger.error("sd-server readiness timed out after %ss", timeout)
        return False

    def _port_is_ours(self) -> bool:
        """Best-effort: fails only when the port listener is definitely another pid, since another local server can answer /v1/models 200; unknown passes."""
        proc = self._process
        if proc is None or proc.pid is None:
            return True
        # A child that already exited cannot be the server that answered.
        poll = getattr(proc, "poll", None)
        if callable(poll) and poll() is not None:
            return False
        try:
            import psutil
        except Exception:  # noqa: BLE001 -- optional dependency
            return True
        windows = _socket_owner_is_always_named()

        def _listens(conn) -> bool:
            laddr = getattr(conn, "laddr", None)
            if not laddr or getattr(laddr, "port", None) != self.port:
                return False
            if conn.status == psutil.CONN_LISTEN:
                return True
            # psutil maps a TCP state it cannot decode to NONE, seen on live Windows listeners (#15022).
            return (
                windows
                and conn.status == getattr(psutil, "CONN_NONE", "NONE")
                and not getattr(conn, "raddr", None)
                and getattr(conn, "type", socket.SOCK_STREAM) == socket.SOCK_STREAM
            )

        # Another user's socket shows no pid on Linux/macOS: our readable tree not listening = foreign.
        tree_says_foreign = False
        try:
            if not isinstance(proc, subprocess.Popen):
                raise TypeError("not a child we spawned")
            root = psutil.Process(proc.pid)
            tree = [root, *root.children(recursive = True)]
            readable = True
            for member in tree:
                try:
                    read = getattr(member, "net_connections", None) or member.connections
                    if any(_listens(conn) for conn in read(kind = "inet")):
                        return True
                except psutil.NoSuchProcess:
                    continue
                except Exception:  # noqa: BLE001 -- access denied / platform quirk
                    readable = False
            tree_says_foreign = readable and not windows
        except Exception as exc:  # noqa: BLE001 -- platform quirk: fall back below
            if isinstance(exc, getattr(psutil, "NoSuchProcess", ())):
                return False
        try:
            for conn in psutil.net_connections(kind = "inet"):
                if not _listens(conn):
                    continue
                owner = conn.pid
                # pid 0 is the System Idle Process on Windows: psutil's other "unknown owner".
                if owner is None or (windows and owner == 0):
                    continue  # not visible to us; do not punish a healthy start
                if owner == proc.pid or _has_ancestor(owner, proc.pid):
                    return True
                logger.error(
                    "sd-server readiness port %s is held by pid %s, not our child %s; "
                    "refusing to use it",
                    self.port,
                    owner,
                    proc.pid,
                )
                return False
        except Exception as exc:  # noqa: BLE001 -- permissions / platform quirks
            logger.debug("sd-server port ownership check unavailable: %s", exc)
        if tree_says_foreign:
            logger.error(
                "sd-server readiness port %s answered but our child %s is not listening on it; "
                "refusing to use it",
                self.port,
                proc.pid,
            )
            return False
        return True

    def _drain_stdout(self, proc: subprocess.Popen) -> None:
        """Drains stdout (no deadlock); keeps a tail, feeds each line to the step callback."""
        try:
            assert proc.stdout is not None
            # By record: the engine ends a progress text without a line break, so a line read gets it one step late.
            for raw in iter_sd_cpp_records(proc.stdout):
                line = raw.rstrip()
                if not line:
                    continue
                self._tail.append(line)
                self._lines_seen += 1
                match = _TOTAL_PARAMS_VRAM_RE.search(line)
                if match is not None:
                    value = float(match.group(1)) / 1024.0
                    if value > 0:
                        self._resident_params_vram_gb = value
                match = _AUTO_FIT_DEVICE_FREE_RE.search(line)
                if match is not None:
                    self._planned_free_vram_mib[match.group(1)] = int(match.group(2))
                match = _AUTO_FIT_MODULE_RE.search(line)
                if match is not None:
                    same = match.group(1) == match.group(2)
                    self._weights_on_device = same and self._weights_on_device is not False
                if _MODEL_DROPPED_RE.search(line) is not None:
                    self.model_dropped = True
                logger.debug("[sd-server] %s", line)
                cb = self._step_listener
                if cb is not None:
                    try:
                        cb(line)
                    except Exception:  # noqa: BLE001 -- a progress callback must never break drain
                        pass
                # After the callback, so a woken poll never outruns this line's progress event.
                self._wake_pollers()
        except Exception:  # noqa: BLE001 -- drain thread must never raise (pipe closed at teardown)
            pass
        self._wake_pollers()

    def _wake_pollers(self) -> None:
        wake = getattr(self, "_log_wake", None)
        if wake is not None:
            wake.set()

    @property
    def planned_free_vram_mib(self) -> dict[str, int]:
        """Free VRAM per device (``{"CUDA0": 6666}``) from sd.cpp's startup auto-fit plan; empty without one."""
        return dict(self._planned_free_vram_mib)

    @property
    def weights_on_device(self) -> Optional[bool]:
        """Whether that plan keeps every module's weights on the device that computes it; None without a plan."""
        return self._weights_on_device

    def reclaimable_params_vram_gb(
        self, physical_gpu_id: Optional[int]
    ) -> Optional[dict[int, float]]:
        """Fails closed (None) when device attribution is missing or the process has exited."""
        process = self._process
        if physical_gpu_id is None or process is None or process.poll() is not None:
            return None
        value = self._resident_params_vram_gb
        if value is None or value <= 0:
            return None
        if self._process is not process or process.poll() is not None:
            return None
        return {int(physical_gpu_id): float(value)}

    def stop(self) -> None:
        """SIGTERM then SIGKILL, join the drain, release HTTP client and atexit; idempotent."""
        # Set abort BEFORE taking the lock so a start() readiness wait bails instead of blocking.
        self._abort.set()
        self._stopped = True
        with self._lifecycle_lock:
            self._kill_locked()
            self._dispose()

    def _dispose(self) -> None:
        """Closes httpx client; drops atexit hook (would pin reloaded instances); never reused."""
        try:
            atexit.unregister(self.stop)
        except Exception:  # noqa: BLE001
            pass
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass
        if self._scratch_dir:
            shutil.rmtree(self._scratch_dir, ignore_errors = True)
            self._scratch_dir = None
        self.lora_copies.close()

    def _kill_locked(self) -> None:
        proc = self._process
        if proc is None:
            return
        pid = proc.pid
        try:
            proc.terminate()
            proc.wait(timeout = 5)
        except subprocess.TimeoutExpired:
            logger.warning("sd-server did not exit on SIGTERM; killing")
            try:
                proc.kill()
                proc.wait(timeout = 5)
            except Exception:  # noqa: BLE001 -- best-effort teardown
                pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("error terminating sd-server: %s", exc)
        finally:
            forget_pid(pid)
            self._process = None
            self.port = None
            if self._stdout_thread is not None:
                self._stdout_thread.join(timeout = 2)
                self._stdout_thread = None

    def img_gen(
        self,
        payload: dict[str, Any],
        *,
        on_step: Optional[Callable[[str], None]] = None,
        on_preview: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        poll_interval: float = 0.4,
        submit_timeout: float = 60.0,
        total_timeout: float = NATIVE_GENERATION_TIMEOUT_S,
    ) -> list[bytes]:
        """A set cancel_event cancels the job natively and raises SdCppCancelled; on_step gets
        stdout lines, on_preview each new ``preview`` object of the job."""
        return self._run_job(
            "img_gen",
            _IMG_GEN_PATH,
            payload,
            self._decode_images,
            on_step = on_step,
            on_preview = on_preview,
            cancel_event = cancel_event,
            poll_interval = poll_interval,
            submit_timeout = submit_timeout,
            total_timeout = total_timeout,
        )

    def img_gen_latents(
        self,
        payload: dict[str, Any],
        *,
        on_step: Optional[Callable[[str], None]] = None,
        on_preview: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        poll_interval: float = 0.4,
        submit_timeout: float = 60.0,
        total_timeout: float = NATIVE_GENERATION_TIMEOUT_S,
    ) -> list[tuple[tuple[int, ...], bytes]]:
        """``img_gen`` with ``output_latent``: the server skips its VAE decode and returns each final latent as
        ``(shape, float32 bytes)``; only for a server whose capabilities list ``output_latent``."""
        return self._run_job(
            "img_gen",
            _IMG_GEN_PATH,
            {**payload, "output_latent": True},
            self._decode_latents,
            on_step = on_step,
            on_preview = on_preview,
            cancel_event = cancel_event,
            poll_interval = poll_interval,
            submit_timeout = submit_timeout,
            total_timeout = total_timeout,
        )

    def vid_gen(
        self,
        payload: dict[str, Any],
        *,
        on_step: Optional[Callable[[str], None]] = None,
        on_preview: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        poll_interval: float = 0.4,
        submit_timeout: float = 60.0,
        total_timeout: float = NATIVE_GENERATION_TIMEOUT_S,
    ) -> bytes:
        """``img_gen``'s contract for one ``vid_gen`` job, returning the container bytes (audio muxed); raises
        ``SdCppServerUnsupported`` when the server cannot do video."""
        return self._run_job(
            "vid_gen",
            _VID_GEN_PATH,
            payload,
            self._fetch_video,
            on_step = on_step,
            on_preview = on_preview,
            cancel_event = cancel_event,
            poll_interval = poll_interval,
            submit_timeout = submit_timeout,
            total_timeout = total_timeout,
        )

    def _run_job(
        self,
        kind: str,
        path: str,
        payload: dict[str, Any],
        decode: Callable[[dict[str, Any]], Any],
        *,
        on_step: Optional[Callable[[str], None]] = None,
        on_preview: Optional[Callable[[dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        poll_interval: float = 0.4,
        submit_timeout: float = 60.0,
        total_timeout: float = NATIVE_GENERATION_TIMEOUT_S,
    ) -> Any:
        """Submits and polls one async job; a cancel raises SdCppCancelled (route 409), not a 500; submit or poll failures raise RuntimeError with the log tail."""
        if self._stopped or not self.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                raise SdCppCancelled("sd-server generation was cancelled.")
            raise RuntimeError("sd-server is not running.")

        self._step_listener = on_step
        self.model_dropped = False
        preview_key: Optional[tuple] = None
        job_mark = self._lines_seen
        job_id: Optional[str] = None
        # Before submit, so a line logged while the POST is in flight already counts.
        pacer = _LogPacedWait(getattr(self, "_log_wake", None), poll_interval)
        try:
            try:
                resp = self._client.post(
                    f"{self.base_url}{path}", json = payload, timeout = submit_timeout
                )
            except (*_TRANSPORT_ERRORS, httpx.TimeoutException) as exc:
                raise RuntimeError(self._died_message(f"{kind} submit", exc)) from exc
            if resp.status_code == 429:
                raise RuntimeError("sd-server job queue is full (HTTP 429).")
            if resp.status_code not in (200, 202):
                if _route_unsupported(resp.status_code, resp.text, kind):
                    raise SdCppServerUnsupported(
                        f"this sd-server does not serve {kind} (HTTP {resp.status_code}): "
                        f"{resp.text[:300]}"
                    )
                raise RuntimeError(
                    f"sd-server {kind} submit -> {resp.status_code}: {resp.text[:500]}"
                )
            try:
                job = resp.json()
            except ValueError as exc:
                raise RuntimeError(
                    f"sd-server {kind} returned a non-JSON submit response: {exc}"
                ) from exc
            if not isinstance(job, dict):
                raise RuntimeError(
                    f"sd-server {kind} returned an unexpected submit response type: {type(job)}"
                )
            job_id = job.get("id")
            if not job_id:
                raise RuntimeError(f"sd-server {kind} returned no job id: {job}")

            deadline = time.monotonic() + total_timeout
            cancel_sent_at: Optional[float] = None
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    if cancel_sent_at is None:
                        self.cancel(job_id)
                        cancel_sent_at = time.monotonic()
                    elif time.monotonic() - cancel_sent_at > _CANCEL_GRACE_S:
                        # sd-server only looks for a cancel between steps: stop it, so the device is free with the generate lock.
                        self.ended_for_job = self.is_alive()
                        self.stop()
                        raise SdCppCancelled("sd-server generation was cancelled.")
                if not self.is_alive():
                    # Unwinding a cancel (e.g. unload killed the server): clean cancellation.
                    if cancel_event is not None and cancel_event.is_set():
                        raise SdCppCancelled("sd-server generation was cancelled.")
                    raise RuntimeError(self._died_message(f"{kind} poll", None))
                if time.monotonic() > deadline:
                    # sd-server will not interrupt an in-flight job; the backend reloads on the next generate.
                    self.cancel(job_id)
                    self.ended_for_job = self.is_alive()
                    self.stop()
                    raise RuntimeError(f"sd-server generation timed out after {total_timeout}s")
                try:
                    jr = self._client.get(f"{self.base_url}{_JOBS_PATH}/{job_id}", timeout = 10.0)
                except (*_TRANSPORT_ERRORS, httpx.TimeoutException):
                    time.sleep(poll_interval)
                    continue
                except RuntimeError as exc:
                    # A concurrent stop() closes the client, giving a plain RuntimeError, not a transport error.
                    if cancel_event is not None and cancel_event.is_set():
                        raise SdCppCancelled("sd-server generation was cancelled.") from exc
                    raise
                if jr.status_code in (404, 410):
                    raise RuntimeError(f"sd-server job {job_id} is gone (HTTP {jr.status_code}).")
                if jr.status_code != 200:
                    time.sleep(poll_interval)
                    continue
                try:
                    jd = jr.json()
                except ValueError as exc:
                    raise RuntimeError(f"sd-server job status was not JSON: {exc}") from exc
                if not isinstance(jd, dict):
                    raise RuntimeError(
                        f"sd-server job status returned an unexpected response type: {type(jd)}"
                    )
                status = jd.get("status")
                preview = jd.get("preview") if on_preview is not None else None
                if isinstance(preview, dict) and preview.get("b64_json"):
                    key = (preview.get("pass"), preview.get("step"))
                    if key != preview_key:
                        preview_key = key
                        on_preview(preview)
                if status == _TERMINAL_OK:
                    return decode(jd)
                if status == _TERMINAL_FAIL:
                    err = jd.get("error") or {}
                    message = (
                        "sd-server generation failed: "
                        f"{err.get('code', 'error')}: {err.get('message', '')}".strip()
                    )
                    # The cause is only in this job's output; an earlier job's stale OOM would mislabel it.
                    lines = list(self._tail)
                    tail = _diagnostic_tail(
                        lines[max(0, len(lines) - (self._lines_seen - job_mark)) :]
                    )
                    if tail:
                        message += "\nLast output:\n" + tail[:1500]
                    raise RuntimeError(message)
                if status == _TERMINAL_CANCELLED:
                    raise SdCppCancelled("sd-server generation was cancelled.")
                pacer.wait()
        finally:
            self._step_listener = None

    def cancel(self, job_id: str) -> None:
        """Best-effort native cancel of an in-flight job."""
        try:
            self._client.post(f"{self.base_url}{_JOBS_PATH}/{job_id}/cancel", timeout = 5.0)
        except Exception:  # noqa: BLE001 -- cancel is best-effort
            pass

    def _fetch_video(self, job: dict[str, Any]) -> bytes:
        """The finished job's container: raw bytes from ``result.media_url`` (uncompressed AVI), else base64 JSON."""
        result = job.get("result") if isinstance(job, dict) else None
        media_url = result.get("media_url") if isinstance(result, dict) else None
        if not isinstance(media_url, str) or not media_url.startswith("/sdcpp/v1/jobs/"):
            return self._decode_video(job)
        try:
            resp = self._client.get(f"{self.base_url}{media_url}", timeout = 300.0)
        except (*_TRANSPORT_ERRORS, httpx.TimeoutException) as exc:
            raise RuntimeError(f"sd-server video download failed: {exc}") from exc
        expected = result.get("media_size")
        if resp.status_code != 200 or (isinstance(expected, int) and len(resp.content) != expected):
            raise RuntimeError(
                f"sd-server video download failed (HTTP {resp.status_code}, {len(resp.content)} bytes)."
            )
        return resp.content

    @staticmethod
    def _decode_video(job: dict[str, Any]) -> bytes:
        result = job.get("result") if isinstance(job, dict) else None
        b64 = result.get("b64_json") if isinstance(result, dict) else None
        if not b64:
            raise RuntimeError("sd-server completed the job but returned no video.")
        try:
            return base64.b64decode(b64)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"sd-server returned an undecodable video: {exc}") from exc

    @staticmethod
    def _decode_images(job: dict[str, Any]) -> list[bytes]:
        # Type-check each level before indexing (guards a misbehaving/older server).
        result = job.get("result") if isinstance(job, dict) else None
        images = result.get("images") if isinstance(result, dict) else None
        items = [it for it in images if isinstance(it, dict)] if isinstance(images, list) else []
        out: list[bytes] = []
        for item in sorted(items, key = lambda d: d.get("index", 0)):
            b64 = item.get("b64_json")
            if not b64:
                continue
            try:
                out.append(base64.b64decode(b64))
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"sd-server returned an undecodable image: {exc}") from exc
        if not out:
            raise RuntimeError("sd-server completed the job but returned no images.")
        return out

    @staticmethod
    def _decode_latents(job: dict[str, Any]) -> list[tuple[tuple[int, ...], bytes]]:
        result = job.get("result") if isinstance(job, dict) else None
        images = result.get("images") if isinstance(result, dict) else None
        items = [it for it in images if isinstance(it, dict)] if isinstance(images, list) else []
        out: list[tuple[tuple[int, ...], bytes]] = []
        for item in sorted(items, key = lambda d: d.get("index", 0)):
            latent = item.get("latent")
            if not isinstance(latent, dict) or latent.get("dtype") != "float32":
                raise SdCppLatentFormatError(
                    "sd-server returned an image item without a float32 latent."
                )
            shape = latent.get("shape")
            if not isinstance(shape, list) or not all(isinstance(n, int) and n > 0 for n in shape):
                raise SdCppLatentFormatError(
                    f"sd-server returned a latent with an invalid shape: {shape!r}"
                )
            try:
                data = base64.b64decode(latent.get("b64") or "")
            except Exception as exc:  # noqa: BLE001
                raise SdCppLatentFormatError(
                    f"sd-server returned an undecodable latent: {exc}"
                ) from exc
            count = 1
            for n in shape:
                count *= n
            if len(data) != count * 4:
                raise SdCppLatentFormatError(
                    f"sd-server returned {len(data)} latent bytes for shape {shape}, expected {count * 4}."
                )
            out.append((tuple(shape), data))
        if not out:
            raise SdCppLatentFormatError("sd-server completed the job but returned no latents.")
        return out

    def _died_message(self, where: str, exc: Optional[Exception]) -> str:
        tail = _diagnostic_tail(self._tail)
        base = f"sd-server connection lost during {where}"
        if not self.is_alive():
            code = None if self._process is None else self._process.returncode
            base += f" (process exited, code {code})"
        if exc is not None:
            base += f": {exc}"
        if tail:
            base += "\nLast output:\n" + tail[:1500]
        return base
