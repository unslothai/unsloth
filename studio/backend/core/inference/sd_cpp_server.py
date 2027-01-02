# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import atexit
import base64
import functools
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

from core.inference.port_owner import listener_is_ours
from core.inference.sd_cpp_args import (
    GRAPH_CUT_MIN_BUDGET_BYTES,
    SdCppModelFiles,
    build_sd_cpp_server_command,
    explicit_vram_budget_enabled,
)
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
from core.inference.sd_cpp_log import EngineLog
from core.inference.sd_cpp_lora_copies import KeptLoraCopies
from loggers import get_logger
from utils import gpu_stop
from utils.native_path_leases import child_env_without_native_path_secret
from utils.process_lifetime import (
    adopt_pid,
    child_popen_kwargs,
    forget_pid,
    is_process_shutting_down,
)
from utils.subprocess_compat import windows_hidden_subprocess_kwargs
from utils.windows_power import full_speed_without_window

logger = get_logger(__name__)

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

# sd.cpp auto-fit device line: "[I] CUDA0 <card> free N MiB, budget M MiB".
_AUTO_FIT_DEVICE_FREE_RE = re.compile(
    r"^\[I\]\s+(\S+)\s.*\bfree\s+([0-9]+)\s*MiB,\s*budget\s+[0-9]+\s*MiB\b"
)

_ENGINE_KEEPS_MIB = 512
# Short by up to this much is the desktop and a browser: sd.cpp then plans alone, as before.
_DESKTOP_SHORT_MIB = 1200
# With the weights in RAM sd.cpp prints no plan: CUDA then counts this much of an empty card as not free (RTX 5090).
_CUDA_KEEPS_BACK_MIB = 1616
_BACKEND_RE = re.compile(r"\bInitializing backend: (CUDA\d+)\b")
_ROOM_CHANGED_MIB = 2048
_ROOM_SETTLE_S = 0.25
_ROOM_READ_S = 1.0
_ROOM_FIRST_READ_S = 30.0
_ON_CARD_RE = re.compile(
    r"\bcompute buffer size: .*\(VRAM\)|\bprepared params backend buffers \(.*, VRAM\)|\|\s*\d+/\d+ - "
)
_GRAPH_CUT_RE = re.compile(r"\busing (?:[2-9]|\d{2,}) segments\b")

_AUTO_FIT_MODULE_RE = re.compile(r"-> compute (\S+), params (\S+)")

# Short of RAM, a CPU decode drops the model first; the next request reads it from disk again.
_MODEL_DROPPED_RE = re.compile(r"\breleased \S+ MB of idle weights from RAM before VAE decoding\b")

_TERMINAL_OK = "completed"
_TERMINAL_FAIL = "failed"
_TERMINAL_CANCELLED = "cancelled"

# Grace for the best-effort native cancel; uncapped, a lost cancel holds the generate lock.
_CANCEL_GRACE_S = 5.0
_CRASH_EXIT_WAIT_S = 3.0
# Without any progress. Windows takes about a second per 8 GB to end a process.
_LOST_CLIP_LIMIT_S = 60.0
_LOST_CLIP_PAUSE_S = 0.5
_CLIP_PIECE_BYTES = 4 << 20


_LOG_WAKE_FLOOR_S = 0.02


class _LogPacedWait:
    """sd-server logs just before a status flip or port bind, so only HTTP status is the source of truth."""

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


class SdCppServerUnsupported(RuntimeError):
    """Nothing ran, so the caller can fall back to sd-cli."""


class SdCppLatentFormatError(RuntimeError):
    """The job completed but its latents are unusable here; the render can be redone as PNG."""


def _route_unsupported(status_code: int, text: str, kind: str) -> bool:
    # 404: no route in this build; 400 "does not support": the loaded model lacks the mode (runtime.cpp).
    if status_code == 404:
        return True
    return status_code == 400 and f"does not support {kind}" in (text or "")


class SdCppServer:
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
        self._cuda_devices: set[str] = set()
        self._engine_reads_mib: dict[str, int] = {}
        self.limit_to_room = True
        self.room_cap: Optional[str] = None
        self._budgets_in_use: Optional[dict[str, int]] = None
        self._room_mib: dict[str, int] = {}
        self._idle_free_mib: dict[str, int] = {}
        self.order: Optional[tuple[Any, int, int]] = None
        self._forget_orders()
        self._card_mask: Optional[str] = None
        self._room_reader: Optional[threading.Thread] = None
        self._weights_on_device: Optional[bool] = None
        self.model_dropped = False
        self._rendered = False
        self._tail: deque[str] = deque(maxlen = 200)
        self._engine_log = EngineLog("sd-server")
        self._lines_seen = 0
        self._stdout_thread: Optional[threading.Thread] = None
        self._lifecycle_lock = threading.Lock()
        # Set lock-free by stop() so a blocking start()/readiness wait bails promptly.
        self._abort = threading.Event()
        self._step_listener: Optional[Callable[[str], None]] = None
        self._log_wake = threading.Event()
        # This loopback-only client must not route through HTTP(S)_PROXY.
        self._client = httpx.Client(timeout = 30.0, trust_env = False)
        self._scratch_dir: Optional[str] = None
        self.lora_copies = KeptLoraCopies()
        self._vid_gen_features: Optional[dict] = None
        self._img_gen_features: dict = {}
        self._vid_gen_output_formats: tuple[str, ...] = ()
        self._vid_gen_defaults: dict = {}
        self._samplers: tuple[str, ...] = ()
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
        """Call only while idle: the capabilities endpoint can block behind a job."""
        if not features:
            return True
        caps = self._vid_gen_capabilities()
        if caps is None:
            return False
        return all(caps[0].get(key) is True for key in features)

    def img_gen_accepts(self, features: tuple[str, ...]) -> bool:
        if not features:
            return True
        if self._vid_gen_capabilities() is None:
            return False
        return all(self._img_gen_features.get(key) is True for key in features)

    def vid_gen_output_formats(self) -> tuple[str, ...]:
        caps = self._vid_gen_capabilities()
        return () if caps is None else caps[1]

    def vid_gen_defaults(self) -> dict:
        return {} if self._vid_gen_capabilities() is None else self._vid_gen_defaults

    def samplers(self) -> tuple[str, ...]:
        return () if self._vid_gen_capabilities() is None else self._samplers

    def _vid_gen_capabilities(self) -> Optional[tuple[dict, tuple[str, ...]]]:
        if self._vid_gen_features is None:
            if self.port is None:
                # Stopped: the render itself reports that, and restarts it.
                return None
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
            samplers = data.get("samplers")
            self._samplers = tuple(
                s for s in (samplers if isinstance(samplers, list) else ()) if isinstance(s, str)
            )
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
        """extra_args go last so they win, which pins the CPU-backend restart off the GPU."""
        launch = functools.partial(
            self._launch_locked,
            files,
            vae_format = vae_format,
            offload = offload,
            native_speed = native_speed,
            threads = threads,
            env = env,
            startup_timeout = startup_timeout,
            rng = rng,
            metal_vae_conv_direct = metal_vae_conv_direct,
        )
        with self._lifecycle_lock:
            self.room_cap, self._budgets_in_use = None, None
            self._room_mib, self._idle_free_mib, self._engine_reads_mib = {}, {}, {}
            self._forget_orders()
            self._card_mask = (env or {}).get("CUDA_VISIBLE_DEVICES")
            launch(extra_args = extra_args)
            cap = self._cap_for_other_programs([*(offload or []), *(extra_args or [])])
            if cap is not None:
                self._kill_locked()
                self.lora_copies = KeptLoraCopies()  # the first process closed its own
                launch(extra_args = [*(extra_args or []), "--max-vram", cap])
                self.room_cap = cap

    def _read_free_mib(self, timeout: float = _ROOM_READ_S) -> dict[str, int]:
        from utils.hardware.nvidia import wddm_engine_memory_mib, wddm_hides_others

        planned, mask = self._planned_free_vram_mib, self._card_mask
        names = [n for n in planned if n.startswith("CUDA")] or sorted(self._cuda_devices)
        if not names or not wddm_hides_others():
            return {}
        if self._room_reader is not None and self._room_reader.is_alive():
            return {}
        found: list[dict[str, Any]] = []

        def read() -> None:
            try:
                found.append({name: wddm_engine_memory_mib(name, mask) for name in names})
            except Exception as exc:  # noqa: BLE001
                logger.debug("sd_cpp.other_programs: %s", exc)

        self._room_reader = threading.Thread(target = read, daemon = True, name = "sd-cpp-card-memory")
        self._room_reader.start()
        self._room_reader.join(timeout)
        cards = found[0] if found else {}
        if not cards or None in cards.values():
            return {}
        for name, (_free, total) in cards.items():
            self._engine_reads_mib[name] = planned.get(name, total - _CUDA_KEEPS_BACK_MIB)
        return {name: free for name, (free, _total) in cards.items()}

    def _room_budgets(self, room: dict[str, int]) -> Optional[dict[str, int]]:
        reads = self._engine_reads_mib
        if all(free >= reads[name] - _DESKTOP_SHORT_MIB for name, free in room.items()):
            return None
        floor = GRAPH_CUT_MIN_BUDGET_BYTES >> 20
        return {
            name: max(floor, min(free, reads[name]) - _ENGINE_KEEPS_MIB)
            for name, free in room.items()
        }

    def _cap_for_other_programs(self, flags: list[str]) -> Optional[str]:
        if not self.limit_to_room or "--max-vram" in flags or not explicit_vram_budget_enabled():
            return None
        try:
            room = self._read_free_mib(_ROOM_FIRST_READ_S)
            budgets = self._room_budgets(room)
            if budgets is not None:
                # A model that just left the card may still be counted.
                time.sleep(_ROOM_SETTLE_S)
                again = self._read_free_mib()
                room = {name: max(free, again.get(name, 0)) for name, free in room.items()}
                budgets = self._room_budgets(room)
        except Exception as exc:  # noqa: BLE001
            logger.debug("sd_cpp.other_programs: %s", exc)
            return None
        self._room_mib = room
        self._idle_free_mib = dict(room)
        self._budgets_in_use = budgets
        if budgets is None:
            return None
        from core.inference.sd_cpp_backend import _layer_split_supported, sd_cpp_graph_cut_options

        # An older build ends at a flag it does not know.
        if "--max-vram" not in sd_cpp_graph_cut_options(self.binary) or (
            len(budgets) > 1 and not _layer_split_supported(self.binary)
        ):
            self._room_mib, self._budgets_in_use = {}, None
            return None
        gib = {name: f"{int(mib / 1024 * 100) / 100:.2f}" for name, mib in budgets.items()}
        if len(gib) > 1:
            cap = ",".join(f"{name}={value}" for name, value in gib.items())
        else:
            cap = next(iter(gib.values()))
        logger.info(
            "sd_cpp.other_programs: --max-vram %s (free on the card, in MiB: %s; sd.cpp reads %s)",
            cap,
            room,
            self._engine_reads_mib,
        )
        return cap

    def _forget_orders(self) -> None:
        self._orders_done: list[tuple[Any, int, int]] = []
        self._peak_mib: dict[str, int] = {}
        self._low_free_mib: dict[str, int] = {}
        self._graph_was_cut = False

    @property
    def watches_room(self) -> bool:
        return bool(self._room_mib) and self.limit_to_room

    def _watch_card(self, line: str) -> None:
        if _GRAPH_CUT_RE.search(line) is not None:
            self._graph_was_cut = True
        if _ON_CARD_RE.search(line) is not None:
            for name, free in self._read_free_mib().items():
                self._low_free_mib[name] = min(free, self._low_free_mib.get(name, free))

    def _order_is_known(self) -> bool:
        if self.order is None:
            return False
        kind, *size = self.order
        return any(
            done[0] == kind and all(a >= b for a, b in zip(done[1:], size))
            for done in self._orders_done
        )

    def _note_order(self, finished: bool) -> None:
        if not self._room_mib:
            return
        try:
            idle = self._read_free_mib()
        except Exception:  # noqa: BLE001
            idle = {}
        low, self._low_free_mib = self._low_free_mib, {}
        if idle.keys() != self._room_mib.keys():
            return
        moved = {name: free - self._idle_free_mib[name] for name, free in idle.items()}
        self._idle_free_mib = idle
        if not finished:
            return
        known = self._order_is_known()
        if (
            known
            and not self._graph_was_cut
            and any(abs(mib) >= _ROOM_CHANGED_MIB for mib in moved.values())
        ):
            # An engine that did this before keeps as much as before: another program came or went meanwhile.
            self._room_mib = {name: mib + moved[name] for name, mib in self._room_mib.items()}
            return
        for name, free in low.items():
            self._peak_mib[name] = max(self._room_mib[name] - free, self._peak_mib.get(name, 0))
        if self.order is not None and not known:
            self._orders_done.append(self.order)
        logger.debug(
            "sd_cpp.other_programs: most used so far %s of %s MiB, cut into parts: %s",
            self._peak_mib,
            self._room_mib,
            self._graph_was_cut,
        )

    def room_changed(self) -> bool:
        if not self.watches_room:
            return False
        try:
            now = self._read_free_mib()
        except Exception:  # noqa: BLE001
            return False
        if now.keys() != self._room_mib.keys():
            return False
        room = {
            name: free + now[name] - self._idle_free_mib[name]
            for name, free in self._room_mib.items()
        }
        self._room_mib, self._idle_free_mib = room, now
        alone = {name: self._engine_reads_mib[name] - _ENGINE_KEEPS_MIB for name in room}
        budgets, used = self._room_budgets(room) or alone, self._budgets_in_use or alone
        known = self._order_is_known()
        for name, budget in budgets.items():
            if abs(budget - used[name]) < _ROOM_CHANGED_MIB:
                continue
            peak = self._peak_mib.get(name)
            if peak is None:
                return True
            if budget > used[name]:
                if self._limit_held_back(name, peak):
                    return True
            elif not known or peak + _ENGINE_KEEPS_MIB > room[name]:
                return True
        return False

    def _limit_held_back(self, name: str, peak: int) -> bool:
        if self._budgets_in_use is None:
            return False
        return (
            self._graph_was_cut
            or self._weights_on_device is False
            or peak >= self._budgets_in_use[name] - _ENGINE_KEEPS_MIB
        )

    def _launch_locked(
        self,
        files: SdCppModelFiles,
        *,
        vae_format: Optional[str],
        offload: Optional[list[str]],
        native_speed: Optional[str],
        threads: Optional[int],
        env: Optional[dict[str, str]],
        startup_timeout: float,
        extra_args: Optional[list[str]],
        rng: Optional[str],
        metal_vae_conv_direct: bool,
    ) -> None:
        # A stop() that raced in before the lock already closed the client; do not leak a process.
        if self._stopped or self._abort.is_set():
            raise SdCppCancelled("sd-server start was cancelled before launch.")
        self._abort.clear()
        port = self._find_free_port()
        self._scratch_dir = self._scratch_dir or tempfile.mkdtemp(prefix = "sdcpp_dirs_")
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
            verbose = True,
            extra_args = list(extra_args or []),
            accelerator = binary_accelerator(self.binary),
            rng = rng,
            metal_vae_conv_direct = metal_vae_conv_direct,
        )
        lora_copies = self.lora_copies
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
        # Clear in place: reassigning [] would drop the maxlen bound.
        self._tail.clear()
        self._engine_log = EngineLog("sd-server")
        self._resident_params_vram_gb = None
        self._planned_free_vram_mib = {}
        self._cuda_devices = set()
        self._weights_on_device = None
        self.model_dropped = False
        self._rendered = False
        self._spawn_error: Optional[Exception] = None
        spawned = threading.Event()

        # Spawn in the drain thread: PR_SET_PDEATHSIG is bound to the creating thread on Linux.
        def _own_process() -> None:
            if is_process_shutting_down():
                self._spawn_error = RuntimeError("Unsloth is shutting down; not starting sd-server")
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
            except Exception as exc:  # noqa: BLE001
                self._spawn_error = exc
                spawned.set()
                return
            self._process = proc
            self.port = port
            full_speed_without_window(proc)
            adopt_pid(proc.pid)
            if is_process_shutting_down():
                logger.info("shutdown began during the spawn; killing the new sd-server")
                try:
                    proc.kill()
                    proc.wait(timeout = 5)
                except Exception:  # noqa: BLE001
                    pass
                # Forget the pid only once the child is gone: the record is the last thing that could reap it.
                if proc.poll() is not None:
                    forget_pid(proc.pid)
                else:
                    logger.warning(
                        "sd-server pid %s survived the shutdown kill; leaving it adopted",
                        proc.pid,
                    )
                self._process = None
                self._spawn_error = RuntimeError("Unsloth is shutting down; not starting sd-server")
                spawned.set()
                return
            spawned.set()
            self._drain_stdout(proc)
            try:
                proc.wait(timeout = 5)
            except Exception:  # noqa: BLE001
                pass
            lora_copies.close()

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
        deadline = time.monotonic() + timeout
        url = f"{self.base_url}{_READY_PATH}"
        pacer = _LogPacedWait(getattr(self, "_log_wake", None), interval)
        while time.monotonic() < deadline:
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
        """Fails only when the listener is definitely another process; unknown passes."""
        ours, why = listener_is_ours(
            self._process, self.port, self.host, windows = _socket_owner_is_always_named()
        )
        if why:
            logger.error("sd-server readiness: %s; refusing to use it", why)
        return ours

    def _drain_stdout(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout is not None
            # The engine ends progress text without a line break, so a line read gets it one step late.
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
                match = _BACKEND_RE.search(line)
                if match is not None:
                    self._cuda_devices.add(match.group(1))
                match = _AUTO_FIT_MODULE_RE.search(line)
                if match is not None:
                    same = match.group(1) == match.group(2)
                    self._weights_on_device = same and self._weights_on_device is not False
                if _MODEL_DROPPED_RE.search(line) is not None:
                    self.model_dropped = True
                if self._room_mib:
                    self._watch_card(line)
                self._engine_log.feed(line)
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
        return dict(self._planned_free_vram_mib)

    @property
    def weights_read(self) -> bool:
        """The engine reads its weights with the first render, not at start (RTX 5090: 1 GB until then)."""
        return self._rendered and not self.model_dropped

    @property
    def weights_on_device(self) -> Optional[bool]:
        return self._weights_on_device

    def reclaimable_params_vram_gb(
        self, physical_gpu_id: Optional[int]
    ) -> Optional[dict[int, float]]:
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
        self._abort.set()
        self._stopped = True
        with self._lifecycle_lock:
            self._kill_locked()
            self._dispose()

    def _dispose(self) -> None:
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
            gpu_stop.wake_card_if_it_worked(pid)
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
        finished = False
        try:
            images = self._run_job(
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
            finished = True
            return images
        finally:
            self._note_order(finished)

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
        """Only for a server whose capabilities list output_latent; returns (shape, float32 bytes)."""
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
        if self._stopped or not self.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                raise SdCppCancelled("sd-server generation was cancelled.")
            raise RuntimeError("sd-server is not running.")

        pid = getattr(self._process, "pid", None)
        gpu_stop.begin_work(pid)
        self._step_listener = on_step
        self._engine_log.hide((payload.get("prompt"), payload.get("negative_prompt")))
        self.model_dropped = False
        preview_key: Optional[tuple] = None
        job_mark = self._lines_seen
        job_id: Optional[str] = None
        pacer = _LogPacedWait(getattr(self, "_log_wake", None), poll_interval)
        try:
            try:
                resp = self._client.post(
                    f"{self.base_url}{path}", json = payload, timeout = submit_timeout
                )
            except (*_TRANSPORT_ERRORS, httpx.TimeoutException) as exc:
                if not isinstance(exc, httpx.TimeoutException):
                    self._await_exit()
                raise RuntimeError(self._died_message(f"{kind} submit", exc)) from exc
            if resp.status_code not in (200, 202):
                gpu_stop.end_work(pid)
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
                        # sd-server only looks for a cancel between steps, so stop it to free the device.
                        self.ended_for_job = self.is_alive()
                        self.stop()
                        raise SdCppCancelled("sd-server generation was cancelled.")
                if not self.is_alive():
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
                if status in (_TERMINAL_OK, _TERMINAL_FAIL, _TERMINAL_CANCELLED):
                    gpu_stop.end_work(pid)
                if status == _TERMINAL_OK:
                    self._rendered = True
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
        try:
            self._client.post(f"{self.base_url}{_JOBS_PATH}/{job_id}/cancel", timeout = 5.0)
        except Exception:  # noqa: BLE001 -- cancel is best-effort
            pass

    def _fetch_video(self, job: dict[str, Any]) -> bytes:
        result = job.get("result") if isinstance(job, dict) else None
        media_url = result.get("media_url") if isinstance(result, dict) else None
        if not isinstance(media_url, str) or not media_url.startswith("/sdcpp/v1/jobs/"):
            return self._decode_video(job)
        expected = result.get("media_size")
        url = f"{self.base_url}{media_url}"
        try:
            resp = self._client.get(url, timeout = 300.0)
        except (*_TRANSPORT_ERRORS, httpx.TimeoutException) as exc:
            if not isinstance(exc, httpx.TimeoutException):
                video = self._fetch_lost_video(url, expected, exc)
                if video is not None:
                    return video
            # No log lines: callers would act on an out of memory this finished job recovered from.
            raise RuntimeError(self._died_message("video download", exc, ())) from exc
        if resp.status_code != 200 or (isinstance(expected, int) and len(resp.content) != expected):
            raise RuntimeError(
                f"sd-server video download failed (HTTP {resp.status_code}, {len(resp.content)} bytes)."
            )
        return resp.content

    def _fetch_lost_video(self, url: str, size: Any, lost: Exception) -> Optional[bytes]:
        """The engine keeps a finished clip, and a PC short of RAM can lose only the connection.

        None once the engine has ended, or after a while without progress.
        """
        logger.warning("sd_cpp_server.video_download_again: in pieces, after %s", lost)
        video = bytearray()
        end = time.monotonic() + _LOST_CLIP_LIMIT_S
        while self.is_alive() and not self._stopped and time.monotonic() < end:
            piece = self._fetch_piece(url, len(video), size) if isinstance(size, int) else b""
            # An engine that knows no pieces starts at the beginning each time.
            if not piece or (video and piece[:64] == video[:64]):
                time.sleep(_LOST_CLIP_PAUSE_S)
                continue
            video += piece
            if len(video) == size:
                return bytes(video)
            end = time.monotonic() + _LOST_CLIP_LIMIT_S
        return None

    def _fetch_piece(self, url: str, start: int, size: int) -> bytes:
        stop = min(start + _CLIP_PIECE_BYTES, size)
        piece = bytearray()
        try:
            with self._client.stream(
                "GET", url, headers = {"Range": f"bytes={start}-{stop - 1}"}, timeout = 30.0
            ) as resp:
                # sd-server announces the whole clip (HTTP 200) but sends only the piece.
                if resp.status_code in (200, 206):
                    for chunk in resp.iter_raw():
                        piece += chunk
                        if len(piece) >= stop - start:
                            return bytes(piece[: stop - start])
        except (*_TRANSPORT_ERRORS, httpx.TimeoutException):
            pass
        return b""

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

    def _await_exit(self) -> None:
        """A crashing engine closes its connection a moment before its process is gone."""
        end = time.monotonic() + _CRASH_EXIT_WAIT_S
        while self.is_alive() and not self._stopped and time.monotonic() < end:
            time.sleep(0.05)

    def _died_message(
        self,
        where: str,
        exc: Optional[Exception],
        lines: Any = None,
    ) -> str:
        tail = _diagnostic_tail(self._tail if lines is None else lines)
        base = f"sd-server connection lost during {where}"
        if not self.is_alive():
            code = None if self._process is None else self._process.returncode
            base += f" (process exited, code {code})"
        if exc is not None:
            base += f": {exc}"
        if tail:
            base += "\nLast output:\n" + tail[:1500]
        return base
