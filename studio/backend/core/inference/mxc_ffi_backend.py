# SPDX-License-Identifier: AGPL-3.0-only
"""Opt-in MXC C ABI execution with native merged pipes and post-exit teardown.

Set UNSLOTH_MXC_BACKEND=ffi before starting Studio. The selected runtime pin must
declare an approved DLL; existing CLI-only pins keep using wxc-exec.exe. Missing
DLL APIs and unsupported launch options also retain the verified CLI path,
but a native dispatch failure is terminal. DACL fallback always uses the CLI.

The workload and its descendants are terminated before completion is reported.
Each container's destruction then runs in its own daemon thread; the execution
record says ``deferred``, not ``complete``, and teardown errors are logged.
Capability probes also accept deferred destruction. No caller waits for
container destruction, including on launch failure or interpreter shutdown.
"""

from __future__ import annotations

from concurrent.futures import Future
import ctypes
from contextlib import ExitStack
import io
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time

from . import mxc_runtime

logger = logging.getLogger(__name__)
_binding_lock = threading.Lock()
_bindings: dict[int, tuple] = {}
_P = ctypes.c_void_p
_I = ctypes.c_int32

# Microsoft MXC v1.2.0 C ABI layouts, signatures and constants:
# https://github.com/microsoft/mxc/tree/v1.2.0/src/ffi/mxc_ffi/src
_MXC_STATUS_SUCCESS = 0
_MXC_STATUS_MALFORMED_REQUEST = 1
_MXC_SPAWN_STDIO_MERGED_PIPES = 2
_EXPERIMENTAL_DISABLED = 0

_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SYNCHRONIZE = 0x00100000
_WORKLOAD_PROCESS_ACCESS = (
    _SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_SET_QUOTA | _PROCESS_TERMINATE
)


class _ErrorDetail(ctypes.Structure):
    _fields_ = [
        (name, _P)
        for name in ("message", "operation", "native_code", "remediation", "details_json")
    ]


class _NativeStdio(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ssize_t) for name in ("stdin", "stdout", "stderr")]


class FfiSpawnError(RuntimeError):
    """A native dispatch was attempted; neither CLI nor host replay is safe."""


def _run_cleanup(future, cleanup):
    try:
        cleanup()
    except Exception as exc:
        future.set_exception(exc)
    else:
        future.set_result(None)


def _defer_cleanup(cleanup):
    future = Future()
    future.set_running_or_notify_cancel()
    future.add_done_callback(_report_cleanup)
    # A stalled teardown must not block other teardowns or interpreter shutdown.
    threading.Thread(
        target = _run_cleanup, args = (future, cleanup), name = "mxc-cleanup", daemon = True
    ).start()
    return future


def _release_sandbox(lib, sandbox):
    try:
        status = lib.mxc_sandbox_kill(sandbox)
        if status:
            raise FfiSpawnError(f"MXC failed-launch termination failed with status {status}")
    finally:
        _defer_cleanup(lambda: lib.mxc_sandbox_free(sandbox))


def enabled() -> bool:
    return sys.platform == "win32" and os.environ.get("UNSLOTH_MXC_BACKEND", "").lower() == "ffi"


def supports_options(options: dict) -> bool:
    allowed = {
        "stdin",
        "stdout",
        "stderr",
        "text",
        "universal_newlines",
        "encoding",
        "errors",
        "bufsize",
        "creationflags",
        "close_fds",
        "cwd",
        "env",
        "preexec_fn",
        "pass_fds",
    }
    return (
        not (options.keys() - allowed)
        and options.get("stdout") == subprocess.PIPE
        and options.get("stderr") in (subprocess.PIPE, subprocess.STDOUT)
        and options.get("stdin") in (None, subprocess.DEVNULL)
        and options.get("creationflags", 0) in (0, getattr(subprocess, "CREATE_NO_WINDOW", 0))
    )


def _message(detail: _ErrorDetail) -> str:
    return ctypes.string_at(detail.message).decode("utf-8", "replace") if detail.message else ""


def _bind_merged_stdio(lib) -> bool:
    spawn = getattr(lib, "mxc_spawn_extended_json", None)
    if spawn is None:
        return False
    spawn.argtypes = [ctypes.c_char_p, _I, _I, ctypes.POINTER(_P), ctypes.POINTER(_ErrorDetail)]
    spawn.restype = _I
    handle, detail = _P(), _ErrorDetail()
    try:
        status = spawn(
            b"{",
            _EXPERIMENTAL_DISABLED,
            _MXC_SPAWN_STDIO_MERGED_PIPES,
            ctypes.byref(handle),
            ctypes.byref(detail),
        )
        # Mode validation precedes parsing; a parser rejection proves merged-pipe support.
        return (
            status == _MXC_STATUS_MALFORMED_REQUEST
            and not handle.value
            and "line 1 column" in _message(detail)
        )
    finally:
        try:
            if handle.value:
                _release_sandbox(lib, handle)
        finally:
            lib.mxc_error_detail_free(ctypes.byref(detail))


def _library(runtime):
    lib = mxc_runtime.load_ffi_library(runtime)
    with _binding_lock:
        cached = _bindings.get(id(lib))
        if cached is not None:
            return cached
        signatures = {
            "mxc_spawn_json": (
                [ctypes.c_char_p, _I, ctypes.POINTER(_P), ctypes.POINTER(_ErrorDetail)],
                _I,
            ),
            "mxc_error_detail_free": ([ctypes.POINTER(_ErrorDetail)], None),
            "mxc_sandbox_take_native_stdio": ([_P, ctypes.POINTER(_NativeStdio)], _I),
            "mxc_native_pipe_close": ([ctypes.c_ssize_t], None),
            "mxc_sandbox_id": ([_P], ctypes.c_uint32),
            "mxc_sandbox_try_wait": (
                [_P, ctypes.POINTER(_I), ctypes.POINTER(_I), ctypes.POINTER(_I)],
                _I,
            ),
            "mxc_sandbox_kill": ([_P], _I),
            "mxc_sandbox_kill_for_timeout": ([_P], _I),
            "mxc_sandbox_free": ([_P], None),
        }
        try:
            for name, (arguments, result) in signatures.items():
                function = getattr(lib, name)
                function.argtypes, function.restype = arguments, result
            merged = _bind_merged_stdio(lib)
        except AttributeError as exc:
            raise mxc_runtime.MxcRuntimeUnavailable(
                f"the approved mxc_ffi.dll lacks the required streaming API: {exc}"
            ) from exc
        result = (lib, merged)
        _bindings[id(lib)] = result
        return result


def _adopt_read_handle(lib, handle, options):
    import msvcrt

    # A successful open_osfhandle transfers ownership to the CRT descriptor.
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        lib.mxc_native_pipe_close(handle)
        raise
    stream = None
    try:
        stream = io.FileIO(fd, "rb", closefd = True)
        if options.get("bufsize", -1) != 0:
            stream = io.BufferedReader(stream)
        if (
            options.get("text")
            or options.get("universal_newlines")
            or options.get("encoding")
            or options.get("errors")
        ):
            stream = io.TextIOWrapper(
                stream, encoding = options.get("encoding"), errors = options.get("errors")
            )
        return stream
    except Exception:
        if stream is None:
            os.close(fd)
        else:
            stream.close()
        raise


def spawn(config_bytes: bytes, options: dict, runtime):
    lib, merged = _library(runtime)
    if options.get("stderr") == subprocess.STDOUT and not merged:
        raise mxc_runtime.MxcRuntimeUnavailable(
            "the approved mxc_ffi.dll does not support merged stdio; using wxc-exec.exe"
        )
    sandbox, detail = _P(), _ErrorDetail()
    proc = None
    raw = set()
    streams = []
    process_handle = None
    try:
        if options.get("stderr") == subprocess.STDOUT:
            status = lib.mxc_spawn_extended_json(
                config_bytes,
                _EXPERIMENTAL_DISABLED,
                _MXC_SPAWN_STDIO_MERGED_PIPES,
                ctypes.byref(sandbox),
                ctypes.byref(detail),
            )
        else:
            status = lib.mxc_spawn_json(
                config_bytes, _EXPERIMENTAL_DISABLED, ctypes.byref(sandbox), ctypes.byref(detail)
            )
        if status != _MXC_STATUS_SUCCESS or not sandbox.value:
            raise FfiSpawnError(_message(detail) or f"MXC spawn failed with status {status}")
        native = _NativeStdio()
        status = lib.mxc_sandbox_take_native_stdio(sandbox, ctypes.byref(native))
        if status != _MXC_STATUS_SUCCESS:
            raise FfiSpawnError(f"MXC native stdio transfer failed with status {status}")
        raw.update(handle for handle in (native.stdin, native.stdout, native.stderr) if handle)
        if native.stdin:
            raw.remove(native.stdin)
            lib.mxc_native_pipe_close(native.stdin)
        if not native.stdout or (options.get("stderr") == subprocess.PIPE and not native.stderr):
            raise FfiSpawnError("MXC did not supply the requested output pipes")
        for handle in (native.stdout, native.stderr):
            if handle:
                # The adopter consumes the handle even if stream wrapping fails.
                raw.remove(handle)
                streams.append(_adopt_read_handle(lib, handle, options))
        import _winapi

        pid = lib.mxc_sandbox_id(sandbox)
        process_handle = _winapi.OpenProcess(_WORKLOAD_PROCESS_ACCESS, False, pid)
        proc = FfiProcess(lib, sandbox, pid, process_handle, streams)
        # FfiProcess owns these resources now; finally must not close them again.
        sandbox = _P()
        process_handle = None
        streams = []
        timeout_ms = json.loads(config_bytes).get("process", {}).get("timeout", 0)
        proc._arm_timeout(timeout_ms)
        return proc
    except Exception as exc:
        if proc is not None:
            proc.release()
        if isinstance(exc, FfiSpawnError):
            raise
        raise FfiSpawnError(f"MXC native launch could not be completed: {exc}") from exc
    finally:
        lib.mxc_error_detail_free(ctypes.byref(detail))
        with ExitStack() as cleanup:
            for handle in raw:
                cleanup.callback(lib.mxc_native_pipe_close, handle)
            for stream in streams:
                cleanup.callback(stream.close)
            if process_handle is not None:
                import _winapi
                cleanup.callback(_winapi.CloseHandle, process_handle)
            if sandbox.value:
                _release_sandbox(lib, sandbox)


class FfiProcess:
    """The subset of Popen used by Studio; the process handle identifies the workload."""

    def __init__(self, lib, sandbox, pid, process_handle, streams):
        self._lib, self._sandbox = lib, sandbox
        self.pid, self._handle = pid, process_handle
        self.stdin = None
        self.stdout = streams[0]
        self.stderr = streams[1] if len(streams) > 1 else None
        self.returncode = None
        self.timed_out = False
        self._lock = threading.RLock()
        self._timer = None
        self._timer_error = None
        self._cleanup_future = None
        self._readers = None

    def _arm_timeout(self, milliseconds):
        if milliseconds:
            self._timer = threading.Timer(milliseconds / 1000, self._timeout)
            self._timer.daemon = True
            self._timer.start()

    def _timeout(self):
        try:
            with self._lock:
                if self.poll() is None:
                    status = self._lib.mxc_sandbox_kill_for_timeout(self._sandbox)
                    if status:
                        raise OSError(f"MXC timeout termination failed with status {status}")
                    self.timed_out = True
        except OSError as exc:
            self._timer_error = exc
            logger.exception("Could not terminate an MXC workload at its timeout")

    def poll(self):
        with self._lock:
            if self._timer_error is not None:
                raise self._timer_error
            if self.returncode is not None:
                return self.returncode
            if not self._sandbox:
                raise OSError("the MXC process has been released")
            code, running, timed_out = _I(), _I(), _I()
            status = self._lib.mxc_sandbox_try_wait(
                self._sandbox, ctypes.byref(code), ctypes.byref(running), ctypes.byref(timed_out)
            )
            if status:
                raise OSError(f"MXC try_wait failed with status {status}")
            if running.value:
                return None
            # Root exit alone is insufficient: terminate descendants before releasing grants.
            self.kill()
            self.timed_out = self.timed_out or bool(timed_out.value)
            self.returncode = -1 if self.timed_out else code.value
            if self._timer is not None:
                self._timer.cancel()
            return self.returncode

    def wait(self, timeout = None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise subprocess.TimeoutExpired("MXC workload", timeout)
            import _winapi

            with self._lock:
                if self._handle is not None:
                    _winapi.WaitForSingleObject(
                        self._handle,
                        50 if remaining is None else max(1, min(50, int(remaining * 1000))),
                    )
        return self.returncode

    def kill(self):
        with self._lock:
            if self._sandbox:
                status = self._lib.mxc_sandbox_kill(self._sandbox)
                if status:
                    raise OSError(f"MXC kill failed with status {status}")

    terminate = kill

    def send_signal(self, sig):
        if sig != signal.SIGTERM:
            raise ValueError(f"unsupported MXC process signal: {sig}")
        self.kill()

    def communicate(
        self,
        input = None,
        timeout = None,
    ):
        if input is not None:
            raise ValueError("the MXC tool backend accepts only closed stdin")
        deadline = None if timeout is None else time.monotonic() + timeout
        if self._readers is None:
            self._readers = []
            for stream in (self.stdout, self.stderr):
                if stream is None:
                    continue
                result, errors = [], []

                def read(
                    stream = stream,
                    result = result,
                    errors = errors,
                ):
                    try:
                        result.append(stream.read())
                    except (OSError, UnicodeError, ValueError) as exc:
                        errors.append(exc)
                    finally:
                        stream.close()

                thread = threading.Thread(target = read, daemon = True)
                self._readers.append((thread, result, errors))
                thread.start()
        self.wait(timeout)
        output = []
        for thread, result, errors in self._readers:
            thread.join(None if deadline is None else max(0, deadline - time.monotonic()))
            if thread.is_alive():
                raise subprocess.TimeoutExpired("MXC workload", timeout)
            if errors:
                raise OSError(f"could not read MXC output: {errors[0]}") from errors[0]
            output.append(result[0])
        return output[0], output[1] if self.stderr is not None else None

    def _free(self):
        with self._lock:
            sandbox, self._sandbox = self._sandbox, None
            handle, self._handle = self._handle, None
            if self._timer is not None:
                self._timer.cancel()
        try:
            with ExitStack() as cleanup:
                for stream in (self.stdout, self.stderr):
                    if stream is not None and not stream.closed:
                        cleanup.callback(stream.close)
                if handle is not None:
                    import _winapi
                    cleanup.callback(_winapi.CloseHandle, handle)
                if sandbox:
                    self._lib.mxc_sandbox_free(sandbox)
        finally:
            self._timer = None

    def release(self):
        """May wait for workload termination, never for container destruction.

        Repeated calls return without joining destruction already in progress.
        """
        with self._lock:
            if self._cleanup_future is not None or not self._sandbox:
                return
            try:
                if self.poll() is None:
                    self.kill()
                    self.wait(timeout = 5)
            finally:
                self._cleanup_future = _defer_cleanup(self._free)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.release()

    def __del__(self):
        if getattr(self, "_sandbox", None):
            try:
                self.release()
            except Exception:
                logger.exception("Could not release an abandoned MXC workload")


def _report_cleanup(future):
    try:
        future.result()
    except Exception:
        logger.exception("Deferred MXC container teardown failed")
