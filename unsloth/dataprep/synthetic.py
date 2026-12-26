# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "SyntheticDataKit",
]
import socket
import signal
import subprocess
import sys
import threading
import weakref
from collections import deque
import time
import os
import importlib.util as _importlib_util
from ..device_type import clean_gpu_cache


def _hf_transfer_importable() -> bool:
    # find_spec, never import: huggingface_hub <1.0 raises on each download if the flag is on and hf_transfer is missing; stubs raise ValueError.
    try:
        return _importlib_util.find_spec("hf_transfer") is not None
    except (ImportError, ValueError):
        return False


_OFFLINE_VALS = {"1", "true", "yes", "on"}
# An explicit value is the caller's (Studio sets "0" for its Xet fallback), as in unsloth_zoo.
if (
    "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ
    and not (
        os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _OFFLINE_VALS
        or os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in _OFFLINE_VALS
    )
    and _hf_transfer_importable()
):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
import requests
import torch
import gc
import re
from unsloth_zoo.log import logger
import numpy as np

from .raw_text import _character_cut
from .synthetic_configs import (
    synthetic_qa_config,
)


def _load_vllm_utils():
    from unsloth_zoo.vllm_utils import (
        load_vllm,
        patch_vllm,
        delete_vllm,
    )
    return load_vllm, patch_vllm, delete_vllm


def terminate_tree(proc: subprocess.Popen, timeout = 15):
    if proc is None or proc.poll() is not None:
        return

    try:
        import psutil

        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive = True):
            child.terminate()
        parent.terminate()
        parent.wait(timeout = timeout / 2)
        return
    except:
        pass

    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output = True,
                timeout = 5,
            )
            proc.wait(timeout = 1)
            return
        except:
            pass

    proc.kill()
    try:
        proc.wait(timeout = 5)
    except:
        pass


def _kill_group(proc: subprocess.Popen):
    """SIGKILL the server's process group: an engine process can outlive the leader and hold the GPU."""
    pid = getattr(proc, "pid", None)
    # 0 and 1 would reach our own group or every process.
    if os.name == "nt" or not isinstance(pid, int) or pid <= 1:
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def _stop_with_parent():
    # PDEATHSIG follows the forking thread: a worker-thread server would die with that thread.
    if (
        not sys.platform.startswith("linux")
        or threading.current_thread() is not threading.main_thread()
    ):
        return None
    try:
        import ctypes
        prctl = ctypes.CDLL(None).prctl
    except Exception:
        return None
    parent_pid = os.getpid()

    def arm():
        prctl(1, signal.SIGTERM, 0, 0, 0)
        if os.getppid() != parent_pid:
            os._exit(1)

    return arm


def _stop_vllm_server(vllm_process, owner_pid):
    if os.getpid() != owner_pid:
        return
    print("Attempting to terminate the VLLM server gracefully...")
    try:
        if os.name == "nt":
            # On Windows, terminate() ends only the launcher, not its children.
            terminate_tree(vllm_process)
        else:
            vllm_process.terminate()
        vllm_process.wait(timeout = 10)
        print("Server terminated gracefully.")
    except subprocess.TimeoutExpired:
        print("Server did not terminate gracefully after 10 seconds. Forcing kill...")
        vllm_process.kill()
        vllm_process.wait()
        print("Server killed forcefully.")
    except Exception as e:
        print(f"An error occurred while trying to stop the process: {e}")
        try:
            if vllm_process.poll() is None:
                print("Attempting forceful kill due to error...")
                vllm_process.kill()
                vllm_process.wait()
                print("Server killed forcefully after error.")
        except Exception as kill_e:
            print(f"Error during forceful kill: {kill_e}")
    finally:
        _kill_group(vllm_process)


class PipeCapture:
    """Non blocking pipe capture"""

    def __init__(
        self,
        pipe,
        keep_lines = 2000,
        echo = False,
        name = "",
        text = True,
        encoding = "utf-8",
        errors = "replace",
        ready_regex = None,
    ):
        self.pipe = pipe
        self.buf = deque(maxlen = keep_lines)
        self.lock = threading.Lock()
        self.echo = echo
        self.name = name
        self.text = text
        self.encoding = encoding
        self.errors = errors

        self.ready_event = threading.Event()
        self.closed_event = threading.Event()

        self.ready_regex = None
        if ready_regex is not None:
            if not hasattr(ready_regex, "search"):
                ready_regex = re.compile(ready_regex)
            self.ready_regex = ready_regex

        self.t = threading.Thread(target = self._reader, daemon = True)
        self.t.start()

    def _reader(self):
        try:
            sentinel = "" if self.text else b""
            for raw_line in iter(self.pipe.readline, sentinel):
                if not self.text:
                    line = raw_line.decode(self.encoding, self.errors)
                else:
                    line = raw_line
                line = line.rstrip("\r\n")
                if self.echo:
                    if "platform is" not in line:
                        print(f"{self.name}: {line}")

                with self.lock:
                    self.buf.append(line)

                if self.ready_regex is not None and self.ready_regex.search(line):
                    self.ready_event.set()

        finally:
            try:
                self.pipe.close()
            except Exception:
                pass
            self.closed_event.set()

    def wait_for_ready(self, timeout = None):
        return self.ready_event.wait(timeout)

    def has_closed(self):
        return self.closed_event.is_set()

    def wait_until_closed(self, timeout = None):
        return self.closed_event.wait(timeout)

    def tail(self, n = 200):
        with self.lock:
            return "\n".join(list(self.buf)[-n:])


def _deadline(timeout):
    """None means unbounded, as Event.wait treats it: slow first large-model loads need that."""
    return None if timeout is None else time.monotonic() + timeout


def _remaining(deadline):
    """Seconds left, `None` when there is no deadline to run out of."""
    return None if deadline is None else deadline - time.monotonic()


def _port_is_free(port):
    """Whether `vllm serve --port port` could bind, probed the way vLLM binds (all interfaces, SO_REUSEADDR)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name != "nt":
            # On Windows SO_REUSEADDR lets a bind steal a port in use, so the probe would always pass.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


def _bind_host(host):
    """`host` without URL brackets: vLLM binds an IPv6 literal only in its bare form."""
    return host[1:-1] if host.startswith("[") and host.endswith("]") else host


def _client_host(host):
    """Host the kit itself connects to: localhost for IPv4 loopback and wildcard binds, else the bind address."""
    if host in ("0.0.0.0", "127.0.0.1", "localhost"):
        return "localhost"
    if host in ("::", "::1"):
        return "[::1]"
    return f"[{host}]" if ":" in host else host


def _pick_vllm_port(port):
    """`port` as given, else 8000, else a free port when 8000 is taken (Studio in the Unsloth Docker image)."""
    if port is not None:
        return int(port)
    if _port_is_free(SyntheticDataKit.port):
        return SyntheticDataKit.port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        free = s.getsockname()[1]
    print(
        f"Unsloth: port {SyntheticDataKit.port} is in use, so the vLLM server will use port {free}."
    )
    return free


class SyntheticDataKit:
    # Kept as the class default so kits built without __init__ still have a port.
    port = 8000
    client_host = "localhost"

    def __init__(
        self,
        model_name = "unsloth/Llama-3.1-8B-Instruct-unsloth-bnb-4bit",
        max_seq_length = 2048,
        gpu_memory_utilization = 0.98,
        float8_kv_cache = False,
        conservativeness = 1.0,
        token = None,
        timeout = 1200,
        port = None,
        host = "127.0.0.1",
        **kwargs,
    ):
        assert type(model_name) is str
        assert type(host) is str and host
        assert type(max_seq_length) is int
        assert type(gpu_memory_utilization) is float
        assert type(float8_kv_cache) is bool
        assert type(conservativeness) is float
        assert token is None or type(token) is str

        self.model_name = model_name
        self.max_seq_length = max_seq_length

        from transformers import AutoConfig, AutoTokenizer

        self.config = AutoConfig.from_pretrained(
            model_name,
            token = token,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token = token,
        )
        load_vllm, patch_vllm, delete_vllm = _load_vllm_utils()
        self._delete_vllm = delete_vllm
        patch_vllm(debug = False)
        engine_args = load_vllm(
            model_name = model_name,
            config = self.config,
            gpu_memory_utilization = gpu_memory_utilization,
            max_seq_length = max_seq_length,
            disable_log_stats = True,
            float8_kv_cache = float8_kv_cache,
            conservativeness = conservativeness,
            return_args = True,
            enable_lora = False,
            use_bitsandbytes = False,
            compilation_config = 3,
            **kwargs,
        )
        if "dtype" in engine_args:
            dtype_val = engine_args["dtype"]
            if dtype_val == torch.float16:
                dtype_val = "float16"
            elif dtype_val == torch.bfloat16:
                dtype_val = "bfloat16"
            elif dtype_val == torch.float32:
                dtype_val = "float32"
            engine_args["dtype"] = dtype_val
            if hasattr(dtype_val, "name"):
                engine_args["dtype"] = dtype_val.name
            elif isinstance(dtype_val, str) and dtype_val.startswith("torch."):
                engine_args["dtype"] = dtype_val.split(".")[-1]
            valid_dtypes = {"auto", "bfloat16", "float", "float16", "float32", "half"}
            if engine_args["dtype"] not in valid_dtypes:
                engine_args["dtype"] = "auto"
        if "device" in engine_args:
            del engine_args["device"]
        if "model" in engine_args:
            del engine_args["model"]

        # Picked here, not before the model download, so a released fallback port is not left free for minutes.
        self.port = _pick_vllm_port(port)
        host = _bind_host(host)
        self.client_host = _client_host(host)
        subprocess_commands = [
            "vllm",
            "serve",
            str(model_name),
            # vLLM listens on every interface by default and this server has no API key.
            "--host",
            host,
            "--port",
            str(self.port),
        ]
        for key, value in engine_args.items():
            flag = key.replace("_", "-")
            if key == "compilation_config":
                # -O3 breaks on T4.
                continue
            which = str(value).replace("torch.", "")
            if which == "True":
                subprocess_commands += [
                    "--" + flag,
                ]
            elif which == "False":
                pass
            elif which == "None":
                pass
            else:
                subprocess_commands += [
                    "--" + flag,
                    which,
                ]
        logger.info(subprocess_commands)
        vllm_process = subprocess.Popen(
            subprocess_commands,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            start_new_session = True,
            preexec_fn = _stop_with_parent(),
        )
        # Runs once, from cleanup() or at exit, where __del__ may not run.
        self._stop_server = weakref.finalize(self, _stop_vllm_server, vllm_process, os.getpid())
        # Matches both "Starting vLLM API server on" (<= 0.18) and "Starting vLLM server on" (0.19).
        ready_re = re.compile(r"Starting vLLM(?:\s+API)?\s+server(?:\s+\d+)?\s+on\b")
        self.vllm_process = vllm_process
        self.stdout_capture = PipeCapture(
            vllm_process.stdout,
            keep_lines = 1000,
            echo = True,
            name = "vLLM STDOUT",
            ready_regex = ready_re,
            text = False,
        )
        self.stderr_capture = PipeCapture(
            vllm_process.stderr,
            keep_lines = 2000,
            echo = False,
            name = "vLLM STDERR",
            # vLLM >= 0.19 logs startup lines to STDERR
            ready_regex = ready_re,
            text = False,
        )
        # stderr is not printed to console, but self.stderr_capture.tail(200) prints the last 200 lines.

        try:
            self._await_vllm_server(timeout = timeout)
            print("vLLM Server Ready Detected")

            self._await_metrics_endpoint()
        except BaseException:
            # A notebook keeps the traceback alive, and with it this kit.
            self._stop_server()
            raise

    def _await_metrics_endpoint(
        self,
        timeout = 100.0,
        poll_interval = 1.0,
    ):
        """Bounded by the clock, not attempts: check_vllm_status allows each request 5 seconds."""
        deadline = _deadline(timeout)
        while not self.check_vllm_status(self.port, self.client_host):
            if deadline is not None and time.monotonic() >= deadline:
                self._fail_vllm_server(
                    "printed its readiness line but never answered "
                    f"http://{self.client_host}:{self.port}/metrics (waited {timeout:g} seconds)"
                )
            time.sleep(poll_interval)

    def _await_vllm_server(
        self,
        timeout,
        poll_interval = 1.0,
    ):
        """Blocks until ready or raises; polls exit and closed pipe so a dead child fails fast."""
        deadline = _deadline(timeout)
        while True:
            # Cap each wait at the time left so readiness after the deadline is not reported as success.
            remaining = _remaining(deadline)
            if remaining is not None and remaining <= 0:
                self._fail_vllm_server(f"was not ready within {timeout} seconds")
            wait = poll_interval if remaining is None else min(poll_interval, remaining)
            if self.stdout_capture.wait_for_ready(timeout = wait):
                return
            # Checked before the exit/closed arms, so a ready server is never reported as not started.
            if self.stderr_capture.wait_for_ready(timeout = 0):
                return
            returncode = self.vllm_process.poll()
            if returncode is not None:
                self._fail_vllm_server(f"exited with code {returncode} before it was ready")
            if self.stdout_capture.has_closed():
                self._fail_vllm_server("closed its stdout before it was ready")
            # Expiry is checked at the top, so a dead or closed child keeps its own message rather than being reported as a timeout.

    def _fail_vllm_server(self, what_happened):
        """Raises rather than returns: later `synthetic-data-kit` steps would write no file and still exit 0."""
        stdout_tail = self.stdout_capture.tail(50)
        stderr_tail = self.stderr_capture.tail(50)
        terminate_tree(self.vllm_process)
        _kill_group(self.vllm_process)
        raise RuntimeError(
            f"Unsloth: the vLLM server behind SyntheticDataKit "
            f"{what_happened}.\n"
            f"Nothing after this point can work: `synthetic-data-kit` reaches "
            f"the model over http://{self.client_host}:{self.port}/v1, so ingest/create/"
            f'save-as would each report "VLLM server not available", write '
            f"no file, and leave the failure to surface as a FileNotFoundError "
            f"much later on.\n"
            f"The cause is almost always in the server's own output below "
            f"rather than in this process.\n"
            f"\n--- vLLM stdout (last 50 lines) ---\n{stdout_tail}\n"
            f"\n--- vLLM stderr (last 50 lines) ---\n{stderr_tail}"
        )

    @staticmethod
    def from_pretrained(
        model_name = "unsloth/Llama-3.1-8B-Instruct-unsloth-bnb-4bit",
        max_seq_length = 2048,
        gpu_memory_utilization = 0.9,
        float8_kv_cache = False,
        conservativeness = 1.0,
        token = None,
        **kwargs,
    ):
        return SyntheticDataKit(
            model_name = model_name,
            max_seq_length = max_seq_length,
            gpu_memory_utilization = gpu_memory_utilization,
            float8_kv_cache = float8_kv_cache,
            conservativeness = conservativeness,
            token = token,
            **kwargs,
        )

    @staticmethod
    def check_vllm_status(port = 8000, host = "localhost"):
        try:
            # requests has no default timeout, so a stalled server hung here.
            response = requests.get(f"http://{host}:{port}/metrics", timeout = 5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            # ConnectionError alone let a read timeout escape as a stray traceback out of the readiness loop.
            return False

    def cleanup(self):
        vllm_process = getattr(self, "vllm_process", None)
        if vllm_process is None:
            return

        # Cleared first: a second pass would destroy a torch.distributed group made since.
        self.vllm_process = None
        if hasattr(self, "_stop_server"):
            self._stop_server()
        else:
            _stop_vllm_server(vllm_process, os.getpid())
        for _ in range(10):
            clean_gpu_cache()
            gc.collect()

        if hasattr(self, "_delete_vllm"):
            self._delete_vllm(llm = None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()

    def __del__(self):
        self.cleanup()

    def chunk_data(self, filename = None):
        assert filename is not None
        assert os.path.exists(filename)
        assert hasattr(self, "tokenizer")
        if not hasattr(self, "max_seq_length"):
            raise RuntimeError("Please use SyntheticDataKit.from_pretrained(...) first!")
        if not hasattr(self, "overlap") or not hasattr(self, "max_generation_tokens"):
            raise RuntimeError("Please use prepare_qa_generation first!")

        with open(filename, "r", encoding = "utf-8") as f:
            text = f.read()

        max_tokens = (
            self.max_seq_length - self.max_generation_tokens * 2 - 128
        )  # -128 to reduce errors
        if max_tokens <= 5:
            raise RuntimeError("Generation length is way too long!")
        if max_tokens <= self.overlap:
            # Stride max_tokens - overlap must be positive, or the n_chunks computation below divides by zero or goes negative.
            raise RuntimeError(
                f"The chunk size (max_seq_length - 2 * max_generation_tokens - 128 = "
                f"{max_tokens}) must be larger than the overlap ({self.overlap}). "
                f"Reduce overlap or max_generation_tokens."
            )
        input_ids = self.tokenizer(text, add_special_tokens = False).input_ids

        length = len(input_ids)
        if length <= max_tokens:
            # Fits one window: the multi-chunk path would drop it or slice wrong tokens when shorter than overlap.
            boundaries = [[0, length]] if length > 0 else []
        else:
            # Overlapping chunks need ceil((length - overlap) / stride), not ceil(length / stride).
            n_chunks = int(np.ceil((length - self.overlap) / (max_tokens - self.overlap)))
            # Needs n_chunks + 1 boundary points: with n_chunks the [:-1]/[1:] pairing drops a range and leaves one oversized chunk over max_tokens.
            boundaries = np.ceil(np.linspace(0, length - self.overlap, n_chunks + 1)).astype(int)
            boundaries = np.stack((boundaries[:-1], (boundaries + self.overlap)[1:])).T
            boundaries = np.minimum(boundaries, length).tolist()

        filename, extension = os.path.splitext(filename)
        if filename.endswith("/"):
            filename = filename[:-1]

        decode_kwargs = {}
        if getattr(self.tokenizer, "clean_up_tokenization_spaces", False):
            decode_kwargs["clean_up_tokenization_spaces"] = False

        all_filenames = []
        previous_right = 0
        for left, right in boundaries:
            # Keep the previous window's unfinished character even when overlap is below 3 tokens.
            left = min(_character_cut(self.tokenizer, input_ids, left, 1), previous_right)
            right = _character_cut(self.tokenizer, input_ids, right)
            if left >= right:
                continue
            previous_right = right
            chunked_text = self.tokenizer.decode(input_ids[left:right], **decode_kwargs)
            new_filename = f"{filename}_{len(all_filenames)}{extension}"
            all_filenames.append(new_filename)
            with open(new_filename, "w", encoding = "utf-8") as f:
                f.write(chunked_text)
        return all_filenames

    def prepare_qa_generation(
        self,
        output_folder = "data",
        max_generation_tokens = 512,
        temperature = 0.7,
        top_p = 0.95,
        overlap = 64,
        default_num_pairs = 25,
        cleanup_threshold = 1.0,
        cleanup_batch_size = 4,
        cleanup_temperature = 0.3,
    ):
        assert hasattr(self, "model_name")
        assert hasattr(self, "max_seq_length")
        assert max_generation_tokens < self.max_seq_length

        locations = "pdf,html,youtube,docx,ppt,txt,output,generated,cleaned,final"
        locations = locations.split(",")
        for path in locations:
            os.makedirs(os.path.join(output_folder, path), exist_ok = True)

        self.max_generation_tokens = max_generation_tokens

        config = (
            synthetic_qa_config.replace("{data_output_location}", str(output_folder))
            .replace("{model_name}", str(self.model_name))
            .replace("{temperature}", str(temperature))
            .replace("{top_p}", str(top_p))
            .replace("{chunk_size}", str(self.max_seq_length - max_generation_tokens * 2 - 2))
            .replace("{overlap}", str(overlap))
            .replace("{max_tokens}", str(max_generation_tokens))
            .replace("{default_num_pairs}", str(default_num_pairs))
            .replace("{cleanup_threshold}", str(cleanup_threshold))
            .replace("{cleanup_batch_size}", str(cleanup_batch_size))
            .replace("{cleanup_temperature}", str(cleanup_temperature))
            .replace("{port}", str(self.port))
            .replace("{host}", self.client_host)
        )

        with open("synthetic_data_kit_config.yaml", "w", encoding = "utf-8") as f:
            f.write(config)

        self.overlap = overlap
