# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Serves the model's own in-process vLLM engine to TRL's AsyncGRPOTrainer over localhost HTTP.

__all__ = [
    "UnslothAsyncVLLMServer",
]

import copy
import hmac
import itertools
import json
import logging
import os
import secrets
import select
import shutil
import socket
import tempfile
import threading
import time
import uuid
import weakref
from concurrent.futures import Future, wait as _wait_futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Adapter ids of their own, so they never collide with the ids Unsloth's GRPOTrainer hands out.
_LORA_ID_BASE = 1_000_000
# Process-wide: the engine outlives each server, and vLLM ignores a re-added id it already holds.
_LORA_IDS = itertools.count(_LORA_ID_BASE)
# Every request is served by the newest adapter, so any number of named versions is servable.
_SERVABLE_LORAS = 1 << 20
_BATCH_WAIT_S = 0.0005
_DISCONNECT_POLL_S = 0.25


def _inplace_lora():
    # With max_loras=1, a new adapter id per sync would stall new requests behind stragglers.
    return os.environ.get("UNSLOTH_ASYNC_GRPO_INPLACE_LORA", "1") != "0"


def _tensor_sync():
    # 0 makes vLLM load each synced adapter from TRL's safetensors files.
    return os.environ.get("UNSLOTH_ASYNC_GRPO_TENSOR_SYNC", "1") != "0"


def _tensor_request_builder():
    # Avoids zoo's merged-rollout branch, which cannot serve a continuously stepping engine.
    try:
        from unsloth_zoo.vllm_utils import _build_lora_request
    except Exception:
        return None
    return _build_lora_request


def _vllm_request_loader(model_ref, load_lora):
    # Zoo's merged-rollout request only loads via LLM.generate, but this engine drives llm_engine.
    def load(path, lora_request_id = None):
        lora = load_lora(path, lora_request_id = lora_request_id)
        if not getattr(lora, "_unsloth_merged", False):
            return lora
        build, model = _tensor_request_builder(), model_ref()
        if build is None or model is None:
            raise RuntimeError(
                "Unsloth: load_lora returned a merged-rollout request the vLLM engine cannot load."
            )
        return build(model, path, False, lora_request_id)

    return load


# Caps the device staging per host transfer: an adapter can reach GBs (expert LoRA).
_SNAPSHOT_PACK_BYTES = 64 << 20


def _host_snapshot(tensors, dtype = None):
    """Snapshot built outside inference mode: vLLM scales LoRA B in place, which inference tensors refuse."""
    import torch
    with torch.inference_mode(False), torch.no_grad():
        groups = {}
        for name, tensor in tensors.items():
            tensor = tensor.detach()
            target = dtype if dtype is not None and tensor.is_floating_point() else tensor.dtype
            groups.setdefault((tensor.device, target), []).append((name, tensor))
        out = {}
        for (device, target), items in groups.items():
            if device.type == "cpu":
                # torch.cat returns a fresh buffer, so the snapshot never aliases the live weights.
                flat = torch.cat([tensor.reshape(-1).to(target) for _, tensor in items])
            else:
                total = sum(tensor.numel() for _, tensor in items)
                limit = max(
                    _SNAPSHOT_PACK_BYTES // target.itemsize,
                    max(tensor.numel() for _, tensor in items),
                )
                flat = torch.empty(total, dtype = target, device = "cpu")
                staging = torch.empty(min(limit, total), dtype = target, device = device)
                start = size = 0
                for _, tensor in items:
                    if size + tensor.numel() > limit:
                        flat[start : start + size].copy_(staging[:size])
                        start, size = start + size, 0
                    staging[size : size + tensor.numel()].view(tensor.shape).copy_(tensor)
                    size += tensor.numel()
                if size:
                    flat[start : start + size].copy_(staging[:size])
                del staging
            offset = 0
            for name, tensor in items:
                size = tensor.numel()
                out[name] = flat[offset : offset + size].view(tensor.shape)
                offset += size
        return {name: out[name] for name in tensors}


def _upload_copy(lora):
    """vLLM scales LoRA B in place, so upload a copy and keep the retained snapshot unscaled."""
    tensors = getattr(lora, "lora_tensors", None)
    if not tensors:
        return lora
    upload = copy.copy(lora)
    upload.lora_tensors = _host_snapshot(tensors)
    return upload


def _pause_on_sync():
    # 1 stops decoding from TRL's /pause to its /resume, as `vllm serve` does.
    return os.environ.get("UNSLOTH_ASYNC_GRPO_PAUSE_ON_SYNC", "0") == "1"


def _prefix_cache_syncs():
    # Above 1, cached KV may come from other adapter versions in the same epoch.
    value = os.environ.get("UNSLOTH_ASYNC_GRPO_PREFIX_CACHE_SYNCS", "1").strip()
    try:
        syncs = int(value)
    except ValueError:
        syncs = 0
    if syncs < 1:
        logger.warning(
            f"Unsloth: UNSLOTH_ASYNC_GRPO_PREFIX_CACHE_SYNCS={value!r} is not a positive integer, using 1."
        )
        return 1
    return syncs


def _abort_disconnected():
    # 0 keeps decoding a completion after its client hung up.
    return os.environ.get("UNSLOTH_ASYNC_GRPO_ABORT_DISCONNECTED", "1") != "0"


def _client_gone(connection):
    """True once the peer closed its end: readable with nothing to read (EOF) or a socket error."""
    try:
        # select raises ValueError for descriptors >= FD_SETSIZE (1024), common in a vLLM process.
        if hasattr(select, "poll"):
            poller = select.poll()
            poller.register(connection, select.POLLIN)
            if not poller.poll(0):
                return False
        elif not select.select([connection], [], [], 0)[0]:
            return False
        return connection.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


_NONFINITE_LOGPROBS = [0]


def _logprob(value):
    # Clamp -inf to vLLM's OpenAI-server floor; NaN/+inf would poison TRL's importance ratios.
    value = float(getattr(value, "logprob", value))
    if value != value or value == float("inf"):
        _NONFINITE_LOGPROBS[0] += 1
        raise ValueError(f"Unsloth: vLLM returned a non-finite logprob ({value}).")
    return max(value, -9999.0)


def _sampled_logprob(logprobs, position, token_id):
    # Another token's logprob would corrupt TRL's importance ratio, so refuse to substitute it.
    entry = logprobs[position]
    if token_id not in entry:
        raise ValueError(
            f"Unsloth: vLLM returned no logprob for sampled token {token_id} at position {position}."
        )
    return _logprob(entry[token_id])


def _top_logprobs(entry, num_top_logprobs):
    # Keyed "token_id:<id>" as TRL's `_by_token_id` parses.
    return {
        f"token_id:{token_id}": _logprob(value)
        for i, (token_id, value) in enumerate(entry.items())
        if i <= num_top_logprobs
    }


def _scheduler(llm_engine):
    # In-process V1 engine: LLMEngine -> InprocClient -> EngineCore.
    core = getattr(llm_engine, "engine_core", None)
    core = getattr(core, "engine_core", core)
    return getattr(core, "scheduler", None)


def _track_preemptions(scheduler):
    # Bank per-request counts on free so the total stays monotonic; vLLM's own metric needs log_stats.
    if scheduler is None or hasattr(scheduler, "_unsloth_preemptions_freed"):
        return
    free_blocks = getattr(scheduler, "_free_blocks", None)
    if free_blocks is None or not isinstance(getattr(scheduler, "requests", None), dict):
        return

    def _free_blocks(request, *args, **kwargs):
        result = free_blocks(request, *args, **kwargs)
        scheduler._unsloth_preemptions_freed += getattr(request, "num_preemptions", 0) or 0
        return result

    scheduler._unsloth_preemptions_freed = 0
    scheduler._free_blocks = _free_blocks


def _preemptions(scheduler):
    freed = getattr(scheduler, "_unsloth_preemptions_freed", None)
    if freed is None:
        return None
    live = sum(
        getattr(request, "num_preemptions", 0) or 0 for request in scheduler.requests.values()
    )
    return freed + live


class _Engine:
    """Owns the vLLM engine on one thread; every engine call happens there."""

    def __init__(
        self,
        llm,
        load_lora,
        sampling_params = None,
    ):
        if sampling_params is None:
            from vllm import SamplingParams as sampling_params
        self.sampling_params = sampling_params
        self.llm = llm
        self.engine = llm.llm_engine
        self.load_lora = load_lora
        self.defaults = llm.get_default_sampling_params()
        self.cv = threading.Condition()
        self.pending = []
        self.commands = []
        self.active = {}
        self.paused = False
        self.pause_on_sync = _pause_on_sync()
        self.syncing = False
        self.stopping = False
        self.loras = {}
        self.newest = None
        self.lora_holds = {}
        self.inplace = _inplace_lora()
        # With distinct ids vLLM may lazily reload an evicted version, and each tensor load scales B in place.
        self.tensor_sync = _tensor_sync() and self.inplace
        # (path, LoRARequest) snapshotted by `stage` for the next load of that path; guarded by `cv`.
        self.staged = None
        # Allocated once here: the trainer thread stages under this id while the engine thread loads it.
        self.slot_id = next(_LORA_IDS) if self.inplace else None
        self.slot_version = 0
        self.prefix_cache_syncs = _prefix_cache_syncs()
        if self.prefix_cache_syncs > 1:
            logger.info(
                f"Unsloth: AsyncGRPO keeps the vLLM prefix cache for {self.prefix_cache_syncs} weight syncs."
                if self.inplace
                else "Unsloth: UNSLOTH_ASYNC_GRPO_PREFIX_CACHE_SYNCS has no effect with UNSLOTH_ASYNC_GRPO_INPLACE_LORA=0: "
                "each adapter version has its own id, so vLLM keeps a separate prefix cache per version."
            )
        self.aborted = None
        self.stats = {
            "requests": 0,
            "tokens": 0,
            "steps": 0,
            "step_s": 0.0,
            "max_batch": 0,
            "syncs": 0,
            "sync_steps": 0,
            "tensor_syncs": 0,
        }
        try:
            _track_preemptions(_scheduler(self.engine))
        except Exception as error:
            logger.info(f"Unsloth: vLLM preemptions will not be reported: {error}")
        self.thread = threading.Thread(
            target = self._run, name = "unsloth-async-grpo-vllm", daemon = True
        )
        self.thread.start()

    # Called from HTTP threads.
    def submit(self, prompt_ids, params, model):
        future = Future()
        with self.cv:
            if self.stopping:
                raise RuntimeError("Unsloth: the in-process vLLM server is stopped.")
            self.pending.append((prompt_ids, params, model, future))
            self.cv.notify()
        return future

    def call(self, fn):
        future = Future()
        with self.cv:
            if self.stopping:
                raise RuntimeError("Unsloth: the in-process vLLM server is stopped.")
            self.commands.append((fn, future))
            self.cv.notify()
        return future.result()

    def cancel(self, future):
        """Drops the request behind `future` (its client hung up); never blocks the HTTP thread."""
        error = RuntimeError("Unsloth: generation aborted because the client disconnected.")
        with self.cv:
            for index, item in enumerate(self.pending):
                if item[-1] is future:
                    del self.pending[index]
                    break
            else:
                if not self.stopping:
                    self.commands.append((lambda: self._abort(future, error), Future()))
                    self.cv.notify()
                return
        if not future.done():
            future.set_exception(error)

    def stop(self):
        with self.cv:
            self.stopping = True
            self.staged = None
            self.cv.notify()
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout = 60)

    # Engine thread only.
    def _run(self):
        while True:
            with self.cv:
                while not (
                    self.stopping
                    or self.commands
                    or (not self.paused and (self.pending or self.active))
                ):
                    self.cv.wait()
                if self.stopping:
                    break
                commands, self.commands = self.commands, []
                pending = []
                if not self.paused:
                    pending, self.pending = self.pending, []
            for fn, future in commands:
                try:
                    future.set_result(fn())
                except BaseException as error:
                    future.set_exception(error)
            if self.aborted is not None:
                # Requests taken from the queue alongside an abort never reach the engine.
                for item in pending:
                    item[-1].set_exception(self.aborted)
                pending, self.aborted = [], None
            for item in pending:
                self._admit(*item)
            if self.paused or not self.active:
                continue
            started = time.perf_counter()
            batch = len(self.active)
            try:
                outputs = self.engine.step()
            except BaseException as error:
                self._fail_active(error)
                continue
            with self.cv:
                # Releases the GIL so the HTTP thread can hand over requests that arrived during the step.
                if not (self.pending or self.commands or self.stopping):
                    self.cv.wait(_BATCH_WAIT_S)
            stats = self.stats
            stats["steps"] += 1
            stats["step_s"] += time.perf_counter() - started
            stats["max_batch"] = max(stats["max_batch"], batch)
            if self.syncing:
                stats["sync_steps"] += 1
            for output in outputs:
                if output.finished and output.request_id in self.active:
                    future, lora_id = self.active.pop(output.request_id)
                    self._release(lora_id)
                    stats["requests"] += 1
                    stats["tokens"] += len(output.outputs[0].token_ids)
                    future.set_result(output)
        self._fail_active(RuntimeError("Unsloth: the in-process vLLM server stopped."))
        with self.cv:
            pending, self.pending = self.pending, []
            # A command queued before `stop` would otherwise leave its caller blocked in `call` forever.
            commands, self.commands = self.commands, []
            self.staged = None
        for item in pending:
            item[-1].set_exception(RuntimeError("Unsloth: the in-process vLLM server stopped."))
        for _, future in commands:
            if not future.done():
                future.set_exception(RuntimeError("Unsloth: the in-process vLLM server stopped."))
        for name in list(self.loras):
            self.remove_adapter(name)

    def _admit(self, prompt_ids, params, model, future):
        request_id = uuid.uuid4().hex
        lora = self._lora_for(model)
        prompt = {"prompt_token_ids": prompt_ids}
        if lora is not None and lora.lora_int_id == self.slot_id:
            # Prefix cache keys on adapter name; salt by version epoch so other-weight KV is not reused.
            epoch = self.slot_version // self.prefix_cache_syncs
            prompt["cache_salt"] = f"unsloth-lora-{self.slot_id}-v{epoch}"
        try:
            sampling = self.sampling_params(**{**self._default_kwargs(), **params})
            self.engine.add_request(request_id, prompt, sampling, lora_request = lora)
        except BaseException as error:
            future.set_exception(error)
            return
        lora_id = lora.lora_int_id if lora is not None else None
        if lora_id is not None:
            self.hold_lora(lora_id)
        self.active[request_id] = (future, lora_id)

    def _default_kwargs(self):
        # As `vllm serve` fills unset fields, minus min_p, which TRL omits unless set.
        names = ("temperature", "top_p", "top_k", "repetition_penalty")
        return {
            name: getattr(self.defaults, name) for name in names if hasattr(self.defaults, name)
        }

    def _lora_for(self, model):
        # The newest adapter is never staler than the version the rollout named, and this keeps one adapter active.
        if self.newest is None:
            return None
        return self.loras[self.newest]

    def hold_lora(self, lora_id):
        self.lora_holds.setdefault(lora_id, [False, 0])[1] += 1

    def _release(self, lora_id):
        if lora_id is None or lora_id not in self.lora_holds:
            return
        state = self.lora_holds[lora_id]
        state[1] -= 1
        self._maybe_remove(lora_id)

    def _maybe_remove(self, lora_id):
        state = self.lora_holds.get(lora_id)
        if state is None or not state[0] or state[1] > 0:
            return
        del self.lora_holds[lora_id]
        try:
            self.engine.remove_lora(lora_id)
        except Exception as error:
            logger.info(f"Unsloth: could not remove LoRA {lora_id} from vLLM: {error}")

    def _abort(self, future, error):
        # A request that finished meanwhile is no longer active, so this is a no-op for it.
        for request_id, (active_future, lora_id) in list(self.active.items()):
            if active_future is future:
                del self.active[request_id]
                try:
                    self.engine.abort_request([request_id])
                except Exception as abort_error:
                    logger.info(
                        f"Unsloth: could not abort vLLM request {request_id}: {abort_error}"
                    )
                self._release(lora_id)
                if not future.done():
                    future.set_exception(error)
                return True
        return False

    def _fail_active(self, error):
        active, self.active = self.active, {}
        if active:
            try:
                self.engine.abort_request(list(active))
            except Exception:
                pass
        for future, lora_id in active.values():
            if not future.done():
                future.set_exception(error)
            if lora_id is not None and lora_id in self.lora_holds:
                self.lora_holds[lora_id][1] -= 1
                self._maybe_remove(lora_id)

    # Called from the trainer thread while the engine keeps stepping.
    def stage(self, path, lora):
        with self.cv:
            if self.stopping or not self.tensor_sync:
                return False
            self.staged = (path, lora)
            return True

    def discard_staged(self):
        # A newer save of the owning model supersedes any pending snapshot, also when it falls back to files.
        with self.cv:
            self.staged = None

    def _staged_for(self, path):
        with self.cv:
            staged = self.staged
        if staged is None or staged[0] != path or staged[1].lora_int_id != self.slot_id:
            return None
        return staged

    def _consume(self, staged):
        # Called only after vLLM accepted the load, so a failed load keeps the staged version.
        with self.cv:
            if self.staged is staged:
                self.staged = None
        self.stats["tensor_syncs"] += 1

    # Commands (run on the engine thread through `call`).
    def add_adapter(self, name, path):
        if self.inplace:
            return self._overwrite_slot(name, path)
        lora_id = next(_LORA_IDS)
        lora = self.load_lora(path, lora_request_id = lora_id)
        # Load now, while the trainer waits on this sync, not lazily on the first request.
        self.engine.add_lora(lora)
        self.loras[name] = lora
        self.newest = name
        self.lora_holds.setdefault(lora.lora_int_id, [False, 0])
        return lora.lora_int_id

    def _reload_slot(self, lora, previous):
        # vLLM's LoRA manager skips held ids, so remove and re-add between engine steps.
        loaded = self.slot_id in self.lora_holds
        if loaded:
            self.engine.remove_lora(self.slot_id)
        try:
            self.engine.add_lora(_upload_copy(lora))
        except BaseException:
            # vLLM registers the id before writing layers; re-adding a registered id re-activates that adapter.
            try:
                self.engine.remove_lora(self.slot_id)
            except Exception:
                pass
            if loaded and previous is not None:
                # Requests in flight still name the slot: put the previous version back.
                self.engine.add_lora(_upload_copy(previous))
            raise
        self.slot_version += 1

    def _overwrite_slot(self, name, path):
        staged = self._staged_for(path)
        if staged is not None:
            lora = staged[1]
        else:
            lora = self.load_lora(path, lora_request_id = self.slot_id)
        self._reload_slot(lora, self.loras.get(self.newest) if self.newest is not None else None)
        if staged is not None:
            self._consume(staged)
        self.loras[name] = lora
        self.newest = name
        self.lora_holds.setdefault(self.slot_id, [False, 0])[0] = False
        return self.slot_id

    def remove_adapter(self, name):
        lora = self.loras.get(name)
        if lora is None:
            return False
        was_newest = self.newest == name
        remaining = [other for other in self.loras if other != name]
        if lora.lora_int_id == self.slot_id and remaining:
            # Reload before touching the registry: a failed reload puts this version back in the slot.
            if was_newest:
                self._reload_slot(self.loras[remaining[-1]], lora)
                self.newest = remaining[-1]
            del self.loras[name]
            return True
        del self.loras[name]
        if was_newest:
            self.newest = remaining[-1] if remaining else None
        state = self.lora_holds.setdefault(lora.lora_int_id, [False, 0])
        state[0] = True
        self._maybe_remove(lora.lora_int_id)
        return True

    def load(self):
        scheduler = _scheduler(self.engine)
        waiting = len(self.pending)
        usage = running = preemptions = None
        if scheduler is not None:
            try:
                usage = float(scheduler.kv_cache_manager.usage)
                running = len(scheduler.running)
                waiting += len(scheduler.waiting) + len(getattr(scheduler, "skipped_waiting", ()))
            except Exception:
                usage = running = None
            try:
                preemptions = _preemptions(scheduler)
            except Exception:
                preemptions = None
        if running is None:
            running = len(self.active)
        return {
            "usage": usage,
            "running": running,
            "waiting": waiting,
            "preemptions": preemptions,
            "stats": dict(self.stats),
        }

    def set_paused(self, paused):
        self.paused = paused
        return True

    def begin_sync(self):
        # Decoding continues on the previous adapter: the load runs between engine steps with rollback.
        self.syncing = True
        self.stats["syncs"] += 1
        if self.pause_on_sync:
            self.paused = True
        return True

    def end_sync(self):
        self.syncing = False
        self.paused = False
        return True

    def abort_all(self):
        error = RuntimeError("Unsloth: generation aborted when training ended.")
        with self.cv:
            pending, self.pending = self.pending, []
        for item in pending:
            item[-1].set_exception(error)
        self.aborted = error
        self._fail_active(error)
        return True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "UnslothAsyncVLLM"

    def log_message(self, *args):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The rollout process exits with requests in flight when training ends.
            self.close_connection = True

    def _route(self):
        # Any local process can reach 127.0.0.1, so the URL carries a per-run secret: "/<token>/<endpoint>".
        _, _, rest = urlparse(self.path).path.partition("/")
        token, slash, path = rest.partition("/")
        if not slash or not hmac.compare_digest(token.encode(), self.server.owner._token.encode()):
            return None
        return "/" + path

    def do_GET(self):
        path = self._route()
        if path is None:
            return self._send(404, {"error": "not found"})
        if path == "/metrics":
            return self._send_text(*self.server.owner.metrics())
        self._send(*self.server.owner.get(path))

    def _send_text(self, code, text):
        body = text.encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_POST(self):
        owner = self.server.owner
        length = int(self.headers.get("Content-Length") or 0)
        path = self._route()
        if path is None:
            self.close_connection = True
            return self._send(404, {"error": "not found"})
        # TRL sends JSON or no body; a browser can POST text/plain cross-origin without a preflight.
        content_type = self.headers.get("Content-Type")
        if content_type and content_type.split(";")[0].strip().lower() != "application/json":
            self.close_connection = True
            return self._send(415, {"error": "Content-Type must be application/json"})
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        except ValueError as error:
            return self._send(400, {"error": f"bad JSON: {error}"})
        if path == "/v1/completions":
            try:
                future = owner.start(body)
                if _abort_disconnected():
                    while not _wait_futures([future], timeout = _DISCONNECT_POLL_S).done:
                        if _client_gone(self.connection):
                            owner.engine.cancel(future)
                            self.close_connection = True
                            return
                output = future.result()
                return self._send(200, owner.finish(output, body.get("logprobs")))
            except Exception as error:
                return self._send(400, {"error": f"{type(error).__name__}: {error}"})
        self._send(*owner.post(path, body))


class _Server(ThreadingHTTPServer):
    # Backlog of 5 is too small: each in-flight completion is its own connection, reset on overflow.
    request_queue_size = 1024
    daemon_threads = True


class UnslothAsyncVLLMServer:
    """Serves `model.vllm_engine` to TRL's AsyncGRPOTrainer on 127.0.0.1."""

    def __init__(
        self,
        model,
        model_name = None,
        sampling_params = None,
    ):
        llm = model.vllm_engine
        self.vllm_config = llm.llm_engine.vllm_config
        self.max_model_len = self.vllm_config.model_config.max_model_len
        self.max_num_seqs = self.vllm_config.scheduler_config.max_num_seqs
        self.model_name = model_name or getattr(
            getattr(model, "config", None), "_name_or_path", "model"
        )
        load_lora = getattr(model, "load_lora", None)
        if load_lora is None:
            raise ValueError(
                "Unsloth: AsyncGRPOTrainer with fast_inference=True needs a LoRA model from get_peft_model."
            )
        _keep_awake(llm)
        try:
            self._model = weakref.ref(model)
        except TypeError:
            self._model = lambda: None
        # Private directory: never derive it from TRL's output directory, which others may be able to write.
        self._tensor_dir = None
        self._tensor_lock = threading.Lock()
        self.engine = _Engine(llm, _vllm_request_loader(self._model, load_lora), sampling_params)
        self.stop_token_ids = []
        self.stopped = False
        self._token = secrets.token_urlsafe(32)
        self.url = f"http://127.0.0.1:{self._serve()}/{self._token}"

    def _serve(self):
        httpd = _Server(("127.0.0.1", 0), _Handler)
        httpd.owner = self
        self._thread = threading.Thread(
            target = httpd.serve_forever, name = "unsloth-async-grpo-http", daemon = True
        )
        self._thread.start()

        def shutdown():
            httpd.shutdown()
            httpd.server_close()

        self._shutdown = shutdown
        return httpd.server_address[1]

    def server_info(self):
        lora_config = self.vllm_config.lora_config
        model_config = self.vllm_config.model_config
        return {
            "model_config": {
                "dtype": str(model_config.dtype),
                # TRL >= 1.19 refuses score centering with temperature scaling unless these are processed logprobs.
                "logprobs_mode": str(getattr(model_config, "logprobs_mode", "raw_logprobs")),
                # No candidate sets and no /inference/v1/generate here; rl.py rejects top_k / top_p up front.
                "return_sampling_mask": False,
            },
            "lora_config": None
            if lora_config is None
            else {
                "max_lora_rank": lora_config.max_lora_rank,
                "max_loras": _SERVABLE_LORAS,
            },
            "parallel_config": {"data_parallel_size": 1},
        }

    def get(self, path):
        if path == "/health":
            return 200, {"status": "ok"}
        if path == "/v1/models":
            model = {"id": self.model_name, "object": "model", "max_model_len": self.max_model_len}
            return 200, {"object": "list", "data": [model]}
        if path == "/server_info":
            return 200, {"vllm_config": self.server_info()}
        if path == "/get_world_size":
            return 200, {"world_size": 1}
        return 404, {"error": f"unknown path {path}"}

    def kv_cache_size_tokens(self):
        cache_config = getattr(self.vllm_config, "cache_config", None)
        tokens = getattr(cache_config, "kv_cache_size_tokens", None)
        if tokens is None:
            blocks = getattr(cache_config, "num_gpu_blocks", None)
            block_size = getattr(cache_config, "block_size", None)
            if blocks and block_size:
                tokens = blocks * block_size
        return tokens

    def metrics(self):
        # Prometheus lines TRL >= 1.17 parses for its KV cap.
        try:
            load = self.engine.call(self.engine.load)
        except Exception as error:
            return 503, f"# {type(error).__name__}: {error}\n"
        name = str(self.model_name).replace("\\", "").replace('"', "")
        labels = f'engine="0",model_name="{name}"'
        lines = []
        tokens = self.kv_cache_size_tokens()
        if tokens:
            lines.append(
                f'vllm:cache_config_info{{{labels},kv_cache_size_tokens="{int(tokens)}"}} 1.0'
            )
        if load["usage"] is not None:
            lines.append(f"vllm:kv_cache_usage_perc{{{labels}}} {load['usage']}")
        lines.append(f"vllm:num_requests_running{{{labels}}} {float(load['running'])}")
        lines.append(f"vllm:num_requests_waiting{{{labels}}} {float(load['waiting'])}")
        if load["preemptions"] is not None:
            lines.append(f"vllm:num_preemptions_total{{{labels}}} {float(load['preemptions'])}")
        stats = load["stats"]
        for name, key in (
            ("requests_finished_total", "requests"),
            ("generation_tokens_total", "tokens"),
            ("engine_steps_total", "steps"),
            ("engine_step_seconds_total", "step_s"),
            ("engine_max_batch", "max_batch"),
            ("syncs_total", "syncs"),
            ("sync_steps_total", "sync_steps"),
            ("tensor_syncs_total", "tensor_syncs"),
        ):
            lines.append(f"unsloth:async_grpo_{name}{{{labels}}} {float(stats[key])}")
        lines.append(
            f"unsloth:async_grpo_nonfinite_logprobs_total{{{labels}}} {float(_NONFINITE_LOGPROBS[0])}"
        )
        return 200, "\n".join(lines) + "\n"

    def post(self, path, body):
        engine = self.engine
        commands = {
            "/v1/load_lora_adapter": lambda: engine.add_adapter(
                body["lora_name"], body["lora_path"]
            ),
            "/v1/unload_lora_adapter": lambda: engine.remove_adapter(body.get("lora_name")),
            "/pause": engine.begin_sync,
            "/resume": engine.end_sync,
        }
        if path not in commands:
            return 404, {"error": f"unknown path {path}"}
        try:
            engine.call(commands[path])
        except Exception as error:
            return 400, {"error": f"{type(error).__name__}: {error}"}
        return 200, {"status": "ok"}

    def start(self, body):
        prompt = body["prompt"]
        if not (isinstance(prompt, list) and all(isinstance(x, int) for x in prompt)):
            raise ValueError("Unsloth: the in-process vLLM server takes token-id prompts only.")
        params = {"n": 1, "max_tokens": body.get("max_tokens"), "detokenize": False}
        for name in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed"):
            if body.get(name) is not None:
                params[name] = body[name]
        # TRL >= 1.20 sends its EOS ids, end-of-turn included (#8566).
        stop_token_ids = [*(body.get("stop_token_ids") or ()), *self.stop_token_ids]
        if stop_token_ids:
            params["stop_token_ids"] = list(dict.fromkeys(int(x) for x in stop_token_ids))
        if body.get("logprobs") is not None:
            params["logprobs"] = int(body["logprobs"])
            self._allow_logprobs(params["logprobs"])
        return self.engine.submit(prompt, params, body.get("model"))

    def _allow_logprobs(self, num_logprobs):
        # Engine is built with max_logprobs=0; TRL >= 1.17 asks for top-k (checked only at add_request).
        model_config = getattr(self.vllm_config, "model_config", None)
        limit = getattr(model_config, "max_logprobs", None)
        if limit is not None and limit != -1 and num_logprobs > limit:
            model_config.max_logprobs = num_logprobs

    @staticmethod
    def finish(output, num_top_logprobs = None):
        completion = output.outputs[0]
        token_ids = list(completion.token_ids)
        logprobs = None
        if completion.logprobs is not None:
            logprobs = {
                "token_logprobs": [
                    _sampled_logprob(completion.logprobs, i, t) for i, t in enumerate(token_ids)
                ]
            }
            if num_top_logprobs is not None:
                # TRL >= 1.17 reads them for score centering (`num_sampler_logprobs`).
                logprobs["top_logprobs"] = [
                    _top_logprobs(completion.logprobs[i], int(num_top_logprobs))
                    for i in range(len(token_ids))
                ]
        choice = {
            "index": 0,
            "text": "",
            "token_ids": token_ids,
            "finish_reason": completion.finish_reason,
            "logprobs": logprobs,
        }
        return {"id": output.request_id, "object": "text_completion", "choices": [choice]}

    def discard_staged(self, model):
        """Saving `model` writes files newer than any pending snapshot."""
        if model is self._model():
            self.engine.discard_staged()

    def stage_adapter(self, model, adapter_name, dest_dir):
        """Snapshots the adapter for its next load; returns False when TRL must save the files as usual."""
        engine = self.engine
        if self.stopped or model is not self._model():
            return False
        # Drop the older snapshot first, so declining below leaves TRL's fresh files as the only source.
        engine.discard_staged()
        if not engine.tensor_sync or not isinstance(dest_dir, str):
            return False
        if adapter_name != "default" or set(getattr(model, "peft_config", None) or ()) != {
            "default"
        }:
            return False
        build = _tensor_request_builder()
        if build is None:
            return False
        import torch

        dtype = getattr(getattr(self.vllm_config, "lora_config", None), "lora_dtype", None)
        try:
            with self._tensor_lock:
                if self.stopped:
                    return False
                if self._tensor_dir is None:
                    self._tensor_dir = tempfile.mkdtemp(prefix = "unsloth-async-grpo-lora-")
                lora = build(model, self._tensor_dir, True, engine.slot_id)
            if lora is None or not getattr(lora, "lora_tensors", None):
                return False
            # What a load from TRL's files gives vLLM: the values at save time, cast to the LoRA dtype.
            lora.lora_tensors = _host_snapshot(
                lora.lora_tensors, dtype if isinstance(dtype, torch.dtype) else None
            )
        except Exception as error:
            logger.warning(
                f"Unsloth: syncing the adapter through files instead of tensors for the rest of this run: {error}"
            )
            engine.tensor_sync = False
            return False
        return engine.stage(dest_dir, lora)

    def abort_all(self):
        if not self.stopped:
            self.engine.call(self.engine.abort_all)

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        try:
            self.engine.stop()
            self._shutdown()
        finally:
            with self._tensor_lock:
                tensor_dir, self._tensor_dir = self._tensor_dir, None
            if tensor_dir is not None:
                shutil.rmtree(tensor_dir, ignore_errors = True)


def _keep_awake(llm):
    # Async generation overlaps training, so a standby engine must stay awake for the whole run.
    try:
        if llm.llm_engine.is_sleeping():
            llm.wake_up()
    except Exception as error:
        logger.info(f"Unsloth: could not check vLLM sleep state: {error}")
