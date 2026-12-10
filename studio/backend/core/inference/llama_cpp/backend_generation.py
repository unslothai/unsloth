# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LlamaCppBackend: message building and generation."""

from core.inference.answer_stops import usage_at_answer_stop
import contextlib
import httpx
import json
import re
import socket
import subprocess
import sys
import threading
import time

from typing import (
    Callable,
    Generator,
    Optional,
    Union,
)
from core.inference.http_stream import SSE_LINE_END
from core.inference.llama_server_args import _flag_name
from core.inference.tool_call_parser import (
    parse_tool_calls_from_text as _shared_parse_tool_calls_from_text,
)
from core.inference.context_window import estimate_messages_tokens_dense
from utils.first_token_timeout import (
    finish_first_token_wait,
    socket_timeout,
    start_first_token_wait,
)
from core.inference.stream_errors import (
    is_tool_parse_rejection,
    stream_error_from_chunk,
)
from dataclasses import replace
from core.inference.marco_reasoning import (
    MARCO_ANSWER_GRAMMAR,
    is_marco_deepresearch,
    repair_marco_reasoning_stream,
    with_marco_answer_boundary,
)
from core.inference.stream_errors import stopping_word_from_chunk
from .compaction import (
    _DEFAULT_FIRST_TOKEN_TIMEOUT_S,
    _DEFAULT_MAX_TOKENS_FLOOR,
    _archive_and_recall,
    _backend_supports_tools,
    _boundary_metadata,
    _can_reset_epoch,
    _compaction_fit_kwargs,
    _compaction_reporter,
    _conversation_recall_reserve,
    _fit_with_instruction_pins,
    _keeps_compaction_boundary,
    _records_boundary,
    _retrieval_budget,
    _sticky_compaction_details,
)
from .core_types import (
    _ANSWER_STOPS_RELEASED,
    _answer_stops_release,
    _DEVICE_LOST_LOG_GRACE_S,
    _GPU_OOM_HEADROOM_MAX_STRIKES,
    _GPU_OOM_HEADROOM_STEP_MIB,
    _LlamaStreamCancelled,
    _TERMINAL_RETIREMENT_HOOKS,
    _apply_seeded_llama_request,
    _automatic_recovery_load,
    _is_gpu_device_lost,
    _report_stopping_word,
)
from .draft_args import (
    _extra_args_mtp_draft_path,
)
from .launch_flags import (
    _child_spec_env,
)
from .launch_support import (
    _local_ssl_context,
)
from .log import (
    logger,
)
from .memory_policy import (
    _extra_args_set_spec_type,
)
from .server_log import (
    _LOG_LEVEL_TOKEN_RE,
)
from .spec_args import (
    _canonicalize_spec_mode,
)
from .timings import (
    _backfill_usage_from_timings,
    _llama_chunk_has_generated_output,
    _perf_callback_wants_timings,
    _report_live_llama_timings,
    _with_reasoning_tokens,
)
from .tool_loop_text import (
    _DEFAULT_STREAM_STALL_TIMEOUT_S,
    _RESPAWN_REAP_GRACE_S,
    _finalize_reasoning_only_cumulative,
    _quote_cut_event,
    _with_template_extras,
)


class _GenerationMixin:
    # ── Message building (OpenAI format) ──────────────────────────

    @staticmethod
    def _parse_tool_calls_from_text(
        content: str,
        *,
        allow_incomplete: bool = True,
        enabled_tool_names: Optional[set] = None,
    ) -> list[dict]:
        """Wrapper around the shared parser; ``enabled_tool_names`` gates the markerless bare-JSON form."""
        return _shared_parse_tool_calls_from_text(
            content,
            allow_incomplete = allow_incomplete,
            enabled_tool_names = enabled_tool_names,
        )

    @staticmethod
    def _build_openai_messages(messages: list[dict], image_b64: Optional[str] = None) -> list[dict]:
        """Build OpenAI-format messages, optionally injecting an image_url part
        into the last user message for vision models. As-is if no image."""
        if not image_b64:
            return messages

        result = [msg.copy() for msg in messages]
        last_user_idx = None
        for i, msg in enumerate(result):
            if msg["role"] == "user":
                last_user_idx = i

        if last_user_idx is not None:
            text_content = result[last_user_idx].get("content", "")
            result[last_user_idx]["content"] = [
                {"type": "text", "text": text_content},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_b64}",
                    },
                },
            ]

        return result

    # ── Generation (proxy to llama-server) ────────────────────────

    def _repair_marco_reasoning(self, payload: dict) -> bool:
        if getattr(self, "_chat_template_override", None) or payload.get("continue_final_message"):
            return False
        kwargs = payload.get("chat_template_kwargs") or {}
        if not kwargs.get("enable_thinking", getattr(self, "_reasoning_default", True)):
            return False
        return is_marco_deepresearch(getattr(self, "_gguf_name", None)) or is_marco_deepresearch(
            getattr(self, "_model_identifier", None)
        )

    @contextlib.contextmanager
    def _open_stream(self, url: str, payload: dict, cancel_event):
        """Polls cancel_event between short reads (Windows will not wake a blocked recv); re-reads the live read timeout per call; httpcore snapshots it at body start"""
        from core.inference.mcp_images import prepare_image_turn_boundaries

        if "messages" in payload:
            payload = {
                **payload,
                "messages": prepare_image_turn_boundaries(
                    payload["messages"],
                    getattr(self, "_chat_template_override", None)
                    or getattr(self, "_chat_template", None),
                ),
            }
        from core.rag.conversation_archive import inference_running

        stream_timeout = httpx.Timeout(connect = 10, read = 0.5, write = 10, pool = 10)
        with (
            inference_running(),
            httpx.Client(
                timeout = stream_timeout,
                limits = httpx.Limits(max_keepalive_connections = 0),
                trust_env = False,
                verify = _local_ssl_context(),
            ) as client,
        ):
            first_token_deadline = start_first_token_wait()
            with self._stream_with_retry(
                client,
                url,
                payload,
                cancel_event,
                headers = self._auth_headers,
                first_token_deadline = first_token_deadline,
            ) as response:
                if response.status_code != 200:
                    error_body = response.read().decode()
                    raise RuntimeError(
                        f"llama-server returned {response.status_code}: {error_body}"
                    )
                yield response, first_token_deadline

    @staticmethod
    def _sse_event_payload(event: str) -> Optional[dict]:
        """Decode one complete SSE event's ``data:`` payload, or None."""
        payload_lines = [
            line[5:].lstrip() for line in SSE_LINE_END.split(event) if line.startswith("data:")
        ]
        if not payload_lines:
            return None
        try:
            data = json.loads("\n".join(payload_lines))
        except (TypeError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _sse_event_prefill_progress(event: str) -> Optional[float]:
        """Return the reported processed prompt tokens, if present."""
        data = LlamaCppBackend._sse_event_payload(event)
        if data is None:
            return None
        progress = data.get("prompt_progress")
        if not isinstance(progress, dict):
            return None
        try:
            return float(progress.get("processed"))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _sse_event_has_generated_output(event: str) -> bool:
        """Return true when a complete SSE event carries model-generated output."""
        data = LlamaCppBackend._sse_event_payload(event)
        if data is None:
            return False
        return _llama_chunk_has_generated_output(data)

    def _iter_tool_round_text(
        self,
        response: "httpx.Response",
        payload: dict,
        cancel_event: Optional[threading.Event],
        first_token_deadline: Optional[float],
        on_respawn: Optional[Callable[[], None]] = None,
    ) -> Generator[str, None, None]:
        """Raw SSE text of one tool round. A tool-call parse rejection before any output (Llama 3.x
        ``{"type": "function", ...}``, ``;``-joined calls) is retried once with tool_choice "none",
        which turns llama-server's parser off so Studio's parser reads the raw reply."""
        stream = self._iter_text_cancellable(
            response, cancel_event, first_token_deadline = first_token_deadline
        )
        if not payload.get("tools") or payload.get("tool_choice") == "none":
            yield from stream
            return
        pending = ""
        for chunk in stream:
            pending += chunk
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                data = None
                stripped = line.strip()
                if stripped.startswith("data:") and stripped[5:].strip() != "[DONE]":
                    try:
                        data = json.loads(stripped[5:])
                    except json.JSONDecodeError:
                        pass
                if is_tool_parse_rejection(data):
                    logger.info(
                        "llama-server could not parse the reply as tool calls; "
                        "asking again with its tool-call parser off"
                    )
                    response.close()
                    payload["tool_choice"] = "none"
                    with self._open_chat_stream_with_respawn_retry(
                        payload, cancel_event, on_respawn = on_respawn
                    ) as (retry_response, retry_deadline):
                        yield from self._iter_text_cancellable(
                            retry_response, cancel_event, first_token_deadline = retry_deadline
                        )
                    return
                yield line + "\n"
                # Output already reached the caller: a second request could not be joined to it.
                if isinstance(data, dict) and _llama_chunk_has_generated_output(data):
                    yield pending
                    yield from stream
                    return
        yield pending

    @staticmethod
    def _iter_text_cancellable(
        response: "httpx.Response",
        cancel_event: Optional[threading.Event] = None,
        stall_timeout_s: float = _DEFAULT_STREAM_STALL_TIMEOUT_S,
        first_token_deadline: Optional[float] = None,
        post_first_chunk_read_timeout_s: Optional[float] = _DEFAULT_STREAM_STALL_TIMEOUT_S,
    ) -> Generator[str, None, None]:
        """Iterate a stream while polling cancel and stall timeouts."""
        text_iter = response.iter_text()
        if first_token_deadline is None:
            first_token_deadline = start_first_token_wait()
        last_chunk_at: Optional[float] = None
        last_prefill_progress: Optional[float] = None
        prefill_sse_buffer = ""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                response.close()
                return
            try:
                if last_chunk_at is None:
                    remaining_s = first_token_deadline - time.monotonic()
                    if remaining_s <= 0:
                        raise httpx.ReadTimeout("The model did not produce a first token in time.")
                    LlamaCppBackend._set_stream_read_timeout(response, socket_timeout(remaining_s))
                chunk = next(text_iter)
                starts_output = last_chunk_at is not None
                if chunk and last_chunk_at is None:
                    prefill_sse_buffer += chunk
                    while match := re.search(r"(?:\r\n|\r|\n){2}", prefill_sse_buffer):
                        event = prefill_sse_buffer[: match.start()]
                        prefill_sse_buffer = prefill_sse_buffer[match.end() :]
                        if LlamaCppBackend._sse_event_has_generated_output(event):
                            starts_output = True
                            prefill_sse_buffer = ""
                            break
                        # Renew only on increasing progress so repeated events still time out.
                        processed = LlamaCppBackend._sse_event_prefill_progress(event)
                        if processed is not None and (
                            last_prefill_progress is None or processed > last_prefill_progress
                        ):
                            last_prefill_progress = processed
                            first_token_deadline = start_first_token_wait()
                if chunk and starts_output:
                    finish_first_token_wait()
                    if last_chunk_at is None and post_first_chunk_read_timeout_s is not None:
                        LlamaCppBackend._set_stream_read_timeout(
                            response,
                            post_first_chunk_read_timeout_s,
                        )
                    last_chunk_at = time.monotonic()
                yield chunk
            except StopIteration:
                return
            except httpx.ReadTimeout:
                now = time.monotonic()
                if last_chunk_at is None:
                    if now >= first_token_deadline:
                        raise
                elif now - last_chunk_at >= stall_timeout_s:
                    raise httpx.ReadTimeout("The model stopped producing tokens mid-response.")
                continue

    @staticmethod
    def _set_stream_read_timeout(
        response: "httpx.Response", read_timeout_s: Optional[float]
    ) -> None:
        """Lower only post-header stream reads; keep prefill timeout long."""
        try:
            timeout_ext = response.request.extensions.get("timeout")
            if isinstance(timeout_ext, dict):
                timeout_ext["read"] = read_timeout_s
        except Exception:
            logger.debug("Could not lower response read timeout", exc_info = True)

    @staticmethod
    def _shutdown_active_httpx_sockets(client: "httpx.Client") -> None:
        """Best-effort: interrupts a blocked sync httpx read in recv(), prefill or mid-stream."""
        try:
            pool = getattr(getattr(client, "_transport", None), "_pool", None)
            connections = list(getattr(pool, "_connections", []) or [])
            for connection in connections:
                inner = getattr(connection, "_connection", None)
                stream = getattr(inner, "_network_stream", None)
                sock = getattr(stream, "_sock", None)
                if sock is None:
                    continue
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
        except Exception:
            logger.debug("Could not shutdown active httpx socket", exc_info = True)
        try:
            client.close()
        except Exception:
            logger.debug("Could not close httpx client", exc_info = True)

    @staticmethod
    def _install_cancel_aware_read(
        client: "httpx.Client",
        cancel_event: threading.Event,
        response: Optional["httpx.Response"] = None,
        poll_s: float = 0.2,
    ) -> None:
        """Polls cancel_event between short reads: Windows does not wake recv() on shutdown."""
        import httpcore

        def _live_read_timeout(snapshot: Optional[float]) -> Optional[float]:
            if response is None:
                return snapshot
            try:
                ext = response.request.extensions.get("timeout")
                if isinstance(ext, dict) and "read" in ext:
                    value = ext["read"]
                    # None is a live value too: an unlimited first-token wait has no read bound.
                    if value is None or isinstance(value, (int, float)):
                        return value
            except Exception:
                pass
            return snapshot

        try:
            pool = getattr(getattr(client, "_transport", None), "_pool", None)
            for connection in list(getattr(pool, "_connections", []) or []):
                inner = getattr(connection, "_connection", None)
                stream = getattr(inner, "_network_stream", None)
                if stream is None or getattr(stream, "_unsloth_cancel_wrapped", False):
                    continue
                orig_read = stream.read

                def read(
                    max_bytes,
                    timeout = None,
                    _orig = orig_read,
                ):
                    effective = _live_read_timeout(timeout)
                    deadline = None if effective is None else time.monotonic() + effective
                    while True:
                        if cancel_event.is_set():
                            raise httpcore.ReadError("stream cancelled by user")
                        if deadline is None:
                            step = poll_s
                        else:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise httpcore.ReadTimeout("read operation timed out")
                            step = min(poll_s, remaining)
                        try:
                            return _orig(max_bytes, timeout = step)
                        except httpcore.ReadTimeout:
                            if deadline is not None and time.monotonic() >= deadline:
                                raise
                            continue  # slow but alive: keep reading

                stream.read = read
                stream._unsloth_cancel_wrapped = True
        except Exception:
            logger.debug("Could not install cancel-aware read", exc_info = True)

    @staticmethod
    @contextlib.contextmanager
    def _stream_with_retry(
        client: "httpx.Client",
        url: str,
        payload: dict,
        cancel_event: Optional[threading.Event] = None,
        headers: Optional[dict] = None,
        first_token_deadline: Optional[float] = None,
    ):
        """Open one streaming POST and let cancel interrupt prefill or reads."""
        if cancel_event is not None and cancel_event.is_set():
            raise _LlamaStreamCancelled

        _cancel_closed = threading.Event()
        _response_ref: list = [None]

        def _cancel_watcher():
            while not _cancel_closed.is_set():
                if cancel_event.wait(timeout = 0.3):
                    while not _cancel_closed.is_set():
                        r = _response_ref[0]
                        try:
                            # close() can't wake a blocked recv(); shut the socket down first.
                            LlamaCppBackend._shutdown_active_httpx_sockets(client)
                            if r is not None:
                                r.close()
                            return
                        except Exception as e:
                            logger.debug(f"Error closing request in cancel watcher: {e}")
                        _cancel_closed.wait(timeout = 0.1)
                    return

        watcher = None
        if cancel_event is not None:
            watcher = threading.Thread(target = _cancel_watcher, daemon = True, name = "prefill-cancel")
            watcher.start()

        try:
            if first_token_deadline is None:
                first_token_deadline = start_first_token_wait()
            prefill_read_timeout = max(0.1, first_token_deadline - time.monotonic())
            if sys.platform == "win32":
                # Stop cannot wake a Winsock recv parked before headers, so that wait keeps the default bound.
                prefill_read_timeout = min(prefill_read_timeout, _DEFAULT_FIRST_TOKEN_TIMEOUT_S)
            prefill_timeout = httpx.Timeout(
                connect = 30,
                read = socket_timeout(prefill_read_timeout),
                write = 10,
                pool = 10,
            )
            with client.stream(
                "POST",
                url,
                json = payload,
                timeout = prefill_timeout,
                headers = headers,
            ) as response:
                _response_ref[0] = response
                # Reader polls cancel itself (Windows socket shutdown cannot interrupt a stalled
                # read); always installed to honor the stall timeout over the header-wait latch.
                LlamaCppBackend._install_cancel_aware_read(
                    client, cancel_event or threading.Event(), response
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise _LlamaStreamCancelled
                yield response
                return
        except (httpx.RequestError, RuntimeError):
            # Response was closed by the cancel watcher
            if cancel_event is not None and cancel_event.is_set():
                raise _LlamaStreamCancelled
            raise
        finally:
            _cancel_closed.set()

    def _server_socket_is_open(self, timeout_s: float = 0.15) -> bool:
        """True while the port still accepts; the socket dies with the process, so no wait for reaping."""
        port = self._port
        if not port:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout = timeout_s):
                return True
        except OSError:
            return False

    def _respawn_if_dead(self) -> bool:
        """Reloads a dead process, as is_loaded still reads True; one reload at a time."""
        # Read outside the lock so queued callers skip the grace wait for a replaced child.
        served_by = self._process
        with self._respawn_lock:
            proc = self._process
            if proc is None:
                return False
            if self._cancel_event.is_set():
                # unload_model sets this before it kills; don't aim the retry at it.
                return False
            if proc is not served_by:
                # Replaced while we queued: this child never served our request.
                return self._healthy
            if proc.poll() is None:
                # Still serving: transient error, skip the grace wait.
                if self._server_socket_is_open():
                    return self._healthy
                # A closing server can beat its own exit status; wait briefly for it.
                deadline = time.monotonic() + _RESPAWN_REAP_GRACE_S
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
            if proc.poll() is None:
                # Alive: a concurrent caller respawned it, or the error was not a dead server.
                return self._healthy
            with self._mtp_runtime_fallback_lock:
                if self._mtp_runtime_fallback_in_progress:
                    # An MTP-free reload owns this; replaying old kwargs would abort it.
                    logger.info("Respawn skipped: an MTP-free reload is already recovering.")
                    return False
            # The RLock lets the load_model below re-enter it.
            with self._serial_load_lock:
                if self._process is not proc:
                    logger.info("Respawn skipped: a newer load is already active.")
                    return self._healthy
                # Snapshot under _lock: unload holds it, never _serial_load_lock.
                with self._lock:
                    if self._cancel_event.is_set():
                        logger.info("Respawn skipped: the model was unloaded.")
                        return False
                    intent = self._last_load_intent
                    if intent is None:
                        return False
                    if self._metal_oom_is_terminal(intent):
                        logger.error(
                            f"Not restarting llama-server for '{self._model_identifier}': "
                            "it ran out of Metal memory twice with these settings."
                        )
                        return False
                    epoch = self._unload_epoch
                    self._healthy = False
                logger.warning(
                    f"llama-server for '{self._model_identifier}' exited "
                    f"(code {proc.returncode}); respawning to recover the session"
                )
                if self._died_of_gpu_oom(proc):
                    self._note_gpu_oom_strike(intent)
                graphs_dir = self._hip_graph_crash_dir_of(proc)
                ckpt_key = None if graphs_dir is not None else self._vulkan_ckpt_crash_key(proc)
                if graphs_dir is not None:
                    self._hip_graphs_off_dirs.add(graphs_dir)
                    logger.warning(
                        "Exit 0x%08X may be a HIP graphs crash on Windows ROCm; respawning "
                        "with GGML_CUDA_DISABLE_GRAPHS=1.",
                        proc.returncode & 0xFFFFFFFF,
                    )
                elif ckpt_key is not None:
                    self._ctx_checkpoints_off_keys.add(ckpt_key)
                    logger.warning(self._CKPT_CRASH_WARNING, "respawning")
                try:
                    with _automatic_recovery_load():
                        started = bool(self.load_model(intent))
                except Exception as exc:
                    logger.error(f"Failed to respawn llama-server: {exc}")
                    return False
                if started and self._unload_epoch != epoch:
                    # load_model cleared _cancel_event, so the epoch is the only unload evidence.
                    logger.info("Respawn undone: the model was unloaded during the reload.")
                    self.unload_model()
                    return False
                if started:
                    pin = getattr(self, "_crash_pin", None)
                    if pin:
                        with self._lock:
                            self._apply_crash_pin(pin)
                return started

    def _stop_stats_logger(self) -> None:
        """Stops the engine-stats poller; getattr so teardown tolerates a partly built backend."""
        if getattr(self, "_stats_logger", None) is not None:
            self._stats_logger.stop()
            self._stats_logger = None

    def _retire_device_lost_server(
        self,
        served_by,
        metal_poison: Optional[dict] = None,
    ) -> None:
        """Kill the llama-server that hit a lost GPU device, if it is still current (#11453).

        It survives VK_ERROR_DEVICE_LOST but fails every later request; a dead child is
        what _respawn_if_dead already recovers. ``metal_poison`` marks the Metal variant:
        a failed command buffer (usually out of memory) latches the backend the same way.
        """
        if metal_poison is not None:
            # Outside the locks: the probe waits on the child up to its timeout.
            if (
                served_by is None
                or served_by is not self._process
                or served_by.poll() is not None
                or self._cancel_event.is_set()
                or not self._metal_compute_failure_confirmed()
            ):
                metal_poison["pending"] = False
                return
        # _serial_load_lock too: no load may publish another model between the kill and the strike.
        with self._respawn_lock, self._serial_load_lock:
            if (
                served_by is None
                or served_by is not self._process
                or served_by.poll() is not None
                or self._cancel_event.is_set()
            ):
                return
            # First, or the MTP watchdog reads this kill as an MTP crash.
            self._stop_mtp_crash_watchdog()
            self._retired_process = served_by
            try:
                served_by.kill()
                served_by.wait(timeout = 10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            # Else it polls the dead child's port, which another server may reuse.
            self._stop_stats_logger()
            if metal_poison is not None:
                # Under _respawn_lock, or a request could respawn the speculative config.
                terminal = False
                with self._lock:
                    if self._process is served_by and not self._cancel_event.is_set():
                        terminal = self._after_metal_poisoned_server(
                            bool(metal_poison.get("draft"))
                        )
                if not terminal:
                    return
                # Nothing will respawn it: unload it like any other model, still under
                # _serial_load_lock.
                self.unload_model()
                # A reload queued on _serial_load_lock may land before the hooks run.
                retired_epoch = self._unload_epoch
        if metal_poison is not None:
            # Outside every backend lock (gpu_arbiter._lock comes first).
            for hook in list(_TERMINAL_RETIREMENT_HOOKS):
                try:
                    hook(self, retired_epoch)
                except Exception as exc:  # noqa: BLE001 -- best effort, as a reap
                    logger.debug("Terminal retirement cleanup failed: %s", exc)
            return
        try:
            logger.warning(
                f"llama-server for '{self._model_identifier}' lost its GPU device "
                "(the graphics driver reset it); stopped it so the next request starts "
                "a fresh one. On Intel Arc with Vulkan, GGML_VK_DISABLE_COOPMAT=1 may "
                "avoid the reset."
            )
        except Exception:
            # The logger raises once stdout is closed; recovery must not.
            pass

    def _metal_compute_failure_confirmed(self) -> bool:
        """Whether the child really fails compute: a poisoned Metal backend rejects every
        graph, so a one-token request comes back 500 "Compute error.". The log marker
        alone is not proof, since request text can reach the server's error output. An
        --embedding server is restricted to embeddings, so it is probed on the native
        /embedding route, which computes under every pooling type but RANK (/v1/embeddings
        400s on NONE pooling before compute). RANK pools n_cls_out floats while
        send_embedding reads n_embd_out of them, so a reranker (--rerank or --pooling rank)
        is probed on /rerank, and one ranking only by the GGUF's default (/rerank refuses
        it) is not probed at all."""
        try:
            embedding = bool(self.is_embedding_gguf)
        except Exception:
            embedding = False
        args = [str(a) for a in (self._extra_args or ())]
        # Argv only (load_model strips inherited LLAMA_ARG_POOLING); last-wins, as common/arg.cpp
        # applies them.
        pooling = None
        for i, raw in enumerate(args):
            flag = _flag_name(raw)
            if flag in ("--embedding", "--embeddings"):
                embedding = True
            elif flag in ("--rerank", "--reranking"):
                embedding = True
                pooling = "rank"
            elif flag == "--pooling":
                _, eq, inline = raw.partition("=")
                value = inline if eq else (args[i + 1] if i + 1 < len(args) else "")
                pooling = value.strip().lower() or pooling
        if embedding and pooling == "rank":
            route, body = "/rerank", {"query": " ", "documents": [" "]}
        elif embedding and pooling is None and getattr(self, "_pooling_type", None) == 4:
            return False
        elif embedding:
            route, body = "/embedding", {"content": " "}
        else:
            route, body = "/completion", {"prompt": " ", "n_predict": 1, "stream": False}
        try:
            resp = httpx.post(
                f"{self.base_url}{route}",
                json = body,
                headers = self._auth_headers,
                timeout = 10.0,
                trust_env = False,
                verify = _local_ssl_context(),
            )
            if resp.status_code < 500:
                return False
            error = resp.json().get("error", {})
            message = error.get("message", "") if isinstance(error, dict) else error
            return (
                str(message)
                .rstrip()
                .endswith(("Compute error.", "failed to process speculative batch"))
            )
        except Exception:
            return False

    @staticmethod
    def _metal_oom_key(intent):
        """Key for the load an OOM strike is charged to: speculative_type and verified_gguf are
        dropped, so the no-drafter reload keeps the strike count; a hinted reload and its
        committed snapshot would otherwise disagree."""
        try:
            return replace(intent, speculative_type = None, verified_gguf = None)
        except TypeError:
            return intent

    def _died_of_gpu_oom(self, proc) -> bool:
        """Whether the dead served child logged a GPU out-of-memory error before exiting."""
        drain = getattr(self, "_stdout_thread", None)
        if drain is not None and drain is not threading.current_thread():
            # Its last lines can still be in the pipe when the exit status lands.
            drain.join(timeout = 2)
        return proc is not None and getattr(self, "_gpu_oom_process", None) is proc

    # Exit codes a stop from outside leaves: TerminateProcess / Stop-Process (1, -1), SIGTERM, SIGINT, a clean exit.
    _EXTERNAL_STOP_EXIT_CODES = frozenset((0, 1, -1, 0xFFFFFFFF, -2, -15))
    _CRASH_LOG_MARKERS = (
        "ggml_assert",
        "ggml_abort",
        "terminate called",
        "segmentation fault",
        "out of memory",
        "device lost",
        "devicelost",
        "exception",
    )

    def _exit_shows_a_crash(self, proc) -> bool:
        """Whether the dead child crashed, not stopped from outside: a stop exit code and no error in its log tail."""
        rc = proc.poll()
        if rc not in self._EXTERNAL_STOP_EXIT_CODES:
            return True  # SIGKILL (an OOM kill), a fault, abort() or an unknown code
        drain = getattr(self, "_stdout_thread", None)
        if drain is not None and drain is not threading.current_thread():
            drain.join(timeout = 2)
        for line in list(self._stdout_lines)[-30:]:
            low = line.lower()
            level = _LOG_LEVEL_TOKEN_RE.match(line)
            if (level and level.group(1) == "E") or any(m in low for m in self._CRASH_LOG_MARKERS):
                return True
        return False

    # Unreadable crashes (exit 1, quiet log) would respawn with MTP forever: cap per user load.
    _MAX_STOP_RESPAWNS = 2

    def _respawn_as_stopped(self, proc) -> bool:
        """Whether the dead child reads as stopped from outside and may respawn with MTP."""
        if self._exit_shows_a_crash(proc):
            return False
        with self._mtp_runtime_fallback_lock:
            counted, n = getattr(self, "_stop_respawns", (None, 0))
            if counted is not proc:
                n += 1
                self._stop_respawns = (proc, n)
        if n > self._MAX_STOP_RESPAWNS:
            logger.warning(
                "llama-server exited (code %s) %d times since this load with no crash in its log; "
                "treating it as an MTP failure.",
                proc.poll(),
                n,
            )
            return False
        logger.warning(
            "llama-server exited (code %s) with no crash in its log, so it was stopped, not an MTP "
            "failure; respawning with the same settings.",
            proc.poll(),
        )
        return True

    def _apply_crash_pin(self, restored: dict) -> None:
        """Restores the pre-crash requested state; the slot identity follows, or saves read as a file swap."""
        for name, value in restored.items():
            setattr(self, name, value)
        identity = getattr(self, "_slot_loaded_identity", None)
        if identity is not None:
            self._slot_loaded_identity = (identity[0], self._slot_launch_fingerprint())

    def _rekey_oom_strikes(
        self,
        old_key,
        new_key,
        only = ("_metal_oom_strikes", "_gpu_oom_strikes"),
    ):
        """Moves OOM strikes charged to ``old_key`` onto ``new_key``; returns the attributes moved."""
        moved = []
        for attr in only:
            prior = getattr(self, attr, None)
            if prior is not None and prior[0] == old_key:
                setattr(self, attr, (new_key, prior[1]))
                moved.append(attr)
        return tuple(moved)

    def _note_gpu_oom_strike(self, intent) -> None:
        key = self._metal_oom_key(intent)
        prior = getattr(self, "_gpu_oom_strikes", None)
        strikes = prior[1] + 1 if prior is not None and prior[0] == key else 1
        strikes = min(strikes, _GPU_OOM_HEADROOM_MAX_STRIKES)
        self._gpu_oom_strikes = (key, strikes)
        # The crashed child's total context caps the recovery's Auto context.
        self._gpu_oom_crashed_ctx = getattr(self, "_kv_cache_context_total", None) or None
        # And whether it ran a drafter model (a recovery adds none it lacked).
        self._gpu_oom_crashed_drafter = str(
            getattr(self, "_speculative_type", None) or ""
        ).startswith("draft-")
        try:
            logger.warning(
                f"llama-server for '{self._model_identifier}' ran out of GPU memory; "
                f"respawning it with {int(strikes * _GPU_OOM_HEADROOM_STEP_MIB)} MiB more "
                "free VRAM kept (--fit-target)."
            )
        except Exception:
            pass

    def _gpu_oom_headroom_mib(self, intent) -> float:
        """Extra --fit-target for a reload of the load that ran out of GPU memory; 0 otherwise."""
        prior = getattr(self, "_gpu_oom_strikes", None)
        if prior is None or intent is None or prior[0] != self._metal_oom_key(intent):
            return 0.0
        return prior[1] * _GPU_OOM_HEADROOM_STEP_MIB

    def _gpu_oom_ctx_cap(self, intent) -> Optional[int]:
        """Total context of the load that ran out of GPU memory, for a reload of it; None otherwise."""
        prior = getattr(self, "_gpu_oom_strikes", None)
        if prior is None or intent is None or prior[0] != self._metal_oom_key(intent):
            return None
        return getattr(self, "_gpu_oom_crashed_ctx", None)

    def _gpu_oom_dropped_drafter(self, intent) -> bool:
        """Whether a reload of the load that ran out of GPU memory must run without a drafter."""
        prior = getattr(self, "_gpu_oom_strikes", None)
        if prior is None or intent is None or prior[0] != self._metal_oom_key(intent):
            return False
        return getattr(self, "_gpu_oom_crashed_drafter", True) is False

    def _metal_oom_is_terminal(self, intent) -> bool:
        """Whether ``intent`` already ran out of Metal memory twice (no more replays)."""
        terminal = getattr(self, "_metal_oom_terminal_key", None)
        return (
            terminal is not None and intent is not None and self._metal_oom_key(intent) == terminal
        )

    @contextlib.contextmanager
    def _while_still_retired(self, epoch):
        """Hold _serial_load_lock, which every load takes, and yield whether this backend is
        still the one a terminal Metal strike unloaded at ``epoch``: nothing spawned since and
        no other unload. A cleanup acting on a replacement would kill it."""
        with self._serial_load_lock:
            yield self._process is None and getattr(self, "_unload_epoch", None) == epoch

    def _after_metal_poisoned_server(self, draft_failed: bool) -> bool:
        """Chooses recovery after a Metal-poisoned server; True on the terminal second strike."""
        intent = self._last_load_intent
        key = self._metal_oom_key(intent) if intent is not None else None
        prior = getattr(self, "_metal_oom_strikes", None)
        strikes = prior[1] + 1 if prior is not None and key is not None and prior[0] == key else 1
        self._metal_oom_strikes = (key, strikes)
        where = "the speculative draft context" if draft_failed else "a decode"
        try:
            name = self._model_identifier
            if strikes >= 2:
                # Not replaced: an identical explicit load must spawn a new child.
                self._healthy = False
                self._metal_oom_terminal_key = key
                logger.error(
                    f"llama-server for '{name}' ran out of Metal memory again in {where} "
                    "after a restart; not restarting it. Lower the context length or the "
                    "GPU layers, turn off speculative decoding, or choose a smaller quant, "
                    "then load the model again."
                )
                return True
            requested_mode = getattr(intent, "speculative_type", None)
            recovery_extras = list(getattr(intent, "extra_args", None) or ())
            # A bare --model-draft in the extras survives an Off reload (has_dft()).
            auto_sidecar = (
                self._speculative_type in ("draft-dspark", "draft-dflash")
                and _canonicalize_spec_mode(requested_mode) in (None, "auto")
                and not _extra_args_set_spec_type(recovery_extras)
                and not _extra_args_mtp_draft_path(
                    recovery_extras, env = _child_spec_env(recovery_extras)
                )
            )
            if auto_sidecar and self._maybe_recover_from_mtp_crash(sidecar_oom = True):
                logger.warning(
                    f"llama-server for '{name}' ran out of Metal memory in {where} with the "
                    f"{self._speculative_type.split('-', 1)[1]} drafter and its Metal backend "
                    "cannot recover; reloading once without speculative decoding."
                )
                return False
            logger.warning(
                f"llama-server for '{name}' ran out of Metal memory in {where} and its Metal "
                "backend cannot recover; stopped it so the next request starts a fresh one."
            )
        except Exception:
            pass
        return strikes >= 2

    def _retire_device_lost_server_soon(
        self,
        served_by,
        metal_poison: Optional[dict] = None,
    ) -> None:
        """Retire after a device loss in the server log on passthrough routes; the
        _DEVICE_LOST_LOG_GRACE_S delay lets a chat request that hit the same error retire and
        retry first."""

        def _retire():
            time.sleep(_DEVICE_LOST_LOG_GRACE_S)
            self._retire_device_lost_server(served_by, metal_poison = metal_poison)

        try:
            threading.Thread(target = _retire, daemon = True, name = "llama-device-lost").start()
        except RuntimeError:
            if metal_poison is not None:
                # No retirement will run: let a later poison line try again.
                metal_poison["pending"] = False

    @contextlib.contextmanager
    def _open_chat_stream_with_respawn_retry(
        self,
        payload: dict,
        cancel_event,
        on_respawn: Optional[Callable[[], None]] = None,
    ):
        """Respawns once; retries only before the response opens (replay could duplicate output); timeouts never retried; base_url resolved per attempt."""
        for attempt in range(2):
            response_opened = False
            served_by = getattr(self, "_process", None)
            try:
                url = f"{self.base_url}/v1/chat/completions"
                with self._open_stream(url, payload, cancel_event) as opened:
                    response_opened = True
                    yield opened
                    return
            except RuntimeError as exc:
                if not _is_gpu_device_lost(exc):
                    raise
                # Retry only before the 200; once opened the consumer may have emitted output.
                self._retire_device_lost_server(served_by)
                if response_opened or attempt > 0 or not self._respawn_if_dead():
                    raise
                logger.warning(
                    "llama-server lost its GPU device; restarted it and retrying the generation"
                )
                if on_respawn is not None:
                    on_respawn()
                continue
            except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                if response_opened:
                    raise
                if self._maybe_recover_from_mtp_crash(exc):
                    raise RuntimeError("Lost connection to llama-server") from exc
                if attempt == 0 and self._respawn_if_dead():
                    logger.warning(
                        "llama-server was unreachable; respawned it and retrying the generation"
                    )
                    if on_respawn is not None:
                        on_respawn()
                    continue
                raise

    @staticmethod
    def decode_slot_from_chunk(chunk) -> Optional[int]:
        """Slot a stream chunk was decoded on, from __verbose on the final result; None if absent."""
        if not isinstance(chunk, dict):
            return None
        verbose = chunk.get("__verbose")
        if not isinstance(verbose, dict):
            return None
        slot = verbose.get("id_slot")
        if type(slot) is not int or slot < 0:
            return None
        return slot

    def release_idle_chat_slot(self, base_url: str, slot: int) -> bool:
        """Erases the cached slot of a round only on the decoding server (a reload renumbers slots) and needs --slot-save-path; a timeout can cost the chat its prefix."""
        if (
            not self._slot_save_dir
            or base_url != self.base_url
            or type(slot) is not int
            or slot < 0
        ):
            return False
        try:
            response = httpx.post(
                f"{base_url}/slots/{slot}",
                params = {"action": "erase"},
                headers = self._auth_headers,
                timeout = 2.0,
                trust_env = False,
                verify = _local_ssl_context(),
            )
            response.raise_for_status()
            result = response.json()
            return (
                result.get("id_slot") == slot
                and type(result.get("n_erased")) is int
                and result["n_erased"] >= 0
            )
        except Exception:
            logger.debug("Approval cache reclamation failed; retaining reservation", exc_info = True)
            return False

    def generate_chat_completion(
        self,
        messages: list[dict],
        image_b64: Optional[str] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.01,
        max_tokens: Optional[int] = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        logit_bias: Optional[dict] = None,
        stop: Optional[list[str]] = None,
        cancel_event: Optional[threading.Event] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        replay_preserve_thinking: bool = True,
        continue_final_message: bool = False,
        seed: Optional[int] = None,
        promote_reasoning_only: bool = True,
        perf_callback: Optional[Callable[[dict], None]] = None,
        reasoning_provenance: Optional[dict] = None,
        context_overflow: Optional[str] = None,
        context_policy: Optional[str] = None,
        compaction_headroom_ratio: Optional[float] = None,
        thread_id: Optional[str] = None,
        tools_withheld: bool = False,
        thinking_budget_tokens: Optional[int] = None,
        _allow_respawn_retry: bool = True,
        compact_context: bool = False,
        chat_template_kwargs: Optional[dict] = None,
        record_cut_thought: bool = True,
        stream_answer: bool = False,
    ) -> Generator[Union[str, dict], None, None]:
        """Streams a chat completion via /v1/chat/completions (llama-server applies template and vision); yields cumulative text like InferenceBackend."""
        if not self.is_loaded:
            raise RuntimeError("llama-server is not loaded")
        if replay_preserve_thinking:
            preserve_thinking = self._replay_preserve_thinking(
                preserve_thinking, messages, enable_thinking, reasoning_effort
            )
        messages = self._without_promoted_thought_echo(messages, preserve_thinking)

        from core.inference.chat_template_helpers import (
            neutralize_control_markup_in_messages,
            trailing_assistant_resume_kind,
        )

        openai_messages = self._build_openai_messages(messages, image_b64)
        _resume_kind = (
            trailing_assistant_resume_kind(openai_messages) if continue_final_message else None
        )
        continue_final_message = _resume_kind is not None
        resumed_reasoning = (
            openai_messages[-1]["reasoning_content"] if _resume_kind == "reasoning_content" else ""
        )

        payload = {
            # llama-server applies the chat template itself (#7066).
            "messages": neutralize_control_markup_in_messages(
                openai_messages, None, self.markup_profile
            ),
            "stream": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k if top_k >= 0 else 0,
            "min_p": min_p,
            "repeat_penalty": repetition_penalty,
            "presence_penalty": presence_penalty,
            "frequency_penalty": frequency_penalty,
        }
        retry_messages = messages
        retry_image_b64 = image_b64
        retry_max_tokens = max_tokens
        retry_context_overflow = context_overflow
        retry_preflight_context_length = None
        # Progress events let advancing prefills renew the first-token deadline.
        payload["return_progress"] = True
        if _perf_callback_wants_timings(perf_callback):
            payload["timings_per_token"] = True
        if logit_bias:
            payload["logit_bias"] = logit_bias
        # Per-request enable_thinking / reasoning_effort / preserve_thinking, plus the caller's other tags
        _reasoning_kw = _with_template_extras(
            self._request_reasoning_kwargs(enable_thinking, reasoning_effort, preserve_thinking),
            chat_template_kwargs,
        )
        if _reasoning_kw is not None:
            payload["chat_template_kwargs"] = _reasoning_kw
        if thinking_budget_tokens is not None:
            payload["thinking_budget_tokens"] = thinking_budget_tokens
        if continue_final_message:
            # llama-server applies the template; it rejects both flags set true.
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        repair_marco = self._repair_marco_reasoning(payload)
        # The boundary costs output tokens and can collide with caller-provided stops.
        expect_marco_answer_boundary = (
            repair_marco and stream_answer and not stop and (max_tokens is None or max_tokens >= 64)
        )
        if expect_marco_answer_boundary:
            openai_messages = with_marco_answer_boundary(openai_messages)
            payload["messages"] = neutralize_control_markup_in_messages(
                openai_messages, None, self.markup_profile
            )
            payload["grammar"] = MARCO_ANSWER_GRAMMAR
        payload["max_tokens"] = (
            max_tokens
            if max_tokens is not None
            else (self._effective_context_length or _DEFAULT_MAX_TOKENS_FLOOR)
        )
        if context_overflow == "truncate_oldest" and self._effective_context_length:
            try:
                _before_fit = openai_messages
                # Same value for boundary read and fit, so they agree on epochs.
                _can_reset = _can_reset_epoch(
                    thread_id,
                    _backend_supports_tools(self),
                    tools_withheld = tools_withheld,
                )
                _sticky, _sticky_is_checkpoint, _sticky_manual = _sticky_compaction_details(
                    thread_id,
                    _before_fit,
                    context_policy = context_policy,
                    can_reset = _can_reset,
                    compaction_headroom_ratio = compaction_headroom_ratio,
                )
                openai_messages, truncation = _fit_with_instruction_pins(
                    openai_messages,
                    on_compacting = _compaction_reporter(perf_callback),
                    context_length = self._effective_context_length,
                    max_tokens = payload["max_tokens"],
                    count_tokens = lambda fitted: self.count_chat_tokens(
                        neutralize_control_markup_in_messages(
                            self._countable_messages(fitted), None, self.markup_profile
                        ),
                        None,
                        None,
                        strict = True,
                        chat_template_kwargs = _reasoning_kw,
                        continue_final_message = continue_final_message,
                        should_abort = lambda: bool(cancel_event and cancel_event.is_set()),
                    ),
                    estimate_message = self._estimate_countable_message,
                    reserve_tokens = _conversation_recall_reserve(thread_id),
                    sticky_dropped = _sticky,
                    sticky_is_checkpoint = _sticky_is_checkpoint,
                    sticky_manual = _sticky_manual,
                    force_reset = compact_context,
                    keeps_boundary = _keeps_compaction_boundary(thread_id),
                    can_reset = _can_reset,
                    recall_offered = False,
                    **_compaction_fit_kwargs(context_policy, compaction_headroom_ratio),
                )
                if truncation:
                    # Inline: no tools array here, and strict templates reject a lone tool role.
                    _recalled = _archive_and_recall(
                        openai_messages,
                        _before_fit,
                        branch_messages = _before_fit,
                        thread_id = thread_id,
                        style = "inline",
                        # Checkpoint mode recalls once; rolling recalls every turn that evicted.
                        force_recall = bool(truncation.get("checkpoint_started", True)),
                        # A rescued refusal may evict messages; archive them without recall.
                        recall_done = not truncation["fits"],
                        # This single-shot answer never returns to the prompt.
                        recall_budget_tokens = _retrieval_budget(
                            self._effective_context_length,
                            payload["max_tokens"],
                            truncation.get("prompt_tokens_after") or 0,
                        ),
                        count_tokens = lambda fitted: self.count_chat_tokens(
                            neutralize_control_markup_in_messages(
                                self._countable_messages(fitted),
                                None,
                                self.markup_profile,
                            ),
                            None,
                            None,
                            strict = True,
                            chat_template_kwargs = _reasoning_kw,
                            continue_final_message = continue_final_message,
                        ),
                        cancel_check = lambda: bool(cancel_event and cancel_event.is_set()),
                        background = True,
                    )
                    openai_messages = _recalled["conversation"]
                    truncation = {**truncation, **_recalled["counts"]}
                if truncation and _records_boundary(truncation):
                    truncation = {
                        **truncation,
                        **_boundary_metadata(
                            openai_messages, _before_fit, compaction_headroom_ratio
                        ),
                    }
                payload["messages"] = neutralize_control_markup_in_messages(
                    openai_messages, None, self.markup_profile
                )
                # Reuse the fitted request; re-running preflight would duplicate the event.
                retry_messages = openai_messages
                retry_image_b64 = None
                retry_max_tokens = payload["max_tokens"]
                retry_context_overflow = None
                retry_preflight_context_length = self._effective_context_length
                # Re-cost here, not at the breaks: results and nudges appended after the last re-cost left the pool unaware of this final pass, the largest request.
                if truncation:
                    yield {"type": "context_truncated", **truncation}
            except Exception as exc:
                logger.warning("Could not preflight the rolling context window: %s", exc)
        _budget = self._window_thinking_budget(
            openai_messages,
            None,
            max_tokens,
            thinking_budget_tokens,
            enable_thinking,
            _reasoning_kw,
            bool(payload.get("continue_final_message")),
            cancel_event,
        )
        if _budget is not None:
            payload["thinking_budget_tokens"] = _budget
        answer_stops = self._answer_stops(stop, enable_thinking)
        if answer_stops is not None:
            # Live timings price the reply if the stop closes the stream before the usage chunk.
            payload["timings_per_token"] = True
        elif stop:
            payload["stop"] = stop
            _report_stopping_word(payload)
        _apply_seeded_llama_request(payload, seed)
        payload["stream_options"] = {"include_usage": True}

        served_by = getattr(self, "_process", None)
        url = f"{self.base_url}/v1/chat/completions"
        cumulative = ""
        in_thinking = False
        _stream_done = False
        _metadata_usage = None
        _metadata_timings = None
        _metadata_finish_reason = None
        _metadata_stop_sequence = None

        def _replay_on_replacement_server():
            context_overflow_ = retry_context_overflow
            max_tokens_ = retry_max_tokens
            if (
                retry_preflight_context_length is not None
                and retry_preflight_context_length != self._effective_context_length
            ):
                # Refit the compacted prompt to new window; events report only new evictions.
                context_overflow_ = context_overflow
                if max_tokens is None:
                    max_tokens_ = None
            yield from self.generate_chat_completion(
                retry_messages,
                image_b64 = retry_image_b64,
                temperature = temperature,
                top_p = top_p,
                top_k = top_k,
                min_p = min_p,
                max_tokens = max_tokens_,
                repetition_penalty = repetition_penalty,
                presence_penalty = presence_penalty,
                frequency_penalty = frequency_penalty,
                logit_bias = logit_bias,
                stop = stop,
                cancel_event = cancel_event,
                enable_thinking = enable_thinking,
                reasoning_effort = reasoning_effort,
                preserve_thinking = preserve_thinking,
                continue_final_message = continue_final_message,
                seed = seed,
                promote_reasoning_only = promote_reasoning_only,
                perf_callback = perf_callback,
                reasoning_provenance = reasoning_provenance,
                context_overflow = context_overflow_,
                context_policy = context_policy,
                compaction_headroom_ratio = compaction_headroom_ratio,
                # Retry can evict more turns, so pass the same thread_id to archive them.
                thread_id = thread_id,
                # The retry refits, so it needs the same tools_withheld as the first attempt.
                tools_withheld = tools_withheld,
                thinking_budget_tokens = thinking_budget_tokens,
                compact_context = compact_context,
                chat_template_kwargs = chat_template_kwargs,
                stream_answer = stream_answer,
                _allow_respawn_retry = False,
            )

        try:
            with self._open_stream(url, payload, cancel_event) as (
                response,
                first_token_deadline,
            ):
                buffer = ""
                has_content_tokens = False
                # Track content separately: a literal `</think>` can appear in the answer.
                answer_text = ""
                reasoning_text = ""
                _prov_entry = None
                chunks = self._iter_text_cancellable(
                    response,
                    cancel_event,
                    first_token_deadline = first_token_deadline,
                )
                if repair_marco:
                    chunks = repair_marco_reasoning_stream(
                        chunks, expect_answer_boundary = expect_marco_answer_boundary
                    )
                for raw_chunk in chunks:
                    buffer += raw_chunk
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()

                        if not line:
                            continue
                        if (
                            line == "data: [DONE]"
                            and answer_stops is not None
                            and answer_stops.held
                        ):
                            buffer = f"{_answer_stops_release(answer_stops)}\n{line}\n{buffer}"
                            continue
                        if line == "data: [DONE]":
                            if in_thinking:
                                if has_content_tokens:
                                    cumulative += "</think>"
                                    _prov_entry = None
                                    yield cumulative
                                else:
                                    # Reasoning-only reply (Qwen3 always-think): shown as main.
                                    cumulative = _finalize_reasoning_only_cumulative(
                                        cumulative,
                                        reasoning_text,
                                        _metadata_finish_reason,
                                        promote_reasoning_only,
                                        resumed_reasoning,
                                    )
                                    _prov_entry = None
                                    yield cumulative
                            _stream_done = True
                            break  # exit inner while
                        if not line.startswith("data:"):
                            continue

                        try:
                            data = json.loads(line[5:])
                            if not isinstance(data, dict):
                                continue
                            _report_live_llama_timings(perf_callback, data)
                            # Diffusion frame from the shim: forward untouched, never into content.
                            if data.get("type") == "diffusion_frame":
                                yield data
                                continue
                            if data.get("type") == "marco_reasoning_only":
                                promote_reasoning_only = False
                            if expect_marco_answer_boundary and data.get("type") == "marco_answer":
                                if reasoning_provenance is not None:
                                    reasoning_provenance["split"] = True
                            _chunk_timings = data.get("timings")
                            if _chunk_timings:
                                _metadata_timings = _chunk_timings
                            _chunk_usage = data.get("usage")
                            if _chunk_usage:
                                _metadata_usage = _chunk_usage
                            if "__verbose" in data:
                                _metadata_stop_sequence = stopping_word_from_chunk(data)
                            # Error chunks have no choices; raise so the failure is surfaced.
                            _stream_error = stream_error_from_chunk(data)
                            if _stream_error is not None:
                                raise _stream_error
                            choices = data.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                _fr = choices[0].get("finish_reason")
                                if _fr:
                                    _metadata_finish_reason = _fr

                                # Reasoning/thinking tokens: llama-server
                                # sends these as "reasoning_content"; wrap
                                # in <think> tags for the frontend parser.
                                reasoning = delta.get("reasoning_content", "")
                                if reasoning:
                                    reasoning_text += reasoning
                                    if not in_thinking:
                                        # A leading <think> is reasoning, not literal tags.
                                        if reasoning_provenance is not None and not cumulative:
                                            reasoning_provenance["wrapped"] = (
                                                reasoning_provenance.get("wrapped", 0) + 1
                                            )
                                            _prov_entry = {"len": 0}
                                            reasoning_provenance.setdefault("wraps", []).append(
                                                _prov_entry
                                            )
                                        elif reasoning_provenance is not None:
                                            _prov_entry = {"len": 0, "at": len(cumulative)}
                                            reasoning_provenance.setdefault("later", []).append(
                                                _prov_entry
                                            )
                                        cumulative += "<think>"
                                        in_thinking = True
                                    cumulative += reasoning
                                    if _prov_entry is not None:
                                        _prov_entry["len"] += len(reasoning)
                                    yield cumulative

                                token = delta.get("content", "")
                                if (
                                    token
                                    and answer_stops is not None
                                    and not data.get(_ANSWER_STOPS_RELEASED)
                                ):
                                    token = answer_stops.feed(token)
                                    if answer_stops.hit is not None:
                                        _metadata_finish_reason = "stop"
                                        _metadata_stop_sequence = answer_stops.hit
                                        _metadata_usage = usage_at_answer_stop(
                                            _metadata_usage, _metadata_timings
                                        )
                                        # Ends the reply here; leaving the stream stops llama-server.
                                        buffer = "data: [DONE]\n"
                                if token:
                                    has_content_tokens = True
                                    answer_text += token
                                    if in_thinking:
                                        cumulative += "</think>"
                                        in_thinking = False
                                        _prov_entry = None
                                    cumulative += token
                                    yield cumulative
                        except json.JSONDecodeError:
                            logger.debug(f"Skipping malformed SSE line: {line[:100]}")
                    if _stream_done:
                        break  # exit outer for
                _cut = _quote_cut_event(
                    reasoning_text,
                    answer_text,
                    _metadata_finish_reason,
                    promote_reasoning_only,
                )
                if _cut is not None:
                    yield _cut
                if _metadata_usage or _metadata_timings or _metadata_finish_reason:
                    _metadata_usage = _backfill_usage_from_timings(
                        _metadata_usage, _metadata_timings
                    )
                    # A length-cut thought is compacted and searched next turn, not resumed.
                    _spent = (_metadata_usage or {}).get("completion_tokens") or 0
                    _metadata_usage = _with_reasoning_tokens(
                        _metadata_usage, self.reasoning_tokens(reasoning_text, _spent)
                    )
                    if (
                        record_cut_thought
                        and _metadata_finish_reason == "length"
                        and reasoning_text.strip()
                        and not answer_text.strip()
                        and not (cancel_event is not None and cancel_event.is_set())
                        and (max_tokens is None or _spent < max_tokens)
                    ):
                        self._mark_cut_thought(thread_id, resumed_reasoning + reasoning_text)
                    yield {
                        "type": "metadata",
                        # Never None: consumers call usage.get(...).
                        "usage": _metadata_usage or {},
                        "timings": _metadata_timings,
                        "finish_reason": _metadata_finish_reason,
                        "stop_sequence": _metadata_stop_sequence,
                    }

        except _LlamaStreamCancelled:
            return
        except httpx.ConnectError as e:
            # Server already down: an MTP crash reloads MTP-free in background and fails this
            # request; otherwise GPU pressure from a concurrent training run likely SIGKILL'd it, so
            # respawn the same config and retry once (bounded by private flag, no duplicate output).
            if self._maybe_recover_from_mtp_crash(e):
                raise RuntimeError("Lost connection to llama-server")
            if _allow_respawn_retry and not cumulative and self._respawn_if_dead():
                logger.warning(
                    "llama-server was unreachable; respawned it and retrying the generation"
                )
                yield from _replay_on_replacement_server()
                return
            raise RuntimeError("Lost connection to llama-server")
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                return
            if _is_gpu_device_lost(e):
                self._retire_device_lost_server(served_by)
                if _allow_respawn_retry and not cumulative and self._respawn_if_dead():
                    logger.warning(
                        "llama-server lost its GPU device; restarted it and retrying the generation"
                    )
                    yield from _replay_on_replacement_server()
                    return
                raise
            self._maybe_recover_from_mtp_crash(e)
            raise

    def _llama_post_json(self, path: str, body: dict) -> Optional[dict]:
        """A small JSON call to llama-server; None on any failure."""
        try:
            with httpx.Client(
                timeout = httpx.Timeout(30.0, connect = 10),
                headers = self._auth_headers,
                trust_env = False,
                verify = _local_ssl_context(),
            ) as client:
                resp = client.post(f"{self.base_url}{path}", json = body)
            return resp.json() if resp.status_code == 200 else None
        except Exception:
            return None

    def reasoning_tokens(self, reasoning: str, completion_tokens) -> int:
        if not reasoning or not completion_tokens:
            return 0
        tokens = (
            self._llama_post_json("/tokenize", {"content": reasoning, "add_special": False}) or {}
        ).get("tokens")
        # llama-server reports no reasoning count; if /tokenize fails, estimate ~4 chars/token.
        count = len(tokens) if isinstance(tokens, list) else -(-len(reasoning) // 4)
        return min(count, int(completion_tokens))

    def _window_thinking_budget(
        self,
        messages: list[dict],
        tools: Optional[list],
        max_tokens: Optional[int],
        requested: Optional[int],
        enable_thinking: Optional[bool],
        chat_template_kwargs: Optional[dict],
        continue_final_message: bool = False,
        cancel_event = None,
        prompt_tokens: Optional[int] = None,
    ) -> Optional[int]:
        budget = self._room_thinking_budget(
            messages,
            tools,
            max_tokens,
            requested,
            enable_thinking,
            chat_template_kwargs,
            continue_final_message,
            cancel_event,
            prompt_tokens,
        )
        if not continue_final_message or (cancel_event is not None and cancel_event.is_set()):
            return budget
        return self._resumed_thought_budget(messages, budget)

    def _resumed_thought_budget(self, messages: list, budget: Optional[int]) -> Optional[int]:
        """Charge a resumed partial to the budget, or prefill spends it and runs through the forced close."""
        from core.inference.chat_template_helpers import (
            neutralize_control_markup_in_messages,
            trailing_assistant_resume_kind,
        )

        if trailing_assistant_resume_kind(messages) != "reasoning_content":
            return budget
        limit = getattr(self, "_reasoning_budget", -1) if budget is None else budget
        if limit < 0:
            return budget
        # Counted as sent: sanitizing can split a quoted marker into several tokens.
        (sent,) = neutralize_control_markup_in_messages(messages[-1:], None, self.markup_profile)
        partial = sent["reasoning_content"]
        tokens = (
            self._llama_post_json(
                "/tokenize", {"content": partial, "add_special": False, "parse_special": True}
            )
            or {}
        ).get("tokens")
        if not isinstance(tokens, list):
            return budget
        # One spare token covers a boundary merge: short reopens the hole, long costs one token.
        return max(limit, len(tokens) + 1)

    def _room_thinking_budget(
        self,
        messages: list[dict],
        tools: Optional[list],
        max_tokens: Optional[int],
        requested: Optional[int],
        enable_thinking: Optional[bool],
        chat_template_kwargs: Optional[dict],
        continue_final_message: bool = False,
        cancel_event = None,
        prompt_tokens: Optional[int] = None,
    ) -> Optional[int]:
        if (
            enable_thinking is False
            or not self._supports_reasoning
            or (cancel_event is not None and cancel_event.is_set())
        ):
            return requested
        from core.inference import cut_thought

        server_budget = getattr(self, "_reasoning_budget", -1)
        if requested is None and server_budget >= 0:
            requested = server_budget
        if prompt_tokens is not None:
            return cut_thought.window_budget(
                self._effective_context_length, prompt_tokens, max_tokens, requested
            )
        try:
            prompt = self.count_chat_tokens(
                self._countable_messages(messages),
                None,
                tools,
                strict = True,
                chat_template_kwargs = chat_template_kwargs,
                continue_final_message = continue_final_message,
                should_abort = lambda: bool(cancel_event and cancel_event.is_set()),
            )
        except Exception:
            try:
                prompt = estimate_messages_tokens_dense(self._countable_messages(messages))
                prompt += estimate_messages_tokens_dense(tools or [])
            except Exception:
                return requested
        return cut_thought.window_budget(
            self._effective_context_length, prompt, max_tokens, requested
        )

    def _mark_cut_thought(self, thread_id: Optional[str], thought: str) -> bool:
        from core.inference import cut_thought

        kept, close = self._close_cut_thought(thought)
        if not cut_thought.mark(thread_id, kept, close):
            return False
        logger.info(
            "Thought cut by the context window (%d chars); closed with %r and "
            "the thread's next request compacts",
            len(kept),
            close,
        )
        return True

    def _close_cut_thought(self, thought: str) -> tuple[str, str]:
        """Thought minus last tokens and template close marker; else whole thought, no marker."""
        from core.inference import cut_thought

        kept = thought.strip()
        tokens = (
            self._llama_post_json("/tokenize", {"content": kept, "add_special": False}) or {}
        ).get("tokens")
        if isinstance(tokens, list) and len(tokens) > cut_thought.BACKTRACK_TOKENS:
            text = (
                self._llama_post_json(
                    "/detokenize", {"tokens": tokens[: -cut_thought.BACKTRACK_TOKENS]}
                )
                or {}
            ).get("content")
            if isinstance(text, str) and text.strip():
                kept = text.strip()
        cache_key = getattr(self, "_model_identifier", None) or self.base_url
        cached = getattr(self, "_thought_close_marker", None)
        if cached is not None and cached[0] == cache_key:
            return kept, cached[1]
        close = cut_thought.close_marker_from_template(
            lambda messages: (
                self._llama_post_json(
                    "/apply-template", {"messages": messages, "add_generation_prompt": False}
                )
                or {}
            ).get("prompt")
        )
        self._thought_close_marker = (cache_key, close)
        return kept, close
