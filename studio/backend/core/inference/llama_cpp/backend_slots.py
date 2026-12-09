# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LlamaCppBackend: lifecycle, slot save and restore."""

import contextlib
import httpx
import os
import shutil
import uuid

from typing import (
    Callable,
    Optional,
)
from pathlib import Path
from core.inference.llama_server_args import _flag_name

from .core_types import (
    _SLOT_RESUME_STRICT_FLAGS,
    _SLOT_SAVE_HTTP_TIMEOUT,
    _SLOT_SAVE_MAX_BYTES,
    _SlotLaunchFingerprint,
)
from .gguf_cache import (
    _SHARD_FULL_RE,
)
from .launch_flags import (
    _LLAMA_ARG_FALSE_VALUES,
)
from .launch_support import (
    _local_ssl_context,
)
from .log import (
    logger,
)
from .memory_policy import (
    _kv_bytes_per_elem,
)


class _SlotsMixin:
    def _probe_mtp_decode(self, timeout: float = 60.0) -> bool:
        """/health can pass while MTP crashes on decode; probe a completion. False on error."""
        url = f"{self.base_url}/completion"
        payload = {"prompt": "Hi", "n_predict": 4, "temperature": 0.0, "stream": False}
        try:
            resp = httpx.post(
                url,
                json = payload,
                timeout = timeout,
                headers = self._auth_headers,
                trust_env = False,
                verify = _local_ssl_context(),
            )
        except Exception as e:
            logger.debug(f"MTP decode probe failed: {e}")
            return False
        if resp.status_code != 200:
            logger.debug(f"MTP decode probe returned HTTP {resp.status_code}")
            return False
        # A crash can drop the connection or kill the process right after a reply.
        if self._process is not None and self._process.poll() is not None:
            return False
        return True

    def _slot_launch_fingerprint(self) -> "_SlotLaunchFingerprint":
        # KV validity keys on extra args, stat'd sidecar weights, effective ctx.
        sidecars = []
        for path in self._sidecar_weight_files():
            try:
                st = os.stat(path)
                sidecars.append((path, st.st_size, st.st_mtime_ns))
            except OSError:
                sidecars.append((path, None, None))
        return _SlotLaunchFingerprint(
            tuple(self._extra_args or ()),
            tuple(sidecars),
            self._requested_n_ctx,
            self._effective_context_length,
            self._effective_cache_types,
            self.effective_parallel_slots,
            self._swa_full,
            self._kv_cache_unified,
            self._n_ubatch,
            self._flash_attn_enabled,
        )

    def _slot_context_capacity(self) -> Optional[int]:
        # The reconciled effective context is already per slot (/props n_ctx).
        if self._effective_context_length:
            return int(self._effective_context_length)
        if not self._requested_n_ctx:
            return None
        return int(self._requested_n_ctx) // (
            1 if self._kv_cache_unified else self.effective_parallel_slots
        )

    def slot_resume_fits(self, manifest: dict) -> bool:
        """Only the context fields may differ: saved KV stays valid if every slot still fits (#9037)."""
        saved = manifest.get("launch")
        current = self._slot_launch_fingerprint()
        if not isinstance(saved, (tuple, list)) or len(saved) != len(current):
            return False
        saved = _SlotLaunchFingerprint(*saved)
        saved_regime = manifest.get("long_rope")
        if saved == current:
            # Old manifests keep strict reuse; never restore across a hidden long_rope switch.
            return "long_rope" not in manifest or saved_regime is self._slot_long_rope
        neutral = {"requested_n_ctx": None, "effective_context_length": None}
        if saved._replace(**neutral) != current._replace(**neutral):
            return False
        capacity = self._slot_context_capacity()
        slots = manifest.get("slots") or []
        if capacity is None or not slots:
            return False
        # These can move the RoPE threshold or n_ctx_seq.
        if os.environ.get("LLAMA_ARG_KV_UNIFIED_PER_SLOT") or any(
            _flag_name(str(arg)) in _SLOT_RESUME_STRICT_FLAGS for arg in current.extra_args
        ):
            return False
        if self._slot_long_rope is None or saved_regime is not self._slot_long_rope:
            return False
        try:
            return all(0 < int(entry.get("n_saved") or 0) <= capacity for entry in slots)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _gguf_load_source_identity(path: str, mmproj_path: Optional[str] = None) -> Optional[tuple]:
        """Identity of the exact GGUF inode(s) handed to the resident process."""
        p = Path(path)
        paths = [p]
        match = _SHARD_FULL_RE.match(p.name)
        if match:
            prefix, _first, total = match.groups()
            paths = [
                p.with_name(f"{prefix}-{index:05d}-of-{total}{p.suffix}")
                for index in range(1, int(total) + 1)
            ]
        try:
            identity = []
            for shard in paths:
                resolved = shard.resolve()
                stat = shard.stat()
                identity.append(
                    (
                        str(resolved),
                        stat.st_dev,
                        stat.st_ino,
                        stat.st_size,
                        stat.st_mtime_ns,
                    )
                )
            if mmproj_path:
                projector = Path(mmproj_path)
                resolved = projector.resolve()
                stat = projector.stat()
                identity.append(
                    (
                        "mmproj",
                        str(resolved),
                        stat.st_dev,
                        stat.st_ino,
                        stat.st_size,
                        stat.st_mtime_ns,
                    )
                )
            return tuple(identity)
        except (OSError, RuntimeError):
            return None

    def _gguf_file_identity(self, path) -> Optional[tuple]:
        # (size, mtime_ns) per shard: a split GGUF keys KV validity on every sibling.
        p = Path(path)
        paths = [p]
        m = _SHARD_FULL_RE.match(p.name)
        if m:
            prefix, _first, total = m.groups()
            paths = [
                p.with_name(f"{prefix}-{i:05d}-of-{total}{p.suffix}")
                for i in range(1, int(total) + 1)
            ]
        try:
            return tuple((sp.stat().st_size, sp.stat().st_mtime_ns) for sp in paths)
        except OSError:
            return None

    _SIDECAR_WEIGHT_FLAGS = (
        "--mmproj",
        "-mm",
        "--lora",
        "--lora-scaled",
        "--control-vector",
        "--control-vector-scaled",
    )

    def _sidecar_weight_files(self) -> list[str]:
        # llama.cpp: comma-separated paths, FNAME:SCALE on -scaled (older builds: FNAME SCALE).
        args = [str(a).strip() for a in (self._extra_args or ())]
        files: list[str] = []
        for i, arg in enumerate(args):
            flag = _flag_name(arg)
            _, sep, inline = arg.partition("=")
            if flag not in self._SIDECAR_WEIGHT_FLAGS:
                continue
            operand = inline if sep else (args[i + 1] if i + 1 < len(args) else "")
            if not operand:
                continue
            candidates = [operand]
            pieces = [p for p in operand.split(",") if p]
            if len(pieces) > 1:
                candidates.extend(pieces)
            if flag.endswith("-scaled"):
                for item in list(candidates):
                    # ":<number>" tail is a scale; rpartition spares drive letters.
                    head, colon, tail = item.rpartition(":")
                    if not (colon and head):
                        continue
                    try:
                        float(tail)
                    except ValueError:
                        continue
                    candidates.append(head)
            for cand in candidates:
                if cand not in files:
                    files.append(cand)
        # The --ple Engram table: part of the weights, added to the launch, not to _extra_args.
        ple = self._ple_path_for(getattr(self, "_gguf_path", None))
        if ple and ple not in files:
            files.append(ple)
        lora = getattr(self, "_gguf_lora_path", None)
        if lora and lora not in files:
            files.append(lora)
        return files

    def _prompt_cache_off(self) -> bool:
        # Caching off makes restores useless; last prompt-cache flag wins, env only when unset.
        last = None
        for arg in self._extra_args or ():
            flag = arg.strip().split("=", 1)[0]
            if flag in ("--cache-prompt", "--no-cache-prompt"):
                last = flag
        if last is not None:
            return last == "--no-cache-prompt"
        if self._prompt_cache_disabled:
            return True
        if os.environ.get("LLAMA_ARG_NO_CACHE_PROMPT") is not None:
            return True
        env = (os.environ.get("LLAMA_ARG_CACHE_PROMPT") or "").strip().lower()
        return env in _LLAMA_ARG_FALSE_VALUES

    def _slot_cached_tokens(self) -> Optional[int]:
        """Tokens GET /slots reports, None when it cannot. A restored slot counts 0 until it runs a task."""
        try:
            resp = httpx.get(
                f"{self.base_url}/slots",
                headers = self._auth_headers,
                timeout = 2.0,
                trust_env = False,
                verify = _local_ssl_context(),
            )
            if resp.status_code != 200:
                return None
            return sum(int(slot["n_prompt_tokens"]) for slot in resp.json() if "id_task" in slot)
        except Exception:
            return None

    def save_slots_for_resume(
        self, should_abort: Optional[Callable[[], bool]] = None
    ) -> Optional[dict]:
        if (
            not self.is_loaded
            or not self._slot_save_dir
            or not self._gguf_path
            or self._prompt_cache_off()
        ):
            return None
        # phi3 GGUFs have a window but no key/value length; llama.cpp uses a non-SWA cache.
        if (
            (self._sliding_window or 0) > 0
            and self._kv_key_length is not None
            and self._kv_value_length is not None
            and not self._swa_full
        ):
            logger.debug("Skipping slot save: compact SWA cache cannot be reused after restart")
            return None
        save_dir = Path(self._slot_save_dir)
        gguf_stat = self._gguf_file_identity(self._gguf_path)
        if gguf_stat is None:
            return None
        launch = self._slot_launch_fingerprint()
        # GGUF or sidecar swapped on disk: live KV belongs to old weights, don't persist.
        if self._slot_loaded_identity is not None and self._slot_loaded_identity != (
            gguf_stat,
            launch,
        ):
            logger.debug("Skipping slot save: model files changed on disk since load")
            return None
        cached = self._slot_cached_tokens()
        try:
            context_total = (
                self._kv_cache_context_total
                or self._effective_context_length
                or self._context_length
                or 0
            )

            def kv_bytes(n_ctx: int, ctx_checkpoints: int = 0) -> int:
                return self._estimate_kv_cache_bytes(
                    n_ctx,
                    max(self._effective_cache_types, key = _kv_bytes_per_elem),
                    n_parallel = self.effective_parallel_slots,
                    swa_full = self._swa_full,
                    kv_unified = self._kv_cache_unified,
                    n_ubatch = self._n_ubatch,
                    ctx_checkpoints = ctx_checkpoints,
                    flash_attn = self._flash_attn_enabled,
                )

            # A save writes the cached tokens, not the whole window (#9037).
            estimate = kv_bytes(context_total if cached is None else min(cached, context_total))
            # Skip the write when the estimate alone exceeds the cap; no write-then-discard.
            if estimate > _SLOT_SAVE_MAX_BYTES:
                logger.info(
                    "Skipping slot save: estimated %d bytes exceeds cap %d "
                    "(raise UNSLOTH_SLOT_SAVE_MAX_BYTES to keep long chats across a reload)",
                    estimate,
                    _SLOT_SAVE_MAX_BYTES,
                )
                return None
            # The write has no size limit, so the disk must hold the most the slots can.
            # A 0 estimate means unknown, so require room for the whole cap.
            most = kv_bytes(context_total, self._slot_ctx_checkpoints)
            if shutil.disk_usage(save_dir).free < (most or _SLOT_SAVE_MAX_BYTES) + (1 << 30):
                logger.info("Skipping slot save: insufficient free disk")
                return None
        except Exception:
            pass
        token = uuid.uuid4().hex[:8]
        entries: list[dict] = []
        total_bytes = 0
        for slot in range(self.effective_parallel_slots):
            # A request pending mid-save waits on the gate; stop wasting its time.
            if should_abort is not None and should_abort():
                break
            filename = f"resume-{token}-slot{slot}.bin"
            path = save_dir / filename
            try:
                resp = httpx.post(
                    f"{self.base_url}/slots/{slot}",
                    params = {"action": "save"},
                    json = {"filename": filename},
                    headers = self._auth_headers,
                    timeout = _SLOT_SAVE_HTTP_TIMEOUT,
                    trust_env = False,
                    verify = _local_ssl_context(),
                )
            except Exception as e:
                logger.debug(f"slot {slot} save failed: {e}")
                with contextlib.suppress(OSError):
                    path.unlink()
                break
            if resp.status_code != 200:
                logger.debug(f"slot {slot} save returned HTTP {resp.status_code}")
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            try:
                body = resp.json()
                if not isinstance(body, dict):
                    raise ValueError("slot save response was not a JSON object")
                n_saved = int(body.get("n_saved") or 0)
            except Exception as e:
                # Clean up the written file (chat KV) on a malformed 200 too.
                logger.debug(f"slot {slot} save returned an invalid response: {e}")
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            if n_saved <= 0:
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            # Count bytes on disk, not the server's count, in case a binary under-reports.
            try:
                n_written = path.stat().st_size
            except OSError:
                n_written = 0
            total_bytes += n_written
            entries.append({"id": slot, "filename": filename, "n_saved": n_saved})
            if total_bytes > _SLOT_SAVE_MAX_BYTES:
                break  # already over the cap; the discard below cleans up
        if not entries:
            return None
        if total_bytes > _SLOT_SAVE_MAX_BYTES:
            logger.info(
                "Discarding slot save: %d bytes exceeds cap %d",
                total_bytes,
                _SLOT_SAVE_MAX_BYTES,
            )
            for entry in entries:
                with contextlib.suppress(OSError):
                    (save_dir / entry["filename"]).unlink()
            return None
        return {
            "dir": self._slot_save_dir,
            "binary": self._slot_save_binary,
            "gguf": str(self._gguf_path),
            "gguf_stat": gguf_stat,
            "launch": launch,
            "long_rope": self._slot_long_rope,
            "slots": entries,
        }

    def restore_slots_for_resume(self, manifest: dict) -> None:
        if not self.is_loaded or not self._slot_save_dir:
            return
        for entry in manifest.get("slots") or []:
            try:
                resp = httpx.post(
                    f"{self.base_url}/slots/{int(entry['id'])}",
                    params = {"action": "restore"},
                    json = {"filename": str(entry["filename"])},
                    headers = self._auth_headers,
                    timeout = _SLOT_SAVE_HTTP_TIMEOUT,
                    trust_env = False,
                    verify = _local_ssl_context(),
                )
            except Exception as e:
                logger.debug(f"slot restore failed: {e}")
                break
            if resp.status_code != 200:
                logger.debug(f"slot {entry.get('id')} restore returned HTTP {resp.status_code}")
