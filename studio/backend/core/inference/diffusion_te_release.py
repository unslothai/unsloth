# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Releases text encoders during denoise on unified memory, with a bit-exact reload."""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Optional

from utils.process_lifetime import pid_is_running

RELEASE_ENV = "UNSLOTH_DIFFUSION_RELEASE_TEXT_ENCODER"
# 0 snapshots every released tensor, even those the encoder's own files hold.
SOURCE_REUSE_ENV = "UNSLOTH_DIFFUSION_TE_RELEASE_FROM_SOURCE"
# Set by a loader that knows the safetensors files an encoder was built from.
WEIGHT_FILES_ATTR = "_unsloth_weight_files"
# A folder with more files than this is not one encoder's checkpoint.
_MAX_SOURCE_FILES = 64
_MAX_CANDIDATES = 4
TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4")
# Tensors below this stay resident: they are negligible next to the projections.
_MIN_RELEASE_BYTES = 1 << 20
# Bounds the host copy a write holds at once: unified memory has no second pool to spill to.
_SHARD_BYTES = 512 << 20
_SNAPSHOT_DIR = "text_encoder_release"


def release_override() -> Optional[bool]:
    value = (os.environ.get(RELEASE_ENV) or "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return None


def source_reuse_enabled() -> bool:
    return (os.environ.get(SOURCE_REUSE_ENV) or "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _source_files(encoder: Any) -> list[Path]:
    tagged = getattr(encoder, WEIGHT_FILES_ATTR, None)
    if tagged:
        files = [Path(str(f)) for f in tagged]
    else:
        files = []
        for name in (
            getattr(encoder, "name_or_path", None),
            getattr(getattr(encoder, "config", None), "_name_or_path", None),
        ):
            try:
                folder = Path(str(name)) if name else None
                if folder is not None and folder.is_dir():
                    files = sorted(folder.glob("*.safetensors"))
                    break
            except OSError:
                continue
    files = [f for f in files if f.suffix == ".safetensors" and f.is_file()]
    return files if len(files) <= _MAX_SOURCE_FILES else []


def _safetensors_dtype(name: str) -> Any:
    import torch
    return {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
        "F8_E5M2": getattr(torch, "float8_e5m2", None),
        "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
        "U64": torch.uint64,
        "U32": torch.uint32,
        "U16": torch.uint16,
    }.get(str(name))


def _same_bytes(a: Any, b: Any) -> bool:
    import torch
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(
        a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)
    )


def release_wanted(plan: Any) -> tuple[bool, str]:
    """Auto engages only on unified memory when weights plus generation headroom exceed the safe budget."""
    forced = release_override()
    if forced is not None:
        return forced, f"{RELEASE_ENV}={'1' if forced else '0'}"
    try:
        memory = plan.device_memory
        if getattr(memory, "memory_kind", None) != "unified_memory":
            return False, "not unified memory"
        estimates = plan.estimates
        budget = estimates.get("safe_device_budget_mib")
        required = estimates.get("resident_required_mib")
        encoders = estimates.get("text_encoder_dense_mib")
    except Exception:  # noqa: BLE001 - no plan, no release
        return False, "no memory plan"
    if budget is None or required is None or not encoders:
        return False, "budget or text-encoder size unknown"
    if int(required) <= int(budget):
        return (
            False,
            f"weights and generation headroom ({required} MiB) fit the {budget} MiB budget",
        )
    return True, (
        f"unified memory: weights and generation headroom ({required} MiB) exceed the {budget} MiB budget, "
        f"and the text encoders ({encoders} MiB) run once per prompt"
    )


def _snapshot_root() -> Path:
    try:
        from utils.paths.storage_roots import cache_root
        return Path(cache_root()) / _SNAPSHOT_DIR
    except Exception:  # noqa: BLE001 - no Studio home (tests, bare scripts): the system temp dir
        import tempfile
        return Path(tempfile.gettempdir()) / f"unsloth_{_SNAPSHOT_DIR}"


def _pid_alive(pid: int) -> bool:
    return pid == 1 or pid_is_running(pid)


def _sweep_stale(root: Path) -> None:
    """Delete snapshots a crashed backend left behind (the directory name carries its pid)."""
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        pid_text = entry.name.split("-", 1)[0]
        if pid_text.isdigit() and int(pid_text) != os.getpid() and not _pid_alive(int(pid_text)):
            shutil.rmtree(entry, ignore_errors = True)


def _offload_hooked(module: Any) -> bool:
    """accelerate / diffusers offload hooks move weights themselves; never release under them."""
    for sub in module.modules():
        if (
            getattr(sub, "_hf_hook", None) is not None
            or getattr(sub, "_diffusers_hook", None) is not None
        ):
            return True
    return False


def _plain_tensor(tensor: Any) -> bool:
    import torch
    return type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.device.type != "meta"


class TextEncoderReleaser:
    def __init__(
        self,
        encoders: list[tuple[str, Any]],
        *,
        logger: Any = None,
        should_release: Optional[Callable[[int], tuple[bool, str]]] = None,
    ) -> None:
        self._encoders = encoders
        self._logger = logger
        self._should_release = should_release
        self._lock = threading.RLock()
        self._released = False
        self._snapshot: Optional[Path] = None
        self._shards: list[Path] = []
        self._prepared = False
        # Open handles keep a source file's bytes readable even if the path is replaced or deleted meanwhile.
        self._source_handles: list[Any] = []
        # key -> (index into _source_handles, tensor name in that file)
        self._from_source: dict[str, tuple[int, str]] = {}
        # key -> (owner module, leaf name, is_parameter)
        self._slots: dict[str, tuple[Any, str, bool]] = {}
        self._aliases: dict[str, list[tuple[Any, str]]] = {}
        self._released_bytes = 0
        self._bytes: dict[str, int] = {}
        self._hooks: list[Any] = []
        self.reloads = 0
        self.releases = 0
        self._collect()
        self._install_hooks()
        self._finalizer = weakref.finalize(self, _remove_dir, None)

    def _collect(self) -> None:
        seen: set[int] = set()
        for attr, encoder in self._encoders:
            for module_name, module in encoder.named_modules():
                for leaf, param in list(module._parameters.items()):
                    if param is None or id(param) in seen:
                        continue
                    seen.add(id(param))
                    if param.numel() * param.element_size() >= _MIN_RELEASE_BYTES:
                        self._slots[f"{attr}.{module_name}.{leaf}"] = (module, leaf, True)
                for leaf, buf in list(module._buffers.items()):
                    if buf is None or id(buf) in seen or leaf in module._non_persistent_buffers_set:
                        continue
                    seen.add(id(buf))
                    if buf.numel() * buf.element_size() >= _MIN_RELEASE_BYTES:
                        self._slots[f"{attr}.{module_name}.{leaf}"] = (module, leaf, False)
        holders: dict[int, list[tuple[Any, str]]] = {}
        for _, encoder in self._encoders:
            for module in encoder.modules():
                for table in (module._parameters, module._buffers):
                    for leaf, tensor in table.items():
                        if tensor is not None:
                            holders.setdefault(id(tensor), []).append((module, leaf))
        self._aliases = {key: holders[id(self._tensor(key))] for key in self._slots}

    def _swap(self, key: str, value: Any) -> None:
        owner, leaf, is_param = self._slots[key]
        if is_param:
            owner._parameters[leaf].data = value
            return
        # Replace, never `.data =`: a view-backed buffer would keep its `_base` allocation alive.
        for module, name in self._aliases[key]:
            module._buffers[name] = value

    def _install_hooks(self) -> None:
        owners = {id(encoder): encoder for _, encoder in self._encoders}
        for holders in self._aliases.values():
            for module, _ in holders:
                owners.setdefault(id(module), module)

        def _pre_hook(module: Any, args: Any) -> None:
            if self._released:
                self.ensure_loaded()

        for owner in owners.values():
            self._hooks.append(owner.register_forward_pre_hook(_pre_hook))

    @property
    def released(self) -> bool:
        return self._released

    @property
    def releasable_bytes(self) -> int:
        return sum(
            getattr(owner, "_parameters" if is_param else "_buffers")[leaf].numel()
            * getattr(owner, "_parameters" if is_param else "_buffers")[leaf].element_size()
            for owner, leaf, is_param in self._slots.values()
        )

    def _tensor_bytes(self, key: str) -> int:
        return self._bytes.get(key, 0)

    def _tensor(self, key: str) -> Any:
        owner, leaf, is_param = self._slots[key]
        return (owner._parameters if is_param else owner._buffers)[leaf]

    def _match_sources(self) -> None:
        import torch
        from safetensors import safe_open

        for attr, encoder in self._encoders:
            keys = [
                k for k in self._slots if k.startswith(attr + ".") and k not in self._from_source
            ]
            if not keys:
                continue
            # Index only suffixes a key can ask for: all suffixes of a publisher's many-dotted name are quadratic.
            wanted: set[str] = set()
            for key in keys:
                parts = [p for p in key[len(attr) + 1 :].split(".") if p]
                wanted.update(".".join(parts[i:]) for i in range(len(parts)))
            longest = max(map(len, wanted), default = 0)
            by_suffix: dict[str, list[tuple[int, str]]] = {}
            for path in _source_files(encoder):
                try:
                    handle = safe_open(str(path), framework = "pt", device = "cpu")
                    names = list(handle.keys())
                except Exception:  # noqa: BLE001 - an unreadable file is just not a source
                    continue
                self._source_handles.append(handle)
                index = len(self._source_handles) - 1
                for name in names:
                    # Suffixes from the shortest up, stopping past the longest wanted one: bounded per name.
                    end = len(name)
                    start = end
                    while start > 0 and end - start <= longest:
                        dot = name.rfind(".", 0, start - 1) if start < end else name.rfind(".")
                        start = dot + 1
                        suffix = name[start:]
                        if len(suffix) > longest:
                            break
                        if suffix in wanted:
                            hits = by_suffix.setdefault(suffix, [])
                            if len(hits) < _MAX_CANDIDATES:
                                hits.append((index, name))
                        if dot < 0:
                            break
            if not by_suffix:
                continue
            for key in keys:
                parts = [p for p in key[len(attr) + 1 :].split(".") if p]
                candidates: list[tuple[int, str]] = []
                # Longest matching name suffix first: transformers may nest the checkpoint's names one level deeper.
                for i in range(len(parts)):
                    candidates = by_suffix.get(".".join(parts[i:]), [])
                    if candidates:
                        break
                tensor = self._tensor(key).detach()
                # diffusion_te_fp32 holds bf16 weights as fp16 and converts them again after a reload.
                held = tensor.dtype == torch.float16 and hasattr(
                    self._slots[key][0], "_unsloth_te_fp16_state"
                )
                dtypes = (tensor.dtype, torch.bfloat16) if held else (tensor.dtype,)
                for index, name in candidates[:_MAX_CANDIDATES]:
                    handle = self._source_handles[index]
                    try:
                        meta = handle.get_slice(name)
                        if _safetensors_dtype(meta.get_dtype()) not in dtypes or tuple(
                            meta.get_shape()
                        ) != tuple(tensor.shape):
                            continue
                        with torch.no_grad():
                            if _same_bytes(
                                handle.get_tensor(name).to(tensor.dtype), tensor.to("cpu")
                            ):
                                self._from_source[key] = (index, name)
                                break
                    except Exception:  # noqa: BLE001 - unreadable: snapshot this tensor instead
                        continue
        used = sorted({index for index, _ in self._from_source.values()})
        remap = {old: new for new, old in enumerate(used)}
        self._source_handles = [self._source_handles[i] for i in used]
        self._from_source = {k: (remap[i], name) for k, (i, name) in self._from_source.items()}

    def _prepare(self) -> None:
        if source_reuse_enabled():
            try:
                self._match_sources()
            except Exception as exc:  # noqa: BLE001 - reuse is an optimisation: snapshot everything
                self._from_source = {}
                self._source_handles = []
                self._note(
                    "info", "diffusion.text_encoder_release: snapshotting every tensor: %s", exc
                )
        if any(key not in self._from_source for key in self._slots):
            self._write_snapshot()
        self._prepared = True

    def _write_snapshot(self) -> None:
        import torch
        from safetensors.torch import save_file

        root = _snapshot_root()
        root.mkdir(parents = True, exist_ok = True)
        _sweep_stale(root)
        need = sum(
            self._tensor(key).numel() * self._tensor(key).element_size()
            for key in self._slots
            if key not in self._from_source
        )
        free = shutil.disk_usage(root).free
        if free < need + (1 << 30):
            raise RuntimeError(
                f"not enough free disk for the text-encoder snapshot ({need / 1e9:.1f} GB needed, "
                f"{free / 1e9:.1f} GB free under {root})"
            )
        snapshot = root / f"{os.getpid()}-{uuid.uuid4().hex[:10]}"
        snapshot.mkdir()
        self._finalizer.detach()
        self._finalizer = weakref.finalize(self, _remove_dir, str(snapshot))
        shards: list[Path] = []
        batch: dict[str, Any] = {}
        size = 0

        def _flush() -> None:
            nonlocal batch, size
            if not batch:
                return
            path = snapshot / f"shard-{len(shards):05d}.safetensors"
            save_file(batch, str(path))
            shards.append(path)
            batch, size = {}, 0

        with torch.no_grad():
            for key in self._slots:
                if key in self._from_source:
                    continue
                tensor = self._tensor(key).detach()
                batch[key] = tensor.to("cpu", copy = True).contiguous()
                size += tensor.numel() * tensor.element_size()
                if size >= _SHARD_BYTES:
                    _flush()
            _flush()
        self._snapshot = snapshot
        self._shards = shards

    def release(self) -> int:
        import torch
        with self._lock:
            if self._released or not self._slots:
                return 0
            why = ""
            if self._should_release is not None:
                try:
                    wanted, why = self._should_release(self.releasable_bytes)
                except Exception:  # noqa: BLE001 - optional predicate
                    return 0
                if not wanted:
                    return 0
            started = time.monotonic()
            try:
                for _, encoder in self._encoders:
                    if _offload_hooked(encoder):
                        raise RuntimeError("an offload hook manages these weights")
                for key in self._slots:
                    if not _plain_tensor(self._tensor(key)):
                        raise RuntimeError(f"{key} is not a plain dense tensor")
                if not self._prepared:
                    self._prepare()
            except Exception as exc:  # noqa: BLE001 - releasing is an optimisation: stay resident
                self._finalizer()
                self._note("warning", "diffusion.text_encoder_release: kept resident: %s", exc)
                self._slots = {}
                self._from_source = {}
                self._source_handles = []
                return 0
            released = 0
            with torch.no_grad():
                for key in self._slots:
                    tensor = self._tensor(key)
                    self._bytes[key] = tensor.numel() * tensor.element_size()
                    released += self._bytes[key]
                    self._swap(key, torch.empty(0, dtype = tensor.dtype, device = tensor.device))
            self._released = True
            self._released_bytes = released
            self.releases += 1
            _empty_device_cache()
            from_source = sum(
                self._tensor_bytes(key) for key in self._from_source if key in self._slots
            )
            if why:
                self._note("info", "diffusion.text_encoder_release: %s", why)
            self._note(
                "info",
                "diffusion.text_encoder_release: released %.2f GB of text-encoder weights for the denoise (%.2f s; "
                "%.2f GB reload from the encoder's own files, %.2f GB from a snapshot)",
                released / 1e9,
                time.monotonic() - started,
                from_source / 1e9,
                (released - from_source) / 1e9,
            )
            return released

    def _reload(self, items: list[tuple[str, Any, str]]) -> None:
        """``items``: key, open file, tensor name in it."""
        from .diffusion_fast_load import mapped_tensors_to_device

        by_device: dict[Any, list[tuple[str, Any, str]]] = {}
        for item in items:
            by_device.setdefault(self._tensor(item[0]).device, []).append(item)
        for device, group in by_device.items():
            copies = None
            if _on_cuda(device):
                views = [handle.get_tensor(name) for _, handle, name in group]
                copies = mapped_tensors_to_device(views, device)
            for index, (key, handle, name) in enumerate(group):
                value = handle.get_tensor(name).to(device) if copies is None else copies[index]
                self._swap(key, value)

    def ensure_loaded(self) -> None:
        import torch
        from safetensors import safe_open

        from .safetensors_pread import shared_memory_backend

        with self._lock:
            if not self._released:
                return
            started = time.monotonic()
            with torch.no_grad():
                self._reload(
                    [
                        (key, self._source_handles[i], name)
                        for key, (i, name) in self._from_source.items()
                    ]
                )
                for shard in self._shards:
                    # Opened anew each time, so none of its pages is held yet: read it into memory.
                    with safe_open(
                        str(shard), framework = "pt", device = "cpu", **shared_memory_backend()
                    ) as handle:
                        self._reload([(key, handle, key) for key in handle.keys()])
            self._released = False
            self.reloads += 1
            self._note(
                "info",
                "diffusion.text_encoder_release: reloaded %.2f GB of text-encoder weights in %.2f s",
                self._released_bytes / 1e9,
                time.monotonic() - started,
            )

    def close(self) -> None:
        """Drop the hooks and the snapshot; the weights stay as they are."""
        with self._lock:
            for hook in self._hooks:
                try:
                    hook.remove()
                except Exception:  # noqa: BLE001
                    pass
            self._hooks = []
            self._from_source = {}
            self._source_handles = []
            self._finalizer()

    def _note(self, level: str, msg: str, *args: Any) -> None:
        if self._logger is not None:
            getattr(self._logger, level)(msg, *args)


def _on_cuda(device: Any) -> bool:
    return device.type == "cuda"


def _remove_dir(path: Optional[str]) -> None:
    if path:
        shutil.rmtree(path, ignore_errors = True)


def _empty_device_cache() -> None:
    import torch
    for backend in ("mps", "cuda"):
        module = getattr(torch, backend, None)
        try:
            if module is not None and module.is_available():
                module.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _gguf_dense_cache_predicate(
    pipe: Any, plan: Any
) -> Optional[Callable[[int], tuple[bool, str]]]:
    if release_override() is not None:
        return None
    if getattr(getattr(plan, "device_memory", None), "memory_kind", None) != "unified_memory":
        return None
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return None
    from . import diffusion_gguf_dense_cache

    if not diffusion_gguf_dense_cache.has_installed_cache(transformer):
        return None
    return lambda nbytes, model = transformer: diffusion_gguf_dense_cache.needs_extra_bytes(
        model, nbytes
    )


def maybe_install(
    pipe: Any,
    plan: Any,
    *,
    logger: Any = None,
) -> Optional[TextEncoderReleaser]:
    try:
        wanted, reason = release_wanted(plan)
        should_release: Optional[Callable[[int], tuple[bool, str]]] = None
        if not wanted:
            should_release = _gguf_dense_cache_predicate(pipe, plan)
            if should_release is None:
                return None
            reason = "armed for unified-memory GGUF dense cache headroom"
        encoders = [
            (attr, getattr(pipe, attr))
            for attr in TEXT_ENCODER_ATTRS
            if _is_module(getattr(pipe, attr, None))
        ]
        if not encoders:
            return None
        releaser = TextEncoderReleaser(encoders, logger = logger, should_release = should_release)
        if not releaser._slots:
            releaser.close()
            return None
        if logger is not None:
            logger.info(
                "diffusion.text_encoder_release: %s for %s (%.2f GB): %s",
                "on" if wanted else "armed",
                ", ".join(a for a, _ in encoders),
                releaser.releasable_bytes / 1e9,
                reason,
            )
        return releaser
    except Exception as exc:  # noqa: BLE001 - an optimisation: the encoders stay resident
        if logger is not None:
            logger.warning("diffusion.text_encoder_release: not installed: %s", exc)
        return None


def _is_module(value: Any) -> bool:
    try:
        import torch
        return isinstance(value, torch.nn.Module)
    except Exception:  # noqa: BLE001
        return False
