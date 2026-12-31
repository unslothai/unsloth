# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple, Optional

from loggers import get_logger
from utils.kernel_install import (
    CAUSAL_CONV1D,
    MAMBA_SSM,
    PinnedKernel,
    hipcc_gcc_install_dir,
    install_prebuilt,
    source_build_command,
    source_build_run_kwargs,
    uninstall_command,
)
from utils.wheel_utils import (
    direct_wheel_url,
    install_wheel,
    is_windows_wheel_env,
    mamba_ssm_pure_wheel_url,
    pinned_source_build_supported,
    probe_torch_wheel_env,
    url_exists,
)

logger = get_logger(__name__)

StatusCb = Optional[Callable[[str], None]]

# Lowercased-id substrings, shared with the training worker; these cannot load without mamba_ssm.
REQUIRED_SSM_MODEL_SUBSTRINGS = (
    "nemotron_h",
    "nemotron-h",
    "nemotron-3-nano",
    "falcon_h1",
    "falcon-h1",
    "granite-4.0-h",
    "granitemoehybrid",
)
SSM_MODEL_SUBSTRINGS = REQUIRED_SSM_MODEL_SUBSTRINGS + (
    "mamba",
    "jamba",
    "zamba",
    "bamba",
)
# These types run mamba_ssm (matched on resolved config, so renamed ids count); the rest have a torch path.
REQUIRED_SSM_MODEL_TYPES = frozenset({"nemotron_h", "falcon_h1", "granitemoehybrid"})
SSM_MODEL_TYPES = REQUIRED_SSM_MODEL_TYPES | frozenset(
    {"bamba", "jamba", "zamba", "zamba2", "mamba", "mamba2", "falcon_mamba"}
)
CAUSAL_CONV1D_MODEL_SUBSTRINGS = (
    "nemotron_h",
    "nemotron-h",
    "nemotron-3-nano",
    "falcon_h1",
    "falcon-h1",
    "granite-4.0-h",
    "granitemoehybrid",
    "lfm2",
    "mamba",
    "jamba",
    "zamba",
    "bamba",
)
# unsloth-zoo runs these on Triton without causal_conv1d, unless disabled or unsupported here.
ZOO_GDN_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_moe", "qwen3_next"})
ZOO_GDN_MODEL_SUBSTRINGS = (
    "qwen3.5",
    "qwen3_5",
    "qwen3.6",
    "qwen3_6",
    "qwen3-next",
    "qwen3_next",
)
ZOO_TRITON_CAUSAL_CONV1D_KILL_SWITCH = "UNSLOTH_DISABLE_TRITON_CAUSAL_CONV1D"
# Present in the zoo source from the release that added the decode kernel.
_ZOO_GDN_DECODE_KERNEL_MARKER = "def triton_causal_conv1d_update("
_TRANSFORMERS_CAUSAL_CONV1D_MODEL_TYPE_CACHE: dict[tuple[str, str], bool | None] = {}
# Mamba-2 types zoo can run on Triton alone (transformers >= 5.15); Mamba-1 families need selective_scan_cuda.
MAMBA2_TRITON_MODEL_TYPES = frozenset(
    {"nemotron_h", "falcon_h1", "granitemoehybrid", "bamba", "zamba2", "mamba2"}
)
_ZOO_MAMBA2_TRITON_MARKERS = ("def install_mamba_ssm_triton_conv", "_MAMBA2_MODELING")
_TRANSFORMERS_HUB_DECORATOR_FLOOR = (5, 15)


def zoo_triton_causal_conv1d_enabled() -> bool:
    return os.environ.get(ZOO_TRITON_CAUSAL_CONV1D_KILL_SWITCH, "0") != "1"


@functools.lru_cache(maxsize = 1)
def _zoo_triton_platform_usable() -> bool:
    """Reads torch's version metadata so model loads need not import torch."""
    if sys.platform == "darwin" or importlib.util.find_spec("triton") is None:
        return False
    torch = sys.modules.get("torch")
    if torch is not None:
        version = getattr(torch, "version", None)
        return bool(getattr(version, "cuda", None)) and not getattr(version, "hip", None)
    try:
        local = importlib.metadata.version("torch").partition("+")[2].lower()
    except importlib.metadata.PackageNotFoundError:
        return False
    if local.startswith(("rocm", "cpu")):
        return False
    return local.startswith("cu") or (not local and sys.platform.startswith("linux"))


@functools.lru_cache(maxsize = 1)
def _zoo_gdn_decode_kernel_present() -> bool:
    """Reads source from sys.path, so an import-guard stub in sys.modules cannot answer."""
    try:
        spec = importlib.machinery.PathFinder.find_spec("unsloth_zoo")
    except (ImportError, ValueError):
        return False
    for location in (spec.submodule_search_locations or ()) if spec is not None else ():
        source = Path(location) / "temporary_patches" / "gdn_causal_conv1d.py"
        try:
            if _ZOO_GDN_DECODE_KERNEL_MARKER in source.read_text(encoding = "utf-8", errors = "ignore"):
                return True
        except OSError:
            continue
    return False


def zoo_triton_causal_conv1d_usable() -> bool:
    return (
        zoo_triton_causal_conv1d_enabled()
        and _zoo_triton_platform_usable()
        and _zoo_gdn_decode_kernel_present()
    )


def _is_zoo_gdn_model_type(model_type: str) -> bool:
    return _base_model_type(model_type) in ZOO_GDN_MODEL_TYPES


class SsmKernels(NamedTuple):
    causal_conv1d: bool
    mamba_ssm: bool
    mamba_ssm_required: bool
    probe: str
    model_types: frozenset[str] = frozenset()
    # (namespace, module) pairs from auto_map, as named under transformers_modules.
    remote_code: frozenset = frozenset()
    # A failed install must refuse the load; mamba_ssm_required alone only justifies a source build.
    mamba_ssm_fatal: bool = False
    # Whether remote code runs; an auto_map alone is not enough if a native class loads with trust_remote_code off.
    remote_code_used: bool = False


def _base_model_type(model_type: str) -> str:
    candidate = model_type.strip().lower().replace("-", "_")
    for suffix in ("_text", "_vision"):
        candidate = candidate.removesuffix(suffix)
    return candidate


def model_is_ssm(model_name: str) -> bool:
    name = (model_name or "").lower()
    return any(sub in name for sub in SSM_MODEL_SUBSTRINGS)


def model_requires_mamba_ssm(model_name: str) -> bool:
    name = (model_name or "").lower()
    return any(sub in name for sub in REQUIRED_SSM_MODEL_SUBSTRINGS)


def model_wants_causal_conv1d(model_name: str) -> bool:
    name = (model_name or "").lower()
    if any(sub in name for sub in CAUSAL_CONV1D_MODEL_SUBSTRINGS):
        return True
    return (
        any(sub in name for sub in ZOO_GDN_MODEL_SUBSTRINGS)
        and not zoo_triton_causal_conv1d_usable()
    )


def _normalized_model_identifier(value: str) -> str:
    return "".join(
        character for character in value.lower() if character.isascii() and character.isalnum()
    )


def _transformers_models_dir() -> Path | None:
    """Avoids importing transformers, which snapshots kernel gates."""
    try:
        spec = importlib.util.find_spec("transformers")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locations = list(getattr(spec, "submodule_search_locations", None) or ())
    origin = getattr(spec, "origin", None)
    if not locations and origin:
        locations = [str(Path(origin).parent)]
    for location in locations:
        models_dir = Path(location) / "models"
        if models_dir.is_dir():
            return models_dir
    return None


def _transformers_model_type_uses_causal_conv1d(model_type: str) -> bool | None:
    candidate = model_type.strip().lower().replace("-", "_")
    if not candidate or any(
        not (character.isascii() and (character.isalnum() or character == "_"))
        for character in candidate
    ):
        return None
    models_dir = _transformers_models_dir()
    cache_key = (str(models_dir), candidate)
    if cache_key in _TRANSFORMERS_CAUSAL_CONV1D_MODEL_TYPE_CACHE:
        return _TRANSFORMERS_CAUSAL_CONV1D_MODEL_TYPE_CACHE[cache_key]

    result: bool | None = None
    try:
        model_dir = models_dir / candidate if models_dir is not None else None
        if model_dir is not None and model_dir.is_dir():
            for modeling_file in model_dir.glob("modeling_*.py"):
                try:
                    source = modeling_file.read_text(encoding = "utf-8", errors = "ignore")
                except OSError:
                    continue
                result = False
                if "causal_conv1d" in source:
                    result = True
                    break
    except Exception as exc:
        logger.debug("causal-conv1d model-type inspection skipped: %s", exc)

    _TRANSFORMERS_CAUSAL_CONV1D_MODEL_TYPE_CACHE[cache_key] = result
    return result


def _config_identifiers(model_config: dict) -> tuple[set[str], set[str]]:
    model_types: set[str] = set()
    architectures: set[str] = set()
    pending: list[Any] = [model_config]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            model_type = value.get("model_type")
            if isinstance(model_type, str):
                model_types.add(model_type)
            model_architectures = value.get("architectures")
            if isinstance(model_architectures, (list, tuple)):
                architectures.update(
                    architecture
                    for architecture in model_architectures
                    if isinstance(architecture, str)
                )
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    return model_types, architectures


def model_config_is_ssm(model_config: dict) -> bool | None:
    model_types, _ = _config_identifiers(model_config)
    if not model_types:
        return None
    return any(_base_model_type(model_type) in SSM_MODEL_TYPES for model_type in model_types)


def model_config_requires_mamba_ssm(model_config: dict) -> bool | None:
    model_types, _ = _config_identifiers(model_config)
    if not model_types:
        return None
    return any(
        _base_model_type(model_type) in REQUIRED_SSM_MODEL_TYPES for model_type in model_types
    )


# Used when there is no config to read.
_REQUIRED_MODEL_TYPE_BY_SUBSTRING = (
    ("nemotron_h", "nemotron_h"),
    ("nemotron-h", "nemotron_h"),
    ("nemotron-3-nano", "nemotron_h"),
    ("falcon_h1", "falcon_h1"),
    ("falcon-h1", "falcon_h1"),
    ("granite-4.0-h", "granitemoehybrid"),
    ("granitemoehybrid", "granitemoehybrid"),
)
_NATIVE_MODELING_CACHE: dict[tuple[str, str], bool] = {}


def native_modeling_available(model_type: str) -> bool:
    models_dir = _transformers_models_dir()
    if models_dir is None:
        return False
    key = (str(models_dir), model_type)
    if key not in _NATIVE_MODELING_CACHE:
        try:
            _NATIVE_MODELING_CACHE[key] = any((models_dir / model_type).glob("modeling_*.py"))
        except OSError:
            _NATIVE_MODELING_CACHE[key] = False
    return _NATIVE_MODELING_CACHE[key]


def _imports_mamba_ssm_unconditionally(source: str) -> bool:
    """Unparseable source counts as unconditional: it cannot be shown safe."""
    import ast

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return True

    def imports_mamba(statements) -> bool:
        for node in statements:
            if isinstance(node, ast.Import) and any(
                alias.name.split(".")[0] == "mamba_ssm" for alias in node.names
            ):
                return True
            if (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[0] == "mamba_ssm"
            ):
                return True
        return False

    for node in tree.body:
        if imports_mamba([node]):
            return True
        if isinstance(node, ast.Try) and imports_mamba(node.body):
            if any(
                any(isinstance(inner, ast.Raise) for inner in ast.walk(handler))
                for handler in node.handlers
            ):
                return True
    return False


_REMOTE_SOURCES: dict[tuple[str, str, str | None], str | None] = {}


def _remote_source_text(repo: str, filename: str, hf_token: str | None) -> str | None:
    key = (repo, filename, hf_token)
    if key in _REMOTE_SOURCES:
        return _REMOTE_SOURCES[key]
    text = None
    try:
        if os.path.isdir(repo):
            path = Path(repo) / filename
            text = path.read_text(encoding = "utf-8") if path.is_file() else None
        elif repo.count("/") == 1:
            text = _hub_cached_text(repo, filename)
            from utils.utils import hf_env_offline
            if text is None and not hf_env_offline():
                import urllib.request

                from utils.transformers_version import _hf_raw_url, _hf_urlopen

                headers = {"User-Agent": "unsloth-studio"}
                if isinstance(hf_token, str) and hf_token:
                    headers["Authorization"] = f"Bearer {hf_token}"
                request = urllib.request.Request(_hf_raw_url(repo, filename), headers = headers)
                with _hf_urlopen(request, timeout = 10) as response:
                    text = response.read().decode("utf-8", errors = "replace")
    except Exception as exc:
        logger.debug("Could not read %s from %s: %s", filename, repo, exc)
        text = None
    _REMOTE_SOURCES[key] = text
    return text


def _hub_cached_text(repo: str, filename: str) -> str | None:
    try:
        from utils.hf_cache_settings import get_hf_cache_paths

        repo_dir = Path(str(get_hf_cache_paths().hub_cache)) / (
            "models--" + repo.replace("/", "--")
        )
        ref = repo_dir / "refs" / "main"
        candidates = []
        if ref.is_file():
            candidates.append(
                repo_dir / "snapshots" / ref.read_text(encoding = "utf-8").strip() / filename
            )
        candidates += sorted(
            repo_dir.glob(f"snapshots/*/{filename}"), key = lambda p: p.stat().st_mtime, reverse = True
        )
        for path in candidates:
            if path.is_file():
                return path.read_text(encoding = "utf-8")
    except Exception as exc:
        logger.debug("HF cache lookup of %s in %s failed: %s", filename, repo, exc)
    return None


def _auto_maps(model_config) -> list[dict]:
    """The loader also runs sub-config auto_maps, such as text_config.auto_map."""
    if not isinstance(model_config, dict):
        return []
    try:
        from utils.security.remote_code_scan import iter_auto_maps
    except Exception:
        auto_map = model_config.get("auto_map")
        return [auto_map] if isinstance(auto_map, dict) else []
    return list(iter_auto_maps(model_config))


def _auto_model_entries(model_config):
    for auto_map in _auto_maps(model_config):
        for key, value in auto_map.items():
            if str(key).startswith("AutoModel"):
                yield key, value


def _remote_model_sources(checkpoint: str, model_config: dict) -> list[tuple[str, str]]:
    sources = []
    for _key, value in _auto_model_entries(model_config):
        for reference in value if isinstance(value, (list, tuple)) else (value,):
            if not isinstance(reference, str) or "." not in reference:
                continue
            source, _, reference = reference.rpartition("--")
            module = reference.rsplit(".", 1)[0]
            sources.append((source or checkpoint, module.replace(".", "/") + ".py"))
    return list(dict.fromkeys(sources))


def mamba_ssm_is_fatal(
    checkpoint: str,
    model_config: dict | None,
    model_types,
    *,
    trust_remote_code: bool | None,
    hf_token: str | None = None,
) -> bool:
    required_types = {t for t in model_types if t in REQUIRED_SSM_MODEL_TYPES}
    native = bool(required_types) and all(native_modeling_available(t) for t in required_types)
    sources = _remote_model_sources(checkpoint, model_config or {})
    if sources and (trust_remote_code or not native):
        for repo, filename in sources:
            text = _remote_source_text(repo, filename, hf_token)
            if text is None or _imports_mamba_ssm_unconditionally(text):
                return True
        return False
    return not native


def _name_mamba_ssm_is_fatal(model_name: str) -> bool:
    name = (model_name or "").lower()
    types = {model_type for sub, model_type in _REQUIRED_MODEL_TYPE_BY_SUBSTRING if sub in name}
    return bool(types) and not all(native_modeling_available(t) for t in types)


def model_config_wants_causal_conv1d(model_config: dict) -> bool | None:
    model_types, architectures = _config_identifiers(model_config)
    if model_config_is_ssm(model_config):
        return True
    # Before the source scan: their modeling files name causal_conv1d, which zoo covers.
    if model_types and all(_is_zoo_gdn_model_type(model_type) for model_type in model_types):
        return not zoo_triton_causal_conv1d_usable()
    source_requirements = {
        _transformers_model_type_uses_causal_conv1d(model_type) for model_type in model_types
    }
    if True in source_requirements:
        return True
    normalized = {_normalized_model_identifier(i) for i in model_types | architectures}

    def _matches(substrings: tuple[str, ...]) -> bool:
        needles = {_normalized_model_identifier(value) for value in substrings}
        return any(needle in identifier for identifier in normalized for needle in needles)

    if _matches(CAUSAL_CONV1D_MODEL_SUBSTRINGS):
        return True
    if _matches(ZOO_GDN_MODEL_SUBSTRINGS) and not zoo_triton_causal_conv1d_usable():
        return True
    if False in source_requirements:
        return False
    return None


def _local_adapter_base(model_load_target: str) -> str | None:
    try:
        folder = Path(model_load_target)
        if not folder.is_dir() or (folder / "config.json").is_file():
            return None
        adapter_config = folder / "adapter_config.json"
        if not adapter_config.is_file():
            return None
        import json

        base = json.loads(adapter_config.read_text(encoding = "utf-8-sig")).get(
            "base_model_name_or_path"
        )
    except Exception as exc:
        logger.debug("Could not read the adapter base of %s: %s", model_load_target, exc)
        return None
    return base if isinstance(base, str) and base.strip() else None


def _dependency_target(model_load_target: str, adapter_base: str | None) -> str:
    """The adapter still loads; its base only decides the kernels."""
    if adapter_base:
        return adapter_base
    return _local_adapter_base(model_load_target) or model_load_target


# A cold Hub config read can take seconds, so cache it once per process.
_MODEL_CONFIGS: dict[tuple[str, str | None], dict] = {}


def _resolved_model_config(model_load_target: str, hf_token: str | None) -> dict | None:
    key = (str(model_load_target), hf_token)
    if key in _MODEL_CONFIGS:
        return _MODEL_CONFIGS[key]
    try:
        from utils.transformers_version import _load_config_json
        model_config = _load_config_json(model_load_target, hf_token)
    except Exception as exc:
        logger.debug("Could not inspect model config for SSM kernels: %s", exc)
        model_config = None
    if not isinstance(model_config, dict):
        return None  # a miss may be transient: read again next time
    _MODEL_CONFIGS[key] = model_config
    return model_config


def resolve_ssm_kernels(
    model_name: str,
    model_load_target: str,
    hf_token: str | None,
    *,
    adapter_base: str | None = None,
    model_config: dict | None = None,
    trust_remote_code: bool | None = None,
) -> SsmKernels:
    target = _dependency_target(model_load_target, adapter_base)
    probe = target if target != model_load_target else model_name
    if model_config is None:
        model_config = _resolved_model_config(target, hf_token)
    model_types: frozenset[str] = frozenset()
    is_ssm = required = wants = None
    remote_code: frozenset = frozenset()
    if model_config is not None:
        remote_code = remote_code_modules(target, model_config)
        model_types = frozenset(
            _base_model_type(model_type) for model_type in _config_identifiers(model_config)[0]
        )
        is_ssm = model_config_is_ssm(model_config)
        required = model_config_requires_mamba_ssm(model_config)
        wants = model_config_wants_causal_conv1d(model_config)
        logger.info(
            "SSM kernels resolved from model architecture: causal-conv1d=%s mamba-ssm=%s",
            wants,
            is_ssm,
        )
    if is_ssm is None:
        is_ssm = model_is_ssm(probe)
    if required is None:
        required = model_requires_mamba_ssm(probe)
    if wants is None:
        wants = model_wants_causal_conv1d(probe)
    # zoo replaces causal_conv1d only in the native modeling modules; remote code may import it.
    if (
        not wants
        and remote_code
        and trust_remote_code is not False
        and any(_is_zoo_gdn_model_type(model_type) for model_type in model_types)
    ):
        wants = True
    ssm_types = {t for t in model_types if t in SSM_MODEL_TYPES}
    remote_code_used = bool(remote_code) and (
        bool(trust_remote_code)
        or not ssm_types
        or not all(native_modeling_available(t) for t in ssm_types)
    )
    fatal = False
    if is_ssm and required:
        if model_config is not None and model_types:
            fatal = mamba_ssm_is_fatal(
                target,
                model_config,
                model_types,
                trust_remote_code = trust_remote_code,
                hf_token = hf_token,
            )
        else:
            fatal = _name_mamba_ssm_is_fatal(probe)
    # Every mamba-ssm model also runs causal-conv1d.
    return SsmKernels(
        causal_conv1d = bool(wants or is_ssm),
        mamba_ssm = bool(is_ssm),
        mamba_ssm_required = bool(is_ssm and required),
        probe = probe,
        model_types = model_types,
        remote_code = remote_code,
        mamba_ssm_fatal = bool(fatal),
        remote_code_used = remote_code_used,
    )


def resolved_model_wants_causal_conv1d(
    model_name: str,
    model_load_target: str,
    hf_token: str | None,
    *,
    adapter_base: str | None = None,
) -> bool:
    return resolve_ssm_kernels(
        model_name, model_load_target, hf_token, adapter_base = adapter_base
    ).causal_conv1d


def resolved_model_is_ssm(
    model_name: str,
    model_load_target: str,
    hf_token: str | None,
    *,
    adapter_base: str | None = None,
) -> bool:
    return resolve_ssm_kernels(
        model_name, model_load_target, hf_token, adapter_base = adapter_base
    ).mamba_ssm


def refresh_transformers_kernel_gates(removed: bool = False) -> None:
    """This cannot rebind functions a modeling module already captured; never raises."""
    if "transformers" not in sys.modules:
        return
    try:
        import_utils = sys.modules.get("transformers.utils.import_utils")
        for gate_name in (
            "is_causal_conv1d_available",
            "is_mamba_ssm_available",
            "is_mamba_2_ssm_available",
        ):
            cache_clear = getattr(getattr(import_utils, gate_name, None), "cache_clear", None)
            if callable(cache_clear):
                cache_clear()
    except Exception as exc:
        logger.debug("Could not clear transformers' kernel gates: %s", exc)
    try:
        hub_kernels = sys.modules.get("transformers.integrations.hub_kernels")
        mapping = getattr(hub_kernels, "_KERNEL_MODULE_MAPPING", None)
        if isinstance(mapping, dict):
            # A removal also invalidates a cached module, not only a cached None.
            for key in [key for key, value in mapping.items() if removed or value is None]:
                if any(
                    kernel in str(key) for kernel in ("causal-conv1d", "causal_conv1d", "mamba")
                ):
                    mapping.pop(key, None)
    except Exception as exc:
        logger.debug("Could not refresh transformers' hub kernel map: %s", exc)


def _sanitized_module_name(name: str) -> str:
    # transformers.dynamic_module_utils._sanitize_module_name (4.57+, 5.x).
    name = name.replace(".", "_dot_").replace("-", "_hyphen_")
    return f"_{name}" if name and name[0].isdigit() else name


def _dynamic_module_namespaces(checkpoint: str) -> set[tuple[str, ...]]:
    """transformers_modules package names for checkpoint: sanitized (4.57+, 5.x) and raw (older 4.x)."""
    checkpoint = str(checkpoint).strip()
    if not checkpoint:
        return set()
    if os.path.isdir(checkpoint):
        parts = [os.path.basename(os.path.normpath(checkpoint))]
    else:
        parts = checkpoint.split("/")
    if not all(parts):
        return set()
    return {tuple(parts), tuple(_sanitized_module_name(part) for part in parts)}


def remote_code_modules(checkpoint: str, model_config: dict) -> frozenset:
    """Any module name counts, not just modeling_*."""
    pairs = set()
    for _key, value in _auto_model_entries(model_config):
        for reference in value if isinstance(value, (list, tuple)) else (value,):
            if not isinstance(reference, str) or "." not in reference:
                continue
            source, _, reference = reference.rpartition("--")
            module = tuple(reference.rsplit(".", 1)[0].split("."))
            for namespace in _dynamic_module_namespaces(source or checkpoint):
                pairs.add((namespace, module))
    return frozenset(pairs)


def _is_remote_code_module(name: str, remote_code) -> bool:
    # transformers_modules.<namespace>[.<commit or source hash>].<module>, matched exactly.
    parts = tuple(name.split("."))
    if parts[0] != "transformers_modules":
        return False
    for namespace, module in remote_code:
        if parts[1 : 1 + len(namespace)] != namespace:
            continue
        rest = parts[1 + len(namespace) :]
        if rest == module or (len(rest) == len(module) + 1 and rest[1:] == module):
            return True
    return False


def modeling_modules_needing_restart(model_types, remote_code = ()) -> list[str]:
    """Modeling modules capture kernels at import, so a later install needs a fresh process."""
    model_types = {model_type for model_type in model_types if model_type}
    stale = []
    for name in list(sys.modules):
        parts = name.split(".")
        if parts[0] == "transformers":
            if (
                len(parts) == 4
                and parts[1] == "models"
                and parts[2] in model_types
                and parts[3].startswith("modeling_")
            ):
                stale.append(name)
        elif remote_code and _is_remote_code_module(name, remote_code):
            stale.append(name)
    return sorted(stale)


def ssm_probe_identifier(model_name: str, base: str | None = None) -> str:
    """A LoRA id or local parent folders must not match: prefer base; reduce a local path to its basename."""
    probe = base or model_name
    if probe == model_name:
        try:
            from utils.paths import is_local_path
            if is_local_path(model_name):
                probe = os.path.basename((model_name or "").rstrip("/\\")) or model_name
        except Exception:
            pass
    return probe


def _is_importable(import_name: str) -> bool:
    # Invalidate finder caches so a kernel installed earlier in this process is seen.
    importlib.invalidate_caches()
    try:
        __import__(import_name)
        return True
    except Exception as exc:
        # An ABI-broken kernel (undefined symbol) raises non-ImportError; treat any failure as unimportable.
        logger.debug("%s is not importable (%s: %s)", import_name, type(exc).__name__, exc)
        return False


def _emit(status_cb: StatusCb, message: str) -> None:
    logger.info(message)
    if status_cb is None:
        return
    try:
        status_cb(message)
    except Exception:
        logger.debug("ssm_runtime status callback raised", exc_info = True)


_hipcc_gcc_install_dir = hipcc_gcc_install_dir


# Keep quiet downloads and builds inside the orchestrator's inactivity deadline.
_HEARTBEAT_SECONDS = 60.0


@contextmanager
def _heartbeat(status_cb: StatusCb, message: str) -> Iterator[None]:
    done = threading.Event()

    def _beat() -> None:
        while not done.wait(_HEARTBEAT_SECONDS):
            _emit(status_cb, message)

    thread = threading.Thread(target = _beat, daemon = True, name = "ssm-install-heartbeat")
    thread.start()
    try:
        yield
    finally:
        done.set()
        # Wait out a tick that already left done.wait().
        thread.join(timeout = 1)


def _run_with_heartbeat(run, cmd, status_cb, display_name, **kwargs):
    with _heartbeat(
        status_cb,
        f"Still building {display_name} (this can take several minutes)...",
    ):
        return run(cmd, **kwargs)


_TORCH_ENV: dict = {}
_FAILED_INSTALLS: set = set()


def _torch_env() -> dict[str, str] | None:
    key = probe_torch_wheel_env
    if key not in _TORCH_ENV:
        _TORCH_ENV[key] = probe_torch_wheel_env(
            timeout = 30, include_windows = True, reuse_loaded_torch = True
        )
    return _TORCH_ENV[key]


def _kernel_backend(env: dict[str, str] | None) -> str | None:
    if not env:
        return None
    if env.get("hip_version"):
        return "hip"
    if env.get("cuda_version") or env.get("cuda_major"):
        return "cuda"
    return None


def _zoo_has_mamba2_triton_drop_ins() -> bool:
    try:
        spec = importlib.util.find_spec("unsloth_zoo")
        roots = list(spec.submodule_search_locations or []) if spec is not None else []
    except Exception:
        return False
    for root in roots:
        try:
            with open(
                os.path.join(root, "temporary_patches", "gdn_causal_conv1d.py"), encoding = "utf-8"
            ) as f:
                text = f.read()
        except OSError:
            continue
        return all(marker in text for marker in _ZOO_MAMBA2_TRITON_MARKERS)
    return False


def _transformers_resolves_kernels_per_function() -> bool:
    try:
        from importlib.metadata import version as _version

        from packaging.version import Version
        return Version(_version("transformers")).release[:2] >= _TRANSFORMERS_HUB_DECORATOR_FLOOR
    except Exception:
        return False


def _model_type_uses_causal_conv1d(model_type: str) -> bool:
    if model_type in SSM_MODEL_TYPES or _transformers_model_type_uses_causal_conv1d(model_type):
        return True
    identifier = _normalized_model_identifier(model_type)
    return any(
        _normalized_model_identifier(needle) in identifier
        for needle in CAUSAL_CONV1D_MODEL_SUBSTRINGS
    )


def rocm_mamba2_needs_triton_wheel(kernels: "SsmKernels") -> bool:
    if not (kernels.mamba_ssm and kernels.mamba_ssm_fatal):
        return False
    ssm_types = {t for t in kernels.model_types if t in SSM_MODEL_TYPES}
    if not ssm_types or not ssm_types <= MAMBA2_TRITON_MODEL_TYPES:
        return False
    if os.environ.get("UNSLOTH_MAMBA_CUDA_KERNELS", "0") == "1":
        return False
    if sys.platform == "win32" or importlib.util.find_spec("triton") is None:
        return False
    env = _torch_env()
    if _kernel_backend(env) != "hip":
        return False
    return not shutil.which("hipcc") or not pinned_source_build_supported(env)


def mamba2_runs_on_triton(kernels: "SsmKernels") -> bool:
    """True when this load can use the extension-free mamba_ssm wheel and skip causal-conv1d."""
    if rocm_mamba2_needs_triton_wheel(kernels):
        return True
    if not kernels.mamba_ssm or kernels.mamba_ssm_fatal or kernels.remote_code_used:
        return False
    ssm_types = {t for t in kernels.model_types if t in SSM_MODEL_TYPES}
    if not ssm_types or not ssm_types <= MAMBA2_TRITON_MODEL_TYPES:
        return False
    # Zoo covers only these families' causal conv; other conv consumers need causal-conv1d.
    if any(
        _model_type_uses_causal_conv1d(t) for t in kernels.model_types - MAMBA2_TRITON_MODEL_TYPES
    ):
        return False
    if os.environ.get("UNSLOTH_MAMBA_CUDA_KERNELS", "0") == "1":
        return False
    if os.environ.get("UNSLOTH_DISABLE_TRITON_CAUSAL_CONV1D", "0") == "1":
        return False  # zoo's own kill switch: no Triton conv, so the CUDA wheels
    if importlib.util.find_spec("triton") is None:
        return False
    if _kernel_backend(_torch_env()) not in ("cuda", "hip"):
        return False
    if not (_transformers_resolves_kernels_per_function() and _zoo_has_mamba2_triton_drop_ins()):
        return False
    # mamba_ssm's Triton kernels follow setup's GPU floor: none below sm75, and Triton >= 3.4 on sm75.
    return _mamba_ssm_floor_reason() is None


# Compiled Mamba-1 scan: extension-free mamba_ssm imports without it, but selective_scan_fn then raises.
MAMBA_SSM_EXTENSION = "selective_scan_cuda"


def kernel_usable(import_name: str, extension: str | None = None) -> bool:
    return _is_importable(import_name) and (extension is None or _is_importable(extension))


def block_import(import_name: str, extension: str | None = None) -> None:
    """Hides import_name from this process, e.g. an extension-free mamba_ssm that could not be removed."""
    forget_imported_modules(import_name, extension)
    sys.modules[import_name] = None


def _hide_if_still_extension_free(import_name: str, extension: str) -> None:
    if _is_importable(import_name) and not _is_importable(extension):
        logger.info(
            "Could not uninstall the extension-free %s; hiding it from this load", import_name
        )
        block_import(import_name, extension)


def _unblock_import(import_name: str) -> None:
    if import_name in sys.modules and sys.modules[import_name] is None:
        del sys.modules[import_name]
        importlib.invalidate_caches()


def forget_imported_modules(import_name: str, extension: str | None = None) -> None:
    """mamba_ssm binds selective_scan_cuda (or None) at first import, so drop its modules."""
    for name in list(sys.modules):
        if name == import_name or name.startswith(import_name + ".") or name == extension:
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _failure_key(import_name: str, wheel_url_builder: Callable[..., Any] | None = None) -> tuple:
    """Failed-install key; a non-default wheel is its own attempt, not blocking CUDA fallback."""
    try:
        import importlib.metadata as metadata
        torch_version = metadata.version("torch")
    except Exception:
        torch_version = None
    return (
        import_name,
        getattr(wheel_url_builder, "__qualname__", None) if wheel_url_builder is not None else None,
        sys.executable,
        torch_version,
        shutil.which("nvcc"),
        shutil.which("hipcc"),
        os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"),
        os.environ.get("ROCM_PATH"),
    )


def _installed_distribution(pypi_name: str) -> bool:
    try:
        import importlib.metadata as metadata
        metadata.version(pypi_name)
        return True
    except Exception:
        return False


def _remove_broken(pypi_name: str, display_name: str, run: Callable[..., Any]) -> None:
    if not _installed_distribution(pypi_name):
        return
    try:
        removed = (
            run(
                uninstall_command(pypi_name, use_uv = bool(shutil.which("uv"))),
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except Exception:
        removed = False
    logger.warning(
        "%s does not import; %s",
        display_name,
        "removed it" if removed else f"uninstall {pypi_name} manually",
    )


def _install_kernel(
    *,
    import_name: str,
    display_name: str,
    pypi_name: str,
    package_version: str,
    release_tag: str,
    release_base_url: str,
    status_cb: StatusCb,
    run: Callable[..., Any],
    newly_installed: list[str] | None = None,
    allow_source_build: bool = True,
    required: bool = False,
    wheel_url_builder: Callable[[dict[str, str] | None], str | None] | None = None,
    extension: str | None = None,
) -> bool:
    _unblock_import(import_name)
    if kernel_usable(import_name, extension):
        logger.info("%s already installed", display_name)
        return True

    from utils.utils import package_installs_offline

    if package_installs_offline():
        logger.info("Skipping %s installation while offline", display_name)
        if extension is not None and _is_importable(import_name):
            # Removing is local, so it also works offline.
            if _drop_extension_free_copy(import_name, display_name, pypi_name, extension, run):
                _note_removed(newly_installed, import_name)
        return False

    failure_key = _failure_key(import_name, wheel_url_builder)
    if failure_key in _FAILED_INSTALLS:
        logger.info("%s already failed to install in this process; not retrying", display_name)
        if extension is not None and _is_importable(import_name):
            if _drop_extension_free_copy(import_name, display_name, pypi_name, extension, run):
                _note_removed(newly_installed, import_name)
        return False

    from utils.kernel_install import (
        KERNEL_LOCK_WAIT,
        OPTIONAL_KERNEL_LOCK_WAIT,
        kernel_install_lock,
    )

    with kernel_install_lock(
        import_name,
        on_wait = lambda: _emit(
            status_cb, f"Waiting for another process installing {display_name}..."
        ),
        wait_seconds = KERNEL_LOCK_WAIT if required else OPTIONAL_KERNEL_LOCK_WAIT,
    ) as held:
        if not held:
            _emit(
                status_cb,
                f"Could not take the {display_name} install lock (another process is installing "
                "it, or the lock is unavailable); continuing without it.",
            )
            if (
                extension is not None
                and _is_importable(import_name)
                and not _is_importable(extension)
            ):
                block_import(import_name, extension)
                _note_removed(newly_installed, import_name)
            return False
        if kernel_usable(import_name, extension):
            logger.info("%s installed by another process", display_name)
            if extension is not None:
                forget_imported_modules(import_name, extension)
            if newly_installed is not None:
                newly_installed.append(import_name)
            return True
        replacing = extension is not None and _is_importable(import_name)
        if replacing:
            _emit(
                status_cb, f"Replacing the extension-free {display_name} with its CUDA kernels..."
            )
        installed: bool | None = False
        try:
            installed = _install_kernel_locked(
                import_name = import_name,
                display_name = display_name,
                pypi_name = pypi_name,
                package_version = package_version,
                release_tag = release_tag,
                release_base_url = release_base_url,
                status_cb = status_cb,
                run = run,
                allow_source_build = allow_source_build,
                wheel_url_builder = wheel_url_builder,
                extension = extension,
                replacing = replacing,
            )
        except Exception as exc:
            logger.warning("Installing %s failed: %s", display_name, exc, exc_info = True)
            installed = False
        finally:
            if installed is False:
                # Failed replacements remove the copy; else Mamba-1 fails in selective_scan_fn.
                _remove_broken(pypi_name, display_name, run)
                if replacing:
                    forget_imported_modules(import_name, extension)
                    _hide_if_still_extension_free(import_name, extension)
                    if not _is_importable(import_name):
                        _note_removed(newly_installed, import_name)
                _FAILED_INSTALLS.add(failure_key)
        if installed is None:
            return False
        if installed and newly_installed is not None:
            newly_installed.append(import_name)
        return bool(installed)


# Removals change transformers' cached gates, so callers must refresh.
REMOVED_PREFIX = "removed "


def _note_removed(newly_installed: list[str] | None, import_name: str) -> None:
    if newly_installed is not None:
        newly_installed.append(f"{REMOVED_PREFIX}{import_name}")


def _drop_extension_free_copy(
    import_name: str, display_name: str, pypi_name: str, extension: str, run: Callable[..., Any]
) -> bool:
    from utils.kernel_install import OPTIONAL_KERNEL_LOCK_WAIT, kernel_install_lock
    with kernel_install_lock(import_name, wait_seconds = OPTIONAL_KERNEL_LOCK_WAIT) as held:
        if kernel_usable(import_name, extension) or not _is_importable(import_name):
            return False
        if not held:
            logger.info(
                "Hiding the extension-free %s from this load: its install lock is busy",
                display_name,
            )
            block_import(import_name, extension)
            return True
        logger.info(
            "Removing the extension-free %s: this load needs its CUDA kernels", display_name
        )
        _remove_broken(pypi_name, display_name, run)
        forget_imported_modules(import_name, extension)
        _hide_if_still_extension_free(import_name, extension)
        return True


def _install_kernel_locked(
    *,
    import_name: str,
    display_name: str,
    pypi_name: str,
    package_version: str,
    release_tag: str,
    release_base_url: str,
    status_cb: StatusCb,
    run: Callable[..., Any],
    allow_source_build: bool,
    wheel_url_builder: Callable[[dict[str, str] | None], str | None] | None = None,
    extension: str | None = None,
    replacing: bool = False,
) -> bool | None:
    """Returns None when nothing was attempted."""

    def _verify() -> bool:
        if replacing:
            forget_imported_modules(import_name, extension)
        return kernel_usable(import_name, extension)

    env = _torch_env()
    backend = _kernel_backend(env)
    if backend is None:
        _emit(
            status_cb,
            f"{display_name} needs a CUDA or ROCm build of torch; using the model's torch path.",
        )
        return None
    wheel_only = sys.platform == "win32" or is_windows_wheel_env(env)
    if wheel_url_builder is not None:
        wheel_url = wheel_url_builder(env)
    else:
        wheel_url = direct_wheel_url(
            filename_prefix = import_name,
            package_version = package_version,
            release_tag = release_tag,
            release_base_url = release_base_url,
            env = env,
        )
    wheel_available = url_exists(wheel_url) if wheel_url else False
    # Only a 404 proves nothing is published; an unanswered HEAD still tries the wheel.
    if wheel_url and wheel_available is not False:
        if wheel_available is None:
            _emit(
                status_cb,
                f"Could not check the {display_name} prebuilt wheel; trying to download it.",
            )
        _emit(status_cb, f"Installing {display_name} (prebuilt kernel) for this model...")
        # Keep quiet downloads and unpacks within the inactivity deadline (#9398).
        with _heartbeat(
            status_cb,
            f"Still installing {display_name} (prebuilt kernel)...",
        ):
            outcome = install_prebuilt(
                wheel_url,
                install = install_wheel,
                verify = _verify,
                on_failed = lambda installer, result: logger.warning(
                    "%s could not install %s wheel:\n%s",
                    installer,
                    display_name,
                    getattr(result, "stdout", ""),
                ),
                use_uv = bool(shutil.which("uv")),
                run = run,
                # Over the extension-free copy of the same version, which uv / pip would keep.
                **({"reinstall": True} if replacing else {}),
            )
        if outcome == "installed":
            logger.info("Installed prebuilt %s wheel", display_name)
            return True
        if outcome == "rejected":
            logger.warning("%s wheel installed but not importable", display_name)
            # Remove before any rebuild: pip / uv would call the broken copy "satisfied".
            _remove_broken(pypi_name, display_name, run)
    elif wheel_only:
        logger.info(
            "No prebuilt %s wheel for this Windows environment (%s); using the torch fallback",
            display_name,
            wheel_url,
        )
    else:
        logger.info("No prebuilt %s wheel for this environment (%s)", display_name, wheel_url)

    if wheel_only:
        return False
    if not allow_source_build:
        _emit(
            status_cb,
            f"No usable prebuilt {display_name} for this torch; using the model's torch path.",
        )
        return False
    if not pinned_source_build_supported(env):
        # C++17 sources fail on torch 2.13+, which needs C++20.
        _emit(
            status_cb,
            f"No prebuilt {display_name} for torch {env.get('torch_mm')} on this machine, and it "
            "cannot be built from source for it; using the model's torch path.",
        )
        return False

    spec = f"{pypi_name}=={package_version}"
    is_hip = backend == "hip"
    if is_hip and not shutil.which("hipcc"):
        _emit(status_cb, f"{display_name}: hipcc not found; install the ROCm HIP SDK to build it.")
        return False
    _emit(
        status_cb,
        f"Building {display_name} from source for this model (this can take several minutes)...",
    )
    # Reinstall, or a broken wheel counts as "already satisfied".
    cmd = source_build_command(spec, use_uv = bool(shutil.which("uv")), is_hip = is_hip, reinstall = True)
    run_kwargs, _ = source_build_run_kwargs(is_hip = is_hip, gcc_install_dir = _hipcc_gcc_install_dir)
    from utils.kernel_install import run_process_tree

    try:
        result = _run_with_heartbeat(
            lambda command, **kwargs: run_process_tree(command, run = run, **kwargs),
            cmd,
            status_cb,
            display_name,
            **run_kwargs,
        )
    except subprocess.TimeoutExpired:
        logger.error("%s source build timed out", display_name)
        _emit(status_cb, f"{display_name} source build timed out.")
        return False
    if getattr(result, "returncode", 1) != 0:
        logger.warning("%s source install failed:\n%s", display_name, getattr(result, "stdout", ""))
    return _verify()


def _pinned_kwargs(kernel: PinnedKernel) -> dict[str, str]:
    return {
        "import_name": kernel.import_name,
        "display_name": kernel.display_name,
        "pypi_name": kernel.pypi_name,
        "package_version": kernel.package_version,
        "release_tag": kernel.release_tag,
        "release_base_url": kernel.release_base_url,
    }


def ensure_ssm_runtime(
    model_name: str,
    *,
    status_cb: StatusCb = None,
    run: Callable[..., Any] = subprocess.run,
    wants_causal_conv1d: bool | None = None,
    is_ssm: bool | None = None,
    mamba_ssm_required: bool | None = None,
    mamba_ssm_fatal: bool | None = None,
    mamba2_triton: bool = False,
) -> list[str]:
    """Installs SSM kernels before load; raises RuntimeError only if mamba_ssm_fatal and it is unavailable."""
    if is_ssm is None:
        is_ssm = model_is_ssm(model_name)
    if mamba_ssm_required is None:
        mamba_ssm_required = model_requires_mamba_ssm(model_name)
    mamba_ssm_required = bool(is_ssm and mamba_ssm_required)
    if mamba_ssm_fatal is None:
        mamba_ssm_fatal = mamba_ssm_required and _name_mamba_ssm_is_fatal(model_name)
    mamba_ssm_fatal = bool(mamba_ssm_required and mamba_ssm_fatal)
    if wants_causal_conv1d is None:
        wants_causal_conv1d = model_wants_causal_conv1d(model_name)
    wants_causal_conv1d = wants_causal_conv1d or is_ssm
    installed: list[str] = []
    if not (wants_causal_conv1d or is_ssm):
        return installed

    def _install(
        kernel: PinnedKernel,
        *,
        allow_source_build: bool = True,
        **kwargs: Any,
    ) -> bool:
        return _install_kernel(
            **_pinned_kwargs(kernel),
            status_cb = status_cb,
            run = run,
            newly_installed = installed,
            allow_source_build = allow_source_build,
            required = mamba_ssm_required,
            **kwargs,
        )

    if mamba2_triton and is_ssm:
        if _install(
            MAMBA_SSM, allow_source_build = False, wheel_url_builder = mamba_ssm_pure_wheel_url
        ):
            return installed
        _emit(
            status_cb,
            "The extension-free mamba-ssm wheel is not available; using the CUDA kernels instead.",
        )

    # causal-conv1d first: SSM modeling files lazy-import it, and mamba-ssm's fast path uses it.
    if wants_causal_conv1d and not _install(CAUSAL_CONV1D):
        logger.warning("causal-conv1d unavailable; continuing on the model's torch fallback")

    if not is_ssm:
        return installed
    offline_hint = (
        "If this machine is offline, run `unsloth install-kernels` once while online, "
        "then reload the model."
    )
    if sys.platform == "win32" and importlib.util.find_spec("triton") is None:
        # mamba_ssm imports triton at load and the wheel goes in --no-deps.
        if mamba_ssm_fatal:
            raise RuntimeError(
                "mamba-ssm, required by this Mamba model, needs Triton on Windows "
                "(the triton-windows package); install it and reload the model."
            )
        _emit(
            status_cb, "mamba-ssm needs Triton on Windows (triton-windows); using the torch path."
        )
        return installed
    if not mamba_ssm_required:
        # Families with a torch path never source-build mamba-ssm.
        reason = None if _is_importable(MAMBA_SSM.import_name) else _mamba_ssm_floor_reason()
        if reason is not None:
            _emit(status_cb, f"Skipping mamba-ssm, which {reason}; using the model's torch path.")
            return installed
    if not _install(
        MAMBA_SSM, allow_source_build = mamba_ssm_required, extension = MAMBA_SSM_EXTENSION
    ):
        if mamba_ssm_fatal:
            env = _torch_env()
            backend = _kernel_backend(env)
            if backend is None:
                raise RuntimeError(
                    "This Mamba model requires mamba-ssm, which needs a CUDA or ROCm torch build."
                )
            hint = _rocm_mamba_ssm_hint(env) if backend == "hip" else offline_hint
            raise RuntimeError(f"Could not install mamba-ssm, required by this Mamba model. {hint}")
        if mamba_ssm_required:
            _emit(
                status_cb,
                "Warning: could not install mamba-ssm; loading this model on transformers' torch "
                "path, which is slower and uses more memory.",
            )
        else:
            _emit(status_cb, "mamba-ssm is not available; continuing on the model's torch path.")
    return installed


def _rocm_mamba_ssm_hint(env: dict[str, str] | None) -> str:
    no_build = "ROCm has no prebuilt mamba-ssm and it cannot be built from source here; load a GGUF of the model instead."
    if sys.platform == "win32" or is_windows_wheel_env(env):
        return no_build
    from utils.utils import package_installs_offline

    # Offline blocks the Triton-only wheel too, so no HIP SDK or torch downgrade hint.
    if package_installs_offline():
        return (
            "Package installs are offline on this machine, so mamba-ssm could not be downloaded "
            "or built; reload once online, or load a GGUF of the model instead."
        )
    if not pinned_source_build_supported(env):
        return no_build
    if not shutil.which("hipcc"):
        why = "hipcc was not found on PATH"
    else:
        why = "the build failed (the Unsloth Studio log has the compiler output)"
    return (
        "ROCm has no prebuilt mamba-ssm, so it is built from source, which needs hipcc from the "
        f"ROCm HIP SDK; {why}. Install the ROCm HIP SDK and reload, or load a GGUF of the model instead."
    )


def _mamba_ssm_floor_reason() -> str | None:
    from utils import kernel_install

    capability = None
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if getattr(torch.version, "hip", None):
                return None
            if torch.cuda.is_available() and torch.cuda.device_count():
                capability = max(
                    tuple(torch.cuda.get_device_capability(i))
                    for i in range(torch.cuda.device_count())
                )
        except Exception:
            capability = None
    if capability is None:
        capability = kernel_install._gpu_capability(subprocess.run)
    if capability is None:
        return "needs a visible GPU"
    if capability >= (8, 0):
        return None
    return kernel_install._pre_ampere_skip_reason("mamba_ssm", capability, subprocess.run)


def provision_ssm_kernels(
    model_name: str,
    model_load_target: str,
    hf_token: str | None,
    *,
    adapter_base: str | None = None,
    model_config: dict | None = None,
    trust_remote_code: bool | None = None,
    status_cb: StatusCb = None,
    run: Callable[..., Any] = subprocess.run,
) -> tuple[SsmKernels, list[str]]:
    kernels = resolve_ssm_kernels(
        model_name,
        model_load_target,
        hf_token,
        adapter_base = adapter_base,
        model_config = model_config,
        trust_remote_code = trust_remote_code,
    )
    installed = ensure_ssm_runtime(
        kernels.probe,
        status_cb = status_cb,
        run = run,
        wants_causal_conv1d = kernels.causal_conv1d,
        is_ssm = kernels.mamba_ssm,
        mamba_ssm_required = kernels.mamba_ssm_required,
        mamba_ssm_fatal = kernels.mamba_ssm_fatal,
        mamba2_triton = mamba2_runs_on_triton(kernels),
    )
    if installed:
        refresh_transformers_kernel_gates(
            removed = any(name.startswith(REMOVED_PREFIX) for name in installed)
        )
    return kernels, installed
