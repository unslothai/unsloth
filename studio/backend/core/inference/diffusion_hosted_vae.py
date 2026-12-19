# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""bf16 VAE for fp32-VAE base repos (fallback: base vae/); UNSLOTH_DIFFUSION_HOSTED_VAE=0 disables."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Any, Optional

from hub.utils.hf_tokens import normalize_token

HOSTED_VAE_ENV = "UNSLOTH_DIFFUSION_HOSTED_VAE"
HOSTED_VAE_SNAPSHOT_ENV = "UNSLOTH_QWEN_CACHED_VAE_SNAPSHOT"
HOSTED_VAE_COMPONENT = "vae"

_QWEN21_VAE_BYTES = 675_508_656
_QWEN21_VAE_LAYOUT = "bf9e57b6204af36147d13d124b10a5e7960a79dfc43cc957efade181b45981ae"
_CACHED_HOSTED_VAE: ContextVar[Optional[dict[tuple[str, str], str]]] = ContextVar(
    "unsloth_cached_hosted_vae", default = None
)


def hosted_vae_enabled() -> bool:
    return (os.environ.get(HOSTED_VAE_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def hosted_vae_snapshot_pin_enabled() -> bool:
    return (os.environ.get(HOSTED_VAE_SNAPSHOT_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


@contextmanager
def cached_hosted_vae_scope():
    token = _CACHED_HOSTED_VAE.set({})
    try:
        yield
    finally:
        _CACHED_HOSTED_VAE.reset(token)


def _is_bf16(dtype: Any) -> bool:
    return str(dtype) in ("torch.bfloat16", "bfloat16")


def hosted_vae_source(fam: Any, base: Optional[str]) -> Optional[tuple[str, str]]:
    """``(repo_id, filename)`` of the hosted bf16 VAE for ``base`` in ``fam``, or None. Pure, never raises."""
    try:
        from .diffusion_families import canonical_base

        key = canonical_base(str(base or "")).strip().lower()
        if not key:
            return None
        for row in getattr(fam, "hosted_bf16_vae", ()) or ():
            if isinstance(row, (tuple, list)) and len(row) == 3 and str(row[0]).lower() == key:
                return str(row[1]), str(row[2])
    except Exception:  # noqa: BLE001 -- a bad table row is "no hosted VAE"
        return None
    return None


def hosted_vae_wanted(
    fam: Any, base: Optional[str], *, kind: Optional[str], dtype: Any
) -> Optional[tuple[str, str]]:
    if not hosted_vae_enabled() or not _is_bf16(dtype):
        return None
    if kind != "pipeline" and not (
        kind == "gguf" and getattr(fam, "name", None) == "qwen-image-2.1"
    ):
        return None
    return hosted_vae_source(fam, base)


def _valid_qwen21_vae(path: Any) -> Optional[str]:
    from .diffusion_dense_twins import tensor_digest
    if (
        isinstance(path, str)
        and os.path.isfile(path)
        and os.path.getsize(path) == _QWEN21_VAE_BYTES
        and tensor_digest([path]) == _QWEN21_VAE_LAYOUT
    ):
        return path
    return None


def _cached_gguf_vae(repo_id: str, filename: str, cache_dir: Optional[str]) -> Optional[str]:
    from .diffusion_compat import _cached_hub_snapshot_file, _snapshot_revision
    from .diffusion_te_prequant import te_prequant_mirror_path

    staged = _CACHED_HOSTED_VAE.get()
    key = (repo_id, filename)
    if staged is not None and key in staged:
        # A removed, truncated or altered pinned snapshot entry fails closed rather than following a new ref.
        try:
            return _valid_qwen21_vae(staged[key])
        except Exception:  # noqa: BLE001
            return None

    mirror = te_prequant_mirror_path(repo_id, filename)
    allow_older = hosted_vae_snapshot_pin_enabled()
    for root in dict.fromkeys((cache_dir, None)):
        try:
            hit = _valid_qwen21_vae(
                mirror
                or _cached_hub_snapshot_file(
                    repo_id, filename, root, allow_older_snapshots = allow_older
                )
            )
            if hit is not None:
                if staged is not None and allow_older and _snapshot_revision(hit):
                    staged[key] = hit
                return hit
        except Exception:  # noqa: BLE001 -- unreadable or malformed cache entry: keep the base VAE
            continue
    return None


def hosted_vae_plan_files(
    fam: Any,
    base: Optional[str],
    *,
    kind: Optional[str],
    dtype: Any,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
    logger: Any = None,
) -> dict[str, tuple[str, list[tuple[str, int]]]]:
    """``{"vae": (repo_id, [(filename, size)])}`` when the plan may drop the base's dense ``vae/`` weights, else {}.

    Only a Hub-listed pipeline file or a verified cached GGUF companion earns the drop."""
    src = hosted_vae_wanted(fam, base, kind = kind, dtype = dtype)
    if src is None or local_files_only:
        return {}
    repo_id, filename = src
    if kind == "gguf":
        if _cached_gguf_vae(repo_id, filename, cache_dir) is None:
            return {}
        return {HOSTED_VAE_COMPONENT: (repo_id, [(filename, _QWEN21_VAE_BYTES)])}
    try:
        from huggingface_hub import HfApi
        infos = HfApi(token = normalize_token(hf_token)).get_paths_info(repo_id, [filename])
        size = next((int(getattr(i, "size", 0) or 0) for i in infos if i.path == filename), 0)
    except Exception as exc:  # noqa: BLE001 -- unresolvable: keep the dense VAE
        if logger is not None:
            logger.info("diffusion.hosted_vae: %s/%s not resolvable (%s)", repo_id, filename, exc)
        return {}
    if size <= 0:
        return {}
    return {HOSTED_VAE_COMPONENT: (repo_id, [(filename, size)])}


def _vae_config(
    source: str, *, hf_token: Optional[str], local_files_only: bool, cache_dir: Optional[str]
) -> dict:
    """The base's ``vae/config.json``, from a staged / local folder or the Hub cache."""
    import json

    local = os.path.join(os.path.expanduser(source), "vae", "config.json")
    if not os.path.isfile(local):
        from huggingface_hub import hf_hub_download
        local = hf_hub_download(
            source,
            "vae/config.json",
            cache_dir = cache_dir,
            token = normalize_token(hf_token),
            local_files_only = local_files_only,
        )
    with open(local, encoding = "utf-8") as fh:
        return json.load(fh)


def _build_hosted_vae(path: str, config: dict, dtype: Any, logger: Any) -> Any:
    import diffusers

    from .diffusion_comfy_components import (
        ComponentFileError,
        build_vae,
        read_safetensors_header,
    )

    header, _meta = read_safetensors_header(path)
    dtypes = {
        str(v.get("dtype")) for k, v in header.items() if isinstance(v, dict) and "dtype" in v
    }
    if dtypes != {"BF16"}:
        raise ComponentFileError(
            f"'{os.path.basename(path)}' is not an all-bf16 VAE ({sorted(dtypes)})"
        )
    vae_cls = getattr(diffusers, str(config.get("_class_name") or ""), None)
    if vae_cls is None:
        raise ComponentFileError(
            f"unknown VAE class {config.get('_class_name')!r} in the base config"
        )
    return build_vae(path, vae_cls = vae_cls, config = config, dtype = dtype, logger = logger)


def hosted_vae_pipe_kwargs(
    fam: Any,
    base: Optional[str],
    *,
    kind: Optional[str],
    dtype: Any,
    hf_token: Optional[str] = None,
    local_files_only: bool = False,
    config_source: Optional[str] = None,
    cache_dir: Optional[str] = None,
    dense_staged: bool = True,
    logger: Any = None,
) -> dict[str, Any]:
    """``{"vae": module}`` for ``from_pretrained``, or {} to let it read the base's ``vae/``.

    ``dense_staged`` False: the plan dropped ``vae/``, so a failure must load the base VAE itself, never return {}."""
    src = hosted_vae_wanted(fam, base, kind = kind, dtype = dtype)
    source = config_source or str(base)
    path = None
    if src is not None and kind == "gguf":
        path = _cached_gguf_vae(*src, cache_dir)
        if path is None:
            src = None

    def fallback() -> dict[str, Any]:
        if dense_staged:
            return {}
        # A cached GGUF decoder may vanish after planning; the base VAE fallback stays local-only.
        try:
            return _dense_vae_kwargs(
                base,
                source,
                dtype,
                hf_token = hf_token,
                local_files_only = local_files_only or kind == "gguf",
                cache_dir = cache_dir,
            )
        except OSError as exc:
            if kind != "gguf":
                raise
            raise RuntimeError(
                "The cached Qwen-Image-2.1 decoder is unavailable. Retry the load to include "
                "the base decoder in the download plan."
            ) from exc

    if src is None:
        return fallback()
    repo_id, filename = src
    try:
        from .diffusion_te_prequant import te_prequant_mirror_path

        # The plan leaves a mirrored file out of staging, so read it in place.
        path = path or te_prequant_mirror_path(repo_id, filename)
        if path is None and local_files_only and hosted_vae_snapshot_pin_enabled():
            from .diffusion_compat import _cached_hub_snapshot_file
            for root in dict.fromkeys((cache_dir, None)):
                candidate = _valid_qwen21_vae(
                    _cached_hub_snapshot_file(repo_id, filename, root, allow_older_snapshots = True)
                )
                if candidate is not None:
                    path = candidate
                    break
        if path is None and local_files_only and cache_dir is not None:
            # Like the base prefetch, keep an offline pipeline usable after a cache-folder change.
            from utils.hf_xet_fallback import hf_hub_download_with_xet_fallback
            path = hf_hub_download_with_xet_fallback(
                repo_id,
                filename,
                normalize_token(hf_token),
                cache_dir = cache_dir,
                reuse_other_cache_root = True,
                local_files_only = True,
            )
        elif path is None:
            from huggingface_hub import hf_hub_download, try_to_load_from_cache

            resolved_cache_dir = cache_dir
            if cache_dir is not None and not isinstance(
                try_to_load_from_cache(repo_id, filename, cache_dir = cache_dir), str
            ):
                if isinstance(try_to_load_from_cache(repo_id, filename, cache_dir = None), str):
                    resolved_cache_dir = None
            path = hf_hub_download(
                repo_id,
                filename,
                cache_dir = resolved_cache_dir,
                token = normalize_token(hf_token),
                local_files_only = local_files_only,
            )
        config = _vae_config(
            source, hf_token = hf_token, local_files_only = local_files_only, cache_dir = cache_dir
        )
        vae = _build_hosted_vae(path, config, dtype, logger)
        if logger is not None:
            logger.info(
                "diffusion.hosted_vae: reading %s/%s (bf16, %d bytes) instead of the base vae/ weights",
                repo_id,
                filename,
                os.path.getsize(path),
            )
        return {HOSTED_VAE_COMPONENT: vae}
    except Exception as exc:  # noqa: BLE001 -- fall back to the base repo's VAE
        if logger is not None:
            logger.warning(
                "diffusion.hosted_vae: %s/%s not used (%s); loading the base vae/ instead",
                repo_id,
                filename,
                exc,
            )
    return fallback()


def _dense_vae_kwargs(
    base: Optional[str],
    source: str,
    dtype: Any,
    *,
    hf_token: Optional[str],
    local_files_only: bool,
    cache_dir: Optional[str],
) -> dict[str, Any]:
    """The base's own ``vae/`` read by id, so the Hub cache supplies (or downloads) the weights the plan left out."""
    import diffusers

    config = _vae_config(
        source, hf_token = hf_token, local_files_only = local_files_only, cache_dir = cache_dir
    )
    vae_cls = getattr(diffusers, str(config.get("_class_name") or ""))
    kwargs: dict[str, Any] = {
        "subfolder": "vae",
        "torch_dtype": dtype,
        "local_files_only": local_files_only,
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    hub_token = normalize_token(hf_token)
    # False is kept: it means anonymous, while an omitted token falls back to the cached login.
    if hub_token is not None:
        kwargs["token"] = hub_token
    return {HOSTED_VAE_COMPONENT: vae_cls.from_pretrained(str(base), **kwargs)}
