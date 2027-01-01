# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import logging
import os

from utils.paths.storage_roots import cache_root

logger = logging.getLogger(__name__)

_WINDOWS_SYMLINK_PRIVILEGE_ERROR = 1314

# Bump when the same training data prepares into different rows: datasets does not hash imported helpers.
PREPARATION_VERSION = 7


def with_preparation_version(dataset):
    """Apply once per load."""
    fingerprint = getattr(dataset, "_fingerprint", None)
    if isinstance(fingerprint, str):
        from datasets.fingerprint import Hasher
        from utils.datasets import memory_fallback

        memory_fallback.install()
        dataset._fingerprint = Hasher.hash((fingerprint, "studio_preparation", PREPARATION_VERSION))
    return dataset


def _is_native_windows() -> bool:
    return os.name == "nt"


def _is_windows_symlink_privilege_error(error: OSError) -> bool:
    return _is_native_windows() and (
        getattr(error, "winerror", None) == _WINDOWS_SYMLINK_PRIVILEGE_ERROR
    )


def _is_retryable_cache_error(error: OSError) -> bool:
    return isinstance(error, PermissionError) or _is_windows_symlink_privilege_error(error)


class _NoSymlinkSupport(dict):
    """Hub before 1.9 has no disable flag and re-probes missing dirs, so report all as unsupported."""

    def __contains__(self, cache_dir) -> bool:
        return True

    def __missing__(self, cache_dir) -> bool:
        return False


def _disable_hf_symlinks_for_process() -> None:
    os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
    # huggingface_hub is already imported, so update its live state too.
    try:
        from huggingface_hub import constants, file_download
    except ImportError:  # never mask the load error we are recovering
        return

    if hasattr(constants, "HF_HUB_DISABLE_SYMLINKS"):
        constants.HF_HUB_DISABLE_SYMLINKS = True
    symlink_support = getattr(file_download, "_are_symlinks_supported_in_dir", None)
    if isinstance(symlink_support, dict):
        # Also flipped in place for anything holding the old dict.
        for cache_dir in tuple(symlink_support):
            symlink_support[cache_dir] = False
        file_download._are_symlinks_supported_in_dir = _NoSymlinkSupport(symlink_support)


def studio_datasets_cache() -> str:
    path = cache_root() / "hf-datasets"
    path.mkdir(parents = True, exist_ok = True)
    return str(path)


def load_dataset_cache_safe(*args, **kwargs):
    return with_preparation_version(_load_dataset(*args, **kwargs))


def _load_dataset(*args, **kwargs):
    from datasets import load_dataset

    # Must run after datasets is imported.
    from loggers.config import quiet_third_party_progress_bars

    quiet_third_party_progress_bars()

    files = _local_json_files(args, kwargs)
    tried = None
    if files is not None:
        from utils.datasets.json_rows import start_mixed
        if start_mixed(files):
            tried = _try_rebuild(files, kwargs)
            if tried[0] is not None:
                return tried[0]
    try:
        dataset = _load_with_cache_retries(load_dataset, args, kwargs)
    except Exception as error:
        if files is None:
            raise
        from datasets.exceptions import DatasetGenerationError

        if isinstance(error, DatasetGenerationError):
            rebuilt, bad_line = tried or _try_rebuild(files, kwargs)
        elif isinstance(error, ValueError):
            # Newer datasets let the JSON parser's own error through.
            rebuilt, bad_line = None, True
        else:
            raise
        if rebuilt is None:
            from utils.datasets.json_rows import invalid_json_line
            if bad_line and (line := invalid_json_line(files)):
                raise DatasetGenerationError(line) from error
            raise
        logger.warning(
            "Rows of %s do not share one structure (%s); reloaded with a schema covering every row",
            kwargs["data_files"],
            error.__cause__ or error,
        )
        return rebuilt
    features = getattr(dataset, "features", None)
    if files is None or features is None:
        return dataset
    from utils.datasets.json_rows import file_text_beside_parts, has_timestamp, parses_text

    # Newer datasets open text beside parts, but read answers like '{"a": 1}' or "null" as JSON.
    if parses_text(features):
        reread = not tried and file_text_beside_parts(files)
    else:
        reread = has_timestamp(features.arrow_schema)
    return (_try_rebuild(files, kwargs)[0] if reread else None) or dataset


def _local_json_files(args, kwargs):
    loader = args[0] if args else kwargs.get("path")
    files = kwargs.get("data_files")
    if loader != "json" or kwargs.get("features") is not None or kwargs.get("streaming"):
        return None
    if kwargs.get("split") != "train":
        return None
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    if not isinstance(files, (list, tuple)) or not files:
        return None
    if not all(isinstance(path, (str, os.PathLike)) and os.path.isfile(path) for path in files):
        return None
    return files


def _try_rebuild(files, kwargs):
    try:
        return _json_rows_rebuild(files, kwargs), False
    except json.JSONDecodeError:
        return None, True


def _json_rows_rebuild(files, kwargs):
    from functools import partial

    from datasets.exceptions import DatasetGenerationError
    from utils.datasets.json_rows import json_rows_dataset, json_rows_in_memory
    from utils.datasets.memory_fallback import fits_in_memory, is_disk_full, is_read_only

    rebuild = partial(json_rows_dataset, files)
    try:
        return _load_with_cache_retries(rebuild, (), {"cache_dir": kwargs.get("cache_dir")})
    except (OSError, DatasetGenerationError) as error:
        refused = any(is_disk_full(e) or is_read_only(e) for e in (error, error.__cause__))
        if not refused or not fits_in_memory(sum(os.path.getsize(path) for path in files)):
            raise
        logger.warning("Could not save prepared rows (%s); keeping them in memory", error)
        return json_rows_in_memory(files)


def _load_with_cache_retries(load_dataset, args, kwargs):
    try:
        return load_dataset(*args, **kwargs)
    except OSError as error:
        # Classify winerror 1314 first: the subclass Python picks for it varies.
        if _is_windows_symlink_privilege_error(error):
            logger.warning(
                "Windows denied a Hugging Face cache symlink (%s); retrying with regular files",
                error,
            )
            _disable_hf_symlinks_for_process()
            try:
                return load_dataset(*args, **kwargs)
            except OSError as retry_error:
                # A second 1314 is a cache dir Hub had not probed yet.
                if _is_retryable_cache_error(retry_error):
                    return _retry_in_studio_cache(load_dataset, args, kwargs, retry_error)
                raise
        if isinstance(error, PermissionError):
            return _retry_in_studio_cache(load_dataset, args, kwargs, error)
        raise


def _retry_in_studio_cache(load_dataset, args, kwargs, error):
    fallback = studio_datasets_cache()
    logger.warning(
        "HF datasets cache is not writable (%s); rebuilding in %s",
        error,
        fallback,
    )
    kwargs["cache_dir"] = fallback
    # Nested builders read this env var; restore it so other datasets try the shared cache first.
    old_env = os.environ.get("HF_DATASETS_CACHE")
    os.environ["HF_DATASETS_CACHE"] = fallback
    try:
        return load_dataset(*args, **kwargs)
    finally:
        if old_env is None:
            os.environ.pop("HF_DATASETS_CACHE", None)
        else:
            os.environ["HF_DATASETS_CACHE"] = old_env
